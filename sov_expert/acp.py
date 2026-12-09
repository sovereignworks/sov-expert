"""Unified ACP protocol layer, local-model ACP adapter, and compact lane handoff."""

from __future__ import annotations

import contextlib
import json
import subprocess
import sys
import urllib.request
from collections.abc import Callable
from typing import Any, TextIO

from sov_expert.config import LocalBrokerConfig, RouterConfig
from sov_expert.gateway import PolicyGateway
from sov_expert.pack import ExpertPack
from sov_expert.state import StateStore

CompletionFn = Callable[[list[dict[str, Any]], list[dict[str, Any]]], dict[str, Any]]


def _openai_chat_completion(
    broker: LocalBrokerConfig,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> dict[str, Any]:
    url = broker.base_url.rstrip("/") + "/v1/chat/completions"
    openai_tools = [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["inputSchema"],
            },
        }
        for t in tools
    ]
    payload: dict[str, Any] = {
        "model": broker.model,
        "messages": messages,
        "temperature": 0.2,
    }
    if openai_tools:
        payload["tools"] = openai_tools
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=broker.timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return dict(body["choices"][0]["message"])


class LocalAcpAgent:
    """Minimal bounded tool-calling loop behind the uniform ACP protocol."""

    def __init__(
        self,
        *,
        pack: ExpertPack,
        state: StateStore,
        gateway: PolicyGateway,
        broker: LocalBrokerConfig,
        lane_id: str = "local-default",
        completion_fn: CompletionFn | None = None,
    ) -> None:
        self.pack = pack
        self.state = state
        self.gateway = gateway
        self.broker = broker
        self.lane_id = lane_id
        self._complete: CompletionFn = completion_fn or (
            lambda msgs, tools: _openai_chat_completion(self.broker, msgs, tools)
        )
        self._handoff_briefs: dict[str, str] = {}

    def handle_rpc(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method == "initialize":
            return {
                "protocolVersion": "acp-v1",
                "lane": self.lane_id,
                "expert_id": self.pack.expert_id,
                "capabilities": {"tools": "mcp-gateway", "handoff": True},
            }
        if method == "session/new":
            sid = params.get("session_id")
            if sid:
                sess = self.state.get_session(str(sid))
            else:
                sess = self.state.create_session(self.pack.expert_id, self.lane_id)
            return {"session_id": sess["session_id"], "lane": self.lane_id}
        if method == "session/handoff":
            sid = str(params["session_id"])
            brief = str(params.get("brief", ""))
            self._handoff_briefs[sid] = brief
            return {"ok": True, "session_id": sid, "lane": self.lane_id, "brief_bytes": len(brief)}
        if method == "session/prompt":
            return self.run_turn(
                session_id=str(params["session_id"]),
                message=str(params["message"]),
                confirmation_ticket_id=params.get("confirmation_ticket_id"),
            )
        if method == "session/close":
            return {"ok": True}
        raise ValueError(f"Unknown ACP method: {method}")

    def run_turn(
        self,
        *,
        session_id: str,
        message: str,
        confirmation_ticket_id: str | None = None,
    ) -> dict[str, Any]:
        sess = self.state.get_session(session_id)
        self.state.append_turn(session_id, "user", self.lane_id, message)

        system_parts = [self.pack.index_text]
        brief = self._handoff_briefs.get(session_id) or sess.get("summary_brief") or ""
        if brief:
            system_parts.append(f"## Active Session Handoff Brief\n{brief}")
        messages: list[dict[str, Any]] = [{"role": "system", "content": "\n\n".join(system_parts)}]
        for turn in self.state.get_turns(session_id, limit=8):
            if turn["role"] in ("user", "assistant"):
                messages.append({"role": turn["role"], "content": turn["content"]})

        tools = self.gateway.list_tools()
        executed_tools: list[dict[str, Any]] = []
        pending_confirmation: dict[str, Any] | None = None
        reply = ""
        ticket_for_step = confirmation_ticket_id

        for _ in range(self.broker.max_tool_steps):
            msg = self._complete(messages, tools)
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                reply = str(msg.get("content") or "")
                break

            messages.append(msg)
            stop_for_confirm = False
            for tc in tool_calls:
                fn = tc.get("function") or {}
                tname = str(fn.get("name", ""))
                raw_args = fn.get("arguments", "{}")
                targs = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
                outcome = self.gateway.call_tool(
                    tname,
                    targs,
                    session_id=session_id,
                    lane=self.lane_id,
                    confirmation_ticket_id=ticket_for_step,
                )
                ticket_for_step = None
                executed_tools.append({"tool": tname, "args": targs, "outcome": outcome})
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(tc.get("id", "call_0")),
                        "content": json.dumps(outcome, sort_keys=True),
                    }
                )
                if outcome.get("status") == "REQUIRES_CONFIRMATION":
                    pending_confirmation = outcome
                    reply = f"Confirmation required ({outcome['ticket_id']}): {outcome['summary']}"
                    stop_for_confirm = True
                    break
            if stop_for_confirm:
                break
        else:
            reply = f"Stopped after max_tool_steps={self.broker.max_tool_steps} without final answer."

        self.state.append_turn(session_id, "assistant", self.lane_id, reply, executed_tools)
        return {
            "session_id": session_id,
            "lane": self.lane_id,
            "reply": reply,
            "tool_calls": executed_tools,
            "pending_confirmation": pending_confirmation,
        }

    def serve_stdio(self, stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout) -> None:
        for raw_line in stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError as exc:
                err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
                stdout.write(json.dumps(err) + "\n")
                stdout.flush()
                continue
            req_id = req.get("id")
            try:
                res = self.handle_rpc(str(req.get("method", "")), dict(req.get("params") or {}))
                resp: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "result": res}
            except Exception as exc:  # noqa: BLE001
                resp = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": str(exc)}}
            if req_id is not None:
                stdout.write(json.dumps(resp) + "\n")
                stdout.flush()


class AcpSubprocessClient:
    """Uniform ACP client driving any stdio backend (local adapter or sandboxed vendor CLI)."""

    def __init__(self, proc: subprocess.Popen[str]) -> None:
        self._proc = proc
        self._req_id = 0

    def rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("ACP subprocess pipes unavailable")
        self._req_id += 1
        req = {"jsonrpc": "2.0", "id": self._req_id, "method": method, "params": params or {}}
        self._proc.stdin.write(json.dumps(req) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"ACP peer closed stdout: {err.strip()}")
        resp = json.loads(line)
        if "error" in resp:
            raise RuntimeError(f"ACP peer error: {resp['error']}")
        return dict(resp.get("result") or {})

    def initialize(self) -> dict[str, Any]:
        return self.rpc("initialize", {"client": "sov-expert"})

    def handoff(self, session_id: str, brief: str) -> dict[str, Any]:
        return self.rpc("session/handoff", {"session_id": session_id, "brief": brief})

    def prompt(
        self, session_id: str, message: str, *, confirmation_ticket_id: str | None = None
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"session_id": session_id, "message": message}
        if confirmation_ticket_id:
            params["confirmation_ticket_id"] = confirmation_ticket_id
        return self.rpc("session/prompt", params)

    def close(self) -> None:
        if self._proc.poll() is None:
            with contextlib.suppress(Exception):
                self.rpc("session/close")
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=3)
        for pipe in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
            if pipe is not None:
                with contextlib.suppress(Exception):
                    pipe.close()


def switch_session_lane(
    state: StateStore, router: RouterConfig, session_id: str, target_tier_or_lane: str
) -> dict[str, Any]:
    """Validate target lane via RouterConfig and produce a compact handoff brief."""
    resolved = router.resolve(target_tier_or_lane)
    sess = state.update_session_lane(session_id, resolved.lane_id)
    return {
        "session_id": sess["session_id"],
        "active_lane": sess["active_lane"],
        "lane_kind": resolved.kind,
        "handoff_brief": sess["summary_brief"],
        "brief_bytes": len(sess["summary_brief"].encode("utf-8")),
    }
