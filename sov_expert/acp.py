"""Unified ACP v1 protocol layer, local bounded loop, and end-to-end lane handoff."""

from __future__ import annotations

import contextlib
import json
import subprocess
import sys
import threading
import urllib.request
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any, TextIO

from sov_expert.config import LocalBrokerConfig, RouterConfig
from sov_expert.gateway import PolicyGateway
from sov_expert.pack import ExpertPack
from sov_expert.rpc import close_subprocess, drain_stderr, jsonrpc_err, read_jsonrpc_response
from sov_expert.state import StateStore

CompletionFn = Callable[[list[dict[str, Any]], list[dict[str, Any]]], dict[str, Any]]
ACP_PROTOCOL_VERSION = 1


def _openai_chat_completion(
    broker: LocalBrokerConfig, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
) -> dict[str, Any]:
    url = broker.base_url.rstrip("/") + "/v1/chat/completions"
    openai_tools = [
        {"type": "function",
         "function": {"name": t["name"], "description": t["description"], "parameters": t["inputSchema"]}}
        for t in tools
    ]
    payload: dict[str, Any] = {"model": broker.model, "messages": messages, "temperature": 0.2}
    if openai_tools:
        payload["tools"] = openai_tools
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=broker.timeout_s) as resp:
        return dict(json.loads(resp.read().decode("utf-8"))["choices"][0]["message"])


def _extract_prompt_text(params: dict[str, Any]) -> str:
    blocks = params.get("prompt")
    if isinstance(blocks, list):
        parts = [str(b.get("text", "")) for b in blocks if isinstance(b, dict) and b.get("type") == "text"]
        if parts:
            return "\n".join(parts)
    if "message" in params:
        return str(params["message"])
    raise ValueError("session/prompt requires ACP 'prompt' content blocks")


class LocalAcpAgent:
    """Minimal bounded tool-calling loop behind standard ACP v1 JSON-RPC."""

    def __init__(
        self, *, pack: ExpertPack, state: StateStore, gateway: PolicyGateway,
        broker: LocalBrokerConfig, lane_id: str = "local-default",
        completion_fn: CompletionFn | None = None,
    ) -> None:
        self.pack, self.state, self.gateway = pack, state, gateway
        self.broker, self.lane_id = broker, lane_id
        self._complete: CompletionFn = completion_fn or (
            lambda msgs, tools: _openai_chat_completion(self.broker, msgs, tools)
        )

    def handle_rpc(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method == "initialize":
            return {
                "protocolVersion": ACP_PROTOCOL_VERSION,
                "agentInfo": {"name": "sov-expert-local", "version": "0.1.0"},
                "agentCapabilities": {"loadSession": True, "mcpCapabilities": {"stdio": True}},
            }
        if method == "session/new":
            sid = params.get("sessionId")
            sess = (
                self.state.get_session(str(sid), expected_expert_id=self.pack.expert_id) if sid
                else self.state.create_session(
                    self.pack.expert_id, self.lane_id, pack_sha256=self.pack.pack_sha256
                )
            )
            return {"sessionId": sess["session_id"]}
        if method == "session/prompt":
            return self.run_turn(
                session_id=str(params["sessionId"]), message=_extract_prompt_text(params),
                confirmation_ticket_id=params.get("confirmationTicketId"),
            )
        if method in ("session/cancel", "session/close"):
            return {"ok": True}
        raise ValueError(f"Unknown ACP method: {method}")

    def run_turn(
        self, *, session_id: str, message: str, confirmation_ticket_id: str | None = None
    ) -> dict[str, Any]:
        sess = self.state.get_session(session_id, expected_expert_id=self.pack.expert_id)
        self.state.append_turn(session_id, "user", self.lane_id, message)
        sys_parts = [self.pack.index_text]
        if brief := (sess.get("summary_brief") or ""):
            sys_parts.append(f"## Active Session Handoff Brief\n{brief}")
        messages: list[dict[str, Any]] = [{"role": "system", "content": "\n\n".join(sys_parts)}]
        for turn in self.state.get_turns(session_id, limit=8, expected_expert_id=self.pack.expert_id):
            if turn["role"] in ("user", "assistant"):
                messages.append({"role": turn["role"], "content": turn["content"]})

        tools, executed, pending = self.gateway.list_tools(), [], None
        reply, ticket = "", confirmation_ticket_id
        for _ in range(self.broker.max_tool_steps):
            msg = self._complete(messages, tools)
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                reply = str(msg.get("content") or "")
                break
            messages.append(msg)
            stop = False
            for tc in tool_calls:
                fn = tc.get("function") or {}
                tname, raw_args = str(fn.get("name", "")), fn.get("arguments", "{}")
                try:
                    targs = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
                except (json.JSONDecodeError, TypeError) as exc:
                    outcome: dict[str, Any] = {"ok": False, "status": "BAD_ARGS", "error": str(exc)}
                    targs = {}
                else:
                    outcome = self.gateway.call_tool(
                        tname, targs, session_id=session_id, lane=self.lane_id,
                        confirmation_ticket_id=ticket,
                    )
                    if outcome.get("status") in ("ALLOWED_CONFIRMED", "CONFIRMATION_INVALID"):
                        ticket = None
                executed.append({"tool": tname, "args": targs, "outcome": outcome})
                messages.append({"role": "tool", "tool_call_id": str(tc.get("id", "call_0")),
                                 "content": json.dumps(outcome, sort_keys=True)})
                if outcome.get("status") == "REQUIRES_CONFIRMATION":
                    pending = outcome
                    reply = f"Confirmation required ({outcome['ticket_id']}): {outcome['summary']}"
                    stop = True
                    break
            if stop:
                break
        else:
            reply = f"Stopped after max_tool_steps={self.broker.max_tool_steps} without final answer."

        self.state.append_turn(session_id, "assistant", self.lane_id, reply, executed)
        return {
            "sessionId": session_id, "stopReason": "end_turn", "lane": self.lane_id,
            "reply": reply, "tool_calls": executed, "pending_confirmation": pending,
        }

    def serve_stdio(self, stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout) -> None:
        for raw_line in stdin:
            if not raw_line.strip():
                continue
            try:
                req = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                stdout.write(jsonrpc_err(None, -32700, str(exc)) + "\n")
                stdout.flush()
                continue
            if not isinstance(req, dict):
                stdout.write(jsonrpc_err(None, -32600, "Invalid Request") + "\n")
                stdout.flush()
                continue
            req_id = req.get("id")
            if req_id is None:
                continue
            try:
                method = str(req.get("method", ""))
                params = dict(req.get("params") or {})
                res = self.handle_rpc(method, params)
                if method == "session/prompt" and res.get("reply"):
                    note = {
                        "jsonrpc": "2.0", "method": "session/update",
                        "params": {"sessionId": res.get("sessionId"), "update": {
                            "sessionUpdate": "agent_message_chunk",
                            "content": {"type": "text", "text": str(res["reply"])},
                        }},
                    }
                    stdout.write(json.dumps(note) + "\n")
                out = json.dumps({"jsonrpc": "2.0", "id": req_id, "result": res})
            except Exception as exc:  # noqa: BLE001
                out = jsonrpc_err(req_id, -32000, str(exc))
            stdout.write(out + "\n")
            stdout.flush()


class AcpSubprocessClient:
    """Standard ACP v1 client over stdio with stderr drain, chunk accumulation, and timeouts."""

    def __init__(self, proc: subprocess.Popen[bytes], timeout_s: float = 120.0) -> None:
        self._proc, self.timeout_s, self._req_id = proc, timeout_s, 0
        self._stderr_buf: deque[str] = deque(maxlen=50)
        self._rbuf = bytearray()
        threading.Thread(target=drain_stderr, args=(proc.stderr, self._stderr_buf), daemon=True).start()

    def _reject_agent_request(self, req: dict[str, Any]) -> None:
        if self._proc.stdin is None:
            return
        reply = jsonrpc_err(req.get("id"), -32601, f"Client denied agent request: {req.get('method')}")
        self._proc.stdin.write((reply + "\n").encode("utf-8"))
        self._proc.stdin.flush()

    def rpc(
        self, method: str, params: dict[str, Any] | None = None, *, chunks: list[str] | None = None
    ) -> dict[str, Any]:
        if self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("ACP subprocess pipes unavailable")
        self._req_id += 1
        req = {"jsonrpc": "2.0", "id": self._req_id, "method": method, "params": params or {}}
        self._proc.stdin.write((json.dumps(req) + "\n").encode("utf-8"))
        self._proc.stdin.flush()
        return read_jsonrpc_response(
            self._proc.stdout.fileno(), self._rbuf, self._req_id, self.timeout_s, self._stderr_buf,
            chunks=chunks, on_agent_request=self._reject_agent_request,
        )

    def initialize(self) -> dict[str, Any]:
        info = {"name": "sov-expert", "version": "0.1.0"}
        return self.rpc("initialize", {"protocolVersion": ACP_PROTOCOL_VERSION, "clientInfo": info})

    def new_session(
        self, *, cwd: str = "/work", mcp_servers: list[dict[str, object]] | None = None
    ) -> dict[str, Any]:
        return self.rpc("session/new", {"cwd": cwd, "mcpServers": mcp_servers or []})

    def prompt(
        self, session_id: str, text: str, *, handoff_brief: str = "",
        confirmation_ticket_id: str | None = None,
    ) -> dict[str, Any]:
        blocks: list[dict[str, str]] = []
        if handoff_brief:
            blocks.append({"type": "text", "text": f"[Session Handoff Brief]\n{handoff_brief}"})
        blocks.append({"type": "text", "text": text})
        params: dict[str, Any] = {"sessionId": session_id, "prompt": blocks}
        if confirmation_ticket_id:
            params["confirmationTicketId"] = confirmation_ticket_id
        chunks: list[str] = []
        res = self.rpc("session/prompt", params, chunks=chunks)
        if chunks and "reply" not in res:
            res["reply"] = "".join(chunks)
        return res

    def close(self) -> None:
        if self._proc.poll() is None:
            with contextlib.suppress(Exception):
                self.rpc("session/close")
        close_subprocess(self._proc)


def run_session_turn(
    *, pack: ExpertPack, state: StateStore, gateway: PolicyGateway, router: RouterConfig,
    session_id: str, message: str, confirmation_ticket_id: str | None = None,
    ro_files: tuple[Path, ...] = (), allowed_ro_roots: tuple[Path, ...] = (),
) -> dict[str, Any]:
    """Run one turn on whichever lane (local or sandboxed subscription) is active on the session."""
    from sov_expert.sandbox import SandboxedAcpHost

    sess = state.get_session(session_id, expected_expert_id=pack.expert_id)
    resolved = router.resolve(sess["active_lane"])
    if resolved.kind == "local" and resolved.local is not None:
        agent = LocalAcpAgent(
            pack=pack, state=state, gateway=gateway, broker=resolved.local, lane_id=resolved.lane_id
        )
        return agent.run_turn(
            session_id=session_id, message=message, confirmation_ticket_id=confirmation_ticket_id
        )
    if resolved.kind == "subscription":
        host = SandboxedAcpHost(router)
        client, mcp_entry = host.launch_subscription(
            resolved.lane_id, gateway=gateway, session_id=session_id,
            ro_files=ro_files, allowed_ro_roots=allowed_ro_roots,
        )
        try:
            client.initialize()
            peer_sid = str(client.new_session(mcp_servers=[mcp_entry]).get("sessionId") or session_id)
            state.append_turn(session_id, "user", resolved.lane_id, message)
            out = client.prompt(
                peer_sid, message, handoff_brief=str(sess.get("summary_brief") or ""),
                confirmation_ticket_id=confirmation_ticket_id,
            )
            state.append_turn(
                session_id, "assistant", resolved.lane_id,
                str(out.get("reply") or ""), out.get("tool_calls"),
            )
            return {"sessionId": session_id, "lane": resolved.lane_id, **out}
        finally:
            client.close()
            host.cleanup()
    raise RuntimeError(f"Unsupported interactive lane kind: {resolved.kind}")


def switch_session_lane(
    state: StateStore, router: RouterConfig, session_id: str, target_tier_or_lane: str,
    *, pack: ExpertPack | None = None, gateway: PolicyGateway | None = None,
    handshake: bool = False, ro_files: tuple[Path, ...] = (), allowed_ro_roots: tuple[Path, ...] = (),
) -> dict[str, Any]:
    """Validate target lane, persist compact handoff brief, and optionally verify ACP handshake."""
    resolved = router.resolve(target_tier_or_lane)
    brief = state.build_handoff_brief(session_id)
    result: dict[str, Any] = {
        "session_id": session_id, "active_lane": resolved.lane_id,
        "lane_kind": resolved.kind, "handoff_brief": brief,
        "brief_bytes": len(brief.encode("utf-8")), "handshake_ok": False,
    }
    if handshake and resolved.kind == "subscription" and pack is not None and gateway is not None:
        from sov_expert.sandbox import SandboxedAcpHost

        host = SandboxedAcpHost(router)
        client, mcp_entry = host.launch_subscription(
            resolved.lane_id, gateway=gateway, session_id=session_id,
            ro_files=ro_files, allowed_ro_roots=allowed_ro_roots,
        )
        try:
            init = client.initialize()
            new_s = client.new_session(mcp_servers=[mcp_entry])
            result["handshake_ok"] = True
            result["peer_protocol_version"] = init.get("protocolVersion")
            result["peer_session_id"] = new_s.get("sessionId")
        finally:
            client.close()
            host.cleanup()
    state.update_session_lane(session_id, resolved.lane_id)
    return result
