"""Unified ACP v1 protocol layer, local bounded loop, and end-to-end lane handoff."""

from __future__ import annotations

import contextlib
import json
import subprocess
import sys
import threading
import urllib.parse
import urllib.request
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any, TextIO

from sov_expert.config import LocalBrokerConfig, RouterConfig
from sov_expert.gateway import PolicyGateway
from sov_expert.pack import ExpertPack
from sov_expert.rpc import close_subprocess, drain_stderr, jsonrpc_err, send_and_read_rpc
from sov_expert.state import StateStore

CompletionFn = Callable[[list[dict[str, Any]], list[dict[str, Any]]], dict[str, Any]]
ACP_PROTOCOL_VERSION = 1
_MAX_REPLAY_RESULT_CHARS = 1200
_MAX_REPLAY_TOOLS_PER_TURN = 16
_MAX_REPLAY_TOTAL_CHARS = 16000


def _compact_tool_outcome(outcome: Any, max_chars: int = _MAX_REPLAY_RESULT_CHARS) -> str:
    raw = json.dumps(outcome, sort_keys=True, separators=(",", ":"))
    if len(raw) <= max_chars:
        return raw
    summary: dict[str, Any] = {"truncated": True, "preview": raw[: max(64, max_chars - 120)]}
    if isinstance(outcome, dict):
        for key in ("ok", "status", "changeset_id", "error"):
            if key in outcome:
                summary[key] = outcome[key]
    return json.dumps(summary, sort_keys=True, separators=(",", ":"))


def _replay_assistant_turn(
    turn: dict[str, Any], remaining_budget: int
) -> tuple[list[dict[str, Any]], int]:
    out: list[dict[str, Any]] = []
    tid = turn.get("id", 0)
    raw_calls = turn.get("tool_calls") or []
    valid = [
        tc
        for tc in raw_calls[:_MAX_REPLAY_TOOLS_PER_TURN]
        if isinstance(tc, dict)
        and isinstance(tc.get("tool"), str)
        and tc["tool"]
        and isinstance(tc.get("args", {}), dict)
    ]
    if valid and remaining_budget > 0:
        api_calls: list[dict[str, Any]] = []
        tool_msgs: list[dict[str, Any]] = []
        for idx, tc in enumerate(valid):
            call_id = f"hist_{tid}_{idx}"
            payload = _compact_tool_outcome(tc.get("outcome"))
            if len(payload) > remaining_budget:
                break
            remaining_budget -= len(payload)
            api_calls.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": tc["tool"],
                        "arguments": json.dumps(tc.get("args") or {}, sort_keys=True),
                    },
                }
            )
            tool_msgs.append({"role": "tool", "tool_call_id": call_id, "content": payload})
        if api_calls:
            out.append({"role": "assistant", "content": "", "tool_calls": api_calls})
            out.extend(tool_msgs)
    content = str(turn.get("content") or "")
    if content or not out:
        out.append({"role": "assistant", "content": content})
    return out, remaining_budget


def _replay_history_messages(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Replay bounded user/assistant/tool history cleanly so local models preserve tool behavior."""
    start = next((i for i, t in enumerate(turns) if t.get("role") == "user"), len(turns))
    messages: list[dict[str, Any]] = []
    budget = _MAX_REPLAY_TOTAL_CHARS
    for turn in turns[start:]:
        role = turn.get("role")
        if role == "user":
            messages.append({"role": "user", "content": str(turn.get("content") or "")})
        elif role == "assistant":
            replayed, budget = _replay_assistant_turn(turn, budget)
            messages.extend(replayed)
    return messages


def _chat_completions_url(base_url: str) -> str:
    parsed = urllib.parse.urlsplit(base_url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Invalid local broker base_url: {base_url!r}")
    path = parsed.path.rstrip("/")
    if path.endswith("/chat/completions"):
        new_path = path
    elif path.endswith("/v1"):
        new_path = f"{path}/chat/completions"
    else:
        new_path = f"{path}/v1/chat/completions"
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, new_path, parsed.query, ""))


def _openai_chat_completion(
    broker: LocalBrokerConfig, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
) -> dict[str, Any]:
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
        **({"tools": openai_tools} if openai_tools else {}),
    }
    req = urllib.request.Request(
        _chat_completions_url(broker.base_url),
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=broker.timeout_s) as resp:
        return dict(json.loads(resp.read().decode())["choices"][0]["message"])


def _extract_prompt_text(params: dict[str, Any]) -> str:
    if isinstance(blocks := params.get("prompt"), list):
        parts = [
            str(b.get("text", ""))
            for b in blocks
            if isinstance(b, dict) and b.get("type") == "text"
        ]
        if parts:
            return "\n".join(parts)
    if "message" in params:
        return str(params["message"])
    raise ValueError("session/prompt requires ACP 'prompt' content blocks")


class LocalAcpAgent:
    """Minimal bounded tool-calling loop behind standard ACP v1 JSON-RPC."""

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
        self.pack, self.state, self.gateway = pack, state, gateway
        self.broker, self.lane_id = broker, lane_id
        self._complete: CompletionFn = completion_fn or (
            lambda msgs, tools: _openai_chat_completion(self.broker, msgs, tools)
        )

    def handle_rpc(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method == "initialize":
            return {
                "protocolVersion": ACP_PROTOCOL_VERSION,
                "agentInfo": {"name": "sov-expert-local", "version": "0.1.1"},
                "agentCapabilities": {"loadSession": True, "mcpCapabilities": {"stdio": True}},
            }
        if method == "session/new":
            sid = params.get("sessionId")
            sess = (
                self.state.get_session(str(sid), expected_expert_id=self.pack.expert_id)
                if sid
                else self.state.create_session(
                    self.pack.expert_id, self.lane_id, pack_sha256=self.pack.pack_sha256
                )
            )
            return {"sessionId": sess["session_id"]}
        if method == "session/prompt":
            return self.run_turn(
                session_id=str(params["sessionId"]),
                message=_extract_prompt_text(params),
                confirmation_ticket_id=params.get("confirmationTicketId"),
            )
        if method in ("session/cancel", "session/close"):
            return {"ok": True}
        raise ValueError(f"Unknown ACP method: {method}")

    def _exec_model_tool_call(
        self, tc: dict[str, Any], session_id: str, ticket: str | None
    ) -> tuple[str, dict[str, Any], dict[str, Any], str | None]:
        fn = tc.get("function") or {}
        tname = str(fn.get("name", ""))
        raw_args = fn.get("arguments", "{}")
        try:
            parsed = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args or {})
            if not isinstance(parsed, dict):
                raise TypeError("tool arguments must be a JSON object")
            targs = parsed
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            return tname, {}, {"ok": False, "status": "BAD_ARGS", "error": str(exc)}, ticket
        outcome = self.gateway.call_tool(
            tname, targs, session_id=session_id, lane=self.lane_id, confirmation_ticket_id=ticket
        )
        next_ticket = (
            None
            if outcome.get("status") in ("ALLOWED_CONFIRMED", "CONFIRMATION_INVALID")
            else ticket
        )
        return tname, targs, outcome, next_ticket

    def _run_tool_batch(
        self,
        tool_calls: list[dict[str, Any]],
        session_id: str,
        ticket: str | None,
        messages: list[dict[str, Any]],
        executed: list[dict[str, Any]],
    ) -> tuple[dict[str, Any] | None, str, str | None]:
        for tc in tool_calls:
            tname, targs, outcome, ticket = self._exec_model_tool_call(tc, session_id, ticket)
            executed.append({"tool": tname, "args": targs, "outcome": outcome})
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": str(tc.get("id", "call_0")),
                    "content": json.dumps(outcome, sort_keys=True),
                }
            )
            if outcome.get("status") == "REQUIRES_CONFIRMATION":
                reply = f"Confirmation required ({outcome['ticket_id']}): {outcome['summary']}"
                return outcome, reply, ticket
        return None, "", ticket

    def run_turn(
        self, *, session_id: str, message: str, confirmation_ticket_id: str | None = None
    ) -> dict[str, Any]:
        sess = self.state.get_session(session_id, expected_expert_id=self.pack.expert_id)
        self.state.append_turn(session_id, "user", self.lane_id, message)
        sys_parts = [self.pack.index_text]
        if sess.get("summary_brief"):
            sys_parts.append(f"## Active Session Handoff Brief\n{sess['summary_brief']}")
        messages: list[dict[str, Any]] = [{"role": "system", "content": "\n\n".join(sys_parts)}]
        recent_turns = self.state.get_turns(
            session_id, limit=8, expected_expert_id=self.pack.expert_id
        )
        messages.extend(_replay_history_messages(recent_turns))
        tools = self.gateway.list_tools()
        executed: list[dict[str, Any]] = []
        pending: dict[str, Any] | None = None
        reply = ""
        ticket = confirmation_ticket_id
        for _ in range(self.broker.max_tool_steps):
            msg = self._complete(messages, tools)
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                reply = str(msg.get("content") or "")
                break
            messages.append(
                {
                    "role": "assistant",
                    "content": str(msg.get("content") or ""),
                    "tool_calls": tool_calls,
                }
            )
            pending, reply, ticket = self._run_tool_batch(
                tool_calls, session_id, ticket, messages, executed
            )
            if pending is not None:
                break
        else:
            reply = (
                f"Stopped after max_tool_steps={self.broker.max_tool_steps} without final answer."
            )
        self.state.append_turn(session_id, "assistant", self.lane_id, reply, executed)
        return {
            "sessionId": session_id,
            "stopReason": "end_turn",
            "lane": self.lane_id,
            "reply": reply,
            "tool_calls": executed,
            "pending_confirmation": pending,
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
            if (req_id := req.get("id")) is None:
                continue
            try:
                method, params = str(req.get("method", "")), dict(req.get("params") or {})
                res = self.handle_rpc(method, params)
                if method == "session/prompt" and res.get("reply"):
                    stdout.write(
                        json.dumps(
                            {
                                "jsonrpc": "2.0",
                                "method": "session/update",
                                "params": {
                                    "sessionId": res.get("sessionId"),
                                    "update": {
                                        "sessionUpdate": "agent_message_chunk",
                                        "content": {"type": "text", "text": str(res["reply"])},
                                    },
                                },
                            }
                        )
                        + "\n"
                    )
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
        threading.Thread(
            target=drain_stderr, args=(proc.stderr, self._stderr_buf), daemon=True
        ).start()

    def _reject_agent_request(self, req: dict[str, Any]) -> None:
        if self._proc.stdin is not None:
            self._proc.stdin.write(
                (jsonrpc_err(req.get("id"), -32601, "Client denied agent request") + "\n").encode()
            )
            self._proc.stdin.flush()

    def rpc(
        self, method: str, params: dict[str, Any] | None = None, *, chunks: list[str] | None = None
    ) -> dict[str, Any]:
        self._req_id += 1
        return send_and_read_rpc(
            self._proc,
            self._req_id,
            method,
            params or {},
            self._rbuf,
            self.timeout_s,
            self._stderr_buf,
            chunks=chunks,
            on_agent_request=self._reject_agent_request,
        )

    def initialize(self) -> dict[str, Any]:
        info = {"name": "sov-expert", "version": "0.1.1"}
        return self.rpc("initialize", {"protocolVersion": ACP_PROTOCOL_VERSION, "clientInfo": info})

    def new_session(
        self, *, cwd: str = "/work", mcp_servers: list[dict[str, object]] | None = None
    ) -> dict[str, Any]:
        return self.rpc("session/new", {"cwd": cwd, "mcpServers": mcp_servers or []})

    def prompt(
        self,
        session_id: str,
        text: str,
        *,
        handoff_brief: str = "",
        confirmation_ticket_id: str | None = None,
    ) -> dict[str, Any]:
        blocks = (
            [{"type": "text", "text": f"[Session Handoff Brief]\n{handoff_brief}"}]
            if handoff_brief
            else []
        )
        blocks.append({"type": "text", "text": text})
        params: dict[str, Any] = {
            "sessionId": session_id,
            "prompt": blocks,
            **({"confirmationTicketId": confirmation_ticket_id} if confirmation_ticket_id else {}),
        }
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


def _run_sandboxed_turn(
    *,
    state: StateStore,
    gateway: PolicyGateway,
    router: RouterConfig,
    lane_id: str,
    session_id: str,
    message: str,
    brief: str,
    confirmation_ticket_id: str | None,
    ro_files: tuple[Path, ...],
    allowed_ro_roots: tuple[Path, ...],
) -> dict[str, Any]:
    from sov_expert.sandbox import SandboxedAcpHost

    host = SandboxedAcpHost(router)
    client, mcp_entry = host.launch_subscription(
        lane_id,
        gateway=gateway,
        session_id=session_id,
        ro_files=ro_files,
        allowed_ro_roots=allowed_ro_roots,
    )
    try:
        client.initialize()
        peer_sid = str(client.new_session(mcp_servers=[mcp_entry]).get("sessionId") or session_id)
        state.append_turn(session_id, "user", lane_id, message)
        out = client.prompt(
            peer_sid, message, handoff_brief=brief, confirmation_ticket_id=confirmation_ticket_id
        )
        state.append_turn(
            session_id, "assistant", lane_id, str(out.get("reply") or ""), out.get("tool_calls")
        )
        return {"sessionId": session_id, "lane": lane_id, **out}
    finally:
        client.close()
        host.cleanup()


def run_session_turn(
    *,
    pack: ExpertPack,
    state: StateStore,
    gateway: PolicyGateway,
    router: RouterConfig,
    session_id: str,
    message: str,
    confirmation_ticket_id: str | None = None,
    ro_files: tuple[Path, ...] = (),
    allowed_ro_roots: tuple[Path, ...] = (),
) -> dict[str, Any]:
    sess = state.get_session(session_id, expected_expert_id=pack.expert_id)
    resolved = router.resolve(sess["active_lane"])
    if resolved.kind == "local" and resolved.local is not None:
        return LocalAcpAgent(
            pack=pack, state=state, gateway=gateway, broker=resolved.local, lane_id=resolved.lane_id
        ).run_turn(
            session_id=session_id, message=message, confirmation_ticket_id=confirmation_ticket_id
        )
    if resolved.kind == "subscription":
        return _run_sandboxed_turn(
            state=state,
            gateway=gateway,
            router=router,
            lane_id=resolved.lane_id,
            session_id=session_id,
            message=message,
            brief=str(sess.get("summary_brief") or ""),
            confirmation_ticket_id=confirmation_ticket_id,
            ro_files=ro_files,
            allowed_ro_roots=allowed_ro_roots,
        )
    raise RuntimeError(f"Unsupported interactive lane kind: {resolved.kind}")


def switch_session_lane(
    state: StateStore,
    router: RouterConfig,
    session_id: str,
    target_tier_or_lane: str,
    *,
    pack: ExpertPack | None = None,
    gateway: PolicyGateway | None = None,
    handshake: bool = False,
    ro_files: tuple[Path, ...] = (),
    allowed_ro_roots: tuple[Path, ...] = (),
) -> dict[str, Any]:
    """Validate target lane, persist compact handoff brief, and optionally verify ACP handshake."""
    resolved, brief = router.resolve(target_tier_or_lane), state.build_handoff_brief(session_id)
    result: dict[str, Any] = {
        "session_id": session_id,
        "active_lane": resolved.lane_id,
        "lane_kind": resolved.kind,
        "handoff_brief": brief,
        "brief_bytes": len(brief.encode()),
        "handshake_ok": False,
    }
    if handshake and resolved.kind == "subscription" and pack is not None and gateway is not None:
        from sov_expert.sandbox import SandboxedAcpHost

        host = SandboxedAcpHost(router)
        client, mcp_entry = host.launch_subscription(
            resolved.lane_id,
            gateway=gateway,
            session_id=session_id,
            ro_files=ro_files,
            allowed_ro_roots=allowed_ro_roots,
        )
        try:
            init, new_s = client.initialize(), client.new_session(mcp_servers=[mcp_entry])
            result.update(
                handshake_ok=True,
                peer_protocol_version=init.get("protocolVersion"),
                peer_session_id=new_s.get("sessionId"),
            )
        finally:
            client.close()
            host.cleanup()
    state.update_session_lane(session_id, resolved.lane_id)
    return result
