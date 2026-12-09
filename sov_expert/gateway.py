"""Deterministic MCP Policy Gateway (host-side Unix socket + stdio, audit + confirmations)."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import select
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any, TextIO

from sov_expert.pack import ExpertPack, ServerSpec, ToolSpec
from sov_expert.state import StateStore

ToolHandler = Callable[[dict[str, Any]], dict[str, Any]]

_BUILTIN_TOOLS: dict[str, ToolSpec] = {
    "expert.load_skill": ToolSpec(
        "expert.load_skill", "builtin", "pack_config", "Load full markdown body of a named skill.",
        {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
    ),
    "expert.memory_search": ToolSpec(
        "expert.memory_search", "builtin", "expert_memory", "Full-text search stored memories.",
        {"type": "object", "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
         "required": ["query"]},
    ),
    "expert.memory_add": ToolSpec(
        "expert.memory_add", "builtin", "expert_memory", "Store or update a keyed memory note.",
        {"type": "object", "properties": {"key": {"type": "string"}, "content": {"type": "string"},
         "tags": {"type": "string"}}, "required": ["key", "content"]},
    ),
    "expert.session_history": ToolSpec(
        "expert.session_history", "builtin", "expert_memory", "Fetch recent turns for active session.",
        {"type": "object", "properties": {"limit": {"type": "integer"}}},
    ),
}


def canonical_args(args: dict[str, Any]) -> tuple[str, str]:
    raw = json.dumps(args, sort_keys=True, separators=(",", ":"))
    return raw, hashlib.sha256(raw.encode("utf-8")).hexdigest()


def drain_stderr(stream: IO[bytes] | None, buf: deque[str]) -> None:
    if stream is None:
        return
    with contextlib.suppress(Exception):
        for raw in stream:
            buf.append(raw.decode("utf-8", errors="replace").rstrip())


def close_subprocess(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=3)
    for pipe in (proc.stdin, proc.stdout, proc.stderr):
        if pipe is not None:
            with contextlib.suppress(Exception):
                pipe.close()


def read_jsonrpc_response(
    fd: int, rbuf: bytearray, expected_id: int, timeout_s: float, stderr_buf: deque[str]
) -> dict[str, Any]:
    """Read line-delimited JSON-RPC matching expected_id via unbuffered fd + select."""
    end = time.monotonic() + timeout_s
    while True:
        nl = rbuf.find(b"\n")
        if nl != -1:
            raw = bytes(rbuf[:nl]).decode("utf-8", errors="replace").strip()
            del rbuf[: nl + 1]
            if not raw:
                continue
            msg = json.loads(raw)
            if isinstance(msg, dict) and msg.get("id") == expected_id:
                if "error" in msg:
                    raise RuntimeError(f"JSON-RPC error: {msg['error']}")
                return dict(msg.get("result") or {})
            continue
        rem = end - time.monotonic()
        if rem <= 0:
            raise TimeoutError(f"JSON-RPC timeout after {timeout_s}s: {'; '.join(stderr_buf)}")
        if select.select([fd], [], [], rem)[0]:
            chunk = os.read(fd, 4096)
            if not chunk:
                raise RuntimeError(f"Peer closed stdout: {'; '.join(stderr_buf)}")
            rbuf.extend(chunk)


def jsonrpc_err(req_id: Any, code: int, message: str) -> str:
    return json.dumps({"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}})


class McpStdioClient:
    """Minimal JSON-RPC 2.0 MCP client over stdio with stderr drain and read timeout."""

    def __init__(self, spec: ServerSpec, timeout_s: float = 30.0) -> None:
        self.spec, self.timeout_s = spec, timeout_s
        self._proc: subprocess.Popen[bytes] | None = None
        self._stderr_buf: deque[str] = deque(maxlen=50)
        self._rbuf = bytearray()
        self._req_id = 0

    def _ensure_started(self) -> subprocess.Popen[bytes]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
        for k in self.spec.env_allowlist:
            if k in os.environ:
                env[k] = os.environ[k]
        self._stderr_buf.clear()
        self._rbuf.clear()
        self._proc = subprocess.Popen(
            list(self.spec.command), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, bufsize=0, cwd=self.spec.cwd, env=env,
        )
        threading.Thread(target=drain_stderr, args=(self._proc.stderr, self._stderr_buf), daemon=True).start()
        try:
            self._rpc("initialize", {"protocolVersion": "2024-11-05", "clientInfo": {"name": "sov-expert"}})
        except Exception:
            self.close()
            raise
        return self._proc

    def _rpc(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.stdout is None:
            raise RuntimeError(f"MCP server {self.spec.name} is not running")
        self._req_id += 1
        req = {"jsonrpc": "2.0", "id": self._req_id, "method": method, "params": params}
        proc.stdin.write((json.dumps(req) + "\n").encode("utf-8"))
        proc.stdin.flush()
        return read_jsonrpc_response(
            proc.stdout.fileno(), self._rbuf, self._req_id, self.timeout_s, self._stderr_buf
        )

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self._ensure_started()
        return self._rpc("tools/call", {"name": name, "arguments": arguments})

    def close(self) -> None:
        proc, self._proc = self._proc, None
        close_subprocess(proc)


class PolicyGateway:
    """Single deterministic enforcement point for tool allowlists, audits, and confirmations."""

    def __init__(
        self, pack: ExpertPack, state: StateStore, handlers: dict[str, ToolHandler] | None = None
    ) -> None:
        self.pack, self.state = pack, state
        self._handlers: dict[str, ToolHandler] = dict(handlers or {})
        self._mcp_clients: dict[str, McpStdioClient] = {}

    def close(self) -> None:
        for client in self._mcp_clients.values():
            client.close()
        self._mcp_clients.clear()

    def _action_for(self, tool_name: str) -> str:
        if tool_name in self.pack.policy.rules:
            return self.pack.policy.rules[tool_name]
        return "allow" if tool_name in _BUILTIN_TOOLS else self.pack.policy.default_action

    def list_tools(self) -> list[dict[str, Any]]:
        specs = {**_BUILTIN_TOOLS, **self.pack.tools}
        return [
            {"name": s.name, "description": s.description, "data_class": s.data_class,
             "policy": act, "inputSchema": s.input_schema}
            for name, s in sorted(specs.items()) if (act := self._action_for(name)) != "deny"
        ]

    def _exec_builtin(self, tool_name: str, args: dict[str, Any], *, session_id: str) -> dict[str, Any]:
        if tool_name == "expert.load_skill":
            sn = str(args.get("name", ""))
            return {"name": sn, "body": self.pack.load_skill_body(sn)}
        if tool_name == "expert.memory_search":
            return {"items": self.state.search_memory(
                self.pack.expert_id, str(args.get("query", "")), int(args.get("limit", 10))
            )}
        if tool_name == "expert.memory_add":
            return {"memory": self.state.add_memory(
                self.pack.expert_id, str(args.get("key", "")),
                str(args.get("content", "")), str(args.get("tags", "")),
            )}
        if tool_name == "expert.session_history":
            if args.get("session_id") is not None and str(args["session_id"]) != session_id:
                raise PermissionError("Cross-session history read is forbidden")
            turns = self.state.get_turns(
                session_id, int(args.get("limit", 12)), expected_expert_id=self.pack.expert_id
            )
            return {"session_id": session_id, "turns": turns}
        raise KeyError(f"Unknown builtin tool: {tool_name}")

    def _exec_tool(self, spec: ToolSpec, args: dict[str, Any], *, session_id: str) -> dict[str, Any]:
        if spec.name in self._handlers:
            return self._handlers[spec.name](args)
        if spec.server == "builtin":
            return self._exec_builtin(spec.name, args, session_id=session_id)
        client = self._mcp_clients.setdefault(spec.server, McpStdioClient(self.pack.servers[spec.server]))
        return client.call_tool(spec.name, args)

    def _audit(
        self, session_id: str, lane: str, tool_name: str, data_class: str,
        decision: str, digest: str, ticket_id: str | None = None, detail: str = "",
    ) -> None:
        self.state.record_audit(
            expert_id=self.pack.expert_id, session_id=session_id, lane=lane, tool_name=tool_name,
            data_class=data_class, decision=decision, args_sha256=digest,
            ticket_id=ticket_id, detail=detail,
        )

    def call_tool(
        self, tool_name: str, args: dict[str, Any] | None, *, session_id: str,
        lane: str, confirmation_ticket_id: str | None = None,
    ) -> dict[str, Any]:
        self.state.get_session(session_id, expected_expert_id=self.pack.expert_id)
        clean_args = dict(args or {})
        args_json, digest = canonical_args(clean_args)
        spec = self.pack.tools.get(tool_name) or _BUILTIN_TOOLS.get(tool_name)
        if spec is None:
            self._audit(session_id, lane, tool_name, "undeclared", "DENY_UNDECLARED", digest)
            return {"ok": False, "status": "DENIED", "error": f"Undeclared tool: {tool_name}"}

        action = self._action_for(tool_name)
        if action == "deny":
            self._audit(session_id, lane, tool_name, spec.data_class, "DENIED", digest, detail="policy.yaml")
            return {"ok": False, "status": "DENIED", "error": f"Tool denied by policy: {tool_name}"}

        used_ticket: str | None = None
        if action == "confirm":
            if not confirmation_ticket_id:
                summary = f"Confirm {tool_name} ({spec.data_class}) args={args_json[:180]}"
                ticket = self.state.create_confirmation(
                    expert_id=self.pack.expert_id, session_id=session_id, tool_name=tool_name,
                    args_json=args_json, args_sha256=digest, summary=summary,
                )
                self._audit(session_id, lane, tool_name, spec.data_class, "REQUIRES_CONFIRMATION",
                            digest, ticket["ticket_id"], summary)
                return {
                    "ok": False, "status": "REQUIRES_CONFIRMATION", "ticket_id": ticket["ticket_id"],
                    "tool": tool_name, "args": clean_args, "args_sha256": digest, "summary": summary,
                }
            if not self.state.consume_confirmation(
                confirmation_ticket_id, expert_id=self.pack.expert_id, session_id=session_id,
                tool_name=tool_name, args_sha256=digest,
            ):
                self._audit(session_id, lane, tool_name, spec.data_class, "CONFIRMATION_INVALID",
                            digest, confirmation_ticket_id, "Invalid/expired/mismatched/replayed ticket")
                return {"ok": False, "status": "CONFIRMATION_INVALID",
                        "error": "Ticket invalid, expired, wrong session/args, or already used"}
            used_ticket, decision = confirmation_ticket_id, "ALLOWED_CONFIRMED"
        else:
            priv = spec.data_class in self.pack.policy.audit_classes
            decision = "ALLOWED_PRIVATE_READ" if priv else "ALLOWED"

        self._audit(session_id, lane, tool_name, spec.data_class, decision, digest, used_ticket)
        try:
            result = self._exec_tool(spec, clean_args, session_id=session_id)
        except Exception as exc:  # noqa: BLE001
            self._audit(session_id, lane, tool_name, spec.data_class, "EXECUTION_FAILED",
                        digest, used_ticket, str(exc)[:300])
            return {"ok": False, "status": "EXECUTION_FAILED", "error": str(exc)}
        return {"ok": True, "status": decision, "result": result}

    def handle_mcp_request(self, raw_line: str, *, session_id: str, lane: str) -> str | None:
        try:
            req = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            return jsonrpc_err(None, -32700, str(exc))
        if not isinstance(req, dict):
            return jsonrpc_err(None, -32600, "Invalid Request")
        req_id = req.get("id")
        if req_id is None:
            return None
        method = str(req.get("method", ""))
        raw_params = req.get("params")
        params: dict[str, Any] = raw_params if isinstance(raw_params, dict) else {}
        if method == "initialize":
            res: dict[str, Any] = {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "sov-expert-gateway", "version": "0.1.0"},
                "capabilities": {"tools": {}},
            }
        elif method == "ping":
            res = {}
        elif method == "tools/list":
            res = {"tools": self.list_tools()}
        elif method == "tools/call":
            targs = dict(params.get("arguments") or {})
            ticket = targs.pop("_confirmation_ticket_id", None)
            out = self.call_tool(
                str(params.get("name", "")), targs, session_id=session_id, lane=lane,
                confirmation_ticket_id=str(ticket) if ticket else None,
            )
            res = {
                "content": [{"type": "text", "text": json.dumps(out, sort_keys=True)}],
                "isError": not out.get("ok", False), "structuredContent": out,
            }
        else:
            return jsonrpc_err(req_id, -32601, f"Unknown method: {method}")
        return json.dumps({"jsonrpc": "2.0", "id": req_id, "result": res})

    def serve_mcp_stdio(
        self, *, session_id: str, lane: str, stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout
    ) -> None:
        for raw_line in stdin:
            if not raw_line.strip():
                continue
            reply = self.handle_mcp_request(raw_line.strip(), session_id=session_id, lane=lane)
            if reply is not None:
                stdout.write(reply + "\n")
                stdout.flush()


class GatewayUnixServer:
    """Host-side Unix socket MCP gateway so sandboxed agents NEVER see state DB or secrets."""

    def __init__(self, gateway: PolicyGateway, sock_path: Path, *, session_id: str, lane: str) -> None:
        self.gateway, self.sock_path, self.session_id, self.lane = gateway, sock_path, session_id, lane
        self._stop = threading.Event()
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        if sock_path.exists():
            sock_path.unlink()
        self._sock.bind(str(sock_path))
        os.chmod(sock_path, 0o600)
        self._sock.listen(8)
        self._sock.settimeout(0.2)
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle_conn, args=(conn,), daemon=True).start()

    def _handle_conn(self, conn: socket.socket) -> None:
        with conn, conn.makefile("r", encoding="utf-8") as r, conn.makefile("w", encoding="utf-8") as w:
            for line in r:
                if line.strip():
                    reply = self.gateway.handle_mcp_request(
                        line.strip(), session_id=self.session_id, lane=self.lane
                    )
                    if reply is not None:
                        w.write(reply + "\n")
                        w.flush()

    def close(self) -> None:
        self._stop.set()
        with contextlib.suppress(OSError):
            self._sock.close()
        self._thread.join(timeout=2)
        if self.sock_path.exists():
            with contextlib.suppress(OSError):
                self.sock_path.unlink()
