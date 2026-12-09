"""Deterministic MCP Policy Gateway sitting in front of all tools for every agent."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Callable
from typing import Any, TextIO

from sov_expert.pack import ExpertPack, ServerSpec, ToolSpec
from sov_expert.state import StateStore

ToolHandler = Callable[[dict[str, Any]], dict[str, Any]]

_BUILTIN_TOOLS: dict[str, ToolSpec] = {
    "expert.load_skill": ToolSpec(
        "expert.load_skill", "builtin", "pack_config",
        "Load full markdown body of a named skill from the Expert Pack.",
        {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
    ),
    "expert.memory_search": ToolSpec(
        "expert.memory_search", "builtin", "expert_memory",
        "Full-text search stored memories for this expert.",
        {
            "type": "object",
            "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
            "required": ["query"],
        },
    ),
    "expert.memory_add": ToolSpec(
        "expert.memory_add", "builtin", "expert_memory",
        "Store or update a keyed memory note for this expert.",
        {
            "type": "object",
            "properties": {
                "key": {"type": "string"},
                "content": {"type": "string"},
                "tags": {"type": "string"},
            },
            "required": ["key", "content"],
        },
    ),
    "expert.session_history": ToolSpec(
        "expert.session_history", "builtin", "expert_memory",
        "Fetch recent turns for the active session by handle.",
        {
            "type": "object",
            "properties": {"session_id": {"type": "string"}, "limit": {"type": "integer"}},
            "required": ["session_id"],
        },
    ),
}


def canonical_args_sha256(args: dict[str, Any]) -> str:
    encoded = json.dumps(args, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class McpStdioClient:
    """Minimal JSON-RPC 2.0 MCP client over line-delimited stdio."""

    def __init__(self, spec: ServerSpec) -> None:
        self.spec = spec
        self._proc: subprocess.Popen[str] | None = None
        self._req_id = 0

    def _ensure_started(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
        for k in self.spec.env_allowlist:
            if k in os.environ:
                env[k] = os.environ[k]
        self._proc = subprocess.Popen(
            list(self.spec.command),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, cwd=self.spec.cwd, env=env,
        )
        self._rpc("initialize", {"protocolVersion": "2024-11-05", "clientInfo": {"name": "sov-expert"}})
        return self._proc

    def _rpc(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.stdout is None:
            raise RuntimeError(f"MCP server {self.spec.name} is not running")
        self._req_id += 1
        req = {"jsonrpc": "2.0", "id": self._req_id, "method": method, "params": params}
        proc.stdin.write(json.dumps(req) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            err = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"MCP server {self.spec.name} closed stdout: {err.strip()}")
        resp = json.loads(line)
        if "error" in resp:
            raise RuntimeError(f"MCP server {self.spec.name} error: {resp['error']}")
        return dict(resp.get("result") or {})

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self._ensure_started()
        return self._rpc("tools/call", {"name": name, "arguments": arguments})

    def close(self) -> None:
        proc = self._proc
        self._proc = None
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


class PolicyGateway:
    """Single deterministic enforcement point for tool allowlists, audits, and confirmations."""

    def __init__(
        self, pack: ExpertPack, state: StateStore, handlers: dict[str, ToolHandler] | None = None
    ) -> None:
        self.pack = pack
        self.state = state
        self._handlers: dict[str, ToolHandler] = dict(handlers or {})
        self._mcp_clients: dict[str, McpStdioClient] = {}

    def close(self) -> None:
        for client in self._mcp_clients.values():
            client.close()
        self._mcp_clients.clear()

    def register_handler(self, tool_name: str, handler: ToolHandler) -> None:
        self._handlers[tool_name] = handler

    def _action_for(self, tool_name: str) -> str:
        if tool_name in self.pack.policy.rules:
            return self.pack.policy.rules[tool_name]
        return "allow" if tool_name in _BUILTIN_TOOLS else self.pack.policy.default_action

    def list_tools(self) -> list[dict[str, Any]]:
        specs = {**_BUILTIN_TOOLS, **self.pack.tools}
        return [
            {
                "name": s.name, "description": s.description, "data_class": s.data_class,
                "policy": act, "inputSchema": s.input_schema,
            }
            for name, s in sorted(specs.items())
            if (act := self._action_for(name)) != "deny"
        ]

    def _exec_builtin(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        if tool_name == "expert.load_skill":
            name = str(args.get("name", ""))
            return {"name": name, "body": self.pack.load_skill_body(name)}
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
            sid = str(args.get("session_id", ""))
            return {"session_id": sid, "turns": self.state.get_turns(sid, int(args.get("limit", 12)))}
        raise KeyError(f"Unknown builtin tool: {tool_name}")

    def _exec_tool(self, spec: ToolSpec, args: dict[str, Any]) -> dict[str, Any]:
        if spec.name in self._handlers:
            return self._handlers[spec.name](args)
        if spec.server == "builtin":
            return self._exec_builtin(spec.name, args)
        client = self._mcp_clients.setdefault(spec.server, McpStdioClient(self.pack.servers[spec.server]))
        return client.call_tool(spec.name, args)

    def _audit(
        self, session_id: str, lane: str, tool_name: str, data_class: str,
        decision: str, digest: str, ticket_id: str | None = None, detail: str = "",
    ) -> None:
        self.state.record_audit(
            expert_id=self.pack.expert_id, session_id=session_id, lane=lane,
            tool_name=tool_name, data_class=data_class, decision=decision,
            args_sha256=digest, ticket_id=ticket_id, detail=detail,
        )

    def call_tool(
        self, tool_name: str, args: dict[str, Any] | None, *, session_id: str,
        lane: str, confirmation_ticket_id: str | None = None,
    ) -> dict[str, Any]:
        clean_args = dict(args or {})
        digest = canonical_args_sha256(clean_args)
        spec = self.pack.tools.get(tool_name) or _BUILTIN_TOOLS.get(tool_name)
        if spec is None:
            self._audit(
                session_id, lane, tool_name, "undeclared", "DENY_UNDECLARED", digest, detail="Undeclared"
            )
            return {"ok": False, "status": "DENIED", "error": f"Undeclared tool: {tool_name}"}

        action = self._action_for(tool_name)
        if action == "deny":
            self._audit(session_id, lane, tool_name, spec.data_class, "DENIED", digest, detail="policy.yaml")
            return {"ok": False, "status": "DENIED", "error": f"Tool denied by policy: {tool_name}"}

        if action == "confirm":
            if not confirmation_ticket_id:
                arg_str = json.dumps(clean_args, sort_keys=True)[:180]
                summary = f"Confirm {tool_name} ({spec.data_class}) args={arg_str}"
                ticket = self.state.create_confirmation(
                    expert_id=self.pack.expert_id, session_id=session_id,
                    tool_name=tool_name, args_sha256=digest, summary=summary,
                )
                self._audit(session_id, lane, tool_name, spec.data_class, "REQUIRES_CONFIRMATION",
                            digest, ticket["ticket_id"], summary)
                return {
                    "ok": False, "status": "REQUIRES_CONFIRMATION", "ticket_id": ticket["ticket_id"],
                    "tool": tool_name, "args_sha256": digest, "summary": summary,
                }
            if not self.state.consume_confirmation(
                confirmation_ticket_id, expert_id=self.pack.expert_id, tool_name=tool_name, args_sha256=digest
            ):
                self._audit(session_id, lane, tool_name, spec.data_class, "CONFIRMATION_INVALID",
                            digest, confirmation_ticket_id, "Ticket invalid/unapproved/mismatched/replayed")
                return {"ok": False, "status": "CONFIRMATION_INVALID",
                        "error": "Confirmation ticket invalid, unapproved, args-mismatched, or already used"}
            decision = "ALLOWED_CONFIRMED"
        else:
            is_priv = spec.data_class in self.pack.policy.audit_classes
            decision = "ALLOWED_PRIVATE_READ" if is_priv else "ALLOWED"

        self._audit(session_id, lane, tool_name, spec.data_class, decision, digest, confirmation_ticket_id)
        return {"ok": True, "status": decision, "result": self._exec_tool(spec, clean_args)}

    def serve_mcp_stdio(
        self, *, session_id: str, lane: str, stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout
    ) -> None:
        """Serve JSON-RPC 2.0 MCP over stdio so any ACP vendor CLI talks only to this gateway."""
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
            req_id, method, params = req.get("id"), req.get("method", ""), req.get("params") or {}
            if method == "initialize":
                res: dict[str, Any] = {
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {"name": "sov-expert-gateway", "version": "0.1.0"},
                    "capabilities": {"tools": {}},
                }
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
                stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id,
                                         "error": {"code": -32601, "message": f"Unknown: {method}"}}) + "\n")
                stdout.flush()
                continue
            if req_id is not None:
                stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": res}) + "\n")
                stdout.flush()
