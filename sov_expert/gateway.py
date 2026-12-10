"""Deterministic MCP Policy Gateway (host-side Unix socket + stdio, audit + confirmations)."""

from __future__ import annotations

import contextlib
import hashlib
import json
import socket
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, TextIO

from sov_expert.pack import ExpertPack, PackValidationError, ToolSpec
from sov_expert.rpc import McpStdioClient, UnixSocketServer, jsonrpc_err
from sov_expert.state import StateStore

ToolHandler = Callable[[dict[str, Any]], dict[str, Any]]
ChangesetVerifier = Callable[[str, str], bool]

_BUILTIN_TOOLS: dict[str, ToolSpec] = {
    "expert.load_skill": ToolSpec(
        "expert.load_skill",
        "builtin",
        "pack_config",
        "Load full markdown body of a named skill.",
        {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
    ),
    "expert.memory_search": ToolSpec(
        "expert.memory_search",
        "builtin",
        "expert_memory",
        "Full-text search stored memories.",
        {
            "type": "object",
            "required": ["query"],
            "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
        },
    ),
    "expert.memory_add": ToolSpec(
        "expert.memory_add",
        "builtin",
        "expert_memory",
        "Store or update a keyed memory note.",
        {
            "type": "object",
            "required": ["key", "content"],
            "properties": {
                "key": {"type": "string"},
                "content": {"type": "string"},
                "tags": {"type": "string"},
            },
        },
    ),
    "expert.session_history": ToolSpec(
        "expert.session_history",
        "builtin",
        "expert_memory",
        "Fetch recent turns for active session.",
        {"type": "object", "properties": {"limit": {"type": "integer"}}},
    ),
}


def canonical_args(args: dict[str, Any]) -> tuple[str, str]:
    raw = json.dumps(args, sort_keys=True, separators=(",", ":"))
    return raw, hashlib.sha256(raw.encode("utf-8")).hexdigest()


class PolicyGateway:
    """Single deterministic enforcement point for tool allowlists, audits, and confirmations."""

    def __init__(
        self,
        pack: ExpertPack,
        state: StateStore,
        handlers: dict[str, ToolHandler] | None = None,
        *,
        changeset_verifier: ChangesetVerifier | None = None,
    ) -> None:
        self.pack, self.state = pack, state
        self._handlers: dict[str, ToolHandler] = dict(handlers or {})
        self._changeset_verifier = changeset_verifier
        self._mcp_clients: dict[str, McpStdioClient] = {}
        self._lock = threading.RLock()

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
        out: list[dict[str, Any]] = []
        for name, s in sorted(specs.items()):
            if (act := self._action_for(name)) == "deny":
                continue
            item: dict[str, Any] = {
                "name": s.name,
                "description": s.description,
                "data_class": s.data_class,
                "policy": act,
                "inputSchema": s.input_schema,
            }
            if s.ui_resource:
                item["_meta"] = {"ui": {"resourceUri": s.ui_resource}}
            out.append(item)
        return out

    def _allowed_ui_uris(self) -> set[str]:
        return {
            s.ui_resource
            for name, s in self.pack.tools.items()
            if s.ui_resource and self._action_for(name) != "deny"
        }

    def list_resources(self) -> list[dict[str, Any]]:
        allowed = self._allowed_ui_uris()
        return [
            {
                "uri": u.uri,
                "name": u.name,
                "description": u.description,
                "mimeType": u.mime_type,
            }
            for u in sorted(self.pack.ui_resources.values(), key=lambda x: x.uri)
            if u.uri in allowed
        ]

    def _exec_builtin(
        self, tool_name: str, args: dict[str, Any], *, session_id: str, scope: str
    ) -> dict[str, Any]:
        if tool_name == "expert.load_skill":
            sn = str(args.get("name", ""))
            return {"name": sn, "body": self.pack.load_skill_body(sn)}
        if tool_name == "expert.memory_search":
            return {
                "items": self.state.search_memory(
                    self.pack.expert_id,
                    str(args.get("query", "")),
                    int(args.get("limit", 10)),
                    scope=scope,
                )
            }
        if tool_name == "expert.memory_add":
            return {
                "memory": self.state.add_memory(
                    self.pack.expert_id,
                    str(args.get("key", "")),
                    str(args.get("content", "")),
                    str(args.get("tags", "")),
                    scope=scope,
                )
            }
        if tool_name == "expert.session_history":
            if args.get("session_id") is not None and str(args["session_id"]) != session_id:
                raise PermissionError("Cross-session history read is forbidden")
            return {
                "session_id": session_id,
                "turns": self.state.get_turns(
                    session_id, int(args.get("limit", 12)), expected_expert_id=self.pack.expert_id
                ),
            }
        raise KeyError(f"Unknown builtin tool: {tool_name}")

    def _exec_tool(
        self, spec: ToolSpec, args: dict[str, Any], *, session_id: str, scope: str
    ) -> dict[str, Any]:
        if spec.name in self._handlers:
            return self._handlers[spec.name](args)
        if spec.server == "builtin":
            return self._exec_builtin(spec.name, args, session_id=session_id, scope=scope)
        return self._mcp_clients.setdefault(
            spec.server, McpStdioClient(self.pack.servers[spec.server])
        ).call_tool(spec.name, args)

    def _audit(
        self,
        session_id: str,
        lane: str,
        tool_name: str,
        data_class: str,
        decision: str,
        digest: str,
        ticket_id: str | None = None,
        detail: str = "",
        scope: str = "",
    ) -> None:
        self.state.record_audit(
            expert_id=self.pack.expert_id,
            scope=scope,
            session_id=session_id,
            lane=lane,
            tool_name=tool_name,
            data_class=data_class,
            decision=decision,
            args_sha256=digest,
            ticket_id=ticket_id,
            detail=detail,
        )

    def call_tool(
        self,
        tool_name: str,
        args: dict[str, Any] | None,
        *,
        session_id: str,
        lane: str,
        confirmation_ticket_id: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            return self._call_locked(
                tool_name,
                args,
                session_id=session_id,
                lane=lane,
                confirmation_ticket_id=confirmation_ticket_id,
            )

    def _call_locked(
        self,
        tool_name: str,
        args: dict[str, Any] | None,
        *,
        session_id: str,
        lane: str,
        confirmation_ticket_id: str | None = None,
    ) -> dict[str, Any]:
        sess = self.state.get_session(session_id, expected_expert_id=self.pack.expert_id)
        scope = str(sess.get("scope") or "")
        clean_args = dict(args or {})
        args_json, digest = canonical_args(clean_args)
        spec = self.pack.tools.get(tool_name) or _BUILTIN_TOOLS.get(tool_name)
        if spec is None:
            self._audit(
                session_id, lane, tool_name, "undeclared", "DENY_UNDECLARED", digest, scope=scope
            )
            return {"ok": False, "status": "DENIED", "error": f"Undeclared tool: {tool_name}"}
        action = self._action_for(tool_name)
        if action == "deny":
            self._audit(
                session_id,
                lane,
                tool_name,
                spec.data_class,
                "DENIED",
                digest,
                detail="policy",
                scope=scope,
            )
            return {"ok": False, "status": "DENIED", "error": f"Tool denied by policy: {tool_name}"}
        used_ticket: str | None = None
        if action == "confirm":
            if not confirmation_ticket_id:
                summary = f"Confirm {tool_name} ({spec.data_class}) args={args_json[:180]}"
                ticket = self.state.create_confirmation(
                    expert_id=self.pack.expert_id,
                    session_id=session_id,
                    tool_name=tool_name,
                    args_json=args_json,
                    args_sha256=digest,
                    summary=summary,
                )
                self._audit(
                    session_id,
                    lane,
                    tool_name,
                    spec.data_class,
                    "REQUIRES_CONFIRMATION",
                    digest,
                    ticket["ticket_id"],
                    summary,
                    scope=scope,
                )
                return {
                    "ok": False,
                    "status": "REQUIRES_CONFIRMATION",
                    "ticket_id": ticket["ticket_id"],
                    "tool": tool_name,
                    "args": clean_args,
                    "args_sha256": digest,
                    "summary": summary,
                }
            if not self.state.consume_confirmation(
                confirmation_ticket_id,
                expert_id=self.pack.expert_id,
                session_id=session_id,
                tool_name=tool_name,
                args_sha256=digest,
            ):
                self._audit(
                    session_id,
                    lane,
                    tool_name,
                    spec.data_class,
                    "CONFIRMATION_INVALID",
                    digest,
                    confirmation_ticket_id,
                    "Invalid/expired/mismatched/replayed ticket",
                    scope=scope,
                )
                return {
                    "ok": False,
                    "status": "CONFIRMATION_INVALID",
                    "error": "Ticket invalid, expired, wrong session/args, or already used",
                }
            used_ticket, decision = confirmation_ticket_id, "ALLOWED_CONFIRMED"
        else:
            decision = self._allowed_decision(action, spec)

        self._audit(
            session_id, lane, tool_name, spec.data_class, decision, digest, used_ticket, scope=scope
        )
        try:
            result = self._exec_tool(spec, clean_args, session_id=session_id, scope=scope)
        except Exception as exc:  # noqa: BLE001
            self._audit(
                session_id,
                lane,
                tool_name,
                spec.data_class,
                "EXECUTION_FAILED",
                digest,
                used_ticket,
                str(exc)[:300],
                scope=scope,
            )
            return {"ok": False, "status": "EXECUTION_FAILED", "error": str(exc)}
        if action == "reversible_write":
            return self._finalize_reversible(
                session_id=session_id,
                lane=lane,
                spec=spec,
                digest=digest,
                scope=scope,
                decision=decision,
                result=result,
            )
        return {"ok": True, "status": decision, "result": result}

    def _allowed_decision(self, action: str, spec: ToolSpec) -> str:
        if action == "reversible_write":
            return "ALLOWED_REVERSIBLE_WRITE"
        if spec.data_class in self.pack.policy.audit_classes:
            return "ALLOWED_PRIVATE_READ"
        return "ALLOWED"

    def _finalize_reversible(
        self,
        *,
        session_id: str,
        lane: str,
        spec: ToolSpec,
        digest: str,
        scope: str,
        decision: str,
        result: Any,
    ) -> dict[str, Any]:
        cid = str(result.get("changeset_id") or "").strip() if isinstance(result, dict) else ""
        verified = bool(cid) and (
            self._changeset_verifier is None or self._changeset_verifier(cid, scope)
        )
        if not verified:
            reason = "missing changeset_id" if not cid else f"unverified changeset_id:{cid}"
            self._audit(
                session_id,
                lane,
                spec.name,
                spec.data_class,
                "REVERSIBLE_CONTRACT_VIOLATION",
                digest,
                detail=reason,
                scope=scope,
            )
            return {
                "ok": False,
                "status": "REVERSIBLE_CONTRACT_VIOLATION",
                "undo_available": False,
                "committed_without_undo": True,
                "error": f"reversible_write tool {spec.name} violated undo contract ({reason})",
            }
        return {
            "ok": True,
            "status": decision,
            "changeset_id": cid,
            "undo_available": True,
            "result": result,
        }

    def _handle_mcp_tool_call(
        self, req_id: Any, params: dict[str, Any], *, session_id: str, lane: str
    ) -> str:
        raw_args = params.get("arguments")
        if raw_args is not None and not isinstance(raw_args, dict):
            return jsonrpc_err(req_id, -32602, "tools/call arguments must be an object")
        targs = dict(raw_args or {})
        ticket = targs.pop("_confirmation_ticket_id", None)
        try:
            out = self.call_tool(
                str(params.get("name", "")),
                targs,
                session_id=session_id,
                lane=lane,
                confirmation_ticket_id=str(ticket) if ticket else None,
            )
        except Exception as exc:  # noqa: BLE001
            err_scope = ""
            with contextlib.suppress(Exception):
                err_scope = str(self.state.get_session(session_id).get("scope") or "")
            self._audit(
                session_id,
                lane,
                str(params.get("name", "")),
                "gateway",
                "GATEWAY_ERROR",
                canonical_args(targs)[1],
                detail=str(exc)[:200],
                scope=err_scope,
            )
            return jsonrpc_err(req_id, -32603, "Gateway internal error")
        res = {
            "content": [{"type": "text", "text": json.dumps(out, sort_keys=True)}],
            "isError": not out.get("ok", False),
            "structuredContent": out,
        }
        return json.dumps({"jsonrpc": "2.0", "id": req_id, "result": res})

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
                "capabilities": {
                    "tools": {},
                    "resources": {},
                    "extensions": {"io.modelcontextprotocol/ui": {}},
                },
                "serverInfo": {"name": "sov-expert-gateway", "version": "0.2.0"},
            }
            return json.dumps({"jsonrpc": "2.0", "id": req_id, "result": res})
        if method == "ping":
            return json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {}})
        if method == "tools/list":
            return json.dumps(
                {"jsonrpc": "2.0", "id": req_id, "result": {"tools": self.list_tools()}}
            )
        if method == "resources/list":
            return json.dumps(
                {"jsonrpc": "2.0", "id": req_id, "result": {"resources": self.list_resources()}}
            )
        if method == "resources/read":
            return self._handle_resource_read(req_id, params, session_id=session_id, lane=lane)
        if method == "tools/call":
            return self._handle_mcp_tool_call(req_id, params, session_id=session_id, lane=lane)
        return jsonrpc_err(req_id, -32601, f"Unknown method: {method}")

    def _handle_resource_read(
        self, req_id: Any, params: dict[str, Any], *, session_id: str, lane: str
    ) -> str:
        uri = str(params.get("uri", ""))
        digest = canonical_args({"uri": uri})[1]
        if uri not in self._allowed_ui_uris():
            self._audit(
                session_id,
                lane,
                "resources/read",
                "ui_resource",
                "DENIED",
                digest,
                detail=uri[:120],
            )
            return jsonrpc_err(req_id, -32002, "UI resource not allowed")
        try:
            spec, html = self.pack.load_ui_resource(uri)
        except (KeyError, PackValidationError, ValueError, OSError) as exc:
            self._audit(
                session_id,
                lane,
                "resources/read",
                "ui_resource",
                "UI_RESOURCE_ERROR",
                digest,
                detail=str(exc)[:180],
            )
            return jsonrpc_err(req_id, -32002, "UI resource unavailable or integrity check failed")
        self._audit(
            session_id, lane, "resources/read", "ui_resource", "ALLOWED", digest, detail=uri[:120]
        )
        return json.dumps(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "contents": [{"uri": spec.uri, "mimeType": spec.mime_type, "text": html}]
                },
            }
        )

    def serve_mcp_stdio(
        self, *, session_id: str, lane: str, stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout
    ) -> None:
        for raw_line in stdin:
            if raw_line.strip():
                reply = self.handle_mcp_request(raw_line.strip(), session_id=session_id, lane=lane)
                if reply is not None:
                    stdout.write(reply + "\n")
                    stdout.flush()


class GatewayUnixServer:
    """Host-side Unix socket MCP gateway so sandboxed agents NEVER see state DB or secrets."""

    def __init__(
        self, gateway: PolicyGateway, sock_path: Path, *, session_id: str, lane: str
    ) -> None:
        self.gateway, self.session_id, self.lane = gateway, session_id, lane
        self._srv = UnixSocketServer(sock_path, self._handle_conn)

    def _handle_conn(self, conn: socket.socket) -> None:
        with (
            conn,
            conn.makefile("r", encoding="utf-8") as r,
            conn.makefile("w", encoding="utf-8") as w,
        ):
            for line in r:
                if line.strip():
                    reply = self.gateway.handle_mcp_request(
                        line.strip(), session_id=self.session_id, lane=self.lane
                    )
                    if reply is not None:
                        w.write(reply + "\n")
                        w.flush()

    def close(self) -> None:
        self._srv.close()
