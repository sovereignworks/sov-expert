"""Deterministic SovWorks MCP App Bridge forwarding namespaced sovworks.* tools to sov-control."""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, TextIO


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(
        self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> None:
        raise urllib.error.HTTPError(req.full_url, code, "Redirect blocked", headers, fp)


_ALLOWED_TOOLS = frozenset(
    {
        "list_programs",
        "get_program_state",
        "get_sprint_status",
        "get_job",
        "generate_pre_sprint_preview",
        "request_sprint_approval",
        "build_after_action",
    }
)


class SovControlBridge:
    """HTTP JSON-RPC 2.0 client for sov-control /mcp (zero direct DB access)."""

    def __init__(self, base_url: str, *, token: str = "", timeout_s: float = 20.0) -> None:
        parsed = urllib.parse.urlparse(base_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc or "@" in parsed.netloc:
            raise ValueError("SOV_CONTROL_URL must be an http(s) URL without embedded userinfo")
        self.endpoint = base_url.rstrip("/") + "/mcp"
        self.token, self.timeout_s = token, timeout_s
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
        self._req_id = 0

    def call(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        if not tool_name.startswith("sovworks."):
            raise ValueError(f"Unsupported tool namespace: {tool_name}")
        target = tool_name.removeprefix("sovworks.")
        if target not in _ALLOWED_TOOLS:
            raise ValueError(f"Unknown SovWorks tool: {tool_name}")
        fwd_args = dict(args)
        legacy_program = fwd_args.pop("program_code", None)
        if legacy_program is not None and "program" not in fwd_args:
            fwd_args["program"] = legacy_program
        self._req_id += 1
        body = {
            "jsonrpc": "2.0",
            "id": self._req_id,
            "method": "tools/call",
            "params": {"name": target, "arguments": fwd_args},
        }
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        req = urllib.request.Request(
            self.endpoint, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST"
        )
        try:
            with self._opener.open(req, timeout=self.timeout_s) as resp:
                parsed = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            msg = exc.read().decode("utf-8", errors="replace")[:200]
            raise RuntimeError(f"sov-control HTTP {exc.code}: {msg}") from exc
        return _unwrap_mcp_result(parsed)


def _unwrap_mcp_result(parsed: dict[str, Any]) -> dict[str, Any]:
    if "error" in parsed:
        raise RuntimeError(f"sov-control MCP error: {parsed['error']}")
    result = parsed.get("result") or {}
    content = result.get("content") if isinstance(result, dict) else None
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                try:
                    return {"data": json.loads(item["text"])}
                except json.JSONDecodeError:
                    return {"text": item["text"]}
    return {"result": result}


def _handle_sovworks_rpc(bridge: SovControlBridge, req: dict[str, Any]) -> dict[str, Any]:
    req_id = req["id"]
    method = str(req.get("method", ""))
    raw_p = req.get("params")
    params = raw_p if isinstance(raw_p, dict) else {}
    try:
        if method == "initialize":
            res: dict[str, Any] = {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "sovworks-mcp", "version": "0.1.0"},
            }
        elif method == "tools/call":
            res = bridge.call(str(params["name"]), dict(params.get("arguments") or {}))
        else:
            raise ValueError(f"Unsupported method: {method}")
        return {"jsonrpc": "2.0", "id": req_id, "result": res}
    except Exception as exc:  # noqa: BLE001
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": str(exc)}}


def serve_stdio(
    bridge: SovControlBridge, *, stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout
) -> None:
    for raw_line in stdin:
        if not raw_line.strip():
            continue
        try:
            req = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
            stdout.write(json.dumps(err) + "\n")
            stdout.flush()
            continue
        if not isinstance(req, dict) or req.get("id") is None:
            continue
        stdout.write(json.dumps(_handle_sovworks_rpc(bridge, req)) + "\n")
        stdout.flush()


def main() -> int:
    serve_stdio(
        SovControlBridge(
            os.environ.get("SOV_CONTROL_URL", "http://127.0.0.1:18785"),
            token=os.environ.get("SOV_CONTROL_TOKEN", ""),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
