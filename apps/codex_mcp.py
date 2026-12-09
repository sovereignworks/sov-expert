"""Deterministic CODEX MCP App Server bridging CODEX HTTP API (zero direct DB access)."""

from __future__ import annotations

import http.cookiejar
import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any, TextIO


class CodexApiClient:
    """Authenticated HTTP client for The Infinite Codex (session-cookie auth, no DB access)."""

    def __init__(
        self,
        base_url: str,
        *,
        username: str = "",
        password: str = "",
        timeout_s: float = 15.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.username = username
        self.password = password
        self.timeout_s = timeout_s
        self._jar = http.cookiejar.CookieJar()
        self._opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self._jar))
        self._logged_in = False

    def _request(
        self, method: str, path: str, payload: dict[str, Any] | None = None
    ) -> Any:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(
            f"{self.base_url}{path}", data=data, headers=headers, method=method
        )
        try:
            with self._opener.open(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw.strip() else {"status": resp.status}
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"CODEX API {method} {path} -> HTTP {exc.code}: {body[:240]}") from exc

    def ensure_login(self) -> None:
        if self._logged_in or not self.username:
            return
        self._request(
            "POST", "/api/auth/login", {"username": self.username, "password": self.password}
        )
        self._logged_in = True

    def dispatch(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        self.ensure_login()
        if tool_name == "codex.list_stories":
            return {"stories": self._request("GET", "/api/stories/summaries")}
        if tool_name == "codex.get_story_tree":
            sid = int(args["story_id"])
            return {"tree": self._request("GET", f"/api/stories/{sid}/tree")}
        if tool_name == "codex.get_scene_prose":
            scid = int(args["scene_id"])
            return {"prose": self._request("GET", f"/api/scenes/{scid}/prose")}
        if tool_name == "codex.preview_outline_switch":
            sid = int(args["story_id"])
            fw = str(args["framework"])
            return {
                "preview": self._request(
                    "POST", f"/api/stories/{sid}/framework/preview", {"framework": fw}
                )
            }
        if tool_name == "codex.create_scene_draft":
            sid = int(args["story_id"])
            body: dict[str, Any] = {"title": str(args["title"])}
            for opt in (
                "act_id",
                "subsection_id",
                "goal",
                "conflict",
                "disaster",
                "reaction",
                "dilemma",
                "decision",
                "pov_character",
                "location",
            ):
                if opt in args and args[opt] is not None:
                    body[opt] = args[opt]
            return {"scene": self._request("POST", f"/api/stories/{sid}/scenes", body)}
        if tool_name == "codex.update_scene_card":
            sid = int(args["story_id"])
            scid = int(args["scene_id"])
            patch = dict(args.get("patch") or {})
            return {
                "scene": self._request("PATCH", f"/api/stories/{sid}/scenes/{scid}", patch)
            }
        if tool_name == "codex.apply_outline_switch":
            sid = int(args["story_id"])
            body = {
                "framework": str(args["framework"]),
                "expected_tree_version": args["expected_tree_version"],
            }
            if "mapping" in args:
                body["mapping"] = args["mapping"]
            return {
                "tree": self._request("POST", f"/api/stories/{sid}/framework/apply", body)
            }
        raise ValueError(f"Unknown CODEX tool: {tool_name}")


def serve_codex_mcp_stdio(
    client: CodexApiClient,
    *,
    stdin: TextIO = sys.stdin,
    stdout: TextIO = sys.stdout,
) -> None:
    """Serve JSON-RPC 2.0 MCP over stdio for deterministic CODEX workflow tools."""
    for raw_line in stdin:
        line = raw_line.strip()
        if not line:
            continue
        req = json.loads(line)
        req_id = req.get("id")
        method = str(req.get("method", ""))
        params = dict(req.get("params") or {})
        try:
            if method == "initialize":
                result: dict[str, Any] = {
                    "protocolVersion": "2024-11-05",
                    "serverInfo": {"name": "codex-mcp", "version": "0.1.0"},
                    "capabilities": {"tools": {}},
                }
            elif method == "tools/call":
                result = client.dispatch(str(params["name"]), dict(params.get("arguments") or {}))
            else:
                raise ValueError(f"Unsupported method: {method}")
            resp: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:  # noqa: BLE001
            resp = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": str(exc)}}
        if req_id is not None:
            stdout.write(json.dumps(resp) + "\n")
            stdout.flush()


def main() -> int:
    base_url = os.environ.get("CODEX_BASE_URL", "http://sov-apps:8091")
    username = os.environ.get("CODEX_USERNAME", "")
    password = os.environ.get("CODEX_PASSWORD", "")
    client = CodexApiClient(base_url, username=username, password=password)
    serve_codex_mcp_stdio(client)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
