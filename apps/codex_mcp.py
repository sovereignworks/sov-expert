"""Deterministic CODEX MCP App Server bridging CODEX HTTP API (zero direct DB access)."""

from __future__ import annotations

import http.cookiejar
import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any, TextIO


def _pos_int(val: Any, name: str) -> int:
    iv = int(val)
    if iv <= 0:
        raise ValueError(f"{name} must be positive")
    return iv


class CodexApiClient:
    """Authenticated HTTP client for The Infinite Codex (session-cookie auth, no DB access)."""

    def __init__(
        self, base_url: str, *, username: str = "", password: str = "", timeout_s: float = 15.0
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.username, self.password, self.timeout_s, self._logged_in = (
            username,
            password,
            timeout_s,
            False,
        )
        self._opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar())
        )

    def _raw(self, method: str, path: str, payload: dict[str, Any] | None = None) -> Any:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {
            "Accept": "application/json",
            **({"Content-Type": "application/json"} if data else {}),
        }
        req = urllib.request.Request(
            f"{self.base_url}{path}", data=data, headers=headers, method=method
        )
        with self._opener.open(req, timeout=self.timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw.strip() else {"status": resp.status}

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> Any:
        for attempt in range(2):
            if not self._logged_in and self.username:
                self._raw(
                    "POST",
                    "/api/auth/login",
                    {"username": self.username, "password": self.password},
                )
                self._logged_in = True
            try:
                return self._raw(method, path, payload)
            except urllib.error.HTTPError as exc:
                if exc.code == 401 and attempt == 0 and self.username:
                    self._logged_in = False
                    continue
                body = exc.read().decode("utf-8", errors="replace")
                raise RuntimeError(
                    f"CODEX {method} {path} -> HTTP {exc.code}: {body[:200]}"
                ) from exc
        raise RuntimeError("CODEX request failed after re-login")

    def dispatch(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        if tool_name == "codex.list_stories":
            return {"stories": self._request("GET", "/api/stories/summaries")}
        if tool_name == "codex.get_story_tree":
            return {
                "tree": self._request(
                    "GET", f"/api/stories/{_pos_int(args['story_id'], 'story_id')}/tree"
                )
            }
        if tool_name == "codex.get_scene_prose":
            return {
                "prose": self._request(
                    "GET", f"/api/scenes/{_pos_int(args['scene_id'], 'scene_id')}/prose"
                )
            }
        if tool_name == "codex.preview_outline_switch":
            sid, fw = _pos_int(args["story_id"], "story_id"), str(args["framework"])
            return {
                "preview": self._request(
                    "POST", f"/api/stories/{sid}/framework/preview", {"framework": fw}
                )
            }
        if tool_name == "codex.create_scene_draft":
            sid = _pos_int(args["story_id"], "story_id")
            opts = (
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
            )
            body = {
                "title": str(args["title"]),
                **{k: args[k] for k in opts if args.get(k) is not None},
            }
            return {"scene": self._request("POST", f"/api/stories/{sid}/scenes", body)}
        if tool_name == "codex.update_scene_card":
            sid, scid = (
                _pos_int(args["story_id"], "story_id"),
                _pos_int(args["scene_id"], "scene_id"),
            )
            return {
                "scene": self._request(
                    "PATCH", f"/api/stories/{sid}/scenes/{scid}", dict(args.get("patch") or {})
                )
            }
        if tool_name == "codex.apply_outline_switch":
            sid = _pos_int(args["story_id"], "story_id")
            body = {
                "framework": str(args["framework"]),
                "expected_tree_version": args["expected_tree_version"],
            }
            if "mapping" in args:
                body["mapping"] = args["mapping"]
            return {"tree": self._request("POST", f"/api/stories/{sid}/framework/apply", body)}
        raise ValueError(f"Unknown CODEX tool: {tool_name}")


def _handle_codex_rpc(client: CodexApiClient, req: dict[str, Any]) -> dict[str, Any]:
    req_id = req["id"]
    method = str(req.get("method", ""))
    params = dict(req.get("params") or {})
    try:
        if method == "initialize":
            res: dict[str, Any] = {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "codex-mcp", "version": "0.1.0"},
            }
        elif method == "tools/call":
            res = client.dispatch(str(params["name"]), dict(params.get("arguments") or {}))
        else:
            raise ValueError(f"Unsupported method: {method}")
        return {"jsonrpc": "2.0", "id": req_id, "result": res}
    except Exception as exc:  # noqa: BLE001
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": str(exc)}}


def serve_codex_mcp_stdio(
    client: CodexApiClient, *, stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout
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
        stdout.write(json.dumps(_handle_codex_rpc(client, req)) + "\n")
        stdout.flush()


def main() -> int:
    serve_codex_mcp_stdio(
        CodexApiClient(
            os.environ.get("CODEX_BASE_URL", "http://sov-apps:8091"),
            username=os.environ.get("CODEX_USERNAME", ""),
            password=os.environ.get("CODEX_PASSWORD", ""),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
