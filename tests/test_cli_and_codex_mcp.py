"""CLI --json contract tests and real-HTTP CODEX MCP server integration tests."""

from __future__ import annotations

import http.server
import json
import threading
from pathlib import Path
from typing import Any

import pytest

from sov_expert.cli import EXIT_CONFIRM_REQUIRED
from sov_expert.cli import main as cli_main
from sov_expert.gateway import PolicyGateway
from sov_expert.pack import load_pack
from sov_expert.state import StateStore

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_cli_json_end_to_end_workflow(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = str(tmp_path / "cli_state.db")
    pack_dir = str(REPO_ROOT / "packs" / "codex-sage")

    assert cli_main(["--json", "pack", "validate", pack_dir]) == 0
    assert json.loads(capsys.readouterr().out)["expert_id"] == "codex-sage"

    assert cli_main(["--json", "--state", db, "session", "create", "--pack", pack_dir]) == 0
    sid = json.loads(capsys.readouterr().out)["session"]["session_id"]

    assert (
        cli_main(
            [
                "--json",
                "--state",
                db,
                "memory",
                "add",
                "--expert",
                "codex-sage",
                "--key",
                "tone",
                "--content",
                "Crisp noir pacing",
                "--tags",
                "style",
            ]
        )
        == 0
    )
    capsys.readouterr()

    assert (
        cli_main(
            [
                "--json",
                "--state",
                db,
                "memory",
                "search",
                "--expert",
                "codex-sage",
                "--query",
                "noir",
            ]
        )
        == 0
    )
    assert len(json.loads(capsys.readouterr().out)["items"]) == 1

    # Gated tool returns EXIT_CONFIRM_REQUIRED (3) + full args persisted in approvals list.
    rc = cli_main(
        [
            "--json",
            "--state",
            db,
            "tool",
            "call",
            "--pack",
            pack_dir,
            "--session",
            sid,
            "--name",
            "codex.create_scene_draft",
            "--args",
            '{"story_id": 1, "title": "CLI Draft", "goal": "Reach the docks"}',
        ]
    )
    assert rc == EXIT_CONFIRM_REQUIRED
    gated = json.loads(capsys.readouterr().out)
    assert gated["status"] == "REQUIRES_CONFIRMATION"
    tid = gated["ticket_id"]

    assert cli_main(["--json", "--state", db, "approvals", "list", "--status", "pending"]) == 0
    pending = [t for t in json.loads(capsys.readouterr().out)["tickets"] if t["ticket_id"] == tid]
    assert pending and pending[0]["args"]["goal"] == "Reach the docks"

    assert cli_main(["--json", "--state", db, "approvals", "approve", tid, "--by", "mark"]) == 0
    assert json.loads(capsys.readouterr().out)["ticket"]["status"] == "approved"

    assert cli_main(["--json", "--state", db, "audit", "tail", "--limit", "10"]) == 0
    entries = json.loads(capsys.readouterr().out)["entries"]
    assert any(e["decision"] == "CONFIRMATION_APPROVED" for e in entries)


def test_codex_mcp_server_over_real_stdio_http_and_relogin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Launch real apps/codex_mcp.py via PolicyGateway talking to a real local HTTP server."""
    created: list[dict[str, Any]] = []
    state = {"logins": 0, "expire_once": True}

    class FakeCodexHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, _fmt: str, *_args: object) -> None:
            return

        def _json(self, code: int, body: Any, cookie: str | None = None) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            if cookie:
                self.send_header("Set-Cookie", cookie)
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if "codex_session=ok" not in (self.headers.get("Cookie") or ""):
                self._json(401, {"detail": "unauthorized"})
                return
            if self.path == "/api/stories/summaries":
                if state["expire_once"]:
                    state["expire_once"] = False
                    self._json(401, {"detail": "session expired"})
                    return
                self._json(200, [{"id": 7, "title": "Clockwork Harbor", "scene_count": 3}])
            else:
                self._json(404, {"detail": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path == "/api/auth/login":
                state["logins"] += 1
                self._json(200, {"ok": True}, cookie="codex_session=ok; HttpOnly; Path=/")
            elif self.path == "/api/stories/7/framework/preview":
                self._json(200, {"framework": body["framework"], "unlinked_count": 1})
            elif self.path == "/api/stories/7/scenes":
                created.append(body)
                self._json(201, {"id": 42, "title": body["title"]})
            else:
                self._json(404, {"detail": "not found"})

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeCodexHandler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    monkeypatch.setenv("CODEX_BASE_URL", f"http://127.0.0.1:{port}")
    monkeypatch.setenv("CODEX_USERNAME", "mark")
    monkeypatch.setenv("CODEX_PASSWORD", "testpass")
    monkeypatch.chdir(REPO_ROOT)

    pack = load_pack(REPO_ROOT / "packs" / "codex-sage")
    with StateStore(tmp_path / "codex_state.db", pack_root=pack.root) as st:
        sid = st.create_session(pack.expert_id, "local-default")["session_id"]
        gw = PolicyGateway(pack, st)
        try:
            # First call hits simulated 401 session expiry -> auto re-login succeeds!
            stories = gw.call_tool("codex.list_stories", {}, session_id=sid, lane="local")
            assert stories["ok"] is True
            assert stories["result"]["stories"][0]["title"] == "Clockwork Harbor"
            assert state["logins"] == 2

            prev = gw.call_tool(
                "codex.preview_outline_switch",
                {"story_id": 7, "framework": "heros_journey"},
                session_id=sid,
                lane="local",
            )
            assert prev["ok"] is True

            args = {"story_id": 7, "title": "Harbor Betrayal"}
            gated = gw.call_tool("codex.create_scene_draft", args, session_id=sid, lane="local")
            assert gated["status"] == "REQUIRES_CONFIRMATION" and created == []

            st.resolve_confirmation(gated["ticket_id"], "approved", resolved_by="mark")
            done = gw.call_tool(
                "codex.create_scene_draft",
                args,
                session_id=sid,
                lane="local",
                confirmation_ticket_id=gated["ticket_id"],
            )
            assert done["ok"] is True and done["result"]["scene"]["id"] == 42 and len(created) == 1
        finally:
            gw.close()
            srv.shutdown()
            srv.server_close()
