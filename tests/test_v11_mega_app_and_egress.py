"""Real-boundary tests for v1.1: work-product scoping, Mega-App composition, egress proxy, SovWorks pack."""

from __future__ import annotations

import http.server
import json
import socket
import sqlite3
import threading
from pathlib import Path

import pytest

from sov_expert.acp import run_session_turn
from sov_expert.config import ConfigError, RouterConfig, SubscriptionLaneConfig
from sov_expert.egress import EgressAllowlistProxy, is_public_ip
from sov_expert.gateway import PolicyGateway
from sov_expert.pack import PackValidationError, compose_packs
from sov_expert.sandbox import (
    SandboxedAcpHost,
    SandboxError,
    build_bwrap_argv,
    vendor_lockdown_args,
)
from sov_expert.state import StateError, StateStore, scope_ancestors

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_hierarchical_work_product_scoping_inherits_ancestors_and_isolates_siblings(
    tmp_path: Path,
) -> None:
    assert scope_ancestors("book:42/outline:heros_journey") == [
        "",
        "book:42",
        "book:42/outline:heros_journey",
    ]
    with pytest.raises(StateError, match="Invalid work-product scope"):
        scope_ancestors("../escape")

    pack = compose_packs([REPO_ROOT / "packs" / "codex-sage"])
    with StateStore(tmp_path / "scoped.db", pack_roots=pack.all_roots()) as st:
        st.add_memory(pack.expert_id, "global_style", "Prefer crisp pacing.", scope="")
        st.add_memory(pack.expert_id, "book42_protag", "Mara pilots airships.", scope="book:42")
        st.add_memory(
            pack.expert_id,
            "act2_beat",
            "Midpoint twist in airships battle.",
            scope="book:42/outline:heros_journey",
        )
        st.add_memory(pack.expert_id, "book99_secret", "Other book airships spy.", scope="book:99")

        # Scoped session on book:42/outline:heros_journey sees global + book:42 + outline, NEVER book:99!
        sess = st.create_session(
            pack.expert_id, "local-default", scope="book:42/outline:heros_journey"
        )
        gw = PolicyGateway(pack, st)
        res = gw.call_tool(
            "expert.memory_search",
            {"query": "airships"},
            session_id=sess["session_id"],
            lane="local",
        )
        assert res["ok"] is True
        keys = [item["key"] for item in res["result"]["items"]]
        assert keys == ["act2_beat", "book42_protag"]
        assert "book99_secret" not in keys

        # Gateway audit row records the work-product scope.
        assert st.tail_audit(5)[-1]["scope"] == "book:42/outline:heros_journey"


def test_mega_app_multi_pack_composition_and_collision_rejection(tmp_path: Path) -> None:
    codex_dir = REPO_ROOT / "packs" / "codex-sage"
    sov_dir = REPO_ROOT / "packs" / "sovworks"
    mega = compose_packs([codex_dir, sov_dir])
    assert mega.expert_id == "codex-sage+sovworks"
    assert "codex.list_stories" in mega.tools and "sovworks.list_programs" in mega.tools
    assert "codex-sage/swain-scene-sequel" in mega.skills
    assert "sovworks/poteto-governance" in mega.skills
    # Composite index advertises namespaced skill names AND both qualified & unambiguous bare load!
    assert "- sovworks/poteto-governance:" in mega.index_text
    assert "Poteto Principles" in mega.load_skill_body("sovworks/poteto-governance")
    assert "Poteto Principles" in mega.load_skill_body("poteto-governance")
    assert mega.policy.rules["codex.create_scene_draft"] == "confirm"
    assert mega.policy.rules["sovworks.request_sprint_approval"] == "confirm"

    # StateStore refuses DB inside ANY composed pack directory.
    with pytest.raises(StateError, match="must not live inside pack"):
        StateStore(sov_dir / "leak.db", pack_roots=mega.all_roots())

    # Duplicate pack / tool collision fails closed.
    with pytest.raises(PackValidationError, match="Duplicate expert pack"):
        compose_packs([codex_dir, codex_dir])

    # Duplicate tool name across differently named packs fails closed.
    p_a, p_b = tmp_path / "pack-a", tmp_path / "pack-b"
    for p, srv in ((p_a, "s1"), (p_b, "s2")):
        p.mkdir()
        (p / "persona.md").write_text("Persona", encoding="utf-8")
        (p / "tools.yaml").write_text(
            f"servers:\n  {srv}: {{command: ['true']}}\ntools:\n"
            f"  - {{name: shared.tool, server: {srv}, data_class: x, description: d}}\n",
            encoding="utf-8",
        )
        (p / "policy.yaml").write_text(
            "default_action: deny\nrules:\n  shared.tool: allow\n", encoding="utf-8"
        )
    with pytest.raises(PackValidationError, match="Tool collision"):
        compose_packs([p_a, p_b])

    # Builtin tools across multiple packs DO compose and merge via most-restrictive-wins
    # (including when a declaring pack relies on default_action instead of an explicit rule!).
    b1, b2 = tmp_path / "b-one", tmp_path / "b-two"
    for p, pol in (
        (b1, "default_action: confirm\nrules: {}\n"),
        (b2, "default_action: deny\nrules:\n  expert.memory_add: allow\n"),
    ):
        p.mkdir()
        (p / "persona.md").write_text("Persona", encoding="utf-8")
        (p / "tools.yaml").write_text(
            "servers: {}\ntools:\n"
            "  - {name: expert.memory_add, server: builtin, data_class: m, description: add}\n",
            encoding="utf-8",
        )
        (p / "policy.yaml").write_text(pol, encoding="utf-8")
    bcomp = compose_packs([b1, b2])
    assert bcomp.policy.rules["expert.memory_add"] == "confirm"


def test_v1_database_migrates_cleanly_to_v11_with_scoped_audit_on_approval(tmp_path: Path) -> None:
    """Create a real 0.1.0 schema DB (no scope columns), open with StateStore, verify lossless migration."""
    db_p = tmp_path / "v1_legacy.db"
    conn = sqlite3.connect(str(db_p))
    conn.executescript(
        "CREATE TABLE memories (id INTEGER PRIMARY KEY AUTOINCREMENT, expert_id TEXT NOT NULL,"
        " key TEXT NOT NULL, content TEXT NOT NULL, tags TEXT NOT NULL DEFAULT '',"
        " created_at TEXT NOT NULL, updated_at TEXT NOT NULL, UNIQUE(expert_id, key));"
        "CREATE VIRTUAL TABLE memories_fts USING fts5(key, content, tags, content='memories', content_rowid='id');"
        "CREATE TABLE sessions (session_id TEXT PRIMARY KEY, expert_id TEXT NOT NULL, active_lane TEXT NOT NULL,"
        " pack_sha256 TEXT NOT NULL DEFAULT '', summary_brief TEXT NOT NULL DEFAULT '',"
        " created_at TEXT NOT NULL, updated_at TEXT NOT NULL);"
        "CREATE TABLE transcripts (id INTEGER PRIMARY KEY AUTOINCREMENT,"
        " session_id TEXT NOT NULL, role TEXT NOT NULL, lane TEXT NOT NULL, content TEXT NOT NULL,"
        " tool_calls_json TEXT NOT NULL DEFAULT '[]', created_at TEXT NOT NULL);"
        "CREATE TABLE audit_log (id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, expert_id TEXT NOT NULL,"
        " session_id TEXT NOT NULL, lane TEXT NOT NULL, tool_name TEXT NOT NULL, data_class TEXT NOT NULL,"
        " decision TEXT NOT NULL, args_sha256 TEXT NOT NULL, ticket_id TEXT, detail TEXT NOT NULL DEFAULT '');"
        "CREATE TABLE confirmations (ticket_id TEXT PRIMARY KEY, expert_id TEXT NOT NULL, session_id TEXT NOT NULL,"
        " tool_name TEXT NOT NULL, args_json TEXT NOT NULL, args_sha256 TEXT NOT NULL, summary TEXT NOT NULL,"
        " status TEXT NOT NULL, created_at TEXT NOT NULL, expires_at TEXT NOT NULL,"
        " resolved_at TEXT, resolved_by TEXT, note TEXT NOT NULL DEFAULT '');"
        "INSERT INTO memories(expert_id, key, content, tags, created_at, updated_at)"
        " VALUES ('codex-sage', 'legacy', 'Legacy airship fact', 'v1', '2026-01-01', '2026-01-01');"
    )
    conn.commit()
    conn.close()

    pack = compose_packs([REPO_ROOT / "packs" / "codex-sage"])
    # Inject a simulated mid-migration failure (bad FTS table) -> BEGIN IMMEDIATE rolls back atomically!
    bad_db = tmp_path / "v1_rollback.db"
    bad_db.write_bytes(db_p.read_bytes())
    c2 = sqlite3.connect(str(bad_db))
    c2.execute("DROP TABLE memories_fts")
    c2.commit()
    c2.close()
    # Force failure by creating an incompatible view named memories_fts before opening.
    c3 = sqlite3.connect(str(bad_db))
    c3.execute("CREATE VIEW memories_fts AS SELECT 1 AS x")
    c3.commit()
    c3.close()
    with pytest.raises(sqlite3.OperationalError):
        StateStore(bad_db, pack_roots=pack.all_roots())
    # Verify rollback preserved original legacy row, left NO stranded memories_v1, AND rolled back ALTER TABLE sessions!
    c4 = sqlite3.connect(str(bad_db))
    assert c4.execute("SELECT 1 FROM sqlite_master WHERE name='memories_v1'").fetchone() is None
    sess_cols = {str(r[1]) for r in c4.execute("PRAGMA table_info(sessions)")}
    assert "scope" not in sess_cols
    assert (
        c4.execute("SELECT content FROM memories WHERE key='legacy'").fetchone()[0]
        == "Legacy airship fact"
    )
    c4.close()

    with StateStore(db_p, pack_roots=pack.all_roots()) as st:
        assert len(st.search_memory("codex-sage", "airship", scope="book:42")) == 1
        sid = st.create_session("codex-sage", "local-default", scope="book:42")["session_id"]
        gw = PolicyGateway(pack, st)
        gated = gw.call_tool(
            "codex.create_scene_draft",
            {"story_id": 1, "title": "Scoped"},
            session_id=sid,
            lane="local",
        )
        st.resolve_confirmation(gated["ticket_id"], "approved", resolved_by="mark")
        app_rows = [e for e in st.tail_audit(10) if e["decision"] == "CONFIRMATION_APPROVED"]
        assert len(app_rows) == 1 and app_rows[0]["scope"] == "book:42"


def test_egress_allowlist_proxy_blocks_lan_rebinding_and_pumps_allowed_https(
    tmp_path: Path,
) -> None:
    assert is_public_ip("93.184.216.34") is True
    for priv in (
        "127.0.0.1",
        "::1",
        "::ffff:127.0.0.1",
        "10.0.0.5",
        "192.168.1.9",
        "169.254.169.254",
    ):
        assert is_public_ip(priv) is False

    # Local echo server simulating an allowed upstream TLS endpoint via injected dial_fn.
    echo_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    echo_srv.bind(("127.0.0.1", 0))
    echo_srv.listen(4)
    echo_port = echo_srv.getsockname()[1]

    def _echo_loop() -> None:
        try:
            conn, _ = echo_srv.accept()
            with conn:
                data = conn.recv(1024)
                if data:
                    conn.sendall(b"ECHO:" + data)
        except OSError:
            return

    t = threading.Thread(target=_echo_loop, daemon=True)
    t.start()

    dns_map = {
        "api.allowed.example": ["93.184.216.34"],
        "rebind.allowed.example": [
            "93.184.216.34",
            "127.0.0.1",
        ],  # mixed public+loopback MUST fail!
        "lan.allowed.example": ["192.168.1.50"],
    }
    sock_path = tmp_path / "egress.sock"
    proxy = EgressAllowlistProxy(
        sock_path,
        allowed_hosts=("api.allowed.example", "rebind.allowed.example", "lan.allowed.example"),
        resolve_fn=lambda h, _p: dns_map[h],
        dial_fn=lambda _ip, _p, to: socket.create_connection(("127.0.0.1", echo_port), timeout=to),
    )

    def _raw_connect(req: bytes) -> bytes:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as c:
            c.connect(str(sock_path))
            c.sendall(req)
            return c.recv(4096)

    try:
        assert b"405 Method Not Allowed" in _raw_connect(
            b"GET http://api.allowed.example/ HTTP/1.1\r\n\r\n"
        )
        assert b"403 Forbidden" in _raw_connect(b"CONNECT evil.example:443 HTTP/1.1\r\n\r\n")
        assert b"403 Forbidden" in _raw_connect(b"CONNECT api.allowed.example:80 HTTP/1.1\r\n\r\n")
        assert b"403 Forbidden" in _raw_connect(
            b"CONNECT rebind.allowed.example:443 HTTP/1.1\r\n\r\n"
        )
        assert b"403 Forbidden" in _raw_connect(b"CONNECT lan.allowed.example:443 HTTP/1.1\r\n\r\n")

        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as c:
            c.connect(str(sock_path))
            c.sendall(
                b"CONNECT api.allowed.example:443 HTTP/1.1\r\nHost: api.allowed.example:443\r\n\r\n"
            )
            assert b"200 Connection Established" in c.recv(4096)
            c.sendall(b"hello-tls")
            assert c.recv(4096) == b"ECHO:hello-tls"
    finally:
        proxy.close()
        echo_srv.close()


def test_bwrap_unconditional_unshare_net_cleanup_on_failure_and_egress(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="allow_network=true is forbidden"):
        SubscriptionLaneConfig("bad", "acp-stdio", ("/usr/bin/python3",), allow_network=True)
    assert "--unshare-net" in build_bwrap_argv(("/bin/true",))

    with pytest.raises(SandboxError, match="vendor binary"):
        vendor_lockdown_args("acp-stdio", "/run/sov-mcp-config.json", ("/usr/bin/claude",))

    # Failed launch_subscription MUST leak zero sockets or tempdirs!
    bad_router = RouterConfig(
        enabled_subscriptions=("bad-sub",),
        subscription_lanes={
            "bad-sub": SubscriptionLaneConfig("bad-sub", "acp-stdio", ("/usr/bin/claude",))
        },
        tiers={"fast-local": "local-default", "frontier-judge": "bad-sub"},
    )
    pack = compose_packs([REPO_ROOT / "packs" / "codex-sage"])
    with StateStore(tmp_path / "leakcheck.db", pack_roots=pack.all_roots()) as st:
        sid = st.create_session(pack.expert_id, "bad-sub")["session_id"]
        gw = PolicyGateway(pack, st)
        host = SandboxedAcpHost(bad_router)
        with pytest.raises(SandboxError):
            host.launch_subscription("bad-sub", gateway=gw, session_id=sid)
        assert host._servers == [] and host._tmpdirs == []

    # Host loopback listener MUST be unreachable directly from inside bwrap (--unshare-net)!
    host_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    host_srv.bind(("127.0.0.1", 0))
    host_srv.listen(2)
    host_port = host_srv.getsockname()[1]

    peer = tmp_path / "egress_peer.py"
    peer.write_text(
        "import json, os, socket, sys\n"
        f"HOST_PORT = {host_port}\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line); m, rid = req['method'], req['id']\n"
        "    if m == 'initialize': res = {'protocolVersion': 1}\n"
        "    elif m == 'session/new': res = {'sessionId': 'e1'}\n"
        "    elif m == 'session/prompt':\n"
        "        try:\n"
        "            socket.create_connection(('127.0.0.1', HOST_PORT), timeout=1).close()\n"
        "            direct_blocked = False\n"
        "        except OSError:\n"
        "            direct_blocked = True\n"
        "        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:\n"
        "            s.connect(os.environ['SOV_EGRESS_SOCK'])\n"
        "            s.sendall(b'CONNECT sov-apps:8091 HTTP/1.1\\r\\n\\r\\n')\n"
        "            resp = s.recv(512).decode('latin-1').splitlines()[0]\n"
        "        res = {'stopReason': 'end_turn', 'reply': f'{direct_blocked}|{resp}'}\n"
        "    else: res = {'ok': True}\n"
        "    sys.stdout.write(json.dumps({'jsonrpc':'2.0','id':rid,'result':res}) + '\\n'); sys.stdout.flush()\n",
        encoding="utf-8",
    )
    router = RouterConfig(
        enabled_subscriptions=("egress-peer",),
        subscription_lanes={
            "egress-peer": SubscriptionLaneConfig(
                "egress-peer",
                "acp-stdio",
                ("/usr/bin/python3", str(peer)),
                allowed_egress_hosts=("api.anthropic.com",),
            )
        },
        tiers={"fast-local": "local-default", "frontier-judge": "egress-peer"},
    )
    try:
        with StateStore(tmp_path / "st.db", pack_roots=pack.all_roots()) as st:
            sid = st.create_session(pack.expert_id, "egress-peer")["session_id"]
            gw = PolicyGateway(pack, st)
            out = run_session_turn(
                pack=pack,
                state=st,
                gateway=gw,
                router=router,
                session_id=sid,
                message="test egress",
                ro_files=(peer,),
                allowed_ro_roots=(tmp_path,),
            )
            assert out["reply"].startswith("True|") and "403 Forbidden" in out["reply"]
    finally:
        host_srv.close()


def test_sovworks_mcp_bridge_via_gateway_real_http(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FakeControl(http.server.BaseHTTPRequestHandler):
        def log_message(self, _fmt: str, *_args: object) -> None:
            return

        def do_POST(self) -> None:  # noqa: N802
            body = json.loads(
                self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8")
            )
            assert self.headers.get("Authorization") == "Bearer test-ctl-tok"
            name = body["params"]["name"]
            payload = (
                {"programs": [{"code": "CODEX", "phase": "AFTER_ACTION_REVIEW"}]}
                if name == "list_programs"
                else {"program": body["params"]["arguments"].get("program"), "ok": True}
            )
            resp = json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": body["id"],
                    "result": {"content": [{"type": "text", "text": json.dumps(payload)}]},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeControl)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("SOV_CONTROL_URL", f"http://127.0.0.1:{srv.server_address[1]}")
    monkeypatch.setenv("SOV_CONTROL_TOKEN", "test-ctl-tok")
    # Run from tmp_path (OUTSIDE repo root!) to prove anchored cwd prevents CWD hijacking!
    monkeypatch.chdir(tmp_path)

    pack = compose_packs([REPO_ROOT / "packs" / "sovworks"])
    with StateStore(tmp_path / "sw.db", pack_roots=pack.all_roots()) as st:
        sid = st.create_session(pack.expert_id, "local-default", scope="program:CODEX")[
            "session_id"
        ]
        gw = PolicyGateway(pack, st)
        try:
            progs = gw.call_tool("sovworks.list_programs", {}, session_id=sid, lane="local")
            assert progs["ok"] is True
            assert progs["result"]["data"]["programs"][0]["code"] == "CODEX"

            state = gw.call_tool(
                "sovworks.get_program_state", {"program": "CODEX"}, session_id=sid, lane="local"
            )
            assert state["ok"] is True and state["result"]["data"]["program"] == "CODEX"

            gated = gw.call_tool(
                "sovworks.request_sprint_approval",
                {"program": "CODEX"},
                session_id=sid,
                lane="local",
            )
            assert gated["status"] == "REQUIRES_CONFIRMATION"

            # Direct bridge checks: userinfo rejected without echoing secret, legacy program_code popped cleanly.
            import importlib.util

            spec = importlib.util.spec_from_file_location(
                "sovworks_mcp", REPO_ROOT / "apps" / "sovworks_mcp.py"
            )
            assert spec is not None and spec.loader is not None
            sw_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(sw_mod)
            bridge_cls = sw_mod.SovControlBridge

            with pytest.raises(ValueError) as exc_info:
                bridge_cls("http://user:supersecret@127.0.0.1:18785")
            assert "supersecret" not in str(exc_info.value)
            with pytest.raises(ValueError):
                bridge_cls("http://:@127.0.0.1:18785")
            bridge = bridge_cls(f"http://127.0.0.1:{srv.server_address[1]}", token="test-ctl-tok")
            res = bridge.call("sovworks.get_program_state", {"program_code": "CODEX"})
            assert res["data"]["program"] == "CODEX"
        finally:
            gw.close()
            srv.shutdown()
            srv.server_close()
