"""Real SQLite+FTS5 state (append-only audit, expiring session-bound tickets) and PolicyGateway tests."""

from __future__ import annotations

import io
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from sov_expert.gateway import PolicyGateway
from sov_expert.pack import load_pack
from sov_expert.state import StateError, StateStore

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_state_store_isolation_append_only_audit_and_fts5(tmp_path: Path) -> None:
    pack = load_pack(REPO_ROOT / "packs" / "codex-sage")
    with pytest.raises(StateError, match="must not live inside pack"):
        StateStore(pack.root / "inside.db", pack_root=pack.root)

    with StateStore(tmp_path / "state.db", pack_root=pack.root) as st:
        st.add_memory("codex-sage", "protagonist", "Mara Vance hates flying airships.", "cast")
        assert len(st.search_memory("codex-sage", '"airships" OR (NEAR/2 -broken*)')) == 1
        assert "## protagonist `cast`" in st.export_memories_markdown("codex-sage")

        st.record_audit(
            expert_id="codex-sage",
            session_id="s1",
            lane="local",
            tool_name="t",
            data_class="c",
            decision="ALLOWED",
            args_sha256="a" * 64,
        )
        # SQLite BEFORE UPDATE / BEFORE DELETE triggers MUST enforce true append-only audit_log.
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            st._conn.execute("UPDATE audit_log SET decision='TAMPERED' WHERE id=1")
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            st._conn.execute("DELETE FROM audit_log WHERE id=1")


def test_gateway_full_args_session_bound_expiring_tickets_and_failure_audit(tmp_path: Path) -> None:
    pack = load_pack(REPO_ROOT / "packs" / "codex-sage")
    calls: list[dict[str, Any]] = []

    with StateStore(tmp_path / "state.db", pack_root=pack.root) as st:
        s1 = st.create_session(pack.expert_id, "local-default")["session_id"]
        s2 = st.create_session(pack.expert_id, "local-default")["session_id"]
        gw = PolicyGateway(
            pack,
            st,
            handlers={
                "codex.list_stories": lambda _a: {"stories": [{"id": 1}]},
                "codex.create_scene_draft": lambda a: calls.append(a) or {"scene": {"id": 99}},
                "codex.get_story_tree": lambda _a: (_ for _ in ()).throw(
                    RuntimeError("upstream down")
                ),
            },
        )

        # 1. Undeclared tool denied.
        assert gw.call_tool("shell.exec", {}, session_id=s1, lane="local")["status"] == "DENIED"

        # 2. Private read allowed & audited.
        r_read = gw.call_tool("codex.list_stories", {}, session_id=s1, lane="local")
        assert r_read["status"] == "ALLOWED_PRIVATE_READ"

        # 3. Failing tool does NOT crash gateway and logs EXECUTION_FAILED.
        fail = gw.call_tool("codex.get_story_tree", {"story_id": 1}, session_id=s1, lane="local")
        assert fail["ok"] is False and fail["status"] == "EXECUTION_FAILED"

        # 4. Large args (>250 chars) are persisted IN FULL on confirmation ticket.
        big_args = {"story_id": 1, "title": "Airship Ambush", "goal": "G" * 300}
        gated = gw.call_tool("codex.create_scene_draft", big_args, session_id=s1, lane="local")
        assert gated["status"] == "REQUIRES_CONFIRMATION" and calls == []
        tid = gated["ticket_id"]
        listed = [t for t in st.list_confirmations("pending") if t["ticket_id"] == tid][0]
        assert listed["args"]["goal"] == "G" * 300

        # 5. Approve -> writes CONFIRMATION_APPROVED to audit_log; cross-session & tampered args rejected!
        st.resolve_confirmation(tid, "approved", resolved_by="mark", note="looks good")
        cross_ses = gw.call_tool(
            "codex.create_scene_draft",
            big_args,
            session_id=s2,
            lane="local",
            confirmation_ticket_id=tid,
        )
        assert cross_ses["status"] == "CONFIRMATION_INVALID" and calls == []
        tampered = gw.call_tool(
            "codex.create_scene_draft",
            {**big_args, "title": "Other"},
            session_id=s1,
            lane="local",
            confirmation_ticket_id=tid,
        )
        assert tampered["status"] == "CONFIRMATION_INVALID" and calls == []

        # 6. Matching session + args succeeds ONCE, replay rejected!
        ok = gw.call_tool(
            "codex.create_scene_draft",
            big_args,
            session_id=s1,
            lane="local",
            confirmation_ticket_id=tid,
        )
        assert ok["ok"] is True and ok["status"] == "ALLOWED_CONFIRMED" and len(calls) == 1
        replay = gw.call_tool(
            "codex.create_scene_draft",
            big_args,
            session_id=s1,
            lane="local",
            confirmation_ticket_id=tid,
        )
        assert replay["status"] == "CONFIRMATION_INVALID" and len(calls) == 1

        # 7. Expired ticket cannot be approved or consumed.
        exp_t = st.create_confirmation(
            expert_id=pack.expert_id,
            session_id=s1,
            tool_name="codex.create_scene_draft",
            args_json="{}",
            args_sha256="b" * 64,
            summary="expired",
            ttl_s=-5,
        )
        with pytest.raises(StateError, match="expired"):
            st.resolve_confirmation(exp_t["ticket_id"], "approved", resolved_by="mark")

        # 8. Cross-session history read via expert.session_history is forbidden.
        st.append_turn(s2, "user", "local", "SECRET_S2_TEXT")
        cross_hist = gw.call_tool(
            "expert.session_history", {"session_id": s2}, session_id=s1, lane="local"
        )
        assert cross_hist["ok"] is False and cross_hist["status"] == "EXECUTION_FAILED"

        decisions = [e["decision"] for e in st.tail_audit(30)]
        assert {
            "DENY_UNDECLARED",
            "ALLOWED_PRIVATE_READ",
            "EXECUTION_FAILED",
            "REQUIRES_CONFIRMATION",
            "CONFIRMATION_APPROVED",
            "ALLOWED_CONFIRMED",
        }.issubset(decisions)


def test_gateway_mcp_stdio_notifications_non_dict_ping_and_ticket_flow(tmp_path: Path) -> None:
    pack = load_pack(REPO_ROOT / "packs" / "codex-sage")
    with StateStore(tmp_path / "state.db", pack_root=pack.root) as st:
        sid = st.create_session(pack.expert_id, "acp-client")["session_id"]
        gw = PolicyGateway(pack, st)
        stdin = io.StringIO(
            "\n".join(
                [
                    json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
                    json.dumps(
                        {"jsonrpc": "2.0", "method": "notifications/initialized"}
                    ),  # no response!
                    json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
                    "[]",  # non-dict -> -32600, must not crash
                    "{bad",  # malformed -> -32700, must not crash
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 3,
                            "method": "tools/call",
                            "params": {
                                "name": "expert.load_skill",
                                "arguments": {"name": "nonexistent"},
                            },
                        }
                    ),  # KeyError -> structured EXECUTION_FAILED, must not crash!
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": 4,
                            "method": "tools/call",
                            "params": {
                                "name": "expert.load_skill",
                                "arguments": {"name": "outline-negotiation"},
                            },
                        }
                    ),
                ]
            )
            + "\n"
        )
        stdout = io.StringIO()
        gw.serve_mcp_stdio(session_id=sid, lane="acp-client", stdin=stdin, stdout=stdout)
        lines = [json.loads(x) for x in stdout.getvalue().splitlines() if x.strip()]
        assert lines[0]["id"] == 1
        assert lines[1]["id"] == 2 and lines[1]["result"] == {}
        assert lines[2]["error"]["code"] == -32600
        assert lines[3]["error"]["code"] == -32700
        assert (
            lines[4]["id"] == 3
            and lines[4]["result"]["structuredContent"]["status"] == "EXECUTION_FAILED"
        )
        assert lines[5]["id"] == 4 and lines[5]["result"]["structuredContent"]["ok"] is True
