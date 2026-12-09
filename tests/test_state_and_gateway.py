"""Real SQLite+FTS5 state and deterministic MCP Policy Gateway tests."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest

from sov_expert.gateway import PolicyGateway
from sov_expert.pack import load_pack
from sov_expert.state import StateError, StateStore

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_state_store_refuses_db_inside_pack(tmp_path: Path) -> None:
    pack = load_pack(REPO_ROOT / "packs" / "codex-sage")
    with pytest.raises(StateError, match="must not live inside pack"):
        StateStore(pack.root / "inside.db", pack_root=pack.root)


def test_fts5_memory_search_handles_special_chars_and_exports_markdown(tmp_path: Path) -> None:
    with StateStore(tmp_path / "state.db") as st:
        st.add_memory("codex-sage", "protagonist", "Mara Vance hates flying airships.", "cast")
        st.add_memory("codex-sage", "pacing", "Act II midpoint hits at 50% word count.", "outline")

        hits = st.search_memory("codex-sage", "Mara airships")
        assert len(hits) == 1
        assert hits[0]["key"] == "protagonist"

        # FTS5 syntax punctuation must never raise sqlite3.OperationalError.
        weird = st.search_memory("codex-sage", '"airships" OR (NEAR/2 -broken*)')
        assert any(h["key"] == "protagonist" for h in weird)

        md = st.export_memories_markdown("codex-sage")
        assert "## protagonist `cast`" in md
        assert "Mara Vance" in md


def test_gateway_enforces_undeclared_audit_and_single_use_confirmations(tmp_path: Path) -> None:
    pack = load_pack(REPO_ROOT / "packs" / "codex-sage")
    calls: list[dict[str, Any]] = []

    with StateStore(tmp_path / "state.db", pack_root=pack.root) as st:
        sess = st.create_session(pack.expert_id, "local-default")
        gw = PolicyGateway(
            pack,
            st,
            handlers={
                "codex.list_stories": lambda _a: {"stories": [{"id": 1, "title": "Skyfall"}]},
                "codex.create_scene_draft": lambda a: (calls.append(a) or {"scene": {"id": 99}}),
            },
        )

        # 1. Undeclared tool denied and audited.
        denied = gw.call_tool("shell.exec", {"cmd": "rm -rf /"}, session_id=sess["session_id"], lane="local")
        assert denied["ok"] is False
        assert denied["status"] == "DENIED"

        # 2. Private read allowed and audit-logged.
        read_res = gw.call_tool("codex.list_stories", {}, session_id=sess["session_id"], lane="local")
        assert read_res["ok"] is True
        assert read_res["status"] == "ALLOWED_PRIVATE_READ"

        # 3. Write tool gated by REQUIRES_CONFIRMATION; handler MUST NOT execute.
        args = {"story_id": 1, "title": "Airship Ambush"}
        gated = gw.call_tool("codex.create_scene_draft", args, session_id=sess["session_id"], lane="local")
        assert gated["ok"] is False
        assert gated["status"] == "REQUIRES_CONFIRMATION"
        assert calls == []
        tid = gated["ticket_id"]

        # 4. Unapproved ticket rejected.
        unapproved = gw.call_tool(
            "codex.create_scene_draft",
            args,
            session_id=sess["session_id"],
            lane="local",
            confirmation_ticket_id=tid,
        )
        assert unapproved["status"] == "CONFIRMATION_INVALID"
        assert calls == []

        # 5. Approve ticket, then try tampered args -> rejected!
        st.resolve_confirmation(tid, "approved", resolved_by="mark", note="ok")
        tampered = gw.call_tool(
            "codex.create_scene_draft",
            {"story_id": 1, "title": "Tampered Title"},
            session_id=sess["session_id"],
            lane="local",
            confirmation_ticket_id=tid,
        )
        assert tampered["status"] == "CONFIRMATION_INVALID"
        assert calls == []

        # 6. Execute with matching args -> succeeds once!
        ok = gw.call_tool(
            "codex.create_scene_draft",
            args,
            session_id=sess["session_id"],
            lane="local",
            confirmation_ticket_id=tid,
        )
        assert ok["ok"] is True
        assert ok["status"] == "ALLOWED_CONFIRMED"
        assert len(calls) == 1

        # 7. Replay of consumed ticket -> rejected!
        replay = gw.call_tool(
            "codex.create_scene_draft",
            args,
            session_id=sess["session_id"],
            lane="local",
            confirmation_ticket_id=tid,
        )
        assert replay["status"] == "CONFIRMATION_INVALID"
        assert len(calls) == 1

        # Audit log recorded every step.
        decisions = [e["decision"] for e in st.tail_audit(20)]
        assert "DENY_UNDECLARED" in decisions
        assert "ALLOWED_PRIVATE_READ" in decisions
        assert "REQUIRES_CONFIRMATION" in decisions
        assert "ALLOWED_CONFIRMED" in decisions


def test_gateway_mcp_stdio_protocol_and_malformed_json(tmp_path: Path) -> None:
    pack = load_pack(REPO_ROOT / "packs" / "codex-sage")
    with StateStore(tmp_path / "state.db", pack_root=pack.root) as st:
        sess = st.create_session(pack.expert_id, "acp-client")
        gw = PolicyGateway(pack, st)
        stdin = io.StringIO(
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
            + "\n"
            + "{bad json\n"
            + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
            + "\n"
            + json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "expert.load_skill", "arguments": {"name": "outline-negotiation"}},
                }
            )
            + "\n"
        )
        stdout = io.StringIO()
        gw.serve_mcp_stdio(session_id=sess["session_id"], lane="acp-client", stdin=stdin, stdout=stdout)
        lines = [json.loads(x) for x in stdout.getvalue().splitlines() if x.strip()]
        assert lines[0]["result"]["serverInfo"]["name"] == "sov-expert-gateway"
        assert lines[1]["error"]["code"] == -32700
        assert any(t["name"] == "codex.list_stories" for t in lines[2]["result"]["tools"])
        assert lines[3]["result"]["structuredContent"]["ok"] is True
        assert "Unlinked Pile" in lines[3]["result"]["structuredContent"]["result"]["body"]
