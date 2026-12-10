"""Tests for sov-expert v1.2: schemas, atomic SQLite ChangesetStore, Tier-1 reversible_write, and MCP Apps ui://."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

import pytest

from sov_expert.changesets import ChangesetStore
from sov_expert.gateway import PolicyGateway
from sov_expert.pack import PackValidationError, load_pack
from sov_expert.schemas import (
    ContractValidationError,
    list_contracts,
    load_schema,
    validate_contract,
)
from sov_expert.state import StateStore


def test_versioned_json_schema_2020_12_contracts_and_rejections() -> None:
    contracts = list_contracts()
    assert {"sov.book.brief@1", "sov.artwork.asset@1", "sov.cover.package@1"}.issubset(contracts)
    s1 = load_schema("sov.book.brief@1")
    s1["mutated"] = True
    assert "mutated" not in load_schema("sov.book.brief@1")

    brief = validate_contract(
        "sov.book.brief@1",
        {
            "title": "Clockwork Harbor",
            "author": "Ken Mercer",
            "genre": "Cozy Mystery",
            "page_count": 312,
        },
    )
    assert brief["title"] == "Clockwork Harbor"
    with pytest.raises(ContractValidationError):
        validate_contract("sov.book.brief@1", {"title": "Missing Author"})
    with pytest.raises(ContractValidationError):
        load_schema("../etc/passwd@1")


def test_changeset_store_shared_transaction_rollback_and_concurrent_undo(tmp_path: Path) -> None:
    store = ChangesetStore(tmp_path / "undo.sqlite")
    store.conn.execute("CREATE TABLE items (id TEXT PRIMARY KEY, val TEXT NOT NULL)")

    def db_apply(
        conn: sqlite3.Connection, _table: str, entity_id: str, op: str, val: dict[str, Any] | None
    ) -> None:
        if op == "DELETE":
            conn.execute("DELETE FROM items WHERE id=?", (entity_id,))
        else:
            assert val is not None
            conn.execute("INSERT OR REPLACE INTO items VALUES (?, ?)", (entity_id, str(val["val"])))

    try:
        cs1 = store.record(
            scope="cover:p1",
            actor="agent:c1",
            tool_name="cover.edit",
            summary="Create item",
            events=[
                {
                    "entity_table": "items",
                    "entity_id": "p1",
                    "op_type": "INSERT",
                    "old_value": None,
                    "new_value": {"val": "v1"},
                }
            ],
            applier=db_apply,
        )
        assert store.verify_applied(cs1["changeset_id"], "cover:p1") is True
        assert store.verify_applied(cs1["changeset_id"], "cover:other") is False

        # Mid-replay applier failure must roll back BOTH domain rows AND changeset status atomically!
        store.record(
            scope="cover:p1",
            actor="agent:c2",
            tool_name="cover.edit",
            summary="Update 2 items",
            events=[
                {
                    "entity_table": "items",
                    "entity_id": "p1",
                    "op_type": "UPDATE",
                    "old_value": {"val": "v1"},
                    "new_value": {"val": "v2"},
                },
                {
                    "entity_table": "items",
                    "entity_id": "p2",
                    "op_type": "INSERT",
                    "old_value": None,
                    "new_value": {"val": "x2"},
                },
            ],
            applier=db_apply,
        )
        seen = 0

        def flaky_apply(
            conn: sqlite3.Connection, t: str, eid: str, op: str, val: dict[str, Any] | None
        ) -> None:
            nonlocal seen
            seen += 1
            if seen == 2:
                raise RuntimeError("boom_mid_replay")
            db_apply(conn, t, eid, op, val)

        with pytest.raises(RuntimeError, match="boom_mid_replay"):
            store.undo_last("cover:p1", applier=flaky_apply)
        # p2 must still exist because SQLite rolled back the entire transaction!
        rows = dict(store.conn.execute("SELECT id, val FROM items").fetchall())
        assert rows == {"p1": "v2", "p2": "x2"}

        # Concurrent double-undo on same scope must replay the latest changeset ONCE, not twice!
        results: list[dict[str, Any] | None] = []
        barrier = threading.Barrier(2)

        def worker() -> None:
            barrier.wait()
            results.append(store.undo_last("cover:p1", applier=db_apply))

        threads = [threading.Thread(target=worker), threading.Thread(target=worker)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        ids = [r["changeset_id"] for r in results if r is not None]
        assert len(ids) == 2 and len(set(ids)) == 2
        assert store.conn.execute("SELECT COUNT(*) FROM items").fetchone()[0] == 0

        # Redo restores both in forward order
        assert store.redo_next("cover:p1", applier=db_apply) is not None
        assert store.redo_next("cover:p1", applier=db_apply) is not None
        assert dict(store.conn.execute("SELECT id, val FROM items").fetchall()) == {
            "p1": "v2",
            "p2": "x2",
        }
    finally:
        store.close()


def _make_pack(root: Path, *, name: str, ui_uri: str, tool_ui: str | None = None) -> Path:
    pdir = root / name
    (pdir / "skills" / "guide").mkdir(parents=True)
    (pdir / "ui").mkdir(parents=True)
    (pdir / "persona.md").write_text(f"You are {name}.\n", encoding="utf-8")
    (pdir / "skills" / "guide" / "SKILL.md").write_text(
        "---\nname: guide\ndescription: Domain guide\n---\nFollow print rules.\n",
        encoding="utf-8",
    )
    (pdir / "ui" / "preview.html").write_text("<div>MCP App Preview</div>", encoding="utf-8")
    t_ui = tool_ui if tool_ui is not None else ui_uri
    (pdir / "tools.yaml").write_text(
        f"""
servers:
  svc_{name}:
    command: ["python3", "-c", "pass"]
ui_resources:
  - uri: "{ui_uri}"
    name: "Cover Preview"
    description: "Interactive cover canvas"
    path: "ui/preview.html"
tools:
  - name: "{name}.edit"
    server: "svc_{name}"
    data_class: "local_project"
    description: "Undoable edit"
    ui_resource: "{t_ui}"
    input_schema:
      type: object
      properties:
        title: {{type: string}}
  - name: "{name}.forged_edit"
    server: "svc_{name}"
    data_class: "local_project"
    description: "Forged changeset_id"
    input_schema:
      type: object
      properties: {{}}
""",
        encoding="utf-8",
    )
    (pdir / "policy.yaml").write_text(
        f"""
default_action: deny
audit_classes: [local_project]
rules:
  "{name}.edit": reversible_write
  "{name}.forged_edit": reversible_write
""",
        encoding="utf-8",
    )
    return pdir


def test_verified_reversible_write_and_namespaced_ui_resources(tmp_path: Path) -> None:
    # Dangling or cross-pack ui_resource MUST fail at load_pack time!
    bad_uri_pack = _make_pack(tmp_path / "bad_ns", name="alpha", ui_uri="ui://beta/preview")
    with pytest.raises(PackValidationError, match="must be unique and start with 'ui://alpha/'"):
        load_pack(bad_uri_pack)
    dangling = _make_pack(
        tmp_path / "dangling",
        name="alpha",
        ui_uri="ui://alpha/preview",
        tool_ui="ui://alpha/missing",
    )
    with pytest.raises(PackValidationError, match="references undeclared ui_resource"):
        load_pack(dangling)

    p1 = _make_pack(tmp_path / "packs", name="cover", ui_uri="ui://cover/preview")
    pack = load_pack(p1)
    cs_store = ChangesetStore(tmp_path / "cs.db")
    state = StateStore(tmp_path / "state.db", pack_roots=pack.all_roots())
    try:
        sess = state.create_session(
            pack.expert_id, active_lane="local", pack_sha256=pack.pack_sha256, scope="cover:1"
        )

        def real_edit(args: dict[str, Any]) -> dict[str, Any]:
            rec = cs_store.record(
                scope="cover:1",
                actor="agent",
                tool_name="cover.edit",
                summary="edit",
                events=[
                    {
                        "entity_table": "c",
                        "entity_id": "1",
                        "op_type": "UPDATE",
                        "old_value": {},
                        "new_value": args,
                    }
                ],
            )
            return {"changeset_id": rec["changeset_id"], "title": args["title"]}

        gw = PolicyGateway(
            pack,
            state,
            handlers={
                "cover.edit": real_edit,
                "cover.forged_edit": lambda _a: {"changeset_id": "cs_forged_999"},
            },
            changeset_verifier=cs_store.verify_applied,
        )
        # Verified Tier-1 reversible write succeeds with undo_available=True
        ok_res = gw.call_tool(
            "cover.edit", {"title": "OK"}, session_id=sess["session_id"], lane="local"
        )
        assert ok_res["ok"] is True and ok_res["undo_available"] is True

        # Forged changeset_id fails closed when verifier is attached!
        forged = gw.call_tool("cover.forged_edit", {}, session_id=sess["session_id"], lane="local")
        assert forged["ok"] is False
        assert forged["status"] == "REVERSIBLE_CONTRACT_VIOLATION"
        assert forged["undo_available"] is False

        # Tampered UI resource returns clean JSON-RPC error through resources/read (no unhandled exception)
        (p1 / "ui" / "preview.html").write_text("<script>evil()</script>", encoding="utf-8")
        err_rep = json.loads(
            gw.handle_mcp_request(
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 9,
                        "method": "resources/read",
                        "params": {"uri": "ui://cover/preview"},
                    }
                ),
                session_id=sess["session_id"],
                lane="local",
            )
            or "{}"
        )
        assert err_rep["error"]["code"] == -32002
    finally:
        state.close()
        cs_store.close()
