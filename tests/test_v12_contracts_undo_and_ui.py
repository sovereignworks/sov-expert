"""Tests for sov-expert v1.2: JSON Schema 2020-12 contracts, ChangesetStore undo/redo, Tier-1 reversible_write, and MCP Apps ui:// resources."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sov_expert.changesets import ChangesetStore
from sov_expert.gateway import PolicyGateway
from sov_expert.pack import PackValidationError, compose_packs, load_pack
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
    assert load_schema("sov.book.brief@1")["$schema"].endswith("2020-12/schema")

    brief = validate_contract(
        "sov.book.brief@1",
        {
            "title": "Clockwork Harbor",
            "author": "Ken Mercer",
            "genre": "Cozy Mystery",
            "page_count": 312,
            "paper_type": "cream",
            "trim_size": "6x9",
        },
    )
    assert brief["title"] == "Clockwork Harbor"

    art = validate_contract(
        "sov.artwork.asset@1",
        {
            "asset_id": "art_01",
            "uri": "file:///tmp/art.png",
            "mime_type": "image/png",
            "width_px": 2400,
            "height_px": 3600,
            "sha256": "a" * 64,
            "provenance": "upload",
            "effective_dpi": 300.0,
        },
    )
    assert art["width_px"] == 2400

    pkg = validate_contract(
        "sov.cover.package@1",
        {
            "project_id": "cov_01",
            "book_title": "Clockwork Harbor",
            "formats": [
                {
                    "format_id": "kdp_ebook",
                    "kind": "kdp_ebook",
                    "uri": "file:///tmp/ebook.jpg",
                    "mime_type": "image/jpeg",
                    "sha256": "b" * 64,
                    "width_in": 5.333,
                    "height_in": 8.533,
                    "dpi": 300,
                }
            ],
            "preflight": {"passed": True, "checks": [{"name": "dpi", "ok": True, "detail": "300"}]},
        },
    )
    assert pkg["preflight"]["passed"] is True

    with pytest.raises(ContractValidationError):
        validate_contract("sov.book.brief@1", {"title": "Missing Author"})
    with pytest.raises(ContractValidationError):
        validate_contract("sov.artwork.asset@1", {"asset_id": "x", "sha256": "bad"})
    with pytest.raises(ContractValidationError):
        load_schema("../etc/passwd@1")


def test_changeset_store_atomic_undo_redo_and_branch_clear(tmp_path: Path) -> None:
    store = ChangesetStore(tmp_path / "undo.sqlite")
    state: dict[str, dict[str, object]] = {}

    def apply(table: str, entity_id: str, op: str, val: dict[str, object] | None) -> None:
        key = f"{table}:{entity_id}"
        if op == "DELETE":
            state.pop(key, None)
        else:
            assert val is not None
            state[key] = dict(val)

    try:
        # Turn 1: create project + set layout
        state["project:p1"] = {"title": "Draft 1", "font": "Serif"}
        cs1 = store.record(
            scope="cover:p1",
            actor="agent:c1",
            tool_name="cover.update_layout",
            summary="Create draft",
            events=[
                {
                    "entity_table": "project",
                    "entity_id": "p1",
                    "op_type": "INSERT",
                    "old_value": None,
                    "new_value": dict(state["project:p1"]),
                }
            ],
        )
        # Turn 2: update font + title in one atomic changeset
        old = dict(state["project:p1"])
        state["project:p1"] = {"title": "Draft 2", "font": "Cinzel"}
        cs2 = store.record(
            scope="cover:p1",
            actor="agent:c2",
            tool_name="cover.update_layout",
            summary="Switch font to Cinzel",
            events=[
                {
                    "entity_table": "project",
                    "entity_id": "p1",
                    "op_type": "UPDATE",
                    "old_value": old,
                    "new_value": dict(state["project:p1"]),
                }
            ],
        )
        assert cs1["changeset_id"] != cs2["changeset_id"]

        # Undo turn 2 -> restores Draft 1 / Serif
        u1 = store.undo_last("cover:p1", applier=apply)
        assert u1 is not None and u1["status"] == "undone"
        assert state["project:p1"] == {"title": "Draft 1", "font": "Serif"}

        # Redo turn 2 -> restores Draft 2 / Cinzel
        r1 = store.redo_next("cover:p1", applier=apply)
        assert r1 is not None and r1["status"] == "applied"
        assert state["project:p1"] == {"title": "Draft 2", "font": "Cinzel"}

        # Undo turn 2, then record new Turn 3 -> clears undone redo stack
        store.undo_last("cover:p1", applier=apply)
        state["project:p1"] = {"title": "Draft 3", "font": "Sans"}
        store.record(
            scope="cover:p1",
            actor="user",
            tool_name="cover.update_layout",
            summary="Manual edit",
            events=[
                {
                    "entity_table": "project",
                    "entity_id": "p1",
                    "op_type": "UPDATE",
                    "old_value": {"title": "Draft 1", "font": "Serif"},
                    "new_value": dict(state["project:p1"]),
                }
            ],
        )
        assert store.redo_next("cover:p1", applier=apply) is None
        assert len(store.list_history("cover:p1")) == 2
    finally:
        store.close()


def _make_pack(root: Path, *, name: str, ui_uri: str) -> Path:
    pdir = root / name
    (pdir / "skills" / "guide").mkdir(parents=True)
    (pdir / "ui").mkdir(parents=True)
    (pdir / "persona.md").write_text(f"You are {name}.\n", encoding="utf-8")
    (pdir / "skills" / "guide" / "SKILL.md").write_text(
        "---\nname: guide\ndescription: Domain guide\n---\nFollow print rules.\n",
        encoding="utf-8",
    )
    (pdir / "ui" / "preview.html").write_text("<div>MCP App Preview</div>", encoding="utf-8")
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
    ui_resource: "{ui_uri}"
    input_schema:
      type: object
      properties:
        title: {{type: string}}
  - name: "{name}.buggy_edit"
    server: "svc_{name}"
    data_class: "local_project"
    description: "Broken edit missing changeset_id"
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
  "{name}.buggy_edit": reversible_write
""",
        encoding="utf-8",
    )
    return pdir


def test_reversible_write_policy_and_mcp_apps_ui_resources(tmp_path: Path) -> None:
    p1 = _make_pack(tmp_path / "packs", name="cover", ui_uri="ui://cover/preview")
    pack = load_pack(p1)
    state = StateStore(tmp_path / "state.db", pack_roots=pack.all_roots())
    try:
        sess = state.create_session(
            pack.expert_id, active_lane="local", pack_sha256=pack.pack_sha256, scope="cover:1"
        )
        gw = PolicyGateway(
            pack,
            state,
            handlers={
                "cover.edit": lambda args: {"changeset_id": "cs_abc123", "title": args["title"]},
                "cover.buggy_edit": lambda _args: {"title": "no changeset id"},
            },
        )
        # 1) Tier-1 reversible_write executes without confirmation ticket and returns undo metadata
        ok_res = gw.call_tool(
            "cover.edit", {"title": "Revised"}, session_id=sess["session_id"], lane="local"
        )
        assert ok_res["ok"] is True
        assert ok_res["status"] == "ALLOWED_REVERSIBLE_WRITE"
        assert ok_res["changeset_id"] == "cs_abc123"
        assert ok_res["undo_available"] is True

        # 2) Reversible tool omitting changeset_id fails closed!
        bad_res = gw.call_tool("cover.buggy_edit", {}, session_id=sess["session_id"], lane="local")
        assert bad_res["ok"] is False
        assert bad_res["status"] == "REVERSIBLE_CONTRACT_VIOLATION"

        # 3) MCP Apps (io.modelcontextprotocol/ui) initialize + tools/list + resources/list + resources/read
        init_rep = json.loads(
            gw.handle_mcp_request(
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize"}),
                session_id=sess["session_id"],
                lane="local",
            )
            or "{}"
        )
        assert "io.modelcontextprotocol/ui" in init_rep["result"]["capabilities"]["extensions"]

        tools_rep = json.loads(
            gw.handle_mcp_request(
                json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
                session_id=sess["session_id"],
                lane="local",
            )
            or "{}"
        )
        edit_tool = next(t for t in tools_rep["result"]["tools"] if t["name"] == "cover.edit")
        assert edit_tool["_meta"]["ui"]["resourceUri"] == "ui://cover/preview"

        res_list = json.loads(
            gw.handle_mcp_request(
                json.dumps({"jsonrpc": "2.0", "id": 3, "method": "resources/list"}),
                session_id=sess["session_id"],
                lane="local",
            )
            or "{}"
        )
        assert res_list["result"]["resources"][0]["uri"] == "ui://cover/preview"

        res_read = json.loads(
            gw.handle_mcp_request(
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "resources/read",
                        "params": {"uri": "ui://cover/preview"},
                    }
                ),
                session_id=sess["session_id"],
                lane="local",
            )
            or "{}"
        )
        assert "MCP App Preview" in res_read["result"]["contents"][0]["text"]

        # 4) Tampered UI file fails closed via SHA-256 check!
        (p1 / "ui" / "preview.html").write_text("<script>evil()</script>", encoding="utf-8")
        with pytest.raises(PackValidationError):
            pack.load_ui_resource("ui://cover/preview")

        # 5) Multi-pack UI resource collision fails closed!
        p2 = _make_pack(tmp_path / "packs2", name="other", ui_uri="ui://cover/preview")
        (p1 / "ui" / "preview.html").write_text("<div>MCP App Preview</div>", encoding="utf-8")
        with pytest.raises(PackValidationError):
            compose_packs([p1, p2])
    finally:
        state.close()
