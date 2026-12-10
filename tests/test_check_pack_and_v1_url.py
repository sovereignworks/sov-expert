"""Tests for sov-expert v1.3: /v1 URL normalization and `sov-expert check-pack` contract validator."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from sov_expert.acp import _chat_completions_url
from sov_expert.check_pack import check_pack, read_pack_manifest_strict
from sov_expert.cli import main


def _make_sample_pack(tmp_path: Path, manifest_text: str | None = None) -> Path:
    root = tmp_path / "demo-pack"
    (root / "skills" / "ops").mkdir(parents=True)
    (root / "ui").mkdir(parents=True)
    (root / "persona.md").write_text("# Demo Expert\n", encoding="utf-8")
    (root / "skills" / "ops" / "SKILL.md").write_text(
        "---\nname: ops\ndescription: Demo ops skill.\n---\nUse demo.status.\n",
        encoding="utf-8",
    )
    (root / "ui" / "card.html").write_text("<!doctype html><html></html>", encoding="utf-8")
    (root / "tools.yaml").write_text(
        'servers:\n  demo:\n    command: ["/usr/bin/python3", "-I", "-m", "demo"]\n'
        'ui_resources:\n  - uri: "ui://demo-pack/card"\n    name: "Demo Card"\n'
        '    description: "Card"\n    path: "ui/card.html"\n    mime_type: "text/html;profile=mcp-app"\n'
        'tools:\n  - name: "demo.status"\n    server: "demo"\n    data_class: "ops"\n'
        '    description: "Read status"\n    ui_resource: "ui://demo-pack/card"\n'
        '    input_schema: { type: object, additionalProperties: false, required: ["id"], properties: { id: { type: string } } }\n'
        '  - name: "demo.deploy"\n    server: "demo"\n    data_class: "ops"\n'
        '    description: "Deploy"\n    input_schema: { type: object, properties: { id: { type: string } } }\n',
        encoding="utf-8",
    )
    (root / "policy.yaml").write_text(
        "default_action: deny\nmax_index_bytes: 8192\naudit_classes:\n  - ops\n"
        "rules:\n  demo.status: allow\n  demo.deploy: confirm\n",
        encoding="utf-8",
    )
    if manifest_text is not None:
        (root / "sov-app.toml").write_text(manifest_text, encoding="utf-8")
    return root


def test_chat_completions_url_normalizes_path_query_host_and_scheme() -> None:
    assert (
        _chat_completions_url("http://100.66.121.4:8070")
        == "http://100.66.121.4:8070/v1/chat/completions"
    )
    assert (
        _chat_completions_url("http://100.66.121.4:8070/v1")
        == "http://100.66.121.4:8070/v1/chat/completions"
    )
    assert (
        _chat_completions_url("http://100.66.121.4:8070/v1/")
        == "http://100.66.121.4:8070/v1/chat/completions"
    )
    assert (
        _chat_completions_url("http://100.66.121.4:8070/")
        == "http://100.66.121.4:8070/v1/chat/completions"
    )
    assert (
        _chat_completions_url("http://100.66.121.4:8070/v1/chat/completions")
        == "http://100.66.121.4:8070/v1/chat/completions"
    )
    # Host literally named "v1" MUST NOT be confused with a /v1 path!
    assert _chat_completions_url("http://v1") == "http://v1/v1/chat/completions"
    # Query string preserved cleanly!
    assert (
        _chat_completions_url("http://127.0.0.1:8070/v1?api-version=2")
        == "http://127.0.0.1:8070/v1/chat/completions?api-version=2"
    )
    for bad in ("", "file:///etc/passwd", "ftp://127.0.0.1:8070"):
        with pytest.raises(ValueError, match="base_url"):
            _chat_completions_url(bad)


def test_check_pack_validates_manifest_scope_widget_and_rejects_violations(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    good_toml = (
        "schema_version = 1\n\n"
        "[app]\n"
        'id = "demo"\nname = "Demo App"\nversion = "0.1.0"\nkind = "sov-app"\n'
        'pack_dir = "packs/demo-pack"\nui_resource = "ui://demo-pack/card"\n\n'
        "[contracts]\n"
        'consumes = []\nproduces = ["sov.demo.status@1"]\n\n'
        "[scope]\n"
        'tool_prefix = "demo."\nprefix = "demo:"\narg_key = "id"\nvalue_format = "slug"\n'
        "scopeless_tools = []\n\n"
        "[widget]\n"
        'uri = "ui://demo-pack/card"\nallowed_tools = ["demo.status"]\n\n'
        "[[widget.quick_actions]]\n"
        'label = "Refresh Demo"\ntool = "demo.status"\nscope = "demo:main"\nargs = { id = "main" }\n'
    )
    pack = _make_sample_pack(tmp_path, good_toml)
    res = check_pack(pack)
    assert res["ok"] is True
    assert len(res["manifest_sha256"]) == 64
    assert main(["--json", "check-pack", str(pack)]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True

    # 1. Widget allowed_tools & quick_actions MUST reject Tier-2 confirm tools and unbound tools!
    bad_w = good_toml.replace('allowed_tools = ["demo.status"]', 'allowed_tools = ["demo.deploy"]')
    bw_res = check_pack(_make_sample_pack(tmp_path / "bw", bad_w))
    assert bw_res["ok"] is False
    assert any("requires policy 'allow'" in e for e in bw_res["errors"])

    bad_qa = good_toml.replace('tool = "demo.status"', 'tool = "demo.deploy"')
    bqa_res = check_pack(_make_sample_pack(tmp_path / "bqa", bad_qa))
    assert bqa_res["ok"] is False
    assert any("requires policy 'allow'" in e for e in bqa_res["errors"])
    assert any("must be in widget.allowed_tools" in e for e in bqa_res["errors"])

    # 2. Type-strictness: bool schema_version, falsy allowed_tools=false, pack_dir traversal, mismatched scope!
    bad_types = (
        good_toml.replace("schema_version = 1", "schema_version = true")
        .replace('pack_dir = "packs/demo-pack"', 'pack_dir = "../../etc"')
        .replace('allowed_tools = ["demo.status"]', "allowed_tools = false")
        .replace('scope = "demo:main"', 'scope = "demo:other"')
    )
    bt_res = check_pack(_make_sample_pack(tmp_path / "bt", bad_types))
    assert bt_res["ok"] is False
    assert any("integer 1" in e for e in bt_res["errors"])
    assert any("pack_dir" in e for e in bt_res["errors"])
    assert any("allowed_tools must be a list" in e for e in bt_res["errors"])
    assert any("must match" in e for e in bt_res["errors"])
    assert main(["--json", "check-pack", str(tmp_path / "bt" / "demo-pack")]) == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False

    # 2b. Missing scope key with scope="demo:None" and non-string scope arg MUST be rejected!
    none_spoof = good_toml.replace(
        'scope = "demo:main"\nargs = { id = "main" }', 'scope = "demo:None"\nargs = {}'
    )
    ns_res = check_pack(_make_sample_pack(tmp_path / "ns", none_spoof))
    assert ns_res["ok"] is False
    assert any("missing scope key" in e for e in ns_res["errors"])

    int_spoof = good_toml.replace(
        'scope = "demo:main"\nargs = { id = "main" }', 'scope = "demo:7"\nargs = { id = 7 }'
    )
    is_res = check_pack(_make_sample_pack(tmp_path / "is", int_spoof))
    assert is_res["ok"] is False
    assert any("invalid for 'slug'" in e for e in is_res["errors"])

    # 3. Symlinked sov-app.toml MUST fail closed via O_NOFOLLOW!
    sym_pack = _make_sample_pack(tmp_path / "sym", None)
    outside = tmp_path / "outside.toml"
    outside.write_text(good_toml, encoding="utf-8")
    (sym_pack / "sov-app.toml").symlink_to(outside)
    with pytest.raises(ValueError):
        read_pack_manifest_strict(sym_pack)

    # 4. Orphan policy rule & forbidden env_allowlist MUST fail consistency check!
    bad_cons = tmp_path / "cons" / "demo-pack"
    shutil.copytree(pack, bad_cons)
    (bad_cons / "policy.yaml").write_text(
        "default_action: deny\nmax_index_bytes: 8192\naudit_classes:\n  - ops\n"
        "rules:\n  demo.status: allow\n  demo.deploy: confirm\n  demo.orphan: allow\n",
        encoding="utf-8",
    )
    (bad_cons / "tools.yaml").write_text(
        (bad_cons / "tools.yaml")
        .read_text(encoding="utf-8")
        .replace(
            'command: ["/usr/bin/python3", "-I", "-m", "demo"]',
            'command: ["/usr/bin/python3", "-I", "-m", "demo"]\n    env_allowlist: ["LD_PRELOAD"]',
        ),
        encoding="utf-8",
    )
    c_res = check_pack(bad_cons)
    assert c_res["ok"] is False
    assert any("orphan" in e for e in c_res["errors"])
    assert any("LD_PRELOAD" in e for e in c_res["errors"])
