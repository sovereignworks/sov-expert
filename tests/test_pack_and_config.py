"""Tests for immutable Expert Pack validation, strict router config, and LOC size gate."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from sov_expert.config import (
    ApiCheapSlotConfig,
    ConfigError,
    RouterConfig,
    SpendingApprovalRequiredError,
    SubscriptionDisabledError,
    SubscriptionLaneConfig,
    load_router_config,
)
from sov_expert.pack import MAX_INDEX_BYTES, PackValidationError, load_pack

REPO_ROOT = Path(__file__).resolve().parent.parent


def _write_minimal_pack(root: Path, *, persona: str = "You are a test expert.") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "persona.md").write_text(persona, encoding="utf-8")
    (root / "tools.yaml").write_text(
        "servers: {}\ntools:\n  - name: expert.memory_search\n    server: builtin\n"
        "    data_class: private\n    description: Demo read.\n",
        encoding="utf-8",
    )
    (root / "policy.yaml").write_text(
        "default_action: deny\naudit_classes: [private]\nrules:\n  expert.memory_search: allow\n",
        encoding="utf-8",
    )
    return root


def test_codex_sage_pack_validates_and_checks_tamper_on_lazy_load(tmp_path: Path) -> None:
    pack = load_pack(REPO_ROOT / "packs" / "codex-sage")
    assert pack.expert_id == "codex-sage"
    assert pack.index_bytes <= MAX_INDEX_BYTES
    assert "swain-scene-sequel" in pack.skills
    assert "Coaching Checklist" not in pack.index_text
    assert "Coaching Checklist" in pack.load_skill_body("swain-scene-sequel")
    assert len(pack.pack_sha256) == 64

    # Post-load mutation of a skill file must be rejected by sha256 check.
    copy_root = tmp_path / "tamper-pack"
    _write_minimal_pack(copy_root)
    sk = copy_root / "skills" / "demo-skill" / "SKILL.md"
    sk.parent.mkdir(parents=True)
    sk.write_text("---\nname: demo-skill\ndescription: Demo.\n---\nOriginal.\n", encoding="utf-8")
    loaded = load_pack(copy_root)
    sk.write_text("---\nname: demo-skill\ndescription: Demo.\n---\nTampered.\n", encoding="utf-8")
    with pytest.raises(PackValidationError, match="mutated after load"):
        loaded.load_skill_body("demo-skill")


def test_pack_rejects_state_oversize_symlink_fake_builtin_and_allow_default(tmp_path: Path) -> None:
    p1 = _write_minimal_pack(tmp_path / "p-state")
    (p1 / "state.db").write_bytes(b"sqlite")
    with pytest.raises(PackValidationError, match="forbidden runtime state"):
        load_pack(p1)

    p2 = _write_minimal_pack(tmp_path / "p-big", persona="X" * 9000)
    with pytest.raises(PackValidationError, match="exceeding limit"):
        load_pack(p2)

    p3 = _write_minimal_pack(tmp_path / "p-link")
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")
    (p3 / "leak.txt").symlink_to(outside)
    with pytest.raises(PackValidationError, match="escapes pack root"):
        load_pack(p3)

    p4 = _write_minimal_pack(tmp_path / "p-builtin")
    (p4 / "tools.yaml").write_text(
        "servers: {}\ntools:\n  - name: fake.tool\n    server: builtin\n"
        "    data_class: x\n    description: Fake.\n",
        encoding="utf-8",
    )
    with pytest.raises(PackValidationError, match="not a real builtin tool"):
        load_pack(p4)

    p5 = _write_minimal_pack(tmp_path / "p-allow")
    (p5 / "policy.yaml").write_text("default_action: allow\n", encoding="utf-8")
    with pytest.raises(PackValidationError, match="default_action"):
        load_pack(p5)


def test_router_defaults_and_strict_boolean_rejection(tmp_path: Path) -> None:
    cfg = load_router_config(REPO_ROOT / "config" / "router.example.yaml")
    assert cfg.enabled_subscriptions == ()
    assert cfg.allow_background_polling is False
    assert cfg.api_cheap.enabled is False
    assert all(not lane.allow_network for lane in cfg.subscription_lanes.values())
    assert cfg.resolve("fast-local").kind == "local"

    dis = RouterConfig(
        enabled_subscriptions=(),
        subscription_lanes={
            "sub-1": SubscriptionLaneConfig("sub-1", "acp-stdio", ("/usr/bin/python3",))
        },
        tiers={"fast-local": "local-default", "frontier-judge": "sub-1"},
    )
    with pytest.raises(SubscriptionDisabledError):
        dis.resolve("frontier-judge")
    with pytest.raises(SpendingApprovalRequiredError):
        cfg.resolve("api-cheap")

    # Quoted string booleans MUST fail closed (never bool("false") -> True).
    bad_cheap = tmp_path / "bad_cheap.yaml"
    bad_cheap.write_text(
        'api_cheap:\n  enabled: "no"\n  approved_by_mark: "false"\n', encoding="utf-8"
    )
    with pytest.raises(ConfigError, match="real YAML boolean"):
        load_router_config(bad_cheap)

    bad_net = tmp_path / "bad_net.yaml"
    bad_net.write_text(
        'subscription_lanes:\n  c:\n    vendor_profile: claude\n    command: ["/usr/bin/claude"]\n'
        '    allow_network: "false"\n',
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="real YAML boolean"):
        load_router_config(bad_net)

    with pytest.raises(ConfigError, match="Background polling"):
        RouterConfig(allow_background_polling=True)
    with pytest.raises(SpendingApprovalRequiredError):
        RouterConfig(
            api_cheap=ApiCheapSlotConfig(
                enabled=True, approved_by_mark=False, provider="openrouter", base_url="https://x"
            )
        )
    ok_sub = RouterConfig(
        enabled_subscriptions=("sandbox-acp",),
        subscription_lanes={
            "sandbox-acp": SubscriptionLaneConfig("sandbox-acp", "acp-stdio", ("/usr/bin/python3",))
        },
        tiers={"fast-local": "local-default", "frontier-judge": "sandbox-acp"},
    )
    assert ok_sub.resolve("frontier-judge").kind == "subscription"


def test_size_gate_counts_sov_expert_and_apps_and_rejects_oversize(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location(
        "size_gate", REPO_ROOT / "scripts" / "size_gate.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    ok, total, rows, violations = mod.check_repo(REPO_ROOT)
    assert ok is True
    assert violations == []
    stmt_cap, loc_cap = mod._load_caps_and_budget(REPO_ROOT)
    assert stmt_cap is not None and loc_cap >= mod.MAX_CORE_KIT_LOC
    assert total <= loc_cap
    assert any(r[0] == "apps/codex_mcp.py" for r in rows)

    # Synthetic violation (>260 AST statements in apps/) and multi-stmt line must fail the gate.
    (tmp_path / "sov_expert").mkdir()
    (tmp_path / "sov_expert" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "apps").mkdir()
    (tmp_path / "apps" / "huge.py").write_text("x = 1\n" * 270 + "a = 1; b = 2\n", encoding="utf-8")
    ok2, _, _, v2 = mod.check_repo(tmp_path)
    assert ok2 is False
    assert any("stmts > 260" in msg for msg in v2)
    assert any("multi-statement" in msg for msg in v2)
