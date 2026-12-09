"""Tests for immutable Expert Pack validation and Router/Subscription safety config."""

from __future__ import annotations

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
        "servers: {}\ntools:\n  - name: demo.read\n    server: builtin\n"
        "    data_class: private\n    description: Demo read.\n",
        encoding="utf-8",
    )
    (root / "policy.yaml").write_text(
        "default_action: deny\naudit_classes: [private]\nrules:\n  demo.read: allow\n",
        encoding="utf-8",
    )
    return root


def test_codex_sage_pack_validates_and_loads_skills_lazily() -> None:
    pack = load_pack(REPO_ROOT / "packs" / "codex-sage")
    assert pack.expert_id == "codex-sage"
    assert pack.index_bytes <= MAX_INDEX_BYTES
    assert "swain-scene-sequel" in pack.skills
    assert "outline-negotiation" in pack.skills
    # Full skill body must NOT be stuffed into the initial index.
    assert "Coaching Checklist" not in pack.index_text
    body = pack.load_skill_body("swain-scene-sequel")
    assert "Coaching Checklist" in body
    assert len(pack.pack_sha256) == 64


def test_pack_rejects_runtime_state_inside_folder(tmp_path: Path) -> None:
    pack_dir = _write_minimal_pack(tmp_path / "my-expert")
    (pack_dir / "state.db").write_bytes(b"sqlite")
    with pytest.raises(PackValidationError, match="forbidden runtime state"):
        load_pack(pack_dir)


def test_pack_rejects_oversized_initial_index(tmp_path: Path) -> None:
    pack_dir = _write_minimal_pack(tmp_path / "big-expert", persona="X" * 9000)
    with pytest.raises(PackValidationError, match="exceeding limit"):
        load_pack(pack_dir)


def test_pack_rejects_symlink_escape(tmp_path: Path) -> None:
    pack_dir = _write_minimal_pack(tmp_path / "link-expert")
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")
    (pack_dir / "leak.txt").symlink_to(outside)
    with pytest.raises(PackValidationError, match="escapes pack root"):
        load_pack(pack_dir)


def test_pack_rejects_allow_default_policy(tmp_path: Path) -> None:
    pack_dir = _write_minimal_pack(tmp_path / "loose-expert")
    (pack_dir / "policy.yaml").write_text("default_action: allow\n", encoding="utf-8")
    with pytest.raises(PackValidationError, match="default_action"):
        load_pack(pack_dir)


def test_router_defaults_disable_subscriptions_polling_and_paid_api() -> None:
    cfg = load_router_config(REPO_ROOT / "config" / "router.example.yaml")
    assert cfg.enabled_subscriptions == ()
    assert cfg.allow_background_polling is False
    assert cfg.api_cheap.enabled is False

    # Fast-local resolves cleanly.
    resolved = cfg.resolve("fast-local")
    assert resolved.kind == "local"

    # Subscriptions fail closed by default.
    with pytest.raises(SubscriptionDisabledError):
        cfg.resolve("frontier-judge")

    # Paid api-cheap slot fails closed by default.
    with pytest.raises(SpendingApprovalRequiredError):
        cfg.resolve("api-cheap")


def test_router_forbids_background_polling_and_unapproved_spending() -> None:
    with pytest.raises(ConfigError, match="Background polling"):
        RouterConfig(allow_background_polling=True)

    with pytest.raises(SpendingApprovalRequiredError):
        RouterConfig(
            api_cheap=ApiCheapSlotConfig(
                enabled=True, approved_by_mark=False, provider="openrouter", base_url="https://x"
            )
        )

    cfg = RouterConfig(
        enabled_subscriptions=("claude-acp",),
        subscription_lanes={
            "claude-acp": SubscriptionLaneConfig(
                name="claude-acp", vendor_profile="claude", command=("claude", "acp")
            )
        },
        tiers={"fast-local": "local-default", "frontier-judge": "claude-acp"},
    )
    assert cfg.resolve("frontier-judge").kind == "subscription"
