"""Tests for vendor-CLI escalation egress audit logging in sov-expert."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from sov_expert.acp import run_session_turn, switch_session_lane
from sov_expert.config import LocalBrokerConfig, RouterConfig, SubscriptionLaneConfig
from sov_expert.gateway import PolicyGateway
from sov_expert.pack import load_pack
from sov_expert.state import StateStore


def test_vendor_escalation_and_lane_switch_audit_logging(tmp_path: Path) -> None:
    pack = load_pack(Path(__file__).resolve().parent.parent / "packs" / "codex-sage")
    state = StateStore(tmp_path / "state.sqlite", pack_roots=pack.all_roots())
    gateway = PolicyGateway(pack, state, handlers={})
    router = RouterConfig(
        local_lanes={
            "qwen-aule-local": LocalBrokerConfig(
                base_url="http://127.0.0.1:8070",
                model="qwen4-35b-a3b",
            )
        },
        tiers={"fast-local": "qwen-aule-local"},
        enabled_subscriptions=("claude",),
        subscription_lanes={
            "claude": SubscriptionLaneConfig(
                name="claude",
                vendor_profile="claude",
                command=("claude", "--acp"),
                env_allowlist=(),
            )
        },
    )
    try:
        sess = state.create_session(
            pack.expert_id,
            active_lane="qwen-aule-local",
            pack_sha256=pack.pack_sha256,
            scope="book:7",
        )
        sid = str(sess["session_id"])

        sw = switch_session_lane(state, router, sid, "claude", reason="complex_structural_critique")
        assert sw["active_lane"] == "claude"

        fake_client = MagicMock()
        fake_client.new_session.return_value = {"sessionId": "peer-1"}
        fake_client.prompt.return_value = {"reply": "Escalated answer", "tool_calls": []}

        secret_msg = "TOP SECRET DRAFT TEXT NEVER LOGGED RAW"
        with patch("sov_expert.sandbox.SandboxedAcpHost") as mock_host_cls:
            mock_host = mock_host_cls.return_value
            mock_host.launch_subscription.return_value = (fake_client, {"name": "gw"})
            out = run_session_turn(
                pack=pack,
                state=state,
                gateway=gateway,
                router=router,
                session_id=sid,
                message=secret_msg,
            )
        assert out["reply"] == "Escalated answer"

        audits = state.tail_audit(limit=10)
        tools = [a["tool_name"] for a in audits]
        assert "acp.lane_switch" in tools
        assert "acp.vendor_escalation" in tools

        sw_row = next(a for a in audits if a["tool_name"] == "acp.lane_switch")
        assert sw_row["decision"] == "LANE_SWITCH_EXTERNAL"
        assert sw_row["data_class"] == "egress"
        assert sw_row["scope"] == "book:7"
        sw_det = json.loads(sw_row["detail"])
        assert sw_det["previous_lane"] == "qwen-aule-local"
        assert sw_det["target_lane"] == "claude"
        assert sw_det["reason"] == "complex_structural_critique"
        assert sw_det["egress_boundary"] == "external_vendor_cli"

        esc_row = next(a for a in audits if a["tool_name"] == "acp.vendor_escalation")
        assert esc_row["decision"] == "ESCALATED_EXTERNAL_VENDOR"
        assert esc_row["data_class"] == "egress"
        assert secret_msg not in esc_row["detail"]
        assert len(esc_row["args_sha256"]) == 64
    finally:
        gateway.close()
        state.close()
