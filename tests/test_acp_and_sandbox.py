"""Tests for unified ACP protocol, local bounded loop, lane handoff, and real bwrap sandbox."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from sov_expert.acp import LocalAcpAgent, switch_session_lane
from sov_expert.config import (
    LocalBrokerConfig,
    RouterConfig,
    SubscriptionDisabledError,
    SubscriptionLaneConfig,
)
from sov_expert.gateway import PolicyGateway
from sov_expert.pack import load_pack
from sov_expert.sandbox import SandboxedAcpHost, SandboxError, build_bwrap_argv, vendor_lockdown_args
from sov_expert.state import MAX_BRIEF_BYTES, StateStore

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_local_acp_bounded_loop_and_confirmation_halt(tmp_path: Path) -> None:
    pack = load_pack(REPO_ROOT / "packs" / "codex-sage")
    step = {"n": 0}

    def fake_local_llm(messages: list[dict[str, Any]], _tools: list[dict[str, Any]]) -> dict[str, Any]:
        step["n"] += 1
        if step["n"] == 1:
            return {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "c1",
                        "function": {
                            "name": "expert.load_skill",
                            "arguments": json.dumps({"name": "swain-scene-sequel"}),
                        },
                    }
                ],
            }
        if step["n"] == 2:
            return {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "c2",
                        "function": {
                            "name": "codex.create_scene_draft",
                            "arguments": json.dumps({"story_id": 1, "title": "Opening Clash"}),
                        },
                    }
                ],
            }
        return {"role": "assistant", "content": "Done."}

    with StateStore(tmp_path / "state.db", pack_root=pack.root) as st:
        sess = st.create_session(pack.expert_id, "local-default")
        gw = PolicyGateway(pack, st)
        agent = LocalAcpAgent(
            pack=pack,
            state=st,
            gateway=gw,
            broker=LocalBrokerConfig(max_tool_steps=4),
            completion_fn=fake_local_llm,
        )
        out = agent.run_turn(session_id=sess["session_id"], message="Draft an opening scene")
        assert out["pending_confirmation"] is not None
        assert out["pending_confirmation"]["status"] == "REQUIRES_CONFIRMATION"
        assert "Confirmation required" in out["reply"]
        assert len(out["tool_calls"]) == 2


def test_local_acp_enforces_max_tool_steps(tmp_path: Path) -> None:
    pack = load_pack(REPO_ROOT / "packs" / "codex-sage")

    def infinite_tool_llm(_m: list[dict[str, Any]], _t: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "role": "assistant",
            "tool_calls": [
                {"id": "loop", "function": {"name": "expert.memory_search", "arguments": '{"query":"x"}'}}
            ],
        }

    with StateStore(tmp_path / "state.db", pack_root=pack.root) as st:
        sess = st.create_session(pack.expert_id, "local-default")
        gw = PolicyGateway(pack, st)
        agent = LocalAcpAgent(
            pack=pack,
            state=st,
            gateway=gw,
            broker=LocalBrokerConfig(max_tool_steps=3),
            completion_fn=infinite_tool_llm,
        )
        out = agent.run_turn(session_id=sess["session_id"], message="Search forever")
        assert "max_tool_steps=3" in out["reply"]
        assert len(out["tool_calls"]) == 3


def test_mid_thread_lane_switch_produces_compact_brief(tmp_path: Path) -> None:
    pack = load_pack(REPO_ROOT / "packs" / "codex-sage")
    router = RouterConfig(
        enabled_subscriptions=("claude-acp",),
        subscription_lanes={
            "claude-acp": SubscriptionLaneConfig(
                name="claude-acp", vendor_profile="claude", command=("claude", "acp")
            )
        },
        tiers={"fast-local": "local-default", "frontier-judge": "claude-acp"},
    )
    disabled_router = RouterConfig(
        enabled_subscriptions=(),
        subscription_lanes=router.subscription_lanes,
        tiers=router.tiers,
    )

    with StateStore(tmp_path / "state.db", pack_root=pack.root) as st:
        sess = st.create_session(pack.expert_id, "local-default")
        for i in range(10):
            st.append_turn(sess["session_id"], "user", "local-default", f"Turn {i}: " + ("prose " * 100))

        with pytest.raises(SubscriptionDisabledError):
            switch_session_lane(st, disabled_router, sess["session_id"], "frontier-judge")

        res = switch_session_lane(st, router, sess["session_id"], "frontier-judge")
        assert res["active_lane"] == "claude-acp"
        assert res["brief_bytes"] <= MAX_BRIEF_BYTES
        assert sess["session_id"] in res["handoff_brief"]


def test_sandbox_lockdown_flags_and_sensitive_mount_refusal() -> None:
    assert "--tools" in vendor_lockdown_args("claude", "/tmp/mcp.json")
    assert "--strict-mcp-config" in vendor_lockdown_args("claude", "/tmp/mcp.json")
    assert "--disable-shell" in vendor_lockdown_args("codex", "/tmp/mcp.json")
    assert "--no-builtin-tools" in vendor_lockdown_args("agy", "/tmp/mcp.json")

    with pytest.raises(SandboxError, match="sensitive host path"):
        build_bwrap_argv(("/bin/true",), ro_binds=("/etc/sovworks",))
    with pytest.raises(SandboxError, match="sensitive host path"):
        build_bwrap_argv(("/bin/true",), ro_binds=(str(Path.home()),))


def test_real_bwrap_sandboxed_acp_peer_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Spawn a real ACP peer inside bwrap and verify isolation, env scrubbing, and ACP RPC."""
    peer_script = tmp_path / "acp_peer.py"
    peer_script.write_text(
        "import json, os, sys\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    m, rid = req['method'], req['id']\n"
        "    if m == 'initialize':\n"
        "        res = {'protocolVersion': 'acp-v1', 'sandbox': os.environ.get('SOV_EXPERT_SANDBOX'),\n"
        "               'home': os.environ.get('HOME'), 'secret_leaked': 'SOV_FAKE_SECRET' in os.environ,\n"
        "               'sovworks_visible': os.path.exists('/etc/sovworks')}\n"
        "    elif m == 'session/handoff':\n"
        "        res = {'ok': True, 'got_brief': len(req['params']['brief'])}\n"
        "    elif m == 'session/prompt':\n"
        "        res = {'reply': 'echo:' + req['params']['message']}\n"
        "    else:\n"
        "        res = {'ok': True}\n"
        "    sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': rid, 'result': res}) + '\\n')\n"
        "    sys.stdout.flush()\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("SOV_FAKE_SECRET", "must-not-enter-sandbox")
    host = SandboxedAcpHost(RouterConfig())
    client = host.launch_isolated_test_peer(
        ("/usr/bin/python3", str(peer_script)), ro_binds=(str(peer_script),)
    )
    try:
        init = client.initialize()
        assert init["sandbox"] == "1"
        assert init["home"] == "/work"
        assert init["secret_leaked"] is False
        assert init["sovworks_visible"] is False

        ho = client.handoff("ses_123", "Session Handle: ses_123")
        assert ho["ok"] is True
        reply = client.prompt("ses_123", "Check pacing")
        assert reply["reply"] == "echo:Check pacing"
    finally:
        client.close()
        host.cleanup()
        assert os.environ.get("SOV_FAKE_SECRET") == "must-not-enter-sandbox"
