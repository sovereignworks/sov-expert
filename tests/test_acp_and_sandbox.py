"""Tests for ACP v1 protocol, local bounded loop, cross-expert guard, and host-outside-bwrap sandbox."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from sov_expert.acp import LocalAcpAgent, run_session_turn, switch_session_lane
from sov_expert.config import (
    LocalBrokerConfig,
    RouterConfig,
    SubscriptionDisabledError,
    SubscriptionLaneConfig,
)
from sov_expert.gateway import PolicyGateway
from sov_expert.pack import load_pack
from sov_expert.sandbox import SandboxError, build_bwrap_argv, vendor_lockdown_args
from sov_expert.state import MAX_BRIEF_BYTES, StateError, StateStore

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_local_acp_bounded_loop_bad_json_recovery_and_cross_expert_guard(tmp_path: Path) -> None:
    pack = load_pack(REPO_ROOT / "packs" / "codex-sage")
    step = {"n": 0}

    def fake_llm(_m: list[dict[str, Any]], _t: list[dict[str, Any]]) -> dict[str, Any]:
        step["n"] += 1
        if step["n"] == 1:
            return {
                "role": "assistant",
                "tool_calls": [{"id": "c1", "function": {"name": "expert.load_skill", "arguments": "{bad"}}],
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
        sid = st.create_session(pack.expert_id, "local-default")["session_id"]
        other_sid = st.create_session("other-expert", "local-default")["session_id"]
        gw = PolicyGateway(pack, st)
        agent = LocalAcpAgent(
            pack=pack, state=st, gateway=gw,
            broker=LocalBrokerConfig(max_tool_steps=4), completion_fn=fake_llm,
        )
        # Cross-expert session attach MUST fail closed.
        with pytest.raises(StateError, match="another expert"):
            agent.run_turn(session_id=other_sid, message="steal history")

        out = agent.run_turn(session_id=sid, message="Draft opening scene")
        assert out["tool_calls"][0]["outcome"]["status"] == "BAD_ARGS"
        assert out["pending_confirmation"] is not None
        assert out["pending_confirmation"]["status"] == "REQUIRES_CONFIRMATION"


def test_sandbox_fail_closed_lockdown_and_strict_file_allowlist(tmp_path: Path) -> None:
    assert "--restricted" in vendor_lockdown_args("claude", "/run/sov-mcp-config.json")
    assert "--strict-mcp-config" in vendor_lockdown_args("claude", "/run/sov-mcp-config.json")
    assert "--sandbox" in vendor_lockdown_args("agy", "/run/sov-mcp-config.json")

    # Unknown / unverified profiles MUST fail closed.
    for bad_prof in ("generic", "codex", "unknown", ""):
        with pytest.raises(SandboxError, match="Unsupported or unverified"):
            vendor_lockdown_args(bad_prof, "/run/sov-mcp-config.json")

    # Files outside allowed_ro_roots (including /etc/shadow, ~/.netrc, directories, symlinks) MUST fail.
    for forbidden in (Path("/etc/passwd"), Path.home(), tmp_path):
        with pytest.raises(SandboxError):
            build_bwrap_argv(("/bin/true",), ro_files=(forbidden,), allowed_ro_roots=(tmp_path / "only",))

    outside = tmp_path / "outside.txt"
    outside.write_text("x", encoding="utf-8")
    link = tmp_path / "only" / "sym.txt"
    link.parent.mkdir()
    link.symlink_to(outside)
    with pytest.raises(SandboxError, match="regular non-symlink"):
        build_bwrap_argv(("/bin/true",), ro_files=(link,), allowed_ro_roots=(link.parent,))


def test_real_bwrap_end_to_end_host_gateway_socket_and_lane_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end: sandboxed ACP peer inside bwrap talks ONLY to host-side Unix socket PolicyGateway."""
    peer_script = tmp_path / "acp_peer.py"
    peer_script.write_text(
        "import json, os, socket, sys\n"
        "sock_path = sys.argv[sys.argv.index('--mcp-socket') + 1]\n"
        "def gw_call(name, args):\n"
        "    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:\n"
        "        s.connect(sock_path)\n"
        "        r, w = s.makefile('r'), s.makefile('w')\n"
        "        w.write(json.dumps({'jsonrpc':'2.0','id':1,'method':'tools/call',\n"
        "                'params':{'name':name,'arguments':args}}) + '\\n'); w.flush()\n"
        "        return json.loads(r.readline())['result']['structuredContent']\n"
        "brief_seen = ''\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line); m, rid = req['method'], req['id']\n"
        "    # Emit an interleaved notification before the real response to prove id-matching!\n"
        "    sys.stdout.write(json.dumps({'jsonrpc':'2.0','method':'session/update','params':{}}) + '\\n')\n"
        "    if m == 'initialize':\n"
        "        res = {'protocolVersion': 1, 'sandbox': os.environ.get('SOV_EXPERT_SANDBOX'),\n"
        "               'home': os.environ.get('HOME'), 'secret_leaked': 'SOV_FAKE_SECRET' in os.environ,\n"
        "               'sovworks_visible': os.path.exists('/etc/sovworks')}\n"
        "    elif m == 'session/new':\n"
        "        brief_seen = req['params'].get('handoffBrief', '')\n"
        "        res = {'sessionId': req['params'].get('sessionId', 'p1')}\n"
        "    elif m == 'session/prompt':\n"
        "        ticket = req['params'].get('confirmationTicketId')\n"
        "        stories = gw_call('codex.list_stories', {})\n"
        "        wargs = {'story_id': 1, 'title': 'Sandboxed Scene'}\n"
        "        if ticket: wargs['_confirmation_ticket_id'] = ticket\n"
        "        write_out = gw_call('codex.create_scene_draft', wargs)\n"
        "        db_p = str(sys.argv[1]).replace('acp_peer.py', 'state.db')\n"
        "        res = {'stopReason': 'end_turn', 'reply': 'brief_ok:' + str(bool(brief_seen)),\n"
        "               'stories_ok': stories['ok'], 'write_outcome': write_out,\n"
        "               'state_db_visible': os.path.exists(db_p)}\n"
        "    else:\n"
        "        res = {'ok': True}\n"
        "    sys.stdout.write(json.dumps({'jsonrpc':'2.0','id':rid,'result':res}) + '\\n')\n"
        "    sys.stdout.flush()\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("SOV_FAKE_SECRET", "must-not-enter-sandbox")
    pack = load_pack(REPO_ROOT / "packs" / "codex-sage")
    sub_cfg = SubscriptionLaneConfig(
        name="peer-sub", vendor_profile="acp-peer", command=("/usr/bin/python3", str(peer_script)),
        allow_network=False,
    )
    disabled_router = RouterConfig(
        enabled_subscriptions=(), subscription_lanes={"peer-sub": sub_cfg},
        tiers={"fast-local": "local-default", "frontier-judge": "peer-sub"},
    )
    enabled_router = RouterConfig(
        enabled_subscriptions=("peer-sub",), subscription_lanes={"peer-sub": sub_cfg},
        tiers={"fast-local": "local-default", "frontier-judge": "peer-sub"},
    )

    writes: list[dict[str, Any]] = []
    with StateStore(tmp_path / "state.db", pack_root=pack.root) as st:
        sid = st.create_session(pack.expert_id, "local-default", pack_sha256=pack.pack_sha256)["session_id"]
        st.append_turn(sid, "user", "local-default", "Earlier local turn about Act II pacing.")
        gw = PolicyGateway(
            pack, st,
            handlers={
                "codex.list_stories": lambda _a: {"stories": [{"id": 1}]},
                "codex.create_scene_draft": lambda a: (writes.append(a) or {"scene": {"id": 77}}),
            },
        )
        with pytest.raises(SubscriptionDisabledError):
            switch_session_lane(st, disabled_router, sid, "frontier-judge")

        sw = switch_session_lane(
            st, enabled_router, sid, "frontier-judge", pack=pack, gateway=gw,
            handshake=True, ro_files=(peer_script,), allowed_ro_roots=(tmp_path,),
        )
        assert sw["handshake_ok"] is True
        assert sw["brief_bytes"] <= MAX_BRIEF_BYTES
        assert sw["peer_protocol_version"] == 1

        # Turn 1: sandboxed peer reads via host gateway, gets REQUIRES_CONFIRMATION on write, cannot see DB!
        t1 = run_session_turn(
            pack=pack, state=st, gateway=gw, router=enabled_router, session_id=sid,
            message="Draft scene", ro_files=(peer_script,), allowed_ro_roots=(tmp_path,),
        )
        assert t1["stories_ok"] is True
        assert t1["reply"] == "brief_ok:True"
        assert t1["state_db_visible"] is False
        assert t1["write_outcome"]["status"] == "REQUIRES_CONFIRMATION"
        assert writes == []

        # Host approves ticket -> Turn 2 executes ONCE through host gateway!
        tid = t1["write_outcome"]["ticket_id"]
        st.resolve_confirmation(tid, "approved", resolved_by="mark")
        t2 = run_session_turn(
            pack=pack, state=st, gateway=gw, router=enabled_router, session_id=sid,
            message="Apply approved scene", confirmation_ticket_id=tid,
            ro_files=(peer_script,), allowed_ro_roots=(tmp_path,),
        )
        assert t2["write_outcome"]["ok"] is True
        assert t2["write_outcome"]["status"] == "ALLOWED_CONFIRMED"
        assert len(writes) == 1
        assert os.environ.get("SOV_FAKE_SECRET") == "must-not-enter-sandbox"
