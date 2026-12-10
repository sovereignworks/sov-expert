"""Tests for ACP v1 interop, local approve-resume, and real-bwrap bidirectional MCP bridge."""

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


def test_local_acp_approve_resume_after_private_read_and_cross_expert_guard(tmp_path: Path) -> None:
    """Prove local --ticket survives an ALLOWED_PRIVATE_READ call before hitting gated write."""
    pack = load_pack(REPO_ROOT / "packs" / "codex-sage")
    writes: list[dict[str, Any]] = []
    phase = {"turn": 0, "step": 0}

    def fake_llm(_m: list[dict[str, Any]], _t: list[dict[str, Any]]) -> dict[str, Any]:
        phase["step"] += 1
        if phase["step"] == 1:
            return {
                "role": "assistant",
                "tool_calls": [
                    {"id": "c1", "function": {"name": "codex.list_stories", "arguments": "{}"}}
                ],
            }
        if phase["step"] == 2:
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
        return {"role": "assistant", "content": "Scene drafted cleanly."}

    with StateStore(tmp_path / "state.db", pack_root=pack.root) as st:
        sid = st.create_session(pack.expert_id, "local-default")["session_id"]
        other_sid = st.create_session("other-expert", "local-default")["session_id"]
        gw = PolicyGateway(
            pack,
            st,
            handlers={
                "codex.list_stories": lambda _a: {"stories": [{"id": 1}]},
                "codex.create_scene_draft": lambda a: writes.append(a) or {"scene": {"id": 55}},
            },
        )
        agent = LocalAcpAgent(
            pack=pack,
            state=st,
            gateway=gw,
            broker=LocalBrokerConfig(max_tool_steps=5),
            completion_fn=fake_llm,
        )
        with pytest.raises(StateError, match="another expert"):
            agent.run_turn(session_id=other_sid, message="steal history")

        # Turn 1: reads list_stories (ALLOWED_PRIVATE_READ), then halts on create_scene_draft.
        t1 = agent.run_turn(session_id=sid, message="Draft opening scene")
        assert t1["pending_confirmation"] is not None
        tid = t1["pending_confirmation"]["ticket_id"]
        assert writes == []

        # Approve ticket -> Turn 2 reads list_stories FIRST, then executes gated write with same ticket!
        st.resolve_confirmation(tid, "approved", resolved_by="mark")
        phase["step"] = 0
        t2 = agent.run_turn(session_id=sid, message="Go ahead", confirmation_ticket_id=tid)
        assert t2["pending_confirmation"] is None
        assert t2["reply"] == "Scene drafted cleanly."
        assert len(writes) == 1


def test_sandbox_v1_fail_closed_profiles_and_strict_file_allowlist(tmp_path: Path) -> None:
    assert vendor_lockdown_args("acp-stdio", "/run/sov-mcp-config.json") == []
    for unverified in ("generic", "claude", "agy", "codex", "unknown", ""):
        with pytest.raises(SandboxError, match="Unsupported or unverified"):
            vendor_lockdown_args(unverified, "/run/sov-mcp-config.json")

    for forbidden in (Path("/etc/passwd"), Path.home(), tmp_path):
        with pytest.raises(SandboxError):
            build_bwrap_argv(
                ("/bin/true",), ro_files=(forbidden,), allowed_ro_roots=(tmp_path / "only",)
            )

    outside = tmp_path / "outside.txt"
    outside.write_text("x", encoding="utf-8")
    link = tmp_path / "only" / "sym.txt"
    link.parent.mkdir()
    link.symlink_to(outside)
    with pytest.raises(SandboxError, match="regular non-symlink"):
        build_bwrap_argv(("/bin/true",), ro_files=(link,), allowed_ro_roots=(link.parent,))


def test_real_bwrap_bidirectional_mcp_bridge_and_acp_v1_interop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real bwrap ACP peer runs initialize->notifications/initialized->tools/list->tools/call
    through /run/sov-mcp-bridge.py, emits session/update chunks & colliding-id permission request."""
    peer_script = tmp_path / "acp_peer.py"
    peer_script.write_text(
        "import json, os, subprocess, sys\n"
        "mcp_cfg = None\n"
        "def run_bridge_sequence(ticket):\n"
        "    p = subprocess.Popen([mcp_cfg['command'], *mcp_cfg['args']],\n"
        "                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)\n"
        "    def send(obj): p.stdin.write(json.dumps(obj)+'\\n'); p.stdin.flush()\n"
        "    send({'jsonrpc':'2.0','id':1,'method':'initialize','params':{}})\n"
        "    init = json.loads(p.stdout.readline())\n"
        "    # Real MCP notification with NO id — bridge MUST NOT deadlock here!\n"
        "    send({'jsonrpc':'2.0','method':'notifications/initialized'})\n"
        "    send({'jsonrpc':'2.0','id':2,'method':'tools/list','params':{}})\n"
        "    tlist = json.loads(p.stdout.readline())['result']['tools']\n"
        "    send({'jsonrpc':'2.0','id':3,'method':'tools/call',\n"
        "          'params':{'name':'codex.list_stories','arguments':{}}})\n"
        "    stories = json.loads(p.stdout.readline())['result']['structuredContent']\n"
        "    wargs = {'story_id': 1, 'title': 'Bridge Scene'}\n"
        "    if ticket: wargs['_confirmation_ticket_id'] = ticket\n"
        "    send({'jsonrpc':'2.0','id':4,'method':'tools/call',\n"
        "          'params':{'name':'codex.create_scene_draft','arguments':wargs}})\n"
        "    write_out = json.loads(p.stdout.readline())['result']['structuredContent']\n"
        "    p.stdin.close(); p.wait(timeout=3)\n"
        "    return init['result']['serverInfo']['name'], len(tlist), stories['ok'], write_out\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line); m, rid = req['method'], req['id']\n"
        "    if m == 'initialize':\n"
        "        res = {'protocolVersion': 1, 'sandbox': os.environ.get('SOV_EXPERT_SANDBOX'),\n"
        "               'secret_leaked': 'SOV_FAKE_SECRET' in os.environ}\n"
        "    elif m == 'session/new':\n"
        "        mcp_cfg = req['params']['mcpServers'][0]\n"
        "        res = {'sessionId': 'peer_s1', 'has_env': 'env' in mcp_cfg}\n"
        "    elif m == 'session/prompt':\n"
        "        # Test colliding-id agent-to-client request: client MUST reject without hanging!\n"
        "        perm = {'jsonrpc':'2.0','id':rid,'method':'session/request_permission','params':{}}\n"
        "        sys.stdout.write(json.dumps(perm) + '\\n'); sys.stdout.flush()\n"
        "        perm_reply = json.loads(sys.stdin.readline())\n"
        "        tkt = req['params'].get('confirmationTicketId')\n"
        "        srv_name, ntools, stories_ok, wout = run_bridge_sequence(tkt)\n"
        "        blocks = req['params']['prompt']\n"
        "        brief_ok = any('Session Handoff Brief' in b.get('text','') for b in blocks)\n"
        "        txt = f'bridge={srv_name};brief={brief_ok};perm_err={\"error\" in perm_reply}'\n"
        "        chunk = {'jsonrpc':'2.0','method':'session/update','params':{'sessionId':'peer_s1',\n"
        "                 'update':{'sessionUpdate':'agent_message_chunk',\n"
        "                           'content':{'type':'text','text':txt}}}}\n"
        "        sys.stdout.write(json.dumps(chunk) + '\\n')\n"
        "        db_p = str(sys.argv[0]).replace('acp_peer.py', 'state.db')\n"
        "        res = {'stopReason': 'end_turn', 'tools_count': ntools, 'stories_ok': stories_ok,\n"
        "               'write_outcome': wout, 'state_db_visible': os.path.exists(db_p)}\n"
        "    else:\n"
        "        res = {'ok': True}\n"
        "    sys.stdout.write(json.dumps({'jsonrpc':'2.0','id':rid,'result':res}) + '\\n')\n"
        "    sys.stdout.flush()\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("SOV_FAKE_SECRET", "must-not-enter-sandbox")
    pack = load_pack(REPO_ROOT / "packs" / "codex-sage")
    sub_cfg = SubscriptionLaneConfig(
        name="peer-sub",
        vendor_profile="acp-stdio",
        command=("/usr/bin/python3", str(peer_script)),
        allow_network=False,
    )
    disabled_router = RouterConfig(
        enabled_subscriptions=(),
        subscription_lanes={"peer-sub": sub_cfg},
        tiers={"fast-local": "local-default", "frontier-judge": "peer-sub"},
    )
    enabled_router = RouterConfig(
        enabled_subscriptions=("peer-sub",),
        subscription_lanes={"peer-sub": sub_cfg},
        tiers={"fast-local": "local-default", "frontier-judge": "peer-sub"},
    )

    writes: list[dict[str, Any]] = []
    with StateStore(tmp_path / "state.db", pack_root=pack.root) as st:
        sid = st.create_session(pack.expert_id, "local-default", pack_sha256=pack.pack_sha256)[
            "session_id"
        ]
        st.append_turn(sid, "user", "local-default", "Earlier local turn about Act II pacing.")
        gw = PolicyGateway(
            pack,
            st,
            handlers={
                "codex.list_stories": lambda _a: {"stories": [{"id": 1}]},
                "codex.create_scene_draft": lambda a: writes.append(a) or {"scene": {"id": 77}},
            },
        )
        with pytest.raises(SubscriptionDisabledError):
            switch_session_lane(st, disabled_router, sid, "frontier-judge")

        sw = switch_session_lane(
            st,
            enabled_router,
            sid,
            "frontier-judge",
            pack=pack,
            gateway=gw,
            handshake=True,
            ro_files=(peer_script,),
            allowed_ro_roots=(tmp_path,),
        )
        assert sw["handshake_ok"] is True and sw["brief_bytes"] <= MAX_BRIEF_BYTES

        t1 = run_session_turn(
            pack=pack,
            state=st,
            gateway=gw,
            router=enabled_router,
            session_id=sid,
            message="Draft scene",
            ro_files=(peer_script,),
            allowed_ro_roots=(tmp_path,),
        )
        assert t1["stories_ok"] is True and t1["tools_count"] >= 4
        assert t1["state_db_visible"] is False
        assert t1["reply"] == "bridge=sov-expert-gateway;brief=True;perm_err=True"
        assert t1["write_outcome"]["status"] == "REQUIRES_CONFIRMATION" and writes == []

        tid = t1["write_outcome"]["ticket_id"]
        st.resolve_confirmation(tid, "approved", resolved_by="mark")
        t2 = run_session_turn(
            pack=pack,
            state=st,
            gateway=gw,
            router=enabled_router,
            session_id=sid,
            message="Apply approved scene",
            confirmation_ticket_id=tid,
            ro_files=(peer_script,),
            allowed_ro_roots=(tmp_path,),
        )
        assert t2["write_outcome"]["ok"] is True
        assert t2["write_outcome"]["status"] == "ALLOWED_CONFIRMED" and len(writes) == 1
        assert os.environ.get("SOV_FAKE_SECRET") == "must-not-enter-sandbox"


def test_rpc_ignores_acp_tool_call_update_list_content() -> None:
    """ACP tool_call_update notifications with list content must not crash chunk collection."""
    from collections import deque

    from sov_expert.rpc import read_jsonrpc_response

    chunks: list[str] = []
    rbuf = bytearray(
        b'{"jsonrpc":"2.0","method":"session/update","params":{"update":'
        b'{"sessionUpdate":"tool_call_update","content":[{"type":"text","text":"x"}]}}}\n'
        b'{"jsonrpc":"2.0","method":"session/update","params":{"update":'
        b'{"sessionUpdate":"agent_message_chunk","content":{"type":"text","text":"ok"}}}}\n'
        b'{"jsonrpc":"2.0","id":7,"result":{"stopReason":"end_turn"}}\n'
    )
    res = read_jsonrpc_response(-1, rbuf, 7, 1.0, deque(), chunks=chunks)
    assert res == {"stopReason": "end_turn"}
    assert chunks == ["ok"]
