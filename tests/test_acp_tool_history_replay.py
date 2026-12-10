"""Tests for LocalAcpAgent multi-turn tool-history replay, BAD_ARGS guards, and handoff briefs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sov_expert.acp import LocalAcpAgent, _compact_tool_outcome, _replay_history_messages
from sov_expert.config import LocalBrokerConfig
from sov_expert.gateway import PolicyGateway
from sov_expert.pack import load_pack
from sov_expert.state import StateStore

PACK_DIR = Path(__file__).resolve().parent.parent / "packs" / "codex-sage"


def test_replay_history_preserves_tool_pairs_drops_leading_orphan_and_bounds_size() -> None:
    huge = {"ok": True, "status": "ALLOWED", "blob": "x" * 5000}
    turns = [
        {"id": 1, "role": "assistant", "content": "Orphaned reply before window", "tool_calls": []},
        {"id": 2, "role": "user", "content": "Run echo"},
        {
            "id": 3,
            "role": "assistant",
            "content": "Echo complete.",
            "tool_calls": [{"tool": "demo.echo", "args": {"msg": "hi"}, "outcome": huge}],
        },
        {"id": 4, "role": "user", "content": "Now run again"},
    ]
    msgs = _replay_history_messages(turns)
    # Leading orphan assistant turn dropped; valid user -> assistant(tool_calls) -> tool -> assistant -> user
    assert [m["role"] for m in msgs] == ["user", "assistant", "tool", "assistant", "user"]
    assert msgs[1]["tool_calls"][0]["id"] == "hist_3_0"
    assert msgs[1]["tool_calls"][0]["function"]["name"] == "demo.echo"
    assert msgs[2]["tool_call_id"] == "hist_3_0"
    parsed_tool = json.loads(msgs[2]["content"])
    assert parsed_tool["truncated"] is True and parsed_tool["ok"] is True
    assert len(msgs[2]["content"]) <= 1250
    assert msgs[3]["content"] == "Echo complete."

    small = _compact_tool_outcome({"ok": True, "v": 1})
    assert json.loads(small) == {"ok": True, "v": 1}


def test_local_acp_multi_turn_replays_tools_rejects_non_object_args_and_strips_extras(
    tmp_path: Path,
) -> None:
    pack = load_pack(PACK_DIR)
    state = StateStore(tmp_path / "state.sqlite3")
    gw = PolicyGateway(
        pack,
        state,
        handlers={"codex.list_stories": lambda _args: {"stories": [{"id": 1, "title": "Ash"}]}},
    )
    seen_batches: list[list[dict[str, Any]]] = []
    call_idx = 0

    def fake_complete(
        messages: list[dict[str, Any]], _tools: list[dict[str, Any]]
    ) -> dict[str, Any]:
        nonlocal call_idx
        call_idx += 1
        seen_batches.append(json.loads(json.dumps(messages)))
        if call_idx == 1:
            # Emit reasoning_content extra key + null content + one valid call + one non-object args call
            return {
                "role": "assistant",
                "content": None,
                "reasoning_content": "thinking...",
                "tool_calls": [
                    {
                        "id": "call_ok",
                        "type": "function",
                        "function": {"name": "codex.list_stories", "arguments": "{}"},
                    },
                    {
                        "id": "call_bad",
                        "type": "function",
                        "function": {"name": "codex.list_stories", "arguments": '["not","dict"]'},
                    },
                ],
            }
        if call_idx == 2:
            return {"role": "assistant", "content": "Listed stories."}
        return {"role": "assistant", "content": "Turn 2 saw tool history!"}

    agent = LocalAcpAgent(
        pack=pack,
        state=state,
        gateway=gw,
        broker=LocalBrokerConfig(model="local-test", max_tool_steps=4),
        completion_fn=fake_complete,
    )
    sid = state.create_session(pack.expert_id, "local-test", pack_sha256=pack.pack_sha256)[
        "session_id"
    ]

    r1 = agent.run_turn(session_id=sid, message="List my stories")
    assert len(r1["tool_calls"]) == 2
    assert r1["tool_calls"][0]["outcome"]["ok"] is True
    assert r1["tool_calls"][1]["outcome"]["status"] == "BAD_ARGS"
    # In-turn assistant message had reasoning_content stripped and null content normalized
    assert "reasoning_content" not in seen_batches[1][-3]
    assert seen_batches[1][-3]["content"] == ""

    r2 = agent.run_turn(session_id=sid, message="What did you just run?")
    assert r2["reply"] == "Turn 2 saw tool history!"
    turn2_msgs = seen_batches[2]
    roles = [m["role"] for m in turn2_msgs]
    assert roles == ["system", "user", "assistant", "tool", "tool", "assistant", "user"]
    assert turn2_msgs[2]["tool_calls"][0]["function"]["name"] == "codex.list_stories"

    # Handoff brief also includes compact executed tool names
    brief = state.build_handoff_brief(sid)
    assert "tools=[codex.list_stories, codex.list_stories]" in brief
    state.close()
