"""Bounded, injection-safe tool-call normalization and multi-turn history replay."""

from __future__ import annotations

import json
import re
from typing import Any, NamedTuple

SAFE_TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
SAFE_CALL_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
MAX_REPLAY_RESULT_CHARS = 1200
MAX_REPLAY_ARGS_CHARS = 600
MAX_REPLAY_TOOLS_PER_TURN = 16
MAX_REPLAY_TOTAL_CHARS = 16000
_STUB_OUTCOME = '{"truncated":true}'
_STUB_ARGS = "{}"


class NormalizedToolCall(NamedTuple):
    wire: dict[str, Any]
    name: str
    valid_name: bool
    args: dict[str, Any] | None
    error: str | None


def safe_tool_name(raw: Any) -> str:
    """Return raw if it is a safe single-line tool identifier, else '<invalid>'."""
    if isinstance(raw, str) and SAFE_TOOL_NAME_RE.fullmatch(raw):
        return raw
    return "<invalid>"


def _reject_nonfinite(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {token}")


def _compact_base_meta(value: Any, max_chars: int) -> tuple[dict[str, Any], int]:
    base: dict[str, Any] = {"truncated": True}
    if isinstance(value, dict):
        if isinstance(value.get("ok"), bool):
            base["ok"] = value["ok"]
        for key in ("status", "changeset_id", "error"):
            if value.get(key) is not None:
                base[key] = str(value[key])[:140]
    base_len = len(json.dumps(base, sort_keys=True, separators=(",", ":")))
    if base_len >= max_chars and "error" in base:
        base.pop("error", None)
        base_len = len(json.dumps(base, sort_keys=True, separators=(",", ":")))
    return base, base_len


def compact_json_blob(value: Any, max_chars: int = MAX_REPLAY_RESULT_CHARS) -> str:
    """Serialize any JSON-compatible value strictly within max_chars as valid JSON."""
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"))
    if len(raw) <= max_chars:
        return raw
    base, base_len = _compact_base_meta(value, max_chars)
    if base_len >= max_chars:
        return _STUB_OUTCOME
    budget = max(0, max_chars - base_len - 16)
    preview = raw[:budget]
    while preview:
        candidate = json.dumps({**base, "preview": preview}, sort_keys=True, separators=(",", ":"))
        if len(candidate) <= max_chars:
            return candidate
        preview = preview[: max(0, len(preview) - max(16, (len(candidate) - max_chars) + 8))]
    return json.dumps(base, sort_keys=True, separators=(",", ":"))


def parse_tool_arguments(raw_args: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Strictly parse tool arguments as a finite JSON object; map None/blank string to {}."""
    try:
        if raw_args is None:
            parsed: Any = {}
        elif isinstance(raw_args, str):
            parsed = (
                {}
                if not raw_args.strip()
                else json.loads(raw_args, parse_constant=_reject_nonfinite)
            )
        else:
            parsed = raw_args
        if not isinstance(parsed, dict):
            return None, "tool arguments must be a JSON object"
        json.dumps(parsed, sort_keys=True, allow_nan=False)
        return parsed, None
    except (json.JSONDecodeError, TypeError, ValueError, RecursionError) as exc:
        return None, str(exc)


def _unique_call_id(raw_id: Any, step_idx: int, idx: int, seen_ids: set[str]) -> str:
    cid = raw_id.strip() if isinstance(raw_id, str) else ""
    if not SAFE_CALL_ID_RE.fullmatch(cid) or cid in seen_ids:
        n = idx
        cid = f"call_{step_idx}_{n}"
        while cid in seen_ids:
            n += 1
            cid = f"call_{step_idx}_{n}_x"
    seen_ids.add(cid)
    return cid


def normalize_model_tool_calls(raw_calls: Any, step_idx: int) -> list[NormalizedToolCall]:
    """Sanitize model-emitted tool_calls into strict OpenAI format with unique safe IDs."""
    if not isinstance(raw_calls, list):
        return []
    out: list[NormalizedToolCall] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw_calls):
        if not isinstance(item, dict):
            continue
        fn = item.get("function")
        fn_dict = fn if isinstance(fn, dict) else {}
        raw_name = fn_dict.get("name")
        is_valid = isinstance(raw_name, str) and bool(SAFE_TOOL_NAME_RE.fullmatch(raw_name))
        wire_name = str(raw_name) if is_valid else "invalid_tool"
        cid = _unique_call_id(item.get("id"), step_idx, idx, seen_ids)
        parsed, err = parse_tool_arguments(fn_dict.get("arguments"))
        serialized_args = (
            json.dumps(parsed, sort_keys=True, separators=(",", ":"), allow_nan=False)
            if parsed is not None
            else _STUB_ARGS
        )
        wire = {
            "id": cid,
            "type": "function",
            "function": {"name": wire_name, "arguments": serialized_args},
        }
        out.append(
            NormalizedToolCall(wire, wire_name if is_valid else "<invalid>", is_valid, parsed, err)
        )
    return out


def _build_turn_tool_pairs(
    turn: dict[str, Any], turn_idx: int, remaining_budget: int
) -> tuple[list[dict[str, Any]], int]:
    raw_calls = turn.get("tool_calls")
    if not isinstance(raw_calls, list):
        return [], remaining_budget
    tid = turn.get("id") if turn.get("id") is not None else turn_idx
    api_calls: list[dict[str, Any]] = []
    tool_msgs: list[dict[str, Any]] = []
    for idx, tc in enumerate(raw_calls[:MAX_REPLAY_TOOLS_PER_TURN]):
        if not isinstance(tc, dict):
            continue
        name = safe_tool_name(tc.get("tool"))
        if name == "<invalid>":
            continue
        args_obj = tc.get("args") if isinstance(tc.get("args"), dict) else {}
        args_str = compact_json_blob(args_obj, max_chars=MAX_REPLAY_ARGS_CHARS)
        out_str = compact_json_blob(tc.get("outcome"), max_chars=MAX_REPLAY_RESULT_CHARS)
        cost = len(name) + len(args_str) + len(out_str)
        if cost > remaining_budget:
            args_str, out_str = _STUB_ARGS, _STUB_OUTCOME
            cost = len(name) + len(args_str) + len(out_str)
            if cost > remaining_budget:
                continue
        remaining_budget -= cost
        cid = f"hist_{tid}_{idx}"
        api_calls.append(
            {"id": cid, "type": "function", "function": {"name": name, "arguments": args_str}}
        )
        tool_msgs.append({"role": "tool", "tool_call_id": cid, "content": out_str})
    if not api_calls:
        return [], remaining_budget
    return [
        {"role": "assistant", "content": "", "tool_calls": api_calls},
        *tool_msgs,
    ], remaining_budget


def replay_history_messages(
    turns: list[dict[str, Any]], total_budget: int = MAX_REPLAY_TOTAL_CHARS
) -> list[dict[str, Any]]:
    """Replay user/assistant/tool history; total_budget bounds tool payloads newest-to-oldest."""
    start = next((i for i, t in enumerate(turns) if t.get("role") == "user"), len(turns))
    window = turns[start:]
    per_turn_msgs: list[list[dict[str, Any]]] = [[] for _ in window]
    budget = total_budget
    for idx in range(len(window) - 1, -1, -1):
        turn = window[idx]
        role = turn.get("role")
        if role == "user":
            per_turn_msgs[idx] = [{"role": "user", "content": str(turn.get("content") or "")}]
        elif role == "assistant":
            pair_msgs, budget = _build_turn_tool_pairs(turn, idx, budget)
            content = str(turn.get("content") or "")
            if content:
                pair_msgs.append({"role": "assistant", "content": content})
            per_turn_msgs[idx] = pair_msgs
    return [m for chunk in per_turn_msgs for m in chunk]
