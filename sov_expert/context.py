"""Deterministic shared Context Assembler & scoped knowledge recall for SOV-APPS."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

from sov_expert.state import StateStore

_SCENE_NUM_RE = re.compile(r"\b(?:scene|chapter|beat)\s*#?\s*(\d+)\b", re.IGNORECASE)
_WORD_RE = re.compile(r"[A-Za-z0-9]{3,}")
_STOP = frozenset(
    {"the", "and", "for", "that", "this", "with", "from", "have", "what", "must", "about", "there"}
)


def _tokens(text: str) -> set[str]:
    return {w.lower() for w in _WORD_RE.findall(text or "") if w.lower() not in _STOP}


def _section_score(
    sec: dict[str, Any], idx: int, nums: set[int], toks: set[str], active_id: str | None
) -> int:
    score = (100 if active_id and sec.get("id") == active_id else 0) + (
        80 if int(sec.get("position") or idx) in nums or idx in nums else 0
    )
    keys = ("title", "chapter_title", "beat_goal", "pov", "location", "prose")
    blob = " ".join(str(sec.get(k) or "") for k in keys).lower()
    if any(f"scene {n}" in blob or f"chapter {n}" in blob for n in nums):
        score += 60
    return score + sum(4 for tok in toks if tok in blob)


def select_relevant_sections(
    sections: Sequence[dict[str, Any]], prompt: str, *, active_section_id: str | None = None
) -> list[dict[str, Any]]:
    """Select up to 4 active/referenced scenes with full goal, Swain metadata, and prose."""
    nums, toks = {int(m) for m in _SCENE_NUM_RE.findall(prompt or "")}, _tokens(prompt)
    scored = sorted(
        (
            (sc, idx, sec)
            for idx, sec in enumerate(sections, start=1)
            if (sc := _section_score(sec, idx, nums, toks, active_section_id)) > 0
        ),
        key=lambda item: (-item[0], item[1]),
    )
    return [item[2] for item in scored[:4]] if scored else list(sections[:2])


def _entry_score(ent: dict[str, Any], p_low: str, f_blob: str, toks: set[str]) -> int:
    nm, sm = str(ent.get("name") or "").strip().lower(), str(ent.get("summary") or "").lower()
    return (
        (100 if nm and nm in p_low else 0)
        + (40 if nm and nm in f_blob else 0)
        + sum(5 for t in toks if t in nm or t in sm)
    )


def select_relevant_entries(
    entries: Sequence[dict[str, Any]], prompt: str, focus: Sequence[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (relevant_active_entries, rejected_entries), strictly excluding superseded rows."""
    p_low = (prompt or "").lower()
    keys = ("title", "beat_goal", "pov", "location", "prose")
    f_blob = " ".join(str(s.get(k) or "") for s in focus for k in keys).lower()
    toks = _tokens(f"{prompt} {f_blob[:600]}")
    active: list[tuple[int, int, dict[str, Any]]] = []
    rejected: list[dict[str, Any]] = []
    for idx, ent in enumerate(entries):
        status = str(ent.get("status") or "active").lower()
        if ent.get("archived") or status == "superseded":
            continue
        if status == "rejected":
            rejected.append(ent)
        else:
            active.append((_entry_score(ent, p_low, f_blob, toks), idx, ent))
    active.sort(key=lambda item: (-item[0], item[1]))
    return [item[2] for item in active[:16]], rejected[:8]


def recall_scoped_memories(
    state: StateStore | None, expert_id: str, prompt: str, scopes: Sequence[str], limit: int = 8
) -> list[dict[str, Any]]:
    """Recall FTS5/BM25 memories strictly from authorized scopes with zero cross-work leakage."""
    if state is None or not expert_id or not scopes:
        return []
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, Any]] = []
    for sc in scopes:
        hits = state.search_memory(expert_id, prompt, limit=limit, scope=sc)
        if not hits:
            hits = state.search_memory(expert_id, "", limit=min(3, limit), scope=sc)
        for item in hits:
            ident = (str(item.get("scope") or ""), str(item.get("key") or ""))
            if ident not in seen:
                seen.add(ident)
                out.append(item)
    return out[:limit]


def _fmt_sec(sec: dict[str, Any]) -> str:
    pairs = (("timeline_date", "Date"), ("pov", "POV"), ("location", "Loc"))
    meta = [f"Scene {sec.get('position') or '?'}: {sec.get('title') or '(untitled)'}"]
    meta.extend(f"{lbl}={sec[k]}" for k, lbl in pairs if sec.get(k))
    lines = [f"- {' | '.join(meta)}"]
    if sec.get("beat_goal"):
        lines.append(f"  Goal: {sec['beat_goal']}")
    raw_sw = sec.get("swain")
    sw: dict[str, Any] = raw_sw if isinstance(raw_sw, dict) else {}
    if sw_bits := [f"{k}={v}" for k, v in sw.items() if v]:
        lines.append(f"  Swain: {'; '.join(sw_bits)[:300]}")
    if prose := str(sec.get("prose") or "").strip():
        lines.append(f"  Prose: {prose[:1200]}")
    return "\n".join(lines)


def _fmt_ent(ent: dict[str, Any]) -> str:
    dt = f" ({ent['timeline_date']})" if ent.get("timeline_date") else ""
    vf, vu = ent.get("valid_from") or "", ent.get("valid_until") or ""
    span = f" [valid:{vf or '*'}..{vu or '*'}]" if vf or vu else ""
    tier, et = ent.get("canon_tier") or "primary", ent.get("entry_type", "fact")
    return f"- [{et}/{tier}]{dt}{span} {ent.get('name')}: {ent.get('summary') or '(no summary)'}"


def _fmt_blocks(
    diags: Sequence[dict[str, Any]],
    active: Sequence[dict[str, Any]],
    rejected: Sequence[dict[str, Any]],
    focus: Sequence[dict[str, Any]],
    total_sec: int,
    mems: Sequence[dict[str, Any]],
) -> list[str]:
    out: list[str] = []
    if diags:
        dl = [
            f"- [{d.get('severity', 'warning').upper()}/{d.get('code', 'check')}] {d.get('message', '')}"
            for d in diags[:12]
        ]
        out.append("LIVE DIAGNOSTICS & CONSTRAINTS:\n" + "\n".join(dl))
    out.append(
        "RELEVANT STORY BIBLE & CANON:\n"
        + ("\n".join(_fmt_ent(e) for e in active) if active else "(none)")
    )
    if rejected:
        rl = [f"- {e.get('name')}: {e.get('summary') or '(rejected)'}" for e in rejected]
        out.append("DECIDED AGAINST (REJECTED):\n" + "\n".join(rl))
    out.append(
        f"FOCUSED SCENES ({len(focus)} of {total_sec} total):\n"
        + ("\n".join(_fmt_sec(s) for s in focus) if focus else "(none yet)")
    )
    if mems:
        ml = [f"- [{m.get('scope') or 'global'}] {m.get('key')}: {m.get('content')}" for m in mems]
        out.append("RECALLED EXPERT MEMORY & PREFERENCES:\n" + "\n".join(ml))
    return out


def assemble_work_context(
    bundle: dict[str, Any],
    user_prompt: str,
    *,
    state: StateStore | None = None,
    expert_id: str = "",
    memory_scopes: Sequence[str] = (),
    active_section_id: str | None = None,
) -> list[str]:
    """Assemble prioritized deterministic context: focus scenes, live diagnostics, canon, and FTS5 memory."""
    w, lc, secs = bundle["work"], bundle.get("lifecycle") or {}, bundle.get("sections") or []
    focus = select_relevant_sections(secs, user_prompt, active_section_id=active_section_id)
    active, rejected = select_relevant_entries(bundle.get("entries") or [], user_prompt, focus)
    mems = recall_scoped_memories(state, expert_id, user_prompt, memory_scopes)
    chk = " | ".join(
        f"{'DONE' if c['ok'] else 'MISSING'}: {c['label']}" for c in lc.get("active_checks", [])
    )
    hdr = [
        f"WORK: {w.get('title')} | Format: {w.get('doc_type')} ({w.get('target_words')}w) | Genre: {w.get('genre') or '(unset)'} | Stage: {lc.get('current_stage')} (Draft {lc.get('draft_number')}) | Outline: {lc.get('outline_style') or '(unset)'}",
        f"PREMISE: {w.get('premise') or '(missing)'} | LOGLINE: {w.get('logline') or '(missing)'}",
        f"UNIVERSAL TRUTH: {w.get('universal_truth') or '(missing)'} | PINNED ENDING: {w.get('pinned_ending') or '(unset)'}",
        f"CHECKLIST: {chk}",
    ]
    return hdr + _fmt_blocks(
        bundle.get("diagnostics") or [], active, rejected, focus, len(secs), mems
    )
