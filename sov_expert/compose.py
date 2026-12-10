"""Multi-pack Mega-App composition for immutable SOV Expert Packs."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

from sov_expert.pack import (
    _ACTION_RANK,
    BUILTIN_TOOL_NAMES,
    MAX_INDEX_BYTES,
    ExpertPack,
    PackValidationError,
    PolicySpec,
    ServerSpec,
    SkillEntry,
    ToolSpec,
    UiResourceSpec,
    _render_index,
    load_pack,
)


def _merge_builtin_rules(p: ExpertPack, rules: dict[str, str]) -> None:
    for bname in BUILTIN_TOOL_NAMES:
        if bname not in p.policy.rules and bname not in p.tools:
            continue
        cand = p.policy.rules.get(bname, p.policy.default_action)
        prev = rules.get(bname)
        if prev is None or _ACTION_RANK[cand] > _ACTION_RANK[prev]:
            rules[bname] = cand


def _merge_pack_into_composite(
    p: ExpertPack,
    servers: dict[str, ServerSpec],
    tools: dict[str, ToolSpec],
    rules: dict[str, str],
    skills: dict[str, SkillEntry],
    ui_res: dict[str, UiResourceSpec],
) -> None:
    for sname, sspec in p.servers.items():
        if sname in servers:
            raise PackValidationError(f"Server collision across composed packs: {sname!r}")
        servers[sname] = sspec
    for tname, tspec in p.tools.items():
        if tspec.server == "builtin" and tname in BUILTIN_TOOL_NAMES:
            tools.setdefault(tname, tspec)
            continue
        if tname in tools:
            raise PackValidationError(f"Tool collision across composed packs: {tname!r}")
        tools[tname] = tspec
        rules[tname] = p.policy.rules.get(tname, p.policy.default_action)
    _merge_builtin_rules(p, rules)
    for sk_name, sk in p.skills.items():
        ns = f"{p.expert_id}/{sk_name}"
        skills[ns] = SkillEntry(ns, sk.description, sk.path, sk.sha256, sk.root)
    for uri, uobj in p.ui_resources.items():
        if uri in ui_res:
            raise PackValidationError(f"UI resource collision across composed packs: {uri!r}")
        ui_res[uri] = uobj


def compose_packs(pack_dirs: Sequence[str | Path]) -> ExpertPack:
    """Compose 1+ immutable SOV App packs into a Mega-App pack (most-restrictive builtin merge)."""
    if not pack_dirs:
        raise PackValidationError("At least one pack directory is required")
    packs = [load_pack(d) for d in pack_dirs]
    if len(packs) == 1:
        return packs[0]
    seen_ids: set[str] = set()
    skills: dict[str, SkillEntry] = {}
    servers: dict[str, ServerSpec] = {}
    tools: dict[str, ToolSpec] = {}
    ui_res: dict[str, UiResourceSpec] = {}
    rules: dict[str, str] = {}
    audit_classes: set[str] = set()
    personas: list[str] = []
    h = hashlib.sha256()
    for p in packs:
        if p.expert_id in seen_ids:
            raise PackValidationError(f"Duplicate expert pack in composition: {p.expert_id!r}")
        seen_ids.add(p.expert_id)
        _merge_pack_into_composite(p, servers, tools, rules, skills, ui_res)
        audit_classes.update(p.policy.audit_classes)
        personas.append(f"## Domain: {p.expert_id}\n{p.persona}")
        h.update(f"{p.expert_id}:{p.pack_sha256}\n".encode())
    comp_persona = "\n\n".join(personas)
    index_text = _render_index(comp_persona, skills, tools)
    policy = PolicySpec("deny", frozenset(audit_classes), rules, MAX_INDEX_BYTES * len(packs))
    return ExpertPack(
        "+".join(p.expert_id for p in packs),
        packs[0].root,
        comp_persona,
        skills,
        servers,
        tools,
        policy,
        index_text,
        len(index_text.encode()),
        h.hexdigest(),
        tuple(p.root for p in packs),
        ui_res,
    )
