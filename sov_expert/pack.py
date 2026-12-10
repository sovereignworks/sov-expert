"""Immutable Expert Pack loader, validator, and Mega-App multi-pack composer."""

from __future__ import annotations

import hashlib
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

MAX_INDEX_BYTES = 8192
_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
_VALID_ACTIONS = frozenset({"allow", "confirm", "deny"})
_ACTION_RANK = {"allow": 0, "confirm": 1, "deny": 2}
_TOP_FORBIDDEN_STATE = frozenset({"memory", "transcripts", "audit.log", "state.db"})
_FORBIDDEN_SUFFIXES = (".db", ".sqlite", ".sqlite3", ".db-wal", ".db-shm")
BUILTIN_TOOL_NAMES = frozenset(
    {"expert.load_skill", "expert.memory_search", "expert.memory_add", "expert.session_history"}
)


class PackValidationError(ValueError):
    """Raised when an Expert Pack or multi-pack composition violates invariants."""


@dataclass(frozen=True)
class SkillEntry:
    name: str
    description: str
    path: Path
    sha256: str
    root: Path


@dataclass(frozen=True)
class ServerSpec:
    name: str
    command: tuple[str, ...]
    env_allowlist: tuple[str, ...] = ()
    cwd: str | None = None


@dataclass(frozen=True)
class ToolSpec:
    name: str
    server: str
    data_class: str
    description: str
    input_schema: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PolicySpec:
    default_action: str
    audit_classes: frozenset[str]
    rules: dict[str, str]
    max_index_bytes: int = MAX_INDEX_BYTES


@dataclass(frozen=True)
class ExpertPack:
    expert_id: str
    root: Path
    persona: str
    skills: dict[str, SkillEntry]
    servers: dict[str, ServerSpec]
    tools: dict[str, ToolSpec]
    policy: PolicySpec
    index_text: str
    index_bytes: int
    pack_sha256: str
    pack_roots: tuple[Path, ...] = ()

    def all_roots(self) -> tuple[Path, ...]:
        return self.pack_roots or (self.root,)

    def load_skill_body(self, name: str) -> str:
        if (entry := self.skills.get(name)) is None:
            matches = [v for k, v in self.skills.items() if k.endswith(f"/{name}")]
            if len(matches) != 1:
                raise KeyError(f"{'Ambiguous' if matches else 'Unknown'} skill: {name}")
            entry = matches[0]
        resolved = _assert_within_root(entry.path, entry.root)
        raw_bytes = resolved.read_bytes()
        if hashlib.sha256(raw_bytes).hexdigest() != entry.sha256:
            raise PackValidationError(f"Skill file mutated after load: {entry.name}")
        _, body = _split_frontmatter(raw_bytes.decode("utf-8"), resolved)
        return body.strip()


def _assert_within_root(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise PackValidationError(f"Path escapes pack root via symlink: {path}")
    return resolved


def _split_frontmatter(raw: str, path: Path) -> tuple[dict[str, Any], str]:
    lines = raw.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        raise PackValidationError(f"{path}: SKILL.md must start with YAML frontmatter '---'")
    if (
        end_idx := next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
    ) is None:
        raise PackValidationError(f"{path}: unclosed YAML frontmatter")
    if not isinstance(loaded := yaml.safe_load("".join(lines[1:end_idx])), dict):
        raise PackValidationError(f"{path}: frontmatter must be a YAML mapping")
    return loaded, "".join(lines[end_idx + 1 :])


def _check_immutability_and_hash(root: Path) -> str:
    h = hashlib.sha256()
    for item in sorted(root.rglob("*")):
        _assert_within_root(item, root)
        rel = item.relative_to(root)
        is_top_state = len(rel.parts) == 1 and rel.name in _TOP_FORBIDDEN_STATE
        if is_top_state or item.name.endswith(_FORBIDDEN_SUFFIXES):
            raise PackValidationError(
                f"Pack must be immutable config; forbidden runtime state: {rel}"
            )
        if item.is_file():
            h.update(rel.as_posix().encode("utf-8") + b"\x00" + item.read_bytes() + b"\x00")
    return h.hexdigest()


def _load_skills(root: Path) -> dict[str, SkillEntry]:
    skills_dir, result = root / "skills", {}
    if not skills_dir.exists():
        return result
    if not skills_dir.is_dir():
        raise PackValidationError("skills must be a directory")
    for child in sorted(c for c in skills_dir.iterdir() if c.is_dir()):
        sf = child / "SKILL.md"
        if not sf.is_file():
            raise PackValidationError(f"Skill directory missing SKILL.md: {child.name}")
        raw_bytes = _assert_within_root(sf, root).read_bytes()
        meta, _ = _split_frontmatter(raw_bytes.decode("utf-8"), sf)
        name, desc = meta.get("name"), meta.get("description")
        if not isinstance(name, str) or not _SLUG_RE.match(name) or name != child.name:
            raise PackValidationError(f"{sf}: invalid skill name {name!r} for dir {child.name!r}")
        if not isinstance(desc, str) or not desc.strip():
            raise PackValidationError(f"{sf}: skill description must be non-empty")
        result[name] = SkillEntry(
            name, desc.strip(), sf, hashlib.sha256(raw_bytes).hexdigest(), root
        )
    return result


def _parse_server_spec(root: Path, sname: object, sdata: object) -> ServerSpec:
    if not isinstance(sname, str) or not isinstance(sdata, dict):
        raise PackValidationError(f"tools.yaml: invalid server {sname!r}")
    cmd = sdata.get("command")
    env_allow = sdata.get("env_allowlist") or []
    cwd = sdata.get("cwd")
    if not (isinstance(cmd, list) and cmd and all(isinstance(x, str) for x in cmd)):
        raise PackValidationError(f"tools.yaml: server {sname!r} requires string list command")
    if not (isinstance(env_allow, list) and all(isinstance(x, str) for x in env_allow)):
        raise PackValidationError(f"tools.yaml: invalid env_allowlist for {sname!r}")
    if cwd is not None and not isinstance(cwd, str):
        raise PackValidationError(f"tools.yaml: invalid cwd for {sname!r}")
    anchored_cwd = str((root / cwd).resolve()) if cwd is not None else str(root)
    cmd0 = sys.executable if cmd[0] in ("python3", "{python}") else cmd[0]
    return ServerSpec(sname, (cmd0, *cmd[1:]), tuple(env_allow), anchored_cwd)


def _parse_tool_spec(
    item: object, servers: dict[str, ServerSpec], seen_tools: dict[str, ToolSpec]
) -> ToolSpec:
    if not isinstance(item, dict):
        raise PackValidationError("tools.yaml: tool entry must be a mapping")
    tname = item.get("name")
    server = item.get("server")
    dc = item.get("data_class")
    desc = item.get("description")
    schema = item.get("input_schema") or {"type": "object", "properties": {}}
    if not (isinstance(tname, str) and tname.strip() and tname not in seen_tools):
        raise PackValidationError(f"tools.yaml: invalid or duplicate tool {tname!r}")
    if not isinstance(server, str) or (server != "builtin" and server not in servers):
        raise PackValidationError(f"tools.yaml: tool {tname!r} references unknown server")
    if server == "builtin" and tname not in BUILTIN_TOOL_NAMES:
        raise PackValidationError(f"tools.yaml: tool {tname!r} is not a real builtin tool")
    if not (isinstance(dc, str) and dc.strip() and isinstance(desc, str) and desc.strip()):
        raise PackValidationError(f"tools.yaml: tool {tname!r} requires data_class and description")
    if not isinstance(schema, dict):
        raise PackValidationError(f"tools.yaml: tool {tname!r} input_schema must be a mapping")
    return ToolSpec(tname, server, dc.strip(), desc.strip(), schema)


def _load_tools(root: Path) -> tuple[dict[str, ServerSpec], dict[str, ToolSpec]]:
    tp = root / "tools.yaml"
    if not tp.is_file():
        raise PackValidationError("Missing or invalid tools.yaml")
    raw = yaml.safe_load(tp.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise PackValidationError("Missing or invalid tools.yaml")
    servers: dict[str, ServerSpec] = {}
    for sname, sdata in (raw.get("servers") or {}).items():
        spec = _parse_server_spec(root, sname, sdata)
        servers[spec.name] = spec
    tools: dict[str, ToolSpec] = {}
    for item in raw.get("tools") or []:
        tspec = _parse_tool_spec(item, servers, tools)
        tools[tspec.name] = tspec
    return servers, tools


def _load_policy(root: Path) -> PolicySpec:
    pp = root / "policy.yaml"
    if not pp.is_file() or not isinstance(
        raw := yaml.safe_load(pp.read_text(encoding="utf-8")), dict
    ):
        raise PackValidationError("Missing or invalid policy.yaml")
    default_action, max_bytes = (
        raw.get("default_action", "deny"),
        raw.get("max_index_bytes", MAX_INDEX_BYTES),
    )
    if default_action not in ("deny", "confirm"):
        raise PackValidationError("policy.yaml: default_action must be 'deny' or 'confirm'")
    if (
        isinstance(max_bytes, bool)
        or not isinstance(max_bytes, int)
        or not (1 <= max_bytes <= MAX_INDEX_BYTES)
    ):
        raise PackValidationError(f"policy.yaml: max_index_bytes must be 1..{MAX_INDEX_BYTES}")
    audit_raw = raw.get("audit_classes") or []
    if not isinstance(audit_raw, list) or not all(isinstance(x, str) for x in audit_raw):
        raise PackValidationError("policy.yaml: audit_classes must be a list of strings")
    rules: dict[str, str] = {}
    for k, v in (raw.get("rules") or {}).items():
        if not isinstance(k, str) or not isinstance(v, str) or v not in _VALID_ACTIONS:
            raise PackValidationError(f"policy.yaml: invalid rule {k!r}: {v!r}")
        rules[k] = v
    return PolicySpec(default_action, frozenset(audit_raw), rules, max_bytes)


def _render_index(persona: str, skills: dict[str, SkillEntry], tools: dict[str, ToolSpec]) -> str:
    lines = [persona, "", "## Available Skills (load lazily via expert.load_skill)"]
    lines.extend([f"- {s.name}: {s.description}" for s in skills.values()] or ["- (none)"])
    lines.extend(["", "## Declared Tools"])
    lines.extend(
        [f"- {t.name} [{t.data_class}]: {t.description}" for t in tools.values()] or ["- (none)"]
    )
    return "\n".join(lines).strip() + "\n"


def load_pack(pack_dir: str | Path) -> ExpertPack:
    """Load and validate an immutable Expert Pack directory."""
    root = Path(pack_dir).resolve()
    if not root.is_dir() or not _SLUG_RE.match(expert_id := root.name):
        raise PackValidationError(f"Invalid or missing expert pack directory: {root}")
    pack_sha = _check_immutability_and_hash(root)
    pp = root / "persona.md"
    if not pp.is_file() or not (persona := pp.read_text(encoding="utf-8").strip()):
        raise PackValidationError("Missing or empty persona.md")
    skills, (servers, tools), policy = _load_skills(root), _load_tools(root), _load_policy(root)
    index_text = _render_index(persona, skills, tools)
    if (index_bytes := len(index_text.encode())) > policy.max_index_bytes:
        raise PackValidationError(
            f"Pack index {index_bytes} bytes, exceeding limit {policy.max_index_bytes}"
        )
    return ExpertPack(
        expert_id,
        root,
        persona,
        skills,
        servers,
        tools,
        policy,
        index_text,
        index_bytes,
        pack_sha,
        (root,),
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
    rules: dict[str, str] = {}
    audit_classes: set[str] = set()
    personas: list[str] = []
    h = hashlib.sha256()
    for p in packs:
        if p.expert_id in seen_ids:
            raise PackValidationError(f"Duplicate expert pack in composition: {p.expert_id!r}")
        seen_ids.add(p.expert_id)
        _merge_pack_into_composite(p, servers, tools, rules, skills)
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
    )
