"""Immutable Expert Pack loader and validator (open SKILL.md format, <=8 KB index)."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

MAX_INDEX_BYTES = 8192
_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_VALID_ACTIONS = frozenset({"allow", "confirm", "deny"})
_FORBIDDEN_STATE_NAMES = frozenset({"memory", "transcripts", "audit.log", "state.db"})
_FORBIDDEN_SUFFIXES = (".db", ".sqlite", ".sqlite3", ".db-wal", ".db-shm")


class PackValidationError(ValueError):
    """Raised when an Expert Pack violates structural, size, or policy invariants."""


@dataclass(frozen=True)
class SkillEntry:
    name: str
    description: str
    path: Path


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

    def action_for(self, tool_name: str) -> str:
        return self.rules.get(tool_name, self.default_action)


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

    def load_skill_body(self, name: str) -> str:
        entry = self.skills.get(name)
        if entry is None:
            raise KeyError(f"Unknown skill: {name}")
        raw = entry.path.read_text(encoding="utf-8")
        _, body = _split_frontmatter(raw, entry.path)
        return body.strip()


def _split_frontmatter(raw: str, path: Path) -> tuple[dict[str, Any], str]:
    if not raw.startswith("---\n") and not raw.startswith("---\r\n"):
        raise PackValidationError(f"{path}: SKILL.md must start with YAML frontmatter '---'")
    parts = raw.split("---", 2)
    if len(parts) < 3:
        raise PackValidationError(f"{path}: unclosed YAML frontmatter")
    loaded = yaml.safe_load(parts[1])
    if not isinstance(loaded, dict):
        raise PackValidationError(f"{path}: frontmatter must be a YAML mapping")
    return loaded, parts[2]


def _assert_within_root(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise PackValidationError(f"Path escapes pack root via symlink: {path}") from exc
    return resolved


def _check_no_runtime_state(root: Path) -> None:
    for item in root.rglob("*"):
        _assert_within_root(item, root)
        rel = item.relative_to(root)
        if item.name in _FORBIDDEN_STATE_NAMES or item.name.endswith(_FORBIDDEN_SUFFIXES):
            raise PackValidationError(
                f"Pack must be immutable config only; forbidden runtime state found: {rel}"
            )


def _compute_pack_sha256(root: Path) -> str:
    h = hashlib.sha256()
    files = sorted(p for p in root.rglob("*") if p.is_file())
    for p in files:
        rel = p.relative_to(root).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(p.read_bytes())
        h.update(b"\x00")
    return h.hexdigest()


def _load_skills(root: Path) -> dict[str, SkillEntry]:
    skills_dir = root / "skills"
    result: dict[str, SkillEntry] = {}
    if not skills_dir.exists():
        return result
    if not skills_dir.is_dir():
        raise PackValidationError("skills must be a directory")

    for child in sorted(skills_dir.iterdir()):
        if not child.is_dir():
            continue
        skill_file = child / "SKILL.md"
        if not skill_file.is_file():
            raise PackValidationError(f"Skill directory missing SKILL.md: {child.name}")
        meta, _ = _split_frontmatter(skill_file.read_text(encoding="utf-8"), skill_file)
        name = meta.get("name")
        desc = meta.get("description")
        if not isinstance(name, str) or not _SLUG_RE.match(name):
            raise PackValidationError(f"{skill_file}: invalid skill name {name!r}")
        if name != child.name:
            raise PackValidationError(
                f"{skill_file}: skill name {name!r} must match directory {child.name!r}"
            )
        if not isinstance(desc, str) or not desc.strip():
            raise PackValidationError(f"{skill_file}: skill description must be non-empty")
        result[name] = SkillEntry(name=name, description=desc.strip(), path=skill_file)
    return result


def _load_tools(root: Path) -> tuple[dict[str, ServerSpec], dict[str, ToolSpec]]:
    tools_path = root / "tools.yaml"
    if not tools_path.is_file():
        raise PackValidationError("Missing required tools.yaml")
    raw = yaml.safe_load(tools_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise PackValidationError("tools.yaml must be a mapping")

    servers: dict[str, ServerSpec] = {}
    raw_servers = raw.get("servers") or {}
    if not isinstance(raw_servers, dict):
        raise PackValidationError("tools.yaml: servers must be a mapping")
    for sname, sdata in raw_servers.items():
        if not isinstance(sname, str) or not isinstance(sdata, dict):
            raise PackValidationError(f"tools.yaml: invalid server entry {sname!r}")
        cmd = sdata.get("command")
        if not isinstance(cmd, list) or not cmd or not all(isinstance(x, str) for x in cmd):
            raise PackValidationError(f"tools.yaml: server {sname!r} requires string list command")
        env_allow = sdata.get("env_allowlist") or []
        if not isinstance(env_allow, list) or not all(isinstance(x, str) for x in env_allow):
            raise PackValidationError(f"tools.yaml: server {sname!r} env_allowlist must be strings")
        cwd = sdata.get("cwd")
        if cwd is not None and not isinstance(cwd, str):
            raise PackValidationError(f"tools.yaml: server {sname!r} cwd must be a string")
        servers[sname] = ServerSpec(
            name=sname, command=tuple(cmd), env_allowlist=tuple(env_allow), cwd=cwd
        )

    tools: dict[str, ToolSpec] = {}
    raw_tools = raw.get("tools") or []
    if not isinstance(raw_tools, list):
        raise PackValidationError("tools.yaml: tools must be a list")
    for item in raw_tools:
        if not isinstance(item, dict):
            raise PackValidationError("tools.yaml: each tool entry must be a mapping")
        tname = item.get("name")
        server = item.get("server")
        data_class = item.get("data_class")
        desc = item.get("description")
        schema = item.get("input_schema") or {"type": "object", "properties": {}}
        if not isinstance(tname, str) or not tname.strip():
            raise PackValidationError("tools.yaml: tool name must be non-empty string")
        if tname in tools:
            raise PackValidationError(f"tools.yaml: duplicate tool {tname!r}")
        if not isinstance(server, str) or (server != "builtin" and server not in servers):
            raise PackValidationError(f"tools.yaml: tool {tname!r} references unknown server")
        if not isinstance(data_class, str) or not data_class.strip():
            raise PackValidationError(f"tools.yaml: tool {tname!r} requires non-empty data_class")
        if not isinstance(desc, str) or not desc.strip():
            raise PackValidationError(f"tools.yaml: tool {tname!r} requires non-empty description")
        if not isinstance(schema, dict):
            raise PackValidationError(f"tools.yaml: tool {tname!r} input_schema must be a mapping")
        tools[tname] = ToolSpec(
            name=tname,
            server=server,
            data_class=data_class.strip(),
            description=desc.strip(),
            input_schema=schema,
        )
    return servers, tools


def _load_policy(root: Path) -> PolicySpec:
    policy_path = root / "policy.yaml"
    if not policy_path.is_file():
        raise PackValidationError("Missing required policy.yaml")
    raw = yaml.safe_load(policy_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise PackValidationError("policy.yaml must be a mapping")

    default_action = raw.get("default_action", "deny")
    if default_action not in ("deny", "confirm"):
        raise PackValidationError("policy.yaml: default_action must be 'deny' or 'confirm'")

    max_bytes = raw.get("max_index_bytes", MAX_INDEX_BYTES)
    if not isinstance(max_bytes, int) or max_bytes <= 0 or max_bytes > MAX_INDEX_BYTES:
        raise PackValidationError(f"policy.yaml: max_index_bytes must be 1..{MAX_INDEX_BYTES}")

    audit_raw = raw.get("audit_classes") or []
    if not isinstance(audit_raw, list) or not all(isinstance(x, str) for x in audit_raw):
        raise PackValidationError("policy.yaml: audit_classes must be a list of strings")

    rules_raw = raw.get("rules") or {}
    if not isinstance(rules_raw, dict):
        raise PackValidationError("policy.yaml: rules must be a mapping")
    rules: dict[str, str] = {}
    for k, v in rules_raw.items():
        if not isinstance(k, str) or not isinstance(v, str) or v not in _VALID_ACTIONS:
            raise PackValidationError(f"policy.yaml: invalid rule {k!r}: {v!r}")
        rules[k] = v

    return PolicySpec(
        default_action=default_action,
        audit_classes=frozenset(audit_raw),
        rules=rules,
        max_index_bytes=max_bytes,
    )


def _render_index(persona: str, skills: dict[str, SkillEntry], tools: dict[str, ToolSpec]) -> str:
    lines = [persona.strip(), "", "## Available Skills (load lazily via expert.load_skill)"]
    if skills:
        for s in skills.values():
            lines.append(f"- {s.name}: {s.description}")
    else:
        lines.append("- (none)")
    lines.append("")
    lines.append("## Declared Tools")
    if tools:
        for t in tools.values():
            lines.append(f"- {t.name} [{t.data_class}]: {t.description}")
    else:
        lines.append("- (none)")
    return "\n".join(lines).strip() + "\n"


def load_pack(pack_dir: str | Path) -> ExpertPack:
    """Load and validate an immutable Expert Pack directory."""
    root = Path(pack_dir).resolve()
    if not root.is_dir():
        raise PackValidationError(f"Pack directory does not exist: {root}")
    expert_id = root.name
    if not _SLUG_RE.match(expert_id):
        raise PackValidationError(f"Invalid expert directory slug: {expert_id!r}")

    _check_no_runtime_state(root)

    persona_path = root / "persona.md"
    if not persona_path.is_file():
        raise PackValidationError("Missing required persona.md")
    persona = persona_path.read_text(encoding="utf-8").strip()
    if not persona:
        raise PackValidationError("persona.md must not be empty")

    skills = _load_skills(root)
    servers, tools = _load_tools(root)
    policy = _load_policy(root)

    index_text = _render_index(persona, skills, tools)
    index_bytes = len(index_text.encode("utf-8"))
    if index_bytes > policy.max_index_bytes:
        raise PackValidationError(
            f"Initial pack index is {index_bytes} bytes, exceeding limit {policy.max_index_bytes}"
        )

    return ExpertPack(
        expert_id=expert_id,
        root=root,
        persona=persona,
        skills=skills,
        servers=servers,
        tools=tools,
        policy=policy,
        index_text=index_text,
        index_bytes=index_bytes,
        pack_sha256=_compute_pack_sha256(root),
    )
