"""Contract validator (`sov-expert check-pack`) for immutable SOV App Expert Packs."""

from __future__ import annotations

import hashlib
import os
import re
import stat
import tomllib
import unicodedata
from pathlib import Path
from typing import Any

from sov_expert.pack import BUILTIN_TOOL_NAMES, ExpertPack, load_pack

_MAX_MANIFEST_BYTES = 64 * 1024
_CONTRACT_RE = re.compile(r"^[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)+@[1-9][0-9]*$")
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_SEMVER_RE = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+(?:[-+][A-Za-z0-9.-]+)?$")
_PACK_DIR_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]*(?:/[a-zA-Z0-9][a-zA-Z0-9._-]*)*$")
_PREFIX_RE = re.compile(r"^[a-z][a-z0-9_]{1,23}:$")
_TOOL_PREFIX_RE = re.compile(r"^[a-z][a-z0-9_]{1,23}\.$")
_ARG_KEY_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
_TOOL_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{1,23}\.[a-z][a-z0-9_]{1,47}$")
_VALUE_FORMATS: dict[str, re.Pattern[str]] = {
    "int_id": re.compile(r"^[1-9][0-9]{0,9}$"),
    "slug": re.compile(r"^[a-zA-Z0-9_-]{1,48}$"),
    "program_code": re.compile(r"^[A-Z0-9][A-Z0-9_-]{1,23}$"),
    "cover_id": re.compile(r"^cov_[a-f0-9]{10}$"),
}
_TOP_KEYS = frozenset({"schema_version", "app", "contracts", "scope", "widget"})
_FORBIDDEN_ENV = frozenset(
    {
        "PYTHONPATH",
        "PYTHONSTARTUP",
        "PYTHONHOME",
        "LD_PRELOAD",
        "LD_LIBRARY_PATH",
        "LD_AUDIT",
        "NODE_OPTIONS",
        "BASH_ENV",
        "PATH",
    }
)


def _is_clean_text(val: Any, max_len: int) -> bool:
    if not isinstance(val, str) or not val.strip() or len(val) > max_len:
        return False
    return all(unicodedata.category(ch) not in ("Cc", "Cf", "Co", "Cn", "Zl", "Zp") for ch in val)


def _read_fd_bounded(fd: int, limit: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = os.read(fd, min(8192, limit + 1 - total))
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
        if total > limit:
            raise ValueError("sov-app.toml exceeded 64 KB limit")
    return b"".join(chunks)


def read_pack_manifest_strict(pack_root: Path) -> tuple[dict[str, Any], str]:
    """Read `<pack_root>/sov-app.toml` via O_DIRECTORY+O_NOFOLLOW and return (parsed, sha256)."""
    if not hasattr(os, "O_NOFOLLOW"):
        raise ValueError("Platform lacks O_NOFOLLOW required for safe manifest loading")
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | os.O_NOFOLLOW
    dir_fd = os.open(str(pack_root.resolve()), dir_flags)
    try:
        file_flags = os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0)
        try:
            fd = os.open("sov-app.toml", file_flags, dir_fd=dir_fd)
        except FileNotFoundError as exc:
            raise ValueError("Missing required in-pack manifest: sov-app.toml") from exc
        except OSError as exc:
            raise ValueError(f"Cannot safely open sov-app.toml: {exc.strerror}") from exc
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_size > _MAX_MANIFEST_BYTES:
                raise ValueError("sov-app.toml must be a regular file <= 64 KB")
            raw = _read_fd_bounded(fd, _MAX_MANIFEST_BYTES)
        finally:
            os.close(fd)
    finally:
        os.close(dir_fd)
    return tomllib.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()


def _check_contracts(raw: dict[str, Any], errors: list[str]) -> dict[str, list[str]]:
    contracts = raw.get("contracts")
    if not isinstance(contracts, dict):
        errors.append("sov-app.toml: missing [contracts] table")
        return {"consumes": [], "produces": []}
    out: dict[str, list[str]] = {}
    for field in ("consumes", "produces"):
        items = contracts.get(field)
        if not isinstance(items, list) or not all(
            isinstance(x, str) and _CONTRACT_RE.fullmatch(x) for x in items
        ):
            errors.append(f"sov-app.toml: [contracts].{field} must be valid contract IDs")
            out[field] = []
        else:
            out[field] = list(items)
    return out


def _check_app_and_contracts(
    raw: dict[str, Any], pack: ExpertPack, errors: list[str]
) -> dict[str, Any]:
    if unknown := sorted(set(raw) - _TOP_KEYS):
        errors.append(f"sov-app.toml: unknown top-level keys: {unknown}")
    sv = raw.get("schema_version")
    if type(sv) is not int or sv != 1:
        errors.append("sov-app.toml: schema_version must be integer 1")
    app = raw.get("app")
    if not isinstance(app, dict):
        errors.append("sov-app.toml: missing [app] table")
        app = {}
    if not isinstance(app.get("id"), str) or not _ID_RE.fullmatch(app["id"]):
        errors.append("sov-app.toml: [app].id must be a valid slug")
    if not _is_clean_text(app.get("name"), 80):
        errors.append("sov-app.toml: [app].name invalid")
    if not isinstance(app.get("version"), str) or not _SEMVER_RE.fullmatch(app["version"]):
        errors.append("sov-app.toml: [app].version must be semver")
    pdir = app.get("pack_dir")
    if not isinstance(pdir, str) or not _PACK_DIR_RE.fullmatch(pdir) or ".." in pdir.split("/"):
        errors.append("sov-app.toml: [app].pack_dir must be a safe relative POSIX path")
    if app.get("kind") != "sov-app":
        errors.append("sov-app.toml: [app].kind must be 'sov-app'")
    ui_uri = app.get("ui_resource")
    if ui_uri is not None and str(ui_uri) not in pack.ui_resources:
        errors.append(f"sov-app.toml: [app].ui_resource {ui_uri!r} not declared in tools.yaml")
    return _check_contracts(raw, errors)


def _check_scopeless(
    raw_sl: Any, t_pref: str, pack: ExpertPack, non_builtin: set[str], errors: list[str]
) -> None:
    if raw_sl is None:
        return
    if not isinstance(raw_sl, list) or not all(
        isinstance(x, str) and x.startswith(t_pref) and _TOOL_NAME_RE.fullmatch(x) for x in raw_sl
    ):
        errors.append("sov-app.toml: invalid [scope].scopeless_tools")
        return
    for tname in raw_sl:
        if tname not in non_builtin:
            errors.append(f"sov-app.toml: scopeless_tools undeclared tool {tname!r}")
        elif pack.policy.rules.get(tname) != "allow":
            errors.append(f"sov-app.toml: scopeless tool {tname!r} must have 'allow' policy")


def _check_scope_section(
    raw_scope: Any, pack: ExpertPack, non_builtin: set[str], errors: list[str]
) -> dict[str, Any] | None:
    if raw_scope is None:
        return None
    if not isinstance(raw_scope, dict):
        errors.append("sov-app.toml: [scope] must be a table")
        return None
    t_pref = raw_scope.get("tool_prefix")
    pref = raw_scope.get("prefix")
    akey = raw_scope.get("arg_key")
    vfmt = raw_scope.get("value_format")
    if not (isinstance(t_pref, str) and _TOOL_PREFIX_RE.fullmatch(t_pref)) or not (
        isinstance(pref, str) and _PREFIX_RE.fullmatch(pref)
    ):
        errors.append("sov-app.toml: invalid [scope].tool_prefix or prefix")
    if not (isinstance(akey, str) and _ARG_KEY_RE.fullmatch(akey)) or not (
        isinstance(vfmt, str) and vfmt in _VALUE_FORMATS
    ):
        errors.append("sov-app.toml: invalid [scope].arg_key or value_format")
    _check_scopeless(raw_scope.get("scopeless_tools"), str(t_pref or ""), pack, non_builtin, errors)
    if (
        isinstance(t_pref, str)
        and _TOOL_PREFIX_RE.fullmatch(t_pref)
        and any(not t.startswith(t_pref) for t in non_builtin)
    ):
        errors.append(f"sov-app.toml: all pack tools must start with {t_pref!r}")
    return raw_scope


def _check_action_scope_arg(
    idx: int, args: dict[str, Any], scope: Any, scope_cfg: dict[str, Any], errors: list[str]
) -> None:
    akey = str(scope_cfg.get("arg_key") or "")
    vfmt = scope_cfg.get("value_format")
    if akey not in args:
        errors.append(f"sov-app.toml: quick_actions[{idx}].args missing scope key {akey!r}")
        return
    val = args[akey]
    ok_type = (type(val) is int) if vfmt == "int_id" else isinstance(val, str)
    pat = _VALUE_FORMATS.get(vfmt) if isinstance(vfmt, str) else None
    if not ok_type or pat is None or not pat.fullmatch(str(val)):
        errors.append(f"sov-app.toml: quick_actions[{idx}].args[{akey!r}] invalid for {vfmt!r}")
        return
    expected = f"{scope_cfg.get('prefix', '')}{val}"
    if scope != expected:
        errors.append(f"sov-app.toml: quick_actions[{idx}].scope {scope!r} must match {expected!r}")


def _check_action_args(
    idx: int,
    tname: str,
    args: dict[str, Any],
    scope: Any,
    pack: ExpertPack,
    scope_cfg: dict[str, Any] | None,
    errors: list[str],
) -> None:
    schema = pack.tools[tname].input_schema
    req_keys = set(schema.get("required") or [])
    if missing := sorted(req_keys - set(args)):
        errors.append(f"sov-app.toml: quick_actions[{idx}].args missing required keys {missing}")
    if schema.get("additionalProperties") is False:
        props = set((schema.get("properties") or {}).keys())
        if extra := sorted(set(args) - props):
            errors.append(f"sov-app.toml: quick_actions[{idx}].args has unknown keys {extra}")
    if scope_cfg is not None:
        raw_sl = scope_cfg.get("scopeless_tools")
        sl = {x for x in raw_sl if isinstance(x, str)} if isinstance(raw_sl, list) else set()
        if tname not in sl:
            _check_action_scope_arg(idx, args, scope, scope_cfg, errors)


def _check_one_action(
    idx: int,
    act: Any,
    allowed_set: set[str],
    pack: ExpertPack,
    scope_cfg: dict[str, Any] | None,
    errors: list[str],
) -> None:
    if not isinstance(act, dict):
        errors.append(f"sov-app.toml: quick_actions[{idx}] must be a table")
        return
    tname = act.get("tool")
    args = act.get("args", {})
    if not _is_clean_text(act.get("label"), 48):
        errors.append(f"sov-app.toml: quick_actions[{idx}].label invalid")
    if not isinstance(tname, str) or tname not in pack.tools:
        errors.append(f"sov-app.toml: quick_actions[{idx}].tool undeclared: {tname!r}")
        return
    if pack.policy.rules.get(tname) != "allow":
        errors.append(f"sov-app.toml: quick_actions[{idx}].tool {tname!r} requires policy 'allow'")
    if tname not in allowed_set:
        errors.append(
            f"sov-app.toml: quick_actions[{idx}].tool {tname!r} must be in widget.allowed_tools"
        )
    if not isinstance(args, dict):
        errors.append(f"sov-app.toml: quick_actions[{idx}].args must be a table")
        return
    _check_action_args(idx, tname, args, act.get("scope", ""), pack, scope_cfg, errors)


def _check_quick_actions(
    actions: Any,
    allowed_set: set[str],
    pack: ExpertPack,
    scope_cfg: dict[str, Any] | None,
    errors: list[str],
) -> None:
    if actions is None:
        return
    if not isinstance(actions, list) or len(actions) > 4:
        errors.append("sov-app.toml: [widget].quick_actions must be a list of <= 4 actions")
        return
    for idx, act in enumerate(actions):
        _check_one_action(idx, act, allowed_set, pack, scope_cfg, errors)


def _check_widget_allowed_tools(raw_allowed: Any, pack: ExpertPack, errors: list[str]) -> set[str]:
    if raw_allowed is None:
        return set()
    if not isinstance(raw_allowed, list) or not all(isinstance(x, str) for x in raw_allowed):
        errors.append("sov-app.toml: [widget].allowed_tools must be a list of tool names")
        return set()
    allowed_set: set[str] = set()
    for tname in raw_allowed:
        if tname in BUILTIN_TOOL_NAMES or tname not in pack.tools:
            errors.append(f"sov-app.toml: widget tool {tname!r} undeclared or builtin")
        elif pack.policy.rules.get(tname) != "allow":
            errors.append(f"sov-app.toml: widget tool {tname!r} requires policy 'allow'")
        else:
            allowed_set.add(tname)
    return allowed_set


def _check_widget_section(
    raw_widget: Any, pack: ExpertPack, scope_cfg: dict[str, Any] | None, errors: list[str]
) -> bool:
    if raw_widget is None:
        return False
    if not isinstance(raw_widget, dict):
        errors.append("sov-app.toml: [widget] must be a table")
        return False
    uri = raw_widget.get("uri")
    if not isinstance(uri, str) or uri not in pack.ui_resources:
        errors.append(f"sov-app.toml: [widget].uri {uri!r} not in pack ui_resources")
    allowed_set = _check_widget_allowed_tools(raw_widget.get("allowed_tools"), pack, errors)
    _check_quick_actions(raw_widget.get("quick_actions"), allowed_set, pack, scope_cfg, errors)
    return True


def _check_consistency(pack: ExpertPack, non_builtin: set[str], errors: list[str]) -> None:
    non_builtin_rules = {n for n in pack.policy.rules if n not in BUILTIN_TOOL_NAMES}
    if missing_rules := sorted(non_builtin - non_builtin_rules):
        errors.append(f"policy.yaml missing explicit rules for tools: {missing_rules}")
    if orphan_rules := sorted(non_builtin_rules - non_builtin):
        errors.append(f"policy.yaml has orphan rules not in tools.yaml: {orphan_rules}")
    for sname, sspec in pack.servers.items():
        if bad_env := sorted(set(sspec.env_allowlist) & _FORBIDDEN_ENV):
            errors.append(f"tools.yaml server {sname!r} has forbidden env_allowlist: {bad_env}")


def check_pack(pack_dir: str | Path) -> dict[str, Any]:
    """Run full contract, manifest, and 3-way tool/policy consistency validation on a SOV App pack."""
    pack = load_pack(pack_dir)
    errors: list[str] = []
    manifest, manifest_sha256 = read_pack_manifest_strict(pack.root)
    contracts = _check_app_and_contracts(manifest, pack, errors)
    non_builtin = {n for n in pack.tools if n not in BUILTIN_TOOL_NAMES}
    scope_cfg = _check_scope_section(manifest.get("scope"), pack, non_builtin, errors)
    has_widget = _check_widget_section(manifest.get("widget"), pack, scope_cfg, errors)
    _check_consistency(pack, non_builtin, errors)
    return {
        "ok": not errors,
        "expert_id": pack.expert_id,
        "pack_sha256": pack.pack_sha256,
        "manifest_sha256": manifest_sha256,
        "index_bytes": pack.index_bytes,
        "max_index_bytes": pack.policy.max_index_bytes,
        "tools_count": len(pack.tools),
        "ui_resources": sorted(pack.ui_resources),
        "contracts": contracts,
        "has_scope": scope_cfg is not None,
        "has_widget": has_widget,
        "errors": errors,
    }
