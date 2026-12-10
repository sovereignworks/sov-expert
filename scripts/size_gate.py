"""Hard AST statement, anti-golfing, capability-budget, and LOC safety gate for sov-expert."""

from __future__ import annotations

import ast
import sys
import tomllib
from pathlib import Path

MAX_CORE_KIT_LOC = 3000
MAX_FILE_STATEMENTS = 260
MAX_FUNC_STATEMENTS = 65


def _owned_stmt_count(func: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    total = 0
    stack: list[ast.AST] = list(func.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            total += 1
            continue
        if isinstance(node, ast.stmt):
            total += 1
        stack.extend(ast.iter_child_nodes(node))
    return total


def _analyze_file(path: Path, rel: str) -> tuple[int, int, list[str]]:
    text = path.read_text(encoding="utf-8")
    raw_lines = len(text.splitlines())
    tree = ast.parse(text, filename=rel)
    stmts = 0
    line_counts: dict[int, int] = {}
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.stmt):
            stmts += 1
            ln = getattr(node, "lineno", 0)
            if ln:
                line_counts[ln] = line_counts.get(ln, 0) + 1
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn_stmts = _owned_stmt_count(node)
            if fn_stmts > MAX_FUNC_STATEMENTS:
                violations.append(
                    f"{rel}:{node.name}: {fn_stmts} stmts > {MAX_FUNC_STATEMENTS} max/fn"
                )
    multi = [ln for ln, count in sorted(line_counts.items()) if count > 1]
    if multi:
        violations.append(f"{rel}: multi-statement line(s) forbidden: {multi[:5]}")
    if stmts > MAX_FILE_STATEMENTS:
        violations.append(f"{rel}: {stmts} stmts > {MAX_FILE_STATEMENTS} max/file")
    return raw_lines, stmts, violations


def _load_caps_and_budget(repo_root: Path) -> tuple[int | None, int]:
    bp = repo_root / "sov_budget.toml"
    if not bp.is_file():
        return None, MAX_CORE_KIT_LOC
    raw = tomllib.loads(bp.read_text(encoding="utf-8"))
    caps = raw.get("capabilities") or []
    base = int(raw.get("base_statements", 600))
    per_cap = int(raw.get("per_capability_statements", 220))
    extra = sum(int(c.get("extra_statements", 0)) for c in caps if isinstance(c, dict))
    loc_cap = max(MAX_CORE_KIT_LOC, 1200 + len(caps) * 250)
    return base + len(caps) * per_cap + extra, loc_cap


def check_repo(repo_root: Path) -> tuple[bool, int, list[tuple[str, int, int]], list[str]]:
    core_dir = repo_root / "sov_expert"
    apps_dir = repo_root / "apps"
    core_files = sorted(core_dir.rglob("*.py")) if core_dir.is_dir() else []
    app_files = sorted(apps_dir.rglob("*.py")) if apps_dir.is_dir() else []
    if not core_files:
        return False, 0, [], ["No core kit files found under sov_expert/"]

    core_loc, total_stmts = 0, 0
    rows: list[tuple[str, int, int]] = []
    violations: list[str] = []
    for path in core_files + app_files:
        rel = path.relative_to(repo_root).as_posix()
        raw_lines, stmts, file_viols = _analyze_file(path, rel)
        rows.append((rel, raw_lines, stmts))
        total_stmts += stmts
        if path.is_relative_to(core_dir):
            core_loc += raw_lines
        violations.extend(file_viols)
    stmt_cap, loc_cap = _load_caps_and_budget(repo_root)
    if core_loc > loc_cap:
        violations.append(f"core kit sov_expert/ LOC {core_loc} > {loc_cap}")
    if stmt_cap is not None and total_stmts > stmt_cap:
        violations.append(f"total AST statements {total_stmts} > capability budget {stmt_cap}")
    return not violations, core_loc, rows, violations


def main(argv: list[str] | None = None) -> int:
    root = Path(argv[0]).resolve() if argv else Path(__file__).resolve().parent.parent
    ok, core_loc, rows, violations = check_repo(root)
    stmt_cap, loc_cap = _load_caps_and_budget(root)
    total_stmts = sum(r[2] for r in rows)
    print(f"{'File':<40} {'LOC':>5} {'Stmts':>6}")
    print("-" * 54)
    for rel, lines, stmts in rows:
        print(f"{rel:<40} {lines:>5} {stmts:>6}")
    print("-" * 54)
    print(f"{'CORE KIT LOC (sov_expert/)':<40} {core_loc:>5} / {loc_cap}")
    if stmt_cap is not None:
        print(f"{'TOTAL AST STATEMENTS (capability cap)':<40} {total_stmts:>5} / {stmt_cap}")
    if not ok:
        print("\nSIZE GATE FAILED:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1
    print("\nSIZE GATE PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
