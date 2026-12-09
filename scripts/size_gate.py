"""Hard LOC size gate: <=3000 prod LOC for core kit (sov_expert/), <=400 LOC/file across sov_expert/ + apps/."""

from __future__ import annotations

import sys
from pathlib import Path

MAX_CORE_KIT_LOC = 3000
MAX_FILE_PROD_LOC = 400


def check_repo(repo_root: Path) -> tuple[bool, int, list[tuple[str, int]], list[str]]:
    core_dir = repo_root / "sov_expert"
    apps_dir = repo_root / "apps"
    core_files = sorted(core_dir.rglob("*.py")) if core_dir.is_dir() else []
    app_files = sorted(apps_dir.rglob("*.py")) if apps_dir.is_dir() else []
    if not core_files:
        return False, 0, [], ["No core kit files found under sov_expert/"]

    core_total = 0
    rows: list[tuple[str, int]] = []
    violations: list[str] = []
    for path in core_files + app_files:
        lines = len(path.read_text(encoding="utf-8").splitlines())
        rel = path.relative_to(repo_root).as_posix()
        rows.append((rel, lines))
        if path.is_relative_to(core_dir):
            core_total += lines
        if lines > MAX_FILE_PROD_LOC:
            violations.append(f"{rel}: {lines} LOC > {MAX_FILE_PROD_LOC} max/file")
    if core_total > MAX_CORE_KIT_LOC:
        violations.append(f"core kit sov_expert/ LOC {core_total} > {MAX_CORE_KIT_LOC}")
    return not violations, core_total, rows, violations


def main(argv: list[str] | None = None) -> int:
    root = Path(argv[0]).resolve() if argv else Path(__file__).resolve().parent.parent
    ok, core_total, rows, violations = check_repo(root)
    print("File                                       LOC")
    print("-" * 48)
    for rel, lines in rows:
        print(f"{rel:<42} {lines:>4}")
    print("-" * 48)
    print(f"{'CORE KIT LOC (sov_expert/)':<42} {core_total:>4} / {MAX_CORE_KIT_LOC}")
    if not ok:
        print("\nSIZE GATE FAILED:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1
    print("\nSIZE GATE PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
