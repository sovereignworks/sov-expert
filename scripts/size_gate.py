"""Hard LOC size gate for sov-expert (<=2000 total prod LOC across sov_expert/ + apps/, <=400/file)."""

from __future__ import annotations

import sys
from pathlib import Path

MAX_TOTAL_PROD_LOC = 2000
MAX_FILE_PROD_LOC = 400
PROD_DIRS = ("sov_expert", "apps")


def check_repo(repo_root: Path) -> tuple[bool, int, list[tuple[str, int]], list[str]]:
    files: list[Path] = []
    for d in PROD_DIRS:
        p = repo_root / d
        if p.is_dir():
            files.extend(sorted(p.rglob("*.py")))
    if not files:
        return False, 0, [], ["No production Python files found"]

    total = 0
    rows: list[tuple[str, int]] = []
    violations: list[str] = []
    for path in sorted(files):
        lines = len(path.read_text(encoding="utf-8").splitlines())
        total += lines
        rel = path.relative_to(repo_root).as_posix()
        rows.append((rel, lines))
        if lines > MAX_FILE_PROD_LOC:
            violations.append(f"{rel}: {lines} LOC > {MAX_FILE_PROD_LOC} max/file")
    if total > MAX_TOTAL_PROD_LOC:
        violations.append(f"total prod LOC {total} > {MAX_TOTAL_PROD_LOC}")
    return not violations, total, rows, violations


def main(argv: list[str] | None = None) -> int:
    root = Path(argv[0]).resolve() if argv else Path(__file__).resolve().parent.parent
    ok, total, rows, violations = check_repo(root)
    print("File                                       LOC")
    print("-" * 48)
    for rel, lines in rows:
        print(f"{rel:<42} {lines:>4}")
    print("-" * 48)
    print(f"{'TOTAL PROD LOC (sov_expert + apps)':<42} {total:>4} / {MAX_TOTAL_PROD_LOC}")
    if not ok:
        print("\nSIZE GATE FAILED:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1
    print("\nSIZE GATE PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
