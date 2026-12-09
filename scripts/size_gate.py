"""Hard LOC size gate for sov-expert (<=2000 total prod LOC, <=400 per file)."""

from __future__ import annotations

import sys
from pathlib import Path

MAX_TOTAL_PROD_LOC = 2000
MAX_FILE_PROD_LOC = 400


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    pkg_dir = repo_root / "sov_expert"
    if not pkg_dir.is_dir():
        print(f"ERROR: package directory missing: {pkg_dir}", file=sys.stderr)
        return 2

    files = sorted(pkg_dir.rglob("*.py"))
    total = 0
    violations: list[str] = []

    print("File                                       LOC")
    print("-" * 48)
    for path in files:
        lines = len(path.read_text(encoding="utf-8").splitlines())
        total += lines
        rel = path.relative_to(repo_root).as_posix()
        print(f"{rel:<42} {lines:>4}")
        if lines > MAX_FILE_PROD_LOC:
            violations.append(f"{rel}: {lines} LOC > {MAX_FILE_PROD_LOC} max/file")

    print("-" * 48)
    print(f"{'TOTAL PROD LOC':<42} {total:>4} / {MAX_TOTAL_PROD_LOC}")

    if total > MAX_TOTAL_PROD_LOC:
        violations.append(f"total prod LOC {total} > {MAX_TOTAL_PROD_LOC}")

    if violations:
        print("\nSIZE GATE FAILED:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1
    print("\nSIZE GATE PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
