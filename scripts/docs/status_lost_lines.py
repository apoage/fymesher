#!/usr/bin/env python3
"""Prove that no line of an old docs/STATUS.md was lost (FYM-D9).

Every non-blank line of `git show <REV>:docs/STATUS.md` must occur, verbatim and at least as often, in the union of the
current docs/STATUS.md and docs/status/*.md (multiset comparison). Prints the counts and every lost line; exit 1 if any.

    python3 scripts/docs/status_lost_lines.py [REV]      # REV defaults to main
"""
from __future__ import annotations

import subprocess
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main(argv: list[str]) -> int:
    rev = argv[1] if len(argv) > 1 else "main"
    old = subprocess.run(["git", "-C", str(REPO), "show", f"{rev}:docs/STATUS.md"], check=True,
                         capture_output=True, text=True).stdout.split("\n")
    old_c = Counter(line for line in old if line.strip())
    new_c: Counter[str] = Counter()
    files = [REPO / "docs/STATUS.md"] + sorted((REPO / "docs/status").glob("*.md"))
    for f in files:
        new_c.update(line for line in f.read_text(encoding="utf-8").split("\n") if line.strip())
    lost = {line: n - new_c[line] for line, n in old_c.items() if new_c[line] < n}
    print(f"old docs/STATUS.md at {rev}: {len(old)} lines, {sum(old_c.values())} non-blank "
          f"({len(old_c)} distinct); searched {len(files)} files; lost lines: {sum(lost.values())}")
    for line, n in lost.items():
        print(f"LOST x{n}: {line[:200]}")
    return 1 if lost else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
