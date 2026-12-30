#!/usr/bin/env python3
"""ROUTER_v02 §5.5 class-level verdict (rules 1-4, 8) of an existing scores CSV; nothing is re-run.

Exit 0: every reported class passes. Exit 1: at least one does not. Exit 2: the file could not be judged.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import score  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path, help="scores CSV written by scripts/bench/score.py or run.py")
    ap.add_argument("--arm", required=True, help="the arm that claims the win (R+M)")
    ap.add_argument("--without", default=None, help="the same recipe without the module (R-M)")
    ap.add_argument("--comparators", default=",".join(score.BASELINE_ARMS), help="baseline arms, comma separated")
    ap.add_argument("--class", dest="cls", default=None, help="judge only this class label")
    args = ap.parse_args(argv)
    comparators = tuple(t.strip() for t in args.comparators.split(",") if t.strip())
    try:
        meta, rows = score.read_csv(args.csv)
        if dict(meta).get("schema") != score.CSV_SCHEMA:
            raise ValueError(f"{args.csv}: not a {score.CSV_SCHEMA} file")
        groups = score.rows_by_class(rows)
        if args.cls is not None:
            groups = {k: v for k, v in groups.items() if k == args.cls}
        if not groups:
            raise ValueError(f"{args.csv}: no rows" + (f" of class {args.cls}" if args.cls else ""))
        verdicts = {
            name: score.class_verdict(group, arm=args.arm, without=args.without, comparators=comparators)
            for name, group in groups.items()
        }
    except (OSError, ValueError) as e:
        print("class_verdict: " + " ".join(str(e).split()), file=sys.stderr)
        return 2
    for name, v in verdicts.items():
        print(score.format_class_line(name, v))
        for reason in v["reasons"]:
            print(f"class_verdict: {name}: {reason}", file=sys.stderr)
    return 0 if all(v["verdict"] == "pass" for v in verdicts.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
