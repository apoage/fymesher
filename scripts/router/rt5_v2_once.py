#!/usr/bin/env python3
"""FYM-RT5: the ONE set-v2 run of the second-try rules stated in scripts/router/README.md ("FYM-RT5"), committed
before this script was run. Replays off / near_miss / closest (k=3,5; diverse + rank) on v1 (LOMO) and v2 (tree fitted on
v1 only) over stored cells, prints the tables and writes one JSON.

    python3 scripts/router/rt5_v2_once.py --cells-v2 scripts/router/data/cells_v2_34arms.json --work DIR --json OUT
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate  # noqa: E402
import fit_tree  # noqa: E402
import route  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells-v2", required=True, type=Path)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--json", required=True, type=Path)
    a = ap.parse_args(argv)
    c1 = evaluate.apply_blender_rows(fit_tree.load_cells(evaluate.Path(evaluate.__file__).parent / "data" / "cells_v1.json"),
                                     json.loads(evaluate.DEFAULT_RESCORED_BLENDER_ROWS.read_text(encoding="utf-8")))
    c2 = fit_tree.load_cells(a.cells_v2)
    secs = json.loads(evaluate.DEFAULT_ARM_SECONDS.read_text(encoding="utf-8"))["seconds"]
    out = {}
    for mode in route.SECOND_TRY_MODES:
        res = evaluate.replay_picks(c1, c2, secs, a.work / mode, ks=(3, 5), second_try=mode)
        print(f"## second_try={mode}")
        print(evaluate.replay_table_md(res["summary"]))
        out[mode] = res
    a.json.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
