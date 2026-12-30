#!/usr/bin/env python3
"""FYM-QF2: W/T/L of the quad.quadriflow arms against the stored FYM-Q2 rows (Blender arms + our arms), with the
FYM-Q2 scorer (scripts/quads_bench/qb.py families: SHAPE / QUAD / ROBUST / TIME). No Blender run.

  compare30.py --stored out/quads_v02/rows.json --new <rows.json of run_bench.py collect> --md out.md --json out.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "quads_bench"))
import qb  # noqa: E402
import table  # noqa: E402

FAMS = ("SHAPE", "QUAD", "ROBUST", "TIME")
NEW_ARMS = ("ours_quadriflow", "ours_quadriflow_bl")
VS = ("bl_qf_default", "bl_qf_sharp", "bl_voxel", "ours_default", "ours_pick", "ours_flow", "ours_best")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stored", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--md", required=True)
    ap.add_argument("--json", required=True)
    a = ap.parse_args()
    rows = json.loads(Path(a.stored).read_text()) + json.loads(Path(a.new).read_text())
    cells = table.index(rows)
    tallies: dict[tuple[str, str], dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    per_cell = []
    budget = {arm: [0, 0] for arm in NEW_ARMS + ("bl_qf_default",)}
    for (m, bq), arms in sorted(cells.items()):
        single = table.input_single(arms, cells, m)
        ours = [arms[x] for x in table.OURS_BEST_FROM if x in arms]
        if ours:
            arms = dict(arms, ours_best=qb.best_ours(ours))
        if m not in qb.MODELS or not any(x in arms for x in NEW_ARMS):
            continue
        pick = arms.get("ours_pick") or (arms.get("ours_default") if qb.pick_is_default(m) else None)
        if pick is not None:
            arms["ours_pick"] = pick
        cv = {"model": m, "budget_q": bq}
        for arm in budget:
            r = arms.get(arm)
            if r and r.get("ok"):
                budget[arm][0] += 1
                budget[arm][1] += 0 if r.get("budget_flag") else 1
            cv[arm] = None if not r else {k: r.get(k) for k in ("ok", "faces", "budget_ratio", "mean_vis", "sj_mean",
                                                                   "irr_share", "seconds", "error")}
        for na in NEW_ARMS:
            if na not in arms:
                continue
            for v in VS:
                if v in arms:
                    f = qb.families(arms[na], arms[v], single)
                    cv[f"{na}|{v}"] = f
                    for k in FAMS:
                        tallies[(na, v)][k].append(f[k])
        per_cell.append(cv)
    lines = ["| arm | vs | n | " + " | ".join(FAMS) + " |", "|---|---|---:|" + "---|" * len(FAMS)]
    summ = {}
    for (na, v), d in sorted(tallies.items()):
        t = {k: qb.tally(d[k]) for k in FAMS}
        summ[f"{na}|{v}"] = t
        lines.append(f"| {na} | {v} | {len(d['SHAPE'])} | " + " | ".join(t[k] for k in FAMS) + " |")
    lines += ["", "| arm | runs ok | within 5 % of budget |", "|---|---:|---:|"]
    for arm, (ok, hit) in budget.items():
        lines.append(f"| {arm} | {ok} | {hit} |")
    Path(a.md).write_text("\n".join(lines) + "\n")
    Path(a.json).write_text(json.dumps({"wtl": summ, "budget": budget, "cells": per_cell}, indent=1))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
