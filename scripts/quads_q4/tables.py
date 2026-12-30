#!/usr/bin/env python3
"""FYM-Q4 tables + verdicts from run_q4.py's rows.jsonl (stdlib only).

Usage: tables.py <rows.jsonl> <arm> [--sets dev,held] [--detail]
Verdict of <arm> against `old` per cell (model x side x budget):
  dB = 20 log10(mean_vis_old / mean_vis_arm) (positive = closer to the input), dq = quad share arm - old.
  LOSS: rc != 0 where old had rc 0, or dq < -0.01, or dB < -1.0 (the DEFAULT RULE's 1 dB), or the output opens a closed input.
  WIN: not LOSS and (dq > 0.01 or dB > 0.5).  TIE: otherwise (also: arm not run because identical to old by construction).
--guard G (dev re-scoring of runs made before the guard existed): a kX cell whose quad edge is under G closing cells
counts as identical to old (what `close.noise_min_cell_ratio` G does); needs the run dir (rows.jsonl's dir).
--min-handles N (dev re-scoring): a kX cell whose input has fewer than N handles counts as identical to old (the
chi_trigger floor: 6 -> N = 4).
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict


def latest(path):
    cells = {}
    for line in open(path):
        r = json.loads(line)
        cells[(r["set"], r["model"], r["side"], r["budget"])] = r  # a later line for the same cell replaces it
    return cells


def resolve(arms, a):
    r = arms.get(a)
    if r and r.get("same_as"):
        return arms.get(r["same_as"]), True
    return r, False


def verdict(o, x, same):
    if same:
        return "T", 0.0, 0.0
    if o is None or x is None or "fail" in o:
        return "?", None, None
    if "fail" in x or x.get("rc") not in (0, None) and o.get("rc") == 0:
        return "L", None, None
    dq = (x["quad"] or 0) - (o["quad"] or 0)
    db = 20 * math.log10(o["mean_vis"] / x["mean_vis"]) if o.get("mean_vis") and x.get("mean_vis") else 0.0
    opened = o.get("out") and x.get("out") and o["out"]["boundary_edges"] == 0 and x["out"]["boundary_edges"] > 0
    if dq < -0.01 or db < -1.0 or opened:
        return "L", dq, db
    if dq > 0.01 or db > 0.5:
        return "W", dq, db
    return "T", dq, db


def f(x, n=3):
    return "-" if x is None else (f"{x:.{n}f}" if isinstance(x, float) else str(x))


def guarded(path, s, m, side, b, arm, g):
    from pathlib import Path
    try:
        c = json.load(open(Path(path).parent / s / m / side / f"b{b}" / arm / "quad" / "quad_report.json"))["report"]["close"]
        return c["size_rule"]["quad_edge"] < g * c["cell"]
    except Exception:
        return False


def main():
    rows = latest(sys.argv[1])
    g = float(sys.argv[sys.argv.index("--guard") + 1]) if "--guard" in sys.argv else None
    mh = int(sys.argv[sys.argv.index("--min-handles") + 1]) if "--min-handles" in sys.argv else 0
    arm = sys.argv[2]
    sets = sys.argv[sys.argv.index("--sets") + 1].split(",") if "--sets" in sys.argv else None
    detail = "--detail" in sys.argv
    tally = defaultdict(lambda: [0, 0, 0, 0])
    worst = {}
    if detail:
        print(f"| set | model | side | budget | old q / irr / vis / s | {arm} q / irr / vis / s | handles in -> out ({arm}) | genus out old / {arm} | verdict dq / dB |")
        print("|---|---|---|---|---|---|---|---|---|")
    for (s, m, side, b), r in sorted(rows.items()):
        if sets and s not in sets:
            continue
        o = r["arms"].get("old")
        x, same = resolve(r["arms"], arm)
        if g and arm.startswith("k") and not same and guarded(sys.argv[1], s, m, side, b, arm, g):
            x, same = o, True
        if mh and arm.startswith("k") and not same and o and (o.get("handles_in") or 0) < mh:
            x, same = o, True
        v, dq, db = verdict(o, x, same)
        k = {"W": 0, "T": 1, "L": 2, "?": 3}[v]
        tally[(s, b)][k] += 1
        tally[(s, "all")][k] += 1
        if db is not None and (s not in worst or db < worst[s][0]):
            worst[s] = (db, m, side, b)
        if detail and o:
            sr = (x or {}).get("size_rule") or {}
            hin = o.get("handles_in")
            hout = sr.get("handles_out", hin) if arm.startswith("k") else ((x or {}).get("chi_out_close") if not same else hin)
            go = (o.get("out") or {}).get("genus_sum")
            gx = ((x or {}).get("out") or {}).get("genus_sum")
            print(f"| {s} | {m} | {side} | {b} | {f(o.get('quad'),2)} / {f(o.get('irr'),2)} / {f(o.get('mean_vis'),6)} / {f(o.get('seconds'),0)} | "
                  + ("= old" if same else f"{f(x.get('quad'),2)} / {f(x.get('irr'),2)} / {f(x.get('mean_vis'),6)} / {f(x.get('seconds'),0)}")
                  + f" | {hin} -> {hout if arm.startswith('k') else ('chi ' + str(hout))} | {go} / {gx if not same else go} | {v} {f(dq,3)} / {f(db,2)} |")
    print(f"\n{arm} vs old: W / T / L (? = old failed)")
    for key in sorted(tally, key=str):
        w, t, l, q = tally[key]
        print(f"  {key[0]} budget {key[1]}: {w} W / {t} T / {l} L" + (f" / {q} ?" if q else ""))
    for s, (db, m, side, b) in worst.items():
        print(f"  {s} worst dB: {db:.2f} ({m} {side} {b})")


if __name__ == "__main__":
    main()
