#!/usr/bin/env python3
"""FYM-X1b: apply the ranking rule (fixed in the hand-back before any result was seen) to rows.json.

Rule: per mesh, an arm with flips > 0, overlaps > 0 or no UV is disqualified and takes the worst rank on every
metric. Qualified arms are ranked (1 = best, ties share the mean rank) on 8 metrics; weight 2: islands,
single-triangle islands, stretch L2, straight-boundary share (higher better); weight 1: angle distortion mean, seam
ratio, packing (higher better), texel-density spread. Mesh score = weighted rank sum; overall = mean over meshes;
winner = best arm qualified on >= 15 of 16 meshes; tie -> fewer total seconds.

Usage: rank.py <out-dir>   (reads rows.json, writes ranking.json + table.md)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

METRICS = [  # (key, weight, higher_is_better)
    ("islands", 2, False), ("single_tri_islands", 2, False), ("stretch_l2", 2, False), ("straight_share", 2, True),
    ("angle_dist_mean", 1, False), ("seam_ratio", 1, False), ("packing", 1, True), ("td_spread", 1, False),
]
MIN_QUALIFIED = 15


def _rank(vals: list[float]) -> list[float]:
    """Mean ranks, 1 = smallest."""
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    r = [0.0] * len(vals)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return r


def score(rows: list[dict]) -> dict:
    meshes = sorted({r["mesh"] for r in rows})
    arms = sorted({r["arm"] for r in rows})
    by = {(r["mesh"], r["arm"]): r for r in rows}
    per_mesh = {}
    for m in meshes:
        present = [a for a in arms if (m, a) in by]
        q = [a for a in present if by[(m, a)].get("qualified")]
        worst = float(len(present))
        sc = {a: 0.0 for a in present}
        for key, w, hib in METRICS:
            if q:
                vals = []
                for a in q:
                    v = by[(m, a)].get(key)
                    v = (-math.inf if hib else math.inf) if v is None or (isinstance(v, float) and math.isnan(v)) else v
                    vals.append(-v if hib else v)
                for a, rk in zip(q, _rank(vals)):
                    sc[a] += w * rk
            for a in present:
                if a not in q:
                    sc[a] += w * worst
        per_mesh[m] = sc
    overall = {}
    for a in arms:
        s = [per_mesh[m][a] for m in meshes if a in per_mesh[m]]
        nq = sum(1 for m in meshes if by.get((m, a), {}).get("qualified"))
        sec = sum(by[(m, a)].get("seconds", 0.0) or 0.0 for m in meshes if (m, a) in by)
        overall[a] = {"mean_score": float(np.mean(s)), "qualified_meshes": nq, "meshes": len(s), "seconds": sec}
    order = sorted(arms, key=lambda a: (overall[a]["mean_score"], overall[a]["seconds"]))
    eligible = [a for a in order if overall[a]["qualified_meshes"] >= MIN_QUALIFIED]
    return {"meshes": meshes, "arms": order, "per_mesh": per_mesh, "overall": overall,
            "winner": eligible[0] if eligible else None, "eligible_order": eligible}


def _f(v, nd=3):
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "y" if v else "N"
    if isinstance(v, float):
        return "inf" if math.isinf(v) else f"{v:.{nd}f}"
    return str(v)


def table(rows: list[dict], res: dict) -> str:
    by = {(r["mesh"], r["arm"]): r for r in rows}
    cols = ["islands", "single_tri_islands", "seam_ratio", "stretch_l2", "stretch_linf", "angle_dist_mean",
            "packing", "td_spread", "flipped", "overlap_faces", "straight_share", "axis_share", "big_island_share",
            "sym_congruent_share", "seconds"]
    out = ["## Overall (ranking rule of the hand-back; lower score = better)", "",
           "| arm | mean score | qualified meshes | total s |", "|---|---|---|---|"]
    for a in res["arms"]:
        o = res["overall"][a]
        out.append(f"| {a} | {o['mean_score']:.2f} | {o['qualified_meshes']}/{o['meshes']} | {o['seconds']:.1f} |")
    out += ["", f"Winner: **{res['winner']}**", ""]
    # per-arm medians over meshes
    out += ["## Per-arm medians over the 16 meshes (qualified or not)", "",
            "| arm | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for a in res["arms"]:
        vals = []
        for c in cols:
            xs = [by[(m, a)].get(c) for m in res["meshes"] if (m, a) in by]
            xs = [x for x in xs if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)]
            vals.append(_f(float(np.median(xs))) if xs else "-")
        out.append(f"| {a} | " + " | ".join(vals) + " |")
    out += ["", "## Per mesh", ""]
    for m in res["meshes"]:
        out += [f"### {m}", "", "| arm | q | score | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 3)]
        for a in sorted(res["per_mesh"][m], key=lambda a: res["per_mesh"][m][a]):
            r = by[(m, a)]
            if not r.get("valid", False):
                out.append(f"| {a} | N | {res['per_mesh'][m][a]:.1f} | error: {r.get('error', 'invalid')[:80]} |")
                continue
            out.append(f"| {a} | {_f(r.get('qualified'))} | {res['per_mesh'][m][a]:.1f} | "
                       + " | ".join(_f(r.get(c)) for c in cols) + " |")
        out.append("")
    return "\n".join(out)


def main() -> int:
    out = Path(sys.argv[1])
    rows = json.loads((out / "rows.json").read_text())
    res = score(rows)
    (out / "ranking.json").write_text(json.dumps(res, indent=1))
    (out / "table.md").write_text(table(rows, res))
    for a in res["arms"]:
        o = res["overall"][a]
        print(f"{a:26s} score {o['mean_score']:.2f} qualified {o['qualified_meshes']}/{o['meshes']} s {o['seconds']:.1f}")
    print("winner", res["winner"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
