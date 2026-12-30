#!/usr/bin/env python3
"""FYM-FS10: rows.jsonl (measure.py) -> markdown tables. Usage: summarize.py RUNS_DIR > table.md"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def f(x, nd=4):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.{nd}g}" if abs(x) < 1e-2 else f"{x:.{nd}f}".rstrip("0").rstrip(".")
    return str(x)


def main() -> int:
    runs = Path(sys.argv[1])
    rows = [json.loads(l) for l in (runs / "rows.jsonl").read_text().splitlines() if l.strip()]
    print("## Descriptions (one row per model)\n")
    print("| model | group | declined | patches by type | analytic share | curves by type | open creases | corners | describe s |")
    print("|---|---|---|---|---|---|---|---|---|")
    seen = set()
    for r in rows:
        if r["model"] in seen:
            continue
        seen.add(r["model"])
        lv = json.loads((runs / r["model"] / "levels.json").read_text())
        dec = "; ".join(lv.get("decline_reasons", [])) or "no"
        print(f"| {r['model']} | {r['group']} | {dec} | {r['patches_by_type']} | {r['analytic_share']} | "
              f"{r['curves_by_type']} | {r['open_creases']} | {r['corners']} | {r['describe_s']} |")
    print("\n## Levels: ours vs quad (greedy) vs quad (flow) vs decimate at our triangle count\n")
    print("tri = triangles (a quad counts 2); hit = triangles <= budget; wt = closed (0 boundary, 0 non-manifold, "
          "consistent); q = quad share (2 x quads / tri); iou = bench-score sil_iou_mean; mv = mean_vis; "
          "eoc = edges on the detected feature curves (G1q counter, length-weighted share)\n")
    print("| model | budget | arm | tri | hit | wt | q | iou | mv | eoc |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        for arm in ("ours", "quad", "quad_flow", "decimate"):
            a = r.get(arm)
            if a is None:
                continue
            if "error" in a:
                print(f"| {r['model']} | {r['level']} | {arm} | error: {str(a['error'])[:60]} | | | | | | |")
                continue
            hit = a.get("budget_hit", a.get("triangles", 0) <= r["level"])
            print(f"| {r['model']} | {r['level']} | {arm} | {a['triangles']} | {int(bool(hit))} | {a['closed']} | "
                  f"{f(a['quad_share'], 3)} | {f(a.get('sil_iou_mean'))} | {f(a.get('mean_vis'), 3)} | "
                  f"{f(a.get('edges_on_curves'), 3)} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
