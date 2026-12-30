#!/usr/bin/env python3
"""FYM-FS2: results.json (tools/bench.py) -> markdown tables: per-object metric table + Pillar 6 acceptance lines.

    python3 scripts/structure_uv/tools/summarize.py OUTDIR/results.json > OUTDIR/TABLE.md
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict


def f(v, nd=3):
    if v is None or v == "":
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def main() -> int:
    rows = json.load(open(sys.argv[1]))
    by = defaultdict(dict)
    for r in rows:
        by[(r["set"], r["name"])][r["arm"]] = r
    print("| set/object | terms (stacked groups) | expl. visible | arm | islands | seam rel | seam/Smart | L2 | Linf | prim. dist max | pack | straight | flips | overlap | recall | precision |")
    print("|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for (s, n), arms in by.items():
        for arm in ("ours_uv0", "ours_uv1", "blender_smart", "blender_cube", "blender_cylinder", "ERROR"):
            r = arms.get(arm)
            if r is None:
                continue
            if arm == "ERROR":
                print(f"| {s}/{n} | ERROR {r.get('error')} |")
                continue
            print(f"| {s}/{n} | {r['terms']} ({r['groups_multi']}) | {f(r['explained_visible'], 2)} | {arm} | {r['islands']} | {f(r['seam_len_rel'], 2)} | "
                  f"{f(r.get('seam_vs_smart'), 2)} | {f(r['stretch_L2'])} | {f(r['stretch_Linf'], 2)} | {f(r.get('dist_prim_max'), 4)} | {f(r['packing'], 2)} | "
                  f"{f(r['straight_share'], 2)} | {r['flips']} | {f(r['overlap_share'], 4)} | {f(r.get('reuse_recall'), 2)} | {f(r.get('reuse_precision'), 2)} |")
    # acceptance (synthetic = sets A and B)
    print()
    for s in sorted({k[0] for k in by}):
        o = [a["ours_uv0"] for (ss, _), a in by.items() if ss == s and "ours_uv0" in a]
        sm = {n: a.get("blender_smart") for (ss, n), a in by.items() if ss == s}
        rec = [r["reuse_recall"] for r in o if r.get("reuse_recall") is not None]
        prec = [r["reuse_precision"] for r in o if r.get("reuse_precision") is not None]
        dist = [r["dist_prim_max"] for r in o if r.get("dist_prim_max") is not None]
        seam_ok = [r["name"] for r in o if r.get("seam_vs_smart") is not None and r["seam_vs_smart"] <= 1.0]
        seam_bad = [f"{r['name']} {r['seam_vs_smart']:.2f}" for r in o if r.get("seam_vs_smart") is not None and r["seam_vs_smart"] > 1.0]
        u1 = [a["ours_uv1"] for (ss, _), a in by.items() if ss == s and "ours_uv1" in a]
        print(f"**set {s}** ({len(o)} objects): reuse recall on objects with program instances: "
              f"{len(rec)} objects, min {f(min(rec) if rec else None, 3)}, area-weighted mean n/a; precision min {f(min(prec) if prec else None, 3)}; "
              f"distortion on primitive faces: max over objects {f(max(dist) if dist else None, 6)} (min {f(min(dist) if dist else None, 6)}); "
              f"seam <= Smart UV: {len(seam_ok)}/{len(seam_ok) + len(seam_bad)} (over: {', '.join(seam_bad) or 'none'}); "
              f"flips UV0 total {sum(r['flips'] for r in o)}, UV1 total {sum(r['flips'] for r in u1)}; undeclared overlap UV0 max {f(max(r['overlap_share'] for r in o), 4)}, "
              f"UV1 max {f(max(r['overlap_share'] for r in u1), 4)}; packing UV0 median {f(sorted(r['packing'] for r in o)[len(o) // 2], 2)}, "
              f"UV1 median {f(sorted(r['packing'] for r in u1)[len(u1) // 2], 2)}, Smart median "
              f"{f(sorted(x['packing'] for x in sm.values() if x)[len([x for x in sm.values() if x]) // 2], 2) if any(sm.values()) else '-'}.")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
