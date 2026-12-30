#!/usr/bin/env python3
"""FYM-R5: signal separation table from r5_signals.py output (markdown on stdout).

Positive = a generated model that consolidation changes (more than one component, open or non-manifold edges:
`components > 1 or boundary_edges > 0 or nonmanifold_edges > 0`, i.e. NOT already one closed manifold shell);
negative = every non-generated model; generated models that already are one closed manifold shell are listed apart
(consolidation is a no-op there: firing would cost seconds, not quality). Per signal: the single cut that separates
the TUNE half best (most correct, ties -> the cut nearest the middle of the gap), and what that cut does on both halves.
"""
from __future__ import annotations

import json
import sys

SIGNALS = ("components", "components_fully_hidden", "largest_component_area_share", "touching_unwelded",
           "boundary_edge_share", "nonmanifold_edges", "handles_per_area", "hidden_area_share", "double_wall_area_share")


def label(v: dict) -> str:
    if v["class"] != "generated":
        return "neg"
    needs = v["components"] > 1 or (v.get("boundary_edge_share") or 0) > 0 or v["nonmanifold_edges"] > 0
    return "pos" if needs else "noop"


def main(path: str) -> int:
    d = {k: v for k, v in json.load(open(path)).items() if "error" not in v}
    for v in d.values():
        v["touching_unwelded"] = v["components"] - v["components_welded"]
    print("| signal | best tune cut | tune pos hit | tune neg hit | held-out pos hit | held-out neg hit | no-op gen hit | n/a |")
    print("|---|---|---|---|---|---|---|---|")
    for s in SIGNALS:
        tune = [(v[s], label(v)) for v in d.values() if v["split"] == "tune" and v.get(s) is not None
                and label(v) != "noop"]
        vals = sorted({x for x, _ in tune})
        best = None
        for lo, hi in zip(vals, vals[1:]):
            cut = (lo + hi) / 2
            ok = sum((x >= cut) == (lab == "pos") for x, lab in tune)
            if best is None or ok > best[0]:
                best = (ok, cut)
        if best is None:
            print(f"| {s} | - | | | | | | |")
            continue
        cut = best[1]

        def hits(split, lab):
            rows = [v for v in d.values() if v["split"] == split and label(v) == lab and v.get(s) is not None]
            return f"{sum(v[s] >= cut for v in rows)}/{len(rows)}"
        na = sum(v.get(s) is None for v in d.values())
        noop = [v for v in d.values() if label(v) == "noop" and v.get(s) is not None]
        print(f"| {s} | >= {cut:.4g} | {hits('tune', 'pos')} | {hits('tune', 'neg')} | {hits('held_out', 'pos')} | "
              f"{hits('held_out', 'neg')} | {sum(v[s] >= cut for v in noop)}/{len(noop)} | {na} |")
    rule = {sp: {lab: f"{sum(v['fired'] for v in d.values() if v['split'] == sp and label(v) == lab)}/"
                      f"{sum(1 for v in d.values() if v['split'] == sp and label(v) == lab)}"
                 for lab in ("pos", "neg", "noop")} for sp in ("tune", "held_out")}
    print(f"| **router rule (route.CONSOLIDATE_RULES)** | 2 rules | {rule['tune']['pos']} | {rule['tune']['neg']} | "
          f"{rule['held_out']['pos']} | {rule['held_out']['neg']} | "
          f"{int(rule['tune']['noop'][0]) + int(rule['held_out']['noop'][0])}/5 | 0 |")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
