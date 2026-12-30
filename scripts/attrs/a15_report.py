#!/usr/bin/env python3
"""FYM-A15: tables from a15_bench.py rows (stall table of the baseline arm, W / T / L of every other arm vs it).

Usage: a15_report.py ROWS.jsonl [--base main] [--csv OUT.csv]

W / T / L per cell vs the base arm, pre-registered in the hand-back (tie band 0.3 dB):
W = faces <= 0.98 x base faces and dPSNR >= -1.0, or faces within 2 % and dPSNR > +0.3; T = faces within 2 % and
|dPSNR| <= 0.3; L = anything else, and any cell with UV flips > 0, opened seams above the base's (CLI count or the
independent counter's boundary edges) or watertight in -> out worse than the base's.
Held-out half = the last 3 models by sorted name.
"""
import csv
import json
import sys
from collections import defaultdict


def verdict(r, b):
    if r.get("uv_flips_out", 0) > 0 or r.get("opened_seams", 0) > b.get("opened_seams", 0):
        return "L"
    ro, bo = r.get("chk_out") or {}, b.get("chk_out") or {}
    if ro.get("boundary", 0) > bo.get("boundary", 0) or (bo.get("watertight") and not ro.get("watertight")):
        return "L"
    d = (r["tex_psnr"] or 0) - (b["tex_psnr"] or 0)
    same = abs(r["faces"] - b["faces"]) <= 0.02 * b["faces"]
    if r["faces"] <= 0.98 * b["faces"] and d >= -1.0:
        return "W"
    if same and d > 0.3:
        return "W"
    if same and abs(d) <= 0.3:
        return "T"
    return "L"


def main():
    rows = [json.loads(l) for l in open(sys.argv[1])]
    base = sys.argv[sys.argv.index("--base") + 1] if "--base" in sys.argv else "main"
    models = sorted({r["model"] for r in rows})
    held = set(models[len(models) - len(models) // 2:])
    cell = {(r["model"], r["pct"], r["arm"]): r for r in rows if r.get("rc") == 0 and "faces" in r}
    print("## stall table (base arm, budgets missed)")
    print("| model | pct | target | faces | stop | cause | charts in | seam e in | layout floor | lock floor | corner / seam / bnd / nm / interior verts at stop | refused flip / stretch | live edges: core-legal / locked / link |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for m in models:
        for pct in sorted({k[1] for k in cell if k[0] == m}, reverse=True):
            r = cell.get((m, pct, base))
            if not r or r.get("budget_reached"):
                continue
            k = r.get("keep_uv_floor") or {}
            c = k.get("at_stop", {})
            se = r.get("stall_edges") or {}
            print(f"| {m} | {pct:g} | {r['target']} | {r['faces']} | {r.get('stopped')} | {k.get('cause')} | {k.get('charts')} | {r.get('seam_edges_in')} | "
                  f"{k.get('layout_floor_faces')} | {k.get('lock_floor_faces')} | {c.get('chart_corner')} / {c.get('seam_vertex')} / {c.get('boundary')} / "
                  f"{c.get('nonmanifold')} / {c.get('interior')} | {r.get('refused_uv_flip')} / {r.get('refused_uv_stretch')} | "
                  f"{r.get('stall_edges_core_legal')} / {se.get('locked')} / {se.get('link_condition')} |")
    arms = sorted({k[2] for k in cell} - {base})
    out = []
    print("\n## per cell (faces / PSNR dB / seam PSNR / verdict vs base)")
    print("| model | pct | target | " + " | ".join([base] + arms) + " |")
    print("|---|---|---|" + "---|" * (1 + len(arms)))
    tally = defaultdict(lambda: defaultdict(int))
    worst = defaultdict(float)
    for m in models:
        for pct in sorted({k[1] for k in cell if k[0] == m}, reverse=True):
            b = cell.get((m, pct, base))
            if not b:
                continue
            parts = [f"{b['faces']} / {b['tex_psnr']:.2f} / {b['seam_psnr']:.2f}"]
            for a in arms:
                r = cell.get((m, pct, a))
                if not r:
                    parts.append("-")
                    continue
                v = verdict(r, b)
                half = "held" if m in held else "study"
                tally[(a, half)][v] += 1
                if m in held:
                    worst[a] = min(worst[a], r["tex_psnr"] - b["tex_psnr"])
                parts.append(f"{r['faces']} / {r['tex_psnr']:.2f} / {r['seam_psnr']:.2f} / **{v}**")
                out.append(dict(model=m, pct=pct, arm=a, half=half, target=r["target"], faces=r["faces"], base_faces=b["faces"],
                                psnr=r["tex_psnr"], base_psnr=b["tex_psnr"], seam_psnr=r["seam_psnr"], uv_flips=r.get("uv_flips_out"),
                                opened_seams=r.get("opened_seams"), boundary_out=(r.get("chk_out") or {}).get("boundary"),
                                sec=r["sec"], base_sec=b["sec"], verdict=v))
            print(f"| {m} | {pct:g} | {b['target']} | " + " | ".join(parts) + " |")
    print("\n## W / T / L vs base")
    print("| arm | study W/T/L | held-out W/T/L | worst held-out dPSNR | budgets reached (all 24) |")
    print("|---|---|---|---|---|")
    for a in arms:
        s, h = tally[(a, "study")], tally[(a, "held")]
        reached = sum(1 for k, r in cell.items() if k[2] == a and r.get("budget_reached"))
        print(f"| {a} | {s['W']}/{s['T']}/{s['L']} | {h['W']}/{h['T']}/{h['L']} | {worst[a]:+.2f} | {reached} |")
    reached = sum(1 for k, r in cell.items() if k[2] == base and r.get("budget_reached"))
    print(f"| {base} (base) | - | - | - | {reached} |")
    if "--csv" in sys.argv and out:
        with open(sys.argv[sys.argv.index("--csv") + 1], "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)


if __name__ == "__main__":
    main()
