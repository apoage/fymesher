#!/usr/bin/env python3
"""FYM-FS5: tables (markdown) from the arm dirs and oracle.json of every variant.

    python report.py <out root> [--variants v1,v2,v3] > tables.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sheets import rows_of  # noqa: E402

ORDER = ("fs1_terms", "fs1_spike", "template", "template_headcrop", "decimate", "quad", "voxel", "route_default",
         "route_low_poly", "bl_decimate", "bl_quadriflow", "bl_quadriflow_on_voxel", "bl_voxel_quads")


def f(x, n=4):
    return "-" if x is None else (f"{x:.{n}g}" if isinstance(x, float) else str(x))


def arm_note(r: dict) -> str:
    if r.get("decision") is not None:
        d = r["decision"]
        return ("FOUND " if d.get("found") else "declined ") + f"expl={d.get('explained_visible_share')}"
    if r.get("template"):
        t = r["template"]
        s = t.get("status")
        if t.get("accepted"):
            loops = t.get("loops") or {}
            s += f" {t.get('template_id')} {t.get('emitted_lod')} loops={len(loops)}"
        else:
            s += " " + "; ".join(t.get("top", [{}])[0].get("why", [])[:1])
        return s
    if r.get("route"):
        w = r["route"].get("winner")
        w = w.get("arm") if isinstance(w, dict) else w
        return f"{r['route'].get('status')} winner {str(w).replace('recipe:recipes/', '')}"
    if r.get("blender"):
        return "ok" if r["blender"].get("ok") else str(r["blender"].get("error"))[:40]
    return ""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--variants", default="v1,v2,v3")
    a = ap.parse_args(argv)
    for v in a.variants.split(","):
        res = a.root / "results" / v
        rows = rows_of(res)
        arms = {}
        for j in sorted(res.glob("*/arm.json")):
            r = json.loads(j.read_text())
            arms[(r["arm"], r.get("budget"))] = r
        print(f"\n### {v}: arm x budget (scored against the input; soup tris = output triangles nearest the true soup)\n")
        print("| arm | budget | tris | quad share | comps | watertight | T-junc | double-wall faces | irregular | "
              "mean_vis/diag | sil IoU mean | soup tris | note |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for arm in ORDER:
            for b in (300, 1500, 6000):
                key = (arm, b)
                rec = arms.get(key) or arms.get((arm, None)) or {}
                if key in rows:
                    _, sc, _r = rows[key]
                    sc = sc or {}
                    bn = sc.get("bench") or {}
                    print(f"| {arm} | {b} | {sc.get('tris')} | {f(sc.get('quad_share'))} | {sc.get('components')} | "
                          f"{sc.get('watertight')} | {sc.get('t_junctions')} | "
                          f"{(sc.get('double_walls') or {}).get('faces')} | {f(sc.get('irregular_share'))} | "
                          f"{f(bn.get('mean_vis_rel'))} | {f(bn.get('sil_iou_mean'))} | "
                          f"{(sc.get('tris_nearest_part') or {}).get('soup')} | {arm_note(rec)} |")
                elif rec:
                    print(f"| {arm} | {b} | no mesh (rc {rec.get('rc')}) | | | | | | | | | | {arm_note(rec)} |")
        fs3 = [arms[k] for k in arms if k[0].startswith("fs3_")]
        if fs3:
            print(f"\n{v} FS3 families on the whole input (budget independent): " + "; ".join(
                f"{r['arm']}: accepted {r.get('accepted_terms')}, explained {f(r.get('explained_area'))}" for r in fs3))
        oj = res / "oracle.json"
        if oj.is_file():
            o = json.loads(oj.read_text())
            print(f"\n### {v}: ORACLE split, parameter recovery (best term per true part)\n")
            print("| part | engine | accepted | loss | math | errors |")
            print("|---|---|---|---|---|---|")
            for p, row in o.items():
                for eng in ("fs1", "fs3_deformed"):
                    r = row.get(eng)
                    if not r:
                        continue
                    e = {k: x for k, x in (r.get("errors") or {}).items()}
                    print(f"| {p} | {eng} | {r.get('accepted')} | {f(r.get('loss_h', r.get('loss')))} | "
                          f"{str(r.get('math'))[:90]} | {json.dumps(e)} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
