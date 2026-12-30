#!/usr/bin/env python3
"""FYM-FS6 contact sheet for one `run.py --split parts` run on an owner-scene variant (FS5's software rasteriser).

    python fs6_sheets.py <variant dir> <run dir> <out.jpg> [--mid 1500] [--budgets 300,1500,6000]

row 1: input coloured by TRUE part (FS5 labels) | input coloured by the FOUND term that owns each face (grey =
       residual, cooked by voxel) with each term's readable math | wire of the joined object at the middle budget
row 2: the level ladder (every budget), shaded with wire, with its scores from fs6_score.json when present
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from scene_common import PARTS, read_obj, triangulate  # noqa: E402
from sheets import PART_RGB, TILE, TXT, font, render, tile  # noqa: E402

TERM_RGB = [(220, 90, 70), (240, 170, 60), (90, 160, 230), (110, 200, 120), (200, 130, 210), (70, 190, 190),
            (170, 120, 80), (150, 150, 220)]
GREY = (175, 175, 175)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("vdir", type=Path)
    ap.add_argument("run", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--mid", type=int, default=1500)
    ap.add_argument("--budgets", default="300,1500,6000")
    a = ap.parse_args(argv)
    f1, f2 = font(15), font(11)
    Vi, Fi = read_obj(a.vdir / "input.obj")
    Ti = triangulate(Fi)
    lab = np.load(a.vdir / "labels.npz")["labels"].astype(int)
    lo, hi = Vi.min(0), Vi.max(0)
    frame = ((lo + hi) / 2, float(np.max(hi - lo)) / 2 * 1.05)
    prog = json.loads((a.run / "program.json").read_text())
    terms = (prog.get("scene") or {}).get("terms", [])
    sc = json.loads((a.run / "fs6_score.json").read_text()) if (a.run / "fs6_score.json").is_file() else {}
    Fl = [list(t) for t in Ti]
    t_true = tile(render(Vi, Fl, np.array([PART_RGB[PARTS[k]] for k in lab]), frame), "input by TRUE part",
                  ["colours: " + ", ".join(PARTS)], f1, f2)
    d = np.load(a.run / "scene_parts.npz")
    _, j = cKDTree(d["centroids"]).query(Vi[Ti].mean(1))
    own = d["owner"][j].astype(int)
    rgb = np.array([TERM_RGB[o % len(TERM_RGB)] if o >= 0 else GREY for o in own])
    lines = [f"{t['id']}: {t['math'][:66]}" for t in terms]
    parts = sc.get("parts") or {}
    if parts:
        lines.insert(0, f"found {parts.get('n_found')}/5: {', '.join(parts.get('found', []))}; grey = residual")
    t_found = tile(render(Vi, Fl, rgb, frame), "found parts (term colours) + math", lines, f1, f2)
    ladder = []
    t_wire = None
    for b in [int(x) for x in a.budgets.split(",")]:
        m = a.run / f"level_{b}.obj"
        if not m.is_file():
            continue
        V, F = read_obj(m)
        lv = (sc.get("levels") or {}).get(str(b), {})
        bench = lv.get("bench") or {}
        q = sum(1 for f in F if len(f) == 4)
        info = [f"tris {lv.get('tris_out')} comps {lv.get('components')} watertight {lv.get('watertight')}",
                f"quads {q} of {len(F)} polygons; T-junctions {lv.get('t_junctions')}",
                f"sil IoU {bench.get('sil_iou_mean', float('nan')):.3f}  mean_vis/diag {bench.get('mean_vis_rel')}"]
        img = render(V, F, np.full((len(F), 3), 215), frame, wire=True)
        ladder.append(tile(img, f"level {b}", info, f1, f2))
        if b == a.mid:
            t_wire = tile(img, f"wire at {b} (ONE object)", info, f1, f2)
    row1 = [t_true, t_found] + ([t_wire] if t_wire else [])
    cols = max(len(row1), len(ladder))
    sheet = Image.new("RGB", (cols * TILE, 2 * (TILE + TXT)), (255, 255, 255))
    for i, t in enumerate(row1):
        sheet.paste(t, (i * TILE, 0))
    for i, t in enumerate(ladder):
        sheet.paste(t, (i * TILE, TILE + TXT))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(a.out, quality=85)
    print(a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
