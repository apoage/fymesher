#!/usr/bin/env python3
"""FYM-FS10: build the Blender manifest for the owner's view and run blend_scene.py through the Blender lease.

    python3 make_view.py --row NAME=INPUT_MESH:RUN_DIR[:QUAD_DIR] [--row ...] --out FILE.blend [--render PNG]
            [--blender-cmd 'orch-res run blender -- timeout -s KILL 900 prlimit --as=10000000000 blender']

Per row (one model): input | found patches coloured by type with the curves as curve objects | ours at each level |
`fymesher quad` at each level (QUAD_DIR = a `fymesher quad` output dir: quad_report.json + lod<k>_quads_v01.obj);
labels carry the numbers of measure.py's rows.jsonl (--rows), else levels.json."""
from __future__ import annotations

import argparse
import colorsys
import json
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fym_io import load_any_mesh  # noqa: E402
from terms import patches as PT  # noqa: E402

HERE = Path(__file__).resolve().parent
HUE = {"plane": 0.58, "cylinder": 0.33, "cone": 0.15, "sphere": 0.07, "torus": 0.80, "extrusion": 0.95, "free": None}


def patch_colors(desc: dict) -> list[list[float]]:
    out = []
    for p in desc["patches"]:
        h = HUE[p["type"]]
        if h is None:
            out.append([0.55, 0.55, 0.55])
            continue
        k = (p["id"] * 0.618) % 1.0
        out.append(list(colorsys.hsv_to_rgb(h, 0.35 + 0.5 * k, 0.65 + 0.35 * (1 - k))))
    return out


def curve_polys(desc: dict) -> list[list[list[float]]]:
    C = np.asarray(desc["corners"], float)
    polys = []
    for c in desc["curves"]:
        n = 64 if c["geom"]["type"] != "line" else 2
        t = np.linspace(0, 1, n + 1) if not c["closed"] else np.r_[np.arange(n) / n, 0.0]
        polys.append(PT.curve_point(c, t, C).tolist())
    return polys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--row", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--render")
    ap.add_argument("--levels", default="300,1500,6000")
    ap.add_argument("--rows", default=None, help="measure.py rows.jsonl (numbers for the labels)")
    ap.add_argument("--tilt", type=float, default=35.0, help="camera tilt from straight down (degrees)")
    ap.add_argument("--below", action="store_true", help="camera under the models (looking up)")
    ap.add_argument("--blender-cmd", default="orch-res run blender -- timeout -s KILL 900 prlimit --as=10000000000 blender")
    a = ap.parse_args()
    levels = a.levels.split(",")
    objs = []
    y = 0.0
    cam = None
    ref = None
    tmp = Path(a.out).with_suffix(".parts")
    tmp.mkdir(parents=True, exist_ok=True)
    for row in a.row:
        name, rest = row.split("=", 1)
        parts = rest.split(":")
        inp, run = parts[0], Path(parts[1])
        qdir = Path(parts[2]) if len(parts) > 2 else None
        V, F = load_any_mesh(inp)
        lo, hi = V.min(0), V.max(0)
        size = float((hi - lo).max())
        ref = ref if ref is not None else size  # every row is scaled to the first row's size
        k = ref / size
        lo = lo * k
        step = 1.35 * ref
        desc = json.loads((run / "description.json").read_text())
        lv = json.loads((run / "levels.json").read_text())
        col = patch_colors(desc)
        fp = desc["face_patch"]
        inp_obj = tmp / f"{name}_input.obj"
        PT.write_obj(inp_obj, V, F.tolist())
        x = 0.0
        ls = 0.06 * ref

        def loc():
            return [x - float(lo[0]), y - float(lo[1]), -float(lo[2])]
        objs.append({"name": f"{name}_input", "obj": str(inp_obj), "loc": loc(), "scale": k, "label": f"{name}: input {len(F)} tris",
                     "label_size": ls, "label_offset": [lo[0], lo[1] - 0.15 * ref, lo[2]]})
        x += step
        s = desc["summary"]
        objs.append({"name": f"{name}_patches", "obj": str(inp_obj), "loc": loc(), "scale": k,
                     "face_colors": [col[i] for i in fp], "curves": curve_polys(desc), "curve_radius": 0.004 * size,
                     "label": (f"patches {sum(s['patches_by_type'].values())} "
                               + " ".join(f"{k[:3]}{v}" for k, v in s['patches_by_type'].items() if v)
                               + f"\ncurves {len(desc['curves'])} | analytic {s['analytic_share']:.2f}"),
                     "label_size": ls, "label_offset": [lo[0], lo[1] - 0.15 * ref, lo[2]]})
        x += step
        rows = {r["level"]: r for r in lv["levels"]}
        meas = {}
        if a.rows and Path(a.rows).exists():
            for line in Path(a.rows).read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    if r["model"] == name:
                        meas[str(r["level"])] = r

        def num(arm, b):
            m = meas.get(b, {}).get(arm) or {}
            if "triangles" not in m:
                return ""
            return (f"{m['triangles']} tris, quads {m['quad_share']:.2f}, closed {m['closed']}\n"
                    f"iou {m.get('sil_iou_mean', 0):.3f}, on curves {m.get('edges_on_curves', 0):.2f}")
        for b in levels:
            f = run / f"level_{b}.obj"
            if f.exists():
                pf = run / f"level_{b}.patch.json"
                fc = [col[i] for i in json.loads(pf.read_text())] if pf.exists() else None
                r = rows.get(b, {})
                lab = num("ours", b) or (f"{r.get('triangles')} tris, quads {r.get('quad_share')}, closed "
                                         f"{(r.get('watertight') or {}).get('closed')}")
                objs.append({"name": f"{name}_ours_{b}", "obj": str(f), "loc": loc(), "scale": k, "face_colors": fc,
                             "wire": 0.0025 * size, "label": f"ours {b}: {lab}",
                             "label_size": ls, "label_offset": [lo[0], lo[1] - 0.15 * ref, lo[2]]})
            x += step
        if qdir is not None and (qdir / "quad_report.json").exists():
            qb = [str(b) for b in json.loads((qdir / "quad_report.json").read_text())["budgets"]]
            for b in levels:
                f = qdir / f"lod{qb.index(b)}_quads_v01.obj" if b in qb else None
                if f is not None and f.exists():
                    objs.append({"name": f"{name}_quad_{b}", "obj": str(f), "loc": loc(), "scale": k, "wire": 0.0025 * size,
                                 "face_colors": None, "label": f"quad {b}: {num('quad', b)}",
                                 "label_size": ls, "label_offset": [lo[0], lo[1] - 0.15 * ref, lo[2]]})
                x += step
        if cam is None:
            cam = (x, ref)
        y -= 1.6 * ref
    width = cam[0]
    import math
    th = math.radians(a.tilt)
    D = 20 * cam[1]
    top, bottom = cam[1], y + 1.6 * cam[1] - 0.3 * cam[1]
    yc = (top + bottom) / 2
    zs = -1.0 if a.below else 1.0
    man = {"objects": objs, "cam_loc": [width / 2, yc - D * math.sin(th), zs * D * math.cos(th)],
           "cam_rot": [th if not a.below else math.pi - th, 0, 0],
           "ortho": max(width, (top - bottom) * 1.1 * 2400 / max(600, int(2400 * (top - bottom) * 1.1 / width))) * 1.02,
           "res": [2400, max(600, int(2400 * (top - bottom) * 1.1 / width))]}
    mf = tmp / "manifest.json"
    mf.write_text(json.dumps(man))
    cmd = shlex.split(a.blender_cmd) + ["-b", "--factory-startup", "-P", str(HERE / "blend_scene.py"), "--",
                                        str(mf), str(Path(a.out).resolve())] + ([str(Path(a.render).resolve())] if a.render else [])
    r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-1500:])
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
