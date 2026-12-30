#!/usr/bin/env python3
"""FYM-B2 measurement: for each textured model, decimate to 10 % of the faces (fymesher decimate), bake with
bake.py (Smart UV fallback, the decimator output has no UVs), render 4 unlit views of high vs low+baked in
Blender (settings of scripts/spikes/uv/blender_uv_worker.py), report coverage / ray-miss / PSNR / seconds and write
one before/after JPEG sheet per model.

    python3 scripts/bake/measure_bake.py --cli <fymesher> --work <dir> --sheets <dir> [--size 1024] [--ratio 0.1] \
        NAME=PATH [NAME=PATH ...]
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "spikes" / "uv"))
import bake  # noqa: E402
from render_sheets import compose_model_sheet  # noqa: E402


def sh(cmd, timeout=900):
    return subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=timeout)


def psnr_views(ref_dir: Path, cand_dir: Path):
    vals = []
    for i in range(4):
        a = np.asarray(Image.open(ref_dir / f"v{i}.png").convert("RGBA"), dtype=np.float64)
        b = np.asarray(Image.open(cand_dir / f"v{i}.png").convert("RGBA"), dtype=np.float64)
        fg = (a[:, :, 3] > 200) & (b[:, :, 3] > 200)  # same foreground rule as rebake_eval.compute_8view_psnr
        if fg.sum() < 16:
            fg = (a[:, :, 3] > 10) | (b[:, :, 3] > 10)
        d = a[fg, :3] - b[fg, :3]
        mse = float(np.mean(d * d))
        vals.append(60.0 if mse < 1e-6 else 10.0 * math.log10(255.0 * 255.0 / mse))
    return round(float(np.mean(vals)), 2), round(float(np.min(vals)), 2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--sheets", required=True)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--ratio", type=float, default=0.1)
    ap.add_argument("models", nargs="+", help="NAME=PATH")
    a = ap.parse_args()
    work, sheets = Path(a.work), Path(a.sheets)
    work.mkdir(parents=True, exist_ok=True)
    sheets.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in a.models:
        name, path = spec.split("=", 1)
        d = work / name
        d.mkdir(parents=True, exist_ok=True)
        info = json.loads(sh([a.cli, "info", path]).stdout)
        faces = int(info["quality"]["faces"])
        target = max(4, round(faces * a.ratio))
        low = d / "low.glb"
        p = sh([a.cli, "decimate", path, "-o", str(low), "--target-faces", str(target)])
        if p.returncode != 0 or not low.is_file():
            print(f"{name}: decimate failed: {p.stderr[-300:]}")
            return 1
        out = d / "bake"
        rc = bake.main(["--high", path, "--low", str(low), "--out", str(out), "--size", str(a.size),
                        "--unwrap", "smart"])
        if rc != 0:
            print(f"{name}: bake failed rc={rc}")
            return 1
        rep = json.loads((out / "bake_report.json").read_text())
        job = {"high": path, "low": str(out / "low_baked.glb"), "out_high": str(d / "views_high"),
               "out_low": str(d / "views_low"), "res": 384}
        (d / "render_job.json").write_text(json.dumps(job))
        cp = sh(["orch-res", "run", "blender", "--", "timeout", "-s", "KILL", "900", "blender", "-b",
                 "--factory-startup", "-P", str(HERE / "_blender_render.py"), "--", str(d / "render_job.json")])
        if cp.returncode != 0:
            print(f"{name}: render failed: {(cp.stdout + cp.stderr)[-400:]}")
            return 1
        pm, pw = psnr_views(d / "views_high", d / "views_low")
        bc = rep["maps"]["basecolor"]
        row = {"model": name, "high_faces": rep["high_faces"], "low_faces": rep["low_faces"], "size": a.size,
               "coverage_pct": bc["coverage_pct"], "ray_miss_pct": bc["ray_miss_pct"],
               "psnr_mean_db": pm, "psnr_worst_db": pw, "bake_seconds": rep["seconds"],
               "cage_extrusion": rep["cage"]["extrusion"], "blender": rep["blender_version"]}
        rows.append(row)
        print(json.dumps(row))
        t = lambda p: Image.open(p).convert("RGBA")  # noqa: E731
        compose_model_sheet(
            sheets / f"{name}.jpg", name,
            [f"FYM-B2 bake: {name}  high {row['high_faces']} -> low {row['low_faces']} tris, {a.size}px maps",
             f"coverage {row['coverage_pct']}%  ray-miss {row['ray_miss_pct']}%  PSNR(4 views, unlit base colour) "
             f"mean {pm} dB / worst {pw} dB  bake {row['bake_seconds']} s"],
            [("HIGH (source)", "view 0", t(d / "views_high" / "v0.png")),
             ("LOW + baked base colour", "view 0", t(d / "views_low" / "v0.png")),
             ("HIGH", "view 1", t(d / "views_high" / "v1.png")),
             ("LOW + baked", "view 1", t(d / "views_low" / "v1.png"))],
            [("baked base colour", f"{a.size}px", Image.open(out / "basecolor.png")),
             ("baked tangent normal", "not in the PSNR (unlit)", Image.open(out / "normal.png")),
             ("baked AO", "not in the PSNR", Image.open(out / "ao.png")),
             ("HIGH", "view 2", t(d / "views_high" / "v2.png")),
             ("LOW + baked", "view 2", t(d / "views_low" / "v2.png"))],
            tile_sz=300)
    (work / "measure_rows.json").write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
