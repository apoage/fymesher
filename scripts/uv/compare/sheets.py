#!/usr/bin/env python3
"""FYM-X1b layout sheets: per mesh one JPEG (< 600 KB) with, per arm, the UV layout (islands coloured, island borders =
seams drawn dark, flipped triangles red, overlapping triangles magenta) above a small 3D view with a checker texture
(island colour x checker, software rasteriser: orthographic, z-buffer, Lambert; no Blender needed).

Usage: sheets.py <out-dir> [--meshes a,b]   (reads inputs/, uv/, rows.json, ranking.json; writes sheets/<mesh>.jpg)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uv_metrics import overlap_faces, signed_uv_area, uv_islands  # noqa: E402

TILE = 300
TEXT_H = 64
CHECK = 16  # checker squares per UV unit


def font(sz):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/TTF/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(p, sz)
        except OSError:
            pass
    return ImageFont.load_default()


def palette(n, seed=7):
    rng = np.random.default_rng(seed)
    h = rng.permutation(n) / max(n, 1)
    s = 0.45 + 0.35 * rng.random(n)
    v = 0.75 + 0.2 * rng.random(n)
    i = np.floor(h * 6).astype(int) % 6
    f = h * 6 - np.floor(h * 6)
    p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    rgb = np.select([i[:, None] == k for k in range(6)],
                    [np.c_[v, t, p], np.c_[q, v, p], np.c_[p, v, t], np.c_[p, q, v], np.c_[t, p, v], np.c_[v, p, q]])
    return rgb


def uv_tile(F, UV, lab, cols, flip, ov, cont_h):
    img = Image.new("RGB", (TILE, TILE), (24, 26, 30))
    d = ImageDraw.Draw(img)
    pts = UV.reshape(-1, 2)
    lo = pts.min(0)
    side = max(float(np.ptp(pts, 0).max()), 1e-12)
    m = 8
    sc = (TILE - 2 * m) / side

    def xy(p):
        return (m + (p[0] - lo[0]) * sc, TILE - m - (p[1] - lo[1]) * sc)
    d.rectangle([m, m, TILE - m, TILE - m], outline=(70, 74, 82))
    for f in range(len(F)):
        c = (230, 30, 30) if flip[f] else tuple(int(255 * x) for x in cols[lab[f]])
        d.polygon([xy(p) for p in UV[f]], fill=c)
    for f in np.flatnonzero(ov):
        d.polygon([xy(p) for p in UV[f]], outline=(255, 0, 255))
    for h in np.flatnonzero(~cont_h):
        f, k = divmod(int(h), 3)
        d.line([xy(UV[f, k]), xy(UV[f, (k + 1) % 3])], fill=(15, 15, 15), width=1)
    return img


def view3d(V, F, UV, lab, cols):
    c = V.mean(0)
    X = V - c
    # 3/4 view of a Y-up model: azimuth 35 deg, elevation 25 deg
    az, el = math.radians(35), math.radians(25)
    Ry = np.array([[math.cos(az), 0, math.sin(az)], [0, 1, 0], [-math.sin(az), 0, math.cos(az)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(el), -math.sin(el)], [0, math.sin(el), math.cos(el)]])
    P = X @ (Rx @ Ry).T
    ext = max(float(np.ptp(P[:, :2], 0).max()), 1e-12)
    s = (TILE - 16) / ext
    sx = (P[:, 0] - P[:, 0].min()) * s + (TILE - np.ptp(P[:, 0]) * s) / 2
    sy = TILE - ((P[:, 1] - P[:, 1].min()) * s + (TILE - np.ptp(P[:, 1]) * s) / 2)
    z = P[:, 2]
    zb = np.full((TILE, TILE), -np.inf)
    img = np.zeros((TILE, TILE, 3))
    img[:] = (0.09, 0.10, 0.12)
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
    light = np.array([0.35, 0.5, 0.8])
    light /= np.linalg.norm(light)
    shade = 0.3 + 0.7 * np.abs(n @ light)
    for f in range(len(F)):
        i0, i1, i2 = F[f]
        x = np.array([sx[i0], sx[i1], sx[i2]])
        y = np.array([sy[i0], sy[i1], sy[i2]])
        x0, x1 = max(int(math.floor(x.min())), 0), min(int(math.ceil(x.max())), TILE - 1)
        y0, y1 = max(int(math.floor(y.min())), 0), min(int(math.ceil(y.max())), TILE - 1)
        if x1 < x0 or y1 < y0:
            continue
        den = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
        if abs(den) < 1e-12:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        b0 = ((y[1] - y[2]) * (gx - x[2]) + (x[2] - x[1]) * (gy - y[2])) / den
        b1 = ((y[2] - y[0]) * (gx - x[2]) + (x[0] - x[2]) * (gy - y[2])) / den
        b2 = 1 - b0 - b1
        ins = (b0 >= 0) & (b1 >= 0) & (b2 >= 0)
        if not ins.any():
            continue
        zz = b0 * z[i0] + b1 * z[i1] + b2 * z[i2]
        sub = zb[y0:y1 + 1, x0:x1 + 1]
        win = ins & (zz > sub)
        if not win.any():
            continue
        u = b0 * UV[f, 0, 0] + b1 * UV[f, 1, 0] + b2 * UV[f, 2, 0]
        v = b0 * UV[f, 0, 1] + b1 * UV[f, 1, 1] + b2 * UV[f, 2, 1]
        chk = ((np.floor(u * CHECK) + np.floor(v * CHECK)) % 2)[..., None]
        col = np.asarray(cols[lab[f]])[None, None, :] * (0.55 + 0.45 * chk) * shade[f]
        sub[win] = zz[win]
        img[y0:y1 + 1, x0:x1 + 1][win] = col[win]
    return Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))


def sheet(out: Path, mesh: str, arms: list[str], rows: dict, scores: dict) -> Path:
    m = trimesh.load(out / "inputs" / f"{mesh}.glb", force="mesh", process=False)
    V, F = np.asarray(m.vertices, float), np.asarray(m.faces, np.int64)
    ncol = 5
    nrow = math.ceil(len(arms) / ncol)
    cell_h = 2 * TILE + TEXT_H
    W, H = ncol * TILE + (ncol + 1) * 6, 34 + nrow * (cell_h + 6)
    canvas = Image.new("RGB", (W, H), (14, 15, 18))
    d = ImageDraw.Draw(canvas)
    d.text((8, 8), f"{mesh}  ({len(F)} tris)  FYM-X1b unwrapper compare: UV layout (top) / checker 3D view (bottom)",
           fill=(235, 235, 235), font=font(16))
    for i, arm in enumerate(arms):
        r = rows.get(arm, {})
        x = 6 + (i % ncol) * (TILE + 6)
        y = 34 + (i // ncol) * (cell_h + 6)
        p = out / "uv" / f"{mesh}__{arm}.npz"
        if p.exists():
            UV = np.load(p)["uv"]
            isl = uv_islands(F, UV)
            lab = isl["label"]
            cols = palette(isl["n"])
            flip = signed_uv_area(UV) < 0
            ov = overlap_faces(UV)
            canvas.paste(uv_tile(F, UV, lab, cols, flip, ov, isl["cont_h"]), (x, y))
            canvas.paste(view3d(V, F, UV, lab, cols), (x, y + TILE))
        q = r.get("qualified")
        tag = "OK" if q else "DISQUALIFIED"
        f1 = font(13)
        d.text((x + 2, y + 2 * TILE + 3), f"{arm}  [{tag}]  score {scores.get(arm, float('nan')):.1f}",
               fill=(120, 230, 120) if q else (240, 90, 90), font=f1)
        if r.get("valid"):
            s1 = (f"islands {r['islands']}  single {r['single_tri_islands']}  L2 {r['stretch_l2']:.3f}  "
                  f"pack {r['packing']:.2f}")
            st = r.get("straight_share")
            s2 = (f"flip {r['flipped']}  overlap {r['overlap_faces']}  straight "
                  f"{'-' if st is None else f'{st:.2f}'}  seam {r['seam_ratio']:.2f}")
        else:
            s1, s2 = (r.get("error") or "no result")[:48], ""
        d.text((x + 2, y + 2 * TILE + 22), s1, fill=(210, 210, 210), font=f1)
        d.text((x + 2, y + 2 * TILE + 40), s2, fill=(210, 210, 210), font=f1)
    dst = out / "sheets" / f"{mesh}.jpg"
    dst.parent.mkdir(parents=True, exist_ok=True)
    for qual in (88, 80, 70, 60, 50):  # bounded: keep the file under 600 KB
        canvas.save(dst, quality=qual, optimize=True)
        if dst.stat().st_size < 600_000:
            break
    return dst


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--meshes", default="")
    a = ap.parse_args()
    out = Path(a.out)
    rows = json.loads((out / "rows.json").read_text())
    rk = json.loads((out / "ranking.json").read_text())
    by: dict[str, dict] = {}
    for r in rows:
        by.setdefault(r["mesh"], {})[r["arm"]] = r
    meshes = a.meshes.split(",") if a.meshes else rk["meshes"]
    for mesh in meshes:
        arms = sorted(by[mesh], key=lambda x: rk["per_mesh"][mesh][x])
        p = sheet(out, mesh, arms, by[mesh], rk["per_mesh"][mesh])
        print(p, p.stat().st_size, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
