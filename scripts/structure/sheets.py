#!/usr/bin/env python3
"""FYM-FS1b contact sheets: input | found program (terms coloured, readable math) | function-arm wire | other-arm wire.

Software rasteriser (orthographic 3/4 view, z-buffer, Lambert), the approach of scripts/uv/compare/sheets.py; no
Blender. Wire = edges of camera-facing triangles whose midpoint passes the z-buffer test.

usage: sheets.py --input in.obj --program program.json --arm level.obj --other other.obj --out sheet.jpg
                 [--title T] [--other-label L] [--arm-label L]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

TILE = 420
TEXT_H = 120
PALETTE = [(0.90, 0.35, 0.30), (0.30, 0.65, 0.90), (0.40, 0.80, 0.40), (0.95, 0.75, 0.25), (0.70, 0.45, 0.90),
           (0.30, 0.85, 0.80), (0.95, 0.50, 0.70), (0.60, 0.60, 0.60)]


def _font(sz: int):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/TTF/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(p, sz)
        except OSError:
            pass
    return ImageFont.load_default()


class View:
    """One camera for every panel of a sheet (fitted to the input's bounds)."""

    def __init__(self, V: np.ndarray):
        self.c = V.mean(0)
        # isometric-like camera from (1, -1.3, 0.9) (+z up; a +y-up input is seen from its side, still readable)
        fwd = -np.array([1.0, -1.3, 0.9])
        fwd /= np.linalg.norm(fwd)
        up = np.array([0.0, 0.0, 1.0])
        right = np.cross(fwd, up)
        right /= np.linalg.norm(right)
        up2 = np.cross(right, fwd)
        self.R = np.vstack([right, up2, -fwd])
        P = (V - self.c) @ self.R.T
        self.lo = P[:, :2].min(0)
        ext = max(float(np.ptp(P[:, :2], 0).max()), 1e-12)
        self.s = (TILE - 20) / ext
        self.off = (TILE - np.ptp(P[:, :2], 0) * self.s) / 2

    def project(self, V: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        P = (V - self.c) @ self.R.T
        sx = (P[:, 0] - self.lo[0]) * self.s + self.off[0]
        sy = TILE - ((P[:, 1] - self.lo[1]) * self.s + self.off[1])
        return sx, sy, P[:, 2]


def render(view: View, V: np.ndarray, F: np.ndarray, face_col: np.ndarray, wire: bool = False) -> Image.Image:
    sx, sy, z = view.project(V)
    zb = np.full((TILE, TILE), -np.inf)
    img = np.zeros((TILE, TILE, 3))
    img[:] = (0.10, 0.11, 0.13)
    P = np.column_stack([sx, -sy, z])
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
    light = np.array([0.35, 0.5, 0.8])
    light /= np.linalg.norm(light)
    shade = 0.35 + 0.65 * np.abs(n @ light)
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
        ins = (b0 >= -1e-9) & (b1 >= -1e-9) & (b2 >= -1e-9)
        if not ins.any():
            continue
        zz = b0 * z[i0] + b1 * z[i1] + b2 * z[i2]
        sub = zb[y0:y1 + 1, x0:x1 + 1]
        win = ins & (zz > sub)
        if not win.any():
            continue
        sub[win] = zz[win]
        img[y0:y1 + 1, x0:x1 + 1][win] = np.asarray(face_col[f]) * shade[f]
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    if wire:
        d = ImageDraw.Draw(im)
        E = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
        E = np.unique(E, axis=0)
        for a, b in E:
            mx, my = 0.5 * (sx[a] + sx[b]), 0.5 * (sy[a] + sy[b])
            ix, iy = int(mx), int(my)
            if not (0 <= ix < TILE and 0 <= iy < TILE):
                continue
            mz = 0.5 * (z[a] + z[b])
            ok = any(mz >= zb[min(max(iy + dy, 0), TILE - 1), min(max(ix + dx, 0), TILE - 1)] - 0.01 * abs(zb[iy, ix] if np.isfinite(zb[iy, ix]) else 1)
                     for dx in (-1, 0, 1) for dy in (-1, 0, 1))
            if ok:
                d.line([(sx[a], sy[a]), (sx[b], sy[b])], fill=(15, 15, 15), width=1)
    return im


def load(p: Path) -> tuple[np.ndarray, np.ndarray]:
    from fym_io import load_any_mesh
    return load_any_mesh(p, weld=True)


def program_mesh(doc: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """The accepted terms drawn at a fine level, each in its own colour (+ their math lines)."""
    import terms as T
    fam = T.families()
    Vs, Fs, cols, lines, off = [], [], [], [], 0
    k = 0
    for t in doc.get("terms", []):
        if not t.get("region_accepted"):
            continue
        params = t["params"]
        if t["family"] == "csg_program":
            params = {**params, "terms": params["csg_terms"]}
        try:
            em = fam[t["family"]].emit(params, T.Level("sheet", 2000, 0.5 * float(doc.get("h") or 0.002)))
        except Exception as e:  # csg_program needs manifold3d
            lines.append(f"[{k}] {t['math']} (not drawn: {type(e).__name__})")
            k += 1
            continue
        Vs.append(em.V)
        Fs.append(np.asarray(em.F) + off)
        off += len(em.V)
        cols.append(np.tile(PALETTE[k % len(PALETTE)], (len(em.F), 1)))
        lines.append(f"[{k}] {t['math']}")
        k += 1
    if not Vs:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros((0, 3)), lines
    return np.vstack(Vs), np.vstack(Fs), np.vstack(cols), lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--program", required=True, type=Path)
    ap.add_argument("--arm", required=True, type=Path)
    ap.add_argument("--other", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--title", default="")
    ap.add_argument("--arm-label", default="function arm")
    ap.add_argument("--other-label", default="other arm")
    a = ap.parse_args(argv)
    Vi, Fi = load(a.input)
    view = View(Vi)
    doc = json.loads(a.program.read_text())
    grey = np.tile((0.75, 0.75, 0.75), (len(Fi), 1))
    panels = [render(view, Vi, Fi, grey)]
    Vp, Fp, cp, lines = program_mesh(doc)
    panels.append(render(view, Vp, Fp, cp) if len(Fp) else Image.new("RGB", (TILE, TILE), (26, 28, 33)))
    Va, Fa = load(a.arm)
    panels.append(render(view, Va, Fa, np.tile((0.55, 0.75, 0.95), (len(Fa), 1)), wire=True))
    Vo, Fo = load(a.other)
    panels.append(render(view, Vo, Fo, np.tile((0.85, 0.80, 0.65), (len(Fo), 1)), wire=True))
    W = TILE * 4
    im = Image.new("RGB", (W, TILE + TEXT_H + 30), (20, 21, 25))
    d = ImageDraw.Draw(im)
    f1, f2 = _font(16), _font(12)
    d.text((8, 6), a.title, fill=(235, 235, 235), font=f1)
    labels = [f"input ({len(Fi)} tris)", "found program (terms coloured)", f"{a.arm_label} ({len(Fa)} tris)",
              f"{a.other_label} ({len(Fo)} tris)"]
    for i, (p, lab) in enumerate(zip(panels, labels)):
        im.paste(p, (i * TILE, 30))
        d.text((i * TILE + 6, 34), lab, fill=(230, 230, 230), font=f2)
    y = TILE + 34
    for ln in lines[:7]:
        d.text((8, y), ln[:190], fill=(220, 220, 200), font=f2)
        y += 15
    if len(lines) > 7:
        d.text((8, y), f"... {len(lines) - 7} more terms", fill=(200, 200, 200), font=f2)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    im.save(a.out, quality=88)
    print(a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
