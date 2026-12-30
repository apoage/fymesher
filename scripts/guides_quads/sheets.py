#!/usr/bin/env python3
"""FYM-G1q contact sheet: per cell the LOD0 quads as a wireframe (front faces only, orthographic, looking at the
guides' centroid from outside) with the guide curves in colour and the on-curve edges (loops.py) in red. numpy + Pillow,
no Blender. Usage: sheets.py <out.jpg> <label>=<quads.obj>:<guides.json> [...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import loops as LP

TILE = 420
COLS = [(0, 140, 255), (0, 180, 90), (230, 140, 0), (160, 60, 220), (0, 170, 170), (200, 0, 120)]


def tile(obj: Path, guides: Path, label: str) -> Image.Image:
    V, F = LP.read_obj(obj)
    m = LP.Mesh(V, F)
    G = LP.read_guide_loops(guides)
    pts = np.vstack([g["points"] for g in G])
    c0 = V.mean(0)
    gc = pts.mean(0)
    d = gc - c0
    d = d / (np.linalg.norm(d) + 1e-12) if np.linalg.norm(d) > 1e-9 else np.array([0, 0, 1.0])
    up = np.array([0, 1.0, 0]) if abs(d[1]) < 0.9 else np.array([1.0, 0, 0])
    x = np.cross(up, d)
    x /= np.linalg.norm(x)
    y = np.cross(d, x)
    # frame the guides (+ margin)
    P2 = np.stack([(V - gc) @ x, (V - gc) @ y], 1)
    G2 = np.stack([(pts - gc) @ x, (pts - gc) @ y], 1)
    r = max(np.abs(G2).max() * 1.6, 1e-9)
    s = (TILE - 20) / (2 * r)
    to = lambda p: (TILE / 2 + p[0] * s, TILE / 2 - p[1] * s)  # noqa: E731
    img = Image.new("RGB", (TILE, TILE + 40), "white")
    dr = ImageDraw.Draw(img)
    depth = (V - gc) @ d
    on_all = set()
    for g in G:
        h = m.h
        C = LP.resample(g["points"], True, h / 8)
        dv, _, _ = LP.closest_on_polyline(m.V, C, True)
        for (a, b) in m.ef:
            if dv[a] <= 0.2 * h and dv[b] <= 0.2 * h:
                on_all.add((a, b))
    for f in m.F:
        p = V[f]
        nrm = np.cross(p[1] - p[0], p[2] - p[0])
        if np.dot(nrm, d) <= 0 or depth[f].mean() < -0.5 * r:
            continue
        q = [to(P2[i]) for i in f]
        for k in range(len(f)):
            a, b = f[k], f[(k + 1) % len(f)]
            col = (220, 0, 0) if (min(a, b), max(a, b)) in on_all else ((0, 0, 0) if len(f) == 4 else (150, 150, 150))
            dr.line([q[k], q[(k + 1) % len(f)]], fill=col, width=2 if col[0] == 220 else 1)
    for i, g in enumerate(G):
        gp = np.stack([(g["points"] - gc) @ x, (g["points"] - gc) @ y], 1)
        dr.line([to(p) for p in np.vstack([gp, gp[:1]])], fill=COLS[i % len(COLS)], width=1)
    dr.text((6, TILE + 4), label, fill=(0, 0, 0))
    dr.text((6, TILE + 20), "black quad edge / grey non-quad / red on-curve edge / colour guide", fill=(90, 90, 90))
    return img


def main() -> int:
    out = Path(sys.argv[1])
    cells = []
    for a in sys.argv[2:8]:
        lab, rest = a.split("=", 1)
        o, g = rest.split(":", 1)
        cells.append(tile(Path(o), Path(g), lab))
    cols = 3
    rows = (len(cells) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * TILE, rows * (TILE + 40)), "white")
    for i, c in enumerate(cells):
        sheet.paste(c, ((i % cols) * TILE, (i // cols) * (TILE + 40)))
    sheet.save(out, quality=85)
    print(out, out.stat().st_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
