#!/usr/bin/env python3
"""FYM-GM2 controlled synthetics: which input change makes the quad arm worse after consolidation.

Usage: synth.py <out_dir>   (needs numpy, trimesh, scikit-image; writes OBJ files, geometry only)

(a) genus:  ha_k<k>_closed.obj  a unit sphere smooth-unioned with tori (big handles; genus from the Euler number),
            hs_k<k>_closed.obj  the same with small tori (hole ~0.65 quad edges at 5,000 triangles),
            h?_k<k>_open.obj    the same with one small cap removed near the south pole (open boundary, same handles).
(b) thin:   hb_sheet.obj        an open 1 x 1 sheet (grid);
            hb_slab_t<r>.obj    a closed slab 1 x 1 x t with t = r x h, h = the quad edge of a 5,000-triangle budget on
                                the slab (sqrt(area / 2500)), r in 4, 2, 1, 0.5, 0.25.
(c) seam:   hc_two.obj          two interpenetrating spheres (r 1 and 0.8, centres 1.2 apart) as two closed components
            (the union is made by the CLI's skin.outer, see run_synth.sh).
Deterministic (no random numbers).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import trimesh
from skimage.measure import marching_cubes


def write_obj(path: Path, v: np.ndarray, f: np.ndarray) -> None:
    lines = [f"v {p[0]:.9f} {p[1]:.9f} {p[2]:.9f}" for p in v]
    lines += ["f %d %d %d" % tuple(t + 1) for t in f]
    path.write_text("\n".join(lines) + "\n")


def fib_points(k: int) -> np.ndarray:
    i = np.arange(k) + 0.5
    phi = np.arccos(1 - 2 * i / max(k, 1))
    th = math.pi * (1 + 5 ** 0.5) * i
    p = np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)
    return p[p[:, 2] > -0.6]  # keep the south cap free for the hole of the open twin


def smin(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1 - h) + a * h - k * h * (1 - h)


def handles(k: int, cell: float = 0.02, R: float = 0.16, r: float = 0.045, blend: float = 0.02):
    g = (np.arange(-1.35, 1.35 + cell, cell) + 0.00123).astype(np.float32)  # shifted: no grid node on the zero set
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    P = np.stack([X, Y, Z], -1)
    del X, Y, Z
    d = np.linalg.norm(P, axis=-1) - 1.0
    for c in fib_points(k)[:k]:
        n = c / np.linalg.norm(c)
        t = np.cross(n, [0.0, 0.0, 1.0] if abs(n[2]) < 0.9 else [1.0, 0.0, 0.0])
        t /= np.linalg.norm(t)
        b = np.cross(n, t)
        q = P - c * 1.0  # torus centre on the sphere surface, axis = t (ring in the n-b plane: half outside)
        x, y, z = q @ n, q @ b, q @ t
        dt = np.sqrt((np.sqrt(x * x + y * y) - R) ** 2 + z * z) - r
        d = smin(d, dt, blend)
    v, f, _, _ = marching_cubes(d, 0.0, spacing=(cell, cell, cell), allow_degenerate=False)
    v = v + g[0]
    f = f[:, ::-1].copy()  # outward normals
    m = trimesh.Trimesh(v, f, process=True)
    return m


def sheet(n: int = 100):
    s = np.linspace(0, 1, n + 1)
    X, Y = np.meshgrid(s, s, indexing="ij")
    v = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], 1)
    idx = np.arange((n + 1) ** 2).reshape(n + 1, n + 1)
    a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    f = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    return v, f


def slab(t: float, n: int = 100):
    """Closed box 1 x 1 x t: top + bottom grids (n x n) and rim strips with m rows (spacing ~ 1/n)."""
    m = max(1, int(round(t * n)))
    s = np.linspace(0, 1, n + 1)
    ring = [(x, 0.0) for x in s[:-1]] + [(1.0, y) for y in s[:-1]] + [(x, 1.0) for x in s[::-1][:-1]] + [(0.0, y) for y in s[::-1][:-1]]
    ring = np.array(ring)  # 4n points, CCW seen from +z
    V, F = [], []
    # rim: (m + 1) rows of the ring
    L = len(ring)
    for j in range(m + 1):
        z = t * j / m
        V += [(x, y, z) for x, y in ring]
    for j in range(m):
        for i in range(L):
            a, b = j * L + i, j * L + (i + 1) % L
            c, d = b + L, a + L
            F += [(a, b, c), (a, c, d)]
    rim_bot = {(round(x, 9), round(y, 9)): j for j, (x, y) in enumerate(ring)}
    rim_top = {k: v + m * L for k, v in rim_bot.items()}
    for top, rim in ((False, rim_bot), (True, rim_top)):
        z = t if top else 0.0
        ids = np.empty((n + 1, n + 1), int)
        for i, x in enumerate(s):
            for j, y in enumerate(s):
                key = (round(x, 9), round(y, 9))
                if key in rim:
                    ids[i, j] = rim[key]
                else:
                    ids[i, j] = len(V)
                    V.append((x, y, z))
        for i in range(n):
            for j in range(n):
                a, b, c, d = ids[i, j], ids[i + 1, j], ids[i + 1, j + 1], ids[i, j + 1]
                if top:
                    F += [(a, b, c), (a, c, d)]
                else:
                    F += [(a, c, b), (a, d, c)]
    return np.array(V), np.array(F)


def main() -> int:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    # ha: big handles (hole 2 (R - r) = 0.23 ~ 3 quad edges at 5,000 triangles); hs: small handles (hole 0.046 ~ 0.65 quad
    # edges, tube 0.044 thick), the size of the tunnels the consolidation leaves (see the hand-back's close tries)
    cases = [("ha", k, {}) for k in (0, 4, 12, 24)] + [("hs", k, dict(cell=0.01, R=0.045, r=0.022, blend=0.008)) for k in (12, 24)]
    for tag, k, kw in cases:
        m = handles(k, **kw)
        write_obj(out / f"{tag}_k{k}_closed.obj", m.vertices, m.faces)
        c = m.triangles_center
        keep = ~((c[:, 2] < -0.97))  # small cap at the south pole (no handle there)
        mo = trimesh.Trimesh(m.vertices, m.faces[keep], process=True)
        mo.remove_unreferenced_vertices()
        write_obj(out / f"{tag}_k{k}_open.obj", mo.vertices, mo.faces)
        print(f"{tag}_k{k}: faces {len(m.faces)} euler {m.euler_number} open-twin faces {len(mo.faces)}")
    v, f = sheet()
    write_obj(out / "hb_sheet.obj", v, f)
    h = math.sqrt(2.0 / 2500.0)
    for r in (4, 2, 1, 0.5, 0.25):
        v, f = slab(r * h)
        tm = trimesh.Trimesh(v, f, process=True)
        assert tm.is_watertight, r
        write_obj(out / f"hb_slab_t{r}.obj", tm.vertices, tm.faces)
        print(f"hb_slab_t{r}: t {r * h:.4f} faces {len(tm.faces)} watertight {tm.is_watertight} volume {tm.volume:.5f}")
    a = trimesh.creation.icosphere(subdivisions=5, radius=1.0)
    b = trimesh.creation.icosphere(subdivisions=5, radius=0.8)
    b.vertices += [1.2, 0.0, 0.0]
    nv = len(a.vertices)
    write_obj(out / "hc_two.obj", np.concatenate([a.vertices, b.vertices]), np.concatenate([a.faces, b.faces + nv]))
    print("hc_two: faces", len(a.faces) + len(b.faces))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
