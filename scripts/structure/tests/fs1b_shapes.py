"""Independent ground-truth shapes for the FS1b tests: built from analytic formulas or SDFs + surface nets, never with
the term families' own emit (review GLM-R12 point 4: recovering a family's own emission is circular)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

_S = Path(__file__).resolve().parents[2] / "spikes" / "structure"
if str(_S) not in sys.path:
    sys.path.insert(0, str(_S))


def revolve_mesh(prof_rz, n=128):
    """Closed solid of revolution about +z from an (r, z) polyline (r > 0 at both ends: flat caps)."""
    ph = np.arange(n) * 2 * math.pi / n
    V = [[r * math.cos(p), r * math.sin(p), z] for r, z in prof_rz for p in ph]
    F = []
    m = len(prof_rz)
    for k in range(m - 1):
        for i in range(n):
            j = (i + 1) % n
            a, b, c, d = k * n + i, k * n + j, (k + 1) * n + j, (k + 1) * n + i
            F += [[a, b, c], [a, c, d]]
    c0, c1 = len(V), len(V) + 1
    V += [[0, 0, prof_rz[0][1]], [0, 0, prof_rz[-1][1]]]
    for i in range(n):
        j = (i + 1) % n
        F += [[c0, j, i], [c1, (m - 1) * n + i, (m - 1) * n + j]]
    return np.asarray(V, float), np.asarray(F, np.int64)


def barrel(n=128, m=80):
    z = np.linspace(-0.6, 0.6, m)
    r = 0.33 + 0.12 * np.cos(z / 0.6 * math.pi / 2)
    return revolve_mesh(list(zip(r, z)), n)


def grid_prism(poly2, z0, z1, step):
    """Closed prism with a uniformly subdivided side and caps from a 2-D grid clipped to the polygon (surface nets of
    the exact extrusion SDF): a meshed CAD-like prism, independent of any term code."""
    import gen_testset as G
    P = np.asarray(poly2, float)
    lo = min(P.min(), z0) - 0.1
    hi = max(P.max(), z1) + 0.1
    n = int(math.ceil((hi - lo) / step)) + 1
    return sdf_mesh(lambda Q: G.sd_extrude(G.sd_poly2(Q[..., 0], Q[..., 1], P), Q[..., 2] - 0.5 * (z0 + z1),
                                           0.5 * (z1 - z0)), n=n, lo=lo, hi=hi)


def sdf_mesh(sdf, n=81, lo=-1.1, hi=1.1):
    from common import surface_nets
    x = np.linspace(lo, hi, n)
    G = np.stack(np.meshgrid(x, x, x, indexing="ij"), -1)
    V, F = surface_nets(sdf(G).astype(np.float64), np.array([lo] * 3), (hi - lo) / (n - 1))
    return np.asarray(V, float), np.asarray(F, np.int64)


def union(name, n=81):
    import gen_testset as G
    cases = {
        "box_boss": lambda P: np.minimum(G.sd_box(P, np.array([0, 0, -0.2]), np.array([0.8, 0.6, 0.3])),
                                         G.sd_cyl_z(P, 0.2, 0, 0.3, -0.2, 0.6)),
        "two_boxes": lambda P: np.minimum(G.sd_box(P, np.array([0, 0, -0.3]), np.array([0.8, 0.6, 0.3])),
                                          G.sd_box(P, np.array([0.15, 0.05, 0.2]), np.array([0.4, 0.3, 0.4]))),
        "tpipe": lambda P: np.minimum(G.sd_cyl_z(P, 0, 0, 0.25, -0.8, 0.8), G.sd_cyl_x(P, 0, 0.3, 0.2, -0.8, 0.8)),
    }
    return sdf_mesh(cases[name], n=n)


def boundary_edges(F) -> int:
    F = np.asarray(F, np.int64)
    E = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, cnt = np.unique(E, axis=0, return_counts=True)
    return int((cnt == 1).sum())


def bent_tube(R=0.7, r=0.12, angle=math.pi / 2, n=48, m=96):
    """A tube of radius r along a circular arc (radius R, `angle`), flat caps: built by hand (FS3 horn ground truth)."""
    t = np.linspace(0.0, angle, m)
    ph = np.arange(n) * 2 * math.pi / n
    C = np.stack([R * np.cos(t), R * np.sin(t), np.zeros_like(t)], 1)
    N1 = np.stack([np.cos(t), np.sin(t), np.zeros_like(t)], 1)
    N2 = np.tile([0.0, 0.0, 1.0], (m, 1))
    V = (C[:, None] + r * (np.cos(ph)[None, :, None] * N1[:, None] + np.sin(ph)[None, :, None] * N2[:, None])).reshape(-1, 3)
    F = []
    for i in range(m - 1):
        for j in range(n):
            a, b, c, d = i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j
            F += [[a, b, c], [a, c, d]]
    c0, c1 = len(V), len(V) + 1
    V = np.vstack([V, C[0], C[-1]])
    for j in range(n):
        F.append([c0, (j + 1) % n, j])
        F.append([c1, (m - 1) * n + j, (m - 1) * n + (j + 1) % n])
    F = np.asarray(F, np.int64)
    if _signed_volume(V, F) < 0:
        F = F[:, ::-1]
    return V, F


def twisted_box(half=(0.5, 0.25, 0.9), twist=1.2, n=81):
    """A box twisted about z by `twist` radians over its height: SDF + surface nets (FS3 deformed ground truth)."""
    a, b, h = half

    def sdf(G):
        x, y, z = G[..., 0], G[..., 1], G[..., 2]
        th = -twist * z / (2 * h)
        u, v = x * np.cos(th) - y * np.sin(th), x * np.sin(th) + y * np.cos(th)
        q = np.stack([np.abs(u) - a, np.abs(v) - b, np.abs(z) - h], -1)
        return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0)
    return sdf_mesh(sdf, n=n)


def _signed_volume(V, F):
    return float(np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6.0)
