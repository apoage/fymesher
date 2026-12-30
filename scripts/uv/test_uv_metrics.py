"""Unit tests of scripts/uv/uv_metrics.py on layouts with known answers (FYM-X1b)."""
from __future__ import annotations

import math
import sys
from collections import deque
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from uv_metrics import overlap_faces, qualified, uv_metrics  # noqa: E402


def unfold(V, F, joined: set[frozenset]):
    """Isometric unfolding along the dual tree of `joined` edges (each triangle placed once, CCW = positive)."""
    nf = len(F)
    UV = np.full((nf, 3, 2), np.nan)
    e2f: dict[frozenset, list[int]] = {}
    for f in range(nf):
        for k in range(3):
            e2f.setdefault(frozenset((F[f, k], F[f, (k + 1) % 3])), []).append(f)
    placed = np.zeros(nf, bool)
    off = 0.0
    for seed in range(nf):
        if placed[seed]:
            continue
        a, b, c = F[seed]
        lab = np.linalg.norm(V[b] - V[a])
        x = np.dot(V[c] - V[a], V[b] - V[a]) / lab
        y = math.sqrt(max(np.linalg.norm(V[c] - V[a]) ** 2 - x * x, 0.0))
        UV[seed] = [[off, 0], [off + lab, 0], [off + x, y]]
        off += 10.0
        placed[seed] = True
        q = deque([seed])
        while q:
            f = q.popleft()
            for k in range(3):
                va, vb = F[f, k], F[f, (k + 1) % 3]
                e = frozenset((va, vb))
                if e not in joined:
                    continue
                for g in e2f[e]:
                    if placed[g]:
                        continue
                    ua, ub = UV[f, k], UV[f, (k + 1) % 3]
                    kg = [int(F[g, i]) for i in range(3)]
                    vc = [v for v in kg if v not in (va, vb)][0]
                    d = ub - ua
                    L = np.linalg.norm(d)
                    t = d / L
                    n = np.array([-t[1], t[0]])
                    x = np.dot(V[vc] - V[va], V[vb] - V[va]) / L
                    y = math.sqrt(max(np.linalg.norm(V[vc] - V[va]) ** 2 - x * x, 0.0))
                    uc = ua + x * t - y * n  # opposite side of the shared edge
                    m = {va: ua, vb: ub, vc: uc}
                    UV[g] = [m[v] for v in kg]
                    placed[g] = True
                    q.append(g)
    return UV


def unit_cube():
    V = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    idx = lambda x, y, z: x * 4 + y * 2 + z  # noqa: E731
    quads = {  # CCW seen from outside
        "-x": [idx(0, 0, 0), idx(0, 0, 1), idx(0, 1, 1), idx(0, 1, 0)],
        "+x": [idx(1, 0, 0), idx(1, 1, 0), idx(1, 1, 1), idx(1, 0, 1)],
        "-y": [idx(0, 0, 0), idx(1, 0, 0), idx(1, 0, 1), idx(0, 0, 1)],
        "+y": [idx(0, 1, 0), idx(0, 1, 1), idx(1, 1, 1), idx(1, 1, 0)],
        "-z": [idx(0, 0, 0), idx(0, 1, 0), idx(1, 1, 0), idx(1, 0, 0)],
        "+z": [idx(0, 0, 1), idx(1, 0, 1), idx(1, 1, 1), idx(0, 1, 1)],
    }
    F, faces_of = [], {}
    for name, (a, b, c, d) in quads.items():
        faces_of[name] = set((a, b, c, d))
        F += [[a, b, c], [a, c, d]]
    F = np.array(F)
    diag = {frozenset((q[0], q[2])) for q in quads.values()}
    return V, F, quads, faces_of, diag


def cube_cross():
    V, F, quads, faces_of, diag = unit_cube()
    def shared(p, q):
        return frozenset(faces_of[p] & faces_of[q])
    joined = set(diag) | {shared("-y", "+z"), shared("+z", "+y"), shared("+y", "-z"),
                          shared("-x", "-y"), shared("+x", "-y")}
    return V, F, unfold(V, F, joined)


def cylinder_strip(n=12, r=1.0, h=2.0):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    V = np.concatenate([np.stack([r * np.cos(a), r * np.sin(a), np.zeros(n)], 1),
                        np.stack([r * np.cos(a), r * np.sin(a), np.full(n, h)], 1)])
    F = []
    for i in range(n):
        j = (i + 1) % n
        F += [[i, j, n + j], [i, n + j, n + i]]
    F = np.array(F)
    joined = set()
    for f in F:
        for k in range(3):
            joined.add(frozenset((int(f[k]), int(f[(k + 1) % 3]))))
    joined.discard(frozenset((0, n)))  # one vertical cut
    return V, F, unfold(V, F, joined)


def test_cube_cross_known_values():
    V, F, UV = cube_cross()
    m = uv_metrics(V, F, UV)
    assert qualified(m)
    assert m["islands"] == 1 and m["single_tri_islands"] == 0
    assert m["seam_ratio"] == pytest.approx(7.0 / (12.0 + 6.0 * math.sqrt(2.0)), rel=1e-9)
    assert m["stretch_l2"] == pytest.approx(1.0, abs=1e-9)
    assert m["stretch_linf"] == pytest.approx(1.0, abs=1e-9)
    assert m["angle_dist_mean"] == pytest.approx(0.0, abs=1e-9)
    assert m["packing"] == pytest.approx(6.0 / 16.0, rel=1e-9)  # 6 squares in a 3 x 4 net, square bbox side 4
    assert m["td_spread"] == pytest.approx(1.0, abs=1e-9)
    assert m["straight_share"] == pytest.approx(1.0) and m["axis_share"] == pytest.approx(1.0)
    assert m["big_island_share"] == pytest.approx(1.0)
    assert m["flipped"] == 0 and m["overlap_faces"] == 0 and m["zero_area"] == 0
    assert m["sym_congruent_share"] == pytest.approx(1.0)


def test_cube_six_islands_and_fragmented_layout():
    V, F, quads, faces_of, diag = unit_cube()
    UV = unfold(V, F, set(diag))  # every quad its own island
    m = uv_metrics(V, F, UV)
    assert m["islands"] == 6 and m["single_tri_islands"] == 0
    assert m["seam_ratio"] == pytest.approx(12.0 / (12.0 + 6.0 * math.sqrt(2.0)))
    assert qualified(m)
    UV1 = unfold(V, F, set())  # every triangle its own island
    m1 = uv_metrics(V, F, UV1)
    assert m1["islands"] == 12 and m1["single_tri_islands"] == 12 and m1["seam_ratio"] == pytest.approx(1.0)
    assert m1["straight_share"] is None  # only single-triangle islands: no measurable border


def test_cylinder_strip_known_values():
    n, r, h = 12, 1.0, 2.0
    V, F, UV = cylinder_strip(n, r, h)
    m = uv_metrics(V, F, UV)
    side = 2 * r * math.sin(math.pi / n)
    total = 2 * n * side + n * h + n * math.hypot(side, h)  # rings, verticals, diagonals
    assert qualified(m)
    assert m["islands"] == 1
    assert m["seam_ratio"] == pytest.approx(h / total, rel=1e-9)
    assert m["stretch_l2"] == pytest.approx(1.0, abs=1e-9) and m["angle_dist_mean"] == pytest.approx(0.0, abs=1e-9)
    assert m["straight_share"] == pytest.approx(1.0) and m["axis_share"] == pytest.approx(1.0)
    # packing: strip n*side x h inside a square of side n*side
    assert m["packing"] == pytest.approx(h / (n * side), rel=1e-9)


def test_stretch_of_a_uniformly_scaled_and_anisotropic_layout():
    V, F, UV = cylinder_strip()
    assert uv_metrics(V, F, UV * 3.7)["stretch_l2"] == pytest.approx(1.0, abs=1e-9)  # scale-free
    UVa = UV.copy()
    UVa[..., 0] *= 2.0  # u stretched x2: after area normalisation sigma = (sqrt2, 1/sqrt2) of the inverse map
    m = uv_metrics(V, F, UVa)
    assert m["stretch_l2"] == pytest.approx(math.sqrt((2.0 + 0.5) / 2.0), rel=1e-9)
    assert m["angle_dist_mean"] == pytest.approx(2.0 + 0.5 - 2.0, rel=1e-9)


def test_flip_and_overlap_are_detected_and_disqualify():
    V, F, UV = cube_cross()
    Uf = UV.copy()
    Uf[0] = Uf[0][[0, 2, 1]]  # swap two corners: that triangle is mirrored (and breaks continuity)
    Uf[0, :, 0] += 50.0  # move it away so it overlaps nothing
    m = uv_metrics(V, F, Uf)
    assert m["flipped"] == 1 and not qualified(m)
    Uo = UV.copy()
    Uo[0] = Uo[1] + 0.0  # copy a neighbour's corner UVs: identical triangles = overlap
    Uo[0] = Uo[0][[1, 2, 0]]
    mo = uv_metrics(V, F, Uo)
    assert mo["overlap_faces"] >= 2 and not qualified(mo)


def test_touching_islands_do_not_count_as_overlap():
    a = np.array([[[0, 0], [1, 0], [1, 1]], [[0, 0], [1, 1], [0, 1]],
                  [[1, 0], [2, 0], [2, 1]], [[1, 0], [2, 1], [1, 1]]], float)
    assert not overlap_faces(a).any()
    b = a.copy()
    b[2:] -= [0.01, 0.0]
    assert overlap_faces(b).sum() >= 2


def test_missing_uv_is_invalid():
    V, F, UV = cube_cross()
    UV[3] = np.nan
    m = uv_metrics(V, F, UV)
    assert not m["valid"] and not qualified(m)
