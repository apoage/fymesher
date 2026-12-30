"""Unit tests for FYM-TQ5 Design B Catmull-Clark subdivision proxy (cube, quad sphere, mixed, boundary)."""
from __future__ import annotations

import math
import numpy as np
import pytest

from toposcore.mesh_io import PolyMeshData, make_poly_mesh
from toposcore.subdivision_proxy import (
    PINCH_AREA_FACTOR,
    catmull_clark_step,
    evaluate_subdivision_proxy,
)


def _unit_cube() -> PolyMeshData:
    """Axis-aligned cube [-1, 1]^3 with 8 verts and 6 outward CCW quad faces."""
    V = np.array(
        [
            [-1.0, -1.0, -1.0],
            [+1.0, -1.0, -1.0],
            [+1.0, +1.0, -1.0],
            [-1.0, +1.0, -1.0],
            [-1.0, -1.0, +1.0],
            [+1.0, -1.0, +1.0],
            [+1.0, +1.0, +1.0],
            [-1.0, +1.0, +1.0],
        ],
        dtype=np.float64,
    )
    F = [
        [0, 3, 2, 1],  # -z
        [4, 5, 6, 7],  # +z
        [0, 1, 5, 4],  # -y
        [2, 3, 7, 6],  # +y
        [0, 4, 7, 3],  # -x
        [1, 2, 6, 5],  # +x
    ]
    return make_poly_mesh(V, F, weld=False)


def _quad_sphere(n: int = 4, radius: float = 1.0) -> PolyMeshData:
    """Cube-projected all-quad sphere with n x n quads per cube face (6*n^2 quads, 8 smooth v3 poles)."""
    # Build 6 cube faces on [-1, 1]^3, weld shared edges, then project to unit sphere
    V_list: list[list[float]] = []
    F_list: list[list[int]] = []
    us = np.linspace(-1.0, 1.0, n + 1)

    def _add_face(fn):
        base = len(V_list)
        for j in range(n + 1):
            for i in range(n + 1):
                V_list.append(fn(float(us[i]), float(us[j])))
        stride = n + 1
        for j in range(n):
            for i in range(n):
                a = base + j * stride + i
                F_list.append([a, a + 1, a + stride + 1, a + stride])

    _add_face(lambda u, v: [u, v, +1.0])
    _add_face(lambda u, v: [u, -v, -1.0])
    _add_face(lambda u, v: [+1.0, u, v])
    _add_face(lambda u, v: [-1.0, -u, v])
    _add_face(lambda u, v: [-u, +1.0, v])
    _add_face(lambda u, v: [u, -1.0, v])

    pm_cube = make_poly_mesh(np.asarray(V_list, dtype=np.float64), F_list, weld=True)
    norms = np.linalg.norm(pm_cube.V, axis=1, keepdims=True)
    V_sph = radius * pm_cube.V / np.maximum(norms, 1e-12)
    return make_poly_mesh(V_sph, pm_cube.faces, weld=False)


def _pinched_uv_tri_sphere(n_lon: int = 20, n_lat: int = 8, radius: float = 1.0) -> PolyMeshData:
    """UV sphere with polar triangle fans of valence `n_lon` (sharp high-valence pole pinch) + pinched apex."""
    V: list[list[float]] = [[0.0, 0.0, radius], [0.0, 0.0, -radius]]  # 0=north, 1=south
    # Concentrate first latitude ring tightly near pole + pull apex slightly to create classic sub-D pole pinch
    phis = np.linspace(0.0, math.pi, n_lat + 1)[1:-1]
    rings: list[list[int]] = []
    for phi in phis:
        ring = []
        for k in range(n_lon):
            th = 2.0 * math.pi * k / n_lon
            ring.append(len(V))
            V.append([radius * math.sin(phi) * math.cos(th), radius * math.sin(phi) * math.sin(th), radius * math.cos(phi)])
        rings.append(ring)
    F: list[list[int]] = []
    # North polar fan (triangles)
    for k in range(n_lon):
        F.append([0, rings[0][k], rings[0][(k + 1) % n_lon]])
    # Middle latitude quads
    for ri in range(len(rings) - 1):
        r0, r1 = rings[ri], rings[ri + 1]
        for k in range(n_lon):
            F.append([r0[k], r1[k], r1[(k + 1) % n_lon], r0[(k + 1) % n_lon]])
    # South polar fan (triangles)
    for k in range(n_lon):
        F.append([1, rings[-1][(k + 1) % n_lon], rings[-1][k]])
    return make_poly_mesh(np.asarray(V, dtype=np.float64), F, weld=False)


def test_catmull_clark_cube_exact_analytical():
    cube = _unit_cube()
    sub, meta = catmull_clark_step(cube)

    # Exact Euler counts for 1-step CC on a cube: 8 + 6 + 12 = 26 verts, 6*4 = 24 quads
    assert len(sub.V) == 26
    assert len(sub.faces) == 24
    assert all(len(f) == 4 for f in sub.faces)
    assert len(sub.bnd_edges) == 0
    assert len(sub.nm_edges) == 0

    # Exact analytical vertex positions:
    # - 8 original corners move from (±1,±1,±1) to (±5/9, ±5/9, ±5/9)
    np.testing.assert_allclose(np.abs(sub.V[:8]), 5.0 / 9.0, atol=1e-12)
    # - 6 face points stay at permutations of (±1, 0, 0)
    fp = np.sort(np.abs(sub.V[8:14]), axis=1)
    np.testing.assert_allclose(fp, np.tile([0.0, 0.0, 1.0], (6, 1)), atol=1e-12)
    # - 12 edge points sit at permutations of (±3/4, ±3/4, 0)
    ep = np.sort(np.abs(sub.V[14:26]), axis=1)
    np.testing.assert_allclose(ep, np.tile([0.0, 0.75, 0.75], (12, 1)), atol=1e-12)

    # Deviation from sharp cube is strictly positive (corners shrink inward by ~0.77 / diag ~ 0.22)
    res = evaluate_subdivision_proxy(cube, cube, pinch_factor=PINCH_AREA_FACTOR)
    assert res["subd_verts"] == 26
    assert res["subd_quads"] == 24
    assert 0.04 < res["B_subd_mean_dev"] < 0.15
    # On a sharp 90-deg coarse cube, all 24 child quads shrink to ~0.458 < 0.50 of parent/4
    assert res["B_subd_pinch_count"] == 24
    assert res["B_subd_pinch_share"] == 1.0


def test_catmull_clark_quad_sphere_smooth_and_low_deviation():
    qs = _quad_sphere(n=4, radius=1.0)
    ref_sph = _quad_sphere(n=12, radius=1.0)
    sub, _ = catmull_clark_step(qs)

    assert len(sub.faces) == 4 * len(qs.faces)
    assert all(len(f) == 4 for f in sub.faces)
    assert len(sub.bnd_edges) == 0 and len(sub.nm_edges) == 0

    # Subdivided quad sphere stays close to the unit sphere with ZERO pinched pole faces!
    radii = np.linalg.norm(sub.V, axis=1)
    assert float(np.min(radii)) > 0.94 and float(np.max(radii)) <= 1.01

    res_qs = evaluate_subdivision_proxy(qs, ref_sph, pinch_factor=PINCH_AREA_FACTOR)
    assert res_qs["B_subd_mean_dev"] < 0.015
    assert res_qs["B_subd_pinch_count"] == 0
    assert res_qs["B_subd_pinch_share"] == 0.0

    # Compare against the same quad sphere with one valence-3 pole pulled into a sharp pinched spike
    pole_idx = next(i for i, a in enumerate(qs.vert_adj) if len(a) == 3)
    V_p = qs.V.copy()
    V_p[pole_idx] = V_p[pole_idx] * 2.2
    qs_pinch = make_poly_mesh(V_p, qs.faces, weld=False)
    res_pinch = evaluate_subdivision_proxy(qs_pinch, ref_sph, pinch_factor=PINCH_AREA_FACTOR)
    assert res_pinch["B_subd_pinch_count"] > 0
    assert res_pinch["B_subd_mean_dev"] > res_qs["B_subd_mean_dev"]

    # Also verify mixed tri+quad UV sphere runs cleanly through Catmull-Clark and produces all quads
    uv_sph = _pinched_uv_tri_sphere(n_lon=16, n_lat=6, radius=1.0)
    sub_uv, _ = catmull_clark_step(uv_sph)
    assert all(len(f) == 4 for f in sub_uv.faces)
    res_uv = evaluate_subdivision_proxy(uv_sph, ref_sph, pinch_factor=PINCH_AREA_FACTOR)
    assert res_uv["B_subd_mean_dev"] < 0.03


def test_catmull_clark_mixed_tri_quad_planar_boundary():
    """Flat mixed quad+tri strip with open boundaries stays flat (zero deviation, zero pinches)."""
    pytest.importorskip("igl", reason="exact point-mesh distance needs `libigl` (the sampled fallback is ~1e-3): see scripts/spikes/README.md")
    V = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [2.0, 1.0, 0.0],
            [0.0, 2.0, 0.0],
            [1.0, 2.0, 0.0],
            [2.0, 2.0, 0.0],
        ],
        dtype=np.float64,
    )
    # 3 quads + 2 triangles (splits top-right quad into 2 tris)
    F = [
        [0, 1, 4, 3],
        [1, 2, 5, 4],
        [3, 4, 7, 6],
        [4, 5, 8],
        [4, 8, 7],
    ]
    pm = make_poly_mesh(V, F, weld=False)
    sub, _ = catmull_clark_step(pm)

    # 3 quads -> 12 child quads, 2 tris -> 6 child quads => 18 pure quads total
    assert len(sub.faces) == 18
    assert all(len(f) == 4 for f in sub.faces)
    assert len(sub.nm_edges) == 0
    # Flat surface remains strictly on z = 0
    np.testing.assert_allclose(sub.V[:, 2], 0.0, atol=1e-12)

    res = evaluate_subdivision_proxy(pm, pm)
    assert res["B_subd_mean_dev"] < 1e-6
    assert res["B_subd_pinch_count"] == 0
