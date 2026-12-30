"""Unit tests for FYM-TQ5 A2 rule cards on small built meshes with known answers."""
from __future__ import annotations

import math
import numpy as np
import pytest

from toposcore.mesh_io import PolyMeshData, make_poly_mesh
from toposcore.rulecards_a2 import (
    build_a2_context,
    check_a2,
    detect_feature_curves,
    detect_ring_landmarks,
    rule_feature_curve_flow,
    rule_pole_placement_curvature,
    rule_ring_landmark_loops,
)


def _torus(nu: int = 24, nv: int = 12, R: float = 2.0, r: float = 0.8, tri: bool = False) -> PolyMeshData:
    V = []
    for i in range(nu):
        for j in range(nv):
            u, v = 2.0 * math.pi * i / nu, 2.0 * math.pi * j / nv
            V.append([(R + r * math.cos(v)) * math.cos(u), (R + r * math.cos(v)) * math.sin(u), r * math.sin(v)])
    F = []
    for i in range(nu):
        for j in range(nv):
            a = i * nv + j
            b = ((i + 1) % nu) * nv + j
            c = ((i + 1) % nu) * nv + (j + 1) % nv
            d = i * nv + (j + 1) % nv
            F += [[a, b, c], [a, c, d]] if tri else [[a, b, c, d]]
    return make_poly_mesh(np.asarray(V, dtype=np.float64), F)


def _folded_sheet_aligned(nx: int = 6, ny: int = 8) -> PolyMeshData:
    """Two flat half-planes meeting at 90 deg along x=0, z=0, y in [0, 1] with mesh edges right on the crease."""
    xs = np.linspace(-1.0, 1.0, 2 * nx + 1)
    ys = np.linspace(0.0, 1.0, ny + 1)
    V = []
    for y in ys:
        for x in xs:
            z = -abs(x)  # 90 deg crease along x=0 (slopes -1 and +1 meet at 90 deg)
            V.append([x, y, z])
    cols = len(xs)
    F = []
    for j in range(ny):
        for i in range(cols - 1):
            a = j * cols + i
            F.append([a, a + 1, a + cols + 1, a + cols])
    return make_poly_mesh(np.asarray(V, dtype=np.float64), F)


def _folded_sheet_crossed(n: int = 8) -> PolyMeshData:
    """Same 90-deg creased surface z = -|x|, meshed with a 45-deg rotated quad grid so NO edge lies on x=0."""
    # Grid in (u, v) rotated 45 deg: x = (u - v)/sqrt(2), y = (u + v)/sqrt(2)
    coords = np.linspace(-1.5, 1.5, 2 * n + 1)
    V = []
    idx_map = {}
    for j, v in enumerate(coords):
        for i, u in enumerate(coords):
            x = (u - v) / math.sqrt(2.0)
            y = (u + v) / math.sqrt(2.0)
            if -1.15 <= x <= 1.15 and -0.15 <= y <= 1.15:
                idx_map[(i, j)] = len(V)
                # Shift vertices slightly off x=0 so quads straddle the crease rather than sitting on it
                xs = x + 0.037
                V.append([xs, y, -abs(xs)])
    F = []
    for j in range(len(coords) - 1):
        for i in range(len(coords) - 1):
            ks = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            if all(k in idx_map for k in ks):
                F.append([idx_map[k] for k in ks])
    return make_poly_mesh(np.asarray(V, dtype=np.float64), F)


def _folded_sheet_half_aligned() -> PolyMeshData:
    """Crease along x=0, y in [0, 1]: aligned quads on y in [0, 0.5], straddling shifted quads on y in [0.5, 1.0]."""
    # Bottom half: aligned along x=0; Top half: quads cross x=0 directly from x=-0.25 to x=+0.25
    V = []
    F = []
    # Bottom half y in [0, 0.5] (4 rows)
    xs_b = [-1.0, -0.5, 0.0, 0.5, 1.0]
    ys_b = [0.0, 0.125, 0.25, 0.375, 0.5]
    for y in ys_b:
        for x in xs_b:
            V.append([x, y, -abs(x)])
    for j in range(4):
        for i in range(4):
            a = j * 5 + i
            F.append([a, a + 1, a + 6, a + 5])
    # Top half y in [0.52, 1.0] (disconnected strip so crease edges are strictly absent there)
    base = len(V)
    xs_t = [-1.0, -0.35, 0.35, 1.0]
    ys_t = [0.52, 0.68, 0.84, 1.0]
    for y in ys_t:
        for x in xs_t:
            V.append([x, y, -abs(x)])
    for j in range(3):
        for i in range(3):
            a = base + j * 4 + i
            F.append([a, a + 1, a + 5, a + 4])
    return make_poly_mesh(np.asarray(V, dtype=np.float64), F)


def _cylinder_with_inset_grid_cap(n_side: int = 8, n_rings_wall: int = 4) -> PolyMeshData:
    """Open-bottom cylinder with a flat top cap using FILL_CYL_CAP_INSET_GRID (4 v3 poles inset on flat cap).

    All 4 interior poles sit strictly on the flat z=1 cap (curvature == 0), separated from the 90-deg
    curved rim by a regular valence-4 buffer ring.
    """
    assert n_side == 8
    V: list[list[float]] = []
    F: list[list[int]] = []

    # Cylinder wall rings: z from 0.0 to 1.0
    R = 1.0
    angles = [2.0 * math.pi * k / 8.0 + math.pi / 8.0 for k in range(8)]
    wall_rings = []
    for ri in range(n_rings_wall + 1):
        z = float(ri) / n_rings_wall
        ring = []
        for ang in angles:
            ring.append(len(V))
            V.append([R * math.cos(ang), R * math.sin(ang), z])
        wall_rings.append(ring)
    for ri in range(n_rings_wall):
        r0, r1 = wall_rings[ri], wall_rings[ri + 1]
        for k in range(8):
            F.append([r0[k], r0[(k + 1) % 8], r1[(k + 1) % 8], r1[k]])

    # Flat cap z = 1.0: inset buffer ring at radius 0.65 (all 8 vertices valence-4 on flat cap),
    # then a 2x2 inner grid (4 corner v3 poles at radius ~0.35 + 4 edge midpoints + 1 center v4).
    rim = wall_rings[-1]
    buf = []
    for ang in angles:
        buf.append(len(V))
        V.append([0.65 * math.cos(ang), 0.65 * math.sin(ang), 1.0])
    for k in range(8):
        F.append([rim[k], rim[(k + 1) % 8], buf[(k + 1) % 8], buf[k]])

    # Inner square grid mapped inside the 8-gon buffer ring (indices 0..7 around circle):
    # Inner 2x2 grid has 4 corners (connected to buf 1,3,5,7 -> valence 3!),
    # 4 side midpoints (connected to buf 0,2,4,6? Wait: let's build exact 4-quad grid fill inside 8-gon!).
    # Exact 8-gon grid fill (FILL_CYL_CAP_GRID): 4 quads meeting at 1 center vertex, 4 boundary verts shared,
    #Wait: to put 4 v3 poles strictly INSIDE the buffer ring (none on the rim!), connect buf[0..7] to
    # an inner octagon? No: 8-gon grid fill has 4 quads:
    # center c (v4), 4 mid-verts m0..m3 (v3? Wait: if buf[0..7] connects to a 2x2 grid):
    # Perimeter of 2x2 grid has 8 vertices: corner(0), mid(1), corner(2), mid(3), corner(4), mid(5), corner(6), mid(7)!
    # Connecting buf[k] -> grid_perim[k] gives 8 buffer quads; then inside grid_perim are 4 quads sharing center c!
    # Check interior valences:
    # - buf[k]: connected to rim[k], buf[k-1], buf[k+1], grid_perim[k] -> ALL 8 buf verts have valence 4!
    # - grid_perim corners (k=0,2,4,6): connected to buf[k], grid_perim[k-1], grid_perim[k+1] -> valence 3!! (4 v3 poles!)
    # - grid_perim mids (k=1,3,5,7): connected to buf[k], grid_perim[k-1], grid_perim[k+1], center c -> valence 4!
    # - center c: connected to grid_perim[1,3,5,7] -> valence 4!
    # Check rim[k]: connected to wall_below[k], rim[k-1], rim[k+1], buf[k] -> ALL 8 rim verts have valence 4!
    # Every single pole (the 4 v3 corners) sits strictly on the flat z=1.0 cap, surrounded by flat faces only!
    g_perim = []
    # Coords of 2x2 square perimeter at half-width 0.35 aligned with the 8 angles
    # angles[k] = (2k+1)*pi/8 -> k=0: 22.5 deg, etc. Just place at radius 0.35 (corners) and 0.30 (mids)
    for k, ang in enumerate(angles):
        rad = 0.36 if (k % 2 == 0) else 0.30
        g_perim.append(len(V))
        V.append([rad * math.cos(ang), rad * math.sin(ang), 1.0])
    c_idx = len(V)
    V.append([0.0, 0.0, 1.0])

    # 8 quads from buf -> g_perim
    for k in range(8):
        F.append([buf[k], buf[(k + 1) % 8], g_perim[(k + 1) % 8], g_perim[k]])
    # 4 quads inside g_perim meeting at c_idx: (g[0],g[1],c,g[7]), (g[2],g[3],c,g[1]), (g[4],g[5],c,g[3]), (g[6],g[7],c,g[5])
    for m in range(4):
        k = 2 * m
        F.append([g_perim[k], g_perim[(k + 1) % 8], c_idx, g_perim[(k - 1) % 8]])

    return make_poly_mesh(np.asarray(V, dtype=np.float64), F)


def _cylinder_with_poles_on_rim(n_rings_wall: int = 4) -> PolyMeshData:
    """Same cylinder with flat top cap, EXCEPT the 4 v3 poles sit directly ON the 90-deg curved rim!"""
    V: list[list[float]] = []
    F: list[list[int]] = []
    R = 1.0
    angles = [2.0 * math.pi * k / 8.0 + math.pi / 8.0 for k in range(8)]
    wall_rings = []
    for ri in range(n_rings_wall + 1):
        z = float(ri) / n_rings_wall
        ring = []
        for ang in angles:
            ring.append(len(V))
            V.append([R * math.cos(ang), R * math.sin(ang), z])
        wall_rings.append(ring)
    for ri in range(n_rings_wall):
        r0, r1 = wall_rings[ri], wall_rings[ri + 1]
        for k in range(8):
            F.append([r0[k], r0[(k + 1) % 8], r1[(k + 1) % 8], r1[k]])
    # Direct 2x2 grid fill right on the rim (no inset buffer ring):
    # rim[0,2,4,6] have valence 3 (wall_below, rim-1, rim+1) -> 4 v3 poles sitting ON the 90-deg rim!
    rim = wall_rings[-1]
    c_idx = len(V)
    V.append([0.0, 0.0, 1.0])
    for m in range(4):
        k = 2 * m
        F.append([rim[k], rim[(k + 1) % 8], c_idx, rim[(k - 1) % 8]])
    return make_poly_mesh(np.asarray(V, dtype=np.float64), F)


def test_ring_landmark_loops_known_answers():
    q_torus = _torus(nu=24, nv=12, tri=False)
    t_torus = _torus(nu=24, nv=12, tri=True)

    # Ring 1: exact minor meridian circle at u = 0 (matches a quad loop of q_torus exactly!)
    v_ang = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False)
    ring_hit = np.column_stack([2.0 + 0.8 * np.cos(v_ang), np.zeros_like(v_ang), 0.8 * np.sin(v_ang)])
    # Ring 2: tilted oblique circle cutting across the torus (no quad loop matches it)
    ring_miss = np.column_stack([1.5 * np.cos(v_ang), 1.5 * np.sin(v_ang), 0.6 * np.sin(2.0 * v_ang)])

    assert rule_ring_landmark_loops(q_torus, rings_world=[ring_hit]) == 1.0
    assert rule_ring_landmark_loops(q_torus, rings_world=[ring_miss]) == 0.0
    assert rule_ring_landmark_loops(q_torus, rings_world=[ring_hit, ring_miss]) == 0.5
    # Pure triangle mesh has zero pure closed quad loops -> 0.0
    assert rule_ring_landmark_loops(t_torus, rings_world=[ring_hit]) == 0.0
    # Empty ring list -> NaN (not applicable)
    assert math.isnan(rule_ring_landmark_loops(q_torus, rings_world=[]))


def test_ring_landmark_detection_library_reused():
    """Verify `scripts/spikes/rings` detection runs cleanly as a library on a small synthetic face."""
    pytest.importorskip("igl", reason="spike dependency `libigl` missing: see scripts/spikes/README.md")
    import sys
    from pathlib import Path
    rings_dir = str(Path(__file__).resolve().parents[1] / "rings")
    if rings_dir not in sys.path:
        sys.path.insert(0, rings_dir)
    from synth_face import build_synthetic_face  # type: ignore

    V, F, _ = build_synthetic_face(subdivisions=3)
    face_pm = make_poly_mesh(V, F)
    det = detect_ring_landmarks(face_pm, fymesher_bin=None, force_accept=True)
    assert det["accepted"]
    assert len(det["rings_world"]) >= 2
    # Pure single-argument call mesh -> float on the triangulated synthetic face returns 0.0 (no quad loops)
    cov = rule_ring_landmark_loops(face_pm, force_accept=True)
    assert isinstance(cov, float) and cov == 0.0


def test_feature_curve_flow_known_answers():
    aligned = _folded_sheet_aligned()
    crossed = _folded_sheet_crossed()
    half = _folded_sheet_half_aligned()

    # Exact feature crease segment along x=0, z=0, y in [0, 1]
    crease_seg = np.array([[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], dtype=np.float64)

    f_aligned = rule_feature_curve_flow(aligned, feature_segments=crease_seg)
    f_crossed = rule_feature_curve_flow(crossed, feature_segments=crease_seg)
    f_half = rule_feature_curve_flow(half, feature_segments=crease_seg)

    assert f_aligned == 1.0, f"expected 1.0, got {f_aligned}"
    assert f_crossed < 0.05, f"expected ~0.0, got {f_crossed}"
    assert 0.42 <= f_half <= 0.58, f"expected ~0.5, got {f_half}"

    # Pure single-argument call mesh -> float
    standalone = rule_feature_curve_flow(aligned)
    assert isinstance(standalone, float) and standalone == 1.0

    # Smooth torus has no sharp >=35-deg creases and no boundaries -> NaN
    torus = _torus(nu=32, nv=24)
    assert math.isnan(rule_feature_curve_flow(torus))


def test_pole_placement_curvature_known_answers():
    good = _cylinder_with_inset_grid_cap()
    bad = _cylinder_with_poles_on_rim()
    torus = _torus(nu=24, nv=12)

    # All 4 poles on `good` sit strictly inside the flat cap -> 0.0
    p_good = rule_pole_placement_curvature(good)
    # All 4 poles on `bad` sit right on the 90-deg rim -> 1.0
    p_bad = rule_pole_placement_curvature(bad)
    # Regular quad torus has 0 interior poles -> 0.0
    p_torus = rule_pole_placement_curvature(torus)

    assert p_good == 0.0, f"expected 0.0, got {p_good}"
    assert p_bad == 1.0, f"expected 1.0, got {p_bad}"
    assert p_torus == 0.0, f"expected 0.0, got {p_torus}"

    # Scale invariance check
    good_scaled = make_poly_mesh(good.V * 17.5 + np.array([3.0, -2.0, 1.0]), good.faces)
    bad_scaled = make_poly_mesh(bad.V * 17.5 + np.array([3.0, -2.0, 1.0]), bad.faces)
    assert rule_pole_placement_curvature(good_scaled) == p_good
    assert rule_pole_placement_curvature(bad_scaled) == p_bad

    # Reference-context evaluation against the shared input cylinder surface
    ctx = build_a2_context(good, detect_rings=False)
    assert rule_pole_placement_curvature(good, ctx=ctx) == 0.0
    assert rule_pole_placement_curvature(bad, ctx=ctx) == 1.0

    out = check_a2(good, ctx=ctx)
    assert out["A2_pole_high_curvature"] == 0.0
    assert out["A2_ring_loop_coverage"] is None
    assert out["A2_feature_edge_flow"] is not None and out["A2_feature_edge_flow"] > 0.95


def test_feature_curve_flow_with_fymesher_cli():
    """Verify `fymesher features --mode voting` integration + first-appearance vertex index alignment."""
    import os
    from pathlib import Path
    fb = os.environ.get("FYMESHER_BIN")
    if not fb or not Path(fb).exists():
        return
    aligned = _folded_sheet_aligned()
    crossed = _folded_sheet_crossed()
    fc = detect_feature_curves(aligned, fymesher_bin=fb, include_boundary=False)
    assert fc["source"] == "fymesher_voting"
    # Perimeter 4*sqrt(2) + 2 + center crease 1 = 8.65685425
    assert abs(fc["total_length"] - (4.0 * math.sqrt(2.0) + 3.0)) < 1e-6
    assert rule_feature_curve_flow(aligned, feature_segments=fc["segments"]) == 1.0
    assert rule_feature_curve_flow(crossed, feature_segments=fc["segments"]) < 0.20
