"""Unit & topological-invariant tests for FYM-G2 bridge pattern generators and ILP search.

Requires ONLY NumPy + SciPy (runs directly in the repo base venv outside any cargo lease).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from patterns import (  # noqa: E402
    PATTERN_CATALOG,
    PatchMesh,
    analyze_patch_topology,
    gen_annulus_equal,
    gen_annulus_reduced,
    gen_circle_cap_grid,
    gen_circle_in_grid,
    gen_grid_4,
    gen_hex_6_2pole,
    gen_lens_2,
    gen_pent_5_0,
    gen_quad_4_1,
    gen_quad_4_diamond,
    gen_reduce_2_to_1_tri,
    gen_reduce_3_to_1,
    gen_reduce_4_to_2,
    gen_reduce_5_to_3,
    gen_tri_3_0,
    gen_tri_3_collar,
    pad_side,
    wrap_collar,
)
from search import (  # noqa: E402
    assess_gap_simplicity,
    search_bridge_pattern,
    theoretical_min_poles_disc,
)
from embed import embed_and_relax_patch  # noqa: E402
from weld import verify_welded_mesh, weld_poly_meshes  # noqa: E402


def _assert_valid_patch(
    patch: PatchMesh,
    expected_sides: list[int],
    *,
    expect_tris: int = 0,
    max_poles: int | None = None,
) -> dict:
    info = analyze_patch_topology(patch)
    assert patch.side_counts == expected_sides, f"{patch.pattern_name}: sides {patch.side_counts} != {expected_sides}"
    expected_euler = 1 if patch.topology_kind == "disc" else 0
    assert info["euler"] == expected_euler, f"{patch.pattern_name}: euler={info['euler']} != {expected_euler}"
    assert info["nonmanifold_edges"] == 0, f"{patch.pattern_name}: nonmanifold={info['nonmanifold_edges']}"
    assert info["duplicate_directed"] == 0, f"{patch.pattern_name}: dup_dir={info['duplicate_directed']}"
    assert info["tris"] == expect_tris, f"{patch.pattern_name}: tris={info['tris']} != {expect_tris}"
    assert info["n_flipped_2d"] == 0, (
        f"{patch.pattern_name}: flipped_2d={info['n_flipped_2d']} min_sj={info['min_sj_2d']}"
    )
    assert info["min_sj_2d"] > 0.0, f"{patch.pattern_name}: non-positive min_sj_2d={info['min_sj_2d']}"

    if patch.topology_kind == "disc":
        assert info["boundary_edges"] == sum(expected_sides)
    elif patch.topology_kind == "annulus":
        assert info["boundary_edges"] == sum(expected_sides)
    elif patch.topology_kind == "circle_in_grid":
        assert info["boundary_edges"] == sum(expected_sides)

    if max_poles is not None:
        assert info["n_total_poles_welded"] <= max_poles, (
            f"{patch.pattern_name}: poles={info['n_total_poles_welded']} > {max_poles} "
            f"(int={info['interior_poles']}, bnd={info['boundary_defects']})"
        )
    return info


def test_pattern_catalog_complete() -> None:
    required = {
        "grid_4", "annulus_equal", "annulus_reduced",
        "reduce_3_to_1", "reduce_4_to_2", "reduce_5_to_3",
        "reduce_2_to_1_quad", "reduce_2_to_1_tri",
        "lens_2", "tri_3_0", "pent_5_0", "hex_6_2pole",
        "circle_in_grid", "circle_cap_grid",
    }
    assert required.issubset(set(PATTERN_CATALOG.keys()))


def test_every_core_pattern_generator() -> None:
    # 1. Regular grid: 0 poles
    _assert_valid_patch(gen_grid_4(4, 3), [4, 3, 4, 3], max_poles=0)

    # 2. Reducers
    _assert_valid_patch(gen_reduce_3_to_1(height=1, minpole=False), [3, 1, 1, 1], max_poles=4)
    # Unpadded minpole diamond puts a val-3 tip on bottom edge (strictly convex on curved annulus;
    # on a straight square edge, 1 bottom padding row pushes the val-3 tip interior with SJ > 0.3).
    _assert_valid_patch(pad_side(gen_reduce_3_to_1(height=2, minpole=True), 0, 1), [3, 3, 1, 3], max_poles=2)
    info_42_sym = _assert_valid_patch(gen_reduce_4_to_2(height=1, symmetric_h1=True), [4, 1, 2, 1], max_poles=4)
    assert info_42_sym["quads"] == 6
    info_42_pad = _assert_valid_patch(gen_reduce_4_to_2(height=2, pad_bottom=1), [4, 3, 2, 3], max_poles=2)
    assert info_42_pad["n_boundary_defects"] == 0 and info_42_pad["n_interior_poles"] == 2

    _assert_valid_patch(gen_reduce_5_to_3(height=1, minpole=False), [5, 1, 3, 1], max_poles=4)
    _assert_valid_patch(pad_side(gen_reduce_5_to_3(height=2, minpole=True), 0, 1), [5, 3, 3, 3], max_poles=2)
    _assert_valid_patch(gen_quad_4_1(1, 1, 1), [2, 1, 1, 2], max_poles=2)
    _assert_valid_patch(gen_quad_4_1(2, 3, 2), [4, 3, 2, 5], max_poles=2)
    _assert_valid_patch(gen_reduce_2_to_1_tri(height=1), [2, 1, 1, 1], expect_tris=1)
    _assert_valid_patch(gen_reduce_2_to_1_tri(height=2), [2, 2, 1, 2], expect_tris=1)

    # 3. k-gons (k = 2, 3, 4, 5, 6)
    _assert_valid_patch(gen_lens_2(4, 4), [4, 4], max_poles=2)
    _assert_valid_patch(gen_lens_2(5, 3), [5, 3], max_poles=2)
    _assert_valid_patch(gen_lens_2(7, 1), [7, 1], max_poles=2)

    info_tri = _assert_valid_patch(gen_tri_3_0(2, 3, 1), [3, 5, 4], max_poles=1)
    assert info_tri["interior_poles"] and info_tri["interior_poles"][0][1] == 3
    _assert_valid_patch(pad_side(gen_tri_3_collar(6, 2, 2), 0, 1), [6, 3, 3], max_poles=3)

    _assert_valid_patch(pad_side(gen_quad_4_diamond(1, 1, 2, 1, 1), 0, 1), [5, 4, 2, 3], max_poles=2)

    info_pent = _assert_valid_patch(gen_pent_5_0(1, 2, 1, 2, 1), [3, 2, 4, 2, 3], max_poles=1)
    assert info_pent["interior_poles"] and info_pent["interior_poles"][0][1] == 5

    info_hex = _assert_valid_patch(gen_hex_6_2pole(1, 1, 1, 1, 1, 1, 1), [3, 2, 2, 3, 2, 2], max_poles=2)
    assert info_hex["n_interior_poles"] == 2 and all(v == 5 for _, v in info_hex["interior_poles"])

    # 4. Annuli & Circle-in-grid & Circle cap
    _assert_valid_patch(gen_annulus_equal(12, rings=2), [12, 12], max_poles=0)
    _assert_valid_patch(gen_annulus_reduced(16, 12, target_rings=3), [16, 12], max_poles=4)
    _assert_valid_patch(gen_annulus_reduced(12, 18, target_rings=3), [12, 18], max_poles=6)
    _assert_valid_patch(gen_annulus_reduced(24, 8, target_rings=4), [24, 8], max_poles=16)
    _assert_valid_patch(gen_annulus_reduced(15, 12, target_rings=3), [15, 12], expect_tris=1)

    # Circle-in-grid: by Gauss-Bonnet, connecting a 4-corner square (4 x 90-deg corners) to a smooth circle
    # requires >= 4 val-5 poles when frame sum == n_circle, plus 2 poles per -2 edge-count mismatch!
    _assert_valid_patch(gen_circle_in_grid((4, 4, 4, 4), 16, support_rings=1), [4, 4, 4, 4, 16], max_poles=4)
    _assert_valid_patch(gen_circle_in_grid((3, 3, 3, 3), 16, support_rings=1), [3, 3, 3, 3, 16], max_poles=8)
    _assert_valid_patch(gen_circle_in_grid((4, 2, 4, 2), 16, support_rings=1), [4, 2, 4, 2, 16], max_poles=8)
    _assert_valid_patch(gen_circle_in_grid((3, 3, 3, 3), 15, support_rings=1), [3, 3, 3, 3, 15], expect_tris=1)

    info_cap = _assert_valid_patch(gen_circle_cap_grid(12, outer_rings=1), [3, 3, 3, 3], max_poles=4)
    assert info_cap["n_boundary_defects"] == 0 and info_cap["n_interior_poles"] == 4


def test_pad_and_collar_operators() -> None:
    g = gen_grid_4(2, 2)
    p = pad_side(g, 0, 2)
    _assert_valid_patch(p, [2, 4, 2, 4], max_poles=0)
    w = wrap_collar(g, exclude_side=0, layers=2)
    _assert_valid_patch(w, [6, 2, 2, 2], max_poles=4)


def test_search_known_optimal_cases_and_parity_and_decline() -> None:
    # Known optimal disc cases
    r_grid = search_bridge_pattern("disc", [5, 3, 5, 3])
    assert r_grid.accepted and r_grid.patch is not None
    assert r_grid.patch.pattern_name == "grid_4" and r_grid.patch.n_total_poles_welded == 0

    r_42 = search_bridge_pattern("disc", [4, 3, 2, 3])
    assert r_42.accepted and r_42.patch is not None
    assert r_42.patch.n_total_poles_welded == 2 and r_42.diagnostics["n_boundary_defects"] == 0

    r_tri = search_bridge_pattern("disc", [4, 5, 3])
    assert r_tri.accepted and r_tri.patch is not None
    assert r_tri.patch.n_total_poles_welded == 1

    r_pent = search_bridge_pattern("disc", [4, 3, 4, 3, 4])
    assert r_pent.accepted and r_pent.patch is not None
    assert r_pent.patch.n_total_poles_welded == 1

    r_hex = search_bridge_pattern("disc", [3, 2, 3, 3, 2, 3])
    assert r_hex.accepted and r_hex.patch is not None
    assert r_hex.patch.n_total_poles_welded == 2

    # Odd parity repair: 1 tri + neighbor request
    r_odd = search_bridge_pattern("disc", [4, 3, 3, 3])
    assert r_odd.accepted and r_odd.parity_status == "odd_1_tri"
    assert r_odd.patch is not None and r_odd.patch.n_tris == 1
    assert r_odd.neighbor_request is not None
    assert r_odd.neighbor_request["resulting_poles"] == 0  # +1 on side 2 -> (4,3,4,3) grid!
    _assert_valid_patch(r_odd.patch, [4, 3, 3, 3], expect_tris=1)

    # Decline gates
    d_genus = assess_gap_simplicity(topology_kind="disc", side_counts=[4, 4, 4, 4], genus=1)
    assert not d_genus.accepted and any("genus" in s for s in d_genus.reasons)

    d_sides = assess_gap_simplicity(topology_kind="disc", side_counts=[2] * 7)
    assert not d_sides.accepted and any("sides" in s for s in d_sides.reasons)

    d_large = assess_gap_simplicity(topology_kind="disc", side_counts=[4, 4, 4, 4], area_share=0.65)
    assert not d_large.accepted and any("too_large" in s for s in d_large.reasons)

    d_curved = assess_gap_simplicity(topology_kind="disc", side_counts=[4, 4, 4, 4], normal_spread_deg=150.0)
    assert not d_curved.accepted and any("too_curved" in s for s in d_curved.reasons)

    d_b3 = assess_gap_simplicity(topology_kind="annulus", side_counts=[12, 12], n_boundary_loops=3)
    assert not d_b3.accepted and any("boundary_loops" in s for s in d_b3.reasons)


def test_random_k_gons_100pct_valid() -> None:
    """Stress-test 125 random k-sided holes (k=2..6, side counts 1..12, even & odd)."""
    rng = np.random.default_rng(20261210)
    for k in range(2, 7):
        for _ in range(25):
            counts = rng.integers(1, 13, size=k).tolist()
            if k == 2 and sum(counts) < 3:
                counts = [2, 2]
            res = search_bridge_pattern("disc", counts)
            assert res.accepted and res.patch is not None, f"Failed on k={k} counts={counts}"
            exp_tris = 0 if sum(counts) % 2 == 0 else 1
            info = _assert_valid_patch(res.patch, counts, expect_tris=exp_tris)
            if exp_tris == 0:
                tmin = theoretical_min_poles_disc(counts)
                assert info["n_total_poles_welded"] >= tmin


def _make_sphere_tri_mesh(n_lat: int = 24, n_lon: int = 48, r: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    vs = [[0.0, 0.0, r]]
    for i in range(1, n_lat):
        phi = math.pi * i / n_lat
        for j in range(n_lon):
            th = 2.0 * math.pi * j / n_lon
            vs.append([r * math.sin(phi) * math.cos(th), r * math.sin(phi) * math.sin(th), r * math.cos(phi)])
    vs.append([0.0, 0.0, -r])
    V = np.asarray(vs, dtype=np.float64)
    F = []
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        F.append([0, 1 + j, 1 + jn])
    for i in range(n_lat - 2):
        r0 = 1 + i * n_lon
        r1 = 1 + (i + 1) * n_lon
        for j in range(n_lon):
            jn = (j + 1) % n_lon
            F.append([r0 + j, r1 + j, r1 + jn])
            F.append([r0 + j, r1 + jn, r0 + jn])
    bot = len(V) - 1
    rl = 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        jn = (j + 1) % n_lon
        F.append([rl + j, bot, rl + jn])
    return V, np.asarray(F, dtype=np.int64)


def test_embed_relax_sphere_and_cylinder_and_watertight_weld() -> None:
    # 1. Embed pentagon onto a curved spherical cap + relax onto sphere surface
    V_sph, F_sph = _make_sphere_tri_mesh(n_lat=28, n_lon=56, r=1.0)
    res_p = search_bridge_pattern("disc", [4, 3, 4, 3, 4])
    assert res_p.accepted and res_p.patch is not None
    patch = res_p.patch
    # Map 2D boundary chains onto northern spherical cap via stereographic-like projection
    r_cap = 0.55
    bnd_3d = []
    for ch in patch.side_chains:
        uv_c = patch.uv[ch] * r_cap
        z = np.sqrt(np.maximum(1.0 - uv_c[:, 0] ** 2 - uv_c[:, 1] ** 2, 0.05))
        pts = np.column_stack([uv_c[:, 0], uv_c[:, 1], z])
        pts /= np.linalg.norm(pts, axis=1, keepdims=True)
        bnd_3d.append(pts)
    emb = embed_and_relax_patch(patch, bnd_3d, V_sph, F_sph, n_iters=16)
    assert emb.metrics["n_flipped"] == 0
    assert emb.metrics["sj_mean"] > 0.75
    assert emb.metrics["vert_dist_max_rel"] < 0.005

    # 2. Embed unequal annulus (16 -> 12) onto a cylinder and weld with top/bottom solved rings + caps -> WATERTIGHT!
    n_z, n_th = 24, 48
    vs_c = []
    for iz in range(n_z + 1):
        z = -1.0 + 2.0 * iz / n_z
        for j in range(n_th):
            th = 2.0 * math.pi * j / n_th
            vs_c.append([math.cos(th), math.sin(th), z])
    V_cyl = np.asarray(vs_c, dtype=np.float64)
    F_cyl = []
    for iz in range(n_z):
        for j in range(n_th):
            jn = (j + 1) % n_th
            a, b = iz * n_th + j, iz * n_th + jn
            c, d = (iz + 1) * n_th + jn, (iz + 1) * n_th + j
            F_cyl.append([a, b, c])
            F_cyl.append([a, c, d])
    F_cyl = np.asarray(F_cyl, dtype=np.int64)

    # Bottom solved part: n=16 cylinder band z in [-1.0, -0.35] + grid cap at z=-1.0
    ang16 = 2.0 * math.pi * np.arange(16) / 16
    loop_bot_out = np.column_stack([np.cos(ang16), np.sin(ang16), np.full(16, -0.35)])
    loop_bot_end = np.column_stack([np.cos(ang16), np.sin(ang16), np.full(16, -1.0)])
    V_part1 = np.vstack([loop_bot_end, loop_bot_out])
    Q_part1 = [[k, (k + 1) % 16, 16 + (k + 1) % 16, 16 + k] for k in range(16)]
    cap1 = gen_circle_cap_grid(16)
    cap1_pts = np.column_stack([cap1.uv[:, 0], cap1.uv[:, 1], np.full(len(cap1.uv), -1.0)])
    # Match perimeter exactly to loop_bot_end
    perim1 = [v for ch in cap1.side_chains for v in ch[:-1]]
    ang_p1 = np.arctan2(cap1.uv[perim1, 1], cap1.uv[perim1, 0]) % (2.0 * math.pi)
    order1 = np.argsort(ang_p1)
    cap1_pts[np.array(perim1)[order1]] = loop_bot_end

    # Top solved part: n=12 cylinder band z in [0.35, 1.0] + grid cap at z=+1.0
    ang12 = 2.0 * math.pi * np.arange(12) / 12
    loop_top_in = np.column_stack([np.cos(ang12), np.sin(ang12), np.full(12, 0.35)])
    loop_top_end = np.column_stack([np.cos(ang12), np.sin(ang12), np.full(12, 1.0)])
    V_part2 = np.vstack([loop_top_in, loop_top_end])
    Q_part2 = [[k, (k + 1) % 12, 12 + (k + 1) % 12, 12 + k] for k in range(12)]
    cap2 = gen_circle_cap_grid(12)
    cap2_pts = np.column_stack([cap2.uv[:, 0], cap2.uv[:, 1], np.full(len(cap2.uv), 1.0)])
    perim2 = [v for ch in cap2.side_chains for v in ch[:-1]]
    ang_p2 = np.arctan2(cap2.uv[perim2, 1], cap2.uv[perim2, 0]) % (2.0 * math.pi)
    order2 = np.argsort(ang_p2)
    cap2_pts[np.array(perim2)[order2]] = loop_top_end

    # Bridge the z in [-0.35, +0.35] gap between n=16 and n=12!
    res_ann = search_bridge_pattern("annulus", [16, 12], target_rings=3)
    assert res_ann.accepted and res_ann.patch is not None
    emb_ann = embed_and_relax_patch(res_ann.patch, [loop_bot_out, loop_top_in], V_cyl, F_cyl, n_iters=18)
    assert emb_ann.metrics["n_flipped"] == 0
    assert emb_ann.metrics["sj_mean"] > 0.78

    # Weld ALL 5 pieces (bottom cap + bottom tube + bridge + top tube + top cap) -> 100% WATERTIGHT!
    V_w, F_w = weld_poly_meshes([
        (cap1_pts, cap1.faces),
        (V_part1, Q_part1),
        (emb_ann.V, emb_ann.faces),
        (V_part2, Q_part2),
        (cap2_pts, cap2.faces),
    ])
    rep = verify_welded_mesh(V_w, F_w)
    assert rep["watertight"], f"Expected watertight welded cylinder, got {rep}"
    assert rep["t_junctions"] == 0
    assert rep["boundary_edges"] == 0
    assert rep["nonmanifold_edges"] == 0
    assert rep["tris"] == 0 and rep["quad_share"] == 1.0
