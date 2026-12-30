#!/usr/bin/env python3
"""Master FYM-G2 benchmark & visual sheet generator.

Runs:
  (a) Synthetic unit cases for every pattern in PATTERN_CATALOG (planar + sphere + cylinder)
      with Blender `fill_grid` / `bridge_edge_loops` baselines on the exact same open-boundary holes.
  (b) 300 random k-sided holes (k=2..6, side counts 1..12): success rate, poles vs theoretical bound.
  (c) 4 REAL cross-lane joins:
      - Ring-lane forehead/snout mismatch on `crane_spot` & `armadillo` (vs K1 & QuadriFlow)
      - Template-head (`si-lincoln-life-mask`) explained region stitched to remeshed remainder
      - Function-search (`box_boss` r2) box + boss joined across the fillet band
      All scored via `fymesher bench-score` + Blender `bridge_edge_loops` baselines.
  Sheets (JPEG < 600 KB) saved under `out/bridge_v01/`.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BRIDGE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BRIDGE_DIR))

from embed import (  # noqa: E402
    SurfaceProjector,
    embed_and_relax_patch,
    evaluate_embedded_patch,
)
from patterns import (  # noqa: E402
    PatchMesh,
    analyze_patch_topology,
    canonical_polygon_boundary_uv,
    gen_circle_cap_grid,
)
from real_joins import (  # noqa: E402
    extract_open_rim_edge_coords,
    extract_pole_coords_by_val,
    run_fymesher_bench_score,
    run_ring_reducer_join,
    run_structure_box_boss_join,
    run_template_stitch_join,
)
from search import (  # noqa: E402
    assess_gap_simplicity,
    search_bridge_pattern,
    theoretical_min_poles_disc,
)
from weld import (  # noqa: E402
    load_obj_poly,
    save_obj_poly,
    verify_welded_mesh,
    weld_poly_meshes,
)


# ---------------------------------------------------------------------------
# Synthetic Reference Surface Builders (Plane, Sphere, Cylinder)
# ---------------------------------------------------------------------------

def make_plane_surface(half: float = 2.0, n: int = 24) -> tuple[np.ndarray, np.ndarray]:
    xs = np.linspace(-half, half, n + 1)
    ys = np.linspace(-half, half, n + 1)
    verts = [[float(x), float(y), 0.0] for y in ys for x in xs]
    tris = []
    for j in range(n):
        for i in range(n):
            a = j * (n + 1) + i
            b = a + 1
            c = a + (n + 1) + 1
            d = a + (n + 1)
            tris.append([a, b, c])
            tris.append([a, c, d])
    return np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.int64)


def make_sphere_surface(r: float = 1.0, n_lat: int = 36, n_lon: int = 72) -> tuple[np.ndarray, np.ndarray]:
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
        F.append([0, 1 + j, 1 + (j + 1) % n_lon])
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
        F.append([rl + j, bot, rl + (j + 1) % n_lon])
    return V, np.asarray(F, dtype=np.int64)


def make_cylinder_surface(r: float = 1.0, half_z: float = 1.2, n_z: int = 32, n_th: int = 64) -> tuple[np.ndarray, np.ndarray]:
    vs = []
    for iz in range(n_z + 1):
        z = -half_z + 2.0 * half_z * iz / n_z
        for j in range(n_th):
            th = 2.0 * math.pi * j / n_th
            vs.append([r * math.cos(th), r * math.sin(th), z])
    V = np.asarray(vs, dtype=np.float64)
    F = []
    for iz in range(n_z):
        for j in range(n_th):
            jn = (j + 1) % n_th
            a, b = iz * n_th + j, iz * n_th + jn
            c, d = (iz + 1) * n_th + jn, (iz + 1) * n_th + j
            F.append([a, b, c])
            F.append([a, c, d])
    return V, np.asarray(F, dtype=np.int64)


def _map_uv_to_surface(uv: np.ndarray, surf_kind: str) -> np.ndarray:
    """Map canonical 2D UV in [-1, 1]^2 smoothly onto plane, sphere cap, or cylinder wall."""
    if surf_kind == "planar":
        return np.column_stack([uv[:, 0], uv[:, 1], np.zeros(len(uv))])
    if surf_kind == "sphere":
        s = 0.58 * uv
        z = np.sqrt(np.maximum(1.0 - s[:, 0] ** 2 - s[:, 1] ** 2, 0.08))
        pts = np.column_stack([s[:, 0], s[:, 1], z])
        return pts / np.linalg.norm(pts, axis=1, keepdims=True)
    if surf_kind == "cylinder_patch":
        # Wrap x in [-1,1] -> theta in [-0.75, +0.75] rad, y in [-1,1] -> z in [-0.7, +0.7]
        th = 0.72 * uv[:, 0]
        z = 0.65 * uv[:, 1]
        return np.column_stack([np.cos(th), np.sin(th), z])
    raise ValueError(surf_kind)


def _build_disc_collar_host(
    boundary_pts_3d: list[np.ndarray],
    surf_kind: str,
    surf_V: np.ndarray,
    surf_F: np.ndarray,
    collar_scale: float = 0.35,
) -> tuple[np.ndarray, list[list[int]]]:
    """Build a 1-ring solved quad collar OUTSIDE a disc hole so Blender `fill_grid` has a real host mesh."""
    loop_pts = np.vstack([pts[:-1] for pts in boundary_pts_3d])
    L = len(loop_pts)
    cent = loop_pts.mean(axis=0)
    proj = SurfaceProjector(surf_V, surf_F)
    outer_pts = np.zeros_like(loop_pts)
    for i in range(L):
        p = loop_pts[i]
        d = p - cent
        dl = float(np.linalg.norm(d))
        outer_pts[i] = p + collar_scale * (d / max(dl, 1e-8))
    outer_pts, _, _ = proj.project(outer_pts)
    V_host = np.vstack([loop_pts, outer_pts])
    Q_host = []
    # Inner hole runs CCW (0->1->...->L-1), so outer collar faces must traverse inner edge CW (k+1 -> k)!
    for k in range(L):
        kn = (k + 1) % L
        Q_host.append([k, L + k, L + kn, kn])
    return V_host, Q_host


def _build_annulus_host_cylinder(
    n_out: int,
    n_in: int,
    z_bot: float = -0.35,
    z_top: float = 0.35,
    z_outer_ext: float = 0.85,
) -> tuple[np.ndarray, list[list[int]], np.ndarray, np.ndarray]:
    """Build upper & lower solved cylinder bands leaving an open annulus gap z in [z_bot, z_top]."""
    ang_o = 2.0 * math.pi * np.arange(n_out) / n_out
    ang_i = 2.0 * math.pi * np.arange(n_in) / n_in
    l_bot_rim = np.column_stack([np.cos(ang_o), np.sin(ang_o), np.full(n_out, z_bot)])
    l_bot_end = np.column_stack([np.cos(ang_o), np.sin(ang_o), np.full(n_out, -z_outer_ext)])
    l_top_rim = np.column_stack([np.cos(ang_i), np.sin(ang_i), np.full(n_in, z_top)])
    l_top_end = np.column_stack([np.cos(ang_i), np.sin(ang_i), np.full(n_in, z_outer_ext)])

    V1 = np.vstack([l_bot_end, l_bot_rim])
    Q1 = [[k, (k + 1) % n_out, n_out + (k + 1) % n_out, n_out + k] for k in range(n_out)]
    V2 = np.vstack([l_top_rim, l_top_end])
    Q2 = [[k, (k + 1) % n_in, n_in + (k + 1) % n_in, n_in + k] for k in range(n_in)]
    V_host, Q_host = weld_poly_meshes([(V1, Q1), (V2, Q2)], tol=1e-7, harmonize_orientation=False)
    return V_host, Q_host, l_bot_rim, l_top_rim


def _build_annulus_host_planar(
    n_out: int,
    n_in: int,
    r_out: float = 1.0,
    r_in: float = 0.45,
) -> tuple[np.ndarray, list[list[int]], np.ndarray, np.ndarray]:
    ang_o = 2.0 * math.pi * np.arange(n_out) / n_out
    ang_i = 2.0 * math.pi * np.arange(n_in) / n_in
    p_out = np.column_stack([r_out * np.cos(ang_o), r_out * np.sin(ang_o), np.zeros(n_out)])
    p_out2 = np.column_stack([1.35 * r_out * np.cos(ang_o), 1.35 * r_out * np.sin(ang_o), np.zeros(n_out)])
    p_in = np.column_stack([r_in * np.cos(ang_i), r_in * np.sin(ang_i), np.zeros(n_in)])
    p_in2 = np.column_stack([0.68 * r_in * np.cos(ang_i), 0.68 * r_in * np.sin(ang_i), np.zeros(n_in)])
    V1 = np.vstack([p_out, p_out2])
    Q1 = [[k, n_out + k, n_out + (k + 1) % n_out, (k + 1) % n_out] for k in range(n_out)]
    V2 = np.vstack([p_in2, p_in])
    Q2 = [[k, n_in + k, n_in + (k + 1) % n_in, (k + 1) % n_in] for k in range(n_in)]
    V_host, Q_host = weld_poly_meshes([(V1, Q1), (V2, Q2)], tol=1e-7, harmonize_orientation=False)
    return V_host, Q_host, p_out, p_in


def _build_circle_in_grid_host_planar(
    frame_sides: tuple[int, int, int, int],
    n_circle: int,
    r_circle: float = 0.42,
) -> tuple[np.ndarray, list[list[int]], list[np.ndarray]]:
    """Build planar outer square collar + inner circular boss collar leaving circle-in-grid gap open."""
    sq_c = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]], dtype=np.float64)
    side_pts: list[np.ndarray] = []
    outer_loop_2d = []
    for s, ns in enumerate(frame_sides):
        p0, p1 = sq_c[s], sq_c[(s + 1) % 4]
        pts_2d = np.array([(1.0 - j / ns) * p0 + (j / ns) * p1 for j in range(ns + 1)])
        side_pts.append(np.column_stack([pts_2d, np.zeros(ns + 1)]))
        outer_loop_2d.extend(pts_2d[:-1].tolist())
    outer_arr = np.asarray(outer_loop_2d, dtype=np.float64)
    n_o = len(outer_arr)
    outer_ext = outer_arr * 1.35
    V_out = np.vstack([
        np.column_stack([outer_arr, np.zeros(n_o)]),
        np.column_stack([outer_ext, np.zeros(n_o)]),
    ])
    Q_out = [[k, n_o + k, n_o + (k + 1) % n_o, (k + 1) % n_o] for k in range(n_o)]

    ang_c = -0.75 * math.pi + 2.0 * math.pi * np.arange(n_circle) / n_circle
    in_pts = np.column_stack([r_circle * np.cos(ang_c), r_circle * np.sin(ang_c), np.zeros(n_circle)])
    in_up = np.column_stack([r_circle * np.cos(ang_c), r_circle * np.sin(ang_c), np.full(n_circle, 0.25)])
    V_in = np.vstack([in_pts, in_up])
    Q_in = [[k, (k + 1) % n_circle, n_circle + (k + 1) % n_circle, n_circle + k] for k in range(n_circle)]
    V_host, Q_host = weld_poly_meshes([(V_out, Q_out), (V_in, Q_in)], tol=1e-7, harmonize_orientation=False)
    return V_host, Q_host, side_pts + [in_pts]


# ---------------------------------------------------------------------------
# Blender Worker Invocation (strictly inside `orch-res run blender -- timeout`)
# ---------------------------------------------------------------------------

def run_blender_batch(mode: str, jobs: list[dict[str, Any]], work_dir: Path, tag: str) -> list[dict[str, Any]]:
    manifest = work_dir / f"blender_{mode}_{tag}_manifest.json"
    out_json = work_dir / f"blender_{mode}_{tag}_out.json"
    manifest.write_text(json.dumps(jobs, indent=2), encoding="utf-8")
    cmd = [
        "orch-res", "run", "blender", "--",
        "timeout", "-s", "KILL", "900",
        "blender", "-b", "--factory-startup", "--python-exit-code", "1",
        "-P", str(BRIDGE_DIR / "blender_baseline.py"),
        "--", "--mode", mode, "--manifest", str(manifest), "--out-json", str(out_json),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not out_json.exists():
        raise RuntimeError(
            f"Blender {mode} batch ({tag}) failed rc={res.returncode}:\n{(res.stderr or res.stdout)[-1000:]}"
        )
    return json.loads(out_json.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Test (a): Synthetic Unit Cases (Every Pattern x Planar / Sphere / Cylinder)
# ---------------------------------------------------------------------------

def run_synthetic_suite(work_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Run synthetic unit tests for every pattern on plane, sphere, and cylinder.

    Returns (rows, blender_fill_jobs, sheet_candidates).
    """
    syn_dir = work_dir / "synthetic"
    syn_dir.mkdir(parents=True, exist_ok=True)

    V_plane, F_plane = make_plane_surface()
    V_sph, F_sph = make_sphere_surface()
    V_cyl, F_cyl = make_cylinder_surface()
    surf_map = {
        "planar": (V_plane, F_plane),
        "sphere": (V_sph, F_sph),
        "cylinder_patch": (V_cyl, F_cyl),
        "cylinder_annulus": (V_cyl, F_cyl),
    }

    # Comprehensive test matrix covering every pattern in the vocabulary + decline gates
    cases: list[dict[str, Any]] = [
        {"id": "grid_4_planar", "kind": "disc", "sides": [4, 3, 4, 3], "surf": "planar", "expected_pattern": "grid_4", "expected_poles": 0},
        {"id": "grid_4_sphere", "kind": "disc", "sides": [4, 4, 4, 4], "surf": "sphere", "expected_pattern": "grid_4", "expected_poles": 0},
        {"id": "reduce_3to1_planar", "kind": "disc", "sides": [3, 2, 1, 2], "surf": "planar", "expected_pattern": "reduce_3_to_1", "expected_poles": 4},
        {"id": "reduce_3to1_cyl", "kind": "disc", "sides": [3, 3, 1, 3], "surf": "cylinder_patch", "expected_pattern": "reduce_3_to_1_minpole", "expected_poles": 2},
        {"id": "reduce_4to2_planar", "kind": "disc", "sides": [4, 3, 2, 3], "surf": "planar", "expected_pattern": "reduce_4_to_2", "expected_poles": 2},
        {"id": "reduce_4to2_cyl", "kind": "disc", "sides": [4, 3, 2, 3], "surf": "cylinder_patch", "expected_pattern": "reduce_4_to_2", "expected_poles": 2},
        {"id": "reduce_5to3_planar", "kind": "disc", "sides": [5, 3, 3, 3], "surf": "planar", "expected_pattern": "reduce_5_to_3_minpole", "expected_poles": 2},
        {"id": "reduce_2to1_quad_planar", "kind": "disc", "sides": [2, 1, 1, 2], "surf": "planar", "expected_pattern": "reduce_2_to_1_quad", "expected_poles": 2},
        {"id": "reduce_2to1_tri_odd_planar", "kind": "disc", "sides": [2, 2, 1, 2], "surf": "planar", "expected_pattern": "odd_1_tri", "expected_poles": None},
        {"id": "lens_2_sphere", "kind": "disc", "sides": [4, 4], "surf": "sphere", "expected_pattern": "lens_2", "expected_poles": 2},
        {"id": "tri_3_0_planar", "kind": "disc", "sides": [4, 5, 3], "surf": "planar", "expected_pattern": "tri_3_0", "expected_poles": 1},
        {"id": "tri_3_0_sphere", "kind": "disc", "sides": [4, 5, 3], "surf": "sphere", "expected_pattern": "tri_3_0", "expected_poles": 1},
        {"id": "pent_5_0_planar", "kind": "disc", "sides": [4, 3, 4, 3, 4], "surf": "planar", "expected_pattern": "pent_5_0", "expected_poles": 1},
        {"id": "pent_5_0_sphere", "kind": "disc", "sides": [4, 3, 4, 3, 4], "surf": "sphere", "expected_pattern": "pent_5_0", "expected_poles": 1},
        {"id": "hex_6_2pole_planar", "kind": "disc", "sides": [3, 2, 2, 3, 2, 2], "surf": "planar", "expected_pattern": "hex_6_2pole", "expected_poles": 2},
        {"id": "hex_6_2pole_sphere", "kind": "disc", "sides": [3, 2, 2, 3, 2, 2], "surf": "sphere", "expected_pattern": "hex_6_2pole", "expected_poles": 2},
        {"id": "annulus_equal_cyl", "kind": "annulus", "sides": [12, 12], "surf": "cylinder_annulus", "expected_pattern": "annulus_equal", "expected_poles": 0},
        {"id": "annulus_reduced_planar", "kind": "annulus", "sides": [16, 12], "surf": "planar", "expected_pattern": "annulus_reduced", "expected_poles": 4},
        {"id": "annulus_reduced_cyl", "kind": "annulus", "sides": [16, 12], "surf": "cylinder_annulus", "expected_pattern": "annulus_reduced", "expected_poles": 4},
        {"id": "annulus_odd_cyl", "kind": "annulus", "sides": [15, 12], "surf": "cylinder_annulus", "expected_pattern": "annulus_reduced", "expected_poles": None},
        {"id": "circle_in_grid_planar", "kind": "circle_in_grid", "sides": [3, 3, 3, 3, 16], "surf": "planar", "expected_pattern": "circle_in_grid", "expected_poles": 8},
        {"id": "circle_cap_cyl", "kind": "circle_cap", "sides": [12], "surf": "planar", "expected_pattern": "circle_cap_grid", "expected_poles": 4},
    ]

    rows: list[dict[str, Any]] = []
    blender_jobs: list[dict[str, Any]] = []
    sheet_items: list[dict[str, Any]] = []

    for c in cases:
        cid = c["id"]
        kind = c["kind"]
        surf_kind = c["surf"]
        V_ref, F_ref = surf_map[surf_kind]
        t0 = time.time()

        if kind == "circle_cap":
            n_c = c["sides"][0]
            patch = gen_circle_cap_grid(n_c, outer_rings=1)
            bnd_3d = [_map_uv_to_surface(patch.uv[ch], "planar") for ch in patch.side_chains]
            emb = embed_and_relax_patch(patch, bnd_3d, V_ref, F_ref, n_iters=16)
            V_host, Q_host = _build_disc_collar_host(bnd_3d, "planar", V_ref, F_ref)
            V_full, F_full = weld_poly_meshes([(V_host, Q_host), (emb.V, emb.faces)], tol=1e-6)
            fill_op = "grid_fill"
            parity_status = "even_all_quad"
            neighbor_req = None
            pat_name = patch.pattern_name
            poles_welded = patch.n_total_poles_welded
            t_min = 4
            cuts = 1
        elif kind == "disc":
            sres = search_bridge_pattern("disc", c["sides"])
            assert sres.accepted and sres.patch is not None
            patch = sres.patch
            bnd_3d = [_map_uv_to_surface(patch.uv[ch], surf_kind) for ch in patch.side_chains]
            emb = embed_and_relax_patch(patch, bnd_3d, V_ref, F_ref, n_iters=20)
            V_host, Q_host = _build_disc_collar_host(bnd_3d, surf_kind, V_ref, F_ref)
            V_full, F_full = weld_poly_meshes([(V_host, Q_host), (emb.V, emb.faces)], tol=1e-6)
            fill_op = "grid_fill"
            parity_status = sres.parity_status
            neighbor_req = sres.neighbor_request
            pat_name = patch.pattern_name
            poles_welded = patch.n_total_poles_welded
            t_min = sres.theoretical_min_poles
            cuts = 1
        elif kind == "annulus":
            n_out, n_in = c["sides"]
            sres = search_bridge_pattern("annulus", [n_out, n_in], target_rings=3)
            assert sres.accepted and sres.patch is not None
            patch = sres.patch
            if surf_kind == "cylinder_annulus":
                V_host, Q_host, p_out, p_in = _build_annulus_host_cylinder(n_out, n_in)
            else:
                V_host, Q_host, p_out, p_in = _build_annulus_host_planar(n_out, n_in)
            emb = embed_and_relax_patch(patch, [p_out, p_in], V_ref, F_ref, n_iters=20)
            V_full, F_full = weld_poly_meshes([(V_host, Q_host), (emb.V, emb.faces)], tol=1e-6)
            fill_op = "bridge_loops"
            parity_status = sres.parity_status
            neighbor_req = sres.neighbor_request
            pat_name = patch.pattern_name
            poles_welded = patch.n_total_poles_welded
            t_min = sres.theoretical_min_poles
            cuts = 2
        elif kind == "circle_in_grid":
            sres = search_bridge_pattern("circle_in_grid", c["sides"], target_rings=3)
            assert sres.accepted and sres.patch is not None
            patch = sres.patch
            V_host, Q_host, bnd_3d = _build_circle_in_grid_host_planar(tuple(c["sides"][:4]), c["sides"][4])
            emb = embed_and_relax_patch(patch, bnd_3d, V_ref, F_ref, n_iters=20)
            V_full, F_full = weld_poly_meshes([(V_host, Q_host), (emb.V, emb.faces)], tol=1e-6)
            fill_op = "bridge_loops"
            parity_status = sres.parity_status
            neighbor_req = sres.neighbor_request
            pat_name = patch.pattern_name
            poles_welded = patch.n_total_poles_welded
            t_min = sres.theoretical_min_poles
            cuts = 2
        else:
            raise ValueError(kind)

        wall_s = round(time.time() - t0, 3)
        rep_full = verify_welded_mesh(V_full, F_full)

        host_obj = syn_dir / f"{cid}_gap_before.obj"
        patch_obj = syn_dir / f"{cid}_our_patch.obj"
        full_obj = syn_dir / f"{cid}_our_full.obj"
        bl_full_obj = syn_dir / f"{cid}_blender_full.obj"
        bl_patch_obj = syn_dir / f"{cid}_blender_patch.obj"
        save_obj_poly(host_obj, V_host, Q_host)
        save_obj_poly(patch_obj, emb.V, emb.faces)
        save_obj_poly(full_obj, V_full, F_full)

        # For Blender `grid_fill` / `bridge_loops`, specify ONLY the inner gap boundary vertices!
        if kind in ("disc", "circle_cap"):
            gap_v_indices = list(range(sum(c["sides"]) if kind == "disc" else c["sides"][0]))
        elif kind == "annulus":
            # Inner gap vertices sit at z_bot/z_top (cylinder) or r_out/r_in (planar)
            n_out, n_in = c["sides"]
            gap_v_indices = []
            for vi, pt in enumerate(V_host):
                if surf_kind == "cylinder_annulus":
                    if abs(abs(pt[2]) - 0.35) < 0.05:
                        gap_v_indices.append(vi)
                else:
                    rad = math.hypot(pt[0], pt[1])
                    if abs(rad - 1.0) < 0.05 or abs(rad - 0.45) < 0.05:
                        gap_v_indices.append(vi)
        else:  # circle_in_grid
            gap_v_indices = []
            for vi, pt in enumerate(V_host):
                if abs(pt[2]) < 1e-4 and (max(abs(pt[0]), abs(pt[1])) < 1.05):
                    gap_v_indices.append(vi)

        blender_jobs.append({
            "id": cid,
            "in_obj": str(host_obj),
            "out_obj": str(bl_full_obj),
            "out_patch_obj": str(bl_patch_obj),
            "fill_op": fill_op,
            "cuts": cuts,
            "gap_boundary_verts": gap_v_indices,
        })

        # Extract pole coordinates (val-3 and val-5+) inside the welded patch
        all_p3, all_p5 = extract_pole_coords_by_val(V_full, F_full)
        # Filter rim edges ONLY for the inner gap boundary
        gap_v_set = set(gap_v_indices)
        rim_all = extract_open_rim_edge_coords(V_host, Q_host)
        # Keep only open edges whose endpoints are in gap_v_set
        undir_h: dict[tuple[int, int], int] = {}
        for q in Q_host:
            for i in range(4):
                a, b = q[i], q[(i + 1) % 4]
                ek = (a, b) if a < b else (b, a)
                undir_h[ek] = undir_h.get(ek, 0) + 1
        gap_rim_edges = [
            (V_host[a].tolist(), V_host[b].tolist())
            for (a, b), cnt in undir_h.items()
            if cnt == 1 and a in gap_v_set and b in gap_v_set
        ]

        row = {
            "id": cid,
            "kind": kind,
            "sides": str(c["sides"]),
            "surface": surf_kind,
            "pattern": pat_name,
            "parity": parity_status,
            "quads": emb.metrics["quads"],
            "tris": emb.metrics["tris"],
            "poles_welded": poles_welded,
            "expected_poles": c["expected_poles"],
            "n_flipped": emb.metrics["n_flipped"],
            "sj_mean": emb.metrics["sj_mean"],
            "sj_min": emb.metrics["sj_min"],
            "vert_dist_max_rel": emb.metrics["vert_dist_max_rel"],
            "t_junctions": rep_full["t_junctions"],
            "nonmanifold": rep_full["nonmanifold_edges"],
            "wall_s": wall_s,
            "neighbor_req": json.dumps(neighbor_req) if neighbor_req else "",
        }
        rows.append(row)
        sheet_items.append({
            "id": cid,
            "row": row,
            "host_obj": str(host_obj),
            "our_patch_obj": str(patch_obj),
            "bl_patch_obj": str(bl_patch_obj),
            "bl_full_obj": str(bl_full_obj),
            "rim_edges": gap_rim_edges,
            "poles_val3": all_p3,
            "poles_val5": all_p5,
            "surf_kind": surf_kind,
        })

    # Also test 4 decline gates explicitly
    declines = [
        ("decline_genus1", assess_gap_simplicity(topology_kind="disc", side_counts=[4, 4, 4, 4], genus=1)),
        ("decline_7sides", assess_gap_simplicity(topology_kind="disc", side_counts=[2] * 7)),
        ("decline_large_area", assess_gap_simplicity(topology_kind="disc", side_counts=[4, 4, 4, 4], area_share=0.65)),
        ("decline_high_curv", assess_gap_simplicity(topology_kind="disc", side_counts=[4, 4, 4, 4], normal_spread_deg=145.0)),
    ]
    for did, drep in declines:
        assert not drep.accepted
        rows.append({
            "id": did,
            "kind": "decline_gate",
            "sides": str(drep.metrics["side_counts"]),
            "surface": "gate",
            "pattern": f"DECLINED:{drep.reasons[0]}",
            "parity": "declined",
            "quads": 0, "tris": 0, "poles_welded": 0, "expected_poles": 0,
            "n_flipped": 0, "sj_mean": 0.0, "sj_min": 0.0, "vert_dist_max_rel": 0.0,
            "t_junctions": 0, "nonmanifold": 0, "wall_s": 0.0,
            "neighbor_req": drep.route_fallback or "",
        })

    return rows, blender_jobs, sheet_items


# ---------------------------------------------------------------------------
# Test (b): 300 Random k-Sided Holes (k = 2..6, sides 1..12)
# ---------------------------------------------------------------------------

def run_random_kgon_suite(n_per_k: int = 60, seed: int = 20261210) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    per_k: dict[str, Any] = {}
    all_total = all_ok = 0

    for k in range(2, 7):
        t0 = time.time()
        n_even = n_odd = ok_even = ok_odd = exact_opt = 0
        poles_list: list[int] = []
        tmin_list: list[int] = []
        excess_list: list[int] = []
        sj_means: list[float] = []
        sj_mins: list[float] = []
        flipped_total = 0
        pattern_counts: dict[str, int] = {}

        for _ in range(n_per_k):
            counts = rng.integers(1, 13, size=k).tolist()
            if k == 2 and sum(counts) < 3:
                counts = [2, 2]
            res = search_bridge_pattern("disc", counts)
            all_total += 1
            is_even = (sum(counts) % 2 == 0)
            if is_even:
                n_even += 1
            else:
                n_odd += 1

            if res.accepted and res.patch is not None:
                info = analyze_patch_topology(res.patch)
                valid = (
                    res.patch.side_counts == counts
                    and info["nonmanifold_edges"] == 0
                    and info["duplicate_directed"] == 0
                    and info["n_flipped_2d"] == 0
                    and info["tris"] == (0 if is_even else 1)
                )
                if valid:
                    all_ok += 1
                    if is_even:
                        ok_even += 1
                        tmin = theoretical_min_poles_disc(counts)
                        p_got = info["n_total_poles_welded"]
                        poles_list.append(p_got)
                        tmin_list.append(tmin)
                        excess_list.append(p_got - tmin)
                        if p_got == tmin:
                            exact_opt += 1
                    else:
                        ok_odd += 1
                    sj_means.append(info["mean_sj_2d"])
                    sj_mins.append(info["min_sj_2d"])
                    flipped_total += info["n_flipped_2d"]
                    pn = res.patch.pattern_name.split("+")[0]
                    pattern_counts[pn] = pattern_counts.get(pn, 0) + 1

        dt = time.time() - t0
        per_k[str(k)] = {
            "k": k,
            "n_trials": n_per_k,
            "n_even": n_even,
            "n_odd": n_odd,
            "success_even": f"{ok_even}/{n_even}",
            "success_odd_1tri": f"{ok_odd}/{n_odd}",
            "success_rate": round((ok_even + ok_odd) / n_per_k, 4),
            "even_poles_mean": round(float(np.mean(poles_list)), 2) if poles_list else 0.0,
            "even_tmin_mean": round(float(np.mean(tmin_list)), 2) if tmin_list else 0.0,
            "even_poles_excess_med": round(float(np.median(excess_list)), 2) if excess_list else 0.0,
            "even_exact_opt_rate": round(exact_opt / max(n_even, 1), 3),
            "sj_2d_mean": round(float(np.mean(sj_means)), 3) if sj_means else 0.0,
            "sj_2d_min_p05": round(float(np.percentile(sj_mins, 5.0)), 3) if sj_mins else 0.0,
            "flipped_2d_total": flipped_total,
            "mean_ms": round(1000.0 * dt / n_per_k, 1),
            "top_patterns": dict(sorted(pattern_counts.items(), key=lambda kv: -kv[1])[:4]),
        }
        print(
            f"[Test b] k={k}: ok={ok_even+ok_odd}/{n_per_k} (even {ok_even}/{n_even}, odd-1tri {ok_odd}/{n_odd}), "
            f"poles={per_k[str(k)]['even_poles_mean']} vs tmin={per_k[str(k)]['even_tmin_mean']} "
            f"(exact-opt {100*per_k[str(k)]['even_exact_opt_rate']:.1f}%), SJ={per_k[str(k)]['sj_2d_mean']}, "
            f"{per_k[str(k)]['mean_ms']}ms/patch",
            flush=True,
        )

    return {
        "n_total": all_total,
        "n_success": all_ok,
        "overall_success_rate": round(all_ok / max(all_total, 1), 4),
        "per_k": per_k,
    }


# ---------------------------------------------------------------------------
# Sheet Composer (3-panel rows -> JPEG < 600 KB)
# ---------------------------------------------------------------------------

def _load_font(size: int) -> ImageFont.ImageFont:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def compose_3panel_sheet(
    title: str,
    subtitle: str,
    rows_spec: list[dict[str, Any]],
    out_jpg: Path,
    tile_sz: int = 380,
) -> Path:
    """Stitch 3-panel rows (Gap Before | Our Bridge Fill + Poles | Blender Fill) into a crisp JPEG < 600 KB."""
    pad = 12
    hdr_h = 62
    col_hdr_h = 28
    row_lbl_h = 34
    n_rows = len(rows_spec)
    W = 3 * tile_sz + 4 * pad
    H = hdr_h + col_hdr_h + n_rows * (tile_sz + row_lbl_h + pad) + pad

    img = Image.new("RGB", (W, H), (246, 247, 249))
    draw = ImageDraw.Draw(img)
    f_title = _load_font(19)
    f_sub = _load_font(13)
    f_col = _load_font(14)
    f_lbl = _load_font(12)

    draw.rectangle([0, 0, W, hdr_h], fill=(28, 34, 44))
    draw.text((pad, 10), title, fill=(255, 255, 255), font=f_title)
    draw.text((pad, 37), subtitle, fill=(195, 208, 222), font=f_sub)

    col_titles = [
        "1. Gap Before (open rim in red)",
        "2. Our Bridge Fill (blue=val3, red=val5, gold=tri)",
        "3. Blender Fill (grid_fill / bridge_loops)",
    ]
    for ci, ct in enumerate(col_titles):
        x0 = pad + ci * (tile_sz + pad)
        draw.text((x0 + 4, hdr_h + 6), ct, fill=(32, 38, 48), font=f_col)

    y_cur = hdr_h + col_hdr_h
    for r in rows_spec:
        for ci, key in enumerate(("png_before", "png_ours", "png_blender")):
            x0 = pad + ci * (tile_sz + pad)
            p_png = r.get(key)
            if p_png and Path(p_png).exists():
                tile = Image.open(p_png).convert("RGB").resize((tile_sz, tile_sz), Image.Resampling.LANCZOS)
                img.paste(tile, (x0, y_cur))
            else:
                draw.rectangle([x0, y_cur, x0 + tile_sz, y_cur + tile_sz], fill=(228, 222, 222))
                msg = r.get("blender_fail_msg", "CANCELLED / FAILED") if ci == 2 else "N/A"
                draw.text((x0 + 18, y_cur + tile_sz // 2 - 12), msg[:42], fill=(165, 32, 32), font=f_col)
            draw.rectangle([x0, y_cur, x0 + tile_sz, y_cur + tile_sz], outline=(185, 192, 200), width=1)
        # Row metrics bar
        y_txt = y_cur + tile_sz + 4
        draw.text((pad, y_txt), r["caption_line1"][:145], fill=(24, 30, 40), font=f_lbl)
        if r.get("caption_line2"):
            draw.text((pad, y_txt + 15), r["caption_line2"][:145], fill=(64, 74, 88), font=f_lbl)
        y_cur += tile_sz + row_lbl_h + pad

    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    # Save JPEG guaranteed < 600 KB
    for q in (88, 80, 72, 64):
        img.save(out_jpg, format="JPEG", quality=q, optimize=True)
        if out_jpg.stat().st_size < 590_000:
            break
    return out_jpg


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Run full FYM-G2 bridge solver benchmark & render sheets.")
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[3] / "out/bridge_v01")
    ap.add_argument("--fymesher-bin", type=Path, required=True)
    ap.add_argument("--random-per-k", type=int, default=60)
    ap.add_argument("--samples", type=int, default=100000)
    args = ap.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tiles_dir = args.work_dir / "tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)

    # 1. Test (a): Synthetic unit cases
    print("\n=== TEST (a): Synthetic Unit Cases ===", flush=True)
    syn_rows, syn_bl_jobs, syn_sheet_items = run_synthetic_suite(args.work_dir)
    syn_bl_res = run_blender_batch("fill", syn_bl_jobs, args.work_dir, "synth")
    syn_bl_map = {r["id"]: r for r in syn_bl_res}
    for row in syn_rows:
        br = syn_bl_map.get(row["id"])
        if br is None:
            row["blender_status"] = "-"
            row["blender_quads"] = 0
            row["blender_tris"] = 0
            row["blender_sj_mean"] = 0.0
            continue
        row["blender_status"] = br["status"]
        row["blender_quads"] = br["added_quads"]
        row["blender_tris"] = br["added_tris"]
        if br["status"] == "ok" and br.get("out_patch_obj") and Path(br["out_patch_obj"]).exists():
            bv, bf = load_obj_poly(br["out_patch_obj"])
            rep_b = verify_welded_mesh(bv, bf)
            row["blender_sj_mean"] = rep_b["sj_mean"]
            row["blender_poles"] = rep_b["irregular_interior"]
        else:
            row["blender_sj_mean"] = 0.0
            row["blender_poles"] = 0
        print(
            f"  {row['id']:26s} | ours: {row['pattern']:22s} Q={row['quads']:3d} T={row['tris']} "
            f"poles={row['poles_welded']:2d} SJ={row['sj_mean']:.3f} flip={row['n_flipped']} | "
            f"Blender({br['fill_op']}): {br['status']:9s} Q={br['added_quads']:3d} T={br['added_tris']} SJ={row['blender_sj_mean']:.3f}",
            flush=True,
        )

    # 2. Test (b): 300 Random k-sided holes
    print("\n=== TEST (b): Random k-Sided Holes (k=2..6, 1..12) ===", flush=True)
    rand_summary = run_random_kgon_suite(n_per_k=args.random_per_k)

    # 3. Test (c): 4 Real Cross-Lane Joins
    print("\n=== TEST (c): Real Cross-Lane Joins ===", flush=True)
    real_dir = args.work_dir / "real"
    real_results: list[dict[str, Any]] = []

    print("  -> Running Real Join 1a: Ring-lane reducers on crane_spot...", flush=True)
    real_results.append(run_ring_reducer_join("crane_spot", args.fymesher_bin, real_dir / "rings_crane_spot", samples=args.samples))

    print("  -> Running Real Join 1b: Ring-lane reducers on armadillo...", flush=True)
    real_results.append(run_ring_reducer_join("armadillo", args.fymesher_bin, real_dir / "rings_armadillo", samples=args.samples))

    print("  -> Running Real Join 2: Template head stitch on si-lincoln-life-mask...", flush=True)
    real_results.append(run_template_stitch_join(args.fymesher_bin, real_dir / "template_lincoln", samples=args.samples))

    print("  -> Running Real Join 3: Function-search box + boss fillet join...", flush=True)
    real_results.append(run_structure_box_boss_join(args.fymesher_bin, real_dir / "structure_box_boss", samples=args.samples))

    # Run Blender `bridge_edge_loops` baseline on ALL 4 real open-gap host meshes!
    real_bl_jobs = []
    for rr in real_results:
        rid = rr["id"]
        bl_full = real_dir / rid / f"{rid}_blender_full.obj"
        bl_patch = real_dir / rid / f"{rid}_blender_patch.obj"
        real_bl_jobs.append({
            "id": rid,
            "in_obj": rr["gap_before_obj"],
            "out_obj": str(bl_full),
            "out_patch_obj": str(bl_patch),
            "fill_op": rr["fill_op"],
            "cuts": rr["blender_cuts"],
        })
    real_bl_res = run_blender_batch("fill", real_bl_jobs, args.work_dir, "real")
    real_bl_map = {r["id"]: r for r in real_bl_res}

    for rr in real_results:
        rid = rr["id"]
        br = real_bl_map[rid]
        rr["blender_fill"] = br
        if br["status"] == "ok" and Path(br["out_obj"]).exists():
            bv, bf = load_obj_poly(br["out_obj"])
            rr["blender_verify"] = {k: v for k, v in verify_welded_mesh(bv, bf).items() if k != "pole_indices"}
            bs_bl = run_fymesher_bench_score(args.fymesher_bin, Path(rr["ref_obj"]), Path(br["out_obj"]), samples=args.samples)
            rr["blender_bench"] = bs_bl["metrics"]
        else:
            rr["blender_verify"] = {}
            rr["blender_bench"] = {}
        print(
            f"  [{rid}] ours: Q={rr['our_verify']['quads']} T={rr['our_verify']['tris']} "
            f"wt={rr['our_verify']['watertight']} tj={rr['our_verify']['t_junctions']} "
            f"SJ={rr['our_verify']['sj_mean']} mvis={rr['our_bench'].get('mean_vis')} | "
            f"Blender: {br['status']} +Q={br['added_quads']} +T={br['added_tris']} "
            f"rem_bnd={br['remaining_bnd_edges']} mvis={rr['blender_bench'].get('mean_vis')}",
            flush=True,
        )

    # 4. Render ALL 3-panel visual tiles in ONE Blender batch & compose 7 JPEG sheets (< 600 KB)
    print("\n=== Rendering Visual Contact Sheets ===", flush=True)
    render_jobs: list[dict[str, Any]] = []
    syn_item_map = {it["id"]: it for it in syn_sheet_items}

    def _queue_3panel_syn(cid: str, view_dir: list[float], view_up: list[float]) -> dict[str, Any]:
        it = syn_item_map[cid]
        br = syn_bl_map[cid]
        p_bef = tiles_dir / f"{cid}_before.png"
        p_our = tiles_dir / f"{cid}_ours.png"
        p_bl = tiles_dir / f"{cid}_blender.png"
        # Compute shared bbox from host mesh
        vh, _ = load_obj_poly(it["host_obj"])
        bmin, bmax = vh.min(axis=0).tolist(), vh.max(axis=0).tolist()
        render_jobs.append({
            "id": f"{cid}_before", "out_png": str(p_bef), "host_obj": it["host_obj"],
            "rim_edges": it["rim_edges"], "bbox_min": bmin, "bbox_max": bmax,
            "view_dir": view_dir, "view_up": view_up, "dist_scale": 1.55,
        })
        render_jobs.append({
            "id": f"{cid}_ours", "out_png": str(p_our), "host_obj": it["host_obj"],
            "fill_obj": it["our_patch_obj"], "poles_val3": it["poles_val3"], "poles_val5": it["poles_val5"],
            "bbox_min": bmin, "bbox_max": bmax, "view_dir": view_dir, "view_up": view_up, "dist_scale": 1.55,
        })
        has_bl = (br["status"] == "ok" and Path(it["bl_patch_obj"]).exists())
        if has_bl:
            render_jobs.append({
                "id": f"{cid}_blender", "out_png": str(p_bl), "host_obj": it["host_obj"],
                "fill_obj": it["bl_patch_obj"], "is_blender_fill": True,
                "bbox_min": bmin, "bbox_max": bmax, "view_dir": view_dir, "view_up": view_up, "dist_scale": 1.55,
            })
        r = it["row"]
        return {
            "png_before": str(p_bef),
            "png_ours": str(p_our),
            "png_blender": str(p_bl) if has_bl else None,
            "blender_fail_msg": f"Blender {br['fill_op']}: {br['status']}",
            "caption_line1": (
                f"{cid} {r['sides']} ({r['surface']}) | Ours: {r['pattern']} "
                f"Q={r['quads']} T={r['tris']} poles={r['poles_welded']} SJ={r['sj_mean']:.3f} flip={r['n_flipped']}"
            ),
            "caption_line2": (
                f"Blender ({br['fill_op']}): {br['status']} +Q={br['added_quads']} +T={br['added_tris']} "
                f"SJ={r['blender_sj_mean']:.3f} | T-junc={r['t_junctions']} NM={r['nonmanifold']}"
            ),
        }

    sheet_specs: list[tuple[str, str, str, list[dict[str, Any]]]] = [
        (
            "synth_reducers_sheet.jpg",
            "FYM-G2 Bridge Solver: Synthetic Density Reducers (Planar & Cylinder)",
            "4-to-2 diamond (2 poles), 3-to-1 reducer, and odd-parity 2-to-1 (1 tri + neighbor +1 request) vs Blender fill_grid",
            [
                _queue_3panel_syn("reduce_4to2_cyl", [1.0, 0.35, 0.35], [0.0, 0.0, 1.0]),
                _queue_3panel_syn("reduce_3to1_cyl", [1.0, 0.35, 0.35], [0.0, 0.0, 1.0]),
                _queue_3panel_syn("reduce_2to1_tri_odd_planar", [0.0, -0.2, 1.0], [0.0, 1.0, 0.0]),
            ],
        ),
        (
            "synth_kgons_sphere_sheet.jpg",
            "FYM-G2 Bridge Solver: Curved k-Sided Patches on Unit Sphere (k = 3, 5, 6)",
            "Optimal interior singularity placement (1x val-3, 1x val-5, 2x val-5) + tangential relaxation onto S vs Blender fill_grid",
            [
                _queue_3panel_syn("tri_3_0_sphere", [0.25, -0.45, 0.90], [0.0, 1.0, 0.0]),
                _queue_3panel_syn("pent_5_0_sphere", [0.25, -0.45, 0.90], [0.0, 1.0, 0.0]),
                _queue_3panel_syn("hex_6_2pole_sphere", [0.25, -0.45, 0.90], [0.0, 1.0, 0.0]),
            ],
        ),
        (
            "synth_annulus_circle_sheet.jpg",
            "FYM-G2 Bridge Solver: Unequal Annulus (16->12) & Circle-in-Grid ((3,3,3,3)->16)",
            "Distributed 4-to-2 quad reducers (0 tris) vs Blender bridge_edge_loops (injects triangles on unequal counts)",
            [
                _queue_3panel_syn("annulus_reduced_cyl", [0.85, -0.55, 0.35], [0.0, 0.0, 1.0]),
                _queue_3panel_syn("circle_in_grid_planar", [0.25, -0.55, 0.85], [0.0, 0.0, 1.0]),
            ],
        ),
    ]

    # Queue 4 REAL join sheets (1 clean large 3-panel sheet per real join!)
    for rr in real_results:
        rid = rr["id"]
        br = rr["blender_fill"]
        p_bef = tiles_dir / f"{rid}_before.png"
        p_our = tiles_dir / f"{rid}_ours.png"
        p_bl = tiles_dir / f"{rid}_blender.png"
        vh, _ = load_obj_poly(rr["gap_before_obj"])
        bmin, bmax = vh.min(axis=0).tolist(), vh.max(axis=0).tolist()
        vdir = rr["view_dir"]
        vup = rr["view_up"]
        render_jobs.append({
            "id": f"{rid}_before", "out_png": str(p_bef), "host_obj": rr["gap_before_obj"],
            "rim_edges": rr["rim_edges"], "bbox_min": bmin, "bbox_max": bmax,
            "view_dir": vdir, "view_up": vup, "dist_scale": 1.60, "wire_scale": 0.0018,
        })
        render_jobs.append({
            "id": f"{rid}_ours", "out_png": str(p_our), "host_obj": rr["gap_before_obj"],
            "fill_obj": rr["our_patch_obj"], "poles_val3": rr["poles_val3"], "poles_val5": rr["poles_val5"],
            "bbox_min": bmin, "bbox_max": bmax, "view_dir": vdir, "view_up": vup, "dist_scale": 1.60,
            "wire_scale": 0.0018, "pole_radius_scale": 0.011,
        })
        has_bl = (br["status"] == "ok" and br.get("out_patch_obj") and Path(br["out_patch_obj"]).exists())
        if has_bl:
            render_jobs.append({
                "id": f"{rid}_blender", "out_png": str(p_bl), "host_obj": rr["gap_before_obj"],
                "fill_obj": br["out_patch_obj"], "is_blender_fill": True,
                "bbox_min": bmin, "bbox_max": bmax, "view_dir": vdir, "view_up": vup, "dist_scale": 1.60,
                "wire_scale": 0.0018,
            })

        ov = rr["our_verify"]
        ob = rr["our_bench"]
        bb = rr["blender_bench"]
        if rid.startswith("rings_"):
            he = rr["hero_event"]
            kb = rr["k1_bench"]
            kv = rr["k1_verify"]
            sub = (
                f"Hero mismatch band {he['n_top']}->{he['n_bot']} ({rr['n_reducer_events']} reducers, -{rr['total_strips_reduced']} strips) "
                f"| K1 mvis={kb.get('mean_vis', 0):.5f} SJ={kv['sj_mean']:.3f}"
            )
            c1 = (
                f"Ours welded: Q={ov['quads']} T={ov['tris']} WT={ov['watertight']} TJ={ov['t_junctions']} "
                f"SJ={ov['sj_mean']:.3f} mvis={ob.get('mean_vis', 0):.5f} IoU={ob.get('sil_iou_min', 0):.3f}"
            )
            c2 = (
                f"Blender bridge_loops on band: {br['status']} +Q={br['added_quads']} +T={br['added_tris']} "
                f"rem_bnd={br['remaining_bnd_edges']} mvis={bb.get('mean_vis', 0) if bb else 0:.5f}"
            )
        elif rid == "template_lincoln_stitch":
            tb = rr["tpl_only_bench"]
            sub = (
                f"ICT-FaceKit explained head ({rr['loop_counts'][0]} edges) + decimated rear remainder ({rr['loop_counts'][1]} edges) "
                f"| T1 tpl-only mvis={tb.get('mean_vis', 0):.5f}"
            )
            c1 = (
                f"Ours stitched: {rr['pattern']} ({rr['parity_status']}) WT={ov['watertight']} TJ={ov['t_junctions']} "
                f"bridge_SJ={rr['bridge_metrics']['sj_mean']:.3f} full mvis={ob.get('mean_vis', 0):.5f} IoU={ob.get('sil_iou_min', 0):.3f}"
            )
            c2 = (
                f"Blender bridge_loops: {br['status']} +Q={br['added_quads']} +T={br['added_tris']} "
                f"rem_bnd={br['remaining_bnd_edges']} mvis={bb.get('mean_vis', 0) if bb else 0:.5f}"
            )
        else:
            sub = f"FYM-S2 box window (3,3,3,3)=12 + boss cylinder rim=16 across curved box_boss_r2 fillet band"
            c1 = (
                f"Ours welded: {rr['pattern']} Q={ov['quads']} T={ov['tris']} WT={ov['watertight']} TJ={ov['t_junctions']} "
                f"SJ={ov['sj_mean']:.3f} mvis={ob.get('mean_vis', 0):.5f} IoU={ob.get('sil_iou_min', 0):.3f}"
            )
            c2 = (
                f"Blender bridge_loops: {br['status']} +Q={br['added_quads']} +T={br['added_tris']} "
                f"rem_bnd={br['remaining_bnd_edges']} mvis={bb.get('mean_vis', 0) if bb else 0:.5f}"
            )

        sheet_specs.append((
            f"real_{rid}_sheet.jpg",
            f"FYM-G2 Real Join: {rr['model']} ({rid})",
            sub,
            [{
                "png_before": str(p_bef),
                "png_ours": str(p_our),
                "png_blender": str(p_bl) if has_bl else None,
                "blender_fail_msg": f"Blender {br['fill_op']}: {br['status']}",
                "caption_line1": c1,
                "caption_line2": c2,
            }],
        ))

    run_blender_batch("render", render_jobs, args.work_dir, "all_tiles")

    sheet_paths = []
    for fname, title, sub, rows_sp in sheet_specs:
        out_jpg = args.out_dir / fname
        compose_3panel_sheet(title, sub, rows_sp, out_jpg, tile_sz=380)
        kb = out_jpg.stat().st_size / 1024.0
        assert kb < 600.0, f"Sheet {out_jpg} exceeded 600 KB ({kb:.1f} KB)"
        sheet_paths.append({"path": str(out_jpg), "size_kb": round(kb, 1)})
        print(f"  Wrote sheet: {out_jpg} ({kb:.1f} KB)", flush=True)

    # 5. Save CSV & JSON data artifacts under out_dir
    syn_csv = args.out_dir / "synthetic_tests.csv"
    with open(syn_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(syn_rows[0].keys()))
        w.writeheader()
        w.writerows(syn_rows)

    real_csv = args.out_dir / "real_joins.csv"
    real_flat = []
    for rr in real_results:
        ov = rr["our_verify"]
        ob = rr["our_bench"]
        br = rr["blender_fill"]
        bb = rr["blender_bench"]
        real_flat.append({
            "id": rr["id"],
            "model": rr["model"],
            "our_quads": ov["quads"],
            "our_tris": ov["tris"],
            "our_quad_share": ov["quad_share"],
            "our_watertight": ov["watertight"],
            "our_t_junctions": ov["t_junctions"],
            "our_sj_mean": ov["sj_mean"],
            "our_sj_p10": ov["sj_p10"],
            "our_poles": ov["irregular_interior"],
            "our_mean_vis": ob.get("mean_vis"),
            "our_haus_vis": ob.get("haus_vis"),
            "our_sil_iou_min": ob.get("sil_iou_min"),
            "our_ndev_deg": ob.get("normal_dev_vis_deg"),
            "blender_status": br["status"],
            "blender_added_quads": br["added_quads"],
            "blender_added_tris": br["added_tris"],
            "blender_rem_bnd": br["remaining_bnd_edges"],
            "blender_mean_vis": bb.get("mean_vis"),
            "blender_sil_iou_min": bb.get("sil_iou_min"),
            "wall_s": rr["wall_s"],
        })
    with open(real_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(real_flat[0].keys()))
        w.writeheader()
        w.writerows(real_flat)

    # Strip large rim_edges / pole lists before writing compact benchmark.json
    real_compact = [
        {k: v for k, v in rr.items() if k not in ("rim_edges", "poles_val3", "poles_val5")}
        for rr in real_results
    ]
    full_json = {
        "synthetic_tests": syn_rows,
        "random_kgon_summary": rand_summary,
        "real_joins": real_compact,
        "sheets": sheet_paths,
    }
    (args.out_dir / "benchmark.json").write_text(json.dumps(full_json, indent=2), encoding="utf-8")
    print(f"\nDONE! Saved benchmark data & {len(sheet_paths)} sheets to {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
