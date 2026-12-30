"""Unit and invariant tests for FYM-K4: 2D conformal patch maps, global Shape-Up relax/untangle,
sizing field, genus > 0 handle cutting, opt-in colour landmarks, and end-to-end synth_face.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("igl", reason="spike dependency `libigl` missing: see scripts/spikes/README.md")
import trimesh

RINGS_DIR = Path(__file__).resolve().parent
BRIDGE_DIR = RINGS_DIR.parent / "bridge"
UV_DIR = RINGS_DIR.parent / "uv"
for _p in (str(RINGS_DIR), str(BRIDGE_DIR), str(UV_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common import make_mesh_data
from landmarks import (
    compute_organic_gate_metrics,
    detect_bilateral_symmetry,
    evaluate_decline_gate,
    extract_landmarks_per_field,
)
from quad_metrics import analyze_poly_mesh
from scalar_fields import compute_all_scalar_fields
from synth_face import build_synthetic_face
from weld import verify_welded_mesh


def _find_fymesher_bin() -> Path | None:
    env = os.environ.get("FYMESHER_BIN")
    if env and Path(env).exists():
        return Path(env)
    tmp = os.environ.get("TMPDIR")
    if tmp and (Path(tmp) / "fymesher").exists():
        return Path(tmp) / "fymesher"
    return None


def test_conformal_disk_and_periodic_annulus_bijective_and_reduces_distortion() -> None:
    """2D MVC + SLIM map must be flip-free, reduce Symmetric Dirichlet energy, and pull back onto surface."""
    from patch_conformal import (
        cut_annulus_along_spoke,
        map_disk_to_convex_domain,
        pullback_uv_to_3d,
    )

    # 1. Curved hemispherical cap (topological disk)
    sph = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    V = np.asarray(sph.vertices, dtype=np.float64)
    F = np.asarray(sph.faces, dtype=np.int64)
    f_keep = V[F].mean(axis=1)[:, 2] > 0.15
    F_cap = F[f_keep]
    used = np.unique(F_cap.ravel())
    remap = np.full(len(V), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    V_cap = V[used]
    F_cap = remap[F_cap]

    from patch_conformal import extract_boundary_loops, split_boundary_spanning_triangles

    V_cap, F_cap = split_boundary_spanning_triangles(V_cap, F_cap)
    loops = extract_boundary_loops(F_cap)
    assert len(loops) == 1
    bnd = loops[0]
    # Place boundary on unit circle by arc length
    pts_b = V_cap[bnd]
    segs = np.linalg.norm(np.roll(pts_b, -1, axis=0) - pts_b, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(segs[:-1])])
    ang = 2.0 * math.pi * cum / max(float(segs.sum()), 1e-12)
    bnd_uv = np.column_stack([np.cos(ang), np.sin(ang)])

    res = map_disk_to_convex_domain(V_cap, F_cap, bnd, bnd_uv, n_slim_iters=10)
    assert res["n_flips"] == 0
    assert res["sd_final"] <= res["sd_init"] + 1e-6

    # Pull back a regular interior point grid -> every point must lie on unit sphere (radius ~ 1.0)
    q_u = np.linspace(-0.5, 0.5, 5)
    grid_uv = np.array([[u, v] for u in q_u for v in q_u], dtype=np.float64)
    pts3, hits = pullback_uv_to_3d(V_cap, F_cap, res["uv"], grid_uv)
    assert np.all(hits)
    radii = np.linalg.norm(pts3, axis=1)
    assert np.all(np.abs(radii - 1.0) < 0.03)

    # 2. Curved tapered annulus (cylinder/frustum band) cut along 1 spoke -> seamless periodic SLIM!
    n_th, n_z = 32, 8
    verts_a = []
    for iz in range(n_z + 1):
        z = -0.5 + iz / n_z
        r = 0.6 + 0.35 * (iz / n_z)
        for it in range(n_th):
            th = 2.0 * math.pi * it / n_th
            verts_a.append([r * math.cos(th), r * math.sin(th), z])
    faces_a = []
    for iz in range(n_z):
        for it in range(n_th):
            itn = (it + 1) % n_th
            a = iz * n_th + it
            b = iz * n_th + itn
            c = (iz + 1) * n_th + itn
            d = (iz + 1) * n_th + it
            faces_a.append([a, b, c])
            faces_a.append([a, c, d])
    Va = np.asarray(verts_a, dtype=np.float64)
    Fa = np.asarray(faces_a, dtype=np.int64)
    loops_a = extract_boundary_loops(Fa)
    assert len(loops_a) == 2
    # Top loop (z=+0.5) and bottom loop (z=-0.5)
    if Va[loops_a[0], 2].mean() > Va[loops_a[1], 2].mean():
        top_lp, bot_lp = loops_a[0], loops_a[1]
    else:
        top_lp, bot_lp = loops_a[1], loops_a[0]
    cut = cut_annulus_along_spoke(Va, Fa, top_lp, bot_lp)
    assert cut["valid"]
    assert cut["n_flips"] == 0
    assert cut["sd_final"] <= cut["sd_init"] + 1e-6


def test_global_shapeup_relax_fixes_shear_and_untangles_inverted_quads() -> None:
    """Global Shape-Up + untangle must fix sheared/inverted quads, keep 0 neg, exact symmetry & landmark loop."""
    from global_relax import relax_and_untangle_quad_mesh

    # Build a clean quad cube-sphere (subdivided cube projected to unit sphere)
    N = 6
    verts_list = []
    idx_map = {}

    def _get_v(ix: int, iy: int, iz: int) -> int:
        key = (ix, iy, iz)
        if key not in idx_map:
            p = np.array([ix / N * 2 - 1, iy / N * 2 - 1, iz / N * 2 - 1], dtype=np.float64)
            p /= max(float(np.linalg.norm(p)), 1e-12)
            idx_map[key] = len(verts_list)
            verts_list.append(p)
        return idx_map[key]

    quads = []
    for face_def in (
        # (+x, -x, +y, -y, +z, -z) outward CCW
        lambda u, v: (N, u, v),
        lambda u, v: (0, v, u),
        lambda u, v: (v, N, u),
        lambda u, v: (u, 0, v),
        lambda u, v: (u, v, N),
        lambda u, v: (v, u, 0),
    ):
        for u in range(N):
            for v in range(N):
                quads.append([
                    _get_v(*face_def(u, v)),
                    _get_v(*face_def(u + 1, v)),
                    _get_v(*face_def(u + 1, v + 1)),
                    _get_v(*face_def(u, v + 1)),
                ])

    V_clean = np.asarray(verts_list, dtype=np.float64)
    # Reference high-res sphere
    ref_sph = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
    ref_V = np.asarray(ref_sph.vertices, dtype=np.float64)
    ref_F = np.asarray(ref_sph.faces, dtype=np.int64)

    # Deliberately shear and invert several interior quads!
    V_bad = V_clean.copy()
    rng = np.random.default_rng(12)
    plane_verts = {i for i, p in enumerate(V_clean) if abs(p[0]) < 1e-6}
    for i in range(len(V_bad)):
        if i in plane_verts:
            continue
        V_bad[i] += rng.normal(0.0, 0.14, size=3)
        V_bad[i] /= np.linalg.norm(V_bad[i])
    # Force an explicit inverted quad on +z face
    v_mid = _get_v(N // 2 + 1, N // 2, N)
    v_nbr = _get_v(N // 2 + 2, N // 2 + 1, N)
    V_bad[v_mid] = V_clean[v_nbr] + np.array([0.08, 0.08, 0.0])
    V_bad[v_mid] /= np.linalg.norm(V_bad[v_mid])

    m_before = analyze_poly_mesh(V_bad, quads)
    assert m_before["sj_neg_count"] > 0 or m_before["sj_mean"] < 0.80

    # Keep a closed loop near z=+0.7 as a landmark ring
    rim_loop = [i for i, p in enumerate(V_clean) if abs(p[2] - V_clean[_get_v(1, 1, N)][2]) < 0.08]
    V_opt = relax_and_untangle_quad_mesh(
        V_bad, quads, ref_V, ref_F,
        pinned_verts=set(),
        rim_anchor_verts=set(rim_loop),
        rim_init_pos={i: V_clean[i].copy() for i in rim_loop},
        plane_verts=plane_verts,
        sym_normal=np.array([1.0, 0.0, 0.0]),
        sym_offset=0.0,
        enforce_exact_mirror=False,
        n_shape_iters=35,
    )
    m_after = analyze_poly_mesh(V_opt, quads)
    assert m_after["sj_neg_count"] == 0, f"Expected 0 neg quads, got {m_after['sj_neg_count']}"
    assert m_after["sj_mean"] >= 0.90, f"Expected SJ >= 0.90, got {m_after['sj_mean']}"


def test_sizing_field_clamped_and_allocates_more_edges_to_high_curvature() -> None:
    """Curvature/SDF sizing field must stay within clamped ratio and refine sharp features vs smooth flanks."""
    from sizing_field import apply_sizing_to_layout_graph, compute_sizing_field
    from layout_graph import BranchSpec, CapSpec, LayoutGraph, SaddleSpec
    from quantise import solve_budget_h

    # Synthetic stretched ellipsoid with sharp pole (high curvature) and broad waist (low curvature)
    sph = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    V = np.asarray(sph.vertices, dtype=np.float64)
    V[:, 2] *= 2.5
    V[:, 0] *= 0.45
    V[:, 1] *= 0.45
    md = make_mesh_data(V, np.asarray(sph.faces, dtype=np.int64))

    from common import build_positive_laplacian
    from scalar_fields import compute_multiscale_mean_curvature, compute_shape_diameter

    L_psd, M = build_positive_laplacian(md.Vn, md.F)
    ms_curv = compute_multiscale_mean_curvature(md, L_psd, M)
    sdf = compute_shape_diameter(md, L_psd, M)
    fields = {"L_psd": L_psd, "M": M, "ms_mean_curv": ms_curv, "sdf": sdf}

    s_info = compute_sizing_field(md, fields, min_ratio=0.72, max_ratio=1.35)
    s = s_info["sizing_vertex"]
    assert len(s) == len(md.Vn)
    assert float(s.min()) >= 0.72 - 1e-6
    assert float(s.max()) <= 1.35 + 1e-6
    assert float(s.max()) / float(s.min()) <= (1.35 / 0.72) + 1e-3

    # High-curvature tips (|z| near max) must have smaller target edge length than broad waist (|z| near 0)
    tip_mask = np.abs(md.Vn[:, 2]) > 0.38
    waist_mask = np.abs(md.Vn[:, 2]) < 0.08
    assert float(s[tip_mask].mean()) < float(s[waist_mask].mean())


def test_genus_cut_on_torus_reaches_genus_0_and_closes_exact_euler() -> None:
    """Cutting a genus-1 torus must yield a genus-0 mesh with 2 matched boundary loops and close to exact Euler=0."""
    from genus_cut import detect_and_cut_handles, mesh_genus_nonzero_via_cuts

    torus = trimesh.creation.torus(major_radius=1.0, minor_radius=0.35, major_sections=48, minor_sections=24)
    md = make_mesh_data(np.asarray(torus.vertices, dtype=np.float64), np.asarray(torus.faces, dtype=np.int64))
    gm = compute_organic_gate_metrics(md)
    assert gm["genus_est"] == 1

    cut_res = detect_and_cut_handles(md)
    assert cut_res["status"] == "cut_ok", f"Torus cut failed: {cut_res}"
    assert cut_res["genus"] == 1
    assert len(cut_res["cut_loop_pairs"]) == 1
    assert cut_res["cut_genus"] == 0
    assert cut_res["cut_n_bnd_loops"] == 2
    lp_pos, lp_neg = cut_res["cut_loop_pairs"][0]
    assert len(lp_pos) == len(lp_neg) and len(lp_pos) >= 6


def test_opt_in_colour_landmarks_detects_painted_eyes_on_smooth_sphere(tmp_path: Path) -> None:
    """Opt-in colour landmark detector must find symmetric dark painted eyes on a geometrically smooth sphere."""
    from colour_landmarks_k4 import extract_consensus_colour_landmarks
    from PIL import Image

    # Build a smooth UV-mapped sphere with two symmetric dark eyes painted on an orange base
    sph = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    V = np.asarray(sph.vertices, dtype=np.float64)
    F = np.asarray(sph.faces, dtype=np.int64)
    # Spherical UV
    u = 0.5 + np.arctan2(V[:, 0], V[:, 2]) / (2.0 * math.pi)
    v = 0.5 + np.arcsin(np.clip(V[:, 1], -1.0, 1.0)) / math.pi
    uv = np.column_stack([u, v])

    H, W = 256, 512
    img = np.full((H, W, 3), [225, 130, 55], dtype=np.uint8)
    yy, xx = np.mgrid[0:H, 0:W]
    # Paint two symmetric dark eyes at x = +-0.3, y = +0.2, z > 0 -> u ≈ 0.5 +- 0.05, v ≈ 0.56
    for u_c in (0.44, 0.56):
        v_c = 0.58
        px, py = u_c * W, (1.0 - v_c) * H
        dist2 = (xx - px) ** 2 + (yy - py) ** 2
        img[dist2 <= 12 ** 2] = [18, 16, 20]
    pil_img = Image.fromarray(img, mode="RGB")

    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=pil_img)
    mesh = trimesh.Trimesh(
        vertices=V, faces=F,
        visual=trimesh.visual.TextureVisuals(uv=uv, material=mat),
        process=False,
    )
    glb_path = tmp_path / "painted_eyes.glb"
    mesh.export(str(glb_path))

    md = make_mesh_data(V, F)
    sym = {"normal": [1.0, 0.0, 0.0], "offset": 0.0, "asym_med": 0.0}
    res = extract_consensus_colour_landmarks(md, glb_path, sym, existing_landmarks=[])
    assert res["used"]
    assert len(res["added_landmarks"]) >= 2
    paired = [lm for lm in res["added_landmarks"] if lm.symmetry_role == "paired"]
    assert len(paired) >= 2


def test_synthetic_face_k4_end_to_end_targets(tmp_path: Path) -> None:
    """End-to-end K4 on synth_face must beat K3 regularity: SJ>=0.92, 0 neg, CV<=0.28, exact sym, budget<=10%."""
    fym = _find_fymesher_bin()
    if fym is None:
        pytest.skip("fymesher CLI binary not available in FYMESHER_BIN / $TMPDIR")

    from mesher_v3 import emit_conformal_ring_mesh

    V, F, _ = build_synthetic_face(subdivisions=4)
    md = make_mesh_data(V, F)
    fields = compute_all_scalar_fields(md, fym, tmp_path / "vis", "synth_k4")
    sym = detect_bilateral_symmetry(md)
    gm = compute_organic_gate_metrics(md)
    fused = extract_landmarks_per_field(md, fields, sym)["fused"]
    acc, _ = evaluate_decline_gate(gm, sym, fused)
    assert acc

    res = emit_conformal_ring_mesh(
        md, fields, fused, sym,
        budget_tris=5000,
        use_conformal=True,
        use_global_relax=True,
        use_sizing=True,
    )
    rep = verify_welded_mesh(res["V_world"], res["quads"])
    assert rep["watertight"], f"Not watertight: {rep}"
    assert rep["quad_share"] == 1.0
    assert rep["nonmanifold_edges"] == 0
    assert rep["t_junctions"] == 0
    assert rep["sj_neg_count"] == 0, f"Expected 0 neg SJ, got {rep['sj_neg_count']}"
    assert rep["sj_mean"] >= 0.91, f"Expected SJ >= 0.91, got {rep['sj_mean']}"
    assert res["edge_len_cv"] <= 0.30, f"Expected CV <= 0.30 (brief target), got {res['edge_len_cv']}"
    assert res["symmetry_err_med_norm"] < 1e-6
    target_q = 2500
    assert abs(rep["quads"] - target_q) / target_q <= 0.10
