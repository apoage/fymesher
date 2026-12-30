"""Unit and invariant tests for the FYM-K1 ring-landmarks topology spike."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("igl", reason="spike dependency `libigl` missing: see scripts/spikes/README.md")
import trimesh

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from common import build_positive_laplacian, make_mesh_data, save_obj_tri
from landmarks import (
    compute_organic_gate_metrics,
    detect_bilateral_symmetry,
    evaluate_decline_gate,
    extract_landmarks_per_field,
    score_landmarks_against_gt,
)
from mesher import _add_grid_cap, emit_ring_landmark_quad_mesh
from quad_metrics import analyze_poly_mesh
from rings_layout import build_global_harmonic_layout, build_local_rings_and_spokes
from scalar_fields import compute_all_scalar_fields
from synth_face import build_synthetic_face


def _find_fymesher_bin() -> Path | None:
    env = os.environ.get("FYMESHER_BIN")
    if env and Path(env).exists():
        return Path(env)
    tmp = os.environ.get("TMPDIR")
    if tmp and (Path(tmp) / "fymesher").exists():
        return Path(tmp) / "fymesher"
    return None


def test_grid_cap_euler_and_manifoldness() -> None:
    """Two capped loops connected by a cylinder must be 100% quad, watertight, manifold, Euler=8."""
    for n in (6, 8, 10, 12):
        ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
        top_pts = np.column_stack([np.cos(ang), np.sin(ang), np.ones(n)])
        bot_pts = np.column_stack([np.cos(ang), np.sin(ang), -np.ones(n)])
        verts = [p.copy() for p in top_pts] + [p.copy() for p in bot_pts]
        top_ids = list(range(n))
        bot_ids = list(range(n, 2 * n))
        quads: list[list[int]] = []
        for k in range(n):
            kn = (k + 1) % n
            quads.append([top_ids[k], bot_ids[k], bot_ids[kn], top_ids[kn]])
        _add_grid_cap(verts, quads, top_ids, reverse_winding=False)
        _add_grid_cap(verts, quads, bot_ids, reverse_winding=True)
        m = analyze_poly_mesh(np.asarray(verts), quads)
        assert m["quad_share"] == 1.0
        assert m["boundary_edges"] == 0
        assert m["nonmanifold_edges"] == 0
        euler_idx = sum((4 - int(deg)) * cnt for deg, cnt in m["valence_hist"].items())
        assert euler_idx == 8, f"Expected Gauss-Bonnet sum(4-deg)=8 for sphere, got {euler_idx}"


def test_decline_gate_rejects_flat_slab_and_cad_box() -> None:
    """Flat rock-like slab and sharp planar CAD box must both be cleanly declined."""
    # 1. Flat noisy slab (pca_ratio_3 << 0.10)
    rng = np.random.default_rng(7)
    grid = trimesh.creation.box(extents=[10.0, 10.0, 0.2]).subdivide().subdivide()
    V_slab = np.asarray(grid.vertices, dtype=np.float64)
    V_slab[:, 2] += rng.normal(0.0, 0.03, size=len(V_slab))
    md_slab = make_mesh_data(V_slab, np.asarray(grid.faces, dtype=np.int64))
    gm_slab = compute_organic_gate_metrics(md_slab)
    sym_slab = detect_bilateral_symmetry(md_slab)
    acc_slab, reasons_slab = evaluate_decline_gate(gm_slab, sym_slab, [])
    assert not acc_slab
    assert any("flat_slab" in r for r in reasons_slab)

    # 2. Sharp planar CAD box (planar_area_share ~ 1.0)
    box = trimesh.creation.box(extents=[2.0, 1.5, 1.0]).subdivide().subdivide()
    md_box = make_mesh_data(np.asarray(box.vertices), np.asarray(box.faces))
    gm_box = compute_organic_gate_metrics(md_box)
    sym_box = detect_bilateral_symmetry(md_box)
    acc_box, reasons_box = evaluate_decline_gate(gm_box, sym_box, [])
    assert not acc_box
    assert any("planar_cad" in r for r in reasons_box)


def test_synthetic_face_end_to_end_pipeline(tmp_path: Path) -> None:
    """Synthetic schematic face: 6/6 GT recall, K-1 Morse saddles, 100% watertight all-quad output."""
    fym = _find_fymesher_bin()
    if fym is None:
        pytest.skip("fymesher CLI binary not available in FYMESHER_BIN / $TMPDIR")

    V, F, gt = build_synthetic_face(subdivisions=4)  # 5120 tris: fast (<3s)
    md = make_mesh_data(V, F)
    fields = compute_all_scalar_fields(md, fym, tmp_path / "vis", "synth_test")
    sym = detect_bilateral_symmetry(md)
    gm = compute_organic_gate_metrics(md)
    per_f = extract_landmarks_per_field(md, fields, sym)
    fused = per_f["fused"]

    acc, reasons = evaluate_decline_gate(gm, sym, fused)
    assert acc, f"Synthetic face wrongly declined: {reasons}"
    assert abs(abs(sym["normal"][0]) - 1.0) < 0.03
    assert sym["asym_med"] < 0.01

    sc = score_landmarks_against_gt(fused, gt["landmarks"], match_tol=0.05, kind_aware=True)
    assert sc["found"] == 6, f"Expected 6/6 analytical landmarks, missed {sc['missed_names']}"

    loc = build_local_rings_and_spokes(md, fields["L_psd"], fused)
    assert loc["encirclement"]["encircle_rate"] >= 0.80

    glob = build_global_harmonic_layout(md, fields["L_psd"], fused)
    assert len(glob["saddles"]) == len(fused) - 1
    assert float(glob["phi"].min()) >= -1e-9
    assert float(glob["phi"].max()) <= 1.0 + 1e-9

    mesh_out = emit_ring_landmark_quad_mesh(md, fused, glob, budget_tris=3000)
    mm = mesh_out["metrics"]
    assert mm["quad_share"] == 1.0
    assert mm["boundary_edges"] == 0
    assert mm["nonmanifold_edges"] == 0
    assert mm["sj_mean"] >= 0.72
    assert mm["irregular_share"] <= 0.10
    euler_idx = sum((4 - int(deg)) * cnt for deg, cnt in mm["valence_hist"].items())
    assert euler_idx == 8
