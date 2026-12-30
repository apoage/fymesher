"""Deterministic unit tests for FYM-U1 UV spike (colour signal, structure seams, folding, packing)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PIL", reason="spike dependency `pillow` missing: see scripts/spikes/README.md")
pytest.importorskip("igl", reason="spike dependency `libigl` missing: see scripts/spikes/README.md")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mesh_io import MaterialSpec, RichMesh, make_untextured_rich_mesh
from run_uv_spike import build_arg_parser, run_ours_uv_pipeline
from structure_seams import analyze_structure_and_seams, evaluate_plane_texture_symmetry
from texture_landmarks import analyze_texture_signal
from unwrap_charts import unwrap_all_charts
from uv_common import (
    build_edge_topology,
    compute_face_visibility,
    import_rings_module,
    import_structure_module,
    srgb_to_lab,
)
from uv_fold import fold_uv_charts
from uv_pack_metrics import evaluate_uv_layout, pack_folded_charts


def _make_subdivided_box_mesh(nx: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Build a watertight subdivided unit cube (exact symmetry across X=0, Y=0, Z=0)."""
    import trimesh
    m = trimesh.creation.box(extents=(1.0, 0.8, 0.6))
    for _ in range(3):
        m = m.subdivide()
    return np.asarray(m.vertices, dtype=np.float64), np.asarray(m.faces, dtype=np.int64)


def test_color_signal_detects_painted_patch_without_geometry_crease() -> None:
    """A high-contrast painted patch on a completely flat face must be detected as a colour-only landmark."""
    V, F = _make_subdivided_box_mesh()
    # Vertex colour: neutral grey everywhere, bright red circle on +Z flat face (zero geometric crease!)
    vc = np.full((len(V), 3), 0.72, dtype=np.float64)
    on_top = (V[:, 2] > 0.29) & (np.hypot(V[:, 0], V[:, 1]) < 0.16)
    vc[on_top] = [0.92, 0.12, 0.12]
    mesh = RichMesh(
        name="painted_box",
        V=V,
        F=F,
        face_mat=np.zeros(len(F), dtype=np.int64),
        materials=[MaterialSpec(0, "default", np.array([1.0, 1.0, 1.0]), None)],
        orig_uv_corners=None,
        orig_vertex_rgb=vc,
        has_texture=True,
    )
    topo = build_edge_topology(F)
    tx = analyze_texture_signal(mesh, topo)
    assert tx["stats"]["has_texture"] is True
    assert tx["stats"]["n_new_color_landmarks"] >= 1
    assert tx["stats"]["pct_color_new"] >= 70.0


def test_texture_symmetry_gate_accepts_symmetric_and_refuses_asymmetric() -> None:
    """Texture symmetry gate must ACCEPT symmetric paint and REFUSE an asymmetric painted logo."""
    V, F = _make_subdivided_box_mesh()
    # Symmetric paint across X=0
    vc_sym = np.full((len(V), 3), 0.75, dtype=np.float64)
    vc_sym[np.abs(V[:, 0]) > 0.35] = [0.15, 0.35, 0.85]
    m_sym = RichMesh("sym_box", V, F, np.zeros(len(F), dtype=np.int64),
                     [MaterialSpec(0, "m", np.ones(3), None)], None, vc_sym, True)
    chk_sym = evaluate_plane_texture_symmetry(m_sym, np.zeros(3), np.array([1.0, 0.0, 0.0]))
    assert chk_sym["accepted"] is True, f"Expected symmetric paint accepted, got {chk_sym}"

    # Asymmetric logo painted on +X side only (~8% of faces -> triggers p98 & frac>20 refusal!)
    vc_asym = vc_sym.copy()
    vc_asym[(V[:, 0] > 0.10) & (V[:, 2] > 0.29)] = [0.95, 0.85, 0.05]
    m_asym = RichMesh("asym_box", V, F, np.zeros(len(F), dtype=np.int64),
                      [MaterialSpec(0, "m", np.ones(3), None)], None, vc_asym, True)
    chk_asym = evaluate_plane_texture_symmetry(m_asym, np.zeros(3), np.array([1.0, 0.0, 0.0]))
    assert chk_asym["accepted"] is False, f"Expected asymmetric paint refused, got {chk_asym}"


def test_analytic_cube_distortion_and_folding_reuse() -> None:
    """Untextured symmetric box must default to unfolded (1.00x reuse) and fold (>1.5x) only with fold=True."""
    V, F = _make_subdivided_box_mesh()
    mesh = make_untextured_rich_mesh("unit_box", V, F)
    topo = build_edge_topology(mesh.F)
    vis = compute_face_visibility(mesh.V, mesh.F, fymesher_bin=None)
    tx = analyze_texture_signal(mesh, topo)

    # Default (fold=False): non-overlapping, zero symmetry cuts, 1.00x reuse
    st_def = analyze_structure_and_seams(mesh, topo, vis, tx)
    un_def = unwrap_all_charts(mesh.V, mesh.F, topo, st_def)
    fd_def = fold_uv_charts(mesh, st_def, un_def["charts"])
    pk_def = pack_folded_charts(un_def["charts"])
    ev_def = evaluate_uv_layout(mesh.V, mesh.F, pk_def["uv_corners"], topo, vis, tx["color_edge_mask"], pk_def["face_group"])

    assert ev_def["flip_pct"] <= 0.1
    assert ev_def["angle_dist_mean"] <= 1.02
    assert ev_def["area_dist_p95"] <= 1.05
    assert ev_def["unintended_overlap_pct"] <= 0.5
    assert fd_def["n_folded_charts"] == 0, f"Default must not fold any charts, got {fd_def}"
    assert not np.any(un_def["seam_tag"] == "symmetry_fold"), "Default must not add symmetry_fold seams"
    assert abs(ev_def["reuse_factor"] - 1.0) <= 1e-3, f"Expected default reuse 1.00x, got {ev_def['reuse_factor']}"

    # Opt-in (fold=True): symmetry folding enabled -> >= 1.5x reuse
    st_fold = analyze_structure_and_seams(mesh, topo, vis, tx, fold=True)
    un_fold = unwrap_all_charts(mesh.V, mesh.F, topo, st_fold)
    fd_fold = fold_uv_charts(mesh, st_fold, un_fold["charts"], fold=True)
    pk_fold = pack_folded_charts(un_fold["charts"])
    ev_fold = evaluate_uv_layout(mesh.V, mesh.F, pk_fold["uv_corners"], topo, vis, tx["color_edge_mask"], pk_fold["face_group"])

    assert ev_fold["flip_pct"] <= 0.1
    assert ev_fold["angle_dist_mean"] <= 1.02
    assert ev_fold["area_dist_p95"] <= 1.05
    assert ev_fold["unintended_overlap_pct"] <= 0.5
    assert fd_fold["n_folded_charts"] >= 1
    assert ev_fold["reuse_factor"] >= 1.5, f"Expected opt-in symmetry folding reuse >= 1.5x, got {ev_fold['reuse_factor']}"


def test_syn_face_default_unfolded_vs_opt_in_fold() -> None:
    """Synthetic face: default has reuse 1.00 and no stacked islands; fold=True reproduces ~2.00x reuse."""
    sf = import_rings_module("synth_face")
    V, F, gt = sf.build_synthetic_face(subdivisions=5)
    mesh = make_untextured_rich_mesh("syn_face", V, F, source_path="rings:synth_face")
    rings = gt["landmarks"]
    topo = build_edge_topology(mesh.F)
    vis = compute_face_visibility(mesh.V, mesh.F, fymesher_bin=None)

    res_def = run_ours_uv_pipeline(mesh, topo, vis, ring_landmarks=rings)
    ev_def = res_def["eval"]
    fd_def = res_def["fold_info"]
    ev_strict = evaluate_uv_layout(
        mesh.V, mesh.F, res_def["pack_info"]["uv_corners"], topo, vis, res_def["tex_info"]["color_edge_mask"], None,
    )
    assert abs(ev_def["reuse_factor"] - 1.0) <= 1e-3, f"Default syn_face reuse={ev_def['reuse_factor']}, expected 1.00"
    assert fd_def["n_folded_charts"] == 0 and fd_def["n_multi_groups"] == 0
    assert all(c.fold_role == "unique" for c in res_def["unwrap_info"]["charts"])
    assert not np.any(res_def["unwrap_info"]["seam_tag"] == "symmetry_fold")
    assert ev_def["n_charts"] == 1 and ev_def["n_unique_groups"] == 1
    assert ev_def["unintended_overlap_pct"] <= 0.1 and ev_strict["unintended_overlap_pct"] <= 0.1
    assert ev_def["flip_pct"] <= 0.1

    res_fold = run_ours_uv_pipeline(mesh, topo, vis, ring_landmarks=rings, fold=True)
    ev_fold = res_fold["eval"]
    fd_fold = res_fold["fold_info"]
    assert abs(ev_fold["reuse_factor"] - 2.00) <= 0.02, (
        f"Expected syn_face --fold reuse 2.00 +/- 0.02, got {ev_fold['reuse_factor']}"
    )
    assert fd_fold["n_folded_charts"] >= 1 and fd_fold["n_multi_groups"] >= 1
    assert ev_fold["unintended_overlap_pct"] <= 0.1
    assert ev_fold["flip_pct"] <= 0.1


def test_box_with_boss_default_unfolded_vs_opt_in_fold() -> None:
    """Synthetic box-with-boss: default has reuse 1.00 and no stacked islands; fold=True reproduces ~1.96x reuse."""
    gen = import_structure_module("gen_testset")
    V, F, _gt = gen.build("box_boss", rounding=0, n=73, noise=0.0)
    mesh = make_untextured_rich_mesh("syn_box_boss", V, F, source_path="gen_testset:box_boss")
    topo = build_edge_topology(mesh.F)
    vis = compute_face_visibility(mesh.V, mesh.F, fymesher_bin=None)

    res_def = run_ours_uv_pipeline(mesh, topo, vis)
    ev_def = res_def["eval"]
    fd_def = res_def["fold_info"]
    ev_strict = evaluate_uv_layout(
        mesh.V, mesh.F, res_def["pack_info"]["uv_corners"], topo, vis, res_def["tex_info"]["color_edge_mask"], None,
    )
    assert abs(ev_def["reuse_factor"] - 1.0) <= 1e-3, f"Default box_boss reuse={ev_def['reuse_factor']}, expected 1.00"
    assert fd_def["n_folded_charts"] == 0 and fd_def["n_multi_groups"] == 0
    assert all(c.fold_role == "unique" for c in res_def["unwrap_info"]["charts"])
    assert not np.any(res_def["unwrap_info"]["seam_tag"] == "symmetry_fold")
    assert ev_def["unintended_overlap_pct"] <= 0.1 and ev_strict["unintended_overlap_pct"] <= 0.1
    assert ev_def["flip_pct"] <= 0.1

    res_fold = run_ours_uv_pipeline(mesh, topo, vis, fold=True)
    ev_fold = res_fold["eval"]
    fd_fold = res_fold["fold_info"]
    # FYM-U2: reuse is now MEASURED by raster. The pre-U2 value (1.96) came from charts with 6 self-overlapping faces
    # that the repair now carves out as single triangles (not stackable): measured 1.77. Lower bound, not a constant.
    assert ev_fold["reuse_factor"] >= 1.7, (
        f"Expected box_boss --fold measured reuse >= 1.7 (was 1.96 before U2), got {ev_fold['reuse_factor']}"
    )
    assert fd_fold["n_folded_charts"] >= 1 and fd_fold["n_multi_groups"] >= 1
    assert ev_fold["unintended_overlap_pct"] <= 0.1
    assert ev_fold["flip_pct"] <= 0.1


def test_repeated_parts_opt_in_and_texture_refusal_gate() -> None:
    """Repeated-part stacking is off by default, active with fold=True, and refused when paint differs."""
    V0, F0 = _make_subdivided_box_mesh()
    V1 = V0 + np.array([3.0, 0.0, 0.0])
    V_two = np.vstack([V0, V1])
    F_two = np.vstack([F0, F0 + len(V0)])

    # 1. Untextured two-box assembly
    mesh_u = make_untextured_rich_mesh("two_boxes", V_two, F_two)
    topo = build_edge_topology(mesh_u.F)
    vis = compute_face_visibility(mesh_u.V, mesh_u.F, fymesher_bin=None)

    res_def = run_ours_uv_pipeline(mesh_u, topo, vis)
    assert abs(res_def["eval"]["reuse_factor"] - 1.0) <= 1e-3
    assert res_def["fold_info"]["n_folded_charts"] == 0
    assert res_def["eval"]["unintended_overlap_pct"] <= 0.1

    res_fold = run_ours_uv_pipeline(mesh_u, topo, vis, fold=True)
    assert res_fold["fold_info"]["n_folded_charts"] >= 1
    assert any(e["kind"] == "repetition" for e in res_fold["fold_info"]["fold_events"])
    assert res_fold["eval"]["reuse_factor"] >= 1.9, f"Expected repeated-part reuse >= 1.9x, got {res_fold['eval']['reuse_factor']}"
    assert res_fold["eval"]["unintended_overlap_pct"] <= 0.1

    # 2. Textured two-box assembly with asymmetric corner patch on box 2 (+Y, +Z) -> breaks repetition & all 3 symmetry planes
    vc = np.full((len(mesh_u.V), 3), 0.72, dtype=np.float64)
    box2_mask = mesh_u.V[:, 0] > 1.5
    vc[box2_mask & (mesh_u.V[:, 1] > 0.05) & (mesh_u.V[:, 2] > 0.25)] = [0.95, 0.10, 0.10]
    mesh_t = RichMesh(
        name="two_boxes_asym",
        V=mesh_u.V,
        F=mesh_u.F,
        face_mat=np.zeros(len(mesh_u.F), dtype=np.int64),
        materials=[MaterialSpec(0, "m", np.ones(3), None)],
        orig_uv_corners=None,
        orig_vertex_rgb=vc,
        has_texture=True,
    )
    res_ref = run_ours_uv_pipeline(mesh_t, topo, vis, fold=True)
    ref_kinds = {e["kind"] for e in res_ref["fold_info"]["refusal_events"]}
    assert "repetition" in ref_kinds and "symmetry" in ref_kinds, f"Expected repetition & symmetry refusals, got {res_ref['fold_info']['refusal_events']}"
    assert res_ref["fold_info"]["n_folded_charts"] == 0
    assert abs(res_ref["eval"]["reuse_factor"] - 1.0) <= 1e-3


def test_cli_fold_flag_defaults_off() -> None:
    """CLI --fold flag must default to False and turn on only when explicitly passed."""
    ap = build_arg_parser()
    assert ap.parse_args([]).fold is False
    assert ap.parse_args(["--fold"]).fold is True


if __name__ == "__main__":
    test_color_signal_detects_painted_patch_without_geometry_crease()
    test_texture_symmetry_gate_accepts_symmetric_and_refuses_asymmetric()
    test_analytic_cube_distortion_and_folding_reuse()
    test_syn_face_default_unfolded_vs_opt_in_fold()
    test_box_with_boss_default_unfolded_vs_opt_in_fold()
    test_repeated_parts_opt_in_and_texture_refusal_gate()
    test_cli_fold_flag_defaults_off()
    print("ALL 7 UV SPIKE UNIT TESTS PASSED")
