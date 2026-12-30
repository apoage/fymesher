"""FYM-U2 tests: the evaluator must MEASURE (global raster, pixel centres) and the pipeline must satisfy it.

Tests that need real bench models skip (reported by pytest -rs) when ~/.cache/fymesher-bench is absent.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PIL", reason="spike dependency `pillow` missing: see scripts/spikes/README.md")
pytest.importorskip("igl", reason="spike dependency `libigl` missing: see scripts/spikes/README.md")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from uv_common import BENCH_ROOT, build_edge_topology
from uv_pack_metrics import evaluate_uv_layout


# ---------------------------------------------------------------- helpers

def _spiral_strip(turns: float = 1.5, n: int = 90):
    """Flat 3D strip, UV = annulus winding `turns` times: consistent orientation, no flips, self-overlapping."""
    ang = np.linspace(0.0, 2.0 * math.pi * turns, n + 1)
    V = []
    uvv = []
    for i in range(n + 1):
        for j in range(2):
            V.append([i * 0.05, j * 0.1, 0.0])
            r = 0.30 + 0.05 * j
            uvv.append([0.5 + r * math.cos(ang[i]), 0.5 + r * math.sin(ang[i])])
    V = np.array(V)
    uvv = np.array(uvv)
    F = []
    for i in range(n):
        a, b, c, d = 2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3
        F.append([a, c, b])
        F.append([b, c, d])
    F = np.array(F, dtype=np.int64)
    uv = uvv[F]
    # make orientation consistently positive
    d1 = uv[:, 1] - uv[:, 0]
    d2 = uv[:, 2] - uv[:, 0]
    a2 = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    if a2.sum() < 0:
        uv[:, :, 1] = 1.0 - uv[:, :, 1]
    return V, F, uv


def _bench_model(name: str):
    from run_uv_spike import build_model_specs, load_spec_mesh
    from uv_common import compute_face_visibility
    spec = [s for s in build_model_specs() if s["name"] == name][0]
    if "path" in spec and not Path(spec["path"]).exists():
        pytest.skip(f"bench model {name} not in {BENCH_ROOT}")
    mesh, rings = load_spec_mesh(spec, fymesher_bin=None, work_dir=None)
    topo = build_edge_topology(mesh.F)
    vis = compute_face_visibility(mesh.V, mesh.F, fymesher_bin=None)
    return mesh, topo, vis, rings


# ---------------------------------------------------------------- A1 / A11: the evaluator measures real overlap

def test_a1_evaluator_sees_self_overlap_and_measures_reuse() -> None:
    V, F, uv = _spiral_strip()
    topo = build_edge_topology(F)
    vis = np.ones(len(F))
    ev = evaluate_uv_layout(V, F, uv, topo, vis, None, None)
    assert ev["unintended_overlap_pct"] > 20.0, f"self-overlap not seen: {ev['unintended_overlap_pct']}"
    assert ev["reuse_factor"] > 1.3, f"reuse must be measured, got constant-like {ev['reuse_factor']}"
    assert ev["overlap_res"] == 1024


def test_a11_reuse_is_one_on_clean_layout_and_measured_per_arm() -> None:
    V, F, uv = _spiral_strip(turns=0.8)
    topo = build_edge_topology(F)
    ev = evaluate_uv_layout(V, F, uv, topo, np.ones(len(F)), None, None)
    assert ev["unintended_overlap_pct"] == 0.0
    assert abs(ev["reuse_factor"] - 1.0) <= 0.02
    # the same function must see 1.5x on the 1.5 turn variant for an arm without declared groups
    V2, F2, uv2 = _spiral_strip(turns=1.5)
    ev2 = evaluate_uv_layout(V2, F2, uv2, build_edge_topology(F2), np.ones(len(F2)), None, None)
    assert 1.3 < ev2["reuse_factor"] < 1.7


@pytest.mark.parametrize("name", ["gopro_clamp", "lincoln_mask"])
def test_a1_default_pipeline_has_no_overlap(name: str) -> None:
    from run_uv_spike import run_ours_uv_pipeline
    from uv_overlap import measure_uv_overlap
    mesh, topo, vis, rings = _bench_model(name)
    res = run_ours_uv_pipeline(mesh, topo, vis, ring_landmarks=rings)
    uv = res["pack_info"]["uv_corners"]
    m = measure_uv_overlap(mesh.F, uv, 1024, chart_lab=res["eval"]["chart_lab"])
    assert m["unintended_texels"] == 0, f"{name}: {m['unintended_texels']} overlapping texels"
    assert res["eval"]["unintended_overlap_pct"] == 0.0
    assert abs(res["eval"]["reuse_factor"] - 1.0) <= 0.002
    assert m["out_of_range_faces"] == 0


def test_a1_weighted_bisect_avoids_sliver_blowup() -> None:
    """Repair bisection on a long sliver-triangulated CAD strip must cut along the short direction, not across long slivers."""
    from unwrap_charts import _weighted_bisect_chart
    from uv_common import edge_lengths
    # Strip of width 10.0 along X, height 1.0 along Y, triangulated by 4000 long thin slivers running along X
    # Wait: even more directly, 1x3200 grid of 6400 long thin triangles spanning X in [0, 10], Y in [0, 1]
    ny = 3200  # 6400 faces > 6000 triggers PCA fallback; also test 2000 faces (shift-invert Fiedler)
    ys = np.linspace(0.0, 1.0, ny + 1)
    V = np.vstack([
        np.column_stack([np.zeros(ny + 1), ys, np.zeros(ny + 1)]),
        np.column_stack([np.full(ny + 1, 10.0), ys, np.zeros(ny + 1)]),
    ])
    F = []
    for j in range(ny):
        a, b = j, j + 1
        c, d = ny + 1 + j, ny + 1 + j + 1
        F.append([a, c, b])
        F.append([b, c, d])
    F = np.array(F, dtype=np.int64)
    topo = build_edge_topology(F)
    elen = edge_lengths(V, topo["edges"])
    sm = np.zeros(len(topo["edges"]), dtype=bool)
    # Wait: here all triangles share X=0..10 so PCA axis 0 is X (degenerate centroid X=3.33 / 6.67!)
    # Cutting by X cuts ALL 3200 diagonal edges (length ~32000!), whereas cutting by Y cuts 1 single edge (length ~10)!
    a_f, b_f, cut_e = _weighted_bisect_chart(V, F, np.arange(len(F), dtype=np.int64), topo, elen, sm)
    cut_len = float(elen[cut_e].sum())
    assert cut_len < 30.0, f"bisect sliced across slivers: cut_len={cut_len:.1f} ({len(cut_e)} edges)"


# ---------------------------------------------------------------- A5: the stated padding is a guarantee

def _charts_from_default_run(name: str):
    from structure_seams import analyze_structure_and_seams
    from texture_landmarks import analyze_texture_signal
    from unwrap_charts import unwrap_all_charts
    from uv_fold import fold_uv_charts
    mesh, topo, vis, rings = _bench_model(name)
    tex = analyze_texture_signal(mesh, topo)
    st = analyze_structure_and_seams(mesh, topo, vis, tex, ring_landmarks=rings)
    un = unwrap_all_charts(mesh.V, mesh.F, topo, st)
    fold_uv_charts(mesh, st, un["charts"], fold=False)
    return mesh, topo, un["charts"]


@pytest.mark.parametrize("name,packer", [("milk_truck", "bitmask"), ("milk_truck", "auto"), ("flight_helmet", "auto")])
def test_a5_island_gap_at_least_padding(name: str, packer: str) -> None:
    """The stated padding: every pair of UV islands (as the evaluator counts them) is >= 4 texels apart at 1024."""
    from uv_overlap import measure_uv_overlap
    from uv_pack_metrics import detect_uv_seams_and_charts, pack_folded_charts
    mesh, topo, charts = _charts_from_default_run(name)
    pk = pack_folded_charts(charts, atlas_res=1024, padding_px=4, F=mesh.F, packer=packer)
    uv = pk["uv_corners"]
    _seam, lab, _n = detect_uv_seams_and_charts(mesh.F, uv, topo)
    ev = evaluate_uv_layout(mesh.V, mesh.F, uv, topo, np.ones(len(mesh.F)), None, None)
    assert ev["min_island_gap_px"] >= 4.0, f"{name}/{packer}: islands only {ev['min_island_gap_px']} texels apart ({pk['packer']})"
    ov = measure_uv_overlap(mesh.F, uv, 1024, chart_lab=lab)
    assert ov["unintended_texels"] == 0
    assert pk["pack_check"]["ok"] is True


def test_a5_bitmask_conservative_mask_covers_thin_needle_edges_and_shelf_pads() -> None:
    """A thin needle triangle spanning many grid cells must have NO holes in its bitmask and shelf must keep >= 4 px gap."""
    from uv_pack_metrics import _conservative_mask, pack_folded_charts
    from unwrap_charts import ChartUV
    # Needle spanning x in [1, 13], height 0.12 cells (passes between sub=4 pixel centres)
    tri = np.array([[[1.0, 1.0], [13.0, 1.0], [1.0, 1.12]]], dtype=np.float64)
    m = _conservative_mask(tri, W=16, H=4)
    # Every column x=1..12 along row y=1 must be covered (no interior gap)
    assert m[1, 1:13].all(), f"needle triangle left holes in conservative mask:\n{m.astype(int)}"
    # Shelf packer with many charts must still guarantee >= 4 px gap and UVs inside [0, 1]
    charts = []
    F_list = []
    for i in range(60):
        sq = np.array([[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]], dtype=np.float64)
        charts.append(ChartUV(
            chart_id=i, face_ids=np.array([2 * i, 2 * i + 1], dtype=np.int64), uv_corners=sq,
            kind="plane", area_3d=1.0, angle_dist_mean=1.0, area_dist_p95=1.0, flip_frac=0.0, fold_group_id=i,
        ))
        b = 4 * i
        F_list += [[b, b + 1, b + 2], [b + 1, b + 3, b + 2]]
    F = np.array(F_list, dtype=np.int64)
    pk = pack_folded_charts(charts, atlas_res=1024, padding_px=4, F=F, packer="shelf")
    assert pk["pack_check"]["ok"] is True, pk["pack_check"]
    assert pk["pack_check"]["min_gap_px"] >= 4.0, pk["pack_check"]
    assert pk["uv_corners"].min() >= 0.0 and pk["uv_corners"].max() <= 1.0


# ---------------------------------------------------------------- A7: --fold keeps groups apart and inside [0, 1]

def _fold_run(name: str):
    from run_uv_spike import run_ours_uv_pipeline
    mesh, topo, vis, rings = _bench_model(name)
    return mesh, run_ours_uv_pipeline(mesh, topo, vis, ring_landmarks=rings, fold=True)


def _assert_fold_layout_valid(mesh, res) -> None:
    from uv_overlap import measure_uv_overlap
    uv = res["pack_info"]["uv_corners"]
    fg = res["pack_info"]["face_group"]
    cl = np.zeros(len(mesh.F), dtype=np.int64)
    for c in res["unwrap_info"]["charts"]:
        cl[c.face_ids] = c.chart_id
    m = measure_uv_overlap(mesh.F, uv, 1024, chart_lab=cl, face_group=fg)
    assert m["unintended_texels"] == 0, f"{m['unintended_texels']} texels shared by different fold groups / same chart"
    assert uv.min() >= 0.0 and uv.max() <= 1.0, f"UV range [{uv.min()}, {uv.max()}]"
    assert m["out_of_range_faces"] == 0


def test_a7_fold_syn_face_in_range_and_groups_apart() -> None:
    from run_uv_spike import run_ours_uv_pipeline
    from uv_common import compute_face_visibility, import_rings_module
    from mesh_io import make_untextured_rich_mesh
    sf = import_rings_module("synth_face")
    V, F, gt = sf.build_synthetic_face(subdivisions=5)
    mesh = make_untextured_rich_mesh("syn_face", V, F, source_path="rings:synth_face")
    topo = build_edge_topology(mesh.F)
    vis = compute_face_visibility(mesh.V, mesh.F, fymesher_bin=None)
    res = run_ours_uv_pipeline(mesh, topo, vis, ring_landmarks=gt["landmarks"], fold=True)
    assert res["fold_info"]["n_folded_charts"] >= 1
    _assert_fold_layout_valid(mesh, res)


@pytest.mark.parametrize("name", ["gas_stove", "milk_truck"])
def test_a7_fold_real_models_groups_do_not_overlap(name: str) -> None:
    mesh, res = _fold_run(name)
    _assert_fold_layout_valid(mesh, res)


def test_a1_a7_fold_evaluator_flags_flipped_self_overlap_inside_one_chart() -> None:
    """In fold mode, a flipped boundary flap overlapping its own chart must count as unintended, never an intended stack."""
    xs, ys = np.meshgrid(np.linspace(0.1, 0.9, 5), np.linspace(0.1, 0.9, 5))
    V = np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)], axis=1)
    F = []
    for j in range(4):
        for i in range(4):
            a = j * 5 + i
            F += [[a, a + 1, a + 6], [a, a + 6, a + 5]]
    F = np.array(F, dtype=np.int64)
    uvv = V[:, :2].copy()
    # Fold top boundary vertex (j=4, i=2 -> idx=22) down onto the interior of the SAME chart
    uvv[22] = [0.5, 0.15]
    uv = uvv[F]
    M = len(F)
    fg = np.zeros(M, dtype=np.int64)
    fc = np.zeros(M, dtype=np.int64)
    ev = evaluate_uv_layout(V, F, uv, build_edge_topology(F), np.ones(M), None, fg, face_chart=fc)
    assert ev["overlap_texels"] > 0, f"flipped self-overlap inside one chart was hidden as intended: {ev}"
    assert ev["intended_stack_texels"] == 0, f"single chart cannot have intended stack texels: {ev}"


# ---------------------------------------------------------------- A13: the default run is deterministic

def test_a13_default_run_is_repeatable() -> None:
    """Contract: 4 repeats give identical chart counts and seam lengths (default packer)."""
    from run_uv_spike import run_ours_uv_pipeline
    mesh, topo, vis, rings = _bench_model("boombox")
    seen = []
    for _ in range(4):
        e = run_ours_uv_pipeline(mesh, topo, vis, ring_landmarks=rings)["eval"]
        seen.append((e["n_charts"], e["seam_len_norm"], e["vis_seam_len_norm"]))
    assert len(set(seen)) == 1, f"default run is not repeatable: {seen}"


def test_a13_bitmask_packer_is_bit_identical() -> None:
    from run_uv_spike import run_ours_uv_pipeline
    mesh, topo, vis, rings = _bench_model("boombox")
    seen = []
    for _ in range(3):
        r = run_ours_uv_pipeline(mesh, topo, vis, ring_landmarks=rings, packer="bitmask")
        seen.append(r["pack_info"]["uv_corners"].tobytes())
    assert seen[0] == seen[1] == seen[2]


# ---------------------------------------------------------------- A2 / A10: texture-congruence gate on the worst region

def _box_with_logo(frac: float, subdiv: int = 5, logo_de_colour=(0.92, 0.10, 0.10)):
    """Symmetric grey box with ONE painted square on the +X face covering ~`frac` of the whole surface area."""
    import trimesh
    from mesh_io import MaterialSpec, RichMesh
    m = trimesh.creation.box(extents=(1.0, 0.8, 0.6))
    for _ in range(subdiv):
        m = m.subdivide()
    V = np.asarray(m.vertices, dtype=np.float64)
    F = np.asarray(m.faces, dtype=np.int64)
    tot = 2.0 * (1.0 * 0.8 + 1.0 * 0.6 + 0.8 * 0.6)
    vc = np.full((len(V), 3), 0.72)
    if frac > 0:
        s = math.sqrt(frac * tot)
        on = (V[:, 0] > 0.499) & (np.abs(V[:, 1] - 0.15) <= s / 2) & (np.abs(V[:, 2] - 0.10) <= s / 2)
        vc[on] = logo_de_colour
    mesh = RichMesh("box_logo", V, F, np.zeros(len(F), dtype=np.int64),
                    [MaterialSpec(0, "m", np.ones(3), None)], None, vc, True)
    return mesh


@pytest.mark.parametrize("frac", [0.0025, 0.005, 0.01, 0.03])
def test_a2_small_logo_refuses_the_fold_with_a_reason(frac: float) -> None:
    from run_uv_spike import run_ours_uv_pipeline
    from uv_common import compute_face_visibility
    mesh = _box_with_logo(frac)
    topo = build_edge_topology(mesh.F)
    vis = np.ones(len(mesh.F))
    res = run_ours_uv_pipeline(mesh, topo, vis, fold=True)
    fi = res["fold_info"]
    assert fi["n_folded_charts"] == 0, f"logo of {frac*100:.2f}% did not stop the fold: {fi['fold_events'][:2]}"
    planes = res["struct_info"]["sym_planes_checked"]
    assert planes, "no symmetry plane was even checked"
    assert all(not p["texture_check"]["accepted"] for p in planes), [p["texture_check"] for p in planes]
    assert all("region" in p["texture_check"]["reason"] for p in planes if not p["texture_check"]["accepted"])
    assert any(e["kind"] == "symmetry" and "region" in e["reason"] for e in fi["refusal_events"])


def test_a2_accepted_fold_changes_colour_less_than_the_stated_de(tmp_path) -> None:
    """No logo, plus a MILD paint difference (dE ~ 6) over a large area: accepted, and actual BAKED colour change is small."""
    from PIL import Image
    from rebake_eval import rebake_texture_to_uv
    from run_uv_spike import run_ours_uv_pipeline
    from structure_seams import GATE_REGION_DE
    from mesh_io import bilinear_sample_image, sample_base_color_at_face_bary
    from uv_common import delta_e_lab, srgb_to_lab
    mesh = _box_with_logo(0.0)
    V = mesh.V
    vc = mesh.orig_vertex_rgb.copy()
    vc[(V[:, 0] > 0.2) & (V[:, 1] > 0.0)] = [0.76, 0.72, 0.72]  # mild one-sided tint
    mesh.orig_vertex_rgb = vc
    topo = build_edge_topology(mesh.F)
    res = run_ours_uv_pipeline(mesh, topo, np.ones(len(mesh.F)), fold=True)
    assert res["fold_info"]["n_folded_charts"] >= 1, res["fold_info"]["refusal_events"]
    # Actually re-bake the texture using canonical faces first (same as pipeline) and compare baked vs original on folded faces
    canon_mask = np.zeros(len(mesh.F), dtype=bool)
    folded_mask = np.zeros(len(mesh.F), dtype=bool)
    for ch in res["unwrap_info"]["charts"]:
        if ch.fold_role in ("unique", "canonical"):
            canon_mask[ch.face_ids] = True
        elif ch.fold_role.startswith("folded"):
            folded_mask[ch.face_ids] = True
    assert folded_mask.any()
    uv = res["pack_info"]["uv_corners"]
    png = rebake_texture_to_uv(mesh, uv, tmp_path / "mild_fold_rebake.png", res=512, canonical_face_mask=canon_mask)
    baked_img = np.asarray(Image.open(png).convert("RGB"), dtype=np.uint8)
    fids = np.nonzero(folded_mask)[0]
    bary = np.full((len(fids), 3), 1.0 / 3.0)
    orig_rgb = sample_base_color_at_face_bary(mesh, fids, bary)
    baked_rgb = bilinear_sample_image(baked_img, uv[fids].mean(axis=1))
    de = delta_e_lab(srgb_to_lab(orig_rgb), srgb_to_lab(baked_rgb))
    assert float(de.max()) <= GATE_REGION_DE, f"accepted fold changed baked colour by up to dE {de.max():.1f}"


def test_a2_coarse_textured_box_logo_off_centroid_refuses_fold() -> None:
    """Even on a 12-triangle coarse box with an image texture, a 0.5% logo off face centroids must refuse the fold."""
    import trimesh
    from mesh_io import MaterialSpec, RichMesh
    from structure_seams import evaluate_plane_texture_symmetry
    m = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    V = np.asarray(m.vertices, dtype=np.float64)
    F = np.asarray(m.faces, dtype=np.int64)
    # Assign each face planar [0,1]^2 UVs; paint a small ~0.5% of total area (~3% of one +X face) red logo off-centroid
    uv_c = np.zeros((len(F), 3, 2), dtype=np.float64)
    for fi, tri in enumerate(F):
        pts = V[tri]
        nrm = np.cross(pts[1] - pts[0], pts[2] - pts[0])
        ax = int(np.argmax(np.abs(nrm)))
        c0, c1 = [i for i in range(3) if i != ax]
        uv_c[fi, :, 0] = pts[:, c0] + 0.5
        uv_c[fi, :, 1] = pts[:, c1] + 0.5
    # Put logo on +X face only by giving +X its own material with a red patch at (u=0.22..0.38, v=0.18..0.34)
    img_plain = np.full((256, 256, 3), 185, dtype=np.uint8)
    img_logo = img_plain.copy()
    # OpenGL v -> row H-1-y: paint a 42x42 patch (~2.7% of +X face = 0.45% of box surface) near corner away from centroids
    img_logo[202:244, 13:55] = [235, 25, 25]
    cen = V[F].mean(axis=1)
    fmat = (cen[:, 0] > 0.49).astype(np.int64)
    mesh = RichMesh(
        "coarse_box_logo", V, F, fmat,
        [MaterialSpec(0, "plain", np.ones(3), img_plain), MaterialSpec(1, "plus_x", np.ones(3), img_logo)],
        uv_c, None, True,
    )
    chk = evaluate_plane_texture_symmetry(mesh, np.zeros(3), np.array([1.0, 0.0, 0.0]))
    assert chk["accepted"] is False and "region" in chk["reason"], chk


def test_a10_repetition_gate_refuses_small_logo_on_one_instance() -> None:
    from mesh_io import MaterialSpec, RichMesh
    from structure_seams import evaluate_transform_texture_congruence
    box = _box_with_logo(0.0)
    logo = _box_with_logo(0.005 * 2)  # 0.5 % of the single box surface
    V = np.vstack([box.V, logo.V + np.array([3.0, 0.0, 0.0])])
    F = np.vstack([box.F, logo.F + len(box.V)])
    vc = np.vstack([box.orig_vertex_rgb, logo.orig_vertex_rgb])
    mesh = RichMesh("two", V, F, np.zeros(len(F), dtype=np.int64), [MaterialSpec(0, "m", np.ones(3), None)], None, vc, True)
    T = np.eye(4)
    T[0, 3] = 3.0
    chk = evaluate_transform_texture_congruence(mesh, np.arange(len(box.F)), np.arange(len(box.F), len(F)), T)
    assert chk["accepted"] is False and "region" in chk["reason"], chk
    clean = RichMesh("two_clean", np.vstack([box.V, box.V + np.array([3.0, 0, 0])]), np.vstack([box.F, box.F + len(box.V)]),
                     np.zeros(2 * len(box.F), dtype=np.int64), [MaterialSpec(0, "m", np.ones(3), None)], None,
                     np.vstack([box.orig_vertex_rgb, box.orig_vertex_rgb]), True)
    assert evaluate_transform_texture_congruence(clean, np.arange(len(box.F)), np.arange(len(box.F), 2 * len(box.F)), T)["accepted"]


# ---------------------------------------------------------------- A6: mirrored folds are marked in the OUTPUT

def _syn_face_fold(**kw):
    from run_uv_spike import run_ours_uv_pipeline
    from uv_common import compute_face_visibility, import_rings_module
    from mesh_io import make_untextured_rich_mesh
    sf = import_rings_module("synth_face")
    V, F, gt = sf.build_synthetic_face(subdivisions=4)
    mesh = make_untextured_rich_mesh("syn_face", V, F, source_path="rings:synth_face")
    topo = build_edge_topology(mesh.F)
    vis = compute_face_visibility(mesh.V, mesh.F, fymesher_bin=None)
    return mesh, run_ours_uv_pipeline(mesh, topo, vis, ring_landmarks=gt["landmarks"], fold=True, **kw)


def test_a6_per_face_fold_marks_and_results_keep_fold_events() -> None:
    from run_uv_spike import fold_audit_for_results
    mesh, res = _syn_face_fold()
    pk = res["pack_info"]
    assert pk["face_fold_mirrored"].shape == (len(mesh.F),) and pk["face_fold_mirrored"].dtype == bool
    assert pk["face_fold_mirrored"].any(), "a symmetric fold must mark the mirrored copy"
    assert not pk["face_fold_mirrored"].all()
    audit = fold_audit_for_results(res["fold_info"], pk)
    assert len(audit["fold_events"]) >= 1 and audit["fold_events"][0]["mirrored"] is True
    assert len(audit["per_face"]["fold_group"]) == len(mesh.F) == len(audit["per_face"]["fold_mirrored"])
    import json
    json.dumps(audit)  # must serialise
    # the mirrored faces are exactly the faces of folded_* charts that are mirrored
    exp = np.zeros(len(mesh.F), dtype=bool)
    for c in res["unwrap_info"]["charts"]:
        if c.fold_role.startswith("folded") and c.fold_mirrored:
            exp[c.face_ids] = True
    assert np.array_equal(exp, pk["face_fold_mirrored"])
    # every recorded fold_event must still refer to a folded chart and match compacted per-face fold_group
    charts = res["unwrap_info"]["charts"]
    for ev in audit["fold_events"]:
        sc = charts[ev["src_chart"]]
        assert sc.fold_role.startswith("folded"), f"detached chart still in fold_events: {ev}"
        assert ev["fold_group"] == int(sc.fold_group_id), f"stale fold_group in fold_events: {ev} vs {sc.fold_group_id}"
        assert np.all(pk["face_group"][sc.face_ids] == ev["fold_group"])


def test_a6_fold_events_group_ids_match_compacted_per_face_groups() -> None:
    """When multiple charts fold and group IDs are compacted, fold_events['fold_group'] must equal per_face fold_group."""
    from run_uv_spike import fold_audit_for_results, run_ours_uv_pipeline
    from mesh_io import make_untextured_rich_mesh
    import trimesh
    m = trimesh.creation.box(extents=(1.0, 0.8, 0.6))
    for _ in range(3):
        m = m.subdivide()
    V = np.asarray(m.vertices, dtype=np.float64)
    F = np.asarray(m.faces, dtype=np.int64)
    mesh = make_untextured_rich_mesh("box_a6", V, F)
    topo = build_edge_topology(F)
    res = run_ours_uv_pipeline(mesh, topo, np.ones(len(F)), fold=True)
    audit = fold_audit_for_results(res["fold_info"], res["pack_info"])
    assert len(audit["fold_events"]) >= 2
    charts = res["unwrap_info"]["charts"]
    fg = np.asarray(audit["per_face"]["fold_group"], dtype=np.int64)
    for ev in audit["fold_events"]:
        sc = charts[ev["src_chart"]]
        assert sc.fold_role.startswith("folded"), f"detached chart still in fold_events: {ev}"
        assert ev["fold_group"] == int(sc.fold_group_id), f"stale fold_group {ev['fold_group']} != {sc.fold_group_id}"
        assert np.all(fg[sc.face_ids] == ev["fold_group"])


def test_a6_fold_offset_u_shifts_mirrored_copies_only_when_asked() -> None:
    mesh, base = _syn_face_fold()
    mesh2, off = _syn_face_fold(fold_offset_u=True)
    b = base["pack_info"]
    assert np.array_equal(b["uv_corners_export"], b["uv_corners"]), "default: export layout == packed layout"
    o = off["pack_info"]
    m = o["face_fold_mirrored"]
    d = o["uv_corners_export"] - o["uv_corners"]
    assert np.allclose(d[m][..., 0], 1.0) and np.allclose(d[m][..., 1], 0.0)
    assert np.allclose(d[~m], 0.0)
    # the evaluated layout (stack on the same texels) is unchanged by the export shift
    assert o["uv_corners"].max() <= 1.0


# ---------------------------------------------------------------- A3 / A4: PSNR + stretch for ALL THREE arms in the table

def test_a3_a4_benchmark_table_has_psnr_and_stretch_for_every_arm() -> None:
    from run_uv_spike import format_benchmark_table
    base = {"n_charts": 5, "n_unique_groups": 5, "seam_len_norm": 1.0, "vis_seam_len_norm": 0.5, "angle_dist_mean": 1.01,
            "area_dist_p95": 1.3, "pack_eff_pct": 60.0, "reuse_factor": 1.0, "unintended_overlap_pct": 0.0,
            "n_flipped_faces_strict": 0}
    res = {"m1": {"has_texture": True, "faces": 10, "arms": {
        "ours": {**base, "angle_dist_mean": 1.14, "area_dist_p95": 2.06, "psnr_mean_db": 48.88},
        "smart_uv": {**base, "angle_dist_mean": 1.02, "area_dist_p95": 1.27, "psnr_mean_db": 50.76},
        "xatlas": {**base, "angle_dist_mean": 1.00, "area_dist_p95": 1.17, "psnr_mean_db": 50.38},
    }}, "m2": {"has_texture": False, "faces": 10, "arms": {k: dict(base) for k in ("ours", "smart_uv", "xatlas")}}}
    txt = format_benchmark_table(res)
    for needle in ("PSNR", "ang", "a95", "ours", "smart_uv", "xatlas", "48.88", "50.76", "50.38", "2.06", "1.27", "1.17", "1.14"):
        assert needle in txt, f"{needle!r} missing from table:\n{txt}"
    assert txt.count("| m1 |") == 3 and txt.count("| m2 |") == 3
    assert "n/a" in txt  # untextured model has no PSNR


# ---------------------------------------------------------------- A12: flips by the STRICT rule

def _grid_with_pulled_vertex(n: int = 8):
    xs, ys = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, n + 1))
    V = np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size)], axis=1)
    F = []
    for j in range(n):
        for i in range(n):
            a = j * (n + 1) + i
            b, c, d = a + 1, a + n + 1, a + n + 2
            F += [[a, b, d], [a, d, c]]
    F = np.array(F, dtype=np.int64)
    uvv = V[:, :2].copy()
    mid = (n // 2) * (n + 1) + n // 2
    uvv[mid] = [0.95, 0.95]  # pull one interior vertex across its neighbours: a fold-over, UV stays continuous
    return V, F, uvv[F]


def test_a12_strict_flip_rule_counts_foldovers_the_old_rule_hid() -> None:
    V, F, uv = _grid_with_pulled_vertex()
    d1, d2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    a2 = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    expect = int((a2 < 0).sum())
    assert expect > 0
    ev = evaluate_uv_layout(V, F, uv, build_edge_topology(F), np.ones(len(F)), None, None)
    assert ev["n_flipped_faces_strict"] == expect
    assert ev["flip_strict_pct"] > 0.0
    # and the repair detects exactly these faces
    from unwrap_charts import chart_defect_faces
    bad = chart_defect_faces(F, uv)
    assert bad[a2 < 0].all()


def test_a12_default_pipeline_has_zero_strict_flips_gas_stove() -> None:
    from run_uv_spike import run_ours_uv_pipeline
    mesh, topo, vis, rings = _bench_model("gas_stove")
    res = run_ours_uv_pipeline(mesh, topo, vis, ring_landmarks=rings)
    assert res["eval"]["n_flipped_faces_strict"] == 0
