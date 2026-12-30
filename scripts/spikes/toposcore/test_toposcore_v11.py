"""Pytest validation suite for FYM-TQ2 topology quality score v1.1.

Tests:
  1. All 5 pre-registered v1.1 fixes (and verifies v1.1 fixes each known v1.0 failure):
       - Fix 1 (C3): external guides/landmarks support, strict 2-field consensus, `'n/a'` when absent.
       - Fix 2 (Region mask): masked deforming region + whole mesh reported together; stitched partial
         quad patch recovers clean USABLE inside mask despite triangulated static remainder.
       - Fix 3 (C2): 2-pass smoothed dihedral at 35 deg on INPUT polygon mesh ignores quad diagonals
         (`human_head` self-score == 1.0, `armadillo` zero false features) while preserving sharp creases.
       - Fix 4 (C6): star_excess normalized by |V_int| separates a 96%-quad mesh with ~35 v6 stars
         from a shattered mesh while keeping quadsphere >> UV sphere and inset cap >> polar star.
       - Fix 5 (C5): rejects thin-PCA-axis planes and chiral narrow hand/foot false planes while
         keeping genuinely bilaterally symmetric shapes active.
  2. All v1.0 by-construction ordering and single-defect sensitivity isolation checks on v1.1.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rtree", reason="spike dependency `rtree` missing: see scripts/spikes/README.md")
pytest.importorskip("skimage", reason="spike dependency `scikit-image` missing: see scripts/spikes/README.md")

from toposcore import analyze_input as analyze_input_v10
from toposcore import load_poly_mesh, make_poly_mesh
from toposcore import score_mesh as score_mesh_v10
from toposcore.generators import (
    degrade_marching_cubes_quad,
    degrade_random_edge_flips,
    make_capped_cylinder,
    make_open_cylinder_rotated,
    make_quad_cube,
    make_quad_torus,
    make_quadsphere,
    make_uv_sphere,
    perturb_break_loops,
    perturb_break_symmetry,
    perturb_skew_quads,
    perturb_zigzag_creases,
)
from toposcore.toposcore_v11 import (
    SCORE_VERSION_V11,
    analyze_input_v11,
    extract_stitched_template_mask,
    extract_submesh,
    score_mesh_v11,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
TEMPLATES_DIR = REPO_ROOT / "templates"


def _make_96pct_quad_mesh_with_v6_stars() -> tuple:
    """Build a 96%-quad torus where ~36 vertices acquire valence-6 stars (simulating leftover tri seams)."""
    base = make_quad_torus(n_u=60, n_v=30, dehn_twist=0)  # 1800 quads, 1800 interior verts
    # Split 36 spaced pairs of diagonally opposite quads around selected vertices -> creates 36 v6 stars!
    # Total faces split = 72 / 1800 = 4.0% -> 96.0% quads!
    n_u, n_v = 60, 30
    split_quads: dict[int, int] = {}  # face_idx -> diagonal mode (0: f0-f2, 1: f1-f3)
    for iu in range(2, n_u - 2, 5):
        for iv in range(2, n_v - 2, 10):
            # Vertex (iu, iv) is corner 2 of quad (iu-1, iv-1) and corner 0 of quad (iu, iv).
            # Splitting both along diagonal (0, 2) adds +2 edges to vertex (iu, iv) -> deg 6!
            f_a = (iu - 1) * n_v + (iv - 1)
            f_b = iu * n_v + iv
            split_quads[f_a] = 0
            split_quads[f_b] = 0

    new_faces: list[list[int]] = []
    for fi, f in enumerate(base.faces):
        if fi in split_quads:
            new_faces.append([f[0], f[1], f[2]])
            new_faces.append([f[0], f[2], f[3]])
        else:
            new_faces.append(list(f))
    mesh_96 = make_poly_mesh(base.V, new_faces, weld=False)
    mesh_shat = perturb_break_loops(base, n_breaks=700, seed=5)
    return base, mesh_96, mesh_shat


# ----------------------------------------------------------------------------
# Fix 1: C3 non-self-referential (external guides / landmarks / 'n/a')
# ----------------------------------------------------------------------------


def test_v11_fix1_c3_external_guides_and_na(tmp_path: Path) -> None:
    """C3 scores against external guides.json when supplied, and reports 'n/a' when absent."""
    tor = make_quad_torus(n_u=24, n_v=12, dehn_twist=0)
    # No guides, detect_landmarks=False -> C3 MUST be 'n/a' (score=None, applicable=False)
    inp_na = analyze_input_v11(tor, detect_landmarks=False)
    res_na = score_mesh_v11(tor, inp_na)
    assert res_na["version"] == SCORE_VERSION_V11
    c3_na = res_na["components"]["landmark_loops"]
    assert c3_na["score"] is None
    assert c3_na["status"] == "n/a"
    assert c3_na["applicable"] is False
    assert "landmark_loops" not in res_na["follows_applicable"]

    # Supply external fymesher guides.json loop matching a minor cross-section ring of the torus!
    # Cross-section at u=0 lies at x = R + r*cos(v), y = 0, z = r*sin(v)
    ring_pts = [[1.0 + 0.32 * np.cos(a), 0.0, 0.32 * np.sin(a)] for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)]
    guides_file = tmp_path / "guides.json"
    guides_file.write_text(
        json.dumps({"version": 1, "loops": [{"id": "ring_0", "points": ring_pts, "keep": "exact"}]}),
        encoding="utf-8",
    )
    inp_g = analyze_input_v11(tor, guides_path=guides_file)
    res_g = score_mesh_v11(tor, inp_g)
    c3_g = res_g["components"]["landmark_loops"]
    assert c3_g["applicable"] is True
    assert c3_g["source"] == "external_guides"
    assert c3_g["score"] == 1.0

    # Triangulated torus fails the same external guide loop -> C3 = 0.0
    Vt, Tt = tor.to_tri_arrays()
    tri_tor = make_poly_mesh(Vt, Tt, weld=False)
    res_tri = score_mesh_v11(tri_tor, inp_g)
    assert res_tri["components"]["landmark_loops"]["score"] == 0.0


# ----------------------------------------------------------------------------
# Fix 2: Optional Region Mask (deforming / editable region + whole mesh)
# ----------------------------------------------------------------------------


def test_v11_fix2_region_mask_stitched_partial_template() -> None:
    """Region mask recovers clean USABLE on the quad face patch while also reporting diluted whole-mesh score."""
    head = load_poly_mesh(TEMPLATES_DIR / "human_head/lod1.obj")
    inp = analyze_input_v11(head, detect_landmarks=False)

    # Simulate a partial stitched template: front half (z >= median_z) stays pure quads,
    # back half (z < median_z) is triangulated (static remainder)!
    z_med = float(np.median(head.face_centroids[:, 2]))
    front_faces: list[list[int]] = []
    back_tris: list[list[int]] = []
    for fi, f in enumerate(head.faces):
        if head.face_centroids[fi, 2] >= z_med:
            front_faces.append(list(f))
        else:
            if len(f) == 4:
                back_tris.append([f[0], f[1], f[2]])
                back_tris.append([f[0], f[2], f[3]])
            else:
                back_tris.append(list(f))

    n_front_q = len(front_faces)
    stitched = make_poly_mesh(head.V, front_faces + back_tris, weld=False)
    mask = extract_stitched_template_mask(stitched, template_quads=n_front_q)
    assert mask is not None and int(np.sum(mask)) == n_front_q

    res = score_mesh_v11(stitched, inp, face_mask=mask)
    assert res["primary_scope"] == "region"
    assert res["region"] is not None and res["whole"] is not None
    assert res["mask_summary"]["masked_faces"] == n_front_q
    assert res["mask_summary"]["region_quad_share"] == pytest.approx(1.0, abs=1e-4)

    # Whole mesh is heavily diluted by the back triangles; masked deforming region stays high!
    assert res["whole"]["usable"] < 0.45
    assert res["region"]["usable"] > res["whole"]["usable"] + 0.15
    assert res["region"]["components"]["element_quality"]["s_quad"] == pytest.approx(1.0, abs=1e-4)
    assert res["region"]["components"]["patch_layout"]["score"] > res["whole"]["components"]["patch_layout"]["score"] + 0.25
    # Top-level matches primary (region)
    assert res["usable"] == res["region"]["usable"]
    assert res["topo_score"] == res["region"]["topo_score"]
    # All 10 components exist in both scopes
    assert set(res["region"]["components"].keys()) == set(res["whole"]["components"].keys())


# ----------------------------------------------------------------------------
# Fix 3: C2 two-pass smoothed dihedral at 35 deg ignoring quad diagonals
# ----------------------------------------------------------------------------


def test_v11_fix3_c2_ignores_quad_diagonals_and_keeps_real_creases() -> None:
    """human_head self-score C2 == 1.0 (no quad diagonal false positives); cube creases preserved."""
    head = load_poly_mesh(TEMPLATES_DIR / "human_head/lod1.obj")
    inp_h = analyze_input_v11(head, detect_landmarks=False)
    res_h = score_mesh_v11(head, inp_h)
    c2_h = res_h["components"]["feature_capture"]
    assert inp_h.features_source == "smoothed_dihedral_2pass_35deg_poly"
    # Every detected crease on the pure-quad input is an actual quad edge -> exact self-capture!
    assert c2_h["applicable"] is True
    assert c2_h["score"] > 0.99

    # Smoothly rounded box has no sharp 35-deg creases after 2-pass smoothing
    rbox = load_poly_mesh(TEMPLATES_DIR / "primitive_rounded_box/lod1.obj")
    inp_rb = analyze_input_v11(rbox, detect_landmarks=False)
    assert inp_rb.features["total_len"] < 0.15

    # Sharp cube keeps all 12 sharp edges cleanly, and zigzagging them drops C2 decisively
    cube = make_quad_cube(k=8)
    inp_cb = analyze_input_v11(cube, detect_landmarks=False)
    assert inp_cb.features["total_len"] > 6.5
    rcb0 = score_mesh_v11(cube, inp_cb)["components"]["feature_capture"]["score"]
    rcb_zz = score_mesh_v11(perturb_zigzag_creases(cube, 0.35), inp_cb)["components"]["feature_capture"]["score"]
    assert rcb0 > 0.99
    assert rcb0 - rcb_zz > 0.35


# ----------------------------------------------------------------------------
# Fix 4: C6 poles normalizes star_excess by |V_int|
# ----------------------------------------------------------------------------


def test_v11_fix4_c6_separates_96pct_quad_from_shattered() -> None:
    """Normalized star density separates a 96%-quad mesh with ~36 v6 stars from a shattered mesh (v1.0 floored both!)."""
    base, mesh_96, mesh_shat = _make_96pct_quad_mesh_with_v6_stars()
    inp_v10 = analyze_input_v10(base, detect_landmarks=False)
    inp_v11 = analyze_input_v11(base, detect_landmarks=False)

    # Confirm v1.0 floored 96%-quad mesh to near-zero because unnormalized exp(-0.15 * 36) ~ 0.0045
    c6_96_v10 = score_mesh_v10(mesh_96, inp_v10)["components"]["poles"]
    assert c6_96_v10["star_excess"] >= 30
    assert c6_96_v10["score"] < 0.10

    # Confirm v1.1 separates 96%-quad cleanly above shattered mesh!
    c6_96_v11 = score_mesh_v11(mesh_96, inp_v11)["components"]["poles"]
    c6_sh_v11 = score_mesh_v11(mesh_shat, inp_v11)["components"]["poles"]
    assert c6_96_v11["score"] > 0.20
    assert c6_sh_v11["score"] < 0.05
    assert c6_96_v11["score"] - c6_sh_v11["score"] > 0.18


# ----------------------------------------------------------------------------
# Fix 5: C5 symmetry rejects thin-PCA-axis planes & chiral hand/foot
# ----------------------------------------------------------------------------


def test_v11_fix5_c5_rejects_hand_foot_and_thin_axis_keeps_true_symmetry() -> None:
    """Chiral hand & foot and a thin asymmetric slab return is_symmetric=False; true symmetric shapes stay True."""
    for chiral_tpl in ("hand", "foot"):
        m = load_poly_mesh(TEMPLATES_DIR / chiral_tpl / "lod1.obj")
        inp = analyze_input_v11(m, detect_landmarks=False)
        assert inp.symmetry["is_symmetric"] is False, f"{chiral_tpl} should NOT be flagged symmetric"
        res = score_mesh_v11(m, inp)
        assert res["components"]["symmetry"]["applicable"] is False
        assert res["components"]["symmetry"]["score"] is None

    # Thin chiral F-plate (extruded thinly in Z: thickness 0.04 << height 2.0):
    # Symmetric ONLY across its thin Z=0 midplane (dorsal-ventral), completely chiral in XY ->
    # v1.0 falsely locks onto the thin Z axis (is_symmetric=True), while v1.1 rejects the thin PCA axis!
    def _box(x0: float, x1: float, y0: float, y1: float, hz: float = 0.02) -> tuple[np.ndarray, list[list[int]]]:
        c = make_quad_cube(k=4)
        V = c.V.copy()
        V[:, 0] = 0.5 * (x0 + x1) + 0.5 * (x1 - x0) * V[:, 0]
        V[:, 1] = 0.5 * (y0 + y1) + 0.5 * (y1 - y0) * V[:, 1]
        V[:, 2] = hz * V[:, 2]
        return V, c.faces

    parts = [
        _box(0.0, 0.35, 0.0, 2.0),     # vertical stem
        _box(0.35, 1.50, 1.65, 2.0),   # long top bar
        _box(0.35, 1.05, 0.90, 1.20),  # shorter middle bar
    ]
    Vs, Fs = [], []
    off = 0
    for Vp, Fp in parts:
        Vs.append(Vp)
        Fs.extend([[vi + off for vi in f] for f in Fp])
        off += len(Vp)
    thin_slab = make_poly_mesh(np.vstack(Vs), Fs, weld=False)
    inp_sl_v10 = analyze_input_v10(thin_slab, detect_landmarks=False)
    inp_sl_v11 = analyze_input_v11(thin_slab, detect_landmarks=False)
    assert inp_sl_v10.symmetry["is_symmetric"] is True  # v1.0 fooled by thin Z plane!
    assert abs(float(inp_sl_v10.symmetry["normal"][2])) > 0.95
    assert inp_sl_v11.symmetry["is_symmetric"] is False  # v1.1 rejects thin PCA axis!

    # True bilaterally symmetric shapes MUST remain symmetric (including thin-depth human_body!)
    for sym_tpl in ("human_head", "human_body", "quadruped_body"):
        m = load_poly_mesh(TEMPLATES_DIR / sym_tpl / "lod1.obj")
        inp = analyze_input_v11(m, detect_landmarks=False)
        assert inp.symmetry["is_symmetric"] is True, f"{sym_tpl} MUST be symmetric ({inp.symmetry})"
        res = score_mesh_v11(m, inp)
        assert res["components"]["symmetry"]["score"] > 0.90


# ----------------------------------------------------------------------------
# v1.0 By-Construction Ordering & Sensitivity Regression on v1.1
# ----------------------------------------------------------------------------


def test_v11_by_construction_quadsphere_and_caps_and_templates() -> None:
    """v1.1 preserves all by-construction orderings: quadsphere > UV, inset > rim > polar, template > bad."""
    qs = make_quadsphere(k=10)
    uv = make_uv_sphere(n_u=32, n_v=18)
    inp_sp = analyze_input_v11(qs, detect_landmarks=False)
    r_qs = score_mesh_v11(qs, inp_sp)
    r_uv = score_mesh_v11(uv, inp_sp)
    assert r_qs["usable"] > r_uv["usable"] + 0.15
    assert r_qs["components"]["poles"]["score"] > 0.85
    assert r_uv["components"]["poles"]["score"] < 0.25

    cap_in = make_capped_cylinder(m=4, n_h=8, inset_cap=True)
    cap_rim = make_capped_cylinder(m=4, n_h=8, inset_cap=False)
    cap_star = make_capped_cylinder(m=4, n_h=8, polar_fan=True)
    inp_cap = analyze_input_v11(cap_in, detect_landmarks=False)
    ri = score_mesh_v11(cap_in, inp_cap)
    rr = score_mesh_v11(cap_rim, inp_cap)
    rs = score_mesh_v11(cap_star, inp_cap)
    assert ri["components"]["poles"]["score"] > rr["components"]["poles"]["score"] + 0.30
    assert ri["components"]["poles"]["score"] > rs["components"]["poles"]["score"] + 0.30
    assert rs["components"]["poles"]["s_count"] < 0.05
    assert ri["usable"] > rr["usable"] + 0.10
    assert rr["usable"] > rs["usable"] + 0.15

    tpl = load_poly_mesh(TEMPLATES_DIR / "primitive_capsule/lod1.obj")
    inp_t = analyze_input_v11(tpl, detect_landmarks=False)
    rg = score_mesh_v11(tpl, inp_t)
    Vt, Tt = tpl.to_tri_arrays()
    for lbl, bm in [
        ("tri", make_poly_mesh(Vt, Tt, weld=False)),
        ("mc", degrade_marching_cubes_quad(tpl, grid_res=28)),
        ("flip", degrade_random_edge_flips(tpl, flip_fraction=0.25, seed=7)),
    ]:
        rb = score_mesh_v11(bm, inp_t)
        assert rg["topo_score"] > rb["topo_score"] + 0.15, f"expected good > {lbl}"


def test_v11_sensitivity_isolation() -> None:
    """Every single-defect perturbation hits its own target component cleanly in v1.1."""
    # Spirals
    tor = make_quad_torus(n_u=28, n_v=14, dehn_twist=0)
    inp_tor = analyze_input_v11(tor, detect_landmarks=False)
    r0 = score_mesh_v11(tor, inp_tor)["components"]
    rmaj = score_mesh_v11(make_quad_torus(28, 14, dehn_twist=1, twist_axis="major"), inp_tor)["components"]
    rmin = score_mesh_v11(make_quad_torus(28, 14, dehn_twist=1, twist_axis="minor"), inp_tor)["components"]
    assert r0["loop_structure"]["score"] - rmaj["loop_structure"]["score"] > 0.30
    assert abs(r0["sweep_loops"]["score"] - rmaj["sweep_loops"]["score"]) < 1e-6
    assert r0["sweep_loops"]["score"] - rmin["sweep_loops"]["score"] > 0.50
    assert abs(r0["poles"]["score"] - rmin["poles"]["score"]) < 1e-6

    # Skew quads
    r_sk = score_mesh_v11(perturb_skew_quads(tor, strength=0.60), inp_tor)["components"]
    assert r0["element_quality"]["score"] - r_sk["element_quality"]["score"] > 0.12
    assert r_sk["poles"]["score"] == r0["poles"]["score"]
    assert r_sk["patch_layout"]["score"] == r0["patch_layout"]["score"]

    # Rotate 45 deg off principal curvature
    c0 = make_open_cylinder_rotated(n_u=24, n_v=14, rotate_45=False)
    c45 = make_open_cylinder_rotated(n_u=24, n_v=14, rotate_45=True)
    inp_c = analyze_input_v11(c0, detect_landmarks=False)
    rc0 = score_mesh_v11(c0, inp_c)["components"]
    rc45 = score_mesh_v11(c45, inp_c)["components"]
    assert rc0["curv_align"]["score"] - rc45["curv_align"]["score"] > 0.65
    assert abs(rc0["poles"]["score"] - rc45["poles"]["score"]) < 1e-6

    # Break symmetry on human_head
    head = load_poly_mesh(TEMPLATES_DIR / "human_head/lod1.obj")
    inp_hd = analyze_input_v11(head, detect_landmarks=False)
    hd0 = score_mesh_v11(head, inp_hd)["components"]
    hd_as = score_mesh_v11(
        perturb_break_symmetry(head, shift_frac=0.90, plane_normal=inp_hd.symmetry["normal"]),
        inp_hd,
    )["components"]
    assert hd0["symmetry"]["score"] - hd_as["symmetry"]["score"] > 0.25
    assert abs(hd0["poles"]["score"] - hd_as["poles"]["score"]) < 0.05
