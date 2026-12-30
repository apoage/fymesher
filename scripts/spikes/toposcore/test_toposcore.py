"""Pytest validation suite for FYM-TQ1 topology quality score (by-construction ordering & sensitivity)."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rtree", reason="spike dependency `rtree` missing: see scripts/spikes/README.md")
pytest.importorskip("skimage", reason="spike dependency `scikit-image` missing: see scripts/spikes/README.md")

from toposcore import analyze_input, load_poly_mesh, make_poly_mesh, score_mesh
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

REPO_ROOT = Path(__file__).resolve().parents[3]
TEMPLATES_DIR = REPO_ROOT / "templates"


def test_triangle_mesh_defined_low_loop_score() -> None:
    """A pure triangle mesh must return finite scores in [0, 1] with loop_structure=0 and sweep_loops=0."""
    cyl = make_open_cylinder_rotated(n_u=20, n_v=12, rotate_45=False)
    inp = analyze_input(cyl, detect_landmarks=False)
    V_t, T_t = cyl.to_tri_arrays()
    tri_mesh = make_poly_mesh(V_t, T_t, weld=False)

    res = score_mesh(tri_mesh, inp)
    assert res["follows"] is not None and 0.0 <= res["follows"] <= 1.0
    assert 0.0 <= res["usable"] <= 1.0
    assert res["components"]["loop_structure"]["score"] == 0.0
    assert res["components"]["sweep_loops"]["score"] == 0.0
    assert res["components"]["patch_layout"]["score"] < 0.1
    assert res["components"]["element_quality"]["s_quad"] == 0.0
    assert res["usable"] < 0.45


def test_by_construction_quadsphere_beats_uv_sphere_pole_stars() -> None:
    """Quadsphere (8 v3 poles) must decisively beat UV sphere with two high-valence pole stars."""
    qs = make_quadsphere(k=10)
    uv = make_uv_sphere(n_u=32, n_v=18)
    inp = analyze_input(qs, detect_landmarks=False)

    r_qs = score_mesh(qs, inp)
    r_uv = score_mesh(uv, inp)

    assert r_qs["usable"] > r_uv["usable"] + 0.15
    assert r_qs["components"]["poles"]["score"] > 0.85
    assert r_uv["components"]["poles"]["score"] < 0.25
    assert r_uv["components"]["poles"]["star_excess"] >= 40


def test_by_construction_template_beats_tri_mc_and_flipped() -> None:
    """Artist template (primitive_capsule LOD1) beats triangulated, MC-quadrangulated, and edge-flipped."""
    tpl = load_poly_mesh(TEMPLATES_DIR / "primitive_capsule/lod1.obj")
    inp = analyze_input(tpl, detect_landmarks=False)

    V_t, T_t = tpl.to_tri_arrays()
    tri_m = make_poly_mesh(V_t, T_t, weld=False)
    mc_m = degrade_marching_cubes_quad(tpl, grid_res=28)
    flip_m = degrade_random_edge_flips(tpl, flip_fraction=0.25, seed=7)

    r_good = score_mesh(tpl, inp)
    r_tri = score_mesh(tri_m, inp)
    r_mc = score_mesh(mc_m, inp)
    r_flip = score_mesh(flip_m, inp)

    for label, r_bad in [("tri", r_tri), ("mc_quad", r_mc), ("flipped", r_flip)]:
        assert r_good["topo_score"] > r_bad["topo_score"] + 0.15, f"expected good > {label}: {r_good['topo_score']} vs {r_bad['topo_score']}"
        assert r_good["usable"] > r_bad["usable"] + 0.15, f"expected good usable > {label}"
        assert r_good["follows"] > r_bad["follows"] + 0.05, f"expected good follows > {label}"


def test_by_construction_organic_template_beats_degraded() -> None:
    """Artist organic template (human_head LOD1) beats triangulated and randomly edge-flipped copies."""
    head = load_poly_mesh(TEMPLATES_DIR / "human_head/lod1.obj")
    inp = analyze_input(head, detect_landmarks=False)
    V_t, T_t = head.to_tri_arrays()
    tri_h = make_poly_mesh(V_t, T_t, weld=False)
    flip_h = degrade_random_edge_flips(head, flip_fraction=0.20, seed=42)

    r_good = score_mesh(head, inp)
    r_tri = score_mesh(tri_h, inp)
    r_flip = score_mesh(flip_h, inp)

    assert r_good["topo_score"] > r_flip["topo_score"] + 0.12
    assert r_good["topo_score"] > r_tri["topo_score"] + 0.15
    assert r_good["usable"] > r_tri["usable"] + 0.35
    assert r_good["components"]["symmetry"]["score"] > 0.90
    assert r_flip["components"]["loop_structure"]["score"] < r_good["components"]["loop_structure"]["score"] - 0.15


def test_by_construction_topology_rule_caps() -> None:
    """FILL_CYL_CAP_INSET_GRID > FILL_CYL_CAP_GRID (poles on rim) > FILL_CYL_CAP_POLAR_WARNING (v16 star)."""
    good_cap = make_capped_cylinder(m=4, n_h=8, inset_cap=True)
    rim_pole_cap = make_capped_cylinder(m=4, n_h=8, inset_cap=False)
    star_cap = make_capped_cylinder(m=4, n_h=8, polar_fan=True)
    inp = analyze_input(good_cap, detect_landmarks=False)

    r_inset = score_mesh(good_cap, inp)
    r_rim = score_mesh(rim_pole_cap, inp)
    r_star = score_mesh(star_cap, inp)

    assert r_inset["components"]["poles"]["score"] > r_rim["components"]["poles"]["score"] + 0.30
    assert r_inset["components"]["poles"]["score"] > r_star["components"]["poles"]["score"] + 0.30
    assert r_rim["components"]["poles"]["s_place"] < 0.05
    assert r_star["components"]["poles"]["s_count"] < 0.05
    assert r_inset["usable"] > r_rim["usable"] + 0.10
    assert r_rim["usable"] > r_star["usable"] + 0.15


def test_sensitivity_poles_onto_creases_is_isolated() -> None:
    """Moving mandatory poles from flat cap onto 90-deg rim hits poles strongly while keeping capture/loops intact."""
    good_cap = make_capped_cylinder(m=4, n_h=8, inset_cap=True)
    rim_cap = make_capped_cylinder(m=4, n_h=8, inset_cap=False)
    inp = analyze_input(good_cap, detect_landmarks=False)

    r0 = score_mesh(good_cap, inp)["components"]
    r1 = score_mesh(rim_cap, inp)["components"]

    assert r0["poles"]["score"] - r1["poles"]["score"] > 0.35
    assert abs(r0["feature_capture"]["score"] - r1["feature_capture"]["score"]) < 0.05
    assert abs(r0["sweep_loops"]["score"] - r1["sweep_loops"]["score"]) < 0.05
    assert abs(r0["curv_align"]["score"] - r1["curv_align"]["score"]) < 0.05


def test_sensitivity_spirals_on_torus_is_isolated() -> None:
    """Dehn-twisting a clean torus into a 1-strand spiral hits loop_structure (& sweep_loops when minor-twisted)."""
    clean = make_quad_torus(n_u=28, n_v=14, dehn_twist=0)
    spiral_major = make_quad_torus(n_u=28, n_v=14, dehn_twist=1, twist_axis="major")
    spiral_minor = make_quad_torus(n_u=28, n_v=14, dehn_twist=1, twist_axis="minor")
    inp = analyze_input(clean, detect_landmarks=False)

    r0 = score_mesh(clean, inp)["components"]
    rmaj = score_mesh(spiral_major, inp)["components"]
    rmin = score_mesh(spiral_minor, inp)["components"]

    # Major twist: spirals longitudinal loops ONLY; minor cross-section rings stay closed!
    assert rmaj["loop_structure"]["spiral_loop_count"] >= 1
    assert r0["loop_structure"]["score"] - rmaj["loop_structure"]["score"] > 0.30
    assert abs(r0["sweep_loops"]["score"] - rmaj["sweep_loops"]["score"]) < 1e-6
    assert abs(r0["poles"]["score"] - rmaj["poles"]["score"]) < 1e-6
    assert abs(r0["patch_layout"]["score"] - rmaj["patch_layout"]["score"]) < 1e-6
    assert abs(r0["density_fit"]["score"] - rmaj["density_fit"]["score"]) < 0.05

    # Minor twist: spirals cross-section rings -> hits BOTH loop_structure and sweep_loops, poles/patches still 1.0!
    assert rmin["loop_structure"]["spiral_loop_count"] >= 1
    assert r0["loop_structure"]["score"] - rmin["loop_structure"]["score"] > 0.30
    assert r0["sweep_loops"]["score"] - rmin["sweep_loops"]["score"] > 0.50
    assert abs(r0["poles"]["score"] - rmin["poles"]["score"]) < 1e-6
    assert abs(r0["patch_layout"]["score"] - rmin["patch_layout"]["score"]) < 1e-6


def test_sensitivity_break_loops_and_skew_and_curv_and_sym() -> None:
    """Single-defect perturbations each hit their intended component."""
    # 1. Break loops on clean torus
    tor = make_quad_torus(n_u=24, n_v=12, dehn_twist=0)
    inp_tor = analyze_input(tor, detect_landmarks=False)
    r_tor = score_mesh(tor, inp_tor)["components"]
    r_brk = score_mesh(perturb_break_loops(tor, n_breaks=8), inp_tor)["components"]
    assert r_tor["loop_structure"]["score"] - r_brk["loop_structure"]["score"] > 0.25
    assert abs(r_tor["density_fit"]["score"] - r_brk["density_fit"]["score"]) < 0.05

    # 2. Skew quads on clean torus (same connectivity -> poles/loops/patches unchanged!)
    r_skew = score_mesh(perturb_skew_quads(tor, strength=0.60), inp_tor)["components"]
    assert r_tor["element_quality"]["score"] - r_skew["element_quality"]["score"] > 0.12
    assert r_skew["poles"]["score"] == r_tor["poles"]["score"]
    assert r_skew["patch_layout"]["score"] == r_tor["patch_layout"]["score"]

    # 3. Rotate 45 deg off principal curvature on smooth open cylinder
    c0 = make_open_cylinder_rotated(n_u=24, n_v=14, rotate_45=False)
    c45 = make_open_cylinder_rotated(n_u=24, n_v=14, rotate_45=True)
    inp_c = analyze_input(c0, detect_landmarks=False)
    rc0 = score_mesh(c0, inp_c)["components"]
    rc45 = score_mesh(c45, inp_c)["components"]
    assert rc0["curv_align"]["score"] - rc45["curv_align"]["score"] > 0.65
    assert abs(rc0["poles"]["score"] - rc45["poles"]["score"]) < 1e-6

    # 4. Break bilateral symmetry on human_head (unique X=0 plane) across its actual symmetry plane
    head = load_poly_mesh(TEMPLATES_DIR / "human_head/lod1.obj")
    inp_hd = analyze_input(head, detect_landmarks=False)
    hd0 = score_mesh(head, inp_hd)["components"]
    hd_asym = score_mesh(
        perturb_break_symmetry(head, shift_frac=0.90, plane_normal=inp_hd.symmetry["normal"]),
        inp_hd,
    )["components"]
    assert hd0["symmetry"]["score"] - hd_asym["symmetry"]["score"] > 0.25
    assert abs(hd0["poles"]["score"] - hd_asym["poles"]["score"]) < 0.05

    # 5. Zig-zag sharp creases on cube
    cube = make_quad_cube(k=8)
    inp_cb = analyze_input(cube, detect_landmarks=False)
    rcb0 = score_mesh(cube, inp_cb)["components"]
    rcb_zz = score_mesh(perturb_zigzag_creases(cube, amp_frac=0.35), inp_cb)["components"]
    assert rcb0["feature_capture"]["score"] - rcb_zz["feature_capture"]["score"] > 0.35
    assert abs(rcb0["patch_layout"]["score"] - rcb_zz["patch_layout"]["score"]) < 1e-6
