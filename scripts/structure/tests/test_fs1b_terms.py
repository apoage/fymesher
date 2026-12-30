"""FYM-FS1b: sweep families (revolve / extrusion / planar) and the split of a fused component into several terms.

Ground truth is independent of the term code (tests/fs1b_shapes.py: analytic meshes and SDF surface nets)."""
import math

import numpy as np
import pytest

import terms as T
import fs1b_shapes as S

FAM = T.families()


def _search(V, F, **kw):
    return T.search(T.Region(V, F), **kw)


@pytest.mark.needs_template_cache
def test_barrel_is_found_as_a_revolve_with_a_curved_profile():
    V, F = S.barrel()
    prog = _search(V, F)
    assert prog.accepted
    assert [t.family for t in prog.terms] == ["revolve"]
    p = prog.terms[0].params
    assert abs(abs(p["axis"][2]) - 1) < 1e-3
    assert any(pc["type"] == "arc" for pc in p["profile"])          # the bulge is an arc, not a line
    assert abs(p["z1"] - p["z0"] - 1.2) < 0.02
    # independent check of the bulge: max radius 0.45 at z = 0, 0.33 at the ends
    em = FAM["revolve"].emit(p, T.Level("fine", None, 0.002))
    r = np.hypot(em.V[:, 0] - p["p0"][0], em.V[:, 1] - p["p0"][1])
    assert abs(r.max() - 0.45) < 0.01


def test_revolve_levels_drop_the_profile_then_the_sides_and_stay_closed():
    V, F = S.barrel()
    prog = _search(V, F, only=("revolve",))
    p = prog.terms[0].params
    reg = T.Region(V, F)
    tris = []
    for b in (None, 100, 1000, 10000):
        em = FAM["revolve"].emit(p, T.Level.for_budget(b, reg.area, reg.diag))
        assert S.boundary_edges(em.F) == 0
        sides = len(em.loops[0]["points"])
        assert sides % 4 == 0 and sides >= 4
        tris.append(len(em.F))
    assert tris == sorted(tris) and tris[0] < tris[-1]
    coarse = FAM["revolve"].emit(p, T.Level.for_budget(None, reg.area, reg.diag))
    assert any("profile" in d for d in coarse.dropped)                # the bulge falls away: a prism / cylinder
    assert len(coarse.loops) == 2


@pytest.mark.needs_template_cache
def test_l_prism_is_one_extrusion_with_six_straight_sides():
    L = [[-0.5, -0.5], [0.5, -0.5], [0.5, -0.1], [-0.1, -0.1], [-0.1, 0.5], [-0.5, 0.5]]
    V, F = S.grid_prism(L, -0.3, 0.3, 0.02)
    prog = _search(V, F)
    assert prog.accepted
    assert [t.family for t in prog.terms] == ["extrusion"]
    pr = prog.terms[0].params["profile"]
    assert len(pr) == 6 and all(pc["type"] == "line" for pc in pr)
    em = FAM["extrusion"].emit(prog.terms[0].params, T.Level("0.2", None, 0.2))   # notch 0.6 > resolution: kept
    assert len(em.F) == 2 * 4 + 2 * 6 and S.boundary_edges(em.F) == 0   # 2 caps of 4 ears + 6 side quads
    em = FAM["extrusion"].emit(prog.terms[0].params, T.Level("min", None, 10.0))  # coarser than the notch: dropped
    assert len(em.F) < 20 and S.boundary_edges(em.F) == 0 and em.dropped


def test_open_square_sheet_is_a_planar_term_and_stays_open():
    n = 30
    x = np.linspace(-0.5, 0.5, n)
    X, Y = np.meshgrid(x, x, indexing="ij")
    V = np.column_stack([X.ravel(), Y.ravel(), 0.1 * X.ravel()])
    F = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b, c, d = i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1
            F += [[a, b, c], [a, c, d]]
    prog = _search(V, np.asarray(F))
    assert prog.accepted and prog.terms[0].family == "planar"
    em = FAM["planar"].emit(prog.terms[0].params, T.Level("min", None, 10.0))
    assert len(em.F) == 2 and S.boundary_edges(em.F) == 4


@pytest.mark.needs_template_cache
@pytest.mark.parametrize("name,expect", [("box_boss", ["box", "cylinder"]), ("two_boxes", ["box", "box"]),
                                         ("tpipe", ["cylinder", "cylinder"])])
def test_fused_union_saved_as_one_component_splits_into_its_terms(name, expect):
    from fym_io import mesh_components
    V, F = S.union(name)
    assert mesh_components(V, F)[0] == 1
    prog = _search(V, F)
    assert prog.accepted
    assert sorted(t.family for t in prog.terms) == sorted(expect)


def test_union_loss_does_not_count_faces_buried_in_another_term():
    V, F = S.union("two_boxes")
    reg = T.Region(V, F)
    lvl = T.fit_level(reg)
    # the two GT boxes (the upper one reaching 0.2 into the lower one: its bottom face is buried)
    b1 = T.Fit("box", {"c": [0, 0, -0.3], "R": np.eye(3).tolist(), "half": [0.8, 0.6, 0.3], "bevel": 0.0}, 0, {})
    b2 = T.Fit("box", {"c": [0.15, 0.05, 0.2], "R": np.eye(3).tolist(), "half": [0.4, 0.3, 0.4], "bevel": 0.0}, 0, {})
    plain = T.common_loss(reg, *T._union_xy([b1, b2], lvl))[1]["dist_out"]
    union = T.union_loss(reg, [b1, b2], lvl)[1]["dist_out"]
    assert union < 0.5 * plain


def test_boundary_loop_survives_a_pinch_vertex():
    # two squares (CCW faces) touching at one corner vertex 2: the old first-edge walk lost the outer cycle
    from terms.sweeps import _boundary_loops
    F = np.array([[0, 1, 2], [0, 2, 3], [2, 4, 5], [2, 5, 6]])
    loops = _boundary_loops(F)
    assert sum(len(l) for l in loops) == 8          # every boundary edge is used exactly once
    assert all(len(l) >= 3 for l in loops)


def test_tilted_extrusion_axis_is_refined_on_the_caps():
    # an L prism tilted by 4 degrees: the proposal frames are off by a few degrees, the caps give the axis
    poly = [(-0.6, -0.5), (0.6, -0.5), (0.6, -0.15), (-0.25, -0.15), (-0.25, 0.5), (-0.6, 0.5)]
    V, F = S.grid_prism(poly, -0.4, 0.4, 0.02)
    a = math.radians(4.0)
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    V = V @ Rx.T
    reg = T.Region(V, F)
    best = min((FAM["extrusion"].fit(c, reg) for c in FAM["extrusion"].propose(reg)), key=lambda f: f.loss)
    w = np.asarray(best.params["w"])
    assert abs(abs(w @ (Rx @ np.array([0, 0, 1.0]))) - 1) < 1e-3
    assert best.loss <= T.ACCEPT_LOSS
