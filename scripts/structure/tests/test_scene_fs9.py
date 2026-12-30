"""FYM-FS9: the head cage ladder (terms/head_cages.py), its placement (scene_head.py) and the need-based budget.

Ground truth is built without the term code where it can be: closed-manifold checks count edges directly, the
allocation is checked against closed-form curves, the placement against a similarity transform applied by hand."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from terms import head_cages as HC  # noqa: E402
from terms.loops_measure import closed_quad_loops, loops_around  # noqa: E402
import scene_head as SH  # noqa: E402

TARGETS = {"cage_60": 60, "cage_250": 250, "cage_1000": 1000, "cage_3000": 3000}


def _edges(Q):
    d = np.stack([Q, np.roll(Q, -1, 1)], 2).reshape(-1, 2)
    _, dc = np.unique(d, axis=0, return_counts=True)
    _, uc = np.unique(np.sort(d, 1), axis=0, return_counts=True)
    return dc, uc


def _lod2():
    from terms.template import load_template
    lod = load_template("human_head").lods[-1]
    return np.asarray(lod["V"], float)


@pytest.fixture(scope="module")
def ladder():
    return HC.load_ladder()


def test_closed_fine_head_is_a_closed_all_quad_genus0_solid():
    f = HC.closed_fine_head()
    V, Q = f["V"], f["Q"]
    dc, uc = _edges(Q)
    assert Q.shape[1] == 4
    assert (uc == 2).all() and (dc == 1).all()              # closed 2-manifold, consistently oriented
    assert len(V) - len(uc) + len(Q) == 2                   # Euler: genus 0
    assert HC.signed_volume(V, Q) > 0
    assert f["report"]["mouth_closed"].startswith("zipped")
    assert f["report"]["rings_trimmed"]["eye_R"] == 1 and f["report"]["rings_trimmed"]["mouth"] >= 1
    # every vertex is the same linear combination of LOD2 vertices that the stored weights say
    W = f["W"].matrix(f["n_base"])
    assert np.abs(W @ _lod2() - V).max() < 1e-9


def test_dissolve_doublets_merges_the_two_quads():
    # a cube whose top face (4, 5, 6, 7) is split through a centre vertex 8 into two quads sharing two edges
    cube = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    Q = np.array(cube[:1] + [[8, 4, 5, 6], [8, 6, 7, 4]] + cube[2:])
    Q2 = HC.dissolve_doublets(Q)
    assert len(Q2) == 6 and not (Q2 == 8).any()
    dc, uc = _edges(Q2)
    assert (uc == 2).all() and (dc == 1).all()
    assert sorted(Q2[-1].tolist()) == [4, 5, 6, 7]


def test_committed_ladder_cages_are_closed_quads_near_their_targets(ladder):
    names = [c["name"] for c in ladder]
    assert names[:4] == ["cage_60", "cage_250", "cage_1000", "cage_3000"] and names[-1] == "fine"
    qs = [c["quads"] for c in ladder]
    assert qs == sorted(qs)
    for c in ladder[:-1]:
        Q = c["Q"]
        dc, uc = _edges(Q)
        assert (uc == 2).all() and (dc == 1).all(), c["name"]
    # the 1,000 and 3,000 cages reach their targets (collapses); the 250 / 60 cages are laid out again (FYM-FS9b,
    # terms/head_relayout.py) and land within 10 % of theirs
    for c in ladder[:-1]:
        if c["name"] in ("cage_1000", "cage_3000"):
            assert c["quads"] <= 1.02 * TARGETS[c["name"]], (c["name"], c["quads"])
        else:
            assert abs(c["quads"] - TARGETS[c["name"]]) <= 0.1 * TARGETS[c["name"]], (c["name"], c["quads"])
    assert ladder[0]["quads"] < 0.6 * ladder[1]["quads"] and ladder[1]["quads"] < 0.8 * ladder[2]["quads"]


def test_ladder_keeps_the_loops_of_its_level(ladder):
    feats = HC.load_features()
    V2 = _lod2()
    fine = ladder[-1]
    Vf = np.asarray(fine["W"] @ V2)
    for c in ladder[:-1]:
        V = np.asarray(c["W"] @ V2)
        L = closed_quad_loops(V, c["Q"])
        floor = {"cage_60": 1}.get(c["name"], 2)
        for k in ("eye_R", "eye_L", "mouth"):
            P = Vf[np.asarray(feats[k]["ids"])]
            cen = P.mean(0)
            r = float(np.linalg.norm(P - cen, axis=1).mean())
            assert loops_around(V, L, cen, r) >= floor, (c["name"], k)


def test_ladder_is_nested_each_vertex_has_a_finer_parent(ladder):
    by = {c["name"]: c for c in ladder}
    for c in ladder[:-1]:
        par = by[c["parent_of"]]
        assert c["parent"] is not None and c["parent"].max() < len(par["W"].indptr) - 1
        assert len(np.unique(c["parent"])) == len(c["parent"])       # distinct parents: a subset of the finer cage


def test_place_cage_follows_a_similarity_transform_exactly(ladder):
    V2 = _lod2()
    a = math.radians(25.0)
    R = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    t = np.array([0.3, -1.0, 2.0])
    for c in ladder[:2]:
        V0, Q0 = HC.place_cage(c, V2)
        V1, Q1 = HC.place_cage(c, 1.7 * V2 @ R.T + t)
        # the weights are affine (rows sum to 1), so the cage moves with the fit
        assert np.abs(V1 - (1.7 * V0 @ R.T + t)).max() < 1e-6
        assert (Q0 == Q1).all() and HC.signed_volume(V1, Q1) > 0


def test_common_error_allocation_equalises_power_law_errors():
    # two parts with err = A n^-1/2 (discrete options) + a continuous one; the budget is filled, errors equal
    def opts(A):
        return [(n, A / math.sqrt(n)) for n in (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)]
    parts = [{"name": "a", "options": opts(1.0)}, {"name": "b", "options": opts(4.0)},
             {"name": "r", "curve": (2.0, 0.5, 16.0, 1e6)}]
    sol = SH.allocate_common_error(parts, 3000)
    assert sol["total"] <= 3000
    e = {k: v[1] for k, v in sol["alloc"].items()}
    assert e["a"] <= sol["lambda"] and e["b"] <= sol["lambda"]
    assert e["r"] <= sol["lambda"] * (1 + 1e-6) and abs(sol["total"] - 3000) < 1e-6   # the residual takes the rest
    # b (4 x the error at equal count) needs 16 x a's triangles at the same error
    assert sol["alloc"]["b"][0] >= 8 * sol["alloc"]["a"][0]


def test_an_exact_part_takes_only_its_cheapest_option():
    parts = [{"name": "box", "options": [(12, 0.0)]}, {"name": "r", "curve": (1.0, 0.5, 16.0, 1e6)}]
    sol = SH.allocate_common_error(parts, 1000)
    assert sol["alloc"]["box"][0] == 12
    assert 980 <= sol["total"] <= 1000


def test_monotone_drops_options_that_are_not_better():
    assert SH.monotone([(10, 1.0), (20, 1.2), (40, 0.5), (40, 0.4)]) == [(10, 1.0), (40, 0.4)]


def test_cage_choice_and_the_planes_rule(ladder):
    placed = [{"name": c["name"], "tris": 2 * c["quads"]} for c in ladder]
    assert SH.cage_for_tris(placed, 2 * SH.PLANES_MIN_QUADS - 1) is None
    assert SH.cage_for_tris(placed, placed[1]["tris"] + 10)["name"] == "cage_250"
    assert SH.cage_for_tris(placed, placed[0]["tris"] - 1) is None        # under the smallest cage: planes
    assert SH.cage_for_tris(placed, 10 ** 6)["name"] == "fine"


def test_box_options_sharp_box_is_exact_at_12_and_bevel_error_falls():
    R = np.eye(3).tolist()
    opts, _ = SH.box_options({"c": [0, 0, 0], "R": R, "half": [1, 1, 1]})
    assert opts == [(12, 0.0)]
    opts, seg = SH.box_options({"c": [0, 0, 0], "R": R, "half": [1, 1, 1], "bevel_v": 0.25, "bevel_axis": 2})
    m = SH.monotone(opts)
    assert len(m) >= 3 and m[-1][1] < 0.1 * m[0][1]


def test_leftover_goes_to_the_best_upgrade_then_the_residual():
    # the head's next cage (1000 -> 6000) jumps over the budget at the common level; a cheaper part's upgrade fits
    parts = [{"name": "head", "options": [(2000, 0.010), (6000, 0.002)]},
             {"name": "sphere", "options": [(100, 0.02), (400, 0.008), (1600, 0.004)]},
             {"name": "r", "curve": (0.1, 0.5, 16.0, 1e6)}]
    sol = SH.allocate_common_error(parts, 5000)
    assert sol["alloc"]["head"][0] == 2000
    assert sol["alloc"]["sphere"][0] == 1600
    assert abs(sol["total"] - 5000) < 1e-6
