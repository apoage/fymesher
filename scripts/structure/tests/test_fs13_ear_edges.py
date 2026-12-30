"""GLM-FS13earedge-tests: edge cases of the ear test inside `region_partial_search.ear_search` / `annulus_polygon`.

Every test here is RED on one named scratch mutant of scripts/structure/region_partial_search.py (mutants of the
FYM-FS13joinmut-check run, re-classified by GLM-FS13joinmutr-survivors as surviving the two existing test files):
  ear_nodupid, ear_noconvex, ear_collinear_strict, ear_sameid_pit_skip_removed, n_lt3_relaxed, polygon_restore_removed.
The helper code is untouched; polygon_ids_none_kept is excluded on purpose (equivalent for every in-tree caller).
ear_search returns its triangles as a list of (i0, i1, i2) tuples of polygon corners (the literals below use tuples)."""
import numpy as np
import pytest

import region_partial as RP
import region_partial_search as RS

BUDGET = 10 ** 5
EMPTY = dict(tris=None, nodes=0, capHit=False, refusedByKey=0)


def _tri_area(P, tris):
    return sum(0.5 * abs((P[b][0] - P[a][0]) * (P[c][1] - P[a][1]) - (P[b][1] - P[a][1]) * (P[c][0] - P[a][0]))
               for a, b, c in tris)


def _poly_area(P):
    return abs(RP._area2(P))


# --- n < 3: no polygon, no node visited (mutant n_lt3_relaxed: `n < 2` lets a 2-corner input enter the search) ---
def test_fewer_than_three_corners_visits_no_node():
    P = np.array([[0, 0], [1, 0], [2, 0]], float)
    assert RS.ear_search(P[:0], [], BUDGET) == EMPTY
    assert RS.ear_search(P[:1], [0], BUDGET) == EMPTY
    assert RS.ear_search(P[:2], [0, 1], BUDGET) == EMPTY              # 2 corners: no node, no cap (the mutant counts 1)
    assert RS.ear_search(P[:2], [0, 0], BUDGET) == EMPTY
    assert RS.ear_search(P, [0, 1, 2], BUDGET) == dict(tris=[(0, 1, 2)], nodes=1, capHit=False, refusedByKey=0)   # n == 3 searches


# --- repeated id in an ear: never clipped (mutant ear_nodupid: the dup check is removed) ---
def test_an_ear_with_a_repeated_id_is_never_clipped_in_a_four_corner_polygon():
    # every ear of this square carries a repeated id, so the ear test alone must refuse all of them at the root:
    # exactly ONE node is visited and nothing is searched. (The existing 3-corner test cannot see the ear test: a
    # 3-corner polygon goes straight to the leaf, whose own dup check refuses it.) The mutant without the ear-level
    # check clips degenerate ears and visits 5 nodes before every leaf fails.
    Sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    assert RS.ear_search(Sq, [0, 1, 0, 1], BUDGET) == dict(tris=None, nodes=1, capHit=False, refusedByKey=0)
    assert RS.ear_search(Sq[::-1].copy(), [1, 0, 1, 0], BUDGET) == dict(tris=None, nodes=1, capHit=False, refusedByKey=0)
    # the same square with four distinct ids: the control that the refusal above comes from the ids, not the shape
    assert RS.ear_search(Sq, [0, 1, 2, 3], BUDGET)["tris"] is not None


def test_repeated_id_ears_are_refused_before_any_diagonal_or_leaf_check():
    # convex pentagon, ids [0, 1, 2, 0, 1]: the ears at corners 3 (ids 2, 0, 1), 4 (0, 1, 0) and 0 (1, 0, 1) repeat an
    # id. Pristine refuses them in the ear test: root + one child node, 3 key refusals, no leaf. With the check gone
    # the mutant enters the degenerate ears as children: 3 nodes and 11 key refusals.
    Pent = np.array([[2, 0], [3, 0.6], [2.6, 1.8], [1.4, 1.8], [1, 0.6]], float)
    assert RS.ear_search(Pent, [0, 1, 2, 0, 1], BUDGET) == dict(tris=None, nodes=1, capHit=False, refusedByKey=3)
    # the cut-open toy annulus of test_fs13_partial_search repeats ids 0 and 3 too and still finds a clean patch
    IDS = [0, 1, 2, 0, 3, 5, 4, 3]
    P2 = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [3, 1], [2, 1], [1, 1], [0, 1]], float)
    assert RS.ear_search(P2, IDS, BUDGET)["tris"] is not None


# --- convexity: a reflex corner is not an ear (mutant ear_noconvex: the cross-product test accepts every corner) ---
def test_a_reflex_corner_is_not_an_ear_and_the_triangulation_covers_exactly_the_polygon():
    # concave quadrilateral: corner 0 is reflex and its ear triangle (1, 0, 2) contains NO other corner, so only the
    # convexity test can refuse it. The mutant clips it first and returns a triangulation of area 2.2 for a polygon of
    # area 1.8 (the sliver 1-0-2 lies outside the polygon).
    Q = np.array([[1, 0.8], [0, 0], [2, 0], [2, 2]], float)
    r = RS.ear_search(Q, [0, 1, 2, 3], BUDGET)
    assert r["tris"] == [(0, 1, 2), (0, 2, 3)] and not r["capHit"]
    assert _tri_area(Q, r["tris"]) == _poly_area(Q)
    assert r["tris"] == RP.ear_clip(Q, [0, 1, 2, 3])                  # the search keeps the ear clip's ear test
    # the same shape listed clockwise (the search reverses the visiting order; the verdict must not change)
    r_cw = RS.ear_search(Q[::-1].copy(), [3, 2, 1, 0], BUDGET)
    assert r_cw["tris"] is not None and _tri_area(Q[::-1], r_cw["tris"]) == _poly_area(Q[::-1])
    assert all(len(set(t)) == 3 for t in r_cw["tris"])


def test_a_dart_with_one_reflex_corner_is_triangulated_through_its_convex_ears():
    # the reflex corner 3 (0.8, 1): its triangle (2, 3, 0) contains corner 1, so the pit test refuses it as well;
    # a valid triangulation of area 1.2 (= the polygon) must come out either way
    D = np.array([[0, 0], [2, 1], [0, 2], [0.8, 1]], float)
    r = RS.ear_search(D, [0, 1, 2, 3], BUDGET)
    assert r["tris"] == [(3, 0, 1), (1, 2, 3)] and _tri_area(D, r["tris"]) == _poly_area(D)


# --- collinearity: the limit is inclusive (mutant ear_collinear_strict: `<= scale` becomes `< scale`) ---
# The only inputs that tell `<=` from `<` are corners whose cross product equals the limit EXACTLY. scale is
# 1e-14 * max(1, max|P|^2): with every coordinate <= 1 it is the double 1e-14, and the sliver corner below has cross
# product 0.5 * 0 - (-1e-14) * 1 = 1e-14, bit for bit. Each test asserts that precondition first.
SLIVER = np.array([[0.5, -1e-14], [1, 0], [0.5, 1], [0, 0]], float)      # corners (b, c, d, a): ear (a, b, c) is k = 0


def _sliver_cross(P):
    """cross product of the ear (previous corner, corner 0, corner 1): the sliver ear that is scanned first (k = 0)."""
    a, b, c = P[len(P) - 1], P[0], P[1]
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def _scale(P):
    return 1e-14 * max(1.0, float(np.abs(P).max()) ** 2)


def test_a_corner_exactly_on_the_collinearity_limit_is_not_an_ear():
    assert _sliver_cross(SLIVER) == _scale(SLIVER) == 1e-14              # precondition: the boundary case, exactly
    r = RS.ear_search(SLIVER, [0, 1, 2, 3], BUDGET)
    assert r["tris"] == [(0, 1, 2), (0, 2, 3)] and not r["capHit"]      # sliver refused; the quad is split through d
    assert r["tris"] == RP.ear_clip(SLIVER, [0, 1, 2, 3])
    assert _tri_area(SLIVER, r["tris"]) == _poly_area(SLIVER)
    # the same boundary corner on a convex pentagon (ear (e, b, c) is k = 0 again)
    P5 = np.array([[0.5, -1e-14], [1, 0], [1, 1], [0, 1], [0, 0]], float)
    assert _sliver_cross(P5) == _scale(P5) == 1e-14
    assert RS.ear_search(P5, [0, 1, 2, 3, 4], BUDGET)["tris"] == [(0, 1, 2), (4, 0, 2), (2, 3, 4)]


def test_collinearity_limit_brackets_are_unchanged():
    # just below the limit (0.5e-14) and exactly 0: refused like the limit itself; just above (1.5e-14): a valid ear
    below = np.array([[0.5, -0.5e-14], [1, 0], [0.5, 1], [0, 0]], float)
    zero = np.array([[0.5, 0.0], [1, 0], [0.5, 1], [0, 0]], float)
    above = np.array([[0.5, -1.5e-14], [1, 0], [0.5, 1], [0, 0]], float)
    assert _sliver_cross(below) < _scale(below) and _sliver_cross(zero) == 0.0 and _sliver_cross(above) > _scale(above)
    assert RS.ear_search(below, [0, 1, 2, 3], BUDGET)["tris"] == [(0, 1, 2), (0, 2, 3)]
    assert RS.ear_search(zero, [0, 1, 2, 3], BUDGET)["tris"] == [(0, 1, 2), (0, 2, 3)]
    assert RS.ear_search(above, [0, 1, 2, 3], BUDGET)["tris"] == [(3, 0, 1), (1, 2, 3)]   # the sliver is an ear here


# --- point in triangle: a corner that shares an id with an ear corner is NOT tested as a pit ---
# (mutant ear_sameid_pit_skip_removed: `ids[j] in (...)` dropped, so the id-twin is tested like any corner)
PENT_PIT = np.array([[0, 0], [4, 0], [4, 4], [2, 1], [0, 4]], float)   # simple concave pentagon, D = corner 3 is the dent


def test_an_id_twin_inside_an_ear_is_not_a_pit():
    # corner 3 (2, 1) lies strictly inside the ear (0, 1, 2) and carries the id of corner 0: like ear_clip, the search
    # skips it in the pit test and clips (0, 1, 2). The mutant tests it as a pit, refuses that ear, and finds nothing.
    assert RP._point_in_tri(PENT_PIT[3], PENT_PIT[0], PENT_PIT[1], PENT_PIT[2])     # precondition: strictly inside
    r = RS.ear_search(PENT_PIT, [0, 1, 2, 0, 3], BUDGET)
    assert r == dict(tris=[(4, 0, 1), (4, 1, 2), (2, 3, 4)], nodes=3, capHit=False, refusedByKey=0)
    assert r["tris"] == RP.ear_clip(PENT_PIT, [0, 1, 2, 0, 3])          # "= ear_clip's ear test, verbatim"
    # control: give the dent its own id and the pit test refuses that ear; the search goes the other way round
    r_ctl = RS.ear_search(PENT_PIT, [0, 1, 2, 3, 4], BUDGET)
    assert r_ctl["tris"] == [(1, 2, 3), (0, 1, 3), (0, 3, 4)]
    assert _tri_area(PENT_PIT, r_ctl["tris"]) == _poly_area(PENT_PIT)


# --- annulus_polygon restores the recorder (mutant polygon_restore_removed: the finally body is dropped) ---
ear_clip = None                                         # replaced by annulus_polygon's recorder while fn runs (this module = fn.__globals__)


def _triangle(kind, p, V, seqs):
    ear_clip(np.array([[0, 0], [1, 0], [0, 1]], float), [0, 1, 2])


def _triangle_then_raise(kind, p, V, seqs):
    _triangle(kind, p, V, seqs)
    raise RuntimeError("boom")


def _never_calls(kind, p, V, seqs):
    return None, "nothing"


_PLANE = ("plane", {"point": [0, 0, 0], "normal": [0, 0, 1]}, np.zeros((3, 3)), None)


def test_annulus_polygon_restores_ear_clip_in_the_fn_module_after_a_normal_call():
    P2, ids = RS.annulus_polygon(*_PLANE, _triangle)
    assert P2.tolist() == [[0, 0], [1, 0], [0, 1]] and ids == [0, 1, 2]
    assert ear_clip is None                                            # the recorder is gone again


def test_annulus_polygon_restores_ear_clip_in_the_fn_module_when_fn_raises():
    with pytest.raises(RuntimeError, match="boom"):
        RS.annulus_polygon(*_PLANE, _triangle_then_raise)
    assert ear_clip is None                                            # restored by the finally, not by the return


def test_annulus_polygon_restores_ear_clip_when_fn_never_calls_it():
    assert RS.annulus_polygon(*_PLANE, _never_calls) == (None, None)
    assert ear_clip is None


def test_annulus_polygon_restores_region_partials_own_ear_clip_on_the_default_annulus():
    # the real path: no annulus_fn, so the recorder sits in region_partial's globals while _unrolled_annulus runs
    orig = RP.ear_clip
    th = np.linspace(0, 2 * np.pi, 3, endpoint=False)
    V = np.vstack([np.c_[np.cos(th), np.sin(th), np.zeros(3)], np.c_[np.cos(th), np.sin(th), np.ones(3)]])
    p = {"point": [0, 0, 0], "axis": [0, 0, 1], "radius": 1.0, "height": 1.0}
    P2, ids = RS.annulus_polygon("cylinder", p, V, [(np.arange(3), th), (np.arange(3, 6), th)])
    assert P2 is not None and P2.shape == (8, 2) and ids == [0, 1, 2, 0, 3, 5, 4, 3]
    assert RP.ear_clip is orig and RP.__dict__["ear_clip"] is orig
    # and the real ear_clip works again afterwards (the toy annulus of test_fs13_partial_search needs it)
    P_toy = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [3, 1], [2, 1], [1, 1], [0, 1]], float)
    assert RP.ear_clip(P_toy, ids) is not None
