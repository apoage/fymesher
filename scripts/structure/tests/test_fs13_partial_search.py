"""FYM-FS13opt-search: the opt-in physical-incidence ear search (region_partial_search) on a toy cut-open annulus."""
from collections import Counter

import numpy as np

import region_partial as RP
import region_partial_search as RS

# convex 3+3 annulus cut open: corners a0 a1 a2 a0' b0' b2 b1 b0 (ids repeat at the cut: 0 and 3)
IDS = [0, 1, 2, 0, 3, 5, 4, 3]
P2 = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [3, 1], [2, 1], [1, 1], [0, 1]], float)


def _max_use(tris):
    c = Counter(frozenset((IDS[a], IDS[b])) for t in tris for a, b in zip(t, t[1:] + t[:1]))
    return max(c.values())


def test_original_ear_clip_reuses_an_edge_on_the_toy_annulus():
    assert _max_use(RP.ear_clip(P2, IDS)) == 4          # the detector: this is what _check_patch refuses


def test_search_uses_every_physical_edge_at_most_twice_and_refuses_reserved_diagonals():
    r = RS.ear_search(P2, IDS, 10 ** 5)
    assert r["tris"] is not None and not r["capHit"] and len(r["tris"]) == 6
    assert _max_use(r["tris"]) == 2
    assert r["refusedByKey"] > 0                          # a diagonal repeated a side / earlier diagonal key


def test_node_budget_hit_is_inconclusive_not_a_result_and_a_larger_budget_finds_the_patch():
    small = RS.ear_search(P2, IDS, 3)
    assert small["capHit"] and small["tris"] is None
    assert RS.ear_search(P2, IDS, 100)["tris"] is not None


def test_search_is_deterministic():
    assert RS.ear_search(P2, IDS, 10 ** 5) == RS.ear_search(P2, IDS, 10 ** 5)


def test_leaf_must_pass_the_caller_check_and_triangle_prune_is_applied():
    assert RS.ear_search(P2, IDS, 10 ** 5, leaf_ok=lambda t: False)["tris"] is None
    banned = RS.ear_search(P2, IDS, 10 ** 5)["tris"][0]
    r = RS.ear_search(P2, IDS, 10 ** 5, tri_ok=lambda a, b, c: {a, b, c} != {IDS[i] for i in banned})
    assert r["tris"] is None or all({IDS[i] for i in t} != {IDS[i] for i in banned} for t in r["tris"])


# --- FYM-FS13optt-tests: boundary / survivor regressions found by the FYM-FS13optm-mutants run ---
def test_budget_boundary_is_exact_and_search_stops_the_moment_it_is_hit():
    assert RS.ear_search(P2, IDS, 6)["tris"] is not None and not RS.ear_search(P2, IDS, 6)["capHit"]
    r5 = RS.ear_search(P2, IDS, 5)
    assert r5["capHit"] and r5["tris"] is None
    r3 = RS.ear_search(P2, IDS, 3)
    assert r3["capHit"] and r3["nodes"] == 4              # the node that exceeds the budget is the last one visited


def test_a_diagonal_may_not_repeat_even_one_polygon_side_key():
    # found by seeded fuzz: the only triangulations reuse the key of a single (once-used) polygon side
    P = np.array([[0.32252, -0.946562], [0.068825, -0.997629], [-0.906946, -0.421248], [0.737858, 0.674956],
                  [0.922414, 0.386203]])
    r = RS.ear_search(P, [3, 1, 0, 3, 0], 10 ** 5)
    assert r["tris"] is None and not r["capHit"]


def test_the_last_triangle_must_pass_tri_ok():
    P = np.array([[0.689356, -0.724423], [-0.110836, -0.993839], [-0.871933, -0.489625], [-0.878877, -0.477048],
                  [0.897919, 0.440161]])
    ids = [1, 4, 2, 3, 4]
    assert RS.ear_search(P, ids, 10 ** 5)["tris"] is not None          # control: without the ban a patch exists
    r = RS.ear_search(P, ids, 10 ** 5, tri_ok=lambda a, b, c: {a, b, c} != {1, 3, 4})
    assert r["tris"] is None


def test_a_three_corner_polygon_with_a_repeated_id_is_refused():
    P3 = np.array([[0, 0], [1, 0], [0, 1]], float)
    assert RS.ear_search(P3, [0, 1, 2], 10)["tris"] is not None        # control
    assert RS.ear_search(P3, [0, 0, 1], 10)["tris"] is None


ear_clip = None                                         # replaced by annulus_polygon's recorder while fn runs


def test_search_annulus_patch_runs_the_unchanged_check_patch_guard():
    Q = np.array([[0, 0], [2, 0], [3, 1], [1.5, 2], [0, 1]], float)    # convex pentagon, ids 0..4, plane z = 0
    V = np.c_[Q, np.zeros(5)]

    def fn(kind, p, V_, seqs):
        ear_clip(Q, [0, 1, 2, 3, 4])

    S_3 = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 4]], np.int64)        # 3 old faces: a 3-triangle patch is "no saving"
    r = RS.search_annulus_patch("plane", {"point": [0, 0, 0], "normal": [0, 0, 1]}, V, None, S_3,
                                np.empty((0, 3), np.int64), 1e-6, False, node_budget=10 ** 5, annulus_fn=fn)
    assert r["status"] == "exhausted" and r["nodes"] > 0
