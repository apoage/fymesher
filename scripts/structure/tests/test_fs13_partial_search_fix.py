"""FYM-FS13optfix-review: regressions for the two GPT-FS13optr-search counterexamples on region_partial_search.ear_search.
(1) a valid large convex polygon raised RecursionError (one Python frame per ear) instead of returning a result;
(2) the dead-state memo keyed (residual polygon, diagonal keys) ignored the triangle history that leaf_ok sees, so an
    admissible order-dependent leaf was silently missed with capHit=False ('exhausted').
Plus: the traversal order / node / refusal counts are unchanged where the memo is sound (values recorded on cf59f0df)."""
import sys

import numpy as np

import region_partial_search as RS

IDS = [0, 1, 2, 0, 3, 5, 4, 3]
P2 = np.array([[0, 0], [1, 0], [2, 0], [3, 0], [3, 1], [2, 1], [1, 1], [0, 1]], float)


def _poly(n):
    a = np.arange(n) * 2 * np.pi / n
    return np.c_[np.cos(a), np.sin(a)]


def _annulus(m, n):
    i = [*range(m), 0, m, *range(m + n - 1, m, -1), m]
    return _poly(len(i)), i


def _histories(P, ids):
    out = []
    st = RS.ear_search(P, ids, 10 ** 7, leaf_ok=lambda t: out.append(tuple(t)))
    assert not st["capHit"] and st["tris"] is None
    return out


def _phys(ids, t):
    return frozenset(frozenset(ids[a] for a in f) for f in t)


def test_large_convex_polygon_returns_a_result_not_recursion_error():
    n = sys.getrecursionlimit() + 10                         # the review's 1010-gon at the default limit
    st = RS.ear_search(_poly(n), list(range(n)), n + 200)
    assert st["tris"] is not None and not st["capHit"] and len(st["tris"]) == n - 2


def test_order_dependent_leaf_is_found_not_reported_exhausted():
    target = ((2, 3, 4), (1, 2, 4), (6, 7, 0), (1, 4, 5), (0, 1, 5), (0, 5, 6))   # GPT-FS13optr-search probe.log:2
    st = RS.ear_search(_poly(8), IDS, 10 ** 6, leaf_ok=lambda t: tuple(t) == target)
    assert st["tris"] == list(target) and not st["capHit"]


def test_every_ordered_history_is_reachable_by_an_arbitrary_leaf_predicate():
    P = _poly(8)
    hs = _histories(P, IDS)
    assert len(hs) == len(set(hs)) == 448                   # no-memo history count of the review's probe (3+3)
    for h in hs:
        assert RS.ear_search(P, IDS, 10 ** 6, leaf_ok=lambda t, h=h: tuple(t) == h)["tris"] == list(h)


def test_order_invariant_memo_keeps_every_triangle_set():
    for m, n, want in [(3, 3, 14), (3, 4, 70)]:
        P, ids = _annulus(m, n)
        sets = {frozenset(h) for h in _histories(P, ids)}
        assert len({_phys(ids, s) for s in sets}) == want
        seen = []
        st = RS.ear_search(P, ids, 10 ** 7, leaf_ok=lambda t: seen.append(frozenset(t)), leaf_order_invariant=True)
        assert not st["capHit"] and set(seen) == sets          # memo collapses orders, never a set
        for s in sorted(sets, key=sorted):
            r = RS.ear_search(P, ids, 10 ** 6, leaf_ok=lambda t, s=s: frozenset(t) == s, leaf_order_invariant=True)
            assert frozenset(r["tris"]) == s


def test_order_and_counts_unchanged_where_memo_was_sound():
    assert RS.ear_search(P2, IDS, 3) == dict(tris=None, nodes=4, capHit=True, refusedByKey=2)
    assert RS.ear_search(P2, IDS, 100) == dict(tris=[(7, 0, 1), (7, 1, 2), (3, 4, 5), (2, 3, 5), (2, 5, 6), (2, 6, 7)],
                                               nodes=6, capHit=False, refusedByKey=3)
    ban = lambda a, b, c: (7 * a + 3 * b + c) % 3 != 0
    r = RS.ear_search(*_annulus(4, 4), 10 ** 6, tri_ok=ban)
    assert (r["nodes"], r["refusedByKey"], r["tris"]) == (29, 22, [(9, 0, 1), (1, 2, 3), (3, 4, 5), (3, 5, 6), (1, 3, 6),
                                                                  (1, 6, 7), (9, 1, 7), (7, 8, 9)])
    assert RS.ear_search(*_annulus(5, 5), 10 ** 6, tri_ok=ban) == dict(tris=None, nodes=193, capHit=False, refusedByKey=69)
