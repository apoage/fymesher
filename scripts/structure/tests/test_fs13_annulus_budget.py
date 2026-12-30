"""FYM-FS13anncap-tests: search_annulus_patch's budget and sign accounting (the survivors of FYM-FS13joinmut-check).

'exhausted' means the search ENDED inside the budget without an accepted patch; 'inconclusive' means the budget ran
out first and is never a statement about the patch (neither 'none exists' nor 'one exists'). The budget is per global
sign (+1 then -1); nodes and key refusals are summed over both signs and a cap hit on EITHER sign is kept. 'accepted'
carries the sign whose search accepted. Fixtures: a convex pentagon in the plane z = 0 handed to ear_clip through a
recording annulus_fn (as in test_fs13_partial_search); its +1 search visits 26 nodes (every ear passes), its -1 search
visits only the root (every ear fails the fold test), so the per-sign split is visible in the totals."""
import numpy as np

import region_partial as RP
import region_partial_search as RS
from region_partial import ear_clip      # noqa: F401  annulus_polygon swaps THIS name in the annulus fn's globals

Q5 = np.array([[0, 0], [2, 0], [3, 1], [1.5, 2], [0, 1]], float)      # CCW pentagon, ids 0..4, plane z = 0
V5 = np.c_[Q5, np.zeros(5)]
S3 = [(0, 1, 2), (0, 2, 3), (0, 3, 4)]                                  # 3 old faces: a 3-triangle patch is "no saving"
EMPTY = np.empty((0, 3), np.int64)
BIG = 10 ** 5


def _run(V, S_F, ids=(0, 1, 2, 3, 4), normal=(0, 0, 1), budget=BIG):
    def fn(kind, p, V_, seqs):
        ear_clip(Q5, list(ids))                                         # what _unrolled_annulus hands to ear_clip
    return RS.search_annulus_patch("plane", {"point": [0, 0, 0], "normal": list(normal)}, V, None,
                                   np.asarray(S_F, np.int64), EMPTY, 1e-6, False, node_budget=budget, annulus_fn=fn)


def test_a_budget_that_runs_out_is_inconclusive_not_a_verdict_even_when_no_patch_exists():
    full = _run(V5, S3)
    assert full == dict(status="exhausted", T=None, nodes=27, refusedByKey=0)
    assert _run(V5, S3, budget=26) == dict(status="exhausted", T=None, nodes=27, refusedByKey=0)
    assert _run(V5, S3, budget=25) == dict(status="inconclusive", T=None, nodes=27, refusedByKey=0)
    assert _run(V5, S3, budget=1) == dict(status="inconclusive", T=None, nodes=3, refusedByKey=0)


def test_a_budget_that_runs_out_is_inconclusive_even_when_a_patch_exists():
    c5 = V5[[4, 1, 2]].mean(0)                                          # the patch: the ear clip's fan, refined by one
    V6 = np.vstack([V5, c5])                                            # centroid vertex -> 5 old faces, same boundary
    S5 = [(4, 0, 1), (4, 1, 5), (1, 2, 5), (2, 4, 5), (2, 3, 4)]
    assert _run(V6, S5, budget=3)["status"] == "accepted"               # the +1 search needs exactly 3 nodes
    assert _run(V6, S5, budget=2) == dict(status="inconclusive", T=None, nodes=4, refusedByKey=0)
    assert _run(V6, S5, budget=1) == dict(status="inconclusive", T=None, nodes=3, refusedByKey=0)


def test_nodes_and_the_cap_are_kept_per_sign_not_of_the_last_sign():
    # +1 needs 26 nodes (26 is the smallest budget that lets it end), -1 visits 1 node and never caps:
    # the totals are the sums, and the +1 cap at budget 25 survives the uncapped -1 search.
    assert _run(V5, S3, budget=26)["status"] == "exhausted" and _run(V5, S3, budget=25)["status"] == "inconclusive"
    assert _run(V5, S3)["nodes"] == 26 + 1
    assert _run(V5, S3, budget=25) == dict(status="inconclusive", T=None, nodes=26 + 1, refusedByKey=0)
    assert _run(V5, S3, budget=12) == dict(status="inconclusive", T=None, nodes=13 + 1, refusedByKey=0)


def test_key_refusals_are_summed_over_both_signs():
    # ids [0,1,2,0,4]: corner 3 repeats vertex 0, so the ear (1,2,3) joins vertices 1 and 0 - the key of polygon
    # side 0-1 - and is refused by the incidence rule at every level it is tried. +1: 3 nodes, 3 refusals;
    # -1: only the ear (2,3,4) faces the surface (2 nodes), no refusal. Both signs end inside the budget.
    r = _run(V5, [(0, 1, 4), (2, 3, 4)], ids=(0, 1, 2, 0, 4))
    assert r == dict(status="exhausted", T=None, nodes=3 + 2, refusedByKey=3 + 0)
    # budget 2: +1 caps at its 3rd node (-1 ends inside the budget) -> inconclusive; the refusal +1 would count
    # lies past the cap, so a capped search's refusals are not reached
    assert _run(V5, [(0, 1, 4), (2, 3, 4)], ids=(0, 1, 2, 0, 4), budget=2) == \
        dict(status="inconclusive", T=None, nodes=3 + 2, refusedByKey=0)


def test_accepted_reports_the_sign_whose_search_accepted_and_sorted_T_rows():
    c5 = V5[[4, 1, 2]].mean(0)
    V6 = np.vstack([V5, c5])
    S5 = np.array([(4, 0, 1), (4, 1, 5), (1, 2, 5), (2, 4, 5), (2, 3, 4)], np.int64)
    T = np.array([[2, 3, 4], [4, 0, 1], [4, 1, 2]], np.int64)            # the fan, rows in sorted corner order
    r = _run(V6, S5, normal=(0, 0, 1))
    assert {k: v for k, v in r.items() if k != "T"} == dict(status="accepted", nodes=3, sign=1.0, refusedByKey=0)
    assert r["T"].dtype == np.int64 and r["T"].tolist() == T.tolist() == sorted(T.tolist())   # rows in sorted corner order
    assert RP._check_patch("plane", {"point": [0, 0, 0], "normal": [0, 0, 1]}, V6, S5, r["T"], EMPTY, 1e-6, False) is None
    r = _run(V6, S5, normal=(0, 0, -1))
    assert {k: v for k, v in r.items() if k != "T"} == dict(status="accepted", nodes=1 + 3, sign=-1.0, refusedByKey=0)
    assert r["T"].tolist() == T.tolist()
    assert _run(V6, S5, normal=(0, 0, -1), budget=3)["status"] == "accepted"     # the budget is PER SIGN: the -1
    assert _run(V6, S5, normal=(0, 0, -1), budget=2) == dict(status="inconclusive", T=None, nodes=1 + 3, refusedByKey=0)
    assert _run(V6, S5, normal=(0, 0, 1), budget=3)["nodes"] == 3 and _run(V6, S5, normal=(0, 0, -1), budget=3)["nodes"] == 4
