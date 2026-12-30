"""Geometry pruning and accepted leaves of the opt-in annulus search."""
import numpy as np
import pytest

import region_partial as RP
import region_partial_search as RS


ear_clip = RP.ear_clip  # annulus_polygon installs its recorder here
XY = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
IDS = [2, 3, 0, 1]  # corner order differs from global vertex order
FAN = np.array([[2, 3, 4], [3, 0, 4], [0, 1, 4], [1, 2, 4]], np.int64)


def _square(*, normal=1, old=FAN, height=0.0, tol=1e-6):
    # Replace four faces around the centre by two. Only polygon capture is synthetic.
    V = np.zeros((5, 3))
    V[IDS, :2] = XY
    V[IDS, 2] = [0, height, 0, height]
    V[4, :2] = 0.5

    def unroll(kind, p, vertices, seqs):
        ear_clip(XY, IDS)

    plane = {"point": [0, 0, 0], "normal": [0, 0, normal]}
    return RS.search_annulus_patch("plane", plane, V, None, old, np.empty((0, 3), np.int64),
                                   tol, False, node_budget=100, annulus_fn=unroll)


@pytest.mark.parametrize("normal", [1, -1])
@pytest.mark.parametrize("reverse", [False, True])
def test_accepted_sign_precedes_boundary_repair_and_rows_follow_sorted_corners(normal, reverse):
    r = _square(normal=normal, old=FAN[:, ::-1] if reverse else FAN)
    assert r["status"] == "accepted"
    assert r["sign"] == normal
    # Root + leaf; only the downward normal first exhausts the positive root.
    assert r["nodes"] == (2 if normal == 1 else 3)
    # Clip (3,0,1) before (1,2,3), but sort corners before mapping to global ids.
    expected = np.array([[3, 0, 1], [1, 2, 3]])
    np.testing.assert_array_equal(r["T"], expected[:, ::-1] if reverse else expected)


def test_mismatched_boundary_is_not_reversed_for_the_guard(monkeypatch):
    check = RP._check_patch
    seen = []

    def record(kind, p, V, old, new, rest, tol, closed):
        seen.append(new.copy())
        return check(kind, p, V, old, new, rest, tol, closed)

    monkeypatch.setattr(RP, "_check_patch", record)
    r = _square(old=FAN[:-1])  # missing sector: neither winding can restore the boundary
    assert r["status"] == "exhausted"
    np.testing.assert_array_equal(seen[0], [[3, 0, 1], [1, 2, 3]])


def test_deviation_prunes_first_diagonal_but_preserves_old_sample_allowance():
    # Old fan and low diagonal peak at 2/3 (interior sample near a raised corner).
    # The high diagonal samples 1 at its midpoint, so it must not even enter a leaf.
    r = _square(height=1.0)
    assert r["status"] == "accepted"
    assert r["nodes"] == 2
    np.testing.assert_array_equal(r["T"], [[2, 3, 0], [2, 0, 1]])

    at_limit = _square(height=1.0, tol=1.0)
    assert at_limit["status"] == "accepted"
    np.testing.assert_array_equal(at_limit["T"], [[3, 0, 1], [1, 2, 3]])


def test_steep_ears_are_pruned_before_either_sign_reaches_a_leaf():
    # All four ears have |cos| = 1/3; tolerance permits every deviation sample.
    r = _square(height=2.0, tol=3.0)
    assert r["status"] == "exhausted"
    assert r["T"] is None
    assert r["nodes"] == 2  # one root per sign, not late rejection by _check_patch
