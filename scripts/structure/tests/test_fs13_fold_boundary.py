"""Pin the inclusive fold limit on the search's final triangle."""
import math

import numpy as np
import pytest

import region_partial as RP
import region_partial_search as RS


ear_clip = RP.ear_clip  # annulus_polygon installs its recorder here


@pytest.mark.parametrize("below", [False, True], ids=["equal", "one-ulp-below"])
def test_fold_boundary(below):
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [.25, .25, 0]], float)
    fan = np.array([[0, 1, 3], [1, 2, 3], [2, 0, 3]], np.int64)
    rest = np.empty((0, 3), np.int64)
    triangle = np.array([[0, 1, 2]], np.int64)

    def unroll(kind, p, vertices, seqs):
        ear_clip(vertices[:3, :2], [0, 1, 2])

    # The CCW unit-axis triangle has normal +Z: its cosine is exactly z.
    # Use the binary64 policy angle, not the search constant or literal 0.5.
    limit = math.cos(math.radians(60.0))
    z = math.nextafter(limit, 0.0) if below else limit
    plane = {"point": [0, 0, 0], "normal": [math.sqrt(1 - z * z), 0., z]}
    refusal = RP._check_patch("plane", plane, V, fan, triangle, rest, 1., False)
    assert refusal == ("a new triangle folds against the surface normal" if below else None)

    r = RS.search_annulus_patch("plane", plane, V, None, fan, rest, 1., False,
                                node_budget=1, annulus_fn=unroll)
    if below:
        assert r == dict(status="exhausted", T=None, nodes=2, refusedByKey=0)
    else:
        assert r["status"] == "accepted"
        assert r["sign"] == 1. and r["nodes"] == 1 and r["refusedByKey"] == 0
        np.testing.assert_array_equal(r["T"], triangle)
