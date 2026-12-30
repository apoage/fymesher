"""Check the per-sign key refusals independently of search_annulus_patch's total."""
import numpy as np

import region_partial_search as RS
from region_partial import ear_clip  # annulus_polygon replaces this global during capture


def _check(monkeypatch, polygon, ids, faces, normal_z, expected):
    def annulus(kind, p, V, seqs):
        ear_clip(polygon, ids)

    searches = []
    search = RS.ear_search

    def record(*args, **kwargs):
        st = search(*args, **kwargs)
        searches.append((st["nodes"], st["refusedByKey"]))
        return st

    monkeypatch.setattr(RS, "ear_search", record)
    plane = {"point": [0, 0, 0], "normal": [0, 0, normal_z]}
    V = np.c_[polygon, np.zeros(len(polygon))]
    result = RS.search_annulus_patch("plane", plane, V, None, faces, np.empty((0, 3), np.int64),
                                     1e-6, False, node_budget=10, annulus_fn=annulus)
    assert searches == expected
    (n1, r1), (n2, r2) = expected
    assert result == dict(status="exhausted", T=None, nodes=n1 + n2, refusedByKey=r1 + r2)


def test_mirrored_pentagon_counts_second_sign(monkeypatch):
    # Flip the budget fixture's normal. Only 204 faces -Z; clipping it leaves no -Z ear.
    # Facing +Z, 012 and 120 hit sides 20 and 01. Clipping 401 leaves 120
    # hitting 01 again; clipping 412 then leaves the wrong-facing 204.
    polygon = [[0, 0], [2, 0], [3, 1], [1.5, 2], [0, 1]]
    _check(monkeypatch, polygon, [0, 1, 2, 0, 4], [(0, 1, 4), (2, 3, 4)], -1, [(2, 0), (3, 3)])


def test_both_signs_refuse_boundary_keys(monkeypatch):
    # The only distinct-id ears are 012, 120 (+Z) and 021, 210 (-Z).
    # All three vertex pairs are sides, so neither search can leave the root.
    polygon = [[0, 0], [2, 0], [3, 1], [2, 2], [0, 2], [-1, 1]]
    _check(monkeypatch, polygon, [0, 1, 2, 0, 2, 1], [(0, 1, 2)], 1, [(1, 2), (1, 2)])
