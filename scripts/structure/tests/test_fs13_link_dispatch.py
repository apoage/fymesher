"""FS13: exercise link and Euler decisions through the stitcher, without the CLI."""
import numpy as np

import region_partial as RP


_V = np.array([[0., 0., 0.], [3., 0., 0.], [0., 3., 0.], [1., 1., 0.]])
_F = np.array([[0, 1, 3], [1, 2, 3], [2, 0, 3]], np.int64)


def _apply(V, F):
    props = [{"accepted": True, "kind": "plane",
              "params": {"point": [0., 0., 0.], "normal": [0., 0., 1.]}}]
    return RP.apply_to_mesh(V.copy(), F.copy(), props, V[F].mean(1), np.zeros(len(F), np.int64),
                            h=0.1, resolution=0.1, closed=False)


def test_plane_stitch_compacts_away_interior_vertex():
    V, F, rows = _apply(_V, _F)
    np.testing.assert_array_equal(V, _V[:3])
    np.testing.assert_array_equal(F, [[0, 1, 2]])
    assert F.dtype == np.int64
    assert rows == [{"proposal": 0, "kind": "plane", "faces_before": 3,
                     "emitted": True, "faces_after": 1, "how": "plane"}]


def test_injected_split_link_refuses_before_area_check_and_preserves_mesh(monkeypatch):
    # Native ear clipping only uses rim ids, never interior id 3. Inject a second fan at 0
    # with unchanged directed boundary and Euler characteristic (1), but zero area.
    calls = []

    def candidate(kind, params, V, loops, ref_normal):
        calls.append((kind, loops))
        return [(0, 1, 2), (0, 3, 3)], "probe"

    monkeypatch.setattr(RP, "_triangulate_piece", candidate)
    V, F, rows = _apply(_V, _F)
    assert calls == [("plane", [[0, 1, 2]])]
    assert rows == [{"proposal": 0, "kind": "plane", "faces_before": 3, "emitted": False,
                     "why": "new triangles pinch a vertex (its link is not a single fan)", "how": "probe"}]
    np.testing.assert_array_equal(V, _V)
    np.testing.assert_array_equal(F, _F)


def test_native_plane_stitch_refuses_euler_change_not_existing_split_link():
    # Folded source: the center of the subdivided ear 012 is also rim vertex 4.
    # Real ear clipping reduces its fan count, but changes Euler characteristic.
    V = np.array([(i, i * i, 0.) for i in range(6)])
    F = np.array([[0, 1, 4], [1, 2, 4], [2, 0, 4], [0, 2, 3], [0, 3, 5], [3, 4, 5]], np.int64)
    out_V, out_F, rows = _apply(V, F)
    assert rows == [{"proposal": 0, "kind": "plane", "faces_before": 6, "emitted": False,
                     "why": "new triangles change the Euler characteristic (0 -> 1)", "how": "plane"}]
    np.testing.assert_array_equal(out_V, V)
    np.testing.assert_array_equal(out_F, F)
