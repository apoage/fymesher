import math
import json

import pytest

import fymesher_blender
from fymesher_blender import guides_io


def test_addon_metadata_and_no_bpy_outside_blender():
    assert fymesher_blender.bl_info["name"] == "fymesher"
    with pytest.raises(RuntimeError):
        fymesher_blender.register()


def test_strokes_and_density_to_guides_roundtrip():
    strokes = [("flow", [(0, 0, 0), (1, 0, 0)], False), ("feature", [(0, 0, 1), (1, 0, 1), (1, 1, 1)], True)]
    pos = [(0, 0, 0), (0.01, 0, 0), (5, 5, 5)]
    dens = guides_io.density_from_weights(pos, [1.0, 1.0, 0.0], edge_scale_at_full=0.5, radius=0.1)
    g = guides_io.strokes_to_guides(strokes, loops=[([(0, 0, 0), (1, 0, 0), (1, 1, 0)], "exact", 2)],
                                    density=dens, symmetry_axis="x")
    s = guides_io.dumps(g)
    back = json.loads(s)
    assert back["version"] == 1 and len(back["strokes"]) == 2 and back["strokes"][1]["closed"]
    assert len(back["density"]) == 1 and abs(back["density"][0]["scale"] - 0.5) < 1e-12
    assert back["symmetry"]["axis"] == "x"
    with pytest.raises(ValueError):
        guides_io.strokes_to_guides([("bogus", [(0, 0, 0), (1, 1, 1)], False)])


def test_guides_accepted_by_rust_core(tmp_path):
    fym = pytest.importorskip("fymesher")
    import numpy as np

    g = guides_io.strokes_to_guides([("flow", [(0, 0, 0), (1, 0, 0)], False)],
                                    density=[{"id": "d", "shape": "sphere", "center": [0, 0, 0.5], "radius": 0.3,
                                              "scale": 0.5}])
    v = np.array([[-.5, -.5, -.5], [.5, -.5, -.5], [.5, .5, -.5], [-.5, .5, -.5],
                  [-.5, -.5, .5], [.5, -.5, .5], [.5, .5, .5], [-.5, .5, .5]])
    f = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                  [3, 7, 6], [3, 6, 2], [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5]])
    ov, of, _ = fym.remesh_isotropic(v, f, 0.2, 10, 35.0, guides_io.dumps(guides_io.empty_guides()))
    nv, nf, _ = fym.remesh_isotropic(v, f, 0.2, 10, 35.0, guides_io.dumps(g))
    assert len(nf) > 100
    # FYM-STR8P (GPT STR5p 35: `>100 faces` passed a remesh that ignored the guides — compare the py binding's own
    # control at test_bindings_and_exchange.py): the density sphere must shrink edges INSIDE it. A face is inside when
    # its centroid is in the sphere; its edge size is the mean of its three edge lengths; both sides must be non-empty
    # and the guided output differs from the unguided control.
    assert not np.array_equal(np.asarray(nv), np.asarray(ov)), "the guides did not change the remesh"

    def inside_outside(vv, ff, center=np.array([0.0, 0.0, 0.5]), radius=0.3):
        vv, ff = np.asarray(vv, float), np.asarray(ff, np.int64)
        inside = np.linalg.norm(vv[ff].mean(axis=1) - center, axis=1) < radius
        assert inside.any() and (~inside).any(), (int(inside.sum()), len(ff))
        edge = np.linalg.norm(vv[ff] - vv[ff][:, [1, 2, 0]], axis=2).mean(axis=1)
        area = 0.5 * np.linalg.norm(np.cross(vv[ff[:, 1]] - vv[ff[:, 0]], vv[ff[:, 2]] - vv[ff[:, 0]]), axis=1)
        return float(edge[inside].mean()), float(edge[~inside].mean()), float(area[inside].mean()), int(inside.sum())

    ein_g, eout_g, ain_g, nin_g = inside_outside(nv, nf)
    _, _, ain_u, nin_u = inside_outside(ov, of)
    # within the guided mesh: mean edge inside < 0.8x outside (measured 2026-12-27: 0.1075 vs 0.2027, ratio 0.531;
    # unguided control 0.1960 vs 0.2035, ratio 0.964). A remesh that refines everywhere fails this.
    assert ein_g < 0.8 * eout_g, (ein_g, eout_g, "the edges inside the density sphere are not shorter than outside")
    # against the control: mean face area inside at most half (measured 0.00497 vs 0.01641; faces inside 59 vs 19).
    # A remesh that reaches the ratio by coarsening the outside, without densifying the inside, fails this.
    assert ain_g * 2.0 <= ain_u and nin_g > nin_u, \
        (ain_g, ain_u, nin_g, nin_u, "the density sphere did not densify the mesh inside it")


def test_m4_helpers_add_stroke_loop_poles_symmetry():
    g = guides_io.empty_guides()
    sid = guides_io.add_stroke(g, "flow", [(0, 0, 0), (0, 0, 0), (1, 0, 0)])
    lid = guides_io.add_loop(g, [(1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0)], keep="exact", extra_loops=2)
    assert sid == "s000" and lid == "l000" and len(g["strokes"][0]["points"]) == 2
    with pytest.raises(ValueError):
        guides_io.add_loop(g, [(0, 0, 0), (1, 0, 0)])
    with pytest.raises(ValueError):
        guides_io.add_stroke(g, "flow", [(0, 0, 0), (0, 0, 0)])
    full = guides_io.with_poles_density_symmetry(g, poles=[((0, 0, 1), 5)], symmetry_axis="x")
    assert full["poles"][0]["valence"] == 5 and full["symmetry"]["axis"] == "x" and "symmetry" not in g
    assert guides_io.loads(guides_io.dumps(full)) == full


def test_m4_order_edge_chain_and_resample():
    chain, closed = guides_io.order_edge_chain([(0, 1), (2, 3), (1, 2), (3, 0)])
    assert closed and sorted(chain) == [0, 1, 2, 3]
    chain, closed = guides_io.order_edge_chain([(5, 6), (6, 7)])
    assert not closed and chain in ([5, 6, 7], [7, 6, 5])
    with pytest.raises(ValueError):
        guides_io.order_edge_chain([(0, 1), (0, 2), (0, 3)])
    pts = guides_io.resample_polyline([(0, 0, 0), (1, 0, 0)], 0.25)
    assert len(pts) == 5 and pts[-1] == (1.0, 0.0, 0.0)


def test_density_threshold_scale_and_clusters():
    pos = [(0, 0, 0), (0.01, 0, 0), (3, 0, 0), (9, 9, 9)]
    # weight 0.5 sits ON the threshold (kept); 0.25 is dropped; mean weight of cluster 1 is 0.75
    d = guides_io.density_from_weights(pos, [1.0, 0.5, 1.0, 0.25], edge_scale_at_full=0.5, radius=0.1)
    assert len(d) == 2 and [x["id"] for x in d] == ["d000", "d001"]
    assert abs(d[0]["scale"] - 0.625) < 1e-12 and abs(d[1]["scale"] - 0.5) < 1e-12
    assert abs(d[0]["center"][0] - 0.005) < 1e-12 and d[0]["radius"] == 0.1
    assert guides_io.density_from_weights(pos, [0.0, 0.1, 0.2, 0.3]) == []


def test_resample_spacing_across_a_corner_and_dedup():
    pts = guides_io.resample_polyline([(0, 0, 0), (0.5, 0, 0), (0.5, 1, 0)], 0.25)
    assert pts[0] == (0, 0, 0) and pts[-1] == (0.5, 1.0, 0.0) and len(pts) == 7
    # step 0.3 over a corner: the leftover 0.2 of segment 1 carries into segment 2 (first point there at y = 0.1)
    c = guides_io.resample_polyline([(0, 0, 0), (0.5, 0, 0), (0.5, 1, 0)], 0.3)
    assert len(c) == 6 and abs(c[2][0] - 0.5) < 1e-9 and abs(c[2][1] - 0.1) < 1e-9
    assert guides_io.dedup_points([(0, 0, 0), (0, 0, 0), (1, 0, 0)]) == [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]
    # a closed cycle given out of order, and two disjoint chains are rejected
    chain, closed = guides_io.order_edge_chain([(2, 3), (0, 1), (3, 0), (1, 2)])
    assert closed and chain[0] == 0 and sorted(chain) == [0, 1, 2, 3]
    with pytest.raises(ValueError):
        guides_io.order_edge_chain([(0, 1), (2, 3)])


def test_resample_carry_over_three_segments():
    # step 0.3 over 0.5 + 0.5 + 0.5: the leftover distance carries across BOTH corners -> 6 evenly spaced points
    pts = guides_io.resample_polyline([(0, 0, 0), (0.5, 0, 0), (0.5, 0.5, 0), (0.5, 1, 0)], 0.3)
    assert len(pts) == 6
    want = [(0, 0), (0.3, 0), (0.5, 0.1), (0.5, 0.4), (0.5, 0.7), (0.5, 1.0)]  # one point every 0.3 of arc length
    assert all(abs(p[0] - w[0]) < 1e-9 and abs(p[1] - w[1]) < 1e-9 and p[2] == 0 for p, w in zip(pts, want)), pts


def test_order_edge_chain_open_chain_starts_at_an_end():
    # the chain must start at an endpoint, not at the smallest vertex id
    chain, closed = guides_io.order_edge_chain([(3, 1), (1, 2)])
    assert not closed and chain in ([3, 1, 2], [2, 1, 3])


def test_density_default_threshold_is_half():
    pos = [(0, 0, 0), (5, 0, 0), (10, 0, 0)]
    d = guides_io.density_from_weights(pos, [0.45, 0.55, 0.49], radius=0.1)
    assert len(d) == 1 and d[0]["center"][0] == 5.0
