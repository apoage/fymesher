"""Rework-2 (V-FYMESHER-M2.2 MUST (M1)), JAX side, red first: zero-area faces (the crate's f32 confetti: 4 faces whose
vertices coincide) must give no NaN normals, frames or dual weights, and a finite field that matches Rust's."""

import json

import numpy as np
import pytest

from jax_fields import field_m2


def icosphere(sub=3):
    t = (1 + 5 ** 0.5) / 2
    v = [[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
         [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]]
    f = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6],
         [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7],
         [9, 8, 1]]
    v = [np.array(x, float) / np.linalg.norm(x) for x in v]
    for _ in range(sub):
        mid = {}

        def m(a, b):
            k = (min(a, b), max(a, b))
            if k not in mid:
                p = v[a] + v[b]
                v.append(p / np.linalg.norm(p))
                mid[k] = len(v) - 1
            return mid[k]
        nf = []
        for a, b, c in f:
            ab, bc, ca = m(a, b), m(b, c), m(c, a)
            nf += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        f = nf
    return np.array(v), np.array(f)


def sphere_with_confetti():
    v, f = icosphere()
    c = np.array([0.42026594281196594, 0.06959804892539978, 0.29835647344589233])
    o = len(v)
    v = np.vstack([v, np.repeat(c[None], 4, 0)])
    f = np.vstack([f, o + np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])])
    return v, f


def test_zero_area_faces_give_finite_geometry_and_field():
    v, f = sphere_with_confetti()
    geo = field_m2.geometry(v, f)
    for name in ("n", "e1", "e2", "area", "w", "tf", "tg"):
        a = getattr(geo, name)
        assert np.isfinite(a).all(), name
    d, geo, _, info = field_m2.field(v, f, np.zeros((0, 2), np.int64))
    assert np.isfinite(d).all()
    assert info["rel_residual"] < 1e-8, info


def test_zero_area_faces_rust_matches_jax():
    # a remeshed cube (creases fix the field: a featureless sphere's field is unique only up to a rotation) + confetti
    fymesher = pytest.importorskip("fymesher", reason="build first: maturin develop -m crates/fymesher-py/Cargo.toml")
    cv = np.array([[-.5, -.5, -.5], [.5, -.5, -.5], [.5, .5, -.5], [-.5, .5, -.5], [-.5, -.5, .5], [.5, -.5, .5], [.5, .5, .5], [-.5, .5, .5]])
    cf = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [3, 7, 6], [3, 6, 2], [0, 4, 7], [0, 7, 3],
                   [1, 2, 6], [1, 6, 5]])
    v, f, _ = fymesher.remesh_isotropic(cv, cf, 0.08)
    c = np.array([0.42026594281196594, 0.06959804892539978, 0.29835647344589233])
    o = len(v)
    v = np.vstack([v, np.repeat(c[None], 4, 0)])
    f = np.vstack([f, o + np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])])
    for feats in (fymesher.feature_edges(v[:o], f[:-4], 30.0), fymesher.feature_edges(v, f, 30.0)):
        d_r, hard_r, soft_r, rep = fymesher.cross_field(v, f, feats, None, None)
        d_j, geo, (hard_j, alpha_j, q_j), info = field_m2.field(v, f, feats)
        assert np.isfinite(d_r).all() and np.isfinite(d_j).all()
        assert np.array_equal(np.isnan(hard_r[:, 0]), np.isnan(hard_j.real))
        assert geo.degenerate.sum() == 4 and json.loads(rep)["degenerate_faces"] == 4
        diff = field_m2.angle_diff_deg(d_r, d_j, geo)[~geo.degenerate]
        assert diff.max() < 1.0, diff.max()
