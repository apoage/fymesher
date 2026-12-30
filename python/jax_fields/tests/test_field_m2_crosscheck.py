"""M2 gate item: the Rust cross-field (fymesher.cross_field, sparse Cholesky) and the independent JAX build + CG solve
(jax_fields.field_m2) agree to < 1 degree on every face of the test meshes."""

import json

import numpy as np
import pytest

fymesher = pytest.importorskip("fymesher", reason="build first: maturin develop -m crates/fymesher-py/Cargo.toml")
from jax_fields import field_m2  # noqa: E402

CUBE_V = np.array([[-.5, -.5, -.5], [.5, -.5, -.5], [.5, .5, -.5], [-.5, .5, -.5],
                   [-.5, -.5, .5], [.5, -.5, .5], [.5, .5, .5], [-.5, .5, .5]])
CUBE_F = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                   [3, 7, 6], [3, 6, 2], [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5]])


def compare(v, f, feats, params=None, guides=None):
    pj = json.dumps(params) if params else None
    d_r, hard_r, soft_r, rep = fymesher.cross_field(v, f, feats, pj, guides)
    d_j, geo, (hard_j, alpha_j, q_j), info = field_m2.field(v, f, feats, params, guides)
    # the two constraint builders agree
    assert np.array_equal(np.isnan(hard_r[:, 0]), np.isnan(hard_j.real))
    hm = ~np.isnan(hard_j.real)
    assert np.allclose(hard_r[hm, 0] + 1j * hard_r[hm, 1], hard_j[hm], atol=1e-9)
    assert np.allclose(soft_r[:, 0], alpha_j, rtol=1e-7, atol=1e-12)
    diff = field_m2.angle_diff_deg(d_r, d_j, geo)
    return diff, json.loads(rep), info


def remeshed_cube(edge=0.08):
    v, f, _ = fymesher.remesh_isotropic(CUBE_V, CUBE_F, edge)
    return v, f


def test_cube_with_creases():
    v, f = remeshed_cube()
    feats = fymesher.feature_edges(v, f, 30.0)
    diff, rep, info = compare(v, f, feats)
    assert diff.max() < 1.0, diff.max()
    assert rep["singularities"] == 8
    assert info["rel_residual"] < 1e-9


def test_rounded_cube_voting_features_with_clusters_and_curvature():
    v, f = remeshed_cube(0.03)
    r = 0.06
    q = np.clip(v, -0.5 + r, 0.5 - r)
    d = v - q
    ln = np.linalg.norm(d, axis=1, keepdims=True)
    v = np.where(ln > 0, q + d / np.where(ln > 0, ln, 1) * r, v)
    feats = fymesher.feature_edges_voting(v, f)
    diff, rep, _ = compare(v, f, feats)
    assert diff.max() < 1.0, (diff.max(), np.percentile(diff, 99))


def test_prism_curvature_only():
    n, h = 40, 16
    a = 2 * np.pi * np.arange(n) / n
    v = np.array([[0.3 * np.cos(t), 0.3 * np.sin(t), j * 0.04] for j in range(h + 1) for t in a])
    f = []
    for j in range(h):
        for i in range(n):
            p, q_, r_, s = j * n + i, j * n + (i + 1) % n, (j + 1) * n + i, (j + 1) * n + (i + 1) % n
            f += [[p, q_, s], [p, s, r_]]
    f = np.array(f)
    diff, _, _ = compare(v, f, np.zeros((0, 2), np.int64))
    assert diff.max() < 1.0, diff.max()


def test_grid_with_flow_stroke_and_loop():
    n = 16
    xs = np.linspace(0, 1, n + 1)
    v = np.array([[x, y, 0.1 * np.sin(3 * x) * np.cos(2 * y)] for y in xs for x in xs])
    idx = lambda i, j: j * (n + 1) + i  # noqa: E731
    f = np.array([t for j in range(n) for i in range(n) for t in ([idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)], [idx(i, j), idx(i + 1, j + 1), idx(i, j + 1)])])
    g = json.dumps({"version": 1, "strokes": [{"id": "a", "kind": "flow", "points": [[0.1, 0.2, 0.0], [0.8, 0.7, 0.05]], "weight": 2.0}],
                    "loops": [{"id": "l", "points": [[0.6, 0.3, 0], [0.7, 0.4, 0], [0.6, 0.5, 0], [0.5, 0.4, 0]], "keep": "exact"}]})
    diff, rep, _ = compare(v, f, np.zeros((0, 2), np.int64), None, g)
    assert rep["stroke_faces"] > 5
    assert diff.max() < 1.0, diff.max()
