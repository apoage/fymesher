"""Rust core (PyO3 `fymesher`) <-> JAX (`jax_fields`) exchange through plain numpy arrays."""

import json

import numpy as np
import pytest

fymesher = pytest.importorskip("fymesher", reason="build first: maturin develop -m crates/fymesher-py/Cargo.toml")
from jax_fields import crossfield_directions, optimize_crossfield  # noqa: E402

CUBE_V = np.array([[-.5, -.5, -.5], [.5, -.5, -.5], [.5, .5, -.5], [-.5, .5, -.5],
                   [-.5, -.5, .5], [.5, -.5, .5], [.5, .5, .5], [-.5, .5, .5]])
CUBE_F = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                   [3, 7, 6], [3, 6, 2], [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5]])


def test_remesh_from_numpy():
    v, f, stats = fymesher.remesh_isotropic(CUBE_V, CUBE_F, 0.2)
    stats = json.loads(stats)
    assert v.dtype == np.float64 and v.shape[1] == 3 and f.shape[1] == 3
    assert stats["output_faces"] == len(f) > 100
    topo = json.loads(fymesher.topology_report(v, f))
    assert topo["closed_manifold"] and topo["euler"] == 2
    assert np.allclose(np.abs(v).max(axis=1), 0.5)


def test_bad_input_raises():
    with pytest.raises(ValueError):
        fymesher.remesh_isotropic(CUBE_V, CUBE_F + 100, 0.2)
    with pytest.raises(ValueError):
        fymesher.quality(CUBE_V, CUBE_F + 100)


def test_quality_from_numpy():
    q = json.loads(fymesher.quality(CUBE_V, CUBE_F))
    assert q["faces"] == 12 and q["vertices"] == 8
    assert q["closed_manifold"] is True and q["components"] == 1
    assert q["min_angle_deg"] == pytest.approx(45.0, abs=1e-9)


def test_rust_features_drive_jax_crossfield_on_cube():
    v, f, _ = fymesher.remesh_isotropic(CUBE_V, CUBE_F, 0.2)
    feats = fymesher.feature_edges(v, f, 30.0)
    assert len(feats) > 0
    z, fr, _ = optimize_crossfield(v, f, feats, steps=4000, lr=0.05)
    d = crossfield_directions(z, fr)
    # aligned to the cube's axes on every face: the second-largest |component| is ~0
    second = np.sort(np.abs(d), axis=1)[:, 1]
    assert second.max() < 0.05, second.max()


def test_seam_split_input_is_welded_like_the_cli():
    # every triangle gets its own 3 vertices (a GLB / per-corner export split at UV seams)
    v = CUBE_V[CUBE_F.reshape(-1)]
    f = np.arange(len(v)).reshape(-1, 3)
    split = json.loads(fymesher.topology_report(v, f, weld=-1.0))
    assert not split["closed_manifold"] and split["boundary_edges"] == 36
    welded = json.loads(fymesher.topology_report(v, f))  # default weld=0.0: exact duplicates merged
    assert welded["closed_manifold"] and welded["euler"] == 2
    nv, nf, _ = fymesher.remesh_isotropic(v, f, 0.2)
    assert json.loads(fymesher.topology_report(nv, nf))["closed_manifold"]


def test_nan_weld_is_refused():
    with pytest.raises(ValueError, match="NaN"):
        fymesher.topology_report(CUBE_V, CUBE_F, weld=float("nan"))


def test_empty_outputs_keep_their_column_count():
    """An empty array is (0, 3) / (0, 2), never (0, 0). The field arrays have one row per face, so only a mesh without
    faces gives empty ones (a mesh with faces and no guides still has F rows in `soft`)."""
    v0, f0, e0 = np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros((0, 2), np.int64)
    d, hard, soft, _ = fymesher.cross_field(v0, f0, e0)
    assert (d.shape, hard.shape, soft.shape) == ((0, 3), (0, 2), (0, 3))
    nv, nf, _ = fymesher.remesh_isotropic(v0, f0, 0.2)
    assert (nv.shape, nf.shape) == ((0, 3), (0, 3))
