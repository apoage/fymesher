"""FYM-FIX74: Douglas-Peucker on dense outlines must not use one Python call frame per split level.

Run with `-m m3d` (emit_mesh imports manifold3d at module level).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.m3d

N = 1050
TOL = 0.5


@pytest.fixture(scope="module")
def em():
    pytest.importorskip("manifold3d", reason="manifold3d missing: install requirements-dev.txt")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import emit_mesh

    return emit_mesh


def _zigzag() -> np.ndarray:
    """Alternating polyline with slowly shrinking amplitude: the farthest vertex from a chord is next to its start,
    so DP peels one vertex per level (about N levels)."""
    i = np.arange(N, dtype=np.float64)
    return np.column_stack([i, np.where(i % 2 == 0, 1.0, -1.0) * (2.0 - i / N)])


def _zigzag_ring() -> np.ndarray:
    """The zigzag closed through one far vertex; the closed DP then has the whole zigzag as one chain."""
    return np.vstack([_zigzag(), [(N - 1) / 2.0, -3000.0]])


def _ref_ring_arc(em, poly, a, b, tol):
    """The recursive predecessor of `_dp_ring_arc` (FYM-FIX67), kept as the oracle."""
    idx = em._ring_arc(len(poly), a, b)
    k = em._dp_split(poly[idx], tol)
    if k is None:
        return [a]
    m = int(idx[k])
    return _ref_ring_arc(em, poly, a, m, tol) + _ref_ring_arc(em, poly, m, b, tol)


def _ref_open(em, pts, tol):
    """The recursive predecessor of `_dp_simplify_open` (FYM-FIX67), kept as the oracle."""
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) <= 2:
        return pts
    k = em._dp_split(pts, tol)
    if k is None:
        return np.vstack([pts[0], pts[-1]])
    return np.vstack([_ref_open(em, pts[: k + 1], tol)[:-1], _ref_open(em, pts[k:], tol)])


def test_input_exhausts_the_recursive_reference(em):
    assert sys.getrecursionlimit() <= 1000  # precondition: otherwise this file proves nothing
    with pytest.raises(RecursionError):
        _ref_open(em, _zigzag(), TOL)
    with pytest.raises(RecursionError):
        _ref_ring_arc(em, _zigzag_ring(), 0, N, TOL)


def test_open_dense_zigzag_keeps_every_vertex(em):
    pts = _zigzag()
    out = em._dp_simplify_open(pts, TOL)
    assert out.shape == pts.shape
    assert out.tobytes() == pts.tobytes()


def test_closed_dense_zigzag_keeps_every_vertex(em):
    ring = _zigzag_ring()
    out = em._dp_simplify_closed(ring, TOL)
    assert out.shape == ring.shape
    assert out.tobytes() == ring.tobytes()


def test_ring_arc_dense_wrapping_arc(em):
    ring = np.roll(_zigzag_ring(), 500, axis=0)  # the zigzag now runs across index 0
    start, end = 500, (500 + N) % (N + 1)
    assert em._dp_ring_arc(ring, start, end, TOL) == [(start + i) % (N + 1) for i in range(N)]


def _cases():
    rng = np.random.default_rng(74)
    for scale in (1e-12, 1e-10, 1.0, 1e6):
        for n in (3, 4, 7, 32, 200):
            ang = np.sort(rng.uniform(0.0, 2.0 * np.pi, n))
            ring = np.column_stack([np.cos(ang), np.sin(ang)]) * rng.uniform(0.3, 1.0, n)[:, None]
            yield ring * scale, scale
        yield _zigzag()[:120] * scale, scale
        # duplicates, zero chords, straight sides
        square = np.array([[0, 0], [0, 0], [1, 0], [2, 0], [2, 2], [1, 1], [2, 2], [0, 2], [0, 0]], dtype=np.float64)
        yield square * scale, scale
        yield np.zeros((8, 2)), scale


@pytest.mark.parametrize("rel_tol", [0.0, 0.01, 0.3])
def test_open_matches_recursive_reference(em, rel_tol):
    for pts, scale in _cases():
        for p in (pts, pts[::-1], np.vstack([pts, pts[:1]])):
            got, want = em._dp_simplify_open(p, rel_tol * scale), _ref_open(em, p, rel_tol * scale)
            assert got.shape == want.shape and got.tobytes() == want.tobytes()


@pytest.mark.parametrize("rel_tol", [0.0, 0.01, 0.3])
def test_ring_arc_matches_recursive_reference(em, rel_tol):
    for ring, scale in _cases():
        n = len(ring)
        for a, b in ((0, n - 1), (n - 1, 0), (n // 2, n // 3), (1, 0)):
            assert em._dp_ring_arc(ring, a, b, rel_tol * scale) == _ref_ring_arc(em, ring, a, b, rel_tol * scale)


@pytest.mark.parametrize("rel_tol", [0.0, 0.01, 0.3, 10.0])
def test_closed_matches_recursive_reference(em, monkeypatch, rel_tol):
    """Whole closed DP, including `_refine_closed` (large tol, min_pts=6), both windings."""
    calls = [(p, rel_tol * s, m) for ring, s in _cases() for p in (ring, ring[::-1]) for m in (4, 6)]
    got = [em._dp_simplify_closed(p, t, min_pts=m) for p, t, m in calls]
    monkeypatch.setattr(em, "_dp_ring_arc", lambda poly, a, b, tol: _ref_ring_arc(em, poly, a, b, tol))
    for out, (p, t, m) in zip(got, calls):
        want = em._dp_simplify_closed(p, t, min_pts=m)
        assert out.shape == want.shape and out.tobytes() == want.tobytes()
