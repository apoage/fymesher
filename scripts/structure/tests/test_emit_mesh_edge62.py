"""FYM-FIX62: closed simplification with fewer DP corners than `min_pts` must keep the outline, the DP corners and `tol`.

The tested functions are pure numpy, but emit_mesh.py imports manifold3d at module level, so every test here carries the
marker `m3d` (requirements-dev.txt): `pytest -m m3d <this file>`. The import is in a fixture:
collection works without manifold3d, and the tests then skip with that reason."""
import numpy as np
import pytest

pytestmark = pytest.mark.m3d


@pytest.fixture
def E():
    pytest.importorskip("manifold3d", reason="manifold3d missing: install requirements-dev.txt")
    import emit_mesh
    return emit_mesh


def _dense_ring(corners, per_side=10):
    c = np.asarray(corners, dtype=np.float64)
    t = np.arange(per_side)[:, None] / per_side
    return np.vstack([a + t * (b - a) for a, b in zip(c, np.roll(c, -1, axis=0))])


SQUARE = [(0, 0), (1, 0), (1, 1), (0, 1)]
TRIANGLE = [(0, 0), (1, 0), (0.3, 0.8)]
HEXAGON = [(np.cos(a), np.sin(a)) for a in np.arange(6) * np.pi / 3]
# Reviewer's probe_b2.py rings. NOISY: midpoint padding reached 1.9605 * tol. DUP: value matching lost the corner (5, 0).
NOISY = np.array([(0.0, 0.0), (2.0, -0.99), (9.9, -0.99), (10.0, 0.99), (12.0, -0.99), (18.0, -0.99), (20.0, 0.0),
                  (10.0, 0.995)])
DUP = np.array([(0, 2), (-5, 0), (0, -0.5), (5, 0), (0, 2), (-2, 0.5), (-5, 0)], dtype=np.float64)


def _baseline_dp(poly, tol):
    """The plain closed DP of b69d68b3, without its `min_pts` fallback."""
    def dp_open(pts):
        if len(pts) <= 2:
            return list(pts)
        a, b = pts[0], pts[-1]
        ab = b - a
        l2 = float(ab @ ab)
        if l2 < 1e-18:
            d = np.linalg.norm(pts - a, axis=1)
        else:
            t = np.clip(((pts - a) @ ab) / l2, 0.0, 1.0)
            d = np.linalg.norm(pts - (a + t[:, None] * ab), axis=1)
        k = int(np.argmax(d))
        return dp_open(pts[: k + 1])[:-1] + dp_open(pts[k:]) if d[k] > tol else [a, b]

    i0 = int(np.argmax(np.linalg.norm(poly - poly.mean(0), axis=1)))
    i1 = int(np.argmax(np.linalg.norm(poly - poly[i0], axis=1)))
    lo, hi = sorted((i0, i1))
    return np.asarray(dp_open(poly[lo : hi + 1])[:-1] + dp_open(np.vstack([poly[hi:], poly[: lo + 1]]))[:-1])


def _max_error(src, ring):
    """Largest distance of a `src` point to the closed polyline `ring`."""
    best = np.full(len(src), np.inf)
    for a, b in zip(ring, np.roll(ring, -1, axis=0)):
        ab = b - a
        l2 = float(ab @ ab)
        t = np.clip((src - a) @ ab / l2, 0.0, 1.0) if l2 > 1e-18 else np.zeros(len(src))
        best = np.minimum(best, np.linalg.norm(src - (a + t[:, None] * ab), axis=1))
    return float(best.max())


def _is_cyclic_subsequence(sub, ring):
    """True if `sub` visits vertices of `ring` in ring order, once around at most (repeated positions allowed)."""
    for s in range(len(ring)):
        rest = iter(np.roll(ring, -s, axis=0))
        if all(any(np.array_equal(p, q) for q in rest) for p in sub):
            return True
    return False


def _proper_crossings(ring):
    def side(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    m, eps, found = len(ring), 1e-12, []
    for i in range(m):
        for j in range(i + 2, m - (i == 0)):
            a, b, c, d = ring[i], ring[(i + 1) % m], ring[j], ring[(j + 1) % m]
            s = (side(a, b, c), side(a, b, d), side(c, d, a), side(c, d, b))
            if min(map(abs, s)) > eps and s[0] * s[1] < 0 and s[2] * s[3] < 0:
                found.append((i, j))
    return found


@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("corners, area, min_pts", [(SQUARE, 1.0, 6), (TRIANGLE, 0.4, 4), (TRIANGLE, 0.4, 6)])
def test_dense_outline_is_not_collapsed(E, corners, area, min_pts, flip):
    """The original bug: `poly[:min_pts]` lies on ONE side of a dense polygon (area 0)."""
    ring = _dense_ring(corners)
    if flip:
        ring = ring[::-1].copy()
    out = E._dp_simplify_closed(ring, tol=0.01, min_pts=min_pts)
    assert len(out) == min_pts                                                  # collinear padding needs no extra vertex
    assert E._signed_area_2d(out) == pytest.approx(-area if flip else area)     # same outline and winding
    for p in corners:
        assert np.linalg.norm(out - p, axis=1).min() < 1e-9
    assert len(np.unique(out, axis=0)) == len(out)
    assert _is_cyclic_subsequence(out, ring)


def test_polyline_profile_of_square_keeps_area(E):
    prof = {"kind": "polyline", "pts": _dense_ring(SQUARE), "diam": float(np.sqrt(2.0))}
    assert E._signed_area_2d(E.sample_profile_2d(prof)) == pytest.approx(1.0)


@pytest.mark.parametrize("corners, min_pts", [(SQUARE, 4), (TRIANGLE, 3), (HEXAGON, 6)])
def test_enough_dp_corners_is_unchanged(E, corners, min_pts):
    """Control: with `min_pts` DP corners already there, the result is the baseline's, byte for byte. (The hexagon gives 7
    vertices, not 6: a float tie in DP keeps one flat-edge point. That is baseline behaviour, not part of this fix.)"""
    ring = _dense_ring(corners)
    ref = _baseline_dp(ring, 0.01)
    assert len(ref) >= min_pts
    out = E._dp_simplify_closed(ring, tol=0.01, min_pts=min_pts)
    assert out.dtype == ref.dtype and out.shape == ref.shape and out.tobytes() == ref.tobytes()
    assert _max_error(ring, out) <= 0.01


def test_reviewer_noisy_ring_stays_within_tol(E):
    assert len(_baseline_dp(NOISY, 1.0)) < 4        # the min_pts path is taken
    out = E._dp_simplify_closed(NOISY, tol=1.0, min_pts=4)
    assert 4 <= len(out) <= len(NOISY)
    assert _max_error(NOISY, out) <= 1.0            # was 10.04 (baseline) and 1.9605 (failed candidate)
    assert _is_cyclic_subsequence(out, NOISY)
    assert not _proper_crossings(out)


def test_reviewer_duplicate_corner_is_kept_by_index(E):
    """The probe's exact state: DP kept ring indices [6, 0, 3]; positions 0/4 and 1/6 coincide."""
    keep = E._refine_closed(DUP, [6, 0, 3], 1.0, 4)
    assert {6, 0, 3} <= set(keep) and len(keep) >= 4
    steps = np.diff(keep + keep[:1]) % len(DUP)
    assert (steps > 0).all() and steps.sum() == len(DUP)    # ring order, exactly once around
    assert (DUP[keep] == (5.0, 0.0)).all(axis=1).any()


def test_duplicate_corner_ring_end_to_end(E):
    ref = _baseline_dp(DUP, 1.0)
    assert len(ref) == 3
    out = E._dp_simplify_closed(DUP, tol=1.0, min_pts=4)
    assert len(out) >= 4
    for p in ref:
        assert (out == p).all(axis=1).any()
    assert _max_error(DUP, out) <= 1.0
    assert _is_cyclic_subsequence(out, DUP)


def test_too_few_distinct_positions_ends_without_duplicates(E):
    ring = np.repeat(np.array(TRIANGLE, dtype=np.float64), 4, axis=0)
    out = E._dp_simplify_closed(ring, tol=0.01, min_pts=6)
    assert len(out) == 3 and E._signed_area_2d(out) == pytest.approx(0.4)


def test_random_simple_rings_keep_the_contract(E):
    rng = np.random.default_rng(62)
    refined = 0
    for case in range(60):
        th = 2 * np.pi * (np.arange(40) + 0.8 * rng.random(40)) / 40
        r = 1.0 + 0.25 * rng.random(40)
        ring = np.column_stack([r * np.cos(th), (0.3 if case % 2 else 1.0) * r * np.sin(th)])
        tol, min_pts = (0.1, 0.2, 0.35)[case % 3], (4, 6, 12)[case // 3 % 3]
        ref = _baseline_dp(ring, tol)
        out = E._dp_simplify_closed(ring, tol=tol, min_pts=min_pts)
        assert np.array_equal(out, E._dp_simplify_closed(ring, tol=tol, min_pts=min_pts))
        assert min_pts <= len(out) <= len(ring)
        assert _max_error(ring, out) <= tol * (1 + 1e-9)
        assert _is_cyclic_subsequence(out, ring)
        for p in ref:
            assert (out == p).all(axis=1).any()
        if len(ref) >= min_pts:
            assert np.array_equal(out, ref)
        else:
            refined += 1
            assert not _proper_crossings(out)
    assert refined >= 10
