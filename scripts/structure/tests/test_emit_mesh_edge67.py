"""FYM-FIX67: Douglas-Peucker in emit_mesh.py must end, and keep its contract, at any coordinate scale.

Before the fix a chord shorter than 1e-9 counted as a point, whatever the scale. Its end `b` then had the distance |b - a|,
could win the argmax, and the arc a -> b was split into itself: RecursionError.

Marker `m3d` as in test_emit_mesh_edge62.py: emit_mesh.py imports manifold3d at module level, and these tests skip with
that reason when it is missing."""
import numpy as np
import pytest

pytestmark = pytest.mark.m3d

# The reviewer's `adv` ring (AGY-GATE63 / probe_b2.py). With tol = 1 plain DP keeps fewer than 4 of its vertices.
ADV = np.array([(0.0, 0.0), (2.0, -0.99), (9.9, -0.99), (10.0, 0.99), (12.0, -0.99), (18.0, -0.99), (20.0, 0.0),
                (10.0, 0.995)])


@pytest.fixture
def E():
    pytest.importorskip("manifold3d", reason="manifold3d missing: install requirements-dev.txt")
    import emit_mesh
    return emit_mesh


def _max_error(src, ring):
    """Largest distance of a `src` point to the closed polyline `ring` (no absolute length threshold)."""
    best = np.full(len(src), np.inf)
    for a, b in zip(ring, np.roll(ring, -1, axis=0)):
        ab = b - a
        l2 = float(ab @ ab)
        t = np.clip((src - a) @ ab / l2, 0.0, 1.0) if l2 > 0.0 else np.zeros(len(src))
        best = np.minimum(best, np.linalg.norm(src - (a + t[:, None] * ab), axis=1))
    return float(best.max())


def _ring_indices(out, ring):
    """Index in `ring` (distinct positions) of every vertex of `out`."""
    return [int(np.flatnonzero((ring == p).all(axis=1))[0]) for p in out]


def _proper_crossings(ring):
    def side(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    m, found = len(ring), []
    for i in range(m):
        for j in range(i + 2, m - (i == 0)):
            a, b, c, d = ring[i], ring[(i + 1) % m], ring[j], ring[(j + 1) % m]
            s = (side(a, b, c), side(a, b, d), side(c, d, a), side(c, d, b))
            if min(map(abs, s)) > 1e-12 and s[0] * s[1] < 0 and s[2] * s[3] < 0:
                found.append((i, j))
    return found


@pytest.mark.parametrize("flip", [False, True])
@pytest.mark.parametrize("scale", [1.0, 1e-9, 1e-10, 1e-11, 1e-12])
def test_scaled_adv_ring_keeps_the_contract(E, scale, flip):
    """GATE63 `adv_scale_1e-10` (flip False, shift 0) and `adv_1e-10_rot2_min4`."""
    base = ADV[::-1] if flip else ADV
    for shift in range(len(ADV)):
        ring = np.roll(base, -shift, axis=0) * scale
        out = E._dp_simplify_closed(ring, tol=scale, min_pts=4)
        assert 4 <= len(out) <= len(ring)
        assert _max_error(ring, out) <= scale
        steps = np.diff(_ring_indices(np.vstack([out, out[:1]]), ring)) % len(ring)
        assert (steps > 0).all() and steps.sum() == len(ring)       # ring order, once around: winding is kept
        assert not _proper_crossings(out / scale)
        assert out.tobytes() == E._dp_simplify_closed(ring, tol=scale, min_pts=4).tobytes()


@pytest.mark.parametrize("scale", [1e-10, 1e-12])
def test_scaled_adv_ring_with_zero_tol(E, scale):
    ring = ADV * scale
    out = E._dp_simplify_closed(ring, tol=0.0, min_pts=4)
    assert 4 <= len(out) <= len(ring)
    assert _max_error(ring, out) <= 1e-12 * scale


@pytest.mark.parametrize("exponent", [-30, -34, -40, -60])
def test_result_does_not_depend_on_scale(E, exponent):
    """A power of two scales every intermediate value exactly, so the same vertices must be kept, bit for bit."""
    s = 2.0 ** exponent
    rng = np.random.default_rng(67)
    cases = [(ADV, 1.0, 4)]
    for k in range(20):
        th = 2 * np.pi * (np.arange(40) + 0.8 * rng.random(40)) / 40
        r = 1.0 + 0.25 * rng.random(40)
        cases.append((np.column_stack([r * np.cos(th), r * np.sin(th)]), (0.01, 0.1, 0.35)[k % 3], (4, 12)[k % 2]))
    for ring, tol, min_pts in cases:
        ref = E._dp_simplify_closed(ring, tol=tol, min_pts=min_pts)
        out = E._dp_simplify_closed(ring * s, tol=tol * s, min_pts=min_pts)
        assert np.array_equal(out, ref * s)


def test_short_chord_does_not_split_at_its_own_end(E):
    """|b - a| = 8e-10 > tol, and the vertex between lies on the chord: nothing to split."""
    poly = np.array([(0.0, 0.0), (0.5, 0.0), (8.0, 0.0), (4.0, 5.0)]) * 1e-10
    assert E._dp_ring_arc(poly, 0, 2, 1e-10) == [0]


@pytest.mark.parametrize("scale", [1.0, 1e-10, 1e-12])
def test_zero_length_chords(E, scale):
    """Arc ends at one position: the distance to that position counts, and coincident vertices are never split."""
    spike = np.array([(0.0, 0.0), (1.0, 0.0), (0.0, 0.0), (0.0, 1.0)]) * scale
    assert E._dp_ring_arc(spike, 0, 2, 0.5 * scale) == [0, 1]
    assert E._dp_ring_arc(spike, 0, 2, 2.0 * scale) == [0]
    same = np.full((6, 2), scale)
    assert E._dp_ring_arc(same, 0, 3, 0.0) == [0]


def test_tiny_chord_under_a_large_arc(E):
    """Mixed scales: a 5e-10 chord closes an arc of size 1. The far vertex must be kept."""
    poly = np.array([(0.0, 0.0), (1.0, 0.0), (5e-10, 0.0), (0.0, -1.0)])
    assert E._dp_ring_arc(poly, 0, 2, 1e-10) == [0, 1]


@pytest.mark.parametrize("scale", [1.0, 1e-10, 1e-12])
def test_open_simplification_has_the_same_guard(E, scale):
    straight = np.array([(0.0, 0.0), (0.5, 0.0), (8.0, 0.0)]) * scale
    assert np.array_equal(E._dp_simplify_open(straight, scale), straight[[0, 2]])
    bent = np.array([(0.0, 0.0), (4.0, 3.0), (8.0, 0.0)]) * scale
    assert np.array_equal(E._dp_simplify_open(bent, scale), bent)
