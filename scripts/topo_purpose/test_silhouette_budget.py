"""Known-answer tests for scripts/topo_purpose/silhouette_budget.py (FYM-TQ6). Pure python + numpy.
Not in pytest.ini testpaths: run with `python -m pytest -q scripts/topo_purpose`."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import silhouette_budget as sb  # noqa: E402


def _closed_manifold(F):
    from collections import Counter
    c = Counter()
    for f in F:
        for i in range(3):
            a, b = int(f[i]), int(f[(i + 1) % 3])
            c[(a, b)] += 1
    # every directed edge once, and its reverse once (closed, consistently oriented)
    return all(v == 1 for v in c.values()) and all((b, a) in c for (a, b) in c)


def test_sphere_triangle_counts_match_owner_picture():
    assert len(sb.uv_sphere()[1]) == 224
    assert len(sb.cube_sphere()[1]) == 192
    assert len(sb.optimised_sphere()[1]) == 160
    assert len(sb.octa_sphere()[1]) == 128


def test_spheres_closed_oriented_on_unit_sphere():
    for V, F in (sb.uv_sphere(), sb.cube_sphere(), sb.optimised_sphere(), sb.octa_sphere()):
        assert _closed_manifold(F)
        assert np.allclose(np.linalg.norm(V, axis=1), 1.0)
        assert len(V) - len(F) * 3 // 2 + len(F) == 2  # Euler characteristic of a sphere


def test_iou_self_is_one_and_coarse_is_lower():
    views = sb.Views(sb.unique_silhouette_dirs(sb.lattice_dirs_26()), np.zeros(3), 1.0, 96)
    assert len(views.dirs) == 13
    Vr, Fr = sb.ico_sphere(3)
    assert np.allclose(sb.silhouette_ious(Vr, Fr, Vr, Fr, views), 1.0)
    V, F = sb.octa_sphere(1)
    assert sb.silhouette_ious(V, F, Vr, Fr, views).mean() < 0.95


def _grid_plate(n=6):
    """Closed thin box whose top face is an n x n triangulated grid: the grid's inner vertices buy no
    silhouette from any view (the plate's outline is its rim), so M2 must remove triangles."""
    V, F = [], []
    for j in range(n + 1):
        for i in range(n + 1):
            V.append([i / n, j / n, 0.1])
    idx = lambda i, j: j * (n + 1) + i  # noqa: E731
    for j in range(n):
        for i in range(n):
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            F += [[a, b, c], [a, c, d]]
    base = len(V)
    V += [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]]
    b0, b1, b2, b3 = base, base + 1, base + 2, base + 3
    F += [[b0, b2, b1], [b0, b3, b2]]
    rim = [idx(i, 0) for i in range(n)] + [idx(n, j) for j in range(n)] + \
          [idx(i, n) for i in range(n, 0, -1)] + [idx(0, j) for j in range(n, 0, -1)]
    corners = {idx(0, 0): b0, idx(n, 0): b1, idx(n, n): b2, idx(0, n): b3}
    side_base = [b0] * n + [b1] * n + [b2] * n + [b3] * n
    for k in range(len(rim)):
        t0, t1 = rim[k], rim[(k + 1) % len(rim)]
        s0 = side_base[k]
        F.append([t1, t0, s0])
        if t1 in corners:
            F.append([t1, s0, corners[t1]])
    return np.array(V, float), np.array(F)


def test_m2_removes_flat_interior_and_keeps_tetrahedron():
    V, F = _grid_plate(6)
    assert _closed_manifold(F)
    c, r = sb.bounding_sphere(V)
    views = sb.Views(sb.unique_silhouette_dirs(sb.lattice_dirs_26()), c, r, 64)
    res = sb.silhouette_free_collapses(V, F, views)
    assert res["tris_removed"] >= 40  # 72 grid triangles; most of the interior is free
    # silhouettes unchanged after the collapses
    Fo = res["faces_out"]
    assert np.allclose(sb.silhouette_ious(V, Fo, V, F, views), 1.0)
    T = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float)
    TF = np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]])
    vt = sb.Views(sb.unique_silhouette_dirs(sb.lattice_dirs_26()), np.zeros(3), 1.8, 64)
    assert sb.silhouette_free_collapses(T, TF, vt)["tris_removed"] == 0
