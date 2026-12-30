"""Tiny numpy meshes for tests."""

import numpy as np


def grid_mesh(n: int = 6, size: float = 1.0):
    """Flat n x n grid on [0,size]^2, z = 0, two triangles per cell (same layout as fymesher-core primitives::grid)."""
    xs = np.linspace(0.0, size, n + 1)
    v = np.array([[x, y, 0.0] for y in xs for x in xs], dtype=np.float64)
    idx = lambda i, j: j * (n + 1) + i  # noqa: E731
    f = []
    for j in range(n):
        for i in range(n):
            f.append([idx(i, j), idx(i + 1, j), idx(i + 1, j + 1)])
            f.append([idx(i, j), idx(i + 1, j + 1), idx(i, j + 1)])
    return v, np.array(f, dtype=np.int64)
