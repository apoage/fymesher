"""V-FYMESHER-M2 solver bug (i), JAX side: soft weights must not grow with the face count (A_f / total area, not
A_f / mean area), and cluster faces are weighted by the curvature anisotropy."""

import numpy as np

from jax_fields import field_m2


def prism(n, h):
    a = 2 * np.pi * np.arange(n) / n
    v = np.array([[0.3 * np.cos(t), 0.3 * np.sin(t), j * 0.8 / h] for j in range(h + 1) for t in a])
    f = []
    for j in range(h):
        for i in range(n):
            p, q, r, s = j * n + i, j * n + (i + 1) % n, (j + 1) * n + i, (j + 1) * n + (i + 1) % n
            f += [[p, q, s], [p, s, r]]
    return v, np.array(f)


def soft_sum(v, f):
    geo = field_m2.geometry(v, f)
    _, alpha, _ = field_m2.constraints(v, f, geo, np.zeros((0, 2), np.int64))
    return alpha.sum()


def test_soft_weights_do_not_grow_with_resolution():
    s1, s4 = soft_sum(*prism(48, 20)), soft_sum(*prism(96, 40))
    assert s1 > 0
    assert abs(s4 / s1 - 1) < 0.05, (s1, s4)
