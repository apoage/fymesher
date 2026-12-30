"""Synthetic-only smoke tests of the FYM-TQ4 rule-card checklist (no held-out data)."""
import numpy as np
from toposcore.mesh_io import make_poly_mesh
from toposcore.rulecards_tq4 import check, WEIGHTS


def _torus(nu=24, nv=12, tri=False):
    V = []
    for i in range(nu):
        for j in range(nv):
            u, v = 2 * np.pi * i / nu, 2 * np.pi * j / nv
            V.append([(2 + np.cos(v)) * np.cos(u), (2 + np.cos(v)) * np.sin(u), np.sin(v)])
    F = []
    for i in range(nu):
        for j in range(nv):
            a, b = i * nv + j, ((i + 1) % nu) * nv + j
            c, d = ((i + 1) % nu) * nv + (j + 1) % nv, i * nv + (j + 1) % nv
            F += [[a, b, c], [a, c, d]] if tri else [[a, b, c, d]]
    return make_poly_mesh(np.array(V), F)


def test_weights_cover_nine_rules():
    assert len(WEIGHTS) == 9


def test_quad_torus_is_clean_and_tri_torus_is_worse():
    q, t = check(_torus()), check(_torus(tri=True))
    assert q["measured"]["R1_irregular_share"] == 0.0
    assert q["measured"]["R8_open_loop_share"] == 0.0     # every loop of a torus closes
    assert q["score"] > 0.9
    assert t["score"] < q["score"] - 0.3
