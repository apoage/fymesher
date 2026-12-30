"""The four libigl calls the rings spike makes, in numpy / scipy, for the repo venv (libigl is not installed there).

- cotmatrix(V, F): libigl convention, L_ij = (cot a_ij + cot b_ij) / 2 off the diagonal, L_ii = -sum_j L_ij.
- massmatrix(V, F, MASSMATRIX_TYPE_BARYCENTRIC): diagonal, one third of the incident triangle areas per vertex.
- HeatGeodesicsData / heat_geodesics_precompute: unavailable here (raise), so the spike takes its own Dijkstra
  fallback (scripts/spikes/rings/scalar_fields.py compute_centroid_geodesic).
- ambient_occlusion: unavailable (raise); the spike only calls it when `fymesher visibility` dropped faces.
With libigl installed the spike uses the real module and this file is not loaded.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

MASSMATRIX_TYPE_BARYCENTRIC = 1
MASSMATRIX_TYPE_VORONOI = 2
MASSMATRIX_TYPE_DEFAULT = 2
IS_SHIM = True


def cotmatrix(V: np.ndarray, F: np.ndarray) -> sp.csr_matrix:
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    n = len(V)
    rows, cols, vals = [], [], []
    for k in range(3):
        i, j, o = F[:, (k + 1) % 3], F[:, (k + 2) % 3], F[:, k]       # edge (i, j) opposite to vertex o
        u, v = V[i] - V[o], V[j] - V[o]
        cot = np.einsum("ij,ij->i", u, v) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-300)
        rows += [i, j]
        cols += [j, i]
        vals += [0.5 * cot, 0.5 * cot]
    L = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    return (L - sp.diags(np.asarray(L.sum(axis=1)).ravel())).tocsr()


def massmatrix(V: np.ndarray, F: np.ndarray, kind: int = MASSMATRIX_TYPE_BARYCENTRIC) -> sp.csr_matrix:
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    a = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    m = np.zeros(len(V))
    for k in range(3):
        np.add.at(m, F[:, k], a / 3.0)
    return sp.diags(m).tocsr()


class HeatGeodesicsData:
    def __init__(self) -> None:
        raise RuntimeError("heat geodesics: libigl not installed (the spike falls back to Dijkstra)")


def heat_geodesics_precompute(*a, **k):
    raise RuntimeError("heat geodesics: libigl not installed")


def heat_geodesics_solve(*a, **k):
    raise RuntimeError("heat geodesics: libigl not installed")


def ambient_occlusion(*a, **k):
    raise RuntimeError("ambient occlusion: libigl not installed")
