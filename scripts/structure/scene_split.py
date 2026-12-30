"""FYM-FS6 scene split: a fused skin -> candidate part regions, and soup crumbs -> ONE unexplained region.

Used by `run.py --engine terms --split parts` (opt-in; the default terms engine is unchanged).

METHOD (named, not invented):
- Part boundaries at concave creases: the MINIMA RULE (Hoffman & Richards 1984, "Parts of recognition"): a union of
  solids meets along curves of strongly negative minimum principal curvature. Per edge the normal curvature is
  k_e = (n_i - n_j) . (p_i - p_j) / |p_i - p_j|^2 on smoothed vertex normals (negative = concave); a vertex is in a
  CREASE BAND when its most negative incident k_e is below -CONCAVE_K / diag. The bands are removed, the remaining
  faces fall into connected SEEDS, and the band faces are given back to the nearest seed (geodesic flood).
- Seeds are only candidates: a seed becomes a part when a term explains it (terms.search); coplanar unions (two boxes
  standing on one floor plane) leave one seed for two solids, which the term search splits (greedy MDL union, FS1b).
- Soup crumbs: every edge-connected component under CRUMB_SHARE of the area is a crumb; crumbs are grouped by
  proximity (single linkage at CRUMB_LINK x diag) and the groups are ONE unexplained region, never searched one by one.
- Final face ownership: Variational Shape Approximation's assignment step with primitive proxies (Cohen-Steiner,
  Alliez & Desbrun 2004; Wu & Kobbelt 2005 for sphere / cylinder proxies): every face of the fused skin goes to the
  accepted term whose surface is nearest, when that distance is within the noise allowance; else it is unexplained.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

CONCAVE_K = 40.0        # crease band: min normal curvature < -CONCAVE_K / diag (a rounded crease of radius < diag / 40)
NORMAL_SMOOTH_ITERS = 3  # vertex-normal smoothing passes (1-ring mean) before the curvature (voxel staircase noise)
BAND_DILATE = 1          # rings of faces added to the crease band (closes one-edge gaps in a crease)
SEED_MIN_SHARE = 0.004   # seeds under this share of the component area are not searched (given to the neighbours)
CRUMB_SHARE = 0.01       # components under this share of the total area are soup crumbs
CRUMB_LINK = 0.05        # crumbs closer than this x diag are one group


def face_normals_areas(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    a = np.linalg.norm(c, axis=1)
    return c / np.maximum(a, 1e-30)[:, None], 0.5 * a


def edges_unique(F: np.ndarray) -> np.ndarray:
    E = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    return np.unique(E, axis=0)


def vertex_adjacency(nv: int, E: np.ndarray) -> sparse.csr_matrix:
    A = sparse.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(nv, nv))
    return A.tocsr()


def smoothed_vertex_normals(V: np.ndarray, F: np.ndarray, E: np.ndarray, iters: int = NORMAL_SMOOTH_ITERS) -> np.ndarray:
    fn, fa = face_normals_areas(V, F)
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], fn * fa[:, None])
    A = vertex_adjacency(len(V), E)
    A = A + sparse.identity(len(V), format="csr")
    for _ in range(iters):
        N = A @ N
        N /= np.maximum(np.linalg.norm(N, axis=1), 1e-30)[:, None]
    return N / np.maximum(np.linalg.norm(N, axis=1), 1e-30)[:, None]


def vertex_min_curvature(V: np.ndarray, F: np.ndarray, iters: int = NORMAL_SMOOTH_ITERS) -> np.ndarray:
    """Most negative edge normal curvature at every vertex (smoothed normals); concave < 0."""
    E = edges_unique(F)
    N = smoothed_vertex_normals(V, F, E, iters)
    d = V[E[:, 0]] - V[E[:, 1]]
    k = np.einsum("ij,ij->i", N[E[:, 0]] - N[E[:, 1]], d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-30)
    kmin = np.full(len(V), np.inf)
    np.minimum.at(kmin, E[:, 0], k)
    np.minimum.at(kmin, E[:, 1], k)
    kmin[~np.isfinite(kmin)] = 0.0
    return kmin


def face_adjacency(F: np.ndarray) -> sparse.csr_matrix:
    """Faces sharing an edge."""
    E = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    E.sort(axis=1)
    fid = np.tile(np.arange(len(F)), 3)
    key = E[:, 0].astype(np.int64) * (int(F.max()) + 1) + E[:, 1]
    o = np.argsort(key, kind="stable")
    ks, fs = key[o], fid[o]
    same = ks[1:] == ks[:-1]
    a, b = fs[:-1][same], fs[1:][same]
    A = sparse.coo_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), shape=(len(F), len(F)))
    return A.tocsr()


def crumb_groups(V: np.ndarray, F: np.ndarray, clab: np.ndarray, diag: float,
                 share: float = CRUMB_SHARE, link: float = CRUMB_LINK) -> tuple[np.ndarray, np.ndarray]:
    """(is_crumb per component, group id per component (-1 = not a crumb)): crumbs grouped by single linkage on
    their vertices (distance <= link x diag)."""
    _, fa = face_normals_areas(V, F)
    nc = int(clab.max()) + 1
    ca = np.bincount(clab, weights=fa, minlength=nc)
    crumb = ca < share * ca.sum()
    grp = np.full(nc, -1)
    ids = np.nonzero(crumb)[0]
    if len(ids) == 0:
        return crumb, grp
    # one representative point set per crumb: its face centroids (subsampled)
    cen = V[F].mean(1)
    pts, own = [], []
    for c in ids:  # bounded by the number of components
        fi = np.nonzero(clab == c)[0][:200]
        pts.append(cen[fi])
        own.append(np.full(len(fi), c))
    P, O = np.vstack(pts), np.concatenate(own)
    pairs = cKDTree(P).query_pairs(link * diag, output_type="ndarray")
    m = {c: i for i, c in enumerate(ids)}
    oi = np.array([m[c] for c in O])
    if len(pairs):
        A = sparse.coo_matrix((np.ones(len(pairs)), (oi[pairs[:, 0]], oi[pairs[:, 1]])), shape=(len(ids), len(ids)))
        _, g = connected_components(A, directed=False)
    else:
        g = np.arange(len(ids))
    grp[ids] = g
    return crumb, grp


def concave_seeds(V: np.ndarray, F: np.ndarray, concave_k: float = CONCAVE_K, seed_min_share: float = SEED_MIN_SHARE,
                  band_dilate: int = BAND_DILATE) -> dict[str, Any]:
    """Seeds of one (fused) component: faces outside the concave crease bands, edge-connected. Returns per-face seed
    id (band faces and tiny seeds: given to the nearest seed by a flood over the face graph) and the band mask."""
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    kmin = vertex_min_curvature(V, F)
    band_v = kmin < -concave_k / diag
    band = band_v[F].any(1)
    A = face_adjacency(F)
    for _ in range(band_dilate):
        band = band | (A @ band.astype(float) > 0)
    keep = ~band
    sub = A[keep][:, keep]
    n, lab = connected_components(sub, directed=False)
    _, fa = face_normals_areas(V, F)
    seed = np.full(len(F), -1)
    seed[np.nonzero(keep)[0]] = lab
    sa = np.bincount(lab, weights=fa[keep], minlength=n)
    small = sa < seed_min_share * fa.sum()
    seed[keep] = np.where(small[lab], -1, lab)
    # renumber big seeds by area (largest first)
    big = np.nonzero(~small)[0]
    order = big[np.argsort(-sa[big], kind="stable")]
    remap = np.full(n, -1)
    remap[order] = np.arange(len(order))
    seed = np.where(seed >= 0, remap[np.maximum(seed, 0)], -1)
    core = seed.copy()
    seed = flood_fill_labels(A, seed)
    return {"seed": seed, "core": core, "band": band, "n_seeds": int(len(order)), "kmin": kmin,
            "seed_area_share": [float(sa[i] / fa.sum()) for i in order]}


FACET_K = 40.0            # facets: |normal curvature| < FACET_K / diag (convex AND concave creases cut)
FACET_MIN_SHARE = 0.02    # facets under this share of the seed are not proposal centres


def facet_neighbourhoods(V: np.ndarray, F: np.ndarray, kmin_abs: np.ndarray | None = None,
                         facet_k: float = FACET_K, min_share: float = FACET_MIN_SHARE) -> list[np.ndarray]:
    """Proposal masks for one seed: facets = faces between creases of either sign (|k| over facet_k / diag); each
    mask = one facet + the facets adjacent to it across a crease band (its convex neighbours inside a seed)."""
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    if kmin_abs is None:
        kmin_abs = vertex_abs_curvature(V, F)
    band = (kmin_abs > facet_k / diag)[F].any(1)
    A = face_adjacency(F)
    keep = ~band
    n, lab = connected_components(A[keep][:, keep], directed=False)
    _, fa = face_normals_areas(V, F)
    fl = np.full(len(F), -1)
    fl[np.nonzero(keep)[0]] = lab
    sa = np.bincount(lab, weights=fa[keep], minlength=n)
    big = np.nonzero(sa >= min_share * fa.sum())[0]
    if len(big) < 2:
        return []
    fl = np.where(np.isin(fl, big), fl, -1)
    grown = flood_fill_labels(A, fl, max_iter=6)   # band faces join the nearest facet (bounded: 6 rings)
    # facet adjacency: two grown facets sharing an edge
    Ac = A.tocoo()
    a, b = grown[Ac.row], grown[Ac.col]
    ok = (a >= 0) & (b >= 0) & (a != b)
    pairs = set(zip(a[ok].tolist(), b[ok].tolist()))
    out = []
    for i in big[np.argsort(-sa[big], kind="stable")][:16]:
        nb = {int(j) for (p, j) in pairs if p == i}
        out.append(np.isin(grown, [int(i)] + sorted(nb)))
    return out


def vertex_abs_curvature(V: np.ndarray, F: np.ndarray, iters: int = NORMAL_SMOOTH_ITERS) -> np.ndarray:
    E = edges_unique(F)
    N = smoothed_vertex_normals(V, F, E, iters)
    d = V[E[:, 0]] - V[E[:, 1]]
    k = np.abs(np.einsum("ij,ij->i", N[E[:, 0]] - N[E[:, 1]], d)) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-30)
    kmax = np.zeros(len(V))
    np.maximum.at(kmax, E[:, 0], k)
    np.maximum.at(kmax, E[:, 1], k)
    return kmax


def flood_fill_labels(A: sparse.csr_matrix, lab: np.ndarray, max_iter: int = 10000) -> np.ndarray:
    """Unlabelled faces (-1) take the label of a labelled neighbour, ring by ring (bounded)."""
    lab = lab.copy()
    if not (lab >= 0).any():
        return lab
    k = int(lab.max()) + 1
    for _ in range(max_iter):
        un = lab < 0
        if not un.any():
            break
        idx = np.nonzero(~un)[0]
        H = sparse.csr_matrix((np.ones(len(idx)), (idx, lab[idx])), shape=(len(lab), k))
        votes = (A[un] @ H).toarray() if k * int(un.sum()) < 5e7 else None
        if votes is None:  # very many seeds: column-wise argmax on the sparse product
            S = (A[un] @ H).tocsr()
            best = np.asarray(S.argmax(axis=1)).ravel()
            has = np.asarray(S.max(axis=1).toarray()).ravel() > 0
        else:
            best, has = votes.argmax(1), votes.max(1) > 0
        if not has.any():
            break
        ui = np.nonzero(un)[0]
        lab[ui[has]] = best[has]
    return lab


def noise_allowance(V: np.ndarray, F: np.ndarray, iters: int = 2) -> float:
    """RMS vertex displacement under `iters` passes of 1-ring Laplacian smoothing: the input's high-frequency noise
    (voxel staircase, scan noise). Low-frequency sculpt is NOT in it (it is a shape a term may not follow)."""
    E = edges_unique(F)
    A = vertex_adjacency(len(V), E)
    deg = np.asarray(A.sum(1)).ravel()
    N = smoothed_vertex_normals(V, F, E, 1)
    P = V.copy()
    for _ in range(iters):
        P = (A @ P) / np.maximum(deg, 1)[:, None]
    # normal component only: the tangential drift of an irregular triangulation is not noise
    d = np.einsum("ij,ij->i", P - V, N)
    return float(np.sqrt(np.mean(d * d)))


__all__ = ["concave_seeds", "crumb_groups", "noise_allowance", "face_adjacency", "flood_fill_labels",
           "vertex_min_curvature", "face_normals_areas"]
