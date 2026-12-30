"""Part B Step 3: Embed 2D bridge patterns onto curved 3D gap surfaces G subset S and relax.

Supports:
  - Floater Mean-Value Coordinate (MVC) 2D harmonic parameterization of a gap submesh G subset S
    onto the pattern's canonical 2D polygon + exact inverse barycentric lift onto G.
  - Direct 3D graph-harmonic initialization + surface reprojection for annuli / circle-in-grid
    and fallback when G has non-convex cutouts.
  - Guarded tangential Laplacian relaxation with exact nearest-surface reprojection onto S
    (via libigl when available, with pure-NumPy/SciPy triangle-projection fallback),
    keeping all boundary vertices strictly fixed.
  - Reports flipped faces (vs surface normal & negative Jacobian), scaled Jacobian (min/p10/mean),
    surface distance error, and aspect ratios.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree

from patterns import PatchMesh

try:
    import igl  # type: ignore
    HAS_IGL = True
except ImportError:
    HAS_IGL = False


# ---------------------------------------------------------------------------
# Fast Nearest-Point-on-Surface Projection (libigl + pure-NumPy fallback)
# ---------------------------------------------------------------------------

def _closest_point_on_triangle_batch(
    P: np.ndarray, A: np.ndarray, B: np.ndarray, C: np.ndarray
) -> np.ndarray:
    """Vectorized exact closest point on triangles (A, B, C) for query points P (Ericson RTCD)."""
    ab = B - A
    ac = C - A
    ap = P - A
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)

    bp = P - B
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)

    cp = P - C
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    out = np.empty_like(P)
    # Vertex A region
    mA = (d1 <= 0.0) & (d2 <= 0.0)
    out[mA] = A[mA]
    # Vertex B region
    mB = (~mA) & (d3 >= 0.0) & (d4 <= d3)
    out[mB] = B[mB]
    # Edge AB region
    mAB = (~mA) & (~mB) & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    if np.any(mAB):
        v = d1[mAB] / np.maximum(d1[mAB] - d3[mAB], 1e-15)
        out[mAB] = A[mAB] + v[:, None] * ab[mAB]
    # Vertex C region
    mC = (~mA) & (~mB) & (~mAB) & (d6 >= 0.0) & (d5 <= d6)
    out[mC] = C[mC]
    # Edge AC region
    mAC = (~mA) & (~mB) & (~mAB) & (~mC) & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    if np.any(mAC):
        w = d2[mAC] / np.maximum(d2[mAC] - d6[mAC], 1e-15)
        out[mAC] = A[mAC] + w[:, None] * ac[mAC]
    # Edge BC region
    mBC = (~mA) & (~mB) & (~mAB) & (~mC) & (~mAC) & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    if np.any(mBC):
        w = (d4[mBC] - d3[mBC]) / np.maximum((d4[mBC] - d3[mBC]) + (d5[mBC] - d6[mBC]), 1e-15)
        out[mBC] = B[mBC] + w[:, None] * (C[mBC] - B[mBC])
    # Interior face region
    mIn = ~(mA | mB | mAB | mC | mAC | mBC)
    if np.any(mIn):
        denom = 1.0 / np.maximum(va[mIn] + vb[mIn] + vc[mIn], 1e-15)
        v = vb[mIn] * denom
        w = vc[mIn] * denom
        out[mIn] = A[mIn] + ab[mIn] * v[:, None] + ac[mIn] * w[:, None]
    return out


class SurfaceProjector:
    """Nearest-point and surface-normal query engine over a reference triangle mesh S."""

    def __init__(self, V: np.ndarray, F: np.ndarray) -> None:
        self.V = np.ascontiguousarray(V, dtype=np.float64)
        self.F = np.ascontiguousarray(F, dtype=np.int64)
        e1 = self.V[self.F[:, 1]] - self.V[self.F[:, 0]]
        e2 = self.V[self.F[:, 2]] - self.V[self.F[:, 0]]
        fn = np.cross(e1, e2)
        fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
        self.FN = fn / np.maximum(fn_len, 1e-15)
        self.diag = float(np.linalg.norm(self.V.max(axis=0) - self.V.min(axis=0)))
        self._tri_centers = self.V[self.F].mean(axis=1)
        self._tree = cKDTree(self._tri_centers) if not HAS_IGL else None

    def project(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (closest_pts (M,3), face_normals (M,3), distances (M,))."""
        pts = np.ascontiguousarray(pts, dtype=np.float64)
        if len(pts) == 0:
            return pts.copy(), np.zeros((0, 3)), np.zeros((0,))
        if HAS_IGL:
            sqd, fi, C = igl.point_mesh_squared_distance(pts, self.V, self.F)
            sqd = np.atleast_1d(np.asarray(sqd, dtype=np.float64))
            fi = np.atleast_1d(np.asarray(fi, dtype=np.int64))
            C = np.atleast_2d(np.asarray(C, dtype=np.float64))
            return C, self.FN[fi], np.sqrt(np.maximum(sqd, 0.0))

        # Pure-NumPy fallback via top-k nearest triangle centroids
        k = min(16, len(self.F))
        _, idxs = self._tree.query(pts, k=k)
        if k == 1:
            idxs = idxs[:, None]
        M = len(pts)
        P_rep = np.repeat(pts, k, axis=0)
        F_flat = self.F[idxs.ravel()]
        C_all = _closest_point_on_triangle_batch(
            P_rep, self.V[F_flat[:, 0]], self.V[F_flat[:, 1]], self.V[F_flat[:, 2]]
        ).reshape(M, k, 3)
        d2 = np.sum((C_all - pts[:, None, :]) ** 2, axis=2)
        best = np.argmin(d2, axis=1)
        rows = np.arange(M)
        C_best = C_all[rows, best]
        fi_best = idxs[rows, best]
        return C_best, self.FN[fi_best], np.sqrt(np.maximum(d2[rows, best], 0.0))


# ---------------------------------------------------------------------------
# Floater Mean-Value Coordinates (MVC) 2D Parameterization & Inverse Lift
# ---------------------------------------------------------------------------

def _extract_ordered_boundary_loop(F: np.ndarray) -> list[int]:
    """Return the unique ordered CCW boundary vertex loop of a topological disc mesh."""
    directed: set[tuple[int, int]] = set()
    for t in F:
        a, b, c = int(t[0]), int(t[1]), int(t[2])
        directed.add((a, b)); directed.add((b, c)); directed.add((c, a))
    nxt: dict[int, int] = {}
    for u, v in directed:
        if (v, u) not in directed:
            nxt[u] = v
    if not nxt:
        return []
    start = next(iter(nxt))
    loop = [start]
    cur = nxt[start]
    while cur != start and len(loop) <= len(nxt) + 1:
        loop.append(cur)
        cur = nxt[cur]
    return loop


def _map_boundary_to_pattern_uv(
    loop_pts_3d: np.ndarray,
    pattern_bnd_3d: np.ndarray,
    pattern_bnd_uv: np.ndarray,
) -> np.ndarray:
    """Map an arbitrary 3D boundary loop of G onto the 2D polygon boundary of `patch` by arc-length."""
    # Compute cumulative arc-length along pattern_bnd_3d (closed)
    M = len(pattern_bnd_3d)
    p_closed = np.vstack([pattern_bnd_3d, pattern_bnd_3d[0:1]])
    uv_closed = np.vstack([pattern_bnd_uv, pattern_bnd_uv[0:1]])
    seg_p = p_closed[1:] - p_closed[:-1]
    seg_len = np.linalg.norm(seg_p, axis=1)
    cum_p = np.concatenate([[0.0], np.cumsum(seg_len)])
    tot_p = max(float(cum_p[-1]), 1e-12)

    # Project each loop_pts_3d vertex onto its closest segment of pattern_bnd_3d
    K = len(loop_pts_3d)
    uv_out = np.zeros((K, 2), dtype=np.float64)
    seg_l2 = np.maximum(np.sum(seg_p ** 2, axis=1), 1e-18)
    for i, q in enumerate(loop_pts_3d):
        diff = q[None, :] - pattern_bnd_3d
        t = np.clip(np.einsum("ij,ij->i", diff, seg_p) / seg_l2, 0.0, 1.0)
        proj = pattern_bnd_3d + t[:, None] * seg_p
        d2 = np.sum((proj - q[None, :]) ** 2, axis=1)
        j = int(np.argmin(d2))
        tj = float(t[j])
        uv_out[i] = (1.0 - tj) * uv_closed[j] + tj * uv_closed[j + 1]
    return uv_out


def compute_mvc_parameterization(
    gap_V: np.ndarray,
    gap_F: np.ndarray,
    bnd_verts: list[int],
    bnd_uv: np.ndarray,
) -> np.ndarray | None:
    """Floater (2003) Mean-Value Coordinate harmonic map of disc submesh G -> convex 2D domain."""
    n_v = len(gap_V)
    fixed = np.zeros(n_v, dtype=bool)
    uv = np.zeros((n_v, 2), dtype=np.float64)
    fixed[bnd_verts] = True
    uv[bnd_verts] = bnd_uv

    free = np.where(~fixed)[0]
    if len(free) == 0:
        return uv

    # Accumulate positive mean-value weights w_{i,j} = (tan(alpha_L/2) + tan(alpha_R/2)) / ||v_j - v_i||
    weights: dict[tuple[int, int], float] = {}
    for tri in gap_F:
        ids = [int(tri[0]), int(tri[1]), int(tri[2])]
        pts = [gap_V[ids[0]], gap_V[ids[1]], gap_V[ids[2]]]
        for k in range(3):
            vi = ids[k]
            if fixed[vi]:
                continue
            vj = ids[(k + 1) % 3]
            vk = ids[(k + 2) % 3]
            ej = pts[(k + 1) % 3] - pts[k]
            ek = pts[(k + 2) % 3] - pts[k]
            lj = float(np.linalg.norm(ej))
            lk = float(np.linalg.norm(ek))
            if lj < 1e-14 or lk < 1e-14:
                continue
            cos_a = float(np.clip(np.dot(ej, ek) / (lj * lk), -0.999999, 0.999999))
            # tan(alpha/2) = sqrt((1 - cos_a) / (1 + cos_a))
            tan_half = math.sqrt(max(1.0 - cos_a, 0.0) / max(1.0 + cos_a, 1e-12))
            weights[(vi, vj)] = weights.get((vi, vj), 0.0) + tan_half / lj
            weights[(vi, vk)] = weights.get((vi, vk), 0.0) + tan_half / lk

    fmap = np.full(n_v, -1, dtype=np.int64)
    fmap[free] = np.arange(len(free), dtype=np.int64)

    row_sum = np.zeros(len(free), dtype=np.float64)
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    rhs = np.zeros((len(free), 2), dtype=np.float64)

    for (vi, vj), w in weights.items():
        fi = int(fmap[vi])
        if fi < 0:
            continue
        row_sum[fi] += w
        if fixed[vj]:
            rhs[fi] += w * uv[vj]
        else:
            rows.append(fi)
            cols.append(int(fmap[vj]))
            vals.append(-w)

    for fi in range(len(free)):
        rows.append(fi)
        cols.append(fi)
        vals.append(row_sum[fi] if row_sum[fi] > 1e-14 else 1.0)

    A = sp.csc_matrix((vals, (rows, cols)), shape=(len(free), len(free)))
    try:
        sol = spla.spsolve(A, rhs)
    except Exception:
        return None
    if sol.ndim == 1:
        sol = sol.reshape(-1, 2)
    if not np.all(np.isfinite(sol)):
        return None
    uv[free] = sol
    return uv


def inverse_lift_uv_to_3d(
    query_uv: np.ndarray,
    gap_uv: np.ndarray,
    gap_V: np.ndarray,
    gap_F: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Lift 2D points ``query_uv`` to 3D via barycentric lookup in ``(gap_uv, gap_F)``.

    Returns (pts_3d (Q, 3), found_mask (Q, bool)).
    """
    t0 = gap_uv[gap_F[:, 0]]
    t1 = gap_uv[gap_F[:, 1]]
    t2 = gap_uv[gap_F[:, 2]]
    xmin = np.minimum(np.minimum(t0[:, 0], t1[:, 0]), t2[:, 0]) - 1e-6
    xmax = np.maximum(np.maximum(t0[:, 0], t1[:, 0]), t2[:, 0]) + 1e-6
    ymin = np.minimum(np.minimum(t0[:, 1], t1[:, 1]), t2[:, 1]) - 1e-6
    ymax = np.maximum(np.maximum(t0[:, 1], t1[:, 1]), t2[:, 1]) + 1e-6

    v0 = t1 - t0
    v1 = t2 - t0
    denom = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
    valid_t = np.abs(denom) > 1e-14

    Q = len(query_uv)
    pts_3d = np.zeros((Q, 3), dtype=np.float64)
    found = np.zeros(Q, dtype=bool)
    eps = -1e-4

    for qi, u in enumerate(query_uv):
        cand = np.where(valid_t & (u[0] >= xmin) & (u[0] <= xmax) & (u[1] >= ymin) & (u[1] <= ymax))[0]
        if len(cand) == 0:
            continue
        v2 = u[None, :] - t0[cand]
        d = denom[cand]
        b1 = (v2[:, 0] * v1[cand, 1] - v2[:, 1] * v1[cand, 0]) / d
        b2 = (v0[cand, 0] * v2[:, 1] - v0[cand, 1] * v2[:, 0]) / d
        b0 = 1.0 - b1 - b2
        inside = (b0 >= eps) & (b1 >= eps) & (b2 >= eps)
        if np.any(inside):
            pick = int(np.where(inside)[0][0])
            ti = int(cand[pick])
            w0, w1, w2 = float(b0[pick]), float(b1[pick]), float(b2[pick])
            f = gap_F[ti]
            pts_3d[qi] = w0 * gap_V[f[0]] + w1 * gap_V[f[1]] + w2 * gap_V[f[2]]
            found[qi] = True

    return pts_3d, found


# ---------------------------------------------------------------------------
# 3D Harmonic Initialization on Patch Graph
# ---------------------------------------------------------------------------

def solve_3d_harmonic_init(
    n_verts: int,
    faces: list[list[int]],
    fixed_idx: np.ndarray,
    fixed_pts_3d: np.ndarray,
) -> np.ndarray:
    """Solve uniform 3D graph-harmonic coordinates for interior patch vertices with fixed boundary."""
    V = np.zeros((n_verts, 3), dtype=np.float64)
    fixed = np.zeros(n_verts, dtype=bool)
    fixed[fixed_idx] = True
    V[fixed_idx] = fixed_pts_3d

    free = np.where(~fixed)[0]
    if len(free) == 0:
        return V

    nbrs: list[set[int]] = [set() for _ in range(n_verts)]
    for f in faces:
        m = len(f)
        for i in range(m):
            u, v = f[i], f[(i + 1) % m]
            nbrs[u].add(v); nbrs[v].add(u)

    fmap = np.full(n_verts, -1, dtype=np.int64)
    fmap[free] = np.arange(len(free), dtype=np.int64)
    rows, cols, vals = [], [], []
    rhs = np.zeros((len(free), 3), dtype=np.float64)

    for fi, v in enumerate(free):
        nb = nbrs[v]
        rows.append(fi); cols.append(fi); vals.append(float(max(len(nb), 1)))
        for u in nb:
            if fixed[u]:
                rhs[fi] += V[u]
            else:
                rows.append(fi); cols.append(int(fmap[u])); vals.append(-1.0)

    A = sp.csc_matrix((vals, (rows, cols)), shape=(len(free), len(free)))
    sol = spla.spsolve(A, rhs)
    if sol.ndim == 1:
        sol = sol.reshape(-1, 3)
    V[free] = sol
    return V


# ---------------------------------------------------------------------------
# Quality Metrics (Knupp Scaled Jacobian + Oriented Normal Check)
# ---------------------------------------------------------------------------

def scaled_jacobian_quad_3d(
    p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, ref_normal: np.ndarray | None = None
) -> float:
    """Knupp / Verdict scaled Jacobian of a 3D quad in [-1, 1]; signed against ref_normal if given."""
    pts = (p0, p1, p2, p3)
    n = np.cross(p2 - p0, p3 - p1)
    n_len = float(np.linalg.norm(n))
    if n_len < 1e-15:
        return 0.0
    n = n / n_len
    if ref_normal is not None:
        rn = ref_normal / max(float(np.linalg.norm(ref_normal)), 1e-15)
        # Use reference surface normal to detect flipped faces!
        if float(np.dot(n, rn)) < 0.0:
            n = rn
    sjs = []
    for k in range(4):
        e_next = pts[(k + 1) % 4] - pts[k]
        e_prev = pts[(k - 1) % 4] - pts[k]
        l1 = float(np.linalg.norm(e_next))
        l2 = float(np.linalg.norm(e_prev))
        if l1 < 1e-15 or l2 < 1e-15:
            return 0.0
        sjs.append(float(np.dot(np.cross(e_next, e_prev), n)) / (l1 * l2))
    return float(min(sjs))


def scaled_jacobian_tri_3d(
    p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, ref_normal: np.ndarray | None = None
) -> float:
    """Normalized scaled Jacobian of a 3D triangle (equilateral = 1.0, flipped < 0)."""
    e1 = p1 - p0
    e2 = p2 - p0
    n = np.cross(e1, e2)
    n_len = float(np.linalg.norm(n))
    if n_len < 1e-15:
        return 0.0
    l1 = float(np.linalg.norm(e1))
    l2 = float(np.linalg.norm(e2))
    l3 = float(np.linalg.norm(p2 - p1))
    denom = max(l1 * l2, l2 * l3, l3 * l1, 1e-15)
    sj = (2.0 / math.sqrt(3.0)) * (n_len / denom)
    if ref_normal is not None and float(np.dot(n, ref_normal)) < 0.0:
        return -sj
    return float(min(sj, 1.0))


def evaluate_embedded_patch(
    V: np.ndarray,
    faces: list[list[int]],
    projector: SurfaceProjector,
    fixed_mask: np.ndarray,
) -> dict[str, Any]:
    """Evaluate 3D scaled Jacobian, flipped faces vs S, surface distance, and edge ratios."""
    if not faces:
        return {"faces": 0, "n_flipped": 0, "sj_min": 0.0, "sj_p10": 0.0, "sj_mean": 0.0}

    centroids = np.array([V[f].mean(axis=0) for f in faces], dtype=np.float64)
    _, ref_fn, c_dists = projector.project(centroids)

    sjs: list[float] = []
    n_flipped = 0
    for fi, f in enumerate(faces):
        rn = ref_fn[fi]
        if len(f) == 4:
            # Check orientation dot first
            n_q = np.cross(V[f[2]] - V[f[0]], V[f[3]] - V[f[1]])
            sj = scaled_jacobian_quad_3d(V[f[0]], V[f[1]], V[f[2]], V[f[3]], ref_normal=rn)
            if sj <= 0.0 or float(np.dot(n_q, rn)) <= 0.0:
                n_flipped += 1
        else:
            sj = scaled_jacobian_tri_3d(V[f[0]], V[f[1]], V[f[2]], ref_normal=rn)
            if sj <= 0.0:
                n_flipped += 1
        sjs.append(sj)

    sj_arr = np.asarray(sjs, dtype=np.float64)
    free_idx = np.where(~fixed_mask)[0]
    if len(free_idx) > 0:
        _, _, v_dists = projector.project(V[free_idx])
    else:
        v_dists = np.zeros(1)

    elens: list[float] = []
    for f in faces:
        m = len(f)
        for i in range(m):
            elens.append(float(np.linalg.norm(V[f[(i + 1) % m]] - V[f[i]])))
    e_arr = np.asarray(elens, dtype=np.float64)
    e_med = max(float(np.median(e_arr)), 1e-12)
    diag = max(projector.diag, 1e-12)

    return {
        "faces": len(faces),
        "quads": sum(1 for f in faces if len(f) == 4),
        "tris": sum(1 for f in faces if len(f) == 3),
        "n_flipped": int(n_flipped),
        "sj_min": round(float(np.min(sj_arr)), 4),
        "sj_p10": round(float(np.percentile(sj_arr, 10.0)), 4),
        "sj_mean": round(float(np.mean(sj_arr)), 4),
        "vert_dist_mean_rel": round(float(np.mean(v_dists)) / diag, 6),
        "vert_dist_max_rel": round(float(np.max(v_dists)) / diag, 6),
        "centroid_dist_mean_rel": round(float(np.mean(c_dists)) / diag, 6),
        "edge_len_ratio_p95": round(float(np.percentile(e_arr, 95.0) / max(np.percentile(e_arr, 5.0), 1e-12)), 3),
        "edge_len_med": round(e_med, 5),
    }


# ---------------------------------------------------------------------------
# Guarded Tangential Laplacian Relaxation + Reprojection onto S
# ---------------------------------------------------------------------------

def relax_patch_on_surface(
    V_init: np.ndarray,
    faces: list[list[int]],
    fixed_mask: np.ndarray,
    projector: SurfaceProjector,
    n_iters: int = 24,
    step: float = 0.50,
    n_untangle: int = 12,
) -> np.ndarray:
    """Tangential Laplacian relaxation with exact reprojection onto S; boundary vertices strictly fixed."""
    n = len(V_init)
    V = V_init.copy()
    free_idx = np.where(~fixed_mask)[0]
    if len(free_idx) == 0:
        return V

    nbrs: list[set[int]] = [set() for _ in range(n)]
    v_faces: list[list[int]] = [[] for _ in range(n)]
    for fi, f in enumerate(faces):
        m = len(f)
        for i in range(m):
            u, v = f[i], f[(i + 1) % m]
            nbrs[u].add(v); nbrs[v].add(u)
            v_faces[u].append(fi)
    nbr_lists = [list(s) for s in nbrs]

    # Snap initial free vertices exactly onto S
    C0, N0, _ = projector.project(V[free_idx])
    V[free_idx] = C0

    # Precompute surface reference normals at face centroids (refreshed periodically)
    def _face_ref_normals() -> np.ndarray:
        cents = np.array([V[f].mean(axis=0) for f in faces], dtype=np.float64)
        _, fns, _ = projector.project(cents)
        return fns

    ref_fn = _face_ref_normals()

    def _min_inc_sj(vi: int, pos: np.ndarray, ref_n: np.ndarray) -> float:
        old = V[vi].copy()
        V[vi] = pos
        msj = 1.0
        for fi in v_faces[vi]:
            f = faces[fi]
            if len(f) == 4:
                sj = scaled_jacobian_quad_3d(V[f[0]], V[f[1]], V[f[2]], V[f[3]], ref_normal=ref_n[fi])
            else:
                sj = scaled_jacobian_tri_3d(V[f[0]], V[f[1]], V[f[2]], ref_normal=ref_n[fi])
            if sj < msj:
                msj = sj
        V[vi] = old
        return msj

    # Pass 1: Tangential Laplacian smoothing + exact reprojection (ALWAYS guarded so clean init never flips!)
    # For valence-3 interior vertices (diamond tips), include incident-quad opposite corners so they balance cleanly!
    v_face_other: list[list[int]] = [
        sorted({u for fi in v_faces[vi] for u in faces[fi] if u != vi}) for vi in range(n)
    ]
    cur_normals = N0
    for it in range(n_iters):
        cand = V[free_idx].copy()
        for k, vi in enumerate(free_idx):
            nb = nbr_lists[vi]
            if not nb:
                continue
            if len(nb) == 3 and v_face_other[vi]:
                avg = 0.35 * V[nb].mean(axis=0) + 0.65 * V[v_face_other[vi]].mean(axis=0)
            else:
                avg = V[nb].mean(axis=0)
            delta = avg - V[vi]
            # Tangential component removes normal shrinkage on curved surfaces
            n_v = cur_normals[k]
            delta_tan = delta - float(np.dot(delta, n_v)) * n_v
            cand[k] = V[vi] + step * delta_tan
        C_new, cur_normals, _ = projector.project(cand)

        if it % 6 == 0:
            ref_fn = _face_ref_normals()
        for k, vi in enumerate(free_idx):
            old_sj = _min_inc_sj(vi, V[vi], ref_fn)
            new_sj = _min_inc_sj(vi, C_new[k], ref_fn)
            if (old_sj > 0.0 and new_sj > 0.05) or (old_sj <= 0.0 and new_sj >= old_sj - 1e-4):
                V[vi] = C_new[k]

    # Pass 2: Guarded SJ-barrier untangling for any remaining skewed or flipped faces
    ref_fn = _face_ref_normals()
    lambdas = (0.75, 0.50, 0.25, 0.90)
    for _ in range(n_untangle):
        bad_verts: list[int] = []
        bad_set: set[int] = set()
        for fi, f in enumerate(faces):
            if len(f) == 4:
                sj = scaled_jacobian_quad_3d(V[f[0]], V[f[1]], V[f[2]], V[f[3]], ref_normal=ref_fn[fi])
            else:
                sj = scaled_jacobian_tri_3d(V[f[0]], V[f[1]], V[f[2]], ref_normal=ref_fn[fi])
            if sj < 0.30:
                for vi in f:
                    if not fixed_mask[vi] and vi not in bad_set and nbr_lists[vi]:
                        bad_set.add(vi)
                        bad_verts.append(vi)
        if not bad_verts:
            break
        cand_list = []
        for vi in bad_verts:
            avg = V[nbr_lists[vi]].mean(axis=0)
            for lam in lambdas:
                cand_list.append((1.0 - lam) * V[vi] + lam * avg)
        C_all, _, _ = projector.project(np.asarray(cand_list, dtype=np.float64))
        moved = 0
        n_lam = len(lambdas)
        for bi, vi in enumerate(bad_verts):
            best_sj = _min_inc_sj(vi, V[vi], ref_fn)
            best_p = None
            base = bi * n_lam
            for li in range(n_lam):
                sj_c = _min_inc_sj(vi, C_all[base + li], ref_fn)
                if sj_c > best_sj + 1e-4:
                    best_sj = sj_c
                    best_p = C_all[base + li]
            if best_p is not None:
                V[vi] = best_p
                moved += 1
        if moved == 0:
            break

    return V


# ---------------------------------------------------------------------------
# High-Level Embed + Relax Driver
# ---------------------------------------------------------------------------

@dataclass
class EmbeddedBridge:
    V: np.ndarray
    faces: list[list[int]]
    fixed_mask: np.ndarray
    patch: PatchMesh
    method: str
    metrics: dict[str, Any] = field(default_factory=dict)


def align_annulus_loops(
    outer_pts: np.ndarray,
    inner_pts: np.ndarray,
    patch_outer_uv: np.ndarray,
    patch_inner_uv: np.ndarray,
) -> tuple[np.ndarray, int, bool]:
    """Circularly roll (and optionally reverse) ``inner_pts`` to match ``outer_pts`` with minimal twist.

    Uses true cumulative 3D arc-length along both loops so non-uniform decimated boundaries
    align cleanly without tangential shear!
    """
    n_out = len(outer_pts)
    n_in = len(inner_pts)

    def _cum_s(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p_cl = np.vstack([pts, pts[0:1]])
        sl = np.linalg.norm(np.diff(p_cl, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(sl)])
        tot = max(float(cum[-1]), 1e-12)
        return cum / tot, p_cl

    s_out, p_out_cl = _cum_s(outer_pts)
    # Sample outer loop uniformly in arc length at 256 points for fast alignment
    best_err = 1e18
    best_pts = inner_pts
    best_shift = 0
    best_rev = False
    for rev in (False, True):
        cand_base = inner_pts[::-1] if rev else inner_pts
        for s in range(n_in):
            rolled = np.roll(cand_base, -s, axis=0)
            s_in, _ = _cum_s(rolled)
            # Match each inner vertex at its arc-length fraction s_in[:-1] to outer loop at same fraction
            targ = np.column_stack([np.interp(s_in[:-1], s_out, p_out_cl[:, d]) for d in range(3)])
            err = float(np.sum((rolled - targ) ** 2))
            if err < best_err:
                best_err = err
                best_pts = rolled
                best_shift = s
                best_rev = rev
    return best_pts.copy(), best_shift, best_rev


def _init_annulus_from_uv(
    patch: PatchMesh,
    outer_ids: list[int],
    outer_pts: np.ndarray,
    inner_ids: list[int],
    inner_pts: np.ndarray,
) -> np.ndarray:
    """Bijective harmonic-radial + polar-UV initialization for annulus / circle-in-grid patches.

    Solves the discrete harmonic radial coordinate phi in [0, 1] on the patch graph
    (phi=1 on outer loop, phi=0 on inner loop -> strict discrete maximum principle, even ring spacing,
    zero concave-hole pull-in!), and interpolates outer_pts(theta) and inner_pts(theta) at each
    vertex's exact 2D angular coordinate theta = atan2(uv_y, uv_x).
    """
    n_v = len(patch.uv)
    uv = patch.uv

    # 1. Solve discrete harmonic scalar phi in [0, 1] on patch graph
    fixed = np.zeros(n_v, dtype=bool)
    phi = np.zeros(n_v, dtype=np.float64)
    fixed[outer_ids] = True
    fixed[inner_ids] = True
    phi[outer_ids] = 1.0
    phi[inner_ids] = 0.0
    free = np.where(~fixed)[0]
    if len(free) > 0:
        nbrs: list[set[int]] = [set() for _ in range(n_v)]
        for f in patch.faces:
            m = len(f)
            for i in range(m):
                u, v = f[i], f[(i + 1) % m]
                nbrs[u].add(v); nbrs[v].add(u)
        fmap = np.full(n_v, -1, dtype=np.int64)
        fmap[free] = np.arange(len(free), dtype=np.int64)
        rows, cols, vals = [], [], []
        rhs = np.zeros(len(free), dtype=np.float64)
        for fi, v in enumerate(free):
            nb = nbrs[v]
            rows.append(fi); cols.append(fi); vals.append(float(max(len(nb), 1)))
            for u in nb:
                if fixed[u]:
                    rhs[fi] += phi[u]
                else:
                    rows.append(fi); cols.append(int(fmap[u])); vals.append(-1.0)
        A = sp.csc_matrix((vals, (rows, cols)), shape=(len(free), len(free)))
        phi[free] = np.clip(spla.spsolve(A, rhs), 0.0, 1.0)

    # 2. Interpolate 3D outer and inner boundary loops by exact angular phase from patch.uv
    def _build_ang_table(ids: list[int], pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ang = np.arctan2(uv[ids, 1], uv[ids, 0]) % (2.0 * math.pi)
        order = np.argsort(ang)
        ang_s = np.concatenate([[ang[order[-1]] - 2.0 * math.pi], ang[order], [ang[order[0]] + 2.0 * math.pi]])
        pts_s = np.vstack([pts[order[-1] : order[-1] + 1], pts[order], pts[order[0] : order[0] + 1]])
        return ang_s, pts_s

    ao, po = _build_ang_table(outer_ids, outer_pts)
    ai, pi = _build_ang_table(inner_ids, inner_pts)

    ang_all = np.arctan2(uv[:, 1], uv[:, 0]) % (2.0 * math.pi)
    p_out_at = np.column_stack([np.interp(ang_all, ao, po[:, d]) for d in range(3)])
    p_in_at = np.column_stack([np.interp(ang_all, ai, pi[:, d]) for d in range(3)])
    V = (1.0 - phi[:, None]) * p_in_at + phi[:, None] * p_out_at

    # Pin exact boundary positions
    for vid, p in zip(outer_ids, outer_pts):
        V[vid] = p
    for vid, p in zip(inner_ids, inner_pts):
        V[vid] = p
    return V


def embed_and_relax_patch(
    patch: PatchMesh,
    boundary_pts_3d: list[np.ndarray],
    surf_V: np.ndarray,
    surf_F: np.ndarray,
    *,
    gap_V: np.ndarray | None = None,
    gap_F: np.ndarray | None = None,
    n_iters: int = 24,
    step: float = 0.50,
    auto_align_annulus: bool = True,
) -> EmbeddedBridge:
    """Map a 2D ``PatchMesh`` onto reference surface S with fixed boundary points, then relax."""
    n_v = len(patch.uv)
    projector = SurfaceProjector(surf_V, surf_F)
    fixed_map: dict[int, np.ndarray] = {}
    ann_outer_ids: list[int] | None = None
    ann_outer_pts: np.ndarray | None = None
    ann_inner_ids: list[int] | None = None
    ann_inner_pts: np.ndarray | None = None

    if patch.topology_kind == "disc":
        assert len(boundary_pts_3d) == len(patch.side_chains)
        for ch, pts in zip(patch.side_chains, boundary_pts_3d):
            assert len(pts) == len(ch), f"Boundary len mismatch: {len(pts)} != {len(ch)}"
            for vid, p in zip(ch, pts):
                fixed_map[vid] = np.asarray(p, dtype=np.float64)
        bnd_order = [v for ch in patch.side_chains for v in ch[:-1]]
    elif patch.topology_kind == "annulus":
        assert len(boundary_pts_3d) == 2
        out_pts = np.asarray(boundary_pts_3d[0], dtype=np.float64)
        in_pts = np.asarray(boundary_pts_3d[1], dtype=np.float64)
        out_ids, in_ids = patch.side_chains[0], patch.side_chains[1]
        assert len(out_pts) == len(out_ids) and len(in_pts) == len(in_ids)
        if auto_align_annulus:
            in_pts, _, _ = align_annulus_loops(out_pts, in_pts, patch.uv[out_ids], patch.uv[in_ids])
        for vid, p in zip(out_ids, out_pts):
            fixed_map[vid] = p
        for vid, p in zip(in_ids, in_pts):
            fixed_map[vid] = p
        bnd_order = list(out_ids) + list(in_ids)
        ann_outer_ids, ann_outer_pts = list(out_ids), out_pts
        ann_inner_ids, ann_inner_pts = list(in_ids), in_pts
    elif patch.topology_kind == "circle_in_grid":
        assert len(boundary_pts_3d) == 5
        for s in range(4):
            ch = patch.side_chains[s]
            pts = np.asarray(boundary_pts_3d[s], dtype=np.float64)
            assert len(pts) == len(ch)
            for vid, p in zip(ch, pts):
                fixed_map[vid] = p
        out_ids = [v for ch in patch.side_chains[:4] for v in ch[:-1]]
        out_pts = np.array([fixed_map[v] for v in out_ids], dtype=np.float64)
        in_ids = patch.side_chains[4]
        in_pts = np.asarray(boundary_pts_3d[4], dtype=np.float64)
        assert len(in_pts) == len(in_ids)
        if auto_align_annulus:
            in_pts, _, _ = align_annulus_loops(out_pts, in_pts, patch.uv[out_ids], patch.uv[in_ids])
        for vid, p in zip(in_ids, in_pts):
            fixed_map[vid] = p
        bnd_order = out_ids + list(in_ids)
        ann_outer_ids, ann_outer_pts = out_ids, out_pts
        ann_inner_ids, ann_inner_pts = list(in_ids), in_pts
    else:
        raise ValueError(f"Unknown topology_kind: {patch.topology_kind}")

    fixed_idx = np.array(sorted(fixed_map.keys()), dtype=np.int64)
    fixed_pts = np.array([fixed_map[i] for i in fixed_idx], dtype=np.float64)
    fixed_mask = np.zeros(n_v, dtype=bool)
    fixed_mask[fixed_idx] = True

    # Initialize interior 3D vertices:
    # - circle_in_grid: harmonic-radial + polar-UV interpolation (zero concave-hole pull-in!)
    # - annulus & disc: 3D graph-harmonic interpolation (handles curved 3D non-uniform rims with zero phase drift!)
    # - disc with gap_V, gap_F: Floater MVC harmonic parameterization + inverse lift
    if patch.topology_kind == "circle_in_grid":
        assert ann_outer_ids is not None and ann_outer_pts is not None
        assert ann_inner_ids is not None and ann_inner_pts is not None
        V_init = _init_annulus_from_uv(patch, ann_outer_ids, ann_outer_pts, ann_inner_ids, ann_inner_pts)
        method = "polar_uv_harmonic"
    else:
        V_init = solve_3d_harmonic_init(n_v, patch.faces, fixed_idx, fixed_pts)
        method = "3d_harmonic"

    if patch.topology_kind == "disc" and gap_V is not None and gap_F is not None and len(gap_F) > 0:
        g_loop = _extract_ordered_boundary_loop(gap_F)
        if len(g_loop) >= 3:
            pat_bnd_3d = np.array([fixed_map[v] for v in bnd_order], dtype=np.float64)
            pat_bnd_uv = patch.uv[bnd_order]
            g_bnd_uv = _map_boundary_to_pattern_uv(gap_V[g_loop], pat_bnd_3d, pat_bnd_uv)
            gap_uv = compute_mvc_parameterization(gap_V, gap_F, g_loop, g_bnd_uv)
            if gap_uv is not None:
                free_idx = np.where(~fixed_mask)[0]
                if len(free_idx) > 0:
                    lifted, ok = inverse_lift_uv_to_3d(patch.uv[free_idx], gap_uv, gap_V, gap_F)
                    if np.mean(ok) >= 0.85:
                        V_init[free_idx[ok]] = lifted[ok]
                        method = "mvc_harmonic"

    # Orient faces consistently with reference surface S *BEFORE* running guarded relaxation!
    # (Otherwise negative-dot faces look flipped to the SJ barrier and get scrambled during untangling.)
    faces_work = [list(f) for f in patch.faces]
    cents0 = np.array([V_init[f].mean(axis=0) for f in faces_work], dtype=np.float64)
    _, ref_fn0, _ = projector.project(cents0)
    dots0 = []
    for fi, f in enumerate(faces_work):
        if len(f) == 4:
            nf = np.cross(V_init[f[2]] - V_init[f[0]], V_init[f[3]] - V_init[f[1]])
        else:
            nf = np.cross(V_init[f[1]] - V_init[f[0]], V_init[f[2]] - V_init[f[0]])
        dots0.append(float(np.dot(nf, ref_fn0[fi])))
    if np.mean(np.asarray(dots0) < 0.0) > 0.5:
        faces_work = [list(reversed(f)) for f in faces_work]

    # Guarded tangential Laplacian relaxation with exact reprojection onto S
    V_opt = relax_patch_on_surface(
        V_init, faces_work, fixed_mask, projector, n_iters=n_iters, step=step
    )
    faces_out = faces_work

    metrics = evaluate_embedded_patch(V_opt, faces_out, projector, fixed_mask)
    return EmbeddedBridge(
        V=V_opt,
        faces=faces_out,
        fixed_mask=fixed_mask,
        patch=patch,
        method=method,
        metrics=metrics,
    )
