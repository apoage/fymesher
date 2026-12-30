"""FYM-TQ5 Design B: one-step Catmull-Clark subdivision proxy in pure numpy.

Supports arbitrary polygon meshes (triangles, quads, n-gons; closed or open boundaries).
Measures:
  - `subd_mean_dev`    (lower is better): mean distance from sampled subdivided surface to reference / ref.diag
  - `subd_p95_dev`     (lower is better): 95th-percentile deviation / ref.diag
  - `subd_pinch_count` (lower is better): count of pole-incident child quads whose area shrinks by more than
    `PINCH_AREA_FACTOR` (default 0.50: child_area < 0.50 * (parent_area / parent_arity))
  - `subd_pinch_share` (lower is better): pinch_count / max(pole_incident_child_faces, 1)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from .mesh_io import PolyMeshData, make_poly_mesh

PINCH_AREA_FACTOR: float = 0.50

SUBD_PROXY_DIRECTIONS: dict[str, str] = {
    "B_subd_mean_dev": "lower",
    "B_subd_p95_dev": "lower",
    "B_subd_pinch_count": "lower",
    "B_subd_pinch_share": "lower",
}


@dataclass
class SubdStepMeta:
    """Lineage metadata from one Catmull-Clark subdivision step."""

    n_orig_verts: int
    n_orig_faces: int
    n_orig_edges: int
    parent_face: np.ndarray        # (F_sub,) int64 -> original face index
    parent_arity: np.ndarray       # (F_sub,) int64 -> original face vertex count k
    parent_area: np.ndarray        # (F_sub,) float64 -> original face area
    corner_orig_vert: np.ndarray   # (F_sub,) int64 -> original corner vertex index
    orig_vert_is_pole: np.ndarray  # (n_orig_verts,) bool -> interior & valence != 4


def _quad_newell_areas(V: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Vectorized Newell area for (M, 4) quad array (bit-identical to PolyMeshData.face_areas)."""
    if len(Q) == 0:
        return np.zeros(0, dtype=np.float64)
    p0 = V[Q[:, 0]]
    p1 = V[Q[:, 1]]
    p2 = V[Q[:, 2]]
    p3 = V[Q[:, 3]]
    c = 0.25 * (p0 + p1 + p2 + p3)
    r0, r1, r2, r3 = p0 - c, p1 - c, p2 - c, p3 - c
    avec = 0.5 * (
        np.cross(r0, r1) + np.cross(r1, r2) + np.cross(r2, r3) + np.cross(r3, r0)
    )
    return np.linalg.norm(avec, axis=1)


def _quads_to_tris(V: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Vectorized shorter-diagonal quad triangulation into (2*M, 3) int64."""
    if len(Q) == 0:
        return np.zeros((0, 3), dtype=np.int64)
    d02 = np.sum((V[Q[:, 0]] - V[Q[:, 2]]) ** 2, axis=1)
    d13 = np.sum((V[Q[:, 1]] - V[Q[:, 3]]) ** 2, axis=1)
    use02 = d02 <= d13
    t1 = np.where(use02[:, None], Q[:, [0, 1, 2]], Q[:, [0, 1, 3]])
    t2 = np.where(use02[:, None], Q[:, [0, 2, 3]], Q[:, [1, 2, 3]])
    return np.vstack([t1, t2]).astype(np.int64, copy=False)


def catmull_clark_step_arrays(mesh: PolyMeshData) -> tuple[np.ndarray, np.ndarray, np.ndarray, SubdStepMeta]:
    """Fast vectorized Catmull-Clark step returning (V_all, Q_arr, quad_areas, meta) without full topology tables."""
    V = mesh.V
    faces = mesh.faces
    n_v = len(V)
    n_f = len(faces)
    if n_v == 0 or n_f == 0:
        empty_meta = SubdStepMeta(
            n_orig_verts=0,
            n_orig_faces=0,
            n_orig_edges=0,
            parent_face=np.zeros(0, dtype=np.int64),
            parent_arity=np.zeros(0, dtype=np.int64),
            parent_area=np.zeros(0, dtype=np.float64),
            corner_orig_vert=np.zeros(0, dtype=np.int64),
            orig_vert_is_pole=np.zeros(0, dtype=bool),
        )
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0, 4), dtype=np.int64),
            np.zeros(0, dtype=np.float64),
            empty_meta,
        )

    # 1. Face points: F_f = mean of face vertices (fast path for quads/tris)
    arities = np.fromiter((len(f) for f in faces), dtype=np.int64, count=n_f)
    F_pts = np.empty((n_f, 3), dtype=np.float64)
    if np.all(arities == 4):
        F_arr = np.asarray(faces, dtype=np.int64)
        F_pts[:] = V[F_arr].mean(axis=1)
    elif np.all(arities == 3):
        F_arr = np.asarray(faces, dtype=np.int64)
        F_pts[:] = V[F_arr].mean(axis=1)
    else:
        for fi, f in enumerate(faces):
            F_pts[fi] = V[f].mean(axis=0)

    # 2. Edge points: E_e = (V_a + V_b + F_f0 + F_f1) / 4 for interior manifold edges, else (V_a + V_b) / 2
    edge_keys = list(mesh.edge_faces.keys())
    n_e = len(edge_keys)
    edge_to_idx: dict[tuple[int, int], int] = {ek: ei for ei, ek in enumerate(edge_keys)}
    e_arr = np.asarray(edge_keys, dtype=np.int64) if n_e else np.zeros((0, 2), dtype=np.int64)
    Va = V[e_arr[:, 0]]
    Vb = V[e_arr[:, 1]]
    E_mid = 0.5 * (Va + Vb)
    E_pts = E_mid.copy()
    int_e_idx: list[int] = []
    int_f0: list[int] = []
    int_f1: list[int] = []
    bnd_nbrs: dict[int, list[int]] = {}
    for ei, ek in enumerate(edge_keys):
        flist = mesh.edge_faces[ek]
        if len(flist) == 2:
            int_e_idx.append(ei)
            int_f0.append(flist[0])
            int_f1.append(flist[1])
        elif len(flist) == 1:
            a, b = ek
            bnd_nbrs.setdefault(a, []).append(b)
            bnd_nbrs.setdefault(b, []).append(a)
    if int_e_idx:
        ie = np.asarray(int_e_idx, dtype=np.int64)
        E_pts[ie] = 0.25 * (Va[ie] + Vb[ie] + F_pts[int_f0] + F_pts[int_f1])

    # 3. Updated original vertices V'
    F_sum = np.zeros((n_v, 3), dtype=np.float64)
    F_cnt = np.zeros(n_v, dtype=np.int64)
    for fi, f in enumerate(faces):
        fp = F_pts[fi]
        for vi in f:
            F_sum[vi] += fp
            F_cnt[vi] += 1

    R_sum = np.zeros((n_v, 3), dtype=np.float64)
    R_cnt = np.zeros(n_v, dtype=np.int64)
    if n_e:
        np.add.at(R_sum, e_arr[:, 0], E_mid)
        np.add.at(R_sum, e_arr[:, 1], E_mid)
        np.add.at(R_cnt, e_arr[:, 0], 1)
        np.add.at(R_cnt, e_arr[:, 1], 1)

    V_new = V.copy()
    is_bnd = np.zeros(n_v, dtype=bool)
    if mesh.bnd_verts:
        is_bnd[list(mesh.bnd_verts)] = True
    orig_is_pole = (~is_bnd) & (R_cnt != 4)

    int_ok = (~is_bnd) & (R_cnt >= 2) & (F_cnt >= 1)
    if np.any(int_ok):
        n_f64 = R_cnt[int_ok].astype(np.float64)[:, None]
        m_f64 = F_cnt[int_ok].astype(np.float64)[:, None]
        F_avg = F_sum[int_ok] / m_f64
        R_avg = R_sum[int_ok] / n_f64
        V_new[int_ok] = (F_avg + 2.0 * R_avg + (n_f64 - 3.0) * V[int_ok]) / n_f64

    for vi in mesh.bnd_verts:
        bn = bnd_nbrs.get(vi, [])
        if len(bn) == 2:
            V_new[vi] = 0.125 * V[bn[0]] + 0.75 * V[vi] + 0.125 * V[bn[1]]

    # 4. Assemble new vertices and all-quad child faces array
    V_all = np.vstack([V_new, F_pts, E_pts])
    f_off = n_v
    e_off = n_v + n_f

    n_sub = int(arities.sum())
    Q_arr = np.empty((n_sub, 4), dtype=np.int64)
    parent_face = np.empty(n_sub, dtype=np.int64)
    parent_arity = np.empty(n_sub, dtype=np.int64)
    parent_area = np.empty(n_sub, dtype=np.float64)
    corner_orig_vert = np.empty(n_sub, dtype=np.int64)

    out_i = 0
    face_areas = mesh.face_areas
    for fi, f in enumerate(faces):
        k = len(f)
        fp_id = f_off + fi
        p_area = float(face_areas[fi])
        for i in range(k):
            v_cur = f[i]
            v_next = f[(i + 1) % k]
            v_prev = f[(i - 1) % k]
            e_next_key = (v_cur, v_next) if v_cur < v_next else (v_next, v_cur)
            e_prev_key = (v_prev, v_cur) if v_prev < v_cur else (v_cur, v_prev)
            Q_arr[out_i, 0] = v_cur
            Q_arr[out_i, 1] = e_off + edge_to_idx[e_next_key]
            Q_arr[out_i, 2] = fp_id
            Q_arr[out_i, 3] = e_off + edge_to_idx[e_prev_key]
            parent_face[out_i] = fi
            parent_arity[out_i] = k
            parent_area[out_i] = p_area
            corner_orig_vert[out_i] = v_cur
            out_i += 1

    quad_areas = _quad_newell_areas(V_all, Q_arr)
    meta = SubdStepMeta(
        n_orig_verts=n_v,
        n_orig_faces=n_f,
        n_orig_edges=n_e,
        parent_face=parent_face,
        parent_arity=parent_arity,
        parent_area=parent_area,
        corner_orig_vert=corner_orig_vert,
        orig_vert_is_pole=orig_is_pole,
    )
    return V_all, Q_arr, quad_areas, meta


def catmull_clark_step(mesh: PolyMeshData) -> tuple[PolyMeshData, SubdStepMeta]:
    """Perform one exact Catmull-Clark subdivision step on a polygon mesh (tris, quads, n-gons).

    Vertex layout of the returned all-quad mesh:
      [0 .. n_v - 1]                  : updated original vertices V'
      [n_v .. n_v + n_f - 1]          : face points F_f
      [n_v + n_f .. n_v + n_f + n_e-1]: edge points E_e
    """
    V_all, Q_arr, _areas, meta = catmull_clark_step_arrays(mesh)
    sub_mesh = make_poly_mesh(V_all, Q_arr.tolist(), weld=False)
    return sub_mesh, meta


def _sample_tri_surface(V: np.ndarray, T: np.ndarray, n_samples: int, seed: int = 42) -> np.ndarray:
    """Deterministic area-weighted surface point sampling in pure numpy."""
    if len(T) == 0 or len(V) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    v0 = V[T[:, 0]]
    v1 = V[T[:, 1]]
    v2 = V[T[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    tot = float(areas.sum())
    if tot <= 1e-18:
        return np.zeros((0, 3), dtype=np.float64)
    cdf = np.cumsum(areas) / tot
    cdf[-1] = 1.0
    rng = np.random.default_rng(seed)
    tri_idx = np.clip(np.searchsorted(cdf, rng.random(n_samples), side="right"), 0, len(T) - 1)
    r1 = np.sqrt(rng.random(n_samples))
    r2 = rng.random(n_samples)
    b0 = 1.0 - r1
    b1 = r1 * (1.0 - r2)
    b2 = r1 * r2
    return b0[:, None] * v0[tri_idx] + b1[:, None] * v1[tri_idx] + b2[:, None] * v2[tri_idx]


def _point_to_surface_distances(
    query_pts: np.ndarray,
    ref_V: np.ndarray,
    ref_T: np.ndarray,
    *,
    ref_sample_tree: cKDTree | None = None,
) -> np.ndarray:
    """Distance from query points to reference triangle mesh (exact via libigl if installed, else sampled KDTree)."""
    if len(query_pts) == 0 or len(ref_T) == 0:
        return np.zeros(0, dtype=np.float64)
    try:
        import igl  # type: ignore

        d2, _, _ = igl.point_mesh_squared_distance(
            np.ascontiguousarray(query_pts, dtype=np.float64),
            np.ascontiguousarray(ref_V, dtype=np.float64),
            np.ascontiguousarray(ref_T, dtype=np.int64),
        )
        return np.sqrt(np.maximum(d2, 0.0))
    except Exception:
        if ref_sample_tree is None:
            ref_pts = _sample_tri_surface(ref_V, ref_T, n_samples=max(30000, len(query_pts) * 4), seed=7)
            ref_sample_tree = cKDTree(ref_pts)
        dists, _ = ref_sample_tree.query(query_pts, k=1)
        return np.asarray(dists, dtype=np.float64)


@dataclass
class RefSurfaceCache:
    """Reusable reference surface arrays for fast batch subdivision deviation scoring."""

    V: np.ndarray
    T: np.ndarray
    diag: float
    sample_tree: cKDTree | None = None


def build_ref_surface_cache(ref_mesh: PolyMeshData) -> RefSurfaceCache:
    V, T = ref_mesh.to_tri_arrays()
    return RefSurfaceCache(V=np.ascontiguousarray(V, dtype=np.float64), T=np.ascontiguousarray(T, dtype=np.int64), diag=float(ref_mesh.diag))


def evaluate_subdivision_proxy(
    mesh: PolyMeshData,
    ref_mesh: PolyMeshData | None = None,
    *,
    ref_cache: RefSurfaceCache | None = None,
    pinch_factor: float = PINCH_AREA_FACTOR,
    n_samples: int = 8000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run one Catmull-Clark step and measure surface deviation from reference + pole pinch count.

    A pole-incident child quad is counted as pinched when:
      child_area < pinch_factor * (parent_area / parent_arity)
    where a child quad is pole-incident if its original corner vertex is an interior irregular vertex
    (valence != 4) OR its parent face is non-quad (which creates a valence-k face pole).
    """
    if len(mesh.faces) == 0 or len(mesh.V) == 0:
        return {
            "B_subd_mean_dev": float("nan"),
            "B_subd_p95_dev": float("nan"),
            "B_subd_pinch_count": 0,
            "B_subd_pinch_share": 0.0,
            "pinch_factor": float(pinch_factor),
            "pole_incident_child_faces": 0,
            "subd_verts": 0,
            "subd_quads": 0,
        }

    sub_V, sub_Q, sub_areas, meta = catmull_clark_step_arrays(mesh)

    # 1. Sampled deviation from reference surface (normalized by ref diag)
    sub_T = _quads_to_tris(sub_V, sub_Q)
    q_pts = _sample_tri_surface(sub_V, sub_T, n_samples=n_samples, seed=seed)

    if ref_cache is not None:
        rV, rT, rdiag, rtree = ref_cache.V, ref_cache.T, ref_cache.diag, ref_cache.sample_tree
    else:
        rm = ref_mesh if ref_mesh is not None else mesh
        rV, rT = rm.to_tri_arrays()
        rdiag = float(rm.diag)
        rtree = None

    dists = _point_to_surface_distances(q_pts, rV, rT, ref_sample_tree=rtree)
    inv_diag = 1.0 / max(rdiag, 1e-12)
    mean_dev = float(np.mean(dists) * inv_diag) if len(dists) else float("nan")
    p95_dev = float(np.percentile(dists, 95.0) * inv_diag) if len(dists) else float("nan")

    # 2. Pinch count at poles: child faces whose area shrinks below pinch_factor * (parent_area / parent_arity)
    expected_child_area = meta.parent_area / np.maximum(meta.parent_arity, 1)
    # Only compare non-degenerate parent faces
    nondeg = expected_child_area > 1e-15
    pole_inc = (meta.orig_vert_is_pole[meta.corner_orig_vert] | (meta.parent_arity != 4)) & nondeg
    n_pole_inc = int(np.sum(pole_inc))
    if n_pole_inc > 0:
        ratios = sub_areas[pole_inc] / expected_child_area[pole_inc]
        pinched = int(np.sum(ratios < pinch_factor))
        pinch_share = float(pinched / n_pole_inc)
    else:
        pinched = 0
        pinch_share = 0.0

    return {
        "B_subd_mean_dev": round(mean_dev, 6) if math.isfinite(mean_dev) else None,
        "B_subd_p95_dev": round(p95_dev, 6) if math.isfinite(p95_dev) else None,
        "B_subd_pinch_count": pinched,
        "B_subd_pinch_share": round(pinch_share, 6),
        "pinch_factor": float(pinch_factor),
        "pole_incident_child_faces": n_pole_inc,
        "subd_verts": len(sub_V),
        "subd_quads": len(sub_Q),
    }
