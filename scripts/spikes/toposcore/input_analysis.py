"""Cached input-surface analysis: curvature, LFS, creases, symmetry, tube stations, and K1 landmarks."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
import trimesh

from .mesh_io import PolyMeshData, load_poly_mesh, save_poly_obj


def _fibonacci_sphere(n: int) -> np.ndarray:
    """Deterministic unit vectors distributed uniformly on S^2."""
    golden = math.pi * (3.0 - math.sqrt(5.0))
    idx = np.arange(n, dtype=np.float64)
    y = 1.0 - 2.0 * (idx + 0.5) / n
    r = np.sqrt(np.maximum(0.0, 1.0 - y * y))
    theta = golden * idx
    return np.column_stack([r * np.cos(theta), y, r * np.sin(theta)])


def _cone_directions(n_rays: int = 8, half_angle_deg: float = 55.0) -> np.ndarray:
    cos_max = math.cos(math.radians(half_angle_deg))
    golden = math.pi * (3.0 - math.sqrt(5.0))
    dirs = np.zeros((n_rays, 3), dtype=np.float64)
    for i in range(n_rays):
        frac = (i + 0.5) / n_rays
        z = 1.0 - frac * (1.0 - cos_max)
        r = math.sqrt(max(0.0, 1.0 - z * z))
        theta = golden * i
        dirs[i] = [r * math.cos(theta), r * math.sin(theta), z]
    return dirs


def _crease_aware_corner_normals(
    V: np.ndarray,
    T: np.ndarray,
    FN: np.ndarray,
    FA: np.ndarray,
    split_deg: float = 35.0,
) -> np.ndarray:
    """Per-corner smooth normals splitting across edges sharper than split_deg (matches bench-score)."""
    n_t = len(T)
    if n_t == 0:
        return np.zeros((0, 3, 3), dtype=np.float64)
    cos_thr = math.cos(math.radians(split_deg))
    vert_tris: list[list[int]] = [[] for _ in range(len(V))]
    for ti in range(n_t):
        a, b, c = int(T[ti, 0]), int(T[ti, 1]), int(T[ti, 2])
        vert_tris[a].append(ti)
        vert_tris[b].append(ti)
        vert_tris[c].append(ti)

    cn = np.empty((n_t, 3, 3), dtype=np.float64)
    for ti in range(n_t):
        n0 = FN[ti]
        for k in range(3):
            vi = int(T[ti, k])
            inc = vert_tris[vi]
            if len(inc) == 1:
                cn[ti, k] = n0
                continue
            inc_arr = np.asarray(inc, dtype=np.int64)
            dots = FN[inc_arr] @ n0
            keep = inc_arr[dots >= cos_thr]
            if len(keep) == 0:
                cn[ti, k] = n0
            else:
                acc = (FN[keep] * FA[keep, None]).sum(axis=0)
                alen = float(np.linalg.norm(acc))
                cn[ti, k] = acc / alen if alen > 1e-15 else n0
    return cn


def _sample_surface_deterministic(
    V_norm: np.ndarray,
    T: np.ndarray,
    n_samples: int = 10000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample n_samples area-uniform points + crease-aware unit normals on (V_norm, T)."""
    n_t = len(T)
    if n_t == 0:
        z = np.zeros((0, 3), dtype=np.float64)
        return z, z, np.zeros(0, dtype=np.float64), z
    v0 = V_norm[T[:, 0]]
    v1 = V_norm[T[:, 1]]
    v2 = V_norm[T[:, 2]]
    cr = np.cross(v1 - v0, v2 - v0)
    dbl_a = np.linalg.norm(cr, axis=1)
    FA = 0.5 * dbl_a
    FN = np.where(dbl_a[:, None] > 1e-15, cr / np.maximum(dbl_a[:, None], 1e-15), 0.0)
    total_a = float(FA.sum())
    if total_a <= 1e-18:
        z = np.zeros((0, 3), dtype=np.float64)
        return z, z, FA, FN

    cn = _crease_aware_corner_normals(V_norm, T, FN, FA, split_deg=35.0)
    rng = np.random.default_rng(seed)
    cdf = np.cumsum(FA) / total_a
    cdf[-1] = 1.0
    u = rng.random(n_samples)
    tri_idx = np.searchsorted(cdf, u, side="right")
    tri_idx = np.clip(tri_idx, 0, n_t - 1)

    r1 = np.sqrt(rng.random(n_samples))
    r2 = rng.random(n_samples)
    b0 = 1.0 - r1
    b1 = r1 * (1.0 - r2)
    b2 = r1 * r2

    pts = (
        b0[:, None] * v0[tri_idx]
        + b1[:, None] * v1[tri_idx]
        + b2[:, None] * v2[tri_idx]
    )
    nrms = (
        b0[:, None] * cn[tri_idx, 0]
        + b1[:, None] * cn[tri_idx, 1]
        + b2[:, None] * cn[tri_idx, 2]
    )
    nl = np.linalg.norm(nrms, axis=1, keepdims=True)
    nrms = np.where(nl > 1e-15, nrms / np.maximum(nl, 1e-15), FN[tri_idx])
    return pts, nrms, FA, FN


def _estimate_principal_curvatures(
    pts: np.ndarray,
    nrms: np.ndarray,
    k_nbrs: int = 36,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, cKDTree]:
    """Batched vectorized tangent-plane quadric principal curvature on area-uniform samples.

    Returns (k1, k2, d1, d2, aniso_weight, kdtree) sorted by |k1| >= |k2| in normalized units.
    """
    n = len(pts)
    tree = cKDTree(pts)
    if n < 10:
        z = np.zeros(n, dtype=np.float64)
        e1 = np.tile(np.array([1.0, 0.0, 0.0]), (n, 1))
        e2 = np.tile(np.array([0.0, 1.0, 0.0]), (n, 1))
        return z, z, e1, e2, z, tree

    k = min(k_nbrs, n)
    dists, idx = tree.query(pts, k=k, workers=1)  # (N, k)

    # Orthonormal tangent frame (e1, e2) at each sample
    helper = np.where(
        np.abs(nrms[:, 0:1]) < 0.85,
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
    )
    e1 = np.cross(helper, nrms)
    e1 /= np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-12)
    e2 = np.cross(nrms, e1)

    # Neighbor offsets in local tangent frame: (N, k, 3)
    dp = pts[idx] - pts[:, None, :]
    u = np.einsum("nkd,nd->nk", dp, e1)
    v = np.einsum("nkd,nd->nk", dp, e2)
    h = np.einsum("nkd,nd->nk", dp, nrms)

    # Spatial Gaussian + normal-alignment weights (4th power cleanly stops at sharp 90-deg creases)
    sigma = np.maximum(0.5 * dists[:, -1], 1e-4)[:, None]
    ndot = np.clip(np.einsum("nkd,nd->nk", nrms[idx], nrms), 0.0, 1.0)
    w = np.exp(-0.5 * (dists / sigma) ** 2) * (ndot ** 4)

    # Design matrix Phi: [1, u, v, 0.5*u^2, u*v, 0.5*v^2] -> shape (N, k, 6)
    ones = np.ones_like(u)
    Phi = np.stack([ones, u, v, 0.5 * u * u, u * v, 0.5 * v * v], axis=-1)
    Phi_w = Phi * w[:, :, None]
    A = np.einsum("nki,nkj->nij", Phi_w, Phi)
    A[:, np.arange(6), np.arange(6)] += 1e-7
    rhs = np.einsum("nki,nk->ni", Phi_w, h)

    # Batched solve (N, 6)
    theta = np.linalg.solve(A, rhs[:, :, None])[:, :, 0]
    # Outward normal: convex bowl bends down (h < 0 -> a, c < 0), so shape operator S = -[[a, b], [b, c]]
    s11 = -theta[:, 3]
    s12 = -theta[:, 4]
    s22 = -theta[:, 5]

    # Exact closed-form 2x2 symmetric eigendecomposition
    tr = s11 + s22
    diff = s11 - s22
    disc = np.sqrt(diff * diff + 4.0 * s12 * s12)
    lam_a = 0.5 * (tr + disc)
    lam_b = 0.5 * (tr - disc)
    ang_a = 0.5 * np.arctan2(2.0 * s12, diff)

    # Sort by |kappa_1| >= |kappa_2|
    swap = np.abs(lam_b) > np.abs(lam_a)
    k1 = np.where(swap, lam_b, lam_a)
    k2 = np.where(swap, lam_a, lam_b)
    ang1 = np.where(swap, ang_a + 0.5 * math.pi, ang_a)

    # Clamp pathological curvature outliers from tiny sliver features
    k1 = np.clip(k1, -150.0, 150.0)
    k2 = np.clip(k2, -150.0, 150.0)

    c1 = np.cos(ang1)[:, None]
    s1 = np.sin(ang1)[:, None]
    d1 = c1 * e1 + s1 * e2
    d2 = -s1 * e1 + c1 * e2

    dk = np.abs(k1 - k2)
    aniso = (dk / (np.abs(k1) + np.abs(k2) + 0.5)) * (dk / (dk + 1.5))
    return k1, k2, d1, d2, aniso, tree


def _compute_sdf_on_samples(
    V_norm: np.ndarray,
    T: np.ndarray,
    FN: np.ndarray,
    pts: np.ndarray,
    nrms: np.ndarray,
    n_rays: int = 8,
) -> np.ndarray:
    """Inward cone Shape Diameter Function (Shapira 2008) on surface samples via Embree raycast."""
    n = len(pts)
    if n == 0 or len(T) == 0:
        return np.full(n, np.nan, dtype=np.float64)
    tm = trimesh.Trimesh(vertices=V_norm, faces=T, process=False)
    cone = _cone_directions(n_rays=n_rays, half_angle_deg=55.0)
    z_ax = -nrms
    helper = np.where(
        np.abs(z_ax[:, 0:1]) < 0.85,
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
    )
    x_ax = np.cross(helper, z_ax)
    x_ax /= np.maximum(np.linalg.norm(x_ax, axis=1, keepdims=True), 1e-12)
    y_ax = np.cross(z_ax, x_ax)

    origins = np.repeat(pts + 8e-4 * z_ax, n_rays, axis=0)
    dirs = (
        cone[None, :, 0:1] * x_ax[:, None, :]
        + cone[None, :, 1:2] * y_ax[:, None, :]
        + cone[None, :, 2:3] * z_ax[:, None, :]
    ).reshape(-1, 3)

    locs, idx_ray, idx_tri = tm.ray.intersects_location(
        ray_origins=origins,
        ray_directions=dirs,
        multiple_hits=False,
    )
    dists = np.full(n * n_rays, np.nan, dtype=np.float64)
    if len(idx_ray) > 0:
        hd = np.linalg.norm(locs - origins[idx_ray], axis=1)
        dot_n = np.einsum("ij,ij->i", dirs[idx_ray], FN[idx_tri])
        ok = (hd > 1e-3) & (hd < 1.5) & (dot_n > -0.15)
        dists[idx_ray[ok]] = hd[ok]
    d2d = dists.reshape(n, n_rays)
    valid = np.sum(np.isfinite(d2d), axis=1) > 0
    sdf = np.full(n, np.nan, dtype=np.float64)
    if np.any(valid):
        sdf[valid] = np.nanmedian(d2d[valid], axis=1)
    return sdf


def _compute_lfs(
    k1: np.ndarray,
    k2: np.ndarray,
    sdf: np.ndarray,
    tree: cKDTree,
    pts: np.ndarray,
) -> np.ndarray:
    """Smoothed Local Feature Size (min of curvature radius and half-thickness, clamped to [0.015, 0.50])."""
    n = len(pts)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    r_curv = 1.0 / np.maximum(np.maximum(np.abs(k1), np.abs(k2)), 1.0)
    r_thick = np.where(np.isfinite(sdf), 0.5 * sdf, 1.0)
    lfs_raw = np.clip(np.minimum(r_curv, r_thick), 0.015, 0.50)
    k = min(16, n)
    dists, idx = tree.query(pts, k=k, workers=1)
    sig = np.maximum(0.5 * dists[:, -1], 1e-4)[:, None]
    w = np.exp(-0.5 * (dists / sig) ** 2)
    w_sum = np.maximum(w.sum(axis=1), 1e-12)
    return (w * lfs_raw[idx]).sum(axis=1) / w_sum


def _extract_feature_edges_dihedral(
    V_norm: np.ndarray,
    T: np.ndarray,
    FN: np.ndarray,
    angle_deg: float = 35.0,
    min_chain_len: float = 0.02,
) -> tuple[list[tuple[int, int]], set[tuple[int, int]]]:
    """Pure-Python dihedral + boundary feature edge detection with short interior spur pruning."""
    edge_tris: dict[tuple[int, int], list[int]] = {}
    for ti in range(len(T)):
        a, b, c = int(T[ti, 0]), int(T[ti, 1]), int(T[ti, 2])
        for u, v in ((a, b), (b, c), (c, a)):
            ek = (u, v) if u < v else (v, u)
            edge_tris.setdefault(ek, []).append(ti)

    cos_thr = math.cos(math.radians(angle_deg))
    bnd_set: set[tuple[int, int]] = set()
    raw_feat: set[tuple[int, int]] = set()
    for ek, fl in edge_tris.items():
        if len(fl) == 1:
            bnd_set.add(ek)
            raw_feat.add(ek)
        elif len(fl) == 2:
            if float(np.dot(FN[fl[0]], FN[fl[1]])) < cos_thr:
                raw_feat.add(ek)
        else:
            raw_feat.add(ek)

    if not raw_feat:
        return [], bnd_set

    # Filter tiny isolated interior crease spurs (< min_chain_len); keep all boundary components
    adj: dict[int, list[tuple[int, tuple[int, int]]]] = {}
    for u, v in raw_feat:
        adj.setdefault(u, []).append((v, (u, v)))
        adj.setdefault(v, []).append((u, (u, v)))

    seen_e: set[tuple[int, int]] = set()
    kept: list[tuple[int, int]] = []
    for ek in sorted(raw_feat):
        if ek in seen_e:
            continue
        q = deque([ek])
        seen_e.add(ek)
        comp: list[tuple[int, int]] = []
        has_bnd = False
        tot_len = 0.0
        while q:
            cur = q.popleft()
            comp.append(cur)
            if cur in bnd_set:
                has_bnd = True
            tot_len += float(np.linalg.norm(V_norm[cur[1]] - V_norm[cur[0]]))
            for end_v in cur:
                for _, neb in adj.get(end_v, []):
                    if neb not in seen_e:
                        seen_e.add(neb)
                        q.append(neb)
        if has_bnd or tot_len >= min_chain_len:
            kept.extend(comp)
    return kept, bnd_set


def _extract_feature_edges_fymesher(
    V_norm: np.ndarray,
    T: np.ndarray,
    fymesher_bin: str | Path,
    angle_deg: float = 35.0,
) -> list[tuple[int, int]] | None:
    """Run `fymesher features --mode voting --weld -1 --dump` on the exact normalized mesh."""
    with tempfile.TemporaryDirectory(prefix="toposcore_feat_") as td:
        td_p = Path(td)
        in_obj = td_p / "in.obj"
        dump_json = td_p / "edges.json"
        save_poly_obj(in_obj, V_norm, T)
        cmd = [
            str(fymesher_bin),
            "features",
            str(in_obj),
            "--mode",
            "voting",
            "--angle",
            str(angle_deg),
            "--weld",
            "-1",
            "--dump",
            str(dump_json),
        ]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            return None
        if r.returncode != 0 or not dump_json.exists():
            return None
        data = json.loads(dump_json.read_text(encoding="utf-8"))
        edges = data.get("edges", [])
        n_v = len(V_norm)
        out: list[tuple[int, int]] = []
        for e in edges:
            a, b = int(e[0]), int(e[1])
            if 0 <= a < n_v and 0 <= b < n_v and a != b:
                out.append((a, b) if a < b else (b, a))
        return out


def _build_feature_representation(
    V_norm: np.ndarray,
    feat_edges: list[tuple[int, int]],
    sample_step: float = 0.005,
) -> dict[str, Any]:
    """Subdivide feature edges into weighted points + tangents and detect true feature corners."""
    if not feat_edges:
        return {
            "total_len": 0.0,
            "pts": np.zeros((0, 3), dtype=np.float64),
            "tangents": np.zeros((0, 3), dtype=np.float64),
            "weights": np.zeros(0, dtype=np.float64),
            "corners": np.zeros((0, 3), dtype=np.float64),
            "tree": None,
        }

    # Build feature vertex adjacency to detect true corners (deg >= 3 with distinct dirs OR sharp >= 60 deg turn)
    fadj: dict[int, list[int]] = {}
    pts_list: list[np.ndarray] = []
    tan_list: list[np.ndarray] = []
    w_list: list[float] = []
    tot_len = 0.0

    for a, b in feat_edges:
        pa, pb = V_norm[a], V_norm[b]
        vec = pb - pa
        elen = float(np.linalg.norm(vec))
        if elen < 1e-12:
            continue
        fadj.setdefault(a, []).append(b)
        fadj.setdefault(b, []).append(a)
        tot_len += elen
        t = vec / elen
        n_sub = max(1, int(math.ceil(elen / sample_step)))
        dl = elen / n_sub
        for s in range(n_sub):
            frac = (s + 0.5) / n_sub
            pts_list.append(pa + frac * vec)
            tan_list.append(t)
            w_list.append(dl)

    corner_pts: list[np.ndarray] = []
    cos_30 = math.cos(math.radians(30.0))
    cos_60 = math.cos(math.radians(60.0))
    for vi, nbrs in fadj.items():
        if len(nbrs) < 2:
            continue
        dirs = []
        for nb in nbrs:
            dv = V_norm[nb] - V_norm[vi]
            dl = float(np.linalg.norm(dv))
            if dl > 1e-12:
                dirs.append(dv / dl)
        if len(dirs) >= 3:
            # Count distinct directional clusters (separated by >= 30 deg)
            distinct: list[np.ndarray] = []
            for dvec in dirs:
                if all(abs(float(np.dot(dvec, ex))) < cos_30 for ex in distinct):
                    distinct.append(dvec)
            if len(distinct) >= 3:
                corner_pts.append(V_norm[vi])
        elif len(dirs) == 2:
            # Straight chain has dirs[0] . dirs[1] == -1; turning >= 60 deg means dot > -cos(60) = -0.5
            if float(np.dot(dirs[0], dirs[1])) > -cos_60:
                corner_pts.append(V_norm[vi])

    pts_arr = np.asarray(pts_list, dtype=np.float64) if pts_list else np.zeros((0, 3), dtype=np.float64)
    tan_arr = np.asarray(tan_list, dtype=np.float64) if tan_list else np.zeros((0, 3), dtype=np.float64)
    w_arr = np.asarray(w_list, dtype=np.float64) if w_list else np.zeros(0, dtype=np.float64)
    cor_arr = np.asarray(corner_pts, dtype=np.float64) if corner_pts else np.zeros((0, 3), dtype=np.float64)
    ftree = cKDTree(pts_arr) if len(pts_arr) else None
    return {
        "total_len": tot_len,
        "pts": pts_arr,
        "tangents": tan_arr,
        "weights": w_arr,
        "corners": cor_arr,
        "tree": ftree,
    }


def _detect_symmetry_plane_samples(
    pts: np.ndarray,
    V_norm: np.ndarray,
    T: np.ndarray,
) -> dict[str, Any]:
    """24-start trimmed (75%) reflection-ICP using exact point-to-surface distance on S_in."""
    if len(pts) < 20 or len(T) == 0:
        return {
            "normal": np.array([1.0, 0.0, 0.0]),
            "offset": 0.0,
            "asym_med": 1.0,
            "asym_p80": 1.0,
            "is_symmetric": False,
        }

    import igl
    T_i64 = T.astype(np.int64, copy=False)

    mean_p = pts.mean(axis=0)
    _, _, vh = np.linalg.svd(pts - mean_p[None, :], full_matrices=False)
    cand_dirs: list[np.ndarray] = [
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        vh[0],
        vh[1],
        vh[2],
    ]
    for d in _fibonacci_sphere(36):
        if d[0] > 1e-6 or (abs(d[0]) <= 1e-6 and d[1] > 1e-6) or (abs(d[0]) <= 1e-6 and abs(d[1]) <= 1e-6 and d[2] > 0):
            cand_dirs.append(d)

    # Deduplicate candidate normals within 6 deg
    uniq_dirs: list[np.ndarray] = []
    for d in cand_dirs:
        dn = d / max(float(np.linalg.norm(d)), 1e-12)
        if all(abs(float(np.dot(dn, ex))) < 0.9945 for ex in uniq_dirs):
            uniq_dirs.append(dn)

    # Deterministic strided subsets for fast exact point-to-surface screening & refinement
    step_c = max(1, len(pts) // 1000)
    P_c = np.ascontiguousarray(pts[::step_c], dtype=np.float64)
    step_r = max(1, len(pts) // 3000)
    P_r = np.ascontiguousarray(pts[::step_r], dtype=np.float64)

    def _eval_trimmed(P_q: np.ndarray, n_u: np.ndarray, d_off: float) -> tuple[float, np.ndarray, np.ndarray]:
        signed = P_q @ n_u - d_off
        P_ref = np.ascontiguousarray(P_q - 2.0 * signed[:, None] * n_u[None, :], dtype=np.float64)
        d2, _, closest = igl.point_mesh_squared_distance(P_ref, V_norm, T_i64)
        dists = np.sqrt(np.maximum(d2, 0.0))
        k_trim = max(10, int(0.75 * len(dists)))
        tmean = float(np.mean(np.partition(dists, k_trim - 1)[:k_trim]))
        return tmean, dists, closest

    scored: list[tuple[float, np.ndarray, float]] = []
    for n0 in uniq_dirs:
        d_med = float(np.median(P_c @ n0))
        d_mean = float(mean_p @ n0)
        s_med, _, _ = _eval_trimmed(P_c, n0, d_med)
        s_mean, _, _ = _eval_trimmed(P_c, n0, d_mean)
        if s_med <= s_mean:
            scored.append((s_med, n0, d_med))
        else:
            scored.append((s_mean, n0, d_mean))
    scored.sort(key=lambda x: x[0])

    # Refine top 4 candidates with monotonic trimmed reflection-ICP
    best_score = float("inf")
    best_n = scored[0][1].copy()
    best_d = float(scored[0][2])

    for _, n_init, d_init in scored[:4]:
        n_cur = n_init.copy()
        d_cur = float(d_init)
        cur_score, dists, q_match = _eval_trimmed(P_r, n_cur, d_cur)
        if cur_score < best_score:
            best_score, best_n, best_d = cur_score, n_cur.copy(), d_cur
        if cur_score < 1e-6:
            break
        for _ in range(12):
            thr = float(np.percentile(dists, 75.0)) + 1e-9
            diff = P_r - q_match
            dlen = np.linalg.norm(diff, axis=1)
            keep = (dists <= thr) & (dlen > 0.03)
            if int(np.sum(keep)) < 20:
                break
            # Exact least-squares normal: leading eigenvector of unit pair-difference outer products
            u_diff = diff[keep] / dlen[keep, None]
            M_cov = u_diff.T @ u_diff
            _, evecs = np.linalg.eigh(M_cov)
            n_new = evecs[:, 2]
            if float(np.dot(n_new, n_cur)) < 0.0:
                n_new = -n_new
            mids = 0.5 * (P_r[keep] + q_match[keep])
            d_new = float(np.median(mids @ n_new))
            new_score, new_dists, new_q = _eval_trimmed(P_r, n_new, d_new)
            if new_score < cur_score - 1e-7:
                n_cur, d_cur, cur_score, dists, q_match = n_new, d_new, new_score, new_dists, new_q
                if cur_score < best_score:
                    best_score, best_n, best_d = cur_score, n_cur.copy(), d_cur
            else:
                break

    # Canonical sign for determinism
    if best_n[0] < -1e-6 or (abs(best_n[0]) <= 1e-6 and best_n[1] < -1e-6) or (
        abs(best_n[0]) <= 1e-6 and abs(best_n[1]) <= 1e-6 and best_n[2] < 0
    ):
        best_n = -best_n
        best_d = -best_d

    _, dists_all, _ = _eval_trimmed(P_r, best_n, best_d)
    asym_med = float(np.median(dists_all))
    asym_p80 = float(np.percentile(dists_all, 80.0))
    return {
        "normal": best_n,
        "offset": best_d,
        "asym_med": round(asym_med, 6),
        "asym_p80": round(asym_p80, 6),
        "is_symmetric": bool(asym_med <= 0.015 and asym_p80 <= 0.035),
    }


def _slice_local_plane_loops(
    V_norm: np.ndarray,
    T: np.ndarray,
    tri_idx: np.ndarray,
    origin: np.ndarray,
    normal: np.ndarray,
) -> list[np.ndarray]:
    """Intersect local triangles with plane (origin, normal) and stitch closed contour polylines."""
    if len(tri_idx) == 0:
        return []
    sub_T = T[tri_idx]
    verts_t = V_norm[sub_T]  # (M, 3, 3)
    sd = np.einsum("mvd,d->mv", verts_t - origin[None, None, :], normal)
    # Triangles straddling the plane
    has_pos = np.any(sd > 0.0, axis=1)
    has_neg = np.any(sd < 0.0, axis=1)
    hit = np.where(has_pos & has_neg)[0]
    if len(hit) < 3:
        return []

    # Collect segments keyed by quantized endpoints for fast exact chaining
    segs: list[tuple[np.ndarray, np.ndarray]] = []
    for hi in hit:
        p = verts_t[hi]
        d = sd[hi]
        cross_pts: list[np.ndarray] = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            da, db = float(d[a]), float(d[b])
            if (da > 0.0 and db <= 0.0) or (db > 0.0 and da <= 0.0):
                t = da / (da - db)
                cross_pts.append(p[a] + t * (p[b] - p[a]))
        if len(cross_pts) == 2:
            if float(np.linalg.norm(cross_pts[1] - cross_pts[0])) > 1e-10:
                segs.append((cross_pts[0], cross_pts[1]))
    if len(segs) < 3:
        return []

    # Quantize segment endpoints to build adjacency graph and extract closed cycles
    scale = 1e-6
    pt_id: dict[tuple[int, int, int], int] = {}
    pt_coords: list[np.ndarray] = []
    adj: dict[int, list[int]] = {}

    def _gid(pt: np.ndarray) -> int:
        k = (int(round(pt[0] / scale)), int(round(pt[1] / scale)), int(round(pt[2] / scale)))
        if k not in pt_id:
            pt_id[k] = len(pt_coords)
            pt_coords.append(pt)
        return pt_id[k]

    for pa, pb in segs:
        ia, ib = _gid(pa), _gid(pb)
        if ia == ib:
            continue
        adj.setdefault(ia, []).append(ib)
        adj.setdefault(ib, []).append(ia)

    visited_e: set[tuple[int, int]] = set()
    closed_loops: list[np.ndarray] = []
    for u in sorted(adj.keys()):
        if len(adj[u]) != 2:
            continue
        for v in adj[u]:
            ek = (u, v) if u < v else (v, u)
            if ek in visited_e:
                continue
            cyc = [u, v]
            visited_e.add(ek)
            prev_node, cur_node = u, v
            is_closed = False
            while True:
                nbrs = adj.get(cur_node, [])
                if len(nbrs) != 2:
                    break
                nxt = nbrs[0] if nbrs[1] == prev_node else nbrs[1]
                ek_n = (cur_node, nxt) if cur_node < nxt else (nxt, cur_node)
                if nxt == u:
                    visited_e.add(ek_n)
                    is_closed = True
                    break
                if ek_n in visited_e:
                    break
                visited_e.add(ek_n)
                cyc.append(nxt)
                prev_node, cur_node = cur_node, nxt
            if is_closed and len(cyc) >= 4:
                closed_loops.append(np.asarray([pt_coords[i] for i in cyc], dtype=np.float64))
    return closed_loops


def _loop_winding_and_radius(
    loop_pts: np.ndarray,
    center: np.ndarray,
    axis: np.ndarray,
) -> tuple[float, float, float, np.ndarray]:
    """Compute winding around center in plane orthogonal to axis, plus (mean_r, max_r, centroid)."""
    helper = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(helper, axis)
    e1 /= max(float(np.linalg.norm(e1)), 1e-12)
    e2 = np.cross(axis, e1)

    rel = loop_pts - center[None, :]
    u = rel @ e1
    v = rel @ e2
    rads = np.sqrt(u * u + v * v)
    ang = np.arctan2(v, u)
    dang = np.diff(np.append(ang, ang[0]))
    dang = (dang + math.pi) % (2.0 * math.pi) - math.pi
    winding = abs(float(np.sum(dang))) / (2.0 * math.pi)
    return winding, float(np.mean(rads)), float(np.max(rads)), loop_pts.mean(axis=0)


def _detect_tube_stations(
    V_norm: np.ndarray,
    T: np.ndarray,
    pts: np.ndarray,
    nrms: np.ndarray,
    k1: np.ndarray,
    k2: np.ndarray,
    d2: np.ndarray,
    sdf: np.ndarray,
    max_stations: int = 24,
) -> list[dict[str, Any]]:
    """Detect and slice-verify tubular cross-section stations on the input surface."""
    if len(pts) == 0 or len(T) == 0:
        return []
    # Cylindrical signature: strong convex k1, small |k2/k1|, valid SDF consistent with 2/k1
    valid_sdf = np.isfinite(sdf) & (sdf >= 0.02) & (sdf <= 0.45)
    cyl_ratio = np.abs(k2) / np.maximum(np.abs(k1), 1e-6)
    rk_prod = 0.5 * np.where(valid_sdf, sdf, 0.0) * k1
    cand_mask = valid_sdf & (k1 >= 2.0) & (cyl_ratio <= 0.30) & (rk_prod >= 0.45) & (rk_prod <= 2.5)
    cand_idx = np.where(cand_mask)[0]
    if len(cand_idx) < 5:
        return []

    # Score candidates by cylindrical purity (prefer strong low-k2/k1, rk_prod near 1)
    scores = (1.0 - cyl_ratio[cand_idx]) * np.exp(-((rk_prod[cand_idx] - 1.0) / 0.8) ** 2)
    order = cand_idx[np.argsort(-scores)]

    # Triangle centroid KD-tree for fast localized slicing
    tri_cents = V_norm[T].mean(axis=1)
    tri_tree = cKDTree(tri_cents)

    stations: list[dict[str, Any]] = []
    # Also track rejected centers to avoid redundant slicing in the same non-tube region
    tried_centers: list[np.ndarray] = []

    for ci in order:
        if len(stations) >= max_stations:
            break
        r_est = 0.5 * float(sdf[ci])
        c_est = pts[ci] - r_est * nrms[ci]
        axis = d2[ci]
        alen = float(np.linalg.norm(axis))
        if alen < 1e-9:
            continue
        axis = axis / alen

        min_sp = max(1.2 * r_est, 0.045)
        if any(float(np.linalg.norm(c_est - s["center"])) < max(min_sp, 1.2 * s["radius"]) for s in stations):
            continue
        if any(float(np.linalg.norm(c_est - tc)) < 0.75 * min_sp for tc in tried_centers):
            continue
        tried_centers.append(c_est)

        # Slice at 0 and +/- 0.55 * r_est along tube axis
        search_r = min(0.65, 2.8 * r_est + 0.04)
        local_tris = np.asarray(tri_tree.query_ball_point(c_est, r=search_r), dtype=np.int64)
        if len(local_tris) < 6:
            continue

        def _best_slice(orig: np.ndarray) -> tuple[float, np.ndarray] | None:
            loops = _slice_local_plane_loops(V_norm, T, local_tris, orig, axis)
            best_r = None
            best_c = None
            best_dist = float("inf")
            for lp in loops:
                w, mr, mxr, cent = _loop_winding_and_radius(lp, orig, axis)
                if w < 0.85 or w > 1.15:
                    continue
                if mr < 0.015 or mr > 0.28:
                    continue
                if mxr / max(mr, 1e-9) > 2.3:
                    continue
                cd = float(np.linalg.norm(cent - orig))
                if cd <= 1.2 * r_est and cd < best_dist:
                    best_dist = cd
                    best_r = mr
                    best_c = cent
            if best_r is None or best_c is None:
                return None
            return best_r, best_c

        mid_res = _best_slice(c_est)
        if mid_res is None:
            continue
        r_mid, c_mid = mid_res
        p_res = _best_slice(c_mid + 0.55 * r_mid * axis)
        m_res = _best_slice(c_mid - 0.55 * r_mid * axis)
        if p_res is None or m_res is None:
            continue
        if not (0.45 * r_mid <= p_res[0] <= 2.2 * r_mid and 0.45 * r_mid <= m_res[0] <= 2.2 * r_mid):
            continue

        # Refine axis from the two offset slice centroids
        ax_ref = p_res[1] - m_res[1]
        ax_len = float(np.linalg.norm(ax_ref))
        if ax_len > 1e-6:
            ax_ref /= ax_len
            if abs(float(np.dot(ax_ref, axis))) >= 0.70:
                axis = ax_ref

        # Re-check spacing with refined center
        if any(float(np.linalg.norm(c_mid - s["center"])) < max(1.1 * r_mid, 0.045) for s in stations):
            continue

        stations.append(
            {
                "center": c_mid,
                "axis": axis,
                "radius": round(r_mid, 5),
            }
        )
    return stations


def _detect_k1_landmarks(
    in_mesh: PolyMeshData,
    fymesher_bin: str | Path | None,
) -> tuple[list[dict[str, Any]], bool, list[str]]:
    """Run FYM-K1's exact landmark detector (imported read-only from scripts/spikes/rings/)."""
    repo_root = Path(__file__).resolve().parents[3]
    rings_dir = repo_root / "scripts/spikes/rings"
    if not rings_dir.exists():
        return [], True, ["rings_spike_missing"]

    rings_str = str(rings_dir)
    if rings_str not in sys.path:
        sys.path.insert(0, rings_str)
    try:
        import common as rings_common  # type: ignore
        import landmarks as rings_lm  # type: ignore
        import scalar_fields as rings_sf  # type: ignore
    except Exception as exc:
        return [], True, [f"rings_import_failed:{exc}"]

    V_in, T_in = in_mesh.to_tri_arrays()
    if len(V_in) < 20 or len(T_in) < 20:
        return [], True, ["mesh_too_small"]

    with tempfile.TemporaryDirectory(prefix="toposcore_k1_") as td:
        td_p = Path(td)
        raw_obj = td_p / "raw.obj"
        save_poly_obj(raw_obj, V_in, T_in)
        work_obj = raw_obj

        # Mirror K1 working resolution (~16k faces) if input is dense and fymesher_bin is available
        if len(T_in) > 20000 and fymesher_bin is not None:
            dec_obj = td_p / "work16k.obj"
            cmd = [
                str(fymesher_bin),
                "decimate",
                str(raw_obj),
                "-o",
                str(dec_obj),
                "--target-faces",
                "16000",
            ]
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
                if r.returncode == 0 and dec_obj.exists():
                    work_obj = dec_obj
            except (OSError, subprocess.SubprocessError):
                pass

        try:
            md = rings_common.load_clean_mesh(work_obj, keep_largest_component=True)
            if len(md.V) < 20 or len(md.F) < 20:
                return [], True, ["cleaned_mesh_too_small"]
            # If fymesher_bin is unavailable, compute_visibility_depth gracefully uses libigl AO fallback
            fb = str(fymesher_bin) if fymesher_bin is not None else "/nonexistent_fymesher_fallback"
            fields = rings_sf.compute_all_scalar_fields(md, fb, td_p, tag="in")
            sym = rings_lm.detect_bilateral_symmetry(md)
            gate_metrics = rings_lm.compute_organic_gate_metrics(md)
            per_field = rings_lm.extract_landmarks_per_field(md, fields, sym)
            fused = per_field["fused"]
            accepted, reasons = rings_lm.evaluate_decline_gate(gate_metrics, sym, fused)
        except Exception as exc:
            return [], True, [f"k1_error:{exc}"]

        if not accepted or not fused:
            return [], True, list(reasons) if reasons else ["no_landmarks"]

        # Map K1 landmark world coordinates into in_mesh's exact (center, diag) normalized frame!
        out_lms: list[dict[str, Any]] = []
        for lm in fused:
            pw = np.asarray(lm.pos_world, dtype=np.float64)
            pn = (pw - in_mesh.center) / in_mesh.diag
            r_world = float(lm.radius_norm) * float(md.diag)
            out_lms.append(
                {
                    "id": lm.id,
                    "kind": lm.kind,
                    "pos_norm": pn.tolist(),
                    "radius_norm": round(r_world / in_mesh.diag, 5),
                    "symmetry_role": lm.symmetry_role,
                }
            )
        return out_lms, False, []


@dataclass
class InputAnalysis:
    """Cached geometric & structural description of an input surface S_in (normalized frame)."""

    center: np.ndarray
    diag: float
    V_norm: np.ndarray
    T: np.ndarray
    sample_pts: np.ndarray
    sample_normals: np.ndarray
    sample_tree: cKDTree
    k1: np.ndarray
    k2: np.ndarray
    d1: np.ndarray
    d2: np.ndarray
    aniso_weight: np.ndarray
    aniso_mean: float
    kappa_mag: np.ndarray
    kappa_med: float
    kappa_p95: float
    sdf: np.ndarray
    lfs: np.ndarray
    features: dict[str, Any]
    features_source: str
    symmetry: dict[str, Any]
    tube_stations: list[dict[str, Any]]
    landmarks: list[dict[str, Any]]
    landmarks_declined: bool
    landmarks_decline_reasons: list[str]
    ray_mesh: trimesh.Trimesh = field(repr=False)
    analysis_seconds: float = 0.0


def analyze_input(
    input_mesh: str | Path | PolyMeshData,
    *,
    fymesher_bin: str | Path | None = None,
    features_mode: str = "auto",
    detect_landmarks: bool = True,
    landmarks_override: list[dict[str, Any]] | None = None,
    n_samples: int = 10000,
    seed: int = 42,
) -> InputAnalysis:
    """Precompute all intrinsic input-surface quantities once (reused across all candidate arms)."""
    t0 = time.perf_counter()
    in_pm = input_mesh if isinstance(input_mesh, PolyMeshData) else load_poly_mesh(input_mesh)
    V_w, T = in_pm.to_tri_arrays()
    center = in_pm.center.copy()
    diag = in_pm.diag
    V_norm = (V_w - center[None, :]) / diag

    # 1. Deterministic area-uniform samples + crease-aware normals
    pts, nrms, FA, FN = _sample_surface_deterministic(V_norm, T, n_samples=n_samples, seed=seed)

    # 2. Principal curvatures & anisotropy
    k1, k2, d1, d2, aniso, tree = _estimate_principal_curvatures(pts, nrms, k_nbrs=36)
    aniso_mean = float(np.mean(aniso)) if len(aniso) else 0.0
    kmag = np.sqrt(k1 * k1 + k2 * k2)
    kmed = float(np.median(kmag)) if len(kmag) else 0.0
    kp95 = float(np.percentile(kmag, 95.0)) if len(kmag) else 0.0

    # 3. SDF & Local Feature Size
    sdf = _compute_sdf_on_samples(V_norm, T, FN, pts, nrms, n_rays=8)
    lfs = _compute_lfs(k1, k2, sdf, tree, pts)

    # 4. Creases & boundary feature curves
    feat_edges: list[tuple[int, int]] | None = None
    feat_source = "dihedral"
    use_fym = (features_mode == "fymesher") or (features_mode == "auto" and fymesher_bin is not None)
    if use_fym and fymesher_bin is not None and len(T) > 0:
        feat_edges = _extract_feature_edges_fymesher(V_norm, T, fymesher_bin, angle_deg=35.0)
        if feat_edges is not None:
            feat_source = "fymesher_voting"
    if feat_edges is None:
        feat_edges, _ = _extract_feature_edges_dihedral(V_norm, T, FN, angle_deg=35.0)
        feat_source = "dihedral_35deg"
    else:
        # Ensure open boundary edges are always included
        _, bnd_set = _extract_feature_edges_dihedral(V_norm, T, FN, angle_deg=35.0)
        if bnd_set:
            feat_edges = sorted(set(feat_edges) | bnd_set)
    feat_rep = _build_feature_representation(V_norm, feat_edges)

    # 5. Bilateral symmetry plane (exact point-to-surface reflection-ICP on area-uniform samples)
    sym = _detect_symmetry_plane_samples(pts, V_norm, T)

    # 6. Tube cross-section stations
    tube_stations = _detect_tube_stations(V_norm, T, pts, nrms, k1, k2, d2, sdf)

    # 7. Organic landmarks (K1 ring spike detector, optional)
    if landmarks_override is not None:
        lms = list(landmarks_override)
        lm_dec = len(lms) == 0
        lm_reasons = [] if lms else ["override_empty"]
    elif detect_landmarks:
        lms, lm_dec, lm_reasons = _detect_k1_landmarks(in_pm, fymesher_bin)
    else:
        lms, lm_dec, lm_reasons = [], True, ["disabled"]

    ray_mesh = trimesh.Trimesh(vertices=V_norm, faces=T, process=False)
    return InputAnalysis(
        center=center,
        diag=diag,
        V_norm=V_norm,
        T=T,
        sample_pts=pts,
        sample_normals=nrms,
        sample_tree=tree,
        k1=k1,
        k2=k2,
        d1=d1,
        d2=d2,
        aniso_weight=aniso,
        aniso_mean=round(aniso_mean, 5),
        kappa_mag=kmag,
        kappa_med=kmed,
        kappa_p95=kp95,
        sdf=sdf,
        lfs=lfs,
        features=feat_rep,
        features_source=feat_source,
        symmetry=sym,
        tube_stations=tube_stations,
        landmarks=lms,
        landmarks_declined=lm_dec,
        landmarks_decline_reasons=lm_reasons,
        ray_mesh=ray_mesh,
        analysis_seconds=round(time.perf_counter() - t0, 4),
    )
