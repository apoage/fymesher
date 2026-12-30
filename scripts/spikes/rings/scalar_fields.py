"""Four candidate intrinsic/geometric scalar fields for species-agnostic landmark detection.

Candidate fields (all scale-invariant, computed on bbox-diagonal-normalized mesh Vn):
  1. ms_mean_curv : Multi-scale heat-diffused signed mean curvature H (sockets = minima, protrusions = maxima)
  2. vis_ao       : Ambient-occlusion / visibility depth (1 - `fymesher visibility` score; sockets = maxima)
  3. sdf          : Shape Diameter Function via inward 60-deg cone raycasting (Shapira et al. 2008; protrusions = minima)
  4. geo_centroid : Geodesic distance from centroid's surface projection (protrusions = maxima)
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import igl
import numpy as np
import scipy.sparse as sp
import trimesh

from common import (
    MeshData,
    build_positive_laplacian,
    heat_diffuse,
    run_fymesher_visibility,
    save_obj_tri,
)


def compute_multiscale_mean_curvature(
    md: MeshData,
    L_psd: sp.csc_matrix,
    M: sp.csc_matrix,
    sigmas: tuple[float, float, float] = (0.014, 0.030, 0.055),
    weights: tuple[float, float, float] = (0.40, 0.40, 0.20),
) -> dict[str, np.ndarray]:
    """Compute signed mean curvature H(v) and heat-diffuse across three geometric scales."""
    # (L_psd * Vn) / (2 * M_ii) points along outward normal on convex regions
    M_inv = 1.0 / np.maximum(M.diagonal(), 1e-12)
    Hn_vec = 0.5 * (L_psd @ md.Vn) * M_inv[:, None]
    H_raw = np.einsum("ij,ij->i", Hn_vec, md.N)

    # Clip extreme sliver-triangle curvature outliers before diffusion
    lo, hi = np.percentile(H_raw, [1.0, 99.0])
    clip_lim = max(abs(lo), abs(hi), 10.0)
    clip_lim = min(clip_lim, 80.0)
    H_clip = np.clip(H_raw, -clip_lim, clip_lim)

    scales = [heat_diffuse(L_psd, M, H_clip, s) for s in sigmas]
    # Standardize each scale by its robust IQR/std so multi-scale blend doesn't let fine scale swamp coarse
    blended = np.zeros_like(H_clip)
    for w, sc in zip(weights, scales):
        std = float(np.std(sc))
        if std > 1e-9:
            blended += w * (sc / std)
    return {
        "raw": H_clip,
        "s1": scales[0],
        "s2": scales[1],
        "s3": scales[2],
        "field": blended,
    }


def compute_visibility_depth(
    md: MeshData,
    L_psd: sp.csc_matrix,
    M: sp.csc_matrix,
    fymesher_bin: str | Path,
    work_dir: Path,
    tag: str,
    dirs: int = 64,
    smooth_sigma: float = 0.014,
) -> dict[str, Any]:
    """Compute visibility depth = 1 - `fymesher visibility` per-face score, mapped to vertices & smoothed."""
    work_dir.mkdir(parents=True, exist_ok=True)
    tmp_obj = work_dir / f"{tag}_vis_in.obj"
    scores_json = work_dir / f"{tag}_vis_scores.json"
    save_obj_tri(tmp_obj, md.V, md.F)
    face_vis = run_fymesher_visibility(fymesher_bin, tmp_obj, scores_json, dirs=dirs, seed=1)
    if len(face_vis) != len(md.F):
        # Fallback if fymesher dropped degenerate faces: use libigl AO directly
        ao_v = igl.ambient_occlusion(md.Vn, md.F, md.Vn + 1e-4 * md.N, md.N, dirs)
        vis_v = 1.0 - np.clip(ao_v, 0.0, 1.0)
        source = "igl_ao_fallback"
    else:
        # Area-weighted average from faces to vertices
        v_sum = np.zeros(len(md.Vn), dtype=np.float64)
        w_sum = np.zeros(len(md.Vn), dtype=np.float64)
        for k in range(3):
            np.add.at(v_sum, md.F[:, k], face_vis * md.FA)
            np.add.at(w_sum, md.F[:, k], md.FA)
        vis_v = v_sum / np.maximum(w_sum, 1e-15)
        source = "fymesher_visibility"

    if tmp_obj.exists():
        tmp_obj.unlink()
    if scores_json.exists():
        scores_json.unlink()

    depth_raw = 1.0 - np.clip(vis_v, 0.0, 1.0)
    depth_smooth = heat_diffuse(L_psd, M, depth_raw, smooth_sigma)
    return {
        "vis_vertex": vis_v,
        "depth_raw": depth_raw,
        "field": depth_smooth,
        "source": source,
    }


def _cone_directions(n_rays: int = 12, half_angle_deg: float = 55.0) -> np.ndarray:
    """Return unit vectors in a local cone around +Z (golden-angle Fibonacci spiral)."""
    cos_max = math.cos(math.radians(half_angle_deg))
    dirs = []
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(n_rays):
        frac = (i + 0.5) / n_rays
        z = 1.0 - frac * (1.0 - cos_max)
        r = math.sqrt(max(0.0, 1.0 - z * z))
        theta = golden * i
        dirs.append([r * math.cos(theta), r * math.sin(theta), z])
    return np.asarray(dirs, dtype=np.float64)


def compute_shape_diameter(
    md: MeshData,
    L_psd: sp.csc_matrix,
    M: sp.csc_matrix,
    n_rays: int = 12,
    half_angle_deg: float = 55.0,
    smooth_sigma: float = 0.018,
) -> dict[str, Any]:
    """Compute Shape Diameter Function (Shapira et al. 2008) via Embree inward cone raycasting."""
    tm = trimesh.Trimesh(vertices=md.Vn, faces=md.F, process=False)
    cone_local = _cone_directions(n_rays=n_rays, half_angle_deg=half_angle_deg)

    # Orthonormal tangent frames per vertex with z_axis = -N (inward)
    z_ax = -md.N
    helper = np.where(np.abs(z_ax[:, 0:1]) < 0.85, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    x_ax = np.cross(helper, z_ax)
    x_ax /= np.maximum(np.linalg.norm(x_ax, axis=1, keepdims=True), 1e-12)
    y_ax = np.cross(z_ax, x_ax)

    n_v = len(md.Vn)
    eps = 8e-4  # offset inward along -N to avoid immediate self-hit
    origins_base = md.Vn + eps * z_ax

    # Build (n_v * n_rays, 3) rays
    ray_dirs = (
        cone_local[None, :, 0:1] * x_ax[:, None, :]
        + cone_local[None, :, 1:2] * y_ax[:, None, :]
        + cone_local[None, :, 2:3] * z_ax[:, None, :]
    ).reshape(-1, 3)
    ray_origins = np.repeat(origins_base, n_rays, axis=0)

    # First-hit raycast via trimesh (uses embreex when installed!)
    locs, idx_ray, idx_tri = tm.ray.intersects_location(
        ray_origins=ray_origins,
        ray_directions=ray_dirs,
        multiple_hits=False,
    )

    dists = np.full(n_v * n_rays, np.nan, dtype=np.float64)
    if len(idx_ray) > 0:
        hit_d = np.linalg.norm(locs - ray_origins[idx_ray], axis=1)
        # Filter to opposing interior wall (ray dot hit_face_normal > -0.25; outward normals face same way as exiting ray!)
        dot_n = np.einsum("ij,ij->i", ray_dirs[idx_ray], md.FN[idx_tri])
        valid_hit = (hit_d > 1e-3) & (hit_d < 1.5) & (dot_n > -0.15)
        dists[idx_ray[valid_hit]] = hit_d[valid_hit]

    dists_2d = dists.reshape(n_v, n_rays)
    valid_counts = np.sum(np.isfinite(dists_2d), axis=1)
    miss_rate = float(np.mean(valid_counts == 0))

    # Median over valid rays per vertex (ignoring NaN); fallback to p90 for open-back misses
    sdf_raw = np.full(n_v, np.nan, dtype=np.float64)
    has_hit = valid_counts > 0
    if np.any(has_hit):
        sdf_raw[has_hit] = np.nanmedian(dists_2d[has_hit], axis=1)
    finite_vals = sdf_raw[has_hit]
    if len(finite_vals) == 0:
        sdf_raw = np.ones(n_v, dtype=np.float64) * 0.5
        p90 = 0.5
    else:
        p90 = float(np.percentile(finite_vals, 90.0))
        sdf_raw = np.where(np.isfinite(sdf_raw), sdf_raw, p90)

    # Log-normalize (Shapira et al. 2008 Eq. 2, alpha=4)
    alpha = 4.0
    s_norm = np.clip(sdf_raw / max(p90, 1e-6), 0.0, 1.5)
    sdf_log = np.log(1.0 + alpha * s_norm) / math.log(1.0 + alpha)
    sdf_smooth = heat_diffuse(L_psd, M, sdf_log, smooth_sigma)
    return {
        "raw": sdf_raw,
        "field": sdf_smooth,
        "miss_rate": miss_rate,
        "p90": p90,
    }


def compute_centroid_geodesic(
    md: MeshData,
    L_psd: sp.csc_matrix,
    M: sp.csc_matrix,
    smooth_sigma: float = 0.012,
) -> dict[str, Any]:
    """Compute geodesic distance on the mesh from the surface projection of its area-weighted centroid."""
    # Area-weighted centroid
    fc = md.Vn[md.F].mean(axis=1)
    centroid = np.average(fc, axis=0, weights=np.maximum(md.FA, 1e-15))
    v_seed = int(np.argmin(np.linalg.norm(md.Vn - centroid[None, :], axis=1)))

    # Try libigl heat geodesics first; validate finite and non-trivial, else fall back to graph Dijkstra
    geo = None
    method = "igl_heat_geodesic"
    try:
        hg = igl.HeatGeodesicsData()
        ok = igl.heat_geodesics_precompute(md.Vn, md.F, hg)
        if ok:
            g = igl.heat_geodesics_solve(hg, np.array([v_seed], dtype=np.int64))
            if np.all(np.isfinite(g)) and float(g.max() - g.min()) > 1e-4:
                geo = np.maximum(g - g.min(), 0.0)
    except Exception:
        geo = None

    if geo is None:
        method = "dijkstra"
        n = len(md.Vn)
        e01 = md.F[:, [0, 1]]
        e12 = md.F[:, [1, 2]]
        e20 = md.F[:, [2, 0]]
        edges = np.vstack([e01, e12, e20])
        elens = np.linalg.norm(md.Vn[edges[:, 0]] - md.Vn[edges[:, 1]], axis=1)
        G = sp.csr_matrix((elens, (edges[:, 0], edges[:, 1])), shape=(n, n))
        G = G.minimum(G.T) if G.nnz > 0 else G
        # Symmetrize properly
        G = sp.csr_matrix(
            (np.concatenate([elens, elens]),
             (np.concatenate([edges[:, 0], edges[:, 1]]), np.concatenate([edges[:, 1], edges[:, 0]]))),
            shape=(n, n),
        )
        geo = sp.csgraph.dijkstra(G, directed=False, indices=v_seed)
        finite = geo[np.isfinite(geo)]
        max_f = float(finite.max()) if len(finite) else 1.0
        geo = np.where(np.isfinite(geo), geo, max_f)

    geo_smooth = heat_diffuse(L_psd, M, geo, smooth_sigma)
    return {
        "raw": geo,
        "field": geo_smooth,
        "seed_vertex": v_seed,
        "method": method,
    }


def compute_all_scalar_fields(
    md: MeshData,
    fymesher_bin: str | Path,
    work_dir: Path,
    tag: str,
) -> dict[str, Any]:
    """Compute all 4 candidate scalar fields plus shared Laplacian/mass matrices."""
    L_psd, M = build_positive_laplacian(md.Vn, md.F)
    ms_curv = compute_multiscale_mean_curvature(md, L_psd, M)
    vis_ao = compute_visibility_depth(md, L_psd, M, fymesher_bin, work_dir, tag)
    sdf = compute_shape_diameter(md, L_psd, M)
    geo = compute_centroid_geodesic(md, L_psd, M)
    return {
        "L_psd": L_psd,
        "M": M,
        "ms_mean_curv": ms_curv,
        "vis_ao": vis_ao,
        "sdf": sdf,
        "geo_centroid": geo,
    }
