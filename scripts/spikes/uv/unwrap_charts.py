"""Chart unwrapping: exact analytic unwrap (plane/cylinder/cone/revolve) + LSCM/SLIM + stretch-bounded split.

For every chart cut by the structure/visibility/colour seam set:
  - Planar charts -> exact orthonormal projection (distortion = 1.000)
  - Cylinder / Cone / Revolve charts -> exact parametric unwrap cut along least-visible generator
    (verified flip-free & low-stretch; falls back to LSCM if curved neck/fillet distorts)
  - Residual / organic charts -> topological disk cut (weighted by visibility, colour boundaries,
    ring-landmark protection) -> libigl LSCM (+ optional SLIM minimum-stretch polish) ->
    PartUV-style recursive split along minimum-cost (visibility+colour weighted) spectral cuts
    whenever flips or stretch exceed bound.
Every output chart is scaled to exact uniform 3D texel density (area_2D == area_3D).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import igl
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh

from uv_common import (
    SEED,
    build_edge_topology,
    chart_components_from_seams,
    edge_lengths,
    ensure_disk_cut_edges,
    extract_chart_submesh_split,
    face_normals_areas,
)


@dataclass
class ChartUV:
    chart_id: int
    face_ids: np.ndarray  # (Mc,) global face indices
    uv_corners: np.ndarray  # (Mc, 3, 2) float64 UV coordinates (area_2D == area_3D)
    kind: str  # "plane" | "cylinder" | "cone" | "revolve" | "lscm" | "slim"
    area_3d: float
    angle_dist_mean: float
    area_dist_p95: float
    flip_frac: float
    fold_group_id: int = -1
    fold_mirrored: bool = False
    fold_role: str = "unique"  # "unique" | "canonical" | "folded_sym" | "folded_rep"


def triangle_uv_distortion(
    V: np.ndarray,
    F_sub: np.ndarray,
    uv_corners: np.ndarray,
) -> dict[str, Any]:
    """Compute exact per-triangle Jacobian singular values (sigma_1 >= sigma_2), flips, MIPS angle
    distortion, area distortion, and Sander L2 stretch for a chart."""
    Mc = len(F_sub)
    if Mc == 0:
        return {
            "area_3d": np.zeros(0),
            "area_2d_signed": np.zeros(0),
            "angle_dist": np.zeros(0),
            "area_dist": np.zeros(0),
            "sym_dirichlet": np.zeros(0),
            "flip_mask": np.zeros(0, dtype=bool),
            "angle_dist_mean": 1.0,
            "area_dist_p95": 1.0,
            "flip_frac": 0.0,
        }

    # Build orthonormal 2D local frame per 3D triangle
    p0 = V[F_sub[:, 0]]
    p1 = V[F_sub[:, 1]]
    p2 = V[F_sub[:, 2]]
    e1 = p1 - p0
    e2 = p2 - p0
    l1 = np.linalg.norm(e1, axis=1)
    ex = e1 / np.maximum(l1[:, None], 1e-18)
    x2 = np.sum(e2 * ex, axis=1)
    e2_perp = e2 - x2[:, None] * ex
    y2 = np.linalg.norm(e2_perp, axis=1)
    area_3d = 0.5 * l1 * y2

    # 2D UV edge vectors
    du1 = uv_corners[:, 1, 0] - uv_corners[:, 0, 0]
    dv1 = uv_corners[:, 1, 1] - uv_corners[:, 0, 1]
    du2 = uv_corners[:, 2, 0] - uv_corners[:, 0, 0]
    dv2 = uv_corners[:, 2, 1] - uv_corners[:, 0, 1]
    area_2d_signed = 0.5 * (du1 * dv2 - dv1 * du2)

    # Ensure overall chart orientation is positive (if majority negative, caller should flip U)
    valid = (l1 > 1e-15) & (y2 > 1e-15)
    inv_l1 = np.where(valid, 1.0 / np.maximum(l1, 1e-18), 0.0)
    inv_y2 = np.where(valid, 1.0 / np.maximum(y2, 1e-18), 0.0)

    # Jacobian J maps local 3D triangle (x, y) -> UV (u, v):
    # J = [[a, b], [c, d]]
    a = du1 * inv_l1
    c = dv1 * inv_l1
    b = (du2 - x2 * a) * inv_y2
    d = (dv2 - x2 * c) * inv_y2

    detJ = a * d - b * c
    frob2 = a * a + b * b + c * c + d * d
    # Singular values of 2x2 matrix J:
    # s1^2 + s2^2 = frob2, s1 * s2 = |detJ|
    disc = np.sqrt(np.maximum(frob2 * frob2 - 4.0 * detJ * detJ, 0.0))
    s1_sq = 0.5 * (frob2 + disc)
    s2_sq = np.maximum(0.5 * (frob2 - disc), 1e-18)
    s1 = np.sqrt(np.maximum(s1_sq, 1e-18))
    s2 = np.sqrt(s2_sq)

    # Conformal (MIPS) angle distortion: 0.5 * (s1/s2 + s2/s1) >= 1.0 (1.0 = exact conformal)
    angle_dist = 0.5 * (s1 / s2 + s2 / s1)
    angle_dist = np.clip(angle_dist, 1.0, 1e4)

    # Scale-normalized area distortion relative to chart mean scale
    tot_3d = float(area_3d.sum())
    tot_2d = float(np.abs(area_2d_signed).sum())
    mean_scale = tot_2d / max(tot_3d, 1e-18)
    local_scale = np.abs(area_2d_signed) / np.maximum(area_3d, 1e-18)
    ratio = local_scale / max(mean_scale, 1e-18)
    area_dist = np.maximum(ratio, 1.0 / np.maximum(ratio, 1e-6))
    area_dist = np.clip(area_dist, 1.0, 1e4)

    # Scale-normalized Symmetric Dirichlet energy per triangle (2.0 = exact isometric!)
    s_norm = math.sqrt(max(mean_scale, 1e-18))
    s1n = s1 / s_norm
    s2n = s2 / s_norm
    sym_dir = 0.5 * (s1n * s1n + s2n * s2n + 1.0 / np.maximum(s1n * s1n, 1e-8) + 1.0 / np.maximum(s2n * s2n, 1e-8))
    sym_dir = np.clip(sym_dir, 2.0, 1e4)

    flip_mask = (area_2d_signed <= 1e-16 * max(tot_2d / max(Mc, 1), 1e-18)) & valid
    w = area_3d / max(tot_3d, 1e-18)
    angle_mean = float(np.sum(w * np.minimum(angle_dist, 50.0)))
    # Area-weighted p95 of area distortion
    order = np.argsort(area_dist)
    cdf = np.cumsum(w[order])
    idx95 = int(np.searchsorted(cdf, 0.95))
    area_p95 = float(area_dist[order[min(idx95, Mc - 1)]])
    flip_frac = float(np.sum(w[flip_mask]))

    return {
        "area_3d": area_3d,
        "area_2d_signed": area_2d_signed,
        "angle_dist": angle_dist,
        "area_dist": area_dist,
        "sym_dirichlet": sym_dir,
        "flip_mask": flip_mask,
        "angle_dist_mean": angle_mean,
        "area_dist_p95": area_p95,
        "flip_frac": flip_frac,
    }


def _normalize_chart_uv_scale(V: np.ndarray, F_sub: np.ndarray, uv_corners: np.ndarray) -> np.ndarray:
    """Ensure positive orientation, align principal axis to U, shift min to (0,0), scale so area_2D == area_3D."""
    uv = np.asarray(uv_corners, dtype=np.float64).copy()
    if len(F_sub) == 0:
        return uv
    _, fa = face_normals_areas(V, F_sub)
    tot_3d = float(fa.sum())
    du1 = uv[:, 1, 0] - uv[:, 0, 0]
    dv1 = uv[:, 1, 1] - uv[:, 0, 1]
    du2 = uv[:, 2, 0] - uv[:, 0, 0]
    dv2 = uv[:, 2, 1] - uv[:, 0, 1]
    a2_signed = 0.5 * (du1 * dv2 - dv1 * du2)
    if float(a2_signed.sum()) < 0.0:
        uv[:, :, 0] = -uv[:, :, 0]
        a2_signed = -a2_signed
    tot_2d = float(np.maximum(a2_signed, 0.0).sum())
    if tot_2d <= 1e-18 or tot_3d <= 1e-18:
        return uv
    scale = math.sqrt(tot_3d / tot_2d)
    uv *= scale
    mn = uv.reshape(-1, 2).min(axis=0)
    uv -= mn[None, None, :]
    return uv


# ---------------------------------------------------------------- analytic unwrappers

def _try_analytic_unwrap(
    V: np.ndarray,
    F_sub: np.ndarray,
    prim: dict[str, Any],
) -> tuple[np.ndarray | None, str]:
    """Attempt exact analytic UV unwrap for plane, cylinder, cone, or revolve chart."""
    kind = prim.get("kind", "organic")
    if kind == "plane":
        origin = prim["origin"]
        u = prim["u"]
        v = prim["v"]
        rel = V[F_sub] - origin[None, None, :]
        uv = np.stack([rel @ u, rel @ v], axis=-1)
        uv = _normalize_chart_uv_scale(V, F_sub, uv)
        d = triangle_uv_distortion(V, F_sub, uv)
        if d["flip_frac"] <= 0.01 and d["angle_dist_mean"] <= 1.08 and d["area_dist_p95"] <= 1.15:
            return uv, "plane"
        return None, "organic"

    if kind in ("cylinder", "cone", "revolve"):
        p0 = prim["p0"]
        axis = prim["axis"]
        u = prim["u"]
        v = prim["v"]
        theta_seam = float(prim.get("theta_seam", -math.pi))
        rel = V[F_sub] - p0[None, None, :]  # (Mc, 3, 3)
        x = rel @ u
        y = rel @ v
        z = rel @ axis
        r = np.hypot(x, y)
        ang = np.arctan2(y, x)
        # Shift so theta_seam sits at +/-pi -> continuous in (-pi, pi)
        sh = (ang - theta_seam + math.pi) % (2.0 * math.pi) - math.pi
        # Unwrap per-triangle across +/-pi seam boundary cleanly!
        # Any triangle spanning a > pi jump has vertices straddling +/-pi: push negative vertices +2pi
        tri_span = sh.max(axis=1) - sh.min(axis=1)
        straddle = tri_span > math.pi
        if np.any(straddle):
            sh_s = sh[straddle]
            sh[straddle] = np.where(sh_s < 0.0, sh_s + 2.0 * math.pi, sh_s)

        if kind == "cylinder":
            rad = float(prim["radius"])
            uv = np.stack([rad * sh, z], axis=-1)
        elif kind == "cone":
            slope = float(prim["slope"])
            r0 = float(prim["r0"])
            # Apex z_apex where slope*z + r0 = 0
            z_apex = -r0 / slope
            sin_half = abs(slope) / math.hypot(1.0, slope)
            slant = np.hypot(r, z - z_apex)
            phi = sh * sin_half
            uv = np.stack([slant * np.sin(phi), slant * np.cos(phi)], axis=-1)
        else:
            # Revolve: (r_eff * angle, profile_arc_length(z))
            r_eff = float(np.median(r))
            # Estimate meridian arc length ds/dz = sqrt(1 + (dr/dz)^2) by binned profile
            z_flat = z.ravel()
            r_flat = r.ravel()
            z_min, z_max = float(z_flat.min()), float(z_flat.max())
            if z_max - z_min < 1e-9:
                return None, "organic"
            nb = 48
            zb = np.linspace(z_min, z_max, nb)
            rb = np.zeros(nb, dtype=np.float64)
            for bi in range(nb):
                w_b = np.exp(-0.5 * ((z_flat - zb[bi]) / max((z_max - z_min) / 24.0, 1e-9)) ** 2)
                rb[bi] = float(np.sum(w_b * r_flat) / max(float(np.sum(w_b)), 1e-12))
            ds = np.hypot(np.diff(zb), np.diff(rb))
            s_cum = np.concatenate([[0.0], np.cumsum(ds)])
            s_coord = np.interp(z, zb, s_cum)
            uv = np.stack([r_eff * sh, s_coord], axis=-1)

        uv = _normalize_chart_uv_scale(V, F_sub, uv)
        d = triangle_uv_distortion(V, F_sub, uv)
        # Accept analytic cylinder/cone/revolve if flip-free and genuinely low distortion!
        max_ang = 1.25 if kind != "revolve" else 1.55
        max_area = 1.45 if kind != "revolve" else 2.20
        if d["flip_frac"] <= 0.015 and d["angle_dist_mean"] <= max_ang and d["area_dist_p95"] <= max_area:
            return uv, kind
        return None, "organic"

    return None, "organic"


# ---------------------------------------------------------------- LSCM + SLIM flattening

def _lscm_or_slim_flatten(V_l: np.ndarray, F_l: np.ndarray) -> tuple[np.ndarray | None, str]:
    """Flatten a topological-disk submesh (V_l, F_l) via libigl LSCM (+ SLIM polish if stretched)."""
    nV = len(V_l)
    nF = len(F_l)
    if nF == 0:
        return None, "lscm"
    if nF == 1:
        # Single triangle: exact isometric 2D placement
        p0, p1, p2 = V_l[F_l[0]]
        e1 = p1 - p0
        e2 = p2 - p0
        l1 = float(np.linalg.norm(e1))
        if l1 < 1e-15:
            return np.zeros((1, 3, 2)), "plane"
        ex = e1 / l1
        x2 = float(e2 @ ex)
        y2 = float(np.linalg.norm(e2 - x2 * ex))
        uv_c = np.array([[[0.0, 0.0], [l1, 0.0], [x2, y2]]], dtype=np.float64)
        return uv_c, "plane"

    # Find boundary loop(s) to pick maximally separated pinned vertices for well-conditioned LSCM
    try:
        bnd = igl.boundary_loop(F_l.astype(np.int64))
    except Exception:
        bnd = np.zeros(0, dtype=np.int64)

    if len(bnd) >= 2:
        pts_b = V_l[bnd]
        # Principal axis of boundary vertices -> pick extrema along it
        cen_b = pts_b.mean(axis=0)
        _, _, vt = np.linalg.svd(pts_b - cen_b, full_matrices=False)
        proj = (pts_b - cen_b) @ vt[0]
        b0 = int(bnd[int(np.argmin(proj))])
        b1 = int(bnd[int(np.argmax(proj))])
        if b0 == b1:
            b1 = int(bnd[len(bnd) // 2])
    else:
        # Fallback: farthest pair of vertices along first principal axis
        cen = V_l.mean(axis=0)
        _, _, vt = np.linalg.svd(V_l - cen, full_matrices=False)
        proj = (V_l - cen) @ vt[0]
        b0 = int(np.argmin(proj))
        b1 = int(np.argmax(proj))
        if b0 == b1:
            b1 = (b0 + 1) % nV

    b_idx = np.array([b0, b1], dtype=np.int64)
    bc = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)

    ok = False
    uv_v = None
    try:
        uv_res = igl.lscm(V_l.astype(np.float64), F_l.astype(np.int64), b_idx, bc)
        uv_v = uv_res[0] if isinstance(uv_res, tuple) else uv_res
        if uv_v is not None and uv_v.shape == (nV, 2) and np.all(np.isfinite(uv_v)):
            ok = True
    except Exception:
        ok, uv_v = False, None

    if not ok or uv_v is None:
        # Try harmonic Tutte embedding to circle if single boundary loop
        if len(bnd) >= 3:
            try:
                bnd_uv = igl.map_vertices_to_circle(V_l.astype(np.float64), bnd.astype(np.int64))
                uv_v = igl.harmonic(V_l.astype(np.float64), F_l.astype(np.int64), bnd.astype(np.int64), bnd_uv, 1)
                if uv_v is not None and uv_v.shape == (nV, 2) and np.all(np.isfinite(uv_v)):
                    ok = True
            except Exception:
                ok = False
        if not ok or uv_v is None:
            # Last resort: PCA orthographic projection
            cen = V_l.mean(axis=0)
            _, _, vt = np.linalg.svd(V_l - cen, full_matrices=False)
            uv_v = (V_l - cen) @ vt[:2].T

    uv_c = _normalize_chart_uv_scale(V_l, F_l, uv_v[F_l])
    d = triangle_uv_distortion(V_l, F_l, uv_c)
    method = "lscm"

    # If LSCM has high area stretch (common on high-curvature domes/faces) OR flips, try SLIM (Symmetric Dirichlet)
    # initialized from Tutte disk (guaranteed flip-free when convex boundary!) or LSCM if already flip-free!
    if (d["area_dist_p95"] > 1.65 or d["flip_frac"] > 0.005) and nF >= 16 and nF <= 25000 and len(bnd) >= 3:
        try:
            init_uv = uv_v.copy()
            # Ensure positive orientation before SLIM
            du1 = init_uv[F_l[:, 1], 0] - init_uv[F_l[:, 0], 0]
            dv1 = init_uv[F_l[:, 1], 1] - init_uv[F_l[:, 0], 1]
            du2 = init_uv[F_l[:, 2], 0] - init_uv[F_l[:, 0], 0]
            dv2 = init_uv[F_l[:, 2], 1] - init_uv[F_l[:, 0], 1]
            a2 = 0.5 * (du1 * dv2 - dv1 * du2)
            if float(a2.sum()) < 0.0:
                init_uv[:, 0] = -init_uv[:, 0]
                a2 = -a2
            if np.any(a2 <= 1e-14):
                # Start SLIM from guaranteed-injective Tutte harmonic map onto circle!
                bnd_uv = igl.map_vertices_to_circle(V_l.astype(np.float64), bnd.astype(np.int64))
                init_uv = igl.harmonic(V_l.astype(np.float64), F_l.astype(np.int64), bnd.astype(np.int64), bnd_uv, 1)
                du1 = init_uv[F_l[:, 1], 0] - init_uv[F_l[:, 0], 0]
                dv1 = init_uv[F_l[:, 1], 1] - init_uv[F_l[:, 0], 1]
                du2 = init_uv[F_l[:, 2], 0] - init_uv[F_l[:, 0], 0]
                dv2 = init_uv[F_l[:, 2], 1] - init_uv[F_l[:, 0], 1]
                a2 = 0.5 * (du1 * dv2 - dv1 * du2)
                if float(a2.sum()) < 0.0:
                    init_uv[:, 0] = -init_uv[:, 0]
                    a2 = -a2
            if np.all(np.isfinite(init_uv)) and np.all(a2 > 1e-14):
                sdata = igl.slim_precompute(
                    np.asfortranarray(V_l, dtype=np.float64),
                    np.asfortranarray(F_l, dtype=np.int32),
                    np.asfortranarray(init_uv, dtype=np.float64),
                    igl.SYMMETRIC_DIRICHLET,
                    np.zeros(0, dtype=np.int32),
                    np.zeros((0, 2), dtype=np.float64),
                    0.0,
                )
                uv_slim = igl.slim_solve(sdata, 12)
                if uv_slim is not None and np.all(np.isfinite(uv_slim)):
                    uv_c_slim = _normalize_chart_uv_scale(V_l, F_l, uv_slim[F_l])
                    d_slim = triangle_uv_distortion(V_l, F_l, uv_c_slim)
                    # Accept SLIM if it strictly improves flips or reduces distortion without creating flips
                    if d_slim["flip_frac"] <= d["flip_frac"] + 1e-4 and (
                        d_slim["area_dist_p95"] < d["area_dist_p95"] * 0.96
                        or d_slim["flip_frac"] < d["flip_frac"] - 1e-3
                    ):
                        uv_c = uv_c_slim
                        method = "slim"
        except Exception:
            pass

    return uv_c, method


# ---------------------------------------------------------------- PartUV-style visibility/colour-weighted bisection

def _weighted_bisect_chart(
    V: np.ndarray,
    F: np.ndarray,
    chart_faces: np.ndarray,
    topo: dict[str, Any],
    edge_cut_weight: np.ndarray,
    seam_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split a high-distortion chart into 2 connected sub-charts preferring low-cost (hidden / colour / crease) cuts.

    Uses Fiedler vector of the dual face graph weighted by `edge_cut_weight` (so small weights = preferred cut
    locations -> weak dual coupling -> spectral cut runs right along hidden & colour boundaries!).
    Returns (faces_A, faces_B, newly_cut_global_edges).
    """
    Mc = len(chart_faces)
    loc_map = np.full(len(F), -1, dtype=np.int64)
    loc_map[chart_faces] = np.arange(Mc, dtype=np.int64)
    ii = topo["interior_idx"]
    f0 = topo["interior_f0"]
    f1 = topo["interior_f1"]

    la = loc_map[f0]
    lb = loc_map[f1]
    valid = (la >= 0) & (lb >= 0) & (~seam_mask[ii])
    v_idx = np.nonzero(valid)[0]
    if len(v_idx) < 2:
        half = Mc // 2
        return chart_faces[:half], chart_faces[half:], np.zeros(0, dtype=np.int64)

    ua = la[v_idx]
    ub = lb[v_idx]
    eids = ii[v_idx]
    # Dual graph affinity = edge_cut_weight (HIGH affinity where we do NOT want to cut, LOW affinity on hidden/colour edges!)
    w_aff = edge_cut_weight[eids]
    w_aff = np.maximum(w_aff / max(float(np.median(w_aff)), 1e-12), 1e-3)

    rows = np.concatenate([ua, ub])
    cols = np.concatenate([ub, ua])
    vals = np.concatenate([w_aff, w_aff])
    W = csr_matrix((vals, (rows, cols)), shape=(Mc, Mc))
    deg = np.asarray(W.sum(axis=1)).ravel()
    L = diags(deg) - W

    # Candidate 1D orderings: shift-invert Fiedler vector (fast & converges where SM stalls) + all 3 PCA axes.
    # Picking the lowest cut-weight split across these candidates avoids slicing across long CAD sliver strips.
    candidates: list[np.ndarray] = []
    if Mc <= 12000:
        try:
            inv_sq = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
            D_inv = diags(inv_sq)
            Ln = D_inv @ L @ D_inv
            # fixed start vector: ARPACK otherwise draws a random one and the cut differs from run to run (A13)
            v0 = np.random.default_rng(SEED + 101).standard_normal(Mc)
            _, vecs = eigsh(Ln, k=2, sigma=-1e-5, which="LM", tol=1e-4, v0=v0)
            fiedler = vecs[:, 1] * inv_sq
            if fiedler[int(np.argmax(np.abs(fiedler)))] < 0.0:
                fiedler = -fiedler
            candidates.append(fiedler)
        except Exception:
            pass
    cen = V[F[chart_faces]].mean(axis=1)
    cen_c = cen - cen.mean(0)
    _, _, vt = np.linalg.svd(cen_c, full_matrices=False)
    for ax in range(vt.shape[0]):
        proj = cen_c @ vt[ax]
        if proj[int(np.argmax(np.abs(proj)))] < 0.0:
            proj = -proj
        candidates.append(proj)

    # Sweep threshold in [35th..65th percentile] across all candidate axes to find lowest cut weight!
    best_side: np.ndarray | None = None
    best_cut_cost = float("inf")
    for coord in candidates:
        order = np.argsort(coord, kind="stable")
        for q in (0.35, 0.42, 0.50, 0.58, 0.65):
            thr = float(coord[order[int(q * (Mc - 1))]])
            side = coord >= thr
            if side.sum() < 4 or (~side).sum() < 4:
                continue
            cross = side[ua] != side[ub]
            cost = float(edge_cut_weight[eids[cross]].sum())
            if cost < best_cut_cost:
                best_cut_cost = cost
                best_side = side

    if best_side is None:
        order = np.argsort(candidates[0], kind="stable")
        best_side = np.zeros(Mc, dtype=bool)
        best_side[order[Mc // 2 :]] = True
    cross = best_side[ua] != best_side[ub]
    cut_eids = eids[cross]
    return chart_faces[~best_side], chart_faces[best_side], cut_eids



# ---------------------------------------------------------------- FYM-U2: defect detection + repair of one chart

def _single_triangle_uv(V: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Isometric 2D layout (3,2) of one 3D triangle."""
    a, b, c = V[tri[0]], V[tri[1]], V[tri[2]]
    e1 = b - a
    l1 = float(np.linalg.norm(e1))
    x = e1 / max(l1, 1e-300)
    e2 = c - a
    cx = float(e2 @ x)
    cy = float(np.linalg.norm(e2 - cx * x))
    return np.array([[0.0, 0.0], [l1, 0.0], [cx, cy]])


def chart_defect_faces(F_sub: np.ndarray, uv_c: np.ndarray, res: int = 1024) -> np.ndarray:
    """Faces of ONE chart that make its UV layout invalid: self-overlap (raster + exact adjacent-interior test) or strict flips.

    The chart is normalised into [0, 1]^2 by its longest side before rasterising at `res`, so the test is
    scale free; the same raster rule is used by the global evaluator (uv_overlap.measure_uv_overlap). In addition,
    every UV-adjacent face pair inside the chart is checked with the exact 2D interior-intersection test so thin
    overlapping slivers that fall between pixel centres at chart-normalised phase cannot survive into global packing.
    """
    from uv_overlap import _EPS, _interiors_intersect, measure_uv_overlap, strict_flipped_faces, uv_adjacent_pairs

    n = len(F_sub)
    if n < 2:
        return np.zeros(n, dtype=bool)
    p = uv_c.reshape(-1, 2)
    mn = p.min(axis=0)
    ext = max(float((p.max(axis=0) - mn).max()), 1e-18)
    uvn = (uv_c - mn[None, None, :]) / ext * 0.999 + 0.0005
    m = measure_uv_overlap(F_sub, uvn, res)
    bad = m["faces_unintended"].copy()
    adj = uv_adjacent_pairs(F_sub, uvn)
    if len(adj) > 0:
        a = adj // n
        b = adj % n
        hit = _interiors_intersect(uvn[a], uvn[b], _EPS)
        if hit.any():
            bad[a[hit]] = True
            bad[b[hit]] = True
    # a chart that is UV-continuous must be consistently oriented (strict flip rule); region = whole chart
    bad |= strict_flipped_faces(uv_c, np.zeros(n, dtype=np.int64))
    return bad

# ---------------------------------------------------------------- full chart unwrap pipeline

def unwrap_all_charts(
    V: np.ndarray,
    F: np.ndarray,
    topo: dict[str, Any],
    struct_info: dict[str, Any],
    max_area_p95: float = 2.6,
    max_angle_mean: float = 1.65,
    max_flip_frac: float = 0.02,
    max_split_depth: int = 4,
    max_repair_depth: int = 8,
    area_relax_iters: int = 0,
    area_relax_angle_cap: float = 1.35,
) -> dict[str, Any]:
    """Cut charts to disks and unwrap each chart (analytic where found, LSCM/SLIM + stretch split elsewhere)."""
    seam_mask = struct_info["seam_mask"].copy()
    seam_tag = struct_info["seam_tag"].copy()
    edge_cut_weight = struct_info["edge_cut_weight"]
    protected_v = struct_info["protected_v"]
    pre_lab = struct_info["pre_chart_labels"]
    pre_prim = struct_info["pre_chart_prim_info"]

    # Initial charts after all structural + cylinder-hidden + symmetry seams
    n_init, chart_lab = chart_components_from_seams(F, topo, seam_mask)
    _, fa_all = face_normals_areas(V, F)

    # Queue of (face_ids, prim_hint, depth)
    queue: list[tuple[np.ndarray, dict[str, Any], int]] = []
    for cid in range(n_init):
        fids = np.nonzero(chart_lab == cid)[0]
        if len(fids) == 0:
            continue
        # Inherit primitive hint from dominant pre_chart
        dom_pre = int(np.bincount(pre_lab[fids]).argmax())
        prim = pre_prim.get(dom_pre, {"kind": "organic"})
        queue.append((fids, prim, 0))

    charts: list[ChartUV] = []
    n_splits = 0

    n_repair_splits = 0
    n_repair_carved_faces = 0

    def emit_islands(ids: np.ndarray, uvs: np.ndarray, kind: str) -> None:
        """Append `ids` as charts, one per UV island (a chart must be ONE island so the packer pads every island)."""
        from uv_overlap import uv_adjacent_pairs

        n = len(ids)
        p_uv = uvs.reshape(-1, 2)
        ext = float((p_uv.max(axis=0) - p_uv.min(axis=0)).max()) if len(p_uv) else 1.0
        adj = uv_adjacent_pairs(F[ids], uvs, tol=max(1e-6 * ext, 1e-12))
        if len(adj) and n > 1:
            nc, isl = connected_components(
                coo_matrix((np.ones(len(adj), dtype=np.int8), (adj // n, adj % n)), shape=(n, n)), directed=False,
            )
        else:
            nc, isl = n, np.arange(n)
        for k in range(nc):
            sel = np.nonzero(isl == k)[0]
            if len(sel) == 0:
                continue
            sub_ids = ids[sel]
            sub_uv = uvs[sel]
            kd = triangle_uv_distortion(V, F[sub_ids], sub_uv)
            charts.append(ChartUV(
                chart_id=len(charts), face_ids=sub_ids, uv_corners=sub_uv, kind=kind,
                area_3d=float(fa_all[sub_ids].sum()), angle_dist_mean=kd["angle_dist_mean"],
                area_dist_p95=kd["area_dist_p95"], flip_frac=kd["flip_frac"],
            ))

    def accept_chart(fids: np.ndarray, uv_c: np.ndarray, kind: str, d: dict[str, Any], depth: int) -> None:
        """Append the chart, or repair it first when its UV layout self-overlaps or has strict flips (FYM-U2)."""
        nonlocal n_splits, n_repair_splits, n_repair_carved_faces
        bad = chart_defect_faces(F[fids], uv_c)
        if bad.any():
            few = int(bad.sum()) <= max(8, min(32, int(0.005 * len(fids))))  # a handful of faces: carving beats cutting the chart in two
            if (not few) and depth < max_repair_depth and len(fids) >= 8:
                fa_sub, fb_sub, cut_eids = _weighted_bisect_chart(V, F, fids, topo, edge_cut_weight, seam_mask)
                if len(fa_sub) >= 1 and len(fb_sub) >= 1 and len(cut_eids) > 0:
                    new_e = cut_eids[~seam_mask[cut_eids]]
                    seam_mask[new_e] = True
                    seam_tag[new_e] = "repair_split"
                    n_repair_splits += 1
                    queue.append((fa_sub, {"kind": "organic"}, depth + 1))
                    queue.append((fb_sub, {"kind": "organic"}, depth + 1))
                    return
            # last resort: implicated faces become single-triangle charts, the rest keeps its (valid) layout
            fe = topo["face_edges"][fids[bad]].ravel()
            new_e = fe[~seam_mask[fe]]
            seam_mask[new_e] = True
            seam_tag[new_e] = "repair_carve"
            n_repair_carved_faces += int(bad.sum())
            for fi in np.nonzero(bad)[0]:
                gf = int(fids[fi])
                tri_uv = _single_triangle_uv(V, F[gf])
                dd = triangle_uv_distortion(V, F[gf : gf + 1], tri_uv[None])
                charts.append(ChartUV(
                    chart_id=len(charts), face_ids=np.array([gf], dtype=np.int64), uv_corners=tri_uv[None],
                    kind="triangle", area_3d=float(fa_all[gf]), angle_dist_mean=dd["angle_dist_mean"],
                    area_dist_p95=dd["area_dist_p95"], flip_frac=dd["flip_frac"],
                ))
            keep_ids = fids[~bad]
            if len(keep_ids) > 0:
                emit_islands(keep_ids, uv_c[~bad], kind)
            return
        emit_islands(fids, uv_c, kind)

    while queue:
        fids, prim, depth = queue.pop(0)
        if len(fids) == 0:
            continue
        F_sub = F[fids]

        # 1. Try exact analytic unwrap first (plane / cylinder / cone / revolve)
        uv_c, kind = _try_analytic_unwrap(V, F_sub, prim)
        if uv_c is not None:
            d = triangle_uv_distortion(V, F_sub, uv_c)
            accept_chart(fids, uv_c, kind, d, depth)
            continue

        # 2. Ensure topological disk using visibility+colour+landmark weighted cuts
        added_disk = ensure_disk_cut_edges(
            V, F, edge_cut_weight, seam_mask, topo, fids, protected_v_mask=protected_v,
        )
        if np.any(added_disk):
            new_e = added_disk & (~seam_mask)
            seam_mask |= new_e
            # Tag as ring_spoke if protected vertices exist, else hidden_disk_cut
            tag_name = "ring_spoke" if np.any(protected_v) else "hidden_disk_cut"
            seam_tag[new_e] = tag_name

        # Check if disk cut disconnected the chart into multiple components (rare, handle cleanly!)
        V_l, F_l, _l2g = extract_chart_submesh_split(V, F, fids, seam_mask, topo)
        # Verify face-connectedness inside (V_l, F_l)
        topo_l = build_edge_topology(F_l)
        if len(F_l) > 1 and len(topo_l["interior_idx"]) > 0:
            r_l = np.concatenate([topo_l["interior_f0"], topo_l["interior_f1"]])
            c_l = np.concatenate([topo_l["interior_f1"], topo_l["interior_f0"]])
            nc_l, cl_l = connected_components(
                coo_matrix((np.ones(len(r_l), dtype=np.int8), (r_l, c_l)), shape=(len(F_l), len(F_l))),
                directed=False,
            )
            if nc_l > 1:
                for sub_c in range(nc_l):
                    sub_f = fids[cl_l == sub_c]
                    if len(sub_f) > 0:
                        queue.append((sub_f, {"kind": "organic"}, depth))
                continue

        # 3. Flatten with LSCM / SLIM
        uv_c, method = _lscm_or_slim_flatten(V_l, F_l)
        if uv_c is None:
            # Degenerate tiny patch fallback
            uv_c = np.zeros((len(fids), 3, 2), dtype=np.float64)
        if area_relax_iters > 0 and method != "plane" and len(F_l) >= 8:
            # FYM-U4: area-correcting relaxation after the conformal unroll (off by default)
            from uv_area_relax import relax_area
            uv_c = relax_area(V_l, F_l, uv_c, iters=area_relax_iters, angle_cap=area_relax_angle_cap)
        d = triangle_uv_distortion(V, F_sub, uv_c)

        # 4. PartUV-style distortion-bounded recursive split along hidden/colour-preferred cut!
        needs_split = (
            (d["flip_frac"] > max_flip_frac or d["area_dist_p95"] > max_area_p95 or d["angle_dist_mean"] > max_angle_mean)
            and len(fids) >= 24
            and depth < max_split_depth
        )
        if needs_split:
            fa_sub, fb_sub, cut_eids = _weighted_bisect_chart(V, F, fids, topo, edge_cut_weight, seam_mask)
            if len(fa_sub) >= 4 and len(fb_sub) >= 4 and len(cut_eids) > 0:
                new_e = cut_eids[~seam_mask[cut_eids]]
                seam_mask[new_e] = True
                seam_tag[new_e] = "stretch_split"
                n_splits += 1
                # Split may itself yield connected components -> queue both halves
                queue.append((fa_sub, {"kind": "organic"}, depth + 1))
                queue.append((fb_sub, {"kind": "organic"}, depth + 1))
                continue

        accept_chart(fids, uv_c, method, d, depth)

    # Build unified per-face chart_id array and per-face-corner uv array
    M = len(F)
    face_chart = np.full(M, -1, dtype=np.int64)
    uv_corners_all = np.zeros((M, 3, 2), dtype=np.float64)
    for c in charts:
        face_chart[c.face_ids] = c.chart_id
        uv_corners_all[c.face_ids] = c.uv_corners

    # Re-tag colour-coincident seams cleanly for reporting
    return {
        "charts": charts,
        "face_chart": face_chart,
        "uv_corners": uv_corners_all,
        "seam_mask": seam_mask,
        "seam_tag": seam_tag,
        "n_stretch_splits": n_splits,
        "n_repair_splits": n_repair_splits,
        "n_repair_carved_faces": n_repair_carved_faces,
    }
