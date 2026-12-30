"""PART B.2: Structure-driven seam placement (S2 primitives + visibility + rings + colour edges).

Reuses S2 widened detectors (`scripts/spikes/structure/widened.py`) for global symmetry,
component repetitions, surfaces of revolution, planar proxies, and per-component analytic fits,
and augments them with per-region cylinder/cone/plane fitting on single-component composite meshes.
Places seams along:
  (a) material & fitted structure-term boundaries,
  (b) hard creases (Rule R43),
  (c) least-visible generator on cylinders / cones / revolves / extrusion strips,
  (d) hidden back-of-head spoke preserving front ring-landmarks,
  (e) colour boundaries from Step 1 as strongly preferred seam locations.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from uv_common import (
    SEED,
    chart_components_from_seams,
    delta_e_lab,
    edge_dihedral_angles,
    edge_lengths,
    face_normals_areas,
    import_structure_module,
    srgb_to_lab,
)
from mesh_io import RichMesh, sample_base_color_at_points


# FYM-U2 (A2/A10): absolute gate on the WORST connected region of colour difference. Percentile gates cannot see a small
# painted logo (a 0.25 % patch is below p98 of the samples), so every face of the compared side is checked and the
# largest edge-connected set of faces with dE > GATE_REGION_DE is measured against the WHOLE surface area.
GATE_REGION_DE = 15.0            # dE above which a face counts as "colour differs"
GATE_REGION_MIN_AREA_FRAC = 0.0002  # a connected region of such faces larger than 0.02 % of the surface refuses the fold


def worst_colour_region(
    mesh: RichMesh, F_sub: np.ndarray, de_face: np.ndarray, V_override: np.ndarray | None = None,
) -> dict[str, float]:
    """Largest edge-connected region of faces with `de_face > GATE_REGION_DE`: area as a fraction of the whole mesh."""
    from uv_common import build_edge_topology

    _, fa_all = face_normals_areas(mesh.V, mesh.F)
    tot_surface = max(float(fa_all.sum()), 1e-18)
    hot = de_face > GATE_REGION_DE
    if not hot.any():
        return {"worst_region_area_frac": 0.0, "worst_region_mean_de": 0.0, "worst_region_faces": 0}
    V_use = mesh.V if V_override is None else V_override
    _, fa = face_normals_areas(V_use, F_sub)
    topo = build_edge_topology(F_sub)
    f0, f1 = topo["interior_f0"], topo["interior_f1"]
    k = hot[f0] & hot[f1]
    n = len(F_sub)
    A = coo_matrix((np.ones(int(k.sum()), dtype=np.int8), (f0[k], f1[k])), shape=(n, n))
    _, lab = connected_components(A, directed=False)
    lab_h = lab[hot]
    area_by = np.bincount(lab_h, weights=fa[hot])
    best = int(np.argmax(area_by))
    sel = hot & (lab == best)
    return {
        "worst_region_area_frac": float(area_by[best] / tot_surface),
        "worst_region_mean_de": float(de_face[sel].mean()),
        "worst_region_faces": int(sel.sum()),
    }


def _refine_large_faces_for_region_check(
    mesh: RichMesh, F_sub: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Subdivide only triangles larger than 2x GATE_REGION_MIN_AREA_FRAC so a small logo on a coarse textured
    triangle cannot miss face centroids. Returns `(V_ref, F_ref)` (unchanged when all faces are small)."""
    _, fa_all = face_normals_areas(mesh.V, mesh.F)
    tot_surface = max(float(fa_all.sum()), 1e-18)
    _, fa = face_normals_areas(mesh.V, F_sub)
    thresh = 2.0 * GATE_REGION_MIN_AREA_FRAC * tot_surface
    large_idx = np.nonzero(fa > thresh)[0]
    if len(large_idx) == 0:
        return mesh.V, F_sub
    small_F = F_sub[fa <= thresh]
    V_chunks = [mesh.V]
    F_chunks = [small_F] if len(small_F) > 0 else []
    v_off = len(mesh.V)
    for fi in large_idx:
        k = min(16, max(2, int(math.ceil(math.sqrt(float(fa[fi]) / max(GATE_REGION_MIN_AREA_FRAC * tot_surface, 1e-18))))))
        a, b, c = mesh.V[F_sub[fi, 0]], mesh.V[F_sub[fi, 1]], mesh.V[F_sub[fi, 2]]
        # Barycentric grid of (k+1)*(k+2)//2 vertices and k*k sub-triangles
        pts = []
        idx_map: dict[tuple[int, int], int] = {}
        for i in range(k + 1):
            for j in range(k + 1 - i):
                u_b = i / float(k)
                v_b = j / float(k)
                idx_map[(i, j)] = len(pts)
                pts.append((1.0 - u_b - v_b) * a + u_b * b + v_b * c)
        tris = []
        for i in range(k):
            for j in range(k - i):
                v00 = idx_map[(i, j)]
                v10 = idx_map[(i + 1, j)]
                v01 = idx_map[(i, j + 1)]
                tris.append([v00, v10, v01])
                if i + j + 1 < k:
                    v11 = idx_map[(i + 1, j + 1)]
                    tris.append([v10, v11, v01])
        V_chunks.append(np.asarray(pts, dtype=np.float64))
        F_chunks.append(np.asarray(tris, dtype=np.int64) + v_off)
        v_off += len(pts)
    return np.vstack(V_chunks), np.vstack(F_chunks)


def worst_colour_region_mapped(
    mesh: RichMesh, F_sub: np.ndarray, map_points_fn,
) -> dict[str, float]:
    """Evaluate `worst_colour_region` after refining any coarse faces so logos inside large triangles are sampled."""
    V_ref, F_ref = _refine_large_faces_for_region_check(mesh, F_sub)
    cen = V_ref[F_ref].mean(axis=1)
    cen_m = map_points_fn(cen)
    de_face = delta_e_lab(
        srgb_to_lab(sample_base_color_at_points(mesh, cen)),
        srgb_to_lab(sample_base_color_at_points(mesh, cen_m)),
    )
    return worst_colour_region(mesh, F_ref, de_face, V_override=V_ref)


def _region_verdict(reg: dict[str, float]) -> tuple[bool, str]:
    bad = reg["worst_region_area_frac"] > GATE_REGION_MIN_AREA_FRAC
    txt = (
        f"worst colour region {reg['worst_region_area_frac']*100:.3f}% of surface "
        f"({reg['worst_region_faces']} faces, mean dE {reg['worst_region_mean_de']:.0f}; limit "
        f"{GATE_REGION_MIN_AREA_FRAC*100:.3f}% above dE {GATE_REGION_DE:.0f})"
    )
    return (not bad), txt


# ---------------------------------------------------------------- texture symmetry pre-check

def evaluate_plane_texture_symmetry(
    mesh: RichMesh,
    p0: np.ndarray,
    normal: np.ndarray,
    face_mask: np.ndarray | None = None,
    n_samples: int = 3000,
) -> dict[str, Any]:
    """Compare original CIE Lab base colour between points on side + and their mirror on side -.

    Returns dict with accepted (bool), median_de, p90_de, frac_gt_20, reason.
    """
    if not mesh.has_texture:
        return {
            "checked_texture": False,
            "accepted": True,
            "median_de": 0.0,
            "p90_de": 0.0,
            "frac_gt_20": 0.0,
            "reason": "untextured (geometric symmetry only)",
        }

    p0 = np.asarray(p0, dtype=np.float64)
    n = np.asarray(normal, dtype=np.float64)
    n = n / max(float(np.linalg.norm(n)), 1e-12)

    F_use = mesh.F if face_mask is None else mesh.F[face_mask]
    if len(F_use) == 0:
        return {"checked_texture": True, "accepted": False, "median_de": 99.0, "p90_de": 99.0, "frac_gt_20": 1.0, "reason": "empty"}

    cen = mesh.V[F_use].mean(axis=1)
    side = (cen - p0) @ n
    # Sample only on positive side away from plane band (> 1% diag) so mirror comparison is genuine
    band = 0.012 * max(mesh.diag, 1e-9)
    pos_faces = np.nonzero(side > band)[0]
    if len(pos_faces) < 4:
        return {"checked_texture": True, "accepted": False, "median_de": 99.0, "p90_de": 99.0, "frac_gt_20": 1.0, "reason": "no off-plane faces"}

    F_pos = F_use[pos_faces]
    _, fa = face_normals_areas(mesh.V, F_pos)
    tot = float(fa.sum())
    if tot <= 1e-18:
        return {"checked_texture": True, "accepted": False, "median_de": 99.0, "p90_de": 99.0, "frac_gt_20": 1.0, "reason": "zero area"}

    rng = np.random.default_rng(SEED + 17)
    ns = min(n_samples, max(600, len(F_pos) * 2))
    cdf = np.cumsum(fa) / tot
    fi = np.minimum(np.searchsorted(cdf, rng.random(ns), side="right"), len(F_pos) - 1)
    r1 = np.sqrt(rng.random(ns))
    r2 = rng.random(ns)
    w0, w1, w2 = 1.0 - r1, r1 * (1.0 - r2), r1 * r2
    P_pos = w0[:, None] * mesh.V[F_pos[fi, 0]] + w1[:, None] * mesh.V[F_pos[fi, 1]] + w2[:, None] * mesh.V[F_pos[fi, 2]]
    # Reflect across plane
    d_signed = (P_pos - p0) @ n
    P_mir = P_pos - 2.0 * d_signed[:, None] * n[None, :]

    rgb_pos = sample_base_color_at_points(mesh, P_pos)
    rgb_mir = sample_base_color_at_points(mesh, P_mir)
    de = delta_e_lab(srgb_to_lab(rgb_pos), srgb_to_lab(rgb_mir))

    med = float(np.median(de))
    p90 = float(np.percentile(de, 90))
    p98 = float(np.percentile(de, 98))
    f20 = float((de > 20.0).mean())
    # Strict perceptual gate: p98 + frac>20 + worst connected region over EVERY face on the + side
    # (refining coarse triangles so small painted logos inside large triangles cannot dodge centroids).
    reg_faces = F_use[side > 1e-4 * max(mesh.diag, 1e-9)]
    if len(reg_faces) == 0:
        reg_faces = F_pos
    reg = worst_colour_region_mapped(
        mesh, reg_faces, lambda P: P - 2.0 * (((P - p0) @ n)[:, None] * n[None, :]),
    )
    region_ok, region_txt = _region_verdict(reg)
    pct_ok = (med <= 8.5) and (p90 <= 18.0) and (p98 <= 26.0) and (f20 <= 0.015)
    accepted = pct_ok and region_ok
    if accepted:
        reason = f"symmetric texture (med_dE={med:.1f}, p90={p90:.1f}, p98={p98:.1f}; {region_txt})"
    elif not region_ok:
        reason = f"REFUSED asymmetric texture: {region_txt}"
    else:
        reason = f"REFUSED asymmetric texture (med_dE={med:.1f}, p90={p90:.1f}, p98={p98:.1f}, >20dE={f20*100:.1f}%)"
    return {
        "checked_texture": True,
        "accepted": bool(accepted),
        "median_de": round(med, 2),
        "p90_de": round(p90, 2),
        "p98_de": round(p98, 2),
        "frac_gt_20": round(f20, 4),
        **{k: round(v, 6) if isinstance(v, float) else v for k, v in reg.items()},
        "reason": reason,
    }


def evaluate_transform_texture_congruence(
    mesh: RichMesh,
    proto_faces: np.ndarray,
    inst_faces: np.ndarray,
    T_proto_to_inst: np.ndarray,
    n_samples: int = 1200,
) -> dict[str, Any]:
    """Compare original CIE Lab base colour between a repeated component instance and its prototype."""
    if not mesh.has_texture:
        return {
            "checked_texture": False,
            "accepted": True,
            "median_de": 0.0,
            "p90_de": 0.0,
            "frac_gt_20": 0.0,
            "reason": "untextured (geometric repetition only)",
        }

    F_p = mesh.F[proto_faces]
    _, fa = face_normals_areas(mesh.V, F_p)
    tot = float(fa.sum())
    if tot <= 1e-18:
        return {"checked_texture": True, "accepted": False, "median_de": 99.0, "p90_de": 99.0, "frac_gt_20": 1.0, "reason": "zero area"}

    rng = np.random.default_rng(SEED + 31)
    ns = min(n_samples, max(400, len(F_p) * 2))
    cdf = np.cumsum(fa) / tot
    fi = np.minimum(np.searchsorted(cdf, rng.random(ns), side="right"), len(F_p) - 1)
    r1 = np.sqrt(rng.random(ns))
    r2 = rng.random(ns)
    w0, w1, w2 = 1.0 - r1, r1 * (1.0 - r2), r1 * r2
    P_p = w0[:, None] * mesh.V[F_p[fi, 0]] + w1[:, None] * mesh.V[F_p[fi, 1]] + w2[:, None] * mesh.V[F_p[fi, 2]]

    T = np.asarray(T_proto_to_inst, dtype=np.float64)
    P_i = (P_p @ T[:3, :3].T) + T[:3, 3]

    rgb_p = sample_base_color_at_points(mesh, P_p)
    rgb_i = sample_base_color_at_points(mesh, P_i)
    de = delta_e_lab(srgb_to_lab(rgb_p), srgb_to_lab(rgb_i))

    med = float(np.median(de))
    p90 = float(np.percentile(de, 90))
    p98 = float(np.percentile(de, 98))
    f20 = float((de > 20.0).mean())
    reg = worst_colour_region_mapped(mesh, F_p, lambda P: (P @ T[:3, :3].T) + T[:3, 3])
    region_ok, region_txt = _region_verdict(reg)
    pct_ok = (med <= 9.5) and (p90 <= 20.0) and (p98 <= 28.0) and (f20 <= 0.03)
    accepted = pct_ok and region_ok
    if accepted:
        reason = f"congruent texture (med_dE={med:.1f}, p90={p90:.1f}, p98={p98:.1f}; {region_txt})"
    elif not region_ok:
        reason = f"REFUSED distinct texture: {region_txt}"
    else:
        reason = f"REFUSED distinct texture (med_dE={med:.1f}, p90={p90:.1f}, p98={p98:.1f}, >20dE={f20*100:.1f}%)"
    return {
        "checked_texture": True,
        "accepted": bool(accepted),
        "median_de": round(med, 2),
        "p90_de": round(p90, 2),
        "p98_de": round(p98, 2),
        "frac_gt_20": round(f20, 4),
        **{k: round(v, 6) if isinstance(v, float) else v for k, v in reg.items()},
        "reason": reason,
    }


# ---------------------------------------------------------------- per-region primitive classification

def _fit_plane_region(V: np.ndarray, F_sub: np.ndarray, diag: float) -> dict[str, Any] | None:
    """Check whether a face region is accurately planar -> return orthonormal frame (origin, u, v, n)."""
    if len(F_sub) < 1:
        return None
    fn, fa = face_normals_areas(V, F_sub)
    tot = float(fa.sum())
    if tot <= 1e-18:
        return None
    n = (fn * fa[:, None]).sum(axis=0)
    nl = float(np.linalg.norm(n))
    if nl < 1e-9:
        return None
    n /= nl
    # Check normal alignment across faces (p90 angle <= 10 deg and all <= 28 deg)
    dots = np.clip(fn @ n, -1.0, 1.0)
    angs = np.degrees(np.arccos(dots))
    # Weighted p90
    if float(np.percentile(angs, 90)) > 9.0 or float(angs.max()) > 32.0:
        return None
    u_verts = np.unique(F_sub.ravel())
    pts = V[u_verts]
    origin = pts.mean(axis=0)
    dist = np.abs((pts - origin) @ n)
    if float(np.percentile(dist, 95)) > 0.012 * max(diag, 1e-9):
        return None
    # Orthonormal basis in plane aligned to principal axis of points (gives axis-aligned rectangles!)
    X = pts - origin
    X_proj = X - ((X @ n)[:, None] * n[None, :])
    cov = (X_proj.T @ X_proj) / max(1, len(X_proj))
    evals, evecs = np.linalg.eigh(cov)
    u = evecs[:, 2]
    u = u - (u @ n) * n
    ul = float(np.linalg.norm(u))
    if ul < 1e-9:
        ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = np.cross(n, ref)
        u /= np.linalg.norm(u)
    else:
        u /= ul
    v = np.cross(n, u)
    v /= np.linalg.norm(v)
    return {"kind": "plane", "origin": origin, "u": u, "v": v, "n": n}


def _fit_cylinder_or_cone_region(V: np.ndarray, F_sub: np.ndarray, diag: float) -> dict[str, Any] | None:
    """Check whether a non-planar curved region is a cylinder or cone (for exact strip/sector unwrap)."""
    if len(F_sub) < 12:
        return None
    fn, fa = face_normals_areas(V, F_sub)
    tot = float(fa.sum())
    if tot <= 1e-18:
        return None
    cen = V[F_sub].mean(axis=1)
    # Normal covariance: cylinder/cone normals lie on a circle orthogonal to axis (smallest eigenvector of N^T W N)
    w = fa / tot
    # Center normals? For a cylinder, mean normal ~ 0 if full wrap, or lies in equatorial plane -> check raw & centered!
    n_mean = (fn * w[:, None]).sum(axis=0)
    cov_raw = (fn * w[:, None]).T @ fn
    cov_cen = ((fn - n_mean) * w[:, None]).T @ (fn - n_mean)

    best_fit: dict[str, Any] | None = None
    best_err = float("inf")
    u_verts = np.unique(F_sub.ravel())
    pts_v = V[u_verts]

    for cov in (cov_raw, cov_cen):
        evals, evecs = np.linalg.eigh(cov)
        axis = evecs[:, 0]
        axis /= max(float(np.linalg.norm(axis)), 1e-12)

        # Check normals have near-constant angle with axis (90 deg = cylinder, other constant = cone)
        cos_a = fn @ axis
        # Exclude possible tiny cap slivers; require 90% of faces to follow constant cone/cyl angle
        med_cos = float(np.median(cos_a))
        cos_dev = np.abs(cos_a - med_cos)
        if float(np.percentile(cos_dev, 90)) > 0.14:  # ~8 deg tolerance
            continue

        # Orthonormal frame perpendicular to axis
        ref = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = np.cross(axis, ref)
        u /= np.linalg.norm(u)
        v = np.cross(axis, u)

        # Estimate axis point p0 by normal-line intersection in (u, v) plane
        px = cen @ u
        py = cen @ v
        nx = fn @ u
        ny = fn @ v
        n2_len = np.hypot(nx, ny)
        good = n2_len > 0.25
        if good.sum() < 10:
            continue
        nx_u = nx[good] / n2_len[good]
        ny_u = ny[good] / n2_len[good]
        # Line through (px, py) with direction (nx_u, ny_u): (-ny_u, nx_u) . (c - p) = 0
        A = np.column_stack([-ny_u, nx_u])
        b = -ny_u * px[good] + nx_u * py[good]
        W_sq = np.sqrt(w[good])
        try:
            sol, _, _, _ = np.linalg.lstsq(A * W_sq[:, None], b * W_sq, rcond=None)
        except Exception:
            continue
        cx, cy = float(sol[0]), float(sol[1])
        p0 = cx * u + cy * v + float(np.median(cen @ axis)) * axis

        # Measure radial coordinates vs axial z on all region vertices
        rel = pts_v - p0
        z = rel @ axis
        r = np.hypot(rel @ u, rel @ v)
        r_med = float(np.median(r))
        z_span = float(z.max() - z.min())
        if r_med < 1e-5 * diag or z_span < 1e-4 * diag:
            continue

        # Check angular span (must actually curve >= 40 deg; nearly flat strip stays planar/LSCM)
        ang = np.arctan2(rel @ v, rel @ u)
        # Angular coverage via sorted gaps
        ang_s = np.sort(ang)
        gaps = np.diff(np.append(ang_s, ang_s[0] + 2.0 * np.pi))
        ang_span = 2.0 * np.pi - float(gaps.max())
        if ang_span < math.radians(40.0):
            continue

        # Test cylinder: r(z) == const
        cyl_err = float(np.percentile(np.abs(r - r_med), 95)) / max(r_med, 0.05 * diag)
        if abs(med_cos) < 0.14 and cyl_err < 0.045 and cyl_err < best_err:
            # Verify radial normals point consistently outward or inward
            rel_f = cen - p0
            rad_f = rel_f - (rel_f @ axis)[:, None] * axis[None, :]
            rad_f /= np.maximum(np.linalg.norm(rad_f, axis=1, keepdims=True), 1e-12)
            orient_sign = 1.0 if float(np.median(np.sum(fn * rad_f, axis=1))) >= 0 else -1.0
            best_err = cyl_err
            best_fit = {
                "kind": "cylinder",
                "p0": p0,
                "axis": axis,
                "u": u,
                "v": v,
                "radius": r_med,
                "ang_span": ang_span,
                "orient_sign": orient_sign,
                "err": cyl_err,
            }
            continue

        # Test cone: linear r(z) = slope * z + r0
        slope, r0 = np.polyfit(z, r, 1)
        r_pred = slope * z + r0
        cone_err = float(np.percentile(np.abs(r - r_pred), 95)) / max(r_med, 0.05 * diag)
        if abs(slope) >= 0.08 and abs(slope) <= 4.0 and cone_err < 0.045 and cone_err < best_err:
            best_err = cone_err
            best_fit = {
                "kind": "cone",
                "p0": p0,
                "axis": axis,
                "u": u,
                "v": v,
                "slope": float(slope),
                "r0": float(r0),
                "r_med": r_med,
                "ang_span": ang_span,
                "err": cone_err,
            }

    return best_fit


def find_least_visible_azimuth(
    V: np.ndarray,
    F_sub: np.ndarray,
    face_vis: np.ndarray,
    p0: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    color_edge_mid_ang: np.ndarray | None = None,
    n_bins: int = 36,
) -> float:
    """Pick the azimuth angle theta in [-pi, pi) with lowest area-weighted visibility (and colour-edge bonus)."""
    _, fa = face_normals_areas(V, F_sub)
    cen = V[F_sub].mean(axis=1)
    rel = cen - p0
    ang = np.arctan2(rel @ v, rel @ u)  # [-pi, pi)

    bins = np.floor(((ang + np.pi) / (2.0 * np.pi)) * n_bins).astype(np.int64) % n_bins
    vis_sum = np.zeros(n_bins, dtype=np.float64)
    area_sum = np.zeros(n_bins, dtype=np.float64)
    np.add.at(vis_sum, bins, face_vis * fa)
    np.add.at(area_sum, bins, fa)

    occupied = area_sum > 1e-18
    if not np.any(occupied):
        return -np.pi
    # If there is an open angular gap (partial cylinder), place seam right in the gap so NO cut is needed!
    if not np.all(occupied):
        empty = np.nonzero(~occupied)[0]
        # Pick center of largest empty angular run
        best_run = []
        cur_run = [int(empty[0])]
        for b in empty[1:]:
            if int(b) == cur_run[-1] + 1:
                cur_run.append(int(b))
            else:
                if len(cur_run) > len(best_run):
                    best_run = cur_run
                cur_run = [int(b)]
        if len(cur_run) > len(best_run):
            best_run = cur_run
        mid_b = best_run[len(best_run) // 2]
        return -np.pi + (mid_b + 0.5) * (2.0 * np.pi / n_bins)

    mean_vis = vis_sum / np.maximum(area_sum, 1e-18)
    # Circular smoothing (3-bin window) so seam sits in a genuinely hidden region, not a 1-face dip
    sm_vis = 0.25 * np.roll(mean_vis, -1) + 0.50 * mean_vis + 0.25 * np.roll(mean_vis, 1)

    score = sm_vis.copy()
    if color_edge_mid_ang is not None and len(color_edge_mid_ang) > 0:
        cbins = np.floor(((color_edge_mid_ang + np.pi) / (2.0 * np.pi)) * n_bins).astype(np.int64) % n_bins
        chist = np.bincount(cbins, minlength=n_bins).astype(np.float64)
        if chist.max() > 0:
            score -= 0.25 * (chist / chist.max())

    best_b = int(np.argmin(score))
    return -np.pi + (best_b + 0.5) * (2.0 * np.pi / n_bins)


# ---------------------------------------------------------------- main structure & seam builder

def analyze_structure_and_seams(
    mesh: RichMesh,
    topo: dict[str, Any],
    face_vis: np.ndarray,
    tex_info: dict[str, Any],
    ring_landmarks: list[dict[str, Any]] | None = None,
    fold: bool = False,
) -> dict[str, Any]:
    """Run S2 structure analysis and build the visibility/colour/structure-guided seam set.

    Symmetry-plane folding cuts and symmetry/repetition congruence checks are gated behind the
    opt-in `fold` flag (default False), so the default output has zero folding-only cuts.
    """
    widened = import_structure_module("widened")
    V, F = mesh.V, mesh.F
    M = len(F)
    E = len(topo["edges"])
    diag = max(mesh.diag, 1e-9)
    ii = topo["interior_idx"]
    f0 = topo["interior_f0"]
    f1 = topo["interior_f1"]
    elen = edge_lengths(V, topo["edges"])
    dihed = edge_dihedral_angles(V, F, topo)
    _, fa = face_normals_areas(V, F)
    tot_area = max(float(fa.sum()), 1e-18)

    # 1. Connected components and S2 planar proxies
    nc, comp_lab = widened.mesh_components(V, F)

    # Estimate mesh edge spacing h for planar proxy detector
    h_med = float(np.median(elen)) if E > 0 else 0.01 * diag
    planar_info = widened.detect_planar_proxies(V, F, np.ones(M, dtype=bool), diag, h_med)
    planar_area_share = float(planar_info.get("planar_area_share", 0.0))

    flat_dihed_share = float((dihed[ii] < 2.0).mean()) if len(ii) > 0 else 0.0
    sharp_crease_share = float((dihed[ii] >= 35.0).mean()) if len(ii) > 0 else 0.0
    is_structured = (planar_area_share >= 0.12) or (sharp_crease_share >= 0.06) or (nc >= 3)

    # 2. Per-component analytic fitting (S2 widened: box / sphere / cyl / cone / extrusion / revolve)
    comp_fits: dict[int, dict[str, Any]] = {}
    comp_areas = np.bincount(comp_lab, weights=fa, minlength=nc) if M > 0 else np.zeros(0)
    for cid in range(nc):
        cmask = comp_lab == cid
        nf_c = int(cmask.sum())
        if nf_c < 12 or comp_areas[cid] < 0.002 * tot_area:
            continue
        Vc, Fc = widened.extract_submesh(V, F, cmask)
        try:
            fit = widened.fit_component_analytic(Vc, Fc, diag)
            if fit is not None:
                comp_fits[cid] = fit
        except Exception:
            pass

    # 3 & 4. Opt-in folding discovery: texture-checked symmetry planes and repetition groups.
    # Skipped entirely when fold=False so no folding-only cuts or texel-sharing candidates are emitted.
    sym_planes_checked: list[dict[str, Any]] = []
    accepted_sym_planes: list[dict[str, Any]] = []
    rep_groups_checked: list[dict[str, Any]] = []
    if fold:
        sym_raw = widened.detect_global_symmetry(V, F, diag)
        rep_raw = widened.detect_repetitions(V, F, comp_lab, diag) if nc >= 2 else {"groups": [], "n_groups": 0, "n_repeated_comps": 0}

        for pl in sym_raw.get("planes", []):
            p0 = np.asarray(pl["point"], dtype=np.float64)
            n = np.asarray(pl["normal"], dtype=np.float64)
            tchk = evaluate_plane_texture_symmetry(mesh, p0, n)
            entry = {**pl, "texture_check": tchk}
            sym_planes_checked.append(entry)
            if tchk["accepted"]:
                accepted_sym_planes.append(entry)

        for grp in rep_raw.get("groups", []):
            proto_c = int(grp["proto_comp"])
            proto_f = np.nonzero(comp_lab == proto_c)[0]
            checked_insts = []
            for inst in grp.get("instances", []):
                ic = int(inst["comp"])
                if ic == proto_c:
                    checked_insts.append({**inst, "texture_check": {"checked_texture": mesh.has_texture, "accepted": True, "median_de": 0.0, "p90_de": 0.0, "reason": "canonical prototype"}})
                    continue
                inst_f = np.nonzero(comp_lab == ic)[0]
                T = np.asarray(inst["T"], dtype=np.float64)
                tchk = evaluate_transform_texture_congruence(mesh, proto_f, inst_f, T)
                checked_insts.append({**inst, "texture_check": tchk})
            n_acc = sum(1 for x in checked_insts if x["texture_check"]["accepted"])
            rep_groups_checked.append({
                **grp,
                "instances": checked_insts,
                "n_accepted": n_acc,
                "n_refused": len(checked_insts) - n_acc,
            })

    # 5. Build initial structural seams: (a) materials, (b) hard creases, (c) symmetry plane (only if fold=True)
    seam_mask = np.zeros(E, dtype=bool)
    seam_tag = np.full(E, "", dtype=object)

    # (a) Material boundaries
    mat_mask = tex_info["material_edge_mask"]
    seam_mask |= mat_mask
    seam_tag[mat_mask] = "material"

    # (b) Hard geometric creases: 50 deg on structured/CAD so 8-16 sided cylinders/wheels stay intact
    # curved surfaces (only true 60-90 deg corners/caps cut), 65 deg on smooth organic/scans!
    crease_deg = 50.0 if is_structured else 65.0
    if len(ii) > 0:
        cr_e = ii[dihed[ii] >= crease_deg]
        new_cr = cr_e[~seam_mask[cr_e]]
        seam_mask[new_cr] = True
        seam_tag[new_cr] = "crease"

    # Also mark boundaries of large coplanar regions (>= 2% surface area) when planar_area_share >= 0.30!
    # Directly detects coplanar connected face regions (dihedral <= 10 deg, same material), then runs
    # VSA-style normal-similarity flood-fill across narrow 1-voxel chamfer/bevel ridges so rounded/voxel
    # CAD primitives (box_boss, l_extrusion) snap cleanly to the ridge without thin spider-bevel shards!
    if planar_area_share >= 0.30 and len(ii) > 0:
        fn_all, _ = face_normals_areas(V, F)
        same_m = mesh.face_mat[f0] == mesh.face_mat[f1]
        coplanar_e = same_m & (dihed[ii] <= 10.0)
        if np.any(coplanar_e):
            r_c = np.concatenate([f0[coplanar_e], f1[coplanar_e]])
            c_c = np.concatenate([f1[coplanar_e], f0[coplanar_e]])
            n_pl, pl_lab = connected_components(
                coo_matrix((np.ones(len(r_c), dtype=np.int8), (r_c, c_c)), shape=(M, M)),
                directed=False,
            )
            pl_area = np.bincount(pl_lab, weights=fa, minlength=n_pl)
            plane_face_id = np.full(M, -1, dtype=np.int64)
            plane_normals: dict[int, np.ndarray] = {}
            for pi in np.nonzero(pl_area >= 0.02 * tot_area)[0]:
                pf = np.nonzero(pl_lab == pi)[0]
                mn = (fn_all[pf] * fa[pf, None]).sum(axis=0)
                mnl = float(np.linalg.norm(mn))
                if mnl > 1e-9 and float(np.average(fn_all[pf] @ (mn / mnl), weights=fa[pf])) >= 0.985:
                    plane_face_id[pf] = int(pi)
                    plane_normals[int(pi)] = mn / mnl

            # Grow planar labels across narrow bevel/chamfer bands (up to 3 rings) to absorb 1-voxel ridge faces
            # into whichever adjacent plane best matches their face normal (dot >= 0.72, i.e., <= 44 deg)!
            if plane_normals:
                for _grow in range(3):
                    un = plane_face_id < 0
                    if not np.any(un):
                        break
                    # Check interior same-material edges linking an unassigned face to an assigned planar face
                    cand_a = same_m & (plane_face_id[f0] >= 0) & (plane_face_id[f1] < 0)
                    cand_b = same_m & (plane_face_id[f1] >= 0) & (plane_face_id[f0] < 0)
                    if not (np.any(cand_a) or np.any(cand_b)):
                        break
                    best_score: dict[int, tuple[float, int]] = {}
                    for k in np.nonzero(cand_a)[0]:
                        uf = int(f1[k])
                        pid = int(plane_face_id[f0[k]])
                        sc = float(fn_all[uf] @ plane_normals[pid])
                        if sc >= 0.70 and (uf not in best_score or sc > best_score[uf][0]):
                            best_score[uf] = (sc, pid)
                    for k in np.nonzero(cand_b)[0]:
                        uf = int(f0[k])
                        pid = int(plane_face_id[f1[k]])
                        sc = float(fn_all[uf] @ plane_normals[pid])
                        if sc >= 0.70 and (uf not in best_score or sc > best_score[uf][0]):
                            best_score[uf] = (sc, pid)
                    if not best_score:
                        break
                    for uf, (_sc, pid) in best_score.items():
                        plane_face_id[uf] = pid

            pb = (plane_face_id[f0] != plane_face_id[f1]) & ((plane_face_id[f0] >= 0) | (plane_face_id[f1] >= 0))
            pb_e = ii[pb]
            new_pb = pb_e[~seam_mask[pb_e]]
            seam_mask[new_pb] = True
            seam_tag[new_pb] = "term_boundary"

    # Prune dangling crease-only edges (degree-1 open spurs that do not separate charts!)
    if np.any(seam_mask):
        for _ in range(4):
            sm_idx = np.nonzero(seam_mask)[0]
            se = topo["edges"][sm_idx]
            vdeg = np.bincount(se.ravel(), minlength=len(V))
            # A vertex on an open mesh boundary is NOT dangling
            if len(topo["boundary_idx"]) > 0:
                be = topo["edges"][topo["boundary_idx"]]
                vdeg[be.ravel()] += 2
            dangling = (vdeg[se[:, 0]] <= 1) | (vdeg[se[:, 1]] <= 1)
            # Only prune pure crease spurs (keep material / symmetry / term edges)
            can_prune = dangling & (seam_tag[sm_idx] == "crease")
            if not np.any(can_prune):
                break
            seam_mask[sm_idx[can_prune]] = False
            seam_tag[sm_idx[can_prune]] = ""

    # Consolidate tiny micro-shards (< 0.25% total area and < 28 faces) created by stray fillet/chamfer
    # crease edges back into their largest same-material neighbour across the lowest-dihedral edge!
    if len(ii) > 0:
        for _merge_pass in range(3):
            n_tmp, cl_tmp = chart_components_from_seams(F, topo, seam_mask)
            if n_tmp <= 8:
                break
            c_area = np.bincount(cl_tmp, weights=fa, minlength=n_tmp)
            c_cnt = np.bincount(cl_tmp, minlength=n_tmp)
            tiny = (c_area < 0.0025 * tot_area) & (c_cnt < 28)
            if not np.any(tiny):
                break
            best_edge_for_c: dict[int, tuple[float, int]] = {}
            seam_ii = np.nonzero(seam_mask[ii] & (mesh.face_mat[f0] == mesh.face_mat[f1]))[0]
            for k in seam_ii:
                e = int(ii[k])
                if seam_tag[e] in ("material", "symmetry_fold"):
                    continue
                ca, cb = int(cl_tmp[f0[k]]), int(cl_tmp[f1[k]])
                if ca == cb:
                    continue
                ang_e = float(dihed[e])
                if tiny[ca] and (not tiny[cb] or c_area[cb] >= c_area[ca]):
                    prev = best_edge_for_c.get(ca)
                    if prev is None or ang_e < prev[0]:
                        best_edge_for_c[ca] = (ang_e, e)
                if tiny[cb] and (not tiny[ca] or c_area[ca] >= c_area[cb]):
                    prev = best_edge_for_c.get(cb)
                    if prev is None or ang_e < prev[0]:
                        best_edge_for_c[cb] = (ang_e, e)
            if not best_edge_for_c:
                break
            unmark_pairs: set[tuple[int, int]] = set()
            e_to_k = {int(ii[k]): k for k in seam_ii}
            for tc, (_ang, e) in best_edge_for_c.items():
                k = e_to_k[e]
                ca, cb = int(cl_tmp[f0[k]]), int(cl_tmp[f1[k]])
                unmark_pairs.add((min(ca, cb), max(ca, cb)))
            for k in seam_ii:
                ca, cb = int(cl_tmp[f0[k]]), int(cl_tmp[f1[k]])
                if (min(ca, cb), max(ca, cb)) in unmark_pairs:
                    e = int(ii[k])
                    seam_mask[e] = False
                    seam_tag[e] = ""

    # (c) Symmetry plane cut (opt-in: ONLY when fold=True and global bilateral symmetry passed texture check!)
    # Use at most 1 primary symmetry plane on organic/face meshes, up to 2 on pure untextured CAD (e.g. gopro_clamp!)
    active_sym_planes: list[dict[str, Any]] = []
    if fold and accepted_sym_planes:
        max_planes = 2 if (not mesh.has_texture and planar_area_share >= 0.25) else 1
        # Wait: on multi-part textured assemblies where repetition handles most reuse, check if sym plane cuts across a clean mesh
        for pl in accepted_sym_planes[:max_planes]:
            p0 = np.asarray(pl["point"], dtype=np.float64)
            n = np.asarray(pl["normal"], dtype=np.float64)
            n /= max(float(np.linalg.norm(n)), 1e-12)
            cen = V[F].mean(axis=1)
            side = ((cen - p0) @ n) >= 0.0
            if len(ii) > 0:
                cross = side[f0] != side[f1]
                # Require BOTH vertices of the cut edge to lie close to the symmetry plane (prevents
                # sawtooth zigzag cuts across long diagonal CAD sliver triangles spanning the plane!)
                ev0 = topo["edges"][ii, 0]
                ev1 = topo["edges"][ii, 1]
                d0 = np.abs((V[ev0] - p0) @ n)
                d1 = np.abs((V[ev1] - p0) @ n)
                both_near = np.maximum(d0, d1) <= 0.028 * diag
                sym_e = ii[cross & both_near]
                if len(sym_e) > 0:
                    new_se = sym_e[~seam_mask[sym_e]]
                    seam_mask[new_se] = True
                    seam_tag[new_se] = "symmetry_fold"
            active_sym_planes.append(pl)

    # 6. Build ring-landmark protection mask (for faces / organic characters so seams avoid front eyes/nose/mouth)
    protected_v = np.zeros(len(V), dtype=bool)
    center = 0.5 * (V.min(0) + V.max(0))
    if ring_landmarks:
        front_pts = []
        for lm in ring_landmarks:
            # Protect central front features (eyes, mouth, nose, snout); ears sit at side where spoke can pass behind
            lname = str(lm.get("name", "")).lower()
            if any(k in lname for k in ("ear", "tail", "foot", "paw", "back")):
                continue
            pos = np.asarray(lm["pos_world"], dtype=np.float64)
            front_pts.append(pos)
            rad = float(lm.get("radius_norm", 0.06)) * diag * 1.9
            d = np.linalg.norm(V - pos[None, :], axis=1)
            protected_v |= d <= rad
        # Also protect the convex central facial oval connecting eyes, nose, and mouth (no seam across cheek/bridge!)
        if len(front_pts) >= 3:
            fp = np.asarray(front_pts, dtype=np.float64)
            f_cen = fp.mean(axis=0)
            f_rad = float(np.max(np.linalg.norm(fp - f_cen[None, :], axis=1))) * 1.15
            protected_v |= np.linalg.norm(V - f_cen[None, :], axis=1) <= f_rad

    # Also protect compact high-contrast colour landmarks on organic/smooth faces (e.g., spar3d_fox eyes/nose!)
    if not is_structured and tex_info["has_texture"] and not ring_landmarks:
        for lm in tex_info.get("color_landmarks", [])[:6]:
            if lm.get("is_color_only") and lm.get("area_share", 1.0) <= 0.03 and lm.get("delta_e", 0.0) >= 24.0:
                pos = np.asarray(lm["pos_world"], dtype=np.float64)
                rad = float(lm.get("radius_norm", 0.04)) * diag * 1.3
                d = np.linalg.norm(V - pos[None, :], axis=1)
                protected_v |= d <= rad

    # 7. Per-edge visibility + colour-preferred routing weight (for cylinder seams, disk cuts, stretch splits)
    edge_vis = np.full(E, 0.5, dtype=np.float64)
    if len(ii) > 0:
        edge_vis[ii] = 0.5 * (face_vis[f0] + face_vis[f1])
    bnd = topo["boundary_idx"]
    if len(bnd) > 0:
        # Use incident face visibility for boundary edges
        starts = topo["edge_starts"]
        flat_f = topo["edge_faces_flat"]
        edge_vis[bnd] = face_vis[flat_f[starts[bnd]]]

    col_mask = tex_info["color_edge_mask"]
    geom_cr = tex_info["geom_crease_mask"]
    edge_prot = protected_v[topo["edges"][:, 0]] | protected_v[topo["edges"][:, 1]]

    # Routing cost: strongly favors occluded edges, colour boundaries (invisible seams!), and creases
    edge_cut_weight = elen * (0.10 + 3.8 * (edge_vis ** 1.15))
    edge_cut_weight = np.where(col_mask, edge_cut_weight * 0.20, edge_cut_weight)
    edge_cut_weight = np.where(geom_cr, edge_cut_weight * 0.25, edge_cut_weight)
    edge_cut_weight = np.where(edge_prot, edge_cut_weight * 25.0, edge_cut_weight)
    edge_cut_weight = np.maximum(edge_cut_weight, 1e-12)

    # 8. Classify current pre-charts (separated by material + crease + term + sym seams) into analytic primitives
    # and add ONE least-visible longitudinal seam to each closed cylinder / cone / revolve chart!
    n_pre, pre_lab = chart_components_from_seams(F, topo, seam_mask)
    chart_prim_info: dict[int, dict[str, Any]] = {}
    n_analytic_plane = 0
    n_analytic_cyl = 0
    n_analytic_cone = 0
    n_analytic_revolve = 0

    for cid in range(n_pre):
        fids = np.nonzero(pre_lab == cid)[0]
        if len(fids) == 0:
            continue
        F_sub = F[fids]

        # Try exact planar fit first (box faces, extrusion caps, CAD flats -> 1.000 distortion!)
        pfit = _fit_plane_region(V, F_sub, diag)
        if pfit is not None:
            chart_prim_info[cid] = pfit
            n_analytic_plane += 1
            continue

        # Try cylinder / cone fit (cylindrical bosses, pipes, bottle walls, clamps!)
        cfit = _fit_cylinder_or_cone_region(V, F_sub, diag)
        if cfit is not None:
            # Find least-visible generator azimuth (with colour-boundary preference!)
            # Collect colour-edge midpoints inside this chart
            sub_e = np.unique(topo["face_edges"][fids].ravel())
            sub_col_e = sub_e[col_mask[sub_e]]
            col_ang = None
            if len(sub_col_e) > 0:
                emid = 0.5 * (V[topo["edges"][sub_col_e, 0]] + V[topo["edges"][sub_col_e, 1]])
                rel_c = emid - cfit["p0"]
                col_ang = np.arctan2(rel_c @ cfit["v"], rel_c @ cfit["u"])
            theta_seam = find_least_visible_azimuth(
                V, F_sub, face_vis[fids], cfit["p0"], cfit["u"], cfit["v"], color_edge_mid_ang=col_ang,
            )
            cfit["theta_seam"] = float(theta_seam)

            # Cut chart-internal edges crossing theta_seam if cylinder/cone wraps > 300 deg!
            if cfit["ang_span"] > math.radians(300.0):
                # Map vertices of this chart to shifted azimuth in [-pi, pi) where seam is at +/-pi
                cen_f = V[F_sub].mean(axis=1)
                ang_f = np.arctan2((cen_f - cfit["p0"]) @ cfit["v"], (cen_f - cfit["p0"]) @ cfit["u"])
                # Shift so theta_seam is at +/-pi (cut where wrapped angle jumps across +/-pi)
                sh_f = (ang_f - theta_seam + np.pi) % (2.0 * np.pi) - np.pi
                # Check interior edges where both faces are in this chart
                in_c = np.zeros(M, dtype=bool)
                in_c[fids] = True
                loc_map = np.full(M, -1, dtype=np.int64)
                loc_map[fids] = np.arange(len(fids), dtype=np.int64)
                sub_ii = np.nonzero(in_c[f0] & in_c[f1] & (~seam_mask[ii]))[0]
                if len(sub_ii) > 0:
                    a0 = sh_f[loc_map[f0[sub_ii]]]
                    a1 = sh_f[loc_map[f1[sub_ii]]]
                    # Crossing +/-pi means |a0 - a1| > pi
                    cross_cut = np.abs(a0 - a1) > np.pi
                    cut_eids = ii[sub_ii[cross_cut]]
                    seam_mask[cut_eids] = True
                    seam_tag[cut_eids] = "cylinder_hidden_seam"

            chart_prim_info[cid] = cfit
            if cfit["kind"] == "cylinder":
                n_analytic_cyl += 1
            else:
                n_analytic_cone += 1
            continue

        # Try S2 surface of revolution on medium/large curved charts (e.g. water_bottle body, lantern dome)
        if len(fids) >= 60:
            Vc, Fc = widened.extract_submesh(V, F, pre_lab == cid)
            diag_c = float(np.linalg.norm(Vc.max(0) - Vc.min(0)))
            h_c = float(np.median(edge_lengths(Vc, np.vstack([Fc[:, [0, 1]], Fc[:, [1, 2]], Fc[:, [2, 0]]]))))
            try:
                rfit = widened.detect_revolve(Vc, Fc, diag_c, max(h_c, 1e-6 * diag))
            except Exception:
                rfit = None
            if rfit is not None and rfit.get("accepted", False):
                axis = np.asarray(rfit["axis"], dtype=np.float64)
                axis /= max(float(np.linalg.norm(axis)), 1e-12)
                p0 = np.asarray(rfit["origin"], dtype=np.float64)
                ref = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
                u = np.cross(axis, ref)
                u /= np.linalg.norm(u)
                v = np.cross(axis, u)
                sub_e = np.unique(topo["face_edges"][fids].ravel())
                sub_col_e = sub_e[col_mask[sub_e]]
                col_ang = None
                if len(sub_col_e) > 0:
                    emid = 0.5 * (V[topo["edges"][sub_col_e, 0]] + V[topo["edges"][sub_col_e, 1]])
                    col_ang = np.arctan2((emid - p0) @ v, (emid - p0) @ u)
                theta_seam = find_least_visible_azimuth(V, F_sub, face_vis[fids], p0, u, v, color_edge_mid_ang=col_ang)
                # Cut along least-visible meridian
                cen_f = V[F_sub].mean(axis=1)
                ang_f = np.arctan2((cen_f - p0) @ v, (cen_f - p0) @ u)
                sh_f = (ang_f - theta_seam + np.pi) % (2.0 * np.pi) - np.pi
                in_c = np.zeros(M, dtype=bool)
                in_c[fids] = True
                loc_map = np.full(M, -1, dtype=np.int64)
                loc_map[fids] = np.arange(len(fids), dtype=np.int64)
                sub_ii = np.nonzero(in_c[f0] & in_c[f1] & (~seam_mask[ii]))[0]
                if len(sub_ii) > 0:
                    a0 = sh_f[loc_map[f0[sub_ii]]]
                    a1 = sh_f[loc_map[f1[sub_ii]]]
                    cut_eids = ii[sub_ii[np.abs(a0 - a1) > np.pi]]
                    seam_mask[cut_eids] = True
                    seam_tag[cut_eids] = "cylinder_hidden_seam"
                chart_prim_info[cid] = {
                    "kind": "revolve",
                    "p0": p0,
                    "axis": axis,
                    "u": u,
                    "v": v,
                    "theta_seam": float(theta_seam),
                    "profile": rfit.get("profile"),
                }
                n_analytic_revolve += 1
                continue

        chart_prim_info[cid] = {"kind": "organic"}

    return {
        "fold_enabled": bool(fold),
        "n_components": int(nc),
        "comp_labels": comp_lab,
        "planar_area_share": round(planar_area_share, 4),
        "flat_dihedral_share": round(flat_dihed_share, 4),
        "is_structured": bool(is_structured),
        "comp_fits": comp_fits,
        "sym_planes_checked": sym_planes_checked,
        "accepted_sym_planes": accepted_sym_planes,
        "active_sym_planes": active_sym_planes,
        "rep_groups_checked": rep_groups_checked,
        "seam_mask": seam_mask,
        "seam_tag": seam_tag,
        "edge_vis": edge_vis,
        "edge_cut_weight": edge_cut_weight,
        "protected_v": protected_v,
        "pre_chart_labels": pre_lab,
        "pre_chart_prim_info": chart_prim_info,
        "analytic_counts": {
            "plane": n_analytic_plane,
            "cylinder": n_analytic_cyl,
            "cone": n_analytic_cone,
            "revolve": n_analytic_revolve,
        },
    }
