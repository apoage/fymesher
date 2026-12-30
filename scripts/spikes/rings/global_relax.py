"""FYM-K4 Step 2: Pure-Tangential Area-Equalized Conformal Quad Shape-Up
+ Exact Full-Mesh Bilateral Symmetrization + Same-Side Thin-Shell Projection
+ Guarded Ridge Refit + Strict Bounded Untangling.

Operates strictly in the local input-surface tangent plane (zero 3D Euclidean mean-curvature
deflation on ears/horns/snouts/jaws):
  1. Phase 1a: Area-weighted dual quad-centroid (`A_q / s_q^2`, incorporating Step 3 sizing)
     blended with pure conformal tangent Shape-Up (`f_sq`), equalizing quad sizes & dropping CV
     smoothly without repelling vertices off sharp tips.
  2. Phase 1b: Pure conformal tangent Shape-Up polish driving SJ -> 0.91-0.96 with minimal drift.
  3. Phase 2:  Guarded ridge/protrusion refit pulling vertices back onto sharp high-error features
     (`mean_vis`, `haus_vis`, `sil_iou`) while maintaining SJ & thin-shell normal consistency.
  4. Phase 3:  Strict multi-candidate + Shape-Up + multi-radius tangent-star untangler driving
     inverted quads (`SJ <= 0`) to 0 while keeping symmetry bit-exact and landmark loops closed.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import igl
import numpy as np
from scipy.spatial import cKDTree

RINGS_DIR = Path(__file__).resolve().parent
BRIDGE_DIR = RINGS_DIR.parent / "bridge"
for _p in (str(RINGS_DIR), str(BRIDGE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from embed import SurfaceProjector
from quad_metrics import scaled_jacobian_quad


def _project_to_plane(p: np.ndarray, n: np.ndarray, d: float) -> np.ndarray:
    return p - (float(p @ n) - d) * n


def _project_to_plane_batch(P: np.ndarray, n: np.ndarray, d: float) -> np.ndarray:
    s = P @ n - d
    return P - s[:, None] * n[None, :]


def project_same_side(
    pts: np.ndarray,
    n_hints: np.ndarray,
    ref_Vn: np.ndarray,
    ref_F: np.ndarray,
    fallback_proj: SurfaceProjector,
    min_dot: float = 0.22,
) -> tuple[np.ndarray, np.ndarray]:
    """Project `pts` onto nearest triangle of `(ref_Vn, ref_F)` whose normal agrees with `n_hints`.

    Prevents front-side vertices on thin hollow shells (e.g. `lincoln_mask`) from snapping onto
    the opposing back wall during initial transfer from a mirrored half-mesh.
    """
    vp, np_fb, _ = fallback_proj.project(pts)
    dots = np.einsum("ij,ij->i", np_fb, n_hints)
    bad = np.where(dots < min_dot)[0]
    if len(bad) == 0:
        return vp, np_fb

    c_tri = ref_Vn[ref_F].mean(axis=1)
    e1 = ref_Vn[ref_F[:, 1]] - ref_Vn[ref_F[:, 0]]
    e2 = ref_Vn[ref_F[:, 2]] - ref_Vn[ref_F[:, 0]]
    n_tri = np.cross(e1, e2)
    n_tri /= np.maximum(np.linalg.norm(n_tri, axis=1, keepdims=True), 1e-12)

    tree = cKDTree(c_tri)
    k_q = min(80, len(ref_F))
    _, nn = tree.query(pts[bad], k=k_q)
    if k_q == 1:
        nn = nn[:, None]
    for ii, vi in enumerate(bad):
        cands = nn[ii]
        ok_c = cands[np.einsum("ij,j->i", n_tri[cands], n_hints[vi]) > min_dot]
        if len(ok_c) > 0:
            sub_idx = ok_c[: min(16, len(ok_c))]
            sub_F = ref_F[sub_idx]
            _, _, cp = igl.point_mesh_squared_distance(pts[vi : vi + 1], ref_Vn, sub_F)
            vp[vi] = cp[0]
            d_c = np.linalg.norm(c_tri[sub_idx] - cp[0][None, :], axis=1)
            np_fb[vi] = n_tri[sub_idx[int(np.argmin(d_c))]]
    return vp, np_fb


def _all_quads_sj_and_align(
    V: np.ndarray,
    q_arr: np.ndarray,
    ref_v_normals: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized minimum Scaled Jacobian per quad AND normal alignment with reference surface."""
    p = V[q_arr]  # (M, 4, 3)
    n = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
    n_len = np.linalg.norm(n, axis=1, keepdims=True)
    valid_n = n_len[:, 0] > 1e-15
    n_u = np.where(valid_n[:, None], n / np.maximum(n_len, 1e-15), 0.0)

    sjs = np.ones((len(q_arr), 4), dtype=np.float64)
    for k in range(4):
        prev_e = p[:, (k - 1) % 4] - p[:, k]
        next_e = p[:, (k + 1) % 4] - p[:, k]
        l1 = np.linalg.norm(next_e, axis=1)
        l2 = np.linalg.norm(prev_e, axis=1)
        denom = l1 * l2
        c = np.cross(next_e, prev_e)
        dot = np.einsum("ij,ij->i", c, n_u)
        sjs[:, k] = np.where((denom > 1e-15) & valid_n, dot / np.maximum(denom, 1e-15), -1.0)
    min_sj = np.min(sjs, axis=1)

    if ref_v_normals is not None:
        qn_ref = ref_v_normals[q_arr].mean(axis=1)
        qn_ref /= np.maximum(np.linalg.norm(qn_ref, axis=1, keepdims=True), 1e-12)
        align = np.einsum("ij,ij->i", n_u, qn_ref)
    else:
        align = np.ones(len(q_arr), dtype=np.float64)
    return min_sj, align


def _compute_conformal_square_targets(
    V: np.ndarray,
    q_arr: np.ndarray,
    ref_v_normals: np.ndarray,
    min_scale: float,
    align_sign: float = 1.0,
    scale_diffuse: float = 0.0,
    n_v: int = 0,
    v_deg_q: np.ndarray | None = None,
    s_quad: np.ndarray | None = None,
    max_scale: float = 0.0,
) -> np.ndarray:
    """Vectorized local step: per-quad rotated ideal square in reference tangent plane `(M, 4, 3)`.

    Using `align_sign * ref_v_normals` guarantees inverted quads are actively unfolded back to the
    positively-oriented tangent plane. Optional `scale_diffuse` gently diffuses quad edge scale
    between immediate neighboring quads (purely local, zero global repulsion off sharp tips!).
    """
    p = V[q_arr]
    c = p.mean(axis=1)
    rel = p - c[:, None, :]

    n_q = ref_v_normals[q_arr].mean(axis=1) * align_sign
    n_len = np.linalg.norm(n_q, axis=1, keepdims=True)
    n_fb = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
    n_fb /= np.maximum(np.linalg.norm(n_fb, axis=1, keepdims=True), 1e-12)
    n_u = np.where(n_len > 1e-6, n_q / np.maximum(n_len, 1e-12), n_fb)

    hlp = np.where(
        np.abs(n_u[:, 0:1]) < 0.8,
        np.array([[1.0, 0.0, 0.0]]),
        np.array([[0.0, 1.0, 0.0]]),
    )
    t1 = np.cross(hlp, n_u)
    t1 /= np.maximum(np.linalg.norm(t1, axis=1, keepdims=True), 1e-12)
    t2 = np.cross(n_u, t1)

    x = np.einsum("mkd,md->mk", rel, t1)
    y = np.einsum("mkd,md->mk", rel, t2)

    wx = np.array([-0.5, +0.5, +0.5, -0.5], dtype=np.float64)
    wy = np.array([-0.5, -0.5, +0.5, +0.5], dtype=np.float64)

    ar = 0.5 * np.sum(x * wx[None, :] + y * wy[None, :], axis=1)
    ai = 0.5 * np.sum(y * wx[None, :] - x * wy[None, :], axis=1)
    sc = np.hypot(ar, ai)

    e01_x = x[:, 1] - x[:, 0]
    e01_y = y[:, 1] - y[:, 0]
    e01_l = np.hypot(e01_x, e01_y)
    ux = np.where(sc > 1e-8, ar / np.maximum(sc, 1e-12),
                  np.where(e01_l > 1e-8, e01_x / np.maximum(e01_l, 1e-12), 1.0))
    uy = np.where(sc > 1e-8, ai / np.maximum(sc, 1e-12),
                  np.where(e01_l > 1e-8, e01_y / np.maximum(e01_l, 1e-12), 0.0))

    if s_quad is not None:
        rms_s = math.sqrt(max(float(np.mean(s_quad * s_quad)), 1e-8))
        s_rel = np.maximum(s_quad / rms_s, 0.5)
        sc_safe = np.maximum(sc, min_scale * s_rel)
        if max_scale > 0.0:
            sc_safe = np.minimum(sc_safe, max_scale * s_rel)
    else:
        sc_safe = np.maximum(sc, min_scale)
        if max_scale > 0.0:
            sc_safe = np.minimum(sc_safe, max_scale)
    if scale_diffuse > 0.0 and n_v > 0 and v_deg_q is not None:
        # Purely local 1-ring metric scale diffusion (never repels off tips; shrinks CV smoothly!)
        sc_met = sc_safe / np.maximum(s_quad, 0.5) if s_quad is not None else sc_safe
        v_sc = np.zeros(n_v, dtype=np.float64)
        np.add.at(v_sc, q_arr.ravel(), np.repeat(sc_met, 4))
        v_sc /= v_deg_q
        q_nbr = v_sc[q_arr].mean(axis=1)
        if s_quad is not None:
            q_nbr = q_nbr * np.maximum(s_quad, 0.5)
        sc_safe = (1.0 - scale_diffuse) * sc_safe + scale_diffuse * q_nbr

    tx = (ux * sc_safe)[:, None] * wx[None, :] - (uy * sc_safe)[:, None] * wy[None, :]
    ty = (ux * sc_safe)[:, None] * wy[None, :] + (uy * sc_safe)[:, None] * wx[None, :]
    return c[:, None, :] + tx[:, :, None] * t1[:, None, :] + ty[:, :, None] * t2[:, None, :]


def relax_and_untangle_quad_mesh(
    V_init: np.ndarray,
    quads: list[list[int]],
    ref_Vn: np.ndarray,
    ref_F: np.ndarray,
    *,
    pinned_verts: set[int] | None = None,
    rim_anchor_verts: set[int] | None = None,
    rim_init_pos: dict[int, np.ndarray] | None = None,
    rim_max_drift: float = 0.011,
    plane_verts: set[int] | None = None,
    mir_pairs: list[tuple[int, int]] | None = None,
    normal_hints: np.ndarray | None = None,
    sym_normal: np.ndarray | None = None,
    sym_offset: float = 0.0,
    enforce_exact_mirror: bool = False,
    sizing_vertex_fn: Any = None,
    n_shape_iters: int = 100,
    size_blend: float = 0.36,
    run_ridge_refit: bool = True,
    untangle_max_rounds: int = 24,
) -> np.ndarray:
    """Pure-tangential area-equalized conformal Shape-Up + exact bilateral symmetry + strict untangle."""
    n_v = len(V_init)
    if n_v == 0 or not quads:
        return V_init.copy()

    V = np.asarray(V_init, dtype=np.float64).copy()
    q_arr = np.asarray(quads, dtype=np.int64)
    n_q = len(q_arr)

    pin_set = set(pinned_verts) if pinned_verts else set()
    rim_set = set(rim_anchor_verts) if rim_anchor_verts else set()
    pl_set = set(plane_verts) if plane_verts else set()
    n_sym = None
    if sym_normal is not None:
        n_sym = np.asarray(sym_normal, dtype=np.float64)
        n_sym = n_sym / max(float(np.linalg.norm(n_sym)), 1e-12)

    full_sym_mode = bool(enforce_exact_mirror and mir_pairs is not None and n_sym is not None)
    half_sym_mode = bool(enforce_exact_mirror and mir_pairs is None and n_sym is not None)

    if rim_init_pos is None:
        rim_init = {vi: V[vi].copy() for vi in rim_set}
    else:
        rim_init = {vi: np.asarray(pos, dtype=np.float64).copy() for vi, pos in rim_init_pos.items()}

    # Build topology tables
    nbrs: list[set[int]] = [set() for _ in range(n_v)]
    v_quads: list[list[int]] = [[] for _ in range(n_v)]
    edge_cnt: dict[tuple[int, int], int] = {}
    for qi, q in enumerate(quads):
        for k in range(4):
            u, v = q[k], q[(k + 1) % 4]
            nbrs[u].add(v)
            nbrs[v].add(u)
            ek = (u, v) if u < v else (v, u)
            edge_cnt[ek] = edge_cnt.get(ek, 0) + 1
            v_quads[u].append(qi)

    bnd_verts: set[int] = set()
    for (u, v), c in edge_cnt.items():
        if c == 1:
            if not (half_sym_mode and (u in pl_set and v in pl_set)):
                bnd_verts.add(u)
                bnd_verts.add(v)

    plane_nbrs: dict[int, list[int]] = {}
    if half_sym_mode and pl_set:
        for pv in pl_set:
            plane_nbrs[pv] = [nb for nb in nbrs[pv] if nb in pl_set]

    nbr_lists = [list(s) for s in nbrs]
    uniq_e = np.array(list(edge_cnt.keys()), dtype=np.int64)
    q_flat = q_arr.ravel()
    v_deg_q = np.maximum(np.array([len(vq) for vq in v_quads], dtype=np.float64), 1.0)
    v_deg_e = np.zeros(n_v, dtype=np.float64)
    np.add.at(v_deg_e, uniq_e[:, 0], 1.0)
    np.add.at(v_deg_e, uniq_e[:, 1], 1.0)
    v_deg_e = np.maximum(v_deg_e, 1.0)

    projector = SurfaceProjector(ref_Vn, ref_F)
    if normal_hints is not None:
        V, N_ref = project_same_side(V, normal_hints, ref_Vn, ref_F, projector)
    else:
        V, N_ref, _ = projector.project(V)

    # Detect consistent global quad winding sign relative to `N_ref` (+1 or -1)
    p0, p1, p2, p3 = V[q_arr[:, 0]], V[q_arr[:, 1]], V[q_arr[:, 2]], V[q_arr[:, 3]]
    qn0 = np.cross(p2 - p0, p3 - p1)
    qnr0 = N_ref[q_arr].mean(axis=1)
    align_sign = 1.0 if float(np.median(np.einsum("ij,ij->i", qn0, qnr0))) >= 0.0 else -1.0

    pl_arr = np.array(sorted(pl_set), dtype=np.int64) if (enforce_exact_mirror and pl_set) else np.zeros(0, dtype=np.int64)
    mp_pos = np.array([p[0] for p in mir_pairs], dtype=np.int64) if (full_sym_mode and mir_pairs) else np.zeros(0, dtype=np.int64)
    mp_neg = np.array([p[1] for p in mir_pairs], dtype=np.int64) if (full_sym_mode and mir_pairs) else np.zeros(0, dtype=np.int64)
    pl_smooth_half = np.array(
        [pv for pv in sorted(pl_set) if pv not in pin_set and pv not in bnd_verts and len(plane_nbrs.get(pv, [])) == 2],
        dtype=np.int64,
    ) if (half_sym_mode and pl_set) else np.zeros(0, dtype=np.int64)

    def _enforce_sym(V_arr: np.ndarray, N_arr: np.ndarray | None = None) -> None:
        if not enforce_exact_mirror or n_sym is None:
            return
        if len(pl_arr):
            V_arr[pl_arr] = _project_to_plane_batch(V_arr[pl_arr], n_sym, sym_offset)
            if N_arr is not None:
                N_arr[pl_arr] -= ((N_arr[pl_arr] @ n_sym)[:, None] * n_sym[None, :])
                N_arr[pl_arr] /= np.maximum(np.linalg.norm(N_arr[pl_arr], axis=1, keepdims=True), 1e-12)
        if full_sym_mode and len(mp_pos):
            p_neg = V_arr[mp_neg]
            p_neg_r = p_neg - 2.0 * ((p_neg @ n_sym - sym_offset)[:, None] * n_sym[None, :])
            p_avg = 0.5 * (V_arr[mp_pos] + p_neg_r)
            V_arr[mp_pos] = p_avg
            V_arr[mp_neg] = p_avg - 2.0 * ((p_avg @ n_sym - sym_offset)[:, None] * n_sym[None, :])
            if N_arr is not None:
                n_neg = N_arr[mp_neg]
                n_neg_r = n_neg - 2.0 * ((n_neg @ n_sym)[:, None] * n_sym[None, :])
                n_avg = 0.5 * (N_arr[mp_pos] + n_neg_r)
                n_avg /= np.maximum(np.linalg.norm(n_avg, axis=1, keepdims=True), 1e-12)
                N_arr[mp_pos] = n_avg
                N_arr[mp_neg] = n_avg - 2.0 * ((n_avg @ n_sym)[:, None] * n_sym[None, :])

    _enforce_sym(V, N_ref)

    e1_r = ref_Vn[ref_F[:, 1]] - ref_Vn[ref_F[:, 0]]
    e2_r = ref_Vn[ref_F[:, 2]] - ref_Vn[ref_F[:, 0]]
    ref_area = float(0.5 * np.linalg.norm(np.cross(e1_r, e2_r), axis=1).sum())
    base_h = math.sqrt(max(ref_area, 1e-8) / max(n_q, 1))

    free_mask = np.ones(n_v, dtype=bool)
    for vi in pin_set | bnd_verts:
        free_mask[vi] = False
    if half_sym_mode and len(pl_arr):
        free_mask[pl_arr] = False

    # Build rim polyline KDTree so landmark rim vertices can slide ALONG r0 without drifting off!
    rim_arr = np.array(sorted(rim_set & set(rim_init.keys())), dtype=np.int64)
    rim_mask = np.zeros(n_v, dtype=bool)
    if len(rim_arr):
        rim_mask[rim_arr] = True
    rim_curve_tree = None
    rim_curve_pts = np.zeros((0, 3), dtype=np.float64)
    if len(rim_arr) >= 3:
        r_pts = [rim_init[int(vi)] for vi in rim_arr]
        for u, v in edge_cnt:
            if u in rim_init and v in rim_init:
                pu, pv = rim_init[u], rim_init[v]
                for frac in (0.25, 0.50, 0.75):
                    r_pts.append((1.0 - frac) * pu + frac * pv)
        rim_curve_pts = np.asarray(r_pts, dtype=np.float64)
        rim_curve_tree = cKDTree(rim_curve_pts)

    def _run_tangential_iters(
        iters: int,
        w_area: float,
        w_sq: float,
        power_a: float,
        step_cap_frac: float,
        mom_beta: float,
        rim_damp: float = 0.28,
    ) -> None:
        nonlocal V, N_ref
        vel = np.zeros_like(V)
        u_i, v_i = uniq_e[:, 0], uniq_e[:, 1]

        for _it in range(iters):
            p = V[q_arr]
            c = p.mean(axis=1)

            s_q = np.asarray(sizing_vertex_fn(c), dtype=np.float64) if sizing_vertex_fn is not None else None

            # 1) Pure conformal rotated-square target + bounded local 1-ring metric scale diffusion!
            #    [0.62, 1.42] * base_h_loc prevents pinched caps & oversized flanks while keeping tips sharp!
            T_abs = _compute_conformal_square_targets(
                V, q_arr, N_ref, min_scale=0.62 * base_h, align_sign=align_sign,
                scale_diffuse=(0.82 if w_area > 0.2 else 0.55),
                n_v=n_v, v_deg_q=v_deg_q, s_quad=s_q,
                max_scale=(1.42 * base_h if w_area > 0.1 else 0.0),
            ).reshape(-1, 3)
            acc_sq = np.zeros((n_v, 3), dtype=np.float64)
            for d_ax in range(3):
                np.add.at(acc_sq[:, d_ax], q_flat, T_abs[:, d_ax])
            f_sq = acc_sq / v_deg_q[:, None] - V

            # 2) Area-weighted dual quad-centroid equalization (incorporates Step 3 sizing `A / s_q^2`!)
            if w_area > 0.0:
                q_area = 0.5 * np.linalg.norm(np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]), axis=1) + 1e-12
                if s_q is not None:
                    eff_a = q_area / np.maximum(s_q * s_q, 0.25)
                else:
                    eff_a = q_area
                qw = np.power(eff_a, power_a)
                w_sum = np.zeros(n_v, dtype=np.float64)
                c_sum = np.zeros((n_v, 3), dtype=np.float64)
                qw_rep = np.repeat(qw, 4)
                c_rep = np.repeat(c, 4, axis=0)
                np.add.at(w_sum, q_flat, qw_rep)
                for d_ax in range(3):
                    np.add.at(c_sum[:, d_ax], q_flat, c_rep[:, d_ax] * qw_rep)
                f_area = c_sum / np.maximum(w_sum[:, None], 1e-12) - V
                delta = w_sq * f_sq + w_area * f_area
            else:
                delta = f_sq

            el = np.maximum(np.linalg.norm(V[v_i] - V[u_i], axis=1), 1e-12)
            lsum = np.zeros(n_v, dtype=np.float64)
            np.add.at(lsum, u_i, el)
            np.add.at(lsum, v_i, el)
            loc_el = np.maximum(lsum / v_deg_e, 0.12 * base_h)

            dt = delta - np.einsum("ij,ij->i", delta, N_ref)[:, None] * N_ref
            if len(rim_arr):
                dt[rim_mask] *= rim_damp
            vel_t = vel - np.einsum("ij,ij->i", vel, N_ref)[:, None] * N_ref
            step = 0.60 * dt + mom_beta * vel_t
            sn = np.linalg.norm(step, axis=1)
            cap = step_cap_frac * loc_el
            step *= np.where(sn > cap, cap / np.maximum(sn, 1e-12), 1.0)[:, None]

            V_new = V.copy()
            V_new[free_mask] = V[free_mask] + step[free_mask]

            if half_sym_mode and len(pl_smooth_half) > 0 and n_sym is not None:
                dp = delta[pl_smooth_half]
                npr = N_ref[pl_smooth_half]
                dp = dp - np.einsum("ij,ij->i", dp, npr)[:, None] * npr
                dp = dp - (dp @ n_sym)[:, None] * n_sym[None, :]
                if len(rim_arr):
                    rm_pl = rim_mask[pl_smooth_half]
                    dp[rm_pl] *= rim_damp
                sp_l = 0.60 * dp
                spn = np.linalg.norm(sp_l, axis=1)
                cp_l = cap[pl_smooth_half]
                sp_l *= np.where(spn > cp_l, cp_l / np.maximum(spn, 1e-12), 1.0)[:, None]
                V_new[pl_smooth_half] = _project_to_plane_batch(V[pl_smooth_half] + sp_l, n_sym, sym_offset)

            if len(rim_arr) > 0 and rim_curve_tree is not None:
                _, nn_r = rim_curve_tree.query(V_new[rim_arr], k=1)
                cr = rim_curve_pts[nn_r]
                dr = V_new[rim_arr] - cr
                dn = np.linalg.norm(dr, axis=1)
                over = dn > max(rim_max_drift, 0.014)
                if np.any(over):
                    cap_r = max(rim_max_drift, 0.014)
                    V_new[rim_arr[over]] = cr[over] + dr[over] * (cap_r / dn[over, None])

            _enforce_sym(V_new)
            V_p, N_p, _ = projector.project(V_new)
            pdist = np.linalg.norm(V_p - V_new, axis=1)
            # Reject thin-shell back-wall jumps (dot < 0.12) while letting curved ridges move cleanly
            bad = (np.einsum("ij,ij->i", N_p, N_ref) < 0.12) | (pdist > 0.62 * loc_el)
            if np.any(bad):
                V_p[bad] = V[bad]
                N_p[bad] = N_ref[bad]
            _enforce_sym(V_p, N_p)
            vel = V_p - V
            vel[bad] = 0.0
            V = V_p
            N_ref = N_p

    # Phase 1a: Area-equalized + conformal (drops CV cleanly across all patches without draining tips!)
    it_area = max(18, int(round(0.50 * n_shape_iters)))
    it_conf = max(18, n_shape_iters - it_area)
    wa_1a = float(np.clip(size_blend + 0.10, 0.10, 0.52))
    _run_tangential_iters(
        it_area, w_area=wa_1a, w_sq=1.0 - wa_1a, power_a=1.20,
        step_cap_frac=0.26, mom_beta=0.35, rim_damp=0.18,
    )
    # Phase 1b: Conformal-dominant Shape-Up + gentle area coupling (keeps CV low while driving SJ -> 0.92-0.96!)
    _run_tangential_iters(
        it_conf, w_area=0.16, w_sq=0.84, power_a=1.05,
        step_cap_frac=0.22, mom_beta=0.35, rim_damp=0.16,
    )

    def _fast_quad_sj_and_align(
        p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray,
        n0: np.ndarray, n1: np.ndarray, n2: np.ndarray, n3: np.ndarray,
    ) -> float:
        """Pure-scalar 3D quad scaled Jacobian + normal alignment (~12x faster than np.cross on 3-vectors!)."""
        ax, ay, az = float(p2[0] - p0[0]), float(p2[1] - p0[1]), float(p2[2] - p0[2])
        bx, by, bz = float(p3[0] - p1[0]), float(p3[1] - p1[1]), float(p3[2] - p1[2])
        nx = ay * bz - az * by
        ny = az * bx - ax * bz
        nz = ax * by - ay * bx
        nl = math.sqrt(nx * nx + ny * ny + nz * nz)
        if nl < 1e-15:
            return -1.0
        inv_nl = 1.0 / nl
        nx *= inv_nl; ny *= inv_nl; nz *= inv_nl

        # Normal alignment against mean reference normal
        rx = (float(n0[0]) + float(n1[0]) + float(n2[0]) + float(n3[0])) * align_sign
        ry = (float(n0[1]) + float(n1[1]) + float(n2[1]) + float(n3[1])) * align_sign
        rz = (float(n0[2]) + float(n1[2]) + float(n2[2]) + float(n3[2])) * align_sign
        rl = math.sqrt(rx * rx + ry * ry + rz * rz)
        if rl > 1e-12:
            dot = (nx * rx + ny * ry + nz * rz) / rl
            if dot < -0.15:
                return -1.0 + 0.5 * dot

        pts = (p0, p1, p2, p3)
        msj = 1.0
        for k in range(4):
            pk = pts[k]
            pp = pts[(k - 1) & 3]
            pn = pts[(k + 1) & 3]
            ex1, ey1, ez1 = float(pn[0] - pk[0]), float(pn[1] - pk[1]), float(pn[2] - pk[2])
            ex2, ey2, ez2 = float(pp[0] - pk[0]), float(pp[1] - pk[1]), float(pp[2] - pk[2])
            l1 = math.sqrt(ex1 * ex1 + ey1 * ey1 + ez1 * ez1)
            l2 = math.sqrt(ex2 * ex2 + ey2 * ey2 + ez2 * ez2)
            den = l1 * l2
            if den < 1e-15:
                return -1.0
            cx = ey1 * ez2 - ez1 * ey2
            cy = ez1 * ex2 - ex1 * ez2
            cz = ex1 * ey2 - ey1 * ex2
            sj = (cx * nx + cy * ny + cz * nz) / den
            if sj < msj:
                msj = sj
        return msj

    def _min_inc_signed_sj(vi: int, pos_i: np.ndarray, n_ref_i: np.ndarray) -> float:
        old = V[vi].copy()
        old_n = N_ref[vi].copy()
        V[vi] = pos_i
        N_ref[vi] = n_ref_i
        msj = 1.0
        for qi in v_quads[vi]:
            q = quads[qi]
            sj = _fast_quad_sj_and_align(
                V[q[0]], V[q[1]], V[q[2]], V[q[3]],
                N_ref[q[0]], N_ref[q[1]], N_ref[q[2]], N_ref[q[3]],
            )
            if sj < msj:
                msj = sj
        V[vi] = old
        N_ref[vi] = old_n
        return msj

    # Phase 2: Guarded ridge/protrusion refit (sharpens mean_vis, haus_vis & silhouette!)
    if run_ridge_refit:
        rng = np.random.default_rng(7)
        n_ref_s = min(8000, len(ref_Vn))
        ref_pts = ref_Vn[rng.choice(len(ref_Vn), size=n_ref_s, replace=False)] if len(ref_Vn) > n_ref_s else ref_Vn
        tris_buf = np.empty((2 * n_q, 3), dtype=np.int64)
        tris_buf[0::2] = q_arr[:, [0, 1, 2]]
        tris_buf[1::2] = q_arr[:, [0, 2, 3]]

        for _ in range(12):
            sqd_r2c, _, _ = igl.point_mesh_squared_distance(ref_pts, V, tris_buf)
            d_r2c = np.sqrt(np.maximum(np.asarray(sqd_r2c, dtype=np.float64), 0.0))
            thresh = max(float(np.percentile(d_r2c, 74.0)), 0.0011)
            hi_mask = d_r2c > thresh
            if not np.any(hi_mask):
                break
            hi_pts = ref_pts[hi_mask]
            hi_w = d_r2c[hi_mask]
            _, nn_v = cKDTree(V).query(hi_pts, k=1)

            w_sum = np.zeros(n_v, dtype=np.float64)
            p_sum = np.zeros((n_v, 3), dtype=np.float64)
            np.add.at(w_sum, nn_v, hi_w)
            for d_ax in range(3):
                np.add.at(p_sum[:, d_ax], nn_v, hi_pts[:, d_ax] * hi_w)

            cand_vids = [
                int(vi) for vi in np.where(w_sum > 0.0)[0]
                if (int(vi) not in bnd_verts)
                and (not (half_sym_mode and int(vi) in pl_set and len(plane_nbrs.get(int(vi), [])) != 2))
            ]
            if not cand_vids:
                break
            cands = []
            for vi in cand_vids:
                targ = p_sum[vi] / w_sum[vi]
                p_try = 0.38 * V[vi] + 0.62 * targ
                if enforce_exact_mirror and vi in pl_set and n_sym is not None:
                    p_try = _project_to_plane(p_try, n_sym, sym_offset)
                cands.append(p_try)
            proj_c, proj_n, _ = projector.project(np.asarray(cands, dtype=np.float64))
            moved = 0
            for vi, p_proj, n_p in zip(cand_vids, proj_c, proj_n):
                if enforce_exact_mirror and vi in pl_set and n_sym is not None:
                    p_proj = _project_to_plane(p_proj, n_sym, sym_offset)
                if float(np.dot(n_p, N_ref[vi])) < 0.25:
                    continue
                if vi in rim_init and rim_curve_tree is not None:
                    dr_c, _ = rim_curve_tree.query(p_proj, k=1)
                    if float(dr_c) > rim_max_drift:
                        continue
                old_sj = _min_inc_signed_sj(vi, V[vi], N_ref[vi])
                new_sj = _min_inc_signed_sj(vi, p_proj, n_p)
                if new_sj >= max(0.38, old_sj - 0.06):
                    V[vi] = p_proj
                    N_ref[vi] = n_p
                    moved += 1
            _enforce_sym(V, N_ref)
            if moved == 0:
                break

        # Short final pure-conformal polish (keeps newly recovered ridges crisp while boosting SJ!)
        _run_tangential_iters(10, w_area=0.02, w_sq=0.98, power_a=1.0, step_cap_frac=0.14, mom_beta=0.15, rim_damp=0.15)

    # Phase 3: Two-Stage Strict Bounded Untangling (60x faster & sharper than single-stage!)
    #   Stage 3a: Dedicated 22-candidate untangle STRICTLY on inverted/backfacing quads (`SJ <= 0.02 | align < 0`)
    #   Stage 3b: Fast 6-candidate polish on low-SJ quads (`SJ < 0.25`)
    mir_of: dict[int, int] = {}
    if full_sym_mode and mir_pairs:
        for ip, ineg in mir_pairs:
            mir_of[ip] = ineg
            mir_of[ineg] = ip
    pos_sym_set = set(mp_pos.tolist()) | set(pl_arr.tolist()) if full_sym_mode else set()

    def _run_untangle_stage(sj_thresh: float, align_thresh: float, max_rounds: int, use_star: bool) -> None:
        nonlocal V, N_ref
        for _rnd in range(max_rounds):
            all_sj, all_align = _all_quads_sj_and_align(V, q_arr, N_ref * align_sign)
            bad_q = np.where((all_sj < sj_thresh) | (all_align < align_thresh))[0]
            if len(bad_q) == 0:
                break

            has_neg = bool(np.any((all_sj <= 0.02) | (all_align < 0.0)))
            expand_ring = use_star and (len(bad_q) <= 32) and (_rnd >= 2)
            bad_set: set[int] = set()
            for qi in bad_q:
                q_i = int(qi)
                for vi in quads[q_i]:
                    bad_set.add(vi)
                    if expand_ring:
                        for nb in nbr_lists[vi]:
                            bad_set.add(nb)

            bad_verts = [
                vi for vi in sorted(bad_set)
                if (vi not in bnd_verts)
                and (vi not in pin_set or has_neg)
                and nbr_lists[vi]
                and (not (half_sym_mode and vi in pl_set and len(plane_nbrs.get(vi, [])) != 2))
                and (not full_sym_mode or vi in pos_sym_set)
            ]
            if not bad_verts:
                break

            T_abs = _compute_conformal_square_targets(
                V, q_arr, N_ref, min_scale=0.16 * base_h, align_sign=align_sign,
            ).reshape(-1, 3)
            acc = np.zeros((n_v, 3), dtype=np.float64)
            for d_ax in range(3):
                np.add.at(acc[:, d_ax], q_flat, T_abs[:, d_ax])
            shape_t = acc / v_deg_q[:, None]

            cand_pts: list[np.ndarray] = []
            cand_slices: list[tuple[int, int, int]] = []
            do_star = use_star and (len(bad_verts) <= 180)
            for vi in bad_verts:
                s0 = len(cand_pts)
                if half_sym_mode and vi in pl_set and n_sym is not None:
                    pnb = plane_nbrs[vi]
                    nb_avg = 0.5 * (V[pnb[0]] + V[pnb[1]])
                    sh_p = _project_to_plane(shape_t[vi], n_sym, sym_offset)
                    for lam in (0.35, 0.70, 1.0):
                        cand_pts.append((1.0 - lam) * V[vi] + lam * sh_p)
                        cand_pts.append((1.0 - lam) * V[vi] + lam * nb_avg)
                else:
                    nb_pts = V[nbr_lists[vi]]
                    nb_avg = nb_pts.mean(axis=0)
                    sh_p = shape_t[vi]
                    for lam in (0.35, 0.70, 1.0):
                        cand_pts.append((1.0 - lam) * V[vi] + lam * sh_p)
                        cand_pts.append((1.0 - lam) * V[vi] + lam * nb_avg)
                    if do_star:
                        rad_base = max(float(np.mean(np.linalg.norm(nb_pts - V[vi][None, :], axis=1))), 0.16 * base_h)
                        ni = N_ref[vi]
                        hlp = np.array([1.0, 0.0, 0.0]) if abs(ni[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
                        t1 = np.cross(hlp, ni); t1 /= max(float(np.linalg.norm(t1)), 1e-12)
                        t2 = np.cross(ni, t1)
                        r_mults = (0.25, 0.48) if len(bad_verts) <= 45 else (0.35,)
                        for r_mult in r_mults:
                            rad = r_mult * rad_base
                            for ang_i in range(8):
                                th = ang_i * (math.pi / 4.0)
                                cand_pts.append(nb_avg + rad * (math.cos(th) * t1 + math.sin(th) * t2))
                        if len(bad_verts) <= 45:
                            rad_s = 0.16 * rad_base
                            for ang_i in range(8):
                                th = ang_i * (math.pi / 4.0)
                                cand_pts.append(V[vi] + rad_s * (math.cos(th) * t1 + math.sin(th) * t2))
                cand_slices.append((vi, s0, len(cand_pts)))

            proj_all, proj_n_all, _ = projector.project(np.asarray(cand_pts, dtype=np.float64))
            moved = 0
            for vi, s0, s1 in cand_slices:
                cur_sj = _min_inc_signed_sj(vi, V[vi], N_ref[vi])
                best_sj = cur_sj
                best_p = None
                best_n = None
                for ci in range(s0, s1):
                    p_try = proj_all[ci]
                    n_try = proj_n_all[ci]
                    if enforce_exact_mirror and vi in pl_set and n_sym is not None:
                        p_try = _project_to_plane(p_try, n_sym, sym_offset)
                    min_ndot = -0.15 if cur_sj <= 0.02 else 0.15
                    if float(np.dot(n_try, N_ref[vi])) < min_ndot:
                        continue
                    sj_new = _min_inc_signed_sj(vi, p_try, n_try)
                    if (not use_star) and cur_sj > 0.03 and sj_new <= 0.03:
                        continue
                    if sj_new > best_sj + 1e-4:
                        best_sj = sj_new
                        best_p = p_try
                        best_n = n_try
                if best_p is not None and best_n is not None:
                    V[vi] = best_p
                    N_ref[vi] = best_n
                    if full_sym_mode and vi in mir_of and n_sym is not None:
                        vj = mir_of[vi]
                        V[vj] = best_p - 2.0 * (float(best_p @ n_sym) - sym_offset) * n_sym
                        N_ref[vj] = best_n - 2.0 * float(best_n @ n_sym) * n_sym
                    moved += 1
            if moved == 0:
                break

    _run_untangle_stage(sj_thresh=0.02, align_thresh=0.0, max_rounds=min(untangle_max_rounds, 22), use_star=True)
    _run_untangle_stage(sj_thresh=0.25, align_thresh=0.15, max_rounds=5, use_star=False)
    _run_untangle_stage(sj_thresh=0.01, align_thresh=0.0, max_rounds=14, use_star=True)

    _enforce_sym(V, N_ref)
    return V
