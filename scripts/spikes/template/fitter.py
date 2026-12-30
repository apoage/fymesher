"""Landmark-free multi-start template fitter (Head & Body) + Fidelity & Start-Margin Gate.

Pipeline (zero input landmarks, zero neural nets):
  1. Area-uniform surface sampling with smoothed surface normals on BOTH input and template
     (invariant to input tessellation density and scan micro-noise).
  2. Multi-start rigid + isotropic scale initialisation:
       - All 24 proper signed-axis rotations (SO(3) octahedral group) of PCA frame.
       - For heads: global full-head + global face-mask + +/-u1 end-cap sub-regions
         (per-region top starts kept so a symmetric pedestal cannot crowd out the head).
       - For bodies: global PCA against full-input bidirectional coverage.
       - Fast normal-compatible rigid+scale ICP on distinct orientation clusters +
         high-pass facial relief correlation (nose/eye-socket/mouth relief over smooth dome).
  3. Low-DOF parametric manifold fit (BEFORE free-form N-ICP):
       - Head: 21-mode linear ICT-FaceKit identity+jawOpen basis (ridge-regularized).
       - Body: 17-joint MakeHuman kinematic LBS pose + bounded proportion scaling.
  4. Coarse-to-fine stiffness-scheduled Non-Rigid ICP (Amberg et al., CVPR 2007):
       - LOD0: exact Optimal Step Affine N-ICP (per-vertex 3x4 affine, annealed stiffness alpha).
       - Prolongation LOD0 -> LOD2 + fine biharmonic/membrane stiffness-annealed N-ICP on LOD2.
       - Exact lineage transfer from fitted LOD2 back to LOD0 & LOD1 (consistent 3-LOD ladder).
  5. Principled fidelity + parametric + relief + stretch + start-margin gate:
       - Accepts only genuine heads/bodies; declines non-matching objects cleanly.
  6. Emit quad OBJ at LOD closest to requested budget + report unexplained input area share
     (plinth, hair, hat, clothing) + feature-loop-to-crease alignment metrics.
"""
from __future__ import annotations

import json
import math
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from build_templates import lbs_pose_body
from common import (
    compute_vertex_normals,
    extract_mesh_creases,
    sample_surface_uniform,
)


# Calibrated fidelity + anatomy + symmetry gate thresholds (scale-invariant in D_tpl;
# v1 -> v2 calibration changes disclosed verbatim in docs/research/TEMPLATE_SPIKE_v01.md)
HEAD_GATE_THRESHOLDS = {
    "param_core_cov_min": 0.60,
    "param_core_med_max": 0.022,
    "param_normal_cos_med_min": 0.80,
    "final_core_cov_min": 0.74,
    "final_core_med_max": 0.011,
    "final_core_p85_max": 0.026,
    "normal_cos_med_min": 0.88,
    "edge_stretch_p95_max": 1.48,
    "start_margin_min": 1.08,
    "input_explained_min": 0.16,
    "local_sym_med_max": 0.022,
    "local_sym_p85_max": 0.038,
    "nose_mth_ratio_min": 0.38,
    "nose_mth_ratio_max": 1.85,
}

BODY_GATE_THRESHOLDS = {
    "param_core_cov_min": 0.68,
    "param_core_med_max": 0.024,
    "param_normal_cos_med_min": 0.80,
    "final_core_cov_min": 0.80,
    "final_core_med_max": 0.012,
    "final_core_p85_max": 0.028,
    "normal_cos_med_min": 0.86,
    "edge_stretch_p95_max": 1.48,
    "start_margin_min": 1.08,
    "input_explained_min": 0.45,
}


@dataclass
class LoadedTemplate:
    kind: str  # "head" | "body"
    source: str
    license: str
    lods: list[dict[str, Any]]
    # Head-specific
    shape_basis: np.ndarray | None = None
    mode_names: list[str] | None = None
    lm68_hi: np.ndarray | None = None
    face_front_hi: np.ndarray | None = None
    # Body-specific
    joint_names: list[str] | None = None
    joint_parents: list[int] | None = None
    joint_pos: np.ndarray | None = None


def load_template(npz_path: Path) -> LoadedTemplate:
    d = np.load(npz_path, allow_pickle=False)
    kind = str(d["template_type"])
    n_lods = int(d["n_lods"])
    lods = []
    for k in range(n_lods):
        offsets = d[f"lod{k}_grp_offsets"]
        flat = d[f"lod{k}_grp_flat"]
        groups = [flat[offsets[i] : offsets[i + 1]] for i in range(len(offsets) - 1)]
        V = d[f"lod{k}_V"].astype(np.float64)
        Q = d[f"lod{k}_Q"].astype(np.int32)
        entry: dict[str, Any] = {
            "name": f"LOD{k}",
            "V": V,
            "Q": Q,
            "N_rest": compute_vertex_normals(V, Q),
            "rep_fine": d[f"lod{k}_rep_fine"].astype(np.int32),
            "fine_groups": groups,
            "loops": json.loads(str(d[f"lod{k}_loops_json"])),
        }
        if kind == "head":
            entry["face_core"] = d[f"lod{k}_face_core"].astype(bool)
            entry["central_face"] = d[f"lod{k}_central_face"].astype(bool)
            entry["head_only"] = d[f"lod{k}_head_only"].astype(bool)
        else:
            entry["W"] = d[f"lod{k}_W"].astype(np.float64)
        lods.append(entry)

    tpl = LoadedTemplate(
        kind=kind,
        source=str(d["source"]),
        license=str(d["license"]),
        lods=lods,
    )
    if kind == "head":
        tpl.shape_basis = d["shape_basis"].astype(np.float64)
        tpl.mode_names = [str(x) for x in d["mode_names"]]
        lm68 = d["lm68_hi"].astype(np.int32)
        tpl.lm68_hi = lm68
        V2 = lods[-1]["V"]
        chin_y = float(V2[lm68[8], 1])
        # Anterior face mask (forehead to chin, cheek to cheek; excludes under-throat & behind-ear wrap)
        tpl.face_front_hi = lods[-1]["face_core"] & (V2[:, 1] >= chin_y - 0.015) & (V2[:, 2] >= 0.09)
    else:
        tpl.joint_names = [str(x) for x in d["joint_names"]]
        tpl.joint_parents = [int(x) for x in d["joint_parents"]]
        tpl.joint_pos = d["joint_pos"].astype(np.float64)
    return tpl


def _octahedral_rotations() -> list[np.ndarray]:
    rots = []
    perms = [
        (0, 1, 2), (0, 2, 1),
        (1, 0, 2), (1, 2, 0),
        (2, 0, 1), (2, 1, 0),
    ]
    for p in perms:
        for s0 in (-1.0, 1.0):
            for s1 in (-1.0, 1.0):
                for s2 in (-1.0, 1.0):
                    M = np.zeros((3, 3), dtype=np.float64)
                    M[0, p[0]] = s0
                    M[1, p[1]] = s1
                    M[2, p[2]] = s2
                    if np.linalg.det(M) > 0.5:
                        rots.append(M)
    return rots


OCT_ROTS = _octahedral_rotations()


def _pca_frame(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    c = pts.mean(axis=0)
    X = pts - c
    cov = (X.T @ X) / max(len(X), 1)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals = np.maximum(evals[order], 1e-15)
    U = evecs[:, order]
    if np.linalg.det(U) < 0:
        U[:, 2] = -U[:, 2]
    std_axes = np.sqrt(evals)
    r_rms = float(np.sqrt(evals.sum()))
    return c, U, std_axes, r_rms


def _rotation_angle_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    tr = float(np.trace(R1.T @ R2))
    c = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    return math.degrees(math.acos(c))


def _umeyama_weighted(
    src: np.ndarray,
    dst: np.ndarray,
    w: np.ndarray,
    *,
    allow_scale: bool = True,
    s_min: float = 1e-6,
    s_max: float = 1e6,
) -> tuple[np.ndarray, float, np.ndarray]:
    w = np.asarray(w, dtype=np.float64)
    w_sum = float(w.sum())
    if w_sum < 1e-12:
        return np.eye(3), 1.0, np.zeros(3)
    wn = w / w_sum
    mu_s = (wn[:, None] * src).sum(axis=0)
    mu_d = (wn[:, None] * dst).sum(axis=0)
    Xs = src - mu_s
    Xd = dst - mu_d
    var_s = float(np.sum(wn * np.sum(Xs * Xs, axis=1)))
    if var_s < 1e-15:
        return np.eye(3), 1.0, mu_d - mu_s
    H = (Xd.T * wn) @ Xs
    U, S, Vt = np.linalg.svd(H)
    d = np.ones(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        d[2] = -1.0
    R = U @ np.diag(d) @ Vt
    if allow_scale:
        s = float(np.sum(S * d) / var_s)
        s = float(np.clip(s, s_min, s_max))
    else:
        s = 1.0
    t = mu_d - s * (R @ mu_s)
    return R, s, t


def _build_quad_graph_laplacian(n_v: int, Q: np.ndarray) -> tuple[sparse.csc_matrix, np.ndarray]:
    e_list = [Q[:, [k, (k + 1) % 4]] for k in range(4)]
    edges = np.unique(np.sort(np.vstack(e_list), axis=1), axis=0)
    u, v = edges[:, 0], edges[:, 1]
    rows = np.concatenate([u, v])
    cols = np.concatenate([v, u])
    A = sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_v, n_v)).tocsc()
    deg = np.asarray(A.sum(axis=1)).ravel()
    L = sparse.diags(deg, format="csc") - A
    return L, edges


def _compute_face_relief_corr(
    V_tpl_local: np.ndarray,
    R: np.ndarray,
    s: float,
    t: np.ndarray,
    central_mask: np.ndarray,
    kdtree_in: cKDTree,
    P_in: np.ndarray,
) -> float:
    """High-pass facial relief correlation on central_face (nose/eyes/brow/mouth over smooth quadratic dome).

    In the template's local frame (where +Z = forward), fits a smooth quadratic dome z_dome(x, y)
    to the template's central face, then correlates:
      r_tpl = z_tpl - z_dome(x, y)   vs   r_in = z_in_local - z_dome(x_in, y_in)
    A real face has positive correlation (+0.55..+0.92: nose out, eye sockets in, lips/chin contour).
    A flat pedestal, smooth helmet, rock, clamp, or upside-down face scores near 0 or negative!
    """
    V_cf = V_tpl_local[central_mask]
    if len(V_cf) < 40:
        return 0.0
    Vt_world = s * (V_cf @ R.T) + t
    d, idx = kdtree_in.query(Vt_world, workers=1)
    # Transform matched input points into template's canonical local frame
    Y_loc = ((P_in[idx] - t) @ R) / max(s, 1e-12)

    # Fit smooth 6-param quadratic dome [1, x, y, x^2, xy, y^2] -> z on V_cf
    x, y, z = V_cf[:, 0], V_cf[:, 1], V_cf[:, 2]
    A_tpl = np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])
    coef, _, _, _ = np.linalg.lstsq(A_tpl, z, rcond=None)
    r_tpl = z - (A_tpl @ coef)

    # Evaluate the SAME quadratic dome at matched input (x, y) -> input's residual Z relief!
    xi, yi, zi = Y_loc[:, 0], Y_loc[:, 1], Y_loc[:, 2]
    A_in = np.column_stack([np.ones_like(xi), xi, yi, xi * xi, xi * yi, yi * yi])
    r_in = zi - (A_in @ coef)

    # Only use vertices reasonably close to input (within 0.08 D_tpl) so gross misses penalize via zeros
    close = (d / max(s, 1e-12)) <= 0.08
    if int(close.sum()) < 30:
        return -1.0
    r_in_eff = np.where(close, r_in, 0.0)
    r_t = r_tpl - r_tpl.mean()
    r_i = r_in_eff - r_in_eff.mean()
    denom = float(np.linalg.norm(r_t) * np.linalg.norm(r_i))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(r_t, r_i) / denom)


def _score_pose_fast(
    V_sub: np.ndarray,
    N_sub: np.ndarray,
    R: np.ndarray,
    s: float,
    t: np.ndarray,
    kdtree_in: cKDTree,
    N_in: np.ndarray,
    P_in_check: np.ndarray | None = None,
    *,
    full_reverse: bool = False,
    relief_args: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> float:
    """Fast normal-compatible trimmed bidirectional score (lower is better, dimensionless in D_tpl)."""
    Vt = s * (V_sub @ R.T) + t
    Nt = N_sub @ R.T
    d, idx = kdtree_in.query(Vt, workers=1)
    d_rel = d / max(s, 1e-12)
    dots = np.sum(Nt * N_in[idx], axis=1)
    cost_fwd = np.minimum(d_rel, 0.14) + 0.085 * (1.0 - np.clip(dots, -0.5, 1.0))
    k_keep = max(1, int(0.85 * len(cost_fwd)))
    e_fwd = float(np.partition(cost_fwd, k_keep - 1)[:k_keep].mean())

    e_rev = e_fwd
    if P_in_check is not None and len(P_in_check) > 0:
        if full_reverse:
            # Body mode: MUST cover the full input mesh (prevents shrinking template into torso!)
            sub_tree = cKDTree(Vt)
            d_rev, _ = sub_tree.query(P_in_check, workers=1)
            d_rev_rel = np.minimum(d_rev / max(s, 1e-12), 0.16)
            k_rev = max(1, int(0.90 * len(d_rev_rel)))
            e_rev = float(np.partition(d_rev_rel, k_rev - 1)[:k_rev].mean())
            score = 0.55 * e_fwd + 0.45 * e_rev
        else:
            # Head mode: reverse check inside template bbox (allows plinths/shoulders outside bbox)
            lo = Vt.min(axis=0) - 0.05 * s
            hi = Vt.max(axis=0) + 0.05 * s
            in_box = np.all((P_in_check >= lo) & (P_in_check <= hi), axis=1)
            if int(in_box.sum()) >= 25:
                sub_tree = cKDTree(Vt)
                d_rev, _ = sub_tree.query(P_in_check[in_box], workers=1)
                d_rev_rel = np.minimum(d_rev / max(s, 1e-12), 0.14)
                k_rev = max(1, int(0.75 * len(d_rev_rel)))
                e_rev = float(np.partition(d_rev_rel, k_rev - 1)[:k_rev].mean())
                score = 0.72 * e_fwd + 0.28 * e_rev
            else:
                score = e_fwd + 0.06
    else:
        score = e_fwd

    # For heads: add anatomical high-pass facial relief term (separates real faces from flat pedestals/helmets!)
    if relief_args is not None:
        V_loc_all, cf_mask, P_in_full = relief_args
        rcorr = _compute_face_relief_corr(V_loc_all, R, s, t, cf_mask, kdtree_in, P_in_full)
        score += 0.032 * (1.0 - max(-0.5, rcorr))
    return score


def _rigid_icp_refine(
    V_tpl: np.ndarray,
    N_tpl: np.ndarray,
    R0: np.ndarray,
    s0: float,
    t0: np.ndarray,
    kdtree_in: cKDTree,
    P_in: np.ndarray,
    N_in: np.ndarray,
    *,
    iters: int = 18,
    s_bounds: tuple[float, float] | None = None,
) -> tuple[np.ndarray, float, np.ndarray]:
    R, s, t = R0.copy(), float(s0), t0.copy()
    s_lo = s0 * 0.65 if s_bounds is None else s_bounds[0]
    s_hi = s0 * 1.55 if s_bounds is None else s_bounds[1]

    for it in range(iters):
        Vt = s * (V_tpl @ R.T) + t
        Nt = N_tpl @ R.T
        d, idx = kdtree_in.query(Vt, workers=1)
        d_rel = d / max(s, 1e-12)
        dots = np.sum(Nt * N_in[idx], axis=1)
        cutoff = 0.14 if it < 5 else (0.09 if it < 11 else 0.055)
        dot_min = 0.10 if it < 4 else 0.25
        valid = (d_rel < cutoff) & (dots > dot_min)
        if int(valid.sum()) < max(20, int(0.15 * len(V_tpl))):
            valid = (d_rel < 0.24) & (dots > -0.1)
            if int(valid.sum()) < 15:
                break
        sigma = max(0.02, float(np.median(d_rel[valid])) * 1.5)
        w = np.zeros(len(V_tpl), dtype=np.float64)
        w[valid] = (np.clip(dots[valid], 0.05, 1.0) ** 2) / (1.0 + (d_rel[valid] / sigma) ** 2)
        R_new, s_new, t_new = _umeyama_weighted(
            V_tpl[valid], P_in[idx[valid]], w[valid], allow_scale=True, s_min=s_lo, s_max=s_hi
        )
        if _rotation_angle_deg(R, R_new) < 0.15 and abs(s_new - s) / max(s, 1e-9) < 1e-3:
            R, s, t = R_new, s_new, t_new
            break
        R, s, t = R_new, s_new, t_new
    return R, s, t


def _multistart_init(
    tpl: LoadedTemplate,
    P_in: np.ndarray,
    N_in: np.ndarray,
    kdtree_in: cKDTree,
) -> tuple[list[dict[str, Any]], float]:
    """Area-uniform landmark-free multi-start rigid+scale initialisation.

    Uses area-uniform template surface samples so PCA centroids & RMS scales match the
    area-uniform input samples without vertex-density bias. Keeps top starts PER REGION so
    a symmetric pedestal at one end never crowds out the head at the other end!
    """
    lod0 = tpl.lods[0]
    lod2 = tpl.lods[2]
    V0, Q0, N0 = lod0["V"], lod0["Q"], lod0["N_rest"]
    V2, Q2 = lod2["V"], lod2["Q"]

    c_in, U_in, std_in, r_in = _pca_frame(P_in)
    diag_in = float(np.linalg.norm(P_in.max(0) - P_in.min(0)))
    P_check = P_in[::4]

    per_region_selected: list[dict[str, Any]] = []

    if tpl.kind == "head":
        # Area-uniform samples on template face_core & head_only for exact unbiased PCA & fast scoring!
        fc2 = lod2["face_core"]
        ho2 = lod2["head_only"]
        Q_fc = Q2[fc2[Q2].all(axis=1)]
        Q_ho = Q2[ho2[Q2].all(axis=1)]
        P_fc_u, N_fc_u = sample_surface_uniform(V2, Q_fc, 350, seed=11, smooth_normals=False)
        P_ho_u, N_ho_u = sample_surface_uniform(V2, Q_ho, 420, seed=12, smooth_normals=False)
        c_fc, U_fc, _, r_fc = _pca_frame(P_fc_u)
        c_ho, U_ho, _, r_ho = _pca_frame(P_ho_u)

        fc0_idx = np.flatnonzero(lod0["face_core"])
        ho0_idx = np.flatnonzero(lod0["head_only"])
        relief_args = (V0, lod0["central_face"], P_in)

        proj_u1 = (P_in - c_in) @ U_in[:, 0]
        p_lo, p_hi = float(proj_u1.min()), float(proj_u1.max())
        span = max(p_hi - p_lo, 1e-9)

        regions: list[tuple[str, np.ndarray, int]] = [("global", P_in, 4)]
        aspect = float(std_in[0] / max(std_in[1], 1e-9))
        if aspect > 1.25:
            # Both ends of major axis (never assumes +Y up!)
            for sgn_name, sgn in (("pos_u1", 1.0), ("neg_u1", -1.0)):
                for frac in (0.45,):
                    mask = (proj_u1 >= (p_hi - frac * span)) if sgn > 0 else (proj_u1 <= (p_lo + frac * span))
                    if int(mask.sum()) >= 200:
                        regions.append((f"{sgn_name}_{int(frac*100)}", P_in[mask], 4))

        for reg_name, P_reg, keep_k in regions:
            c_r, U_r, _, r_r = _pca_frame(P_reg)
            reg_props = []
            # Face-core starts (handles masks & front-relief busts)
            s_fc = r_r / max(r_fc, 1e-9)
            for O in OCT_ROTS:
                R = U_r @ O @ U_fc.T
                t = c_r - s_fc * (R @ c_fc)
                sc = _score_pose_fast(
                    P_fc_u, N_fc_u, R, s_fc, t, kdtree_in, N_in, P_check,
                    full_reverse=False, relief_args=relief_args,
                )
                reg_props.append((sc, R, s_fc, t, f"{reg_name}:face_core", fc0_idx))
            # Head-only starts (handles full heads)
            s_ho = r_r / max(r_ho, 1e-9)
            for O in OCT_ROTS:
                R = U_r @ O @ U_ho.T
                t = c_r - s_ho * (R @ c_ho)
                sc = _score_pose_fast(
                    P_ho_u, N_ho_u, R, s_ho, t, kdtree_in, N_in, P_check,
                    full_reverse=False, relief_args=relief_args,
                )
                reg_props.append((sc, R, s_ho, t, f"{reg_name}:head_only", ho0_idx))

            reg_props.sort(key=lambda x: x[0])
            kept_reg: list[dict[str, Any]] = []
            for sc, R, s, t, tag, act in reg_props:
                if all(_rotation_angle_deg(R, p["R"]) >= 28.0 for p in kept_reg):
                    kept_reg.append({"init_score": sc, "R": R, "s": s, "t": t, "tag": tag, "active_idx": act})
                    if len(kept_reg) >= keep_k:
                        break
            per_region_selected.extend(kept_reg)

        eval_P, eval_N = P_fc_u, N_fc_u
        full_rev = False
        eval_relief = relief_args
    else:
        # Body template: area-uniform surface samples for exact unbiased centroid & RMS scale!
        P_b_u, N_b_u = sample_surface_uniform(V2, Q2, 500, seed=13, smooth_normals=False)
        c_b, U_b, _, r_b = _pca_frame(P_b_u)
        s_b = r_in / max(r_b, 1e-9)
        b_idx = np.arange(len(V0))
        reg_props = []
        for O in OCT_ROTS:
            R = U_in @ O @ U_b.T
            t = c_in - s_b * (R @ c_b)
            sc = _score_pose_fast(P_b_u, N_b_u, R, s_b, t, kdtree_in, N_in, P_check, full_reverse=True)
            reg_props.append((sc, R, s_b, t, "global:body", b_idx))
        reg_props.sort(key=lambda x: x[0])
        for sc, R, s, t, tag, act in reg_props:
            if all(_rotation_angle_deg(R, p["R"]) >= 28.0 for p in per_region_selected):
                per_region_selected.append({"init_score": sc, "R": R, "s": s, "t": t, "tag": tag, "active_idx": act})
                if len(per_region_selected) >= 8:
                    break
        eval_P, eval_N = P_b_u, N_b_u
        full_rev = True
        eval_relief = None

    # Refine every kept start with rigid + scale ICP, then score consistently!
    refined = []
    for cand in per_region_selected:
        act = cand["active_idx"]
        s_lo = max(0.22 * diag_in, cand["s"] * 0.65)
        s_hi = min(2.40 * diag_in, cand["s"] * 1.55)
        R_r, s_r, t_r = _rigid_icp_refine(
            V0[act], N0[act], cand["R"], cand["s"], cand["t"],
            kdtree_in, P_in, N_in, iters=18, s_bounds=(s_lo, s_hi),
        )
        sc_eval = _score_pose_fast(
            eval_P, eval_N, R_r, s_r, t_r, kdtree_in, N_in, P_check,
            full_reverse=full_rev, relief_args=eval_relief,
        )
        refined.append({
            "rigid_score": sc_eval,
            "R": R_r,
            "s": s_r,
            "t": t_r,
            "tag": cand["tag"],
        })

    refined.sort(key=lambda x: x["rigid_score"])

    # Distinct-start margin: best vs runner-up differing by >= 35 deg rotation (in same or other region)
    best = refined[0]
    runner_up = best["rigid_score"] * 1.5
    for cand in refined[1:]:
        if _rotation_angle_deg(best["R"], cand["R"]) >= 35.0:
            runner_up = cand["rigid_score"]
            break
    margin = float(runner_up / max(best["rigid_score"], 1e-6))
    return refined, margin


def _fit_head_parametric(
    tpl: LoadedTemplate,
    R0: np.ndarray,
    s0: float,
    t0: np.ndarray,
    kdtree_in: cKDTree,
    P_in: np.ndarray,
    N_in: np.ndarray,
    *,
    iters: int = 8,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit ICT-FaceKit 21-mode linear shape basis + rigid similarity on LOD1; return (R, s, t, beta, V_loc_hi, V_world_hi)."""
    lod1 = tpl.lods[1]
    lod2 = tpl.lods[2]
    rep1 = lod1["rep_fine"]
    V1_rest = lod1["V"]
    Q1 = lod1["Q"]
    B_hi = tpl.shape_basis
    assert B_hi is not None
    K = B_hi.shape[0]
    B1 = B_hi[:, rep1, :]
    ho1 = lod1["head_only"]
    fc1 = lod1["face_core"]

    R, s, t = R0.copy(), float(s0), t0.copy()
    beta = np.zeros(K, dtype=np.float64)
    s_lo, s_hi = s0 * 0.72, s0 * 1.38

    for it in range(iters):
        V_loc = V1_rest + np.tensordot(beta, B1, axes=(0, 0))
        N_loc = compute_vertex_normals(V_loc, Q1)
        Vt = s * (V_loc @ R.T) + t
        Nt = N_loc @ R.T
        d, idx = kdtree_in.query(Vt, workers=1)
        d_rel = d / max(s, 1e-12)
        dots = np.sum(Nt * N_in[idx], axis=1)
        cutoff = 0.085 if it < 3 else 0.055
        valid = ho1 & (d_rel < cutoff) & (dots > 0.25)
        if int(valid.sum()) < 80:
            valid = ho1 & (d_rel < 0.14) & (dots > 0.05)
            if int(valid.sum()) < 40:
                break
        sigma = max(0.015, float(np.median(d_rel[valid])) * 1.5)
        w = np.zeros(len(V1_rest), dtype=np.float64)
        region_boost = np.where(fc1, 2.2, 0.6)
        w[valid] = region_boost[valid] * (np.clip(dots[valid], 0.05, 1.0) ** 2) / (1.0 + (d_rel[valid] / sigma) ** 2)

        R, s, t = _umeyama_weighted(V_loc[valid], P_in[idx[valid]], w[valid], allow_scale=True, s_min=s_lo, s_max=s_hi)

        Y_loc = ((P_in[idx[valid]] - t) @ R) / max(s, 1e-12)
        res = Y_loc - V1_rest[valid]
        Bv = B1[:, valid, :]
        wv = w[valid]
        B_flat = Bv.reshape(K, -1)
        w_flat = np.repeat(wv, 3)
        res_flat = res.reshape(-1)
        H = (B_flat * w_flat[None, :]) @ B_flat.T
        lam = 0.010 * float(wv.sum())
        H[np.diag_indices(K)] += lam
        rhs = (B_flat * w_flat[None, :]) @ res_flat
        beta = np.clip(np.linalg.solve(H, rhs), -2.5, 2.5)

    V_loc_hi = lod2["V"] + np.tensordot(beta, B_hi, axes=(0, 0))
    V_param_hi = s * (V_loc_hi @ R.T) + t
    return R, s, t, beta, V_loc_hi, V_param_hi


def _fit_body_parametric(
    tpl: LoadedTemplate,
    R0: np.ndarray,
    s0: float,
    t0: np.ndarray,
    kdtree_in: cKDTree,
    P_in: np.ndarray,
    N_in: np.ndarray,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit MakeHuman 17-joint LBS pose + mild proportion scale on LOD0; return V_param on LOD2."""
    lod0 = tpl.lods[0]
    lod2 = tpl.lods[2]
    V0 = lod0["V"]
    Q0 = lod0["Q"]
    W0 = lod0["W"]
    assert tpl.joint_names is not None and tpl.joint_parents is not None and tpl.joint_pos is not None
    jnames = tpl.joint_names
    parents = tpl.joint_parents
    jpos = tpl.joint_pos
    jmap = {n: i for i, n in enumerate(jnames)}

    R, s, t = R0.copy(), float(s0), t0.copy()
    scale_xyz = np.ones(3, dtype=np.float64)
    rotvecs = np.zeros((len(jnames), 3), dtype=np.float64)
    P_sub = P_in[::3]

    def eval_posed_v0(sxyz: np.ndarray, rv: np.ndarray) -> np.ndarray:
        return lbs_pose_body(V0 * sxyz[None, :], jpos * sxyz[None, :], parents, W0, rv)

    def objective(sxyz: np.ndarray, rv: np.ndarray, R_c: np.ndarray, s_c: float, t_c: np.ndarray, subset: np.ndarray | None = None) -> float:
        Vl = eval_posed_v0(sxyz, rv)
        Vt = s_c * (Vl @ R_c.T) + t_c
        Nl = compute_vertex_normals(Vl, Q0)
        Nt = Nl @ R_c.T
        Vt_q, Nt_q = (Vt[subset], Nt[subset]) if subset is not None else (Vt, Nt)
        d, idx = kdtree_in.query(Vt_q, workers=1)
        d_rel = d / max(s_c, 1e-12)
        dots = np.sum(Nt_q * N_in[idx], axis=1)
        e_fwd = float(np.mean(np.minimum(d_rel, 0.14) + 0.06 * (1.0 - np.clip(dots, -0.3, 1.0))))
        if subset is None:
            tr_tpl = cKDTree(Vt)
            d_rev, _ = tr_tpl.query(P_sub, workers=1)
            d_rev_rel = np.minimum(d_rev / max(s_c, 1e-12), 0.14)
            k_rev = max(1, int(0.92 * len(d_rev_rel)))
            e_rev = float(np.partition(d_rev_rel, k_rev - 1)[:k_rev].mean())
            return 0.52 * e_fwd + 0.48 * e_rev
        else:
            # Bidirectional on full body tree restricted to region near the active limb
            lo = Vt_q.min(0) - 0.08 * s_c
            hi = Vt_q.max(0) + 0.08 * s_c
            in_b = np.all((P_sub >= lo) & (P_sub <= hi), axis=1)
            if int(in_b.sum()) >= 20:
                tr_all = cKDTree(Vt)
                d_rev, _ = tr_all.query(P_sub[in_b], workers=1)
                e_rev = float(np.mean(np.minimum(d_rev / max(s_c, 1e-12), 0.14)))
                return 0.50 * e_fwd + 0.50 * e_rev
            return e_fwd

    children = defaultdict(list)
    for j, p in enumerate(parents):
        if p >= 0:
            children[p].append(j)

    def subtree(j: int) -> list[int]:
        out = [j]
        for c in children[j]:
            out.extend(subtree(c))
        return out

    joint_subsets: dict[str, np.ndarray] = {}
    for jn in ("spine_low", "spine_high", "neck", "l_shoulder", "l_elbow", "r_shoulder", "r_elbow", "l_hip", "l_knee", "r_hip", "r_knee"):
        st = subtree(jmap[jn])
        joint_subsets[jn] = np.flatnonzero(W0[:, st].sum(axis=1) > 0.15)

    dof_specs = [
        ("spine_low", [0, 1, 2], 22.0),
        ("spine_high", [0, 1, 2], 18.0),
        ("neck", [0, 1, 2], 28.0),
        ("l_shoulder", [0, 1, 2], 42.0),
        ("r_shoulder", [0, 1, 2], 42.0),
        ("l_elbow", [1, 2], 45.0),
        ("r_elbow", [1, 2], 45.0),
        ("l_hip", [0, 1, 2], 42.0),
        ("r_hip", [0, 1, 2], 42.0),
        ("l_knee", [0], 45.0),
        ("r_knee", [0], 45.0),
    ]

    for macro in range(2):
        Vl = eval_posed_v0(scale_xyz, rotvecs)
        Nl = compute_vertex_normals(Vl, Q0)
        R, s, t = _rigid_icp_refine(
            Vl, Nl, R, s, t, kdtree_in, P_in, N_in, iters=12, s_bounds=(s0 * 0.72, s0 * 1.38)
        )

        step_sc = 0.04 if macro == 0 else 0.02
        cur_obj = objective(scale_xyz, rotvecs, R, s, t)
        for ax in range(3):
            for delta in (-step_sc, step_sc):
                cand = scale_xyz.copy()
                cand[ax] = float(np.clip(cand[ax] + delta, 0.85, 1.18))
                val = objective(cand, rotvecs, R, s, t)
                if val < cur_obj - 1e-5:
                    scale_xyz = cand
                    cur_obj = val

        step_deg_list = [12.0, 5.0] if macro == 0 else [5.0, 2.5]
        for jn, axes, lim_deg in dof_specs:
            ji = jmap[jn]
            sub = joint_subsets[jn]
            lim_rad = math.radians(lim_deg)
            cur_val = objective(scale_xyz, rotvecs, R, s, t, sub)
            for step_deg in step_deg_list:
                step_r = math.radians(step_deg)
                for ax in axes:
                    best_v = cur_val
                    best_a = rotvecs[ji, ax]
                    for mult in (-2, -1, 1, 2) if step_deg >= 10.0 else (-1, 1):
                        cand_a = float(np.clip(rotvecs[ji, ax] + mult * step_r, -lim_rad, lim_rad))
                        if abs(cand_a - rotvecs[ji, ax]) < 1e-6:
                            continue
                        rv_try = rotvecs.copy()
                        rv_try[ji, ax] = cand_a
                        val = objective(scale_xyz, rv_try, R, s, t, sub)
                        if val < best_v - 1e-5:
                            best_v = val
                            best_a = cand_a
                    if best_a != rotvecs[ji, ax]:
                        rotvecs[ji, ax] = best_a
                        cur_val = best_v

    Vl = eval_posed_v0(scale_xyz, rotvecs)
    Nl = compute_vertex_normals(Vl, Q0)
    R, s, t = _rigid_icp_refine(
        Vl, Nl, R, s, t, kdtree_in, P_in, N_in, iters=12, s_bounds=(s0 * 0.72, s0 * 1.38)
    )

    V_loc_hi = lbs_pose_body(lod2["V"] * scale_xyz[None, :], jpos * scale_xyz[None, :], parents, lod2["W"], rotvecs)
    V_param_hi = s * (V_loc_hi @ R.T) + t
    return R, s, t, scale_xyz, rotvecs, V_param_hi


def _amberg_affine_nicp(
    V_init: np.ndarray,
    Q: np.ndarray,
    kdtree_in: cKDTree,
    P_in: np.ndarray,
    N_in: np.ndarray,
    scale_ref: float,
    *,
    alphas: tuple[float, ...] = (35.0, 14.0, 6.0, 2.5),
    inner_iters: int = 3,
    gamma: float = 1.0,
) -> np.ndarray:
    """Amberg, Romdhani & Vetter (CVPR 2007) Optimal Step Nonrigid ICP (per-vertex 3x4 affine)."""
    n_v = len(V_init)
    c0 = V_init.mean(axis=0)
    V0 = (V_init - c0) / max(scale_ref, 1e-12)
    L, _ = _build_quad_graph_laplacian(n_v, Q)

    G2 = sparse.diags([1.0, 1.0, 1.0, gamma * gamma], format="csc")
    K_stiff = sparse.kron(L, G2, format="csc")
    K_anchor = sparse.kron(sparse.eye(n_v, format="csc"), G2, format="csc")

    X_id = np.zeros((4 * n_v, 3), dtype=np.float64)
    X_id[0::4, 0] = 1.0
    X_id[1::4, 1] = 1.0
    X_id[2::4, 2] = 1.0

    V0_h = np.hstack([V0, np.ones((n_v, 1), dtype=np.float64)])
    ii = np.repeat(np.arange(n_v), 16)
    r_loc = np.tile(np.repeat(np.arange(4), 4), n_v)
    c_loc = np.tile(np.tile(np.arange(4), 4), n_v)
    blk_rows = 4 * ii + r_loc
    blk_cols = 4 * ii + c_loc
    outer_v = np.einsum("ni,nj->nij", V0_h, V0_h).reshape(-1)

    V_cur_world = V_init.copy()
    rho_anchor = 0.08

    for stage_i, alpha in enumerate(alphas):
        cutoff = 0.08 if stage_i == 0 else (0.06 if stage_i == 1 else 0.045)
        dot_min = 0.25 if stage_i == 0 else 0.32
        for _ in range(inner_iters):
            N_cur = compute_vertex_normals(V_cur_world, Q)
            d, idx = kdtree_in.query(V_cur_world, workers=1)
            d_rel = d / max(scale_ref, 1e-12)
            dots = np.sum(N_cur * N_in[idx], axis=1)
            valid = (d_rel < cutoff) & (dots > dot_min)
            if int(valid.sum()) < 20:
                return V_cur_world
            sigma = max(0.012, float(np.median(d_rel[valid])) * 1.4)
            w = np.zeros(n_v, dtype=np.float64)
            w[valid] = (np.clip(dots[valid], 0.1, 1.0) ** 2) / (1.0 + (d_rel[valid] / sigma) ** 2)

            U_norm = (P_in[idx] - c0) / max(scale_ref, 1e-12)
            w_rep = np.repeat(w, 16)
            DtWD = sparse.csc_matrix((w_rep * outer_v, (blk_rows, blk_cols)), shape=(4 * n_v, 4 * n_v))
            LHS = DtWD + alpha * K_stiff + rho_anchor * K_anchor

            RHS = (w[:, None, None] * V0_h[:, :, None] * U_norm[:, None, :]).reshape(4 * n_v, 3)
            RHS += rho_anchor * (K_anchor @ X_id)

            X = spsolve(LHS, RHS)
            X_blk = X.reshape(n_v, 4, 3)
            V_new_world = np.einsum("ni,nij->nj", V0_h, X_blk) * scale_ref + c0
            delta = float(np.linalg.norm(V_new_world - V_cur_world, axis=1).mean()) / max(scale_ref, 1e-12)
            V_cur_world = V_new_world
            if delta < 3e-4:
                break
    return V_cur_world


def _fine_biharmonic_nicp(
    V_base: np.ndarray,
    Q: np.ndarray,
    kdtree_in: cKDTree,
    P_in: np.ndarray,
    N_in: np.ndarray,
    scale_ref: float,
    *,
    schedule: tuple[tuple[float, float], ...] = ((16.0, 55.0), (8.0, 24.0), (4.0, 11.0)),
    inner_iters: int = 2,
) -> np.ndarray:
    """Fine-LOD stiffness-scheduled membrane+biharmonic N-ICP keeping quad edge-stretch smoothly bounded."""
    n_v = len(V_base)
    L, _ = _build_quad_graph_laplacian(n_v, Q)
    LtL = (L.T @ L).tocsc()
    I_anchor = sparse.eye(n_v, format="csc")

    V_cur = V_base.copy()
    for si, (am, ab) in enumerate(schedule):
        cutoff = 0.055 if si == 0 else (0.042 if si == 1 else 0.032)
        for _ in range(inner_iters):
            N_cur = compute_vertex_normals(V_cur, Q)
            d, idx = kdtree_in.query(V_cur, workers=1)
            d_rel = d / max(scale_ref, 1e-12)
            dots = np.sum(N_cur * N_in[idx], axis=1)
            valid = (d_rel < cutoff) & (dots > 0.35)
            if int(valid.sum()) < 40:
                return V_cur
            sigma = max(0.010, float(np.median(d_rel[valid])) * 1.5)
            w = np.zeros(n_v, dtype=np.float64)
            w[valid] = (np.clip(dots[valid], 0.1, 1.0) ** 2) / (1.0 + (d_rel[valid] / sigma) ** 2)

            LHS = sparse.diags(w, format="csc") + am * L + ab * LtL + 0.02 * I_anchor
            RHS = w[:, None] * (P_in[idx] - V_base)
            dV = spsolve(LHS, RHS)
            V_new = V_base + dV
            step = float(np.linalg.norm(V_new - V_cur, axis=1).mean()) / max(scale_ref, 1e-12)
            V_cur = V_new
            if step < 1.5e-4:
                break
    return V_cur


def _prolongate_lod0_to_lod2(
    tpl: LoadedTemplate,
    V_param_hi: np.ndarray,
    V_param_lo: np.ndarray,
    V_nicp_lo: np.ndarray,
) -> np.ndarray:
    lod0 = tpl.lods[0]
    lod2 = tpl.lods[2]
    n_hi = len(V_param_hi)
    dV_lo = V_nicp_lo - V_param_lo
    dV_hi = np.zeros((n_hi, 3), dtype=np.float64)
    counts = np.zeros(n_hi, dtype=np.float64)
    for ci, grp in enumerate(lod0["fine_groups"]):
        dV_hi[grp] += dV_lo[ci]
        counts[grp] += 1.0
    dV_hi /= np.maximum(counts[:, None], 1.0)
    L_hi, _ = _build_quad_graph_laplacian(n_hi, lod2["Q"])
    M = sparse.eye(n_hi, format="csc") + 3.0 * L_hi
    dV_smooth = spsolve(M, dV_hi)
    return V_param_hi + dV_smooth


def _project_hi_to_coarse_lod(V_hi: np.ndarray, lod_k: dict[str, Any]) -> np.ndarray:
    groups = lod_k["fine_groups"]
    rep = lod_k["rep_fine"]
    V_k = np.empty((len(groups), 3), dtype=np.float64)
    for ci, grp in enumerate(groups):
        if len(grp) == 1:
            V_k[ci] = V_hi[grp[0]]
        else:
            V_k[ci] = 0.55 * V_hi[rep[ci]] + 0.45 * V_hi[grp].mean(axis=0)
    return V_k


def _compute_edge_stretch_p95(V_ref: np.ndarray, V_fit: np.ndarray, Q: np.ndarray) -> float:
    _, edges = _build_quad_graph_laplacian(len(V_ref), Q)
    l0 = np.linalg.norm(V_ref[edges[:, 0]] - V_ref[edges[:, 1]], axis=1)
    l1 = np.linalg.norm(V_fit[edges[:, 0]] - V_fit[edges[:, 1]], axis=1)
    ok = l0 > 1e-12
    ratio = l1[ok] / l0[ok]
    sym_stretch = np.maximum(ratio, 1.0 / np.maximum(ratio, 1e-6))
    return float(np.quantile(sym_stretch, 0.95))


def _trim_unsupported_quads(
    V: np.ndarray,
    Q: np.ndarray,
    kdtree_in: cKDTree,
    scale_ref: float,
    *,
    full_keep_threshold: float = 0.85,
    vert_dist_tol: float = 0.055,
) -> tuple[np.ndarray, np.ndarray, bool, float]:
    d, _ = kdtree_in.query(V, workers=1)
    d_rel = d / max(scale_ref, 1e-12)
    supported_v = d_rel <= vert_dist_tol
    if float(supported_v.mean()) >= full_keep_threshold:
        return V, Q, False, 1.0

    q_sup = supported_v[Q].sum(axis=1) >= 3
    if int(q_sup.sum()) < 20:
        return V, Q, False, 1.0

    keep_idx = np.flatnonzero(q_sup)
    e2q: dict[tuple[int, int], list[int]] = defaultdict(list)
    for local_i, qi in enumerate(keep_idx):
        q = Q[qi]
        for k in range(4):
            a, b = int(q[k]), int(q[(k + 1) % 4])
            e2q[(min(a, b), max(a, b))].append(local_i)

    visited = np.zeros(len(keep_idx), dtype=bool)
    best_comp: list[int] = []
    for i in range(len(keep_idx)):
        if visited[i]:
            continue
        comp = []
        dq = deque([i])
        visited[i] = True
        while dq:
            u = dq.popleft()
            comp.append(u)
            q = Q[keep_idx[u]]
            for k in range(4):
                a, b = int(q[k]), int(q[(k + 1) % 4])
                for nb in e2q[(min(a, b), max(a, b))]:
                    if not visited[nb]:
                        visited[nb] = True
                        dq.append(nb)
        if len(comp) > len(best_comp):
            best_comp = comp

    Q_sub = Q[keep_idx[best_comp]]
    used = np.unique(Q_sub)
    remap = np.full(len(V), -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    return V[used].copy(), remap[Q_sub].astype(np.int32), True, float(len(Q_sub) / max(len(Q), 1))


def compute_feature_loop_alignment(
    V_fit_hi: np.ndarray,
    loops_hi: dict[str, list[int]],
    V_in: np.ndarray,
    F_in: np.ndarray,
    kdtree_in: cKDTree,
    scale_ref: float,
    support_mask: np.ndarray,
) -> dict[str, Any]:
    diag_in = float(np.linalg.norm(V_in.max(0) - V_in.min(0)))
    creases = extract_mesh_creases(V_in, F_in, quantile=0.85, max_points=12000)
    if len(creases) < 20:
        return {"error": "insufficient input creases"}
    ctree = cKDTree(creases)

    per_loop: dict[str, dict[str, float]] = {}
    all_loop_d = []
    for lname, idxs in loops_hi.items():
        arr = np.asarray(idxs, dtype=np.int32)
        arr = arr[support_mask[arr]]
        if len(arr) < 3:
            continue
        pts = V_fit_hi[arr]
        d_c, _ = ctree.query(pts, workers=1)
        d_rel_in = d_c / max(diag_in, 1e-12)
        d_rel_tpl = d_c / max(scale_ref, 1e-12)
        per_loop[lname] = {
            "n_verts": int(len(arr)),
            "median_pct_diag_in": round(float(np.median(d_rel_in)) * 100.0, 3),
            "mean_pct_diag_in": round(float(np.mean(d_rel_in)) * 100.0, 3),
            "median_pct_tpl": round(float(np.median(d_rel_tpl)) * 100.0, 3),
        }
        all_loop_d.append(d_rel_in)

    sup_idx = np.flatnonzero(support_mask)
    if len(sup_idx) > 0:
        d_null, _ = ctree.query(V_fit_hi[sup_idx], workers=1)
        null_med = float(np.median(d_null) / max(diag_in, 1e-12))
    else:
        null_med = float("nan")

    if all_loop_d:
        comb = np.concatenate(all_loop_d)
        loop_med = float(np.median(comb))
        loop_mean = float(np.mean(comb))
        enrichment = float(loop_med / max(null_med, 1e-9)) if math.isfinite(null_med) else float("nan")
    else:
        loop_med = loop_mean = enrichment = float("nan")

    return {
        "n_input_crease_pts": int(len(creases)),
        "loops_median_pct_diag_in": round(loop_med * 100.0, 3) if math.isfinite(loop_med) else None,
        "loops_mean_pct_diag_in": round(loop_mean * 100.0, 3) if math.isfinite(loop_mean) else None,
        "null_uniform_median_pct_diag_in": round(null_med * 100.0, 3) if math.isfinite(null_med) else None,
        "crease_enrichment_ratio": round(enrichment, 3) if math.isfinite(enrichment) else None,
        "per_loop": per_loop,
    }


def _compute_head_anatomy_checks(
    tpl: LoadedTemplate,
    V_final_hi: np.ndarray,
    P_in: np.ndarray,
) -> tuple[float, float, float]:
    """Measure local bilateral symmetry around fitted head's mid-sagittal X=0 plane and nose-over-mouth relief.

    Returns (local_sym_med, local_sym_p85, nose_mth_ratio) in dimensionless D_tpl units.
    """
    assert tpl.lm68_hi is not None and tpl.face_front_hi is not None
    V2_rest = tpl.lods[2]["V"]
    ff = tpl.face_front_hi
    lm68 = tpl.lm68_hi
    R, s_fit, t_fit = _umeyama_weighted(V2_rest[ff], V_final_hi[ff], np.ones(int(ff.sum())))

    Pi_loc = ((P_in - t_fit) @ R) / max(s_fit, 1e-12)
    chin_y = float(V2_rest[lm68[8], 1])

    # 1. Local bilateral symmetry of the input inside the head region around X=0
    in_head = (Pi_loc[:, 1] >= chin_y - 0.04) & (np.linalg.norm(Pi_loc - np.array([0.0, 0.05, 0.05]), axis=1) <= 0.52)
    P_h = Pi_loc[in_head]
    if len(P_h) >= 60:
        P_mir = P_h.copy()
        P_mir[:, 0] = -P_mir[:, 0]
        h_tree = cKDTree(P_h)
        d_sym, _ = h_tree.query(P_mir, workers=1)
        sym_med = float(np.median(d_sym))
        sym_p85 = float(np.quantile(d_sym, 0.85))
    else:
        sym_med, sym_p85 = 1.0, 1.0

    # 2. Nose-tip protrusion ahead of mouth along +Z in the canonical face frame
    lm_loc = V2_rest[lm68]
    front_p = Pi_loc[Pi_loc[:, 2] > 0.04]
    if len(front_p) >= 30:
        t2 = cKDTree(front_p[:, :2])

        def _z_at(xy: np.ndarray) -> np.ndarray:
            vals = np.full(len(xy), np.nan, dtype=np.float64)
            # Tight 0.009 D_tpl cylinder takes outermost +Z surface (avoids inner nostril/mouth cavities
            # without ever overlapping nose into mouth!), falling back to nearest-2D within 0.04.
            hits = t2.query_ball_point(xy, r=0.009)
            d2, i2 = t2.query(xy, workers=1)
            for ii, h in enumerate(hits):
                if h:
                    vals[ii] = float(np.max(front_p[h, 2]))
                elif d2[ii] < 0.04:
                    vals[ii] = float(front_p[i2[ii], 2])
            return vals

        z_nose = _z_at(lm_loc[[30], :2])
        z_mth = _z_at(lm_loc[48:60, :2])
        dz_tpl = float(lm_loc[30, 2] - np.mean(lm_loc[48:60, 2]))
        if np.isfinite(z_nose[0]) and np.any(np.isfinite(z_mth)) and abs(dz_tpl) > 1e-6:
            nose_mth_ratio = float((float(z_nose[0]) - float(np.nanmean(z_mth))) / dz_tpl)
        else:
            nose_mth_ratio = 0.0
    else:
        nose_mth_ratio = 0.0

    return sym_med, sym_p85, nose_mth_ratio


def _evaluate_gate(
    tpl: LoadedTemplate,
    V_param_hi: np.ndarray,
    V_final_hi: np.ndarray,
    scale_ref: float,
    start_margin: float,
    kdtree_in: cKDTree,
    P_in: np.ndarray,
    N_in: np.ndarray,
    *,
    face_relief_corr: float | None = None,
) -> tuple[bool, dict[str, Any], list[str]]:
    lod2 = tpl.lods[2]
    Q_hi = lod2["Q"]
    if tpl.kind == "head" and tpl.face_front_hi is not None:
        core_mask = tpl.face_front_hi
    else:
        core_mask = np.ones(len(V_final_hi), dtype=bool)

    N_param = compute_vertex_normals(V_param_hi, Q_hi)
    dp, ip = kdtree_in.query(V_param_hi[core_mask], workers=1)
    dp_rel = dp / max(scale_ref, 1e-12)
    dot_p = np.sum(N_param[core_mask] * N_in[ip], axis=1)
    sup_p = (dp_rel <= 0.045) & (dot_p >= 0.25)
    param_core_cov = float(sup_p.mean())
    param_core_med = float(np.median(dp_rel[sup_p])) if np.any(sup_p) else 1.0
    param_normal_cos_med = float(np.median(dot_p[sup_p])) if np.any(sup_p) else -1.0

    N_fin = compute_vertex_normals(V_final_hi, Q_hi)
    df, idx_f = kdtree_in.query(V_final_hi[core_mask], workers=1)
    df_rel = df / max(scale_ref, 1e-12)
    dot_f = np.sum(N_fin[core_mask] * N_in[idx_f], axis=1)
    sup_f = (df_rel <= 0.025) & (dot_f >= 0.30)
    final_core_cov = float(sup_f.mean())
    final_core_med = float(np.median(df_rel[sup_f])) if np.any(sup_f) else 1.0
    final_core_p85 = float(np.quantile(df_rel[sup_f], 0.85)) if np.any(sup_f) else 1.0
    normal_cos_med = float(np.median(dot_f[sup_f])) if np.any(sup_f) else -1.0

    # Measure edge stretch on the core fitted region (parametric -> final N-ICP)
    Q_core = Q_hi[core_mask[Q_hi].all(axis=1)] if tpl.kind == "head" else Q_hi
    edge_stretch_p95 = _compute_edge_stretch_p95(V_param_hi, V_final_hi, Q_core)

    tree_tpl = cKDTree(V_final_hi)
    d_in, _ = tree_tpl.query(P_in, workers=1)
    d_in_rel = d_in / max(scale_ref, 1e-12)
    input_explained = float((d_in_rel <= 0.035).mean())
    unexplained_share = float(1.0 - input_explained)

    metrics: dict[str, Any] = {
        "template_kind": tpl.kind,
        "scale_tpl": round(float(scale_ref), 6),
        "param_core_cov": round(param_core_cov, 4),
        "param_core_med": round(param_core_med, 5),
        "param_normal_cos_med": round(param_normal_cos_med, 4),
        "final_core_cov": round(final_core_cov, 4),
        "final_core_med": round(final_core_med, 5),
        "final_core_p85": round(final_core_p85, 5),
        "normal_cos_med": round(normal_cos_med, 4),
        "edge_stretch_p95": round(edge_stretch_p95, 4),
        "start_margin": round(float(start_margin), 4),
        "input_explained_share": round(input_explained, 4),
        "unexplained_input_share": round(unexplained_share, 4),
    }

    reasons: list[str] = []
    thr = HEAD_GATE_THRESHOLDS if tpl.kind == "head" else BODY_GATE_THRESHOLDS

    if tpl.kind == "head":
        sym_med, sym_p85, nose_mth = _compute_head_anatomy_checks(tpl, V_final_hi, P_in)
        metrics["local_sym_med"] = round(sym_med, 4)
        metrics["local_sym_p85"] = round(sym_p85, 4)
        metrics["nose_mth_ratio"] = round(nose_mth, 3)
        if face_relief_corr is not None:
            metrics["face_relief_corr"] = round(float(face_relief_corr), 4)
        if sym_med > thr["local_sym_med_max"]:
            reasons.append(f"local_sym_med={sym_med:.4f}>{thr['local_sym_med_max']}")
        if sym_p85 > thr["local_sym_p85_max"]:
            reasons.append(f"local_sym_p85={sym_p85:.4f}>{thr['local_sym_p85_max']}")
        if nose_mth < thr["nose_mth_ratio_min"] or nose_mth > thr["nose_mth_ratio_max"]:
            reasons.append(f"nose_mth_ratio={nose_mth:.2f} not in [{thr['nose_mth_ratio_min']},{thr['nose_mth_ratio_max']}]")

    if param_core_cov < thr["param_core_cov_min"]:
        reasons.append(f"param_core_cov={param_core_cov:.3f}<{thr['param_core_cov_min']}")
    if param_core_med > thr["param_core_med_max"]:
        reasons.append(f"param_core_med={param_core_med:.4f}>{thr['param_core_med_max']}")
    if param_normal_cos_med < thr["param_normal_cos_med_min"]:
        reasons.append(f"param_normal_cos_med={param_normal_cos_med:.3f}<{thr['param_normal_cos_med_min']}")
    if final_core_cov < thr["final_core_cov_min"]:
        reasons.append(f"final_core_cov={final_core_cov:.3f}<{thr['final_core_cov_min']}")
    if final_core_med > thr["final_core_med_max"]:
        reasons.append(f"final_core_med={final_core_med:.4f}>{thr['final_core_med_max']}")
    if final_core_p85 > thr["final_core_p85_max"]:
        reasons.append(f"final_core_p85={final_core_p85:.4f}>{thr['final_core_p85_max']}")
    if normal_cos_med < thr["normal_cos_med_min"]:
        reasons.append(f"normal_cos_med={normal_cos_med:.3f}<{thr['normal_cos_med_min']}")
    if edge_stretch_p95 > thr["edge_stretch_p95_max"]:
        reasons.append(f"edge_stretch_p95={edge_stretch_p95:.3f}>{thr['edge_stretch_p95_max']}")
    if start_margin < thr["start_margin_min"]:
        reasons.append(f"start_margin={start_margin:.3f}<{thr['start_margin_min']}")
    if input_explained < thr["input_explained_min"]:
        reasons.append(f"input_explained={input_explained:.3f}<{thr['input_explained_min']}")

    return (len(reasons) == 0), metrics, reasons


def fit_template_to_mesh(
    tpl: LoadedTemplate,
    V_in: np.ndarray,
    F_in: np.ndarray,
    *,
    n_samples: int = 12000,
    seed: int = 42,
    trim_partial: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    P_in, N_in = sample_surface_uniform(V_in, F_in, n_samples=n_samples, seed=seed, smooth_normals=True)
    kdtree_in = cKDTree(P_in)

    # Stage 1: Landmark-free multi-start rigid + scale initialisation
    t_init0 = time.perf_counter()
    starts, rigid_margin = _multistart_init(tpl, P_in, N_in, kdtree_in)
    t_init = time.perf_counter() - t_init0

    # Stage 2: Parametric fit on top-K distinct starts (plus top start of each region for heads!)
    t_param0 = time.perf_counter()
    n_try = 4 if tpl.kind == "head" else 2
    distinct_try = [starts[0]]
    seen_regions = {starts[0]["tag"].split(":")[0]}
    # Ensure every major region's best start is represented in head parametric check
    if tpl.kind == "head":
        for c in starts[1:]:
            reg = c["tag"].split(":")[0]
            if reg not in seen_regions:
                seen_regions.add(reg)
                distinct_try.append(c)
    for c in starts[1:]:
        if len(distinct_try) >= n_try:
            break
        if all(_rotation_angle_deg(c["R"], p["R"]) >= 35.0 for p in distinct_try):
            distinct_try.append(c)

    param_runs = []
    lod2 = tpl.lods[2]
    core_hi = lod2["face_core"] if tpl.kind == "head" else np.ones(len(lod2["V"]), dtype=bool)
    for cand in distinct_try:
        if tpl.kind == "head":
            R_p, s_p, t_p, beta, V_loc_hi, V_param_hi = _fit_head_parametric(
                tpl, cand["R"], cand["s"], cand["t"], kdtree_in, P_in, N_in
            )
            rcorr = _compute_face_relief_corr(V_loc_hi, R_p, s_p, t_p, lod2["central_face"], kdtree_in, P_in)
            extra = {"beta_norm": round(float(np.linalg.norm(beta)), 3)}
        else:
            R_p, s_p, t_p, sxyz, rv, V_param_hi = _fit_body_parametric(
                tpl, cand["R"], cand["s"], cand["t"], kdtree_in, P_in, N_in
            )
            rcorr = None
            extra = {
                "scale_xyz": [round(float(x), 3) for x in sxyz],
                "max_joint_deg": round(float(np.rad2deg(np.linalg.norm(rv, axis=1).max())), 2),
            }
        Np = compute_vertex_normals(V_param_hi, lod2["Q"])
        dp, ip = kdtree_in.query(V_param_hi[core_hi], workers=1)
        dp_rel = dp / max(s_p, 1e-12)
        dotp = np.sum(Np[core_hi] * N_in[ip], axis=1)
        p_cost = np.minimum(dp_rel, 0.14) + 0.08 * (1.0 - np.clip(dotp, -0.5, 1.0))
        k_keep = max(1, int(0.85 * len(p_cost)))
        p_score = float(np.partition(p_cost, k_keep - 1)[:k_keep].mean())
        if rcorr is not None:
            p_score += 0.032 * (1.0 - max(-0.5, rcorr))
        param_runs.append({
            "p_score": p_score,
            "R": R_p,
            "s": s_p,
            "t": t_p,
            "V_param_hi": V_param_hi,
            "face_relief_corr": rcorr,
            "tag": cand["tag"],
            "extra": extra,
        })

    param_runs.sort(key=lambda x: x["p_score"])
    best_p = param_runs[0]
    runner_p = None
    for cand in param_runs[1:]:
        if _rotation_angle_deg(best_p["R"], cand["R"]) >= 35.0:
            runner_p = cand["p_score"]
            break
    param_margin = float(runner_p / max(best_p["p_score"], 1e-6)) if runner_p is not None else rigid_margin
    eff_margin = max(rigid_margin, param_margin)
    t_param = time.perf_counter() - t_param0

    V_param_hi = best_p["V_param_hi"]
    scale_ref = best_p["s"]

    # Stage 3: Coarse-to-fine Non-Rigid ICP (Amberg affine on LOD0 -> Prolongate -> Smooth Biharmonic on LOD2)
    t_nicp0 = time.perf_counter()
    V_param_lo = _project_hi_to_coarse_lod(V_param_hi, tpl.lods[0])
    V_nicp_lo = _amberg_affine_nicp(
        V_param_lo, tpl.lods[0]["Q"], kdtree_in, P_in, N_in, scale_ref,
        alphas=(35.0, 14.0, 6.0, 2.5), inner_iters=3,
    )
    V_prol_hi = _prolongate_lod0_to_lod2(tpl, V_param_hi, V_param_lo, V_nicp_lo)
    V_final_hi = _fine_biharmonic_nicp(
        V_prol_hi, lod2["Q"], kdtree_in, P_in, N_in, scale_ref,
        schedule=((16.0, 55.0), (8.0, 24.0), (4.0, 11.0)), inner_iters=2,
    )
    t_nicp = time.perf_counter() - t_nicp0

    # Stage 4: Fidelity & Unambiguity Gate
    accepted, metrics, reasons = _evaluate_gate(
        tpl, V_param_hi, V_final_hi, scale_ref, eff_margin, kdtree_in, P_in, N_in,
        face_relief_corr=best_p["face_relief_corr"],
    )
    metrics["rigid_start_margin"] = round(rigid_margin, 4)
    metrics["param_start_margin"] = round(param_margin, 4)
    metrics["init_tag"] = best_p["tag"]
    metrics.update(best_p["extra"])

    # Stage 5: Consistent 3-LOD ladder from fitted LOD2 (+ optional partial-scan trim)
    lods_fitted = []
    for k, lod_k in enumerate(tpl.lods):
        V_k = V_final_hi if k == len(tpl.lods) - 1 else _project_hi_to_coarse_lod(V_final_hi, lod_k)
        Q_k = lod_k["Q"]
        if trim_partial:
            V_emit, Q_emit, was_trimmed, sup_share = _trim_unsupported_quads(V_k, Q_k, kdtree_in, scale_ref)
        else:
            V_emit, Q_emit, was_trimmed, sup_share = V_k, Q_k, False, 1.0
        lods_fitted.append({
            "name": lod_k["name"],
            "V": V_emit,
            "Q": Q_emit,
            "V_full": V_k,
            "Q_full": Q_k,
            "quads": int(len(Q_emit)),
            "tris_equiv": int(2 * len(Q_emit)),
            "was_trimmed": was_trimmed,
            "template_support_share": round(sup_share, 4),
        })

    # Stage 6: Feature-loop-to-crease alignment
    d_all_hi, _ = kdtree_in.query(V_final_hi, workers=1)
    sup_mask_hi = (d_all_hi / max(scale_ref, 1e-12)) <= 0.045
    loop_align = compute_feature_loop_alignment(
        V_final_hi, lod2["loops"], V_in, F_in, kdtree_in, scale_ref, sup_mask_hi
    )

    wall_s = time.perf_counter() - t0
    return {
        "accepted": accepted,
        "template_kind": tpl.kind,
        "source": tpl.source,
        "license": tpl.license,
        "decline_reasons": reasons,
        "metrics": metrics,
        "feature_loop_alignment": loop_align,
        "timings_s": {
            "init": round(t_init, 3),
            "parametric": round(t_param, 3),
            "nicp": round(t_nicp, 3),
            "total": round(wall_s, 3),
        },
        "lods_fitted": lods_fitted,
    }


def pick_lod_for_budget(lods_fitted: list[dict[str, Any]], budget_tris: int) -> dict[str, Any]:
    return min(lods_fitted, key=lambda lv: abs(lv["tris_equiv"] - int(budget_tris)))
