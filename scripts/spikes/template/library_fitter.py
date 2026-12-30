"""Generalized library template fitter supporting all 9 FYM-T2 template classes.

Delegates `human_head` and `human_body` directly to FYM-T1's exact `fitter.fit_template_to_mesh`
for zero-regression compatibility, and extends the same landmark-free multi-start -> parametric/LBS
-> Amberg CVPR 2007 affine N-ICP -> biharmonic N-ICP -> strict gate pipeline to:
  - chiral articulated limbs (`hand`, `foot`: automatic left/right mirror test)
  - stylized & animal heads (`stylized_head`, `animal_head`: end-cap partial starts + anatomy checks)
  - articulated quadrupeds (`quadruped_body`: 13-joint LBS + proportion scale)
  - artist-topology sanity primitives (`primitive_capsule`, `primitive_rounded_box`: anisotropic exact fit)
"""
from __future__ import annotations

import math
import time
from collections import defaultdict
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from build_templates import lbs_pose_body
from common import compute_vertex_normals, sample_surface_uniform
from fitter import (
    BODY_GATE_THRESHOLDS,
    HEAD_GATE_THRESHOLDS,
    OCT_ROTS,
    LoadedTemplate,
    _amberg_affine_nicp,
    _compute_edge_stretch_p95,
    _compute_face_relief_corr,
    _fine_biharmonic_nicp,
    _pca_frame,
    _project_hi_to_coarse_lod,
    _prolongate_lod0_to_lod2,
    _rigid_icp_refine,
    _rotation_angle_deg,
    _score_pose_fast,
    _trim_unsupported_quads,
    _umeyama_weighted,
    compute_feature_loop_alignment,
    fit_template_to_mesh,
)
from library import LibraryTemplate


GATE_PROFILES: dict[str, dict[str, float]] = {
    "human_head": dict(HEAD_GATE_THRESHOLDS),
    "human_body": dict(BODY_GATE_THRESHOLDS),
    "stylized_head": {
        "param_core_cov_min": 0.62,
        "param_core_med_max": 0.022,
        "param_normal_cos_med_min": 0.80,
        "final_core_cov_min": 0.76,
        "final_core_med_max": 0.011,
        "final_core_p85_max": 0.026,
        "normal_cos_med_min": 0.88,
        "edge_stretch_p95_max": 1.45,
        "start_margin_min": 1.08,
        "input_explained_min": 0.16,
        "local_sym_med_max": 0.024,
        "local_sym_p85_max": 0.040,
        "nose_mth_ratio_min": 0.28,
        "nose_mth_ratio_max": 2.40,
        "face_relief_corr_min": 0.30,
    },
    "animal_head": {
        "param_core_cov_min": 0.62,
        "param_core_med_max": 0.025,
        "param_normal_cos_med_min": 0.78,
        "final_core_cov_min": 0.76,
        "final_core_med_max": 0.012,
        "final_core_p85_max": 0.028,
        "normal_cos_med_min": 0.85,
        "edge_stretch_p95_max": 1.50,
        "start_margin_min": 1.08,
        "input_explained_min": 0.14,
        "local_sym_med_max": 0.030,
        "local_sym_p85_max": 0.050,
        "muzzle_relief_min": 0.06,
    },
    "quadruped_body": {
        "param_core_cov_min": 0.64,
        "param_core_med_max": 0.026,
        "param_normal_cos_med_min": 0.78,
        "final_core_cov_min": 0.78,
        "final_core_med_max": 0.013,
        "final_core_p85_max": 0.030,
        "normal_cos_med_min": 0.84,
        "edge_stretch_p95_max": 1.52,
        "start_margin_min": 1.08,
        "input_explained_min": 0.45,
        "local_sym_p85_max": 0.060,
    },
    "hand": {
        "param_core_cov_min": 0.62,
        "param_core_med_max": 0.026,
        "param_normal_cos_med_min": 0.78,
        "final_core_cov_min": 0.76,
        "final_core_med_max": 0.013,
        "final_core_p85_max": 0.030,
        "normal_cos_med_min": 0.84,
        "edge_stretch_p95_max": 1.52,
        "start_margin_min": 1.06,
        "input_explained_min": 0.46,
    },
    "foot": {
        "param_core_cov_min": 0.66,
        "param_core_med_max": 0.024,
        "param_normal_cos_med_min": 0.80,
        "final_core_cov_min": 0.80,
        "final_core_med_max": 0.012,
        "final_core_p85_max": 0.028,
        "normal_cos_med_min": 0.86,
        "edge_stretch_p95_max": 1.48,
        "start_margin_min": 1.08,
        "input_explained_min": 0.45,
    },
    "primitive": {
        "param_core_cov_min": 0.88,
        "param_core_med_max": 0.015,
        "param_normal_cos_med_min": 0.90,
        "final_core_cov_min": 0.90,
        "final_core_med_max": 0.008,
        "final_core_p85_max": 0.018,
        "normal_cos_med_min": 0.94,
        "edge_stretch_p95_max": 1.22,
        "input_explained_min": 0.88,
    },
}


def _to_t1_loaded_template(tpl: LibraryTemplate) -> LoadedTemplate:
    kind = "head" if tpl.manifest.fit_mode == "pca_head" else "body"
    lt = LoadedTemplate(
        kind=kind,
        source=tpl.source,
        license=tpl.license,
        lods=tpl.lods,
        shape_basis=tpl.shape_basis,
        mode_names=tpl.mode_names,
        lm68_hi=tpl.lm68_hi,
        face_front_hi=tpl.face_front_hi,
        joint_names=tpl.joint_names,
        joint_parents=tpl.joint_parents,
        joint_pos=tpl.joint_pos,
    )
    return lt


def _mirror_template_x(tpl: LibraryTemplate) -> LibraryTemplate:
    """Return an X-mirrored twin (preserving outward normals via reversed quad winding) for chiral limb fitting."""
    new_lods = []
    for lv in tpl.lods:
        Vm = lv["V"].copy()
        Vm[:, 0] = -Vm[:, 0]
        Qm = lv["Q"][:, [0, 3, 2, 1]].copy()
        entry = dict(lv)
        entry["V"] = Vm
        entry["Q"] = Qm
        entry["N_rest"] = compute_vertex_normals(Vm, Qm)
        new_lods.append(entry)
    jpos_m = None
    if tpl.joint_pos is not None:
        jpos_m = tpl.joint_pos.copy()
        jpos_m[:, 0] = -jpos_m[:, 0]
    sb_m = None
    if tpl.shape_basis is not None:
        sb_m = tpl.shape_basis.copy()
        sb_m[:, :, 0] = -sb_m[:, :, 0]
    return LibraryTemplate(
        manifest=tpl.manifest,
        lods=new_lods,
        shape_basis=sb_m,
        mode_names=tpl.mode_names,
        lm68_hi=tpl.lm68_hi,
        face_front_hi=tpl.face_front_hi,
        nose_idx_hi=tpl.nose_idx_hi,
        mouth_idx_hi=tpl.mouth_idx_hi,
        joint_names=tpl.joint_names,
        joint_parents=tpl.joint_parents,
        joint_pos=jpos_m,
        dof_specs=tpl.dof_specs,
    )


def _format_gate_table(profile: str, metrics: dict[str, Any]) -> tuple[bool, list[dict[str, Any]], list[str]]:
    """Evaluate all named gates for `profile` and return (accepted, gate_evidence_list, failed_reasons)."""
    thr = GATE_PROFILES[profile]
    gates: list[dict[str, Any]] = []
    reasons: list[str] = []

    def _chk_min(key: str, thr_key: str) -> None:
        if thr_key not in thr or key not in metrics or metrics[key] is None:
            return
        v = float(metrics[key])
        t = float(thr[thr_key])
        ok = v >= t
        gates.append({"gate": key, "value": round(v, 5), "op": ">=", "threshold": t, "passed": ok})
        if not ok:
            reasons.append(f"{key}={v:.4f}<{t}")

    def _chk_max(key: str, thr_key: str) -> None:
        if thr_key not in thr or key not in metrics or metrics[key] is None:
            return
        v = float(metrics[key])
        t = float(thr[thr_key])
        ok = v <= t
        gates.append({"gate": key, "value": round(v, 5), "op": "<=", "threshold": t, "passed": ok})
        if not ok:
            reasons.append(f"{key}={v:.4f}>{t}")

    _chk_min("param_core_cov", "param_core_cov_min")
    _chk_max("param_core_med", "param_core_med_max")
    _chk_min("param_normal_cos_med", "param_normal_cos_med_min")
    _chk_min("final_core_cov", "final_core_cov_min")
    _chk_max("final_core_med", "final_core_med_max")
    _chk_max("final_core_p85", "final_core_p85_max")
    _chk_min("normal_cos_med", "normal_cos_med_min")
    _chk_max("edge_stretch_p95", "edge_stretch_p95_max")
    _chk_min("start_margin", "start_margin_min")
    _chk_min("input_explained_share", "input_explained_min")
    _chk_max("local_sym_med", "local_sym_med_max")
    _chk_max("local_sym_p85", "local_sym_p85_max")
    _chk_min("face_relief_corr", "face_relief_corr_min")
    _chk_min("muzzle_relief", "muzzle_relief_min")

    if "nose_mth_ratio_min" in thr and "nose_mth_ratio" in metrics and metrics["nose_mth_ratio"] is not None:
        v = float(metrics["nose_mth_ratio"])
        lo, hi = float(thr["nose_mth_ratio_min"]), float(thr["nose_mth_ratio_max"])
        ok = lo <= v <= hi
        gates.append({"gate": "nose_mth_ratio", "value": round(v, 3), "op": "in", "threshold": [lo, hi], "passed": ok})
        if not ok:
            reasons.append(f"nose_mth_ratio={v:.2f} not in [{lo},{hi}]")

    return (len(reasons) == 0), gates, reasons


def _multistart_generic(
    tpl: LibraryTemplate,
    P_in: np.ndarray,
    N_in: np.ndarray,
    kdtree_in: cKDTree,
    *,
    partial_head_mode: bool = False,
    use_relief: bool = False,
) -> tuple[list[dict[str, Any]], float]:
    lod0 = tpl.lods[0]
    lod2 = tpl.lods[2]
    V0, Q0, N0 = lod0["V"], lod0["Q"], lod0["N_rest"]
    V2, Q2 = lod2["V"], lod2["Q"]

    c_in, U_in, std_in, r_in = _pca_frame(P_in)
    diag_in = float(np.linalg.norm(P_in.max(0) - P_in.min(0)))
    P_check = P_in[::4]
    per_region_selected: list[dict[str, Any]] = []

    if partial_head_mode:
        fc2 = lod2["face_core"]
        ho2 = lod2["head_only"]
        Q_fc = Q2[fc2[Q2].all(axis=1)]
        Q_ho = Q2[ho2[Q2].all(axis=1)]
        if len(Q_fc) < 10:
            Q_fc = Q2
        if len(Q_ho) < 10:
            Q_ho = Q2
        P_fc_u, N_fc_u = sample_surface_uniform(V2, Q_fc, 350, seed=11, smooth_normals=False)
        P_ho_u, N_ho_u = sample_surface_uniform(V2, Q_ho, 420, seed=12, smooth_normals=False)
        c_fc, U_fc, _, r_fc = _pca_frame(P_fc_u)
        c_ho, U_ho, _, r_ho = _pca_frame(P_ho_u)
        fc0_idx = np.flatnonzero(lod0["face_core"])
        ho0_idx = np.flatnonzero(lod0["head_only"])
        if len(fc0_idx) < 20:
            fc0_idx = np.arange(len(V0))
        if len(ho0_idx) < 20:
            ho0_idx = np.arange(len(V0))
        relief_args = (V0, lod0["central_face"], P_in) if (use_relief and "central_face" in lod0) else None

        proj_u1 = (P_in - c_in) @ U_in[:, 0]
        p_lo, p_hi = float(proj_u1.min()), float(proj_u1.max())
        span = max(p_hi - p_lo, 1e-9)
        regions: list[tuple[str, np.ndarray, int]] = [("global", P_in, 4)]
        aspect = float(std_in[0] / max(std_in[1], 1e-9))
        if aspect > 1.25:
            for sgn_name, sgn in (("pos_u1", 1.0), ("neg_u1", -1.0)):
                mask = (proj_u1 >= (p_hi - 0.45 * span)) if sgn > 0 else (proj_u1 <= (p_lo + 0.45 * span))
                if int(mask.sum()) >= 200:
                    regions.append((f"{sgn_name}_45", P_in[mask], 4))

        for reg_name, P_reg, keep_k in regions:
            c_r, U_r, _, r_r = _pca_frame(P_reg)
            reg_props = []
            s_fc = r_r / max(r_fc, 1e-9)
            for O in OCT_ROTS:
                R = U_r @ O @ U_fc.T
                t = c_r - s_fc * (R @ c_fc)
                sc = _score_pose_fast(
                    P_fc_u, N_fc_u, R, s_fc, t, kdtree_in, N_in, P_check,
                    full_reverse=False, relief_args=relief_args,
                )
                reg_props.append((sc, R, s_fc, t, f"{reg_name}:face_core", fc0_idx))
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
        core_q = Q2
        if "core_mask" in lod2:
            cm2 = lod2["core_mask"]
            cand_q = Q2[cm2[Q2].all(axis=1)]
            if len(cand_q) >= 40:
                core_q = cand_q
        P_u, N_u = sample_surface_uniform(V2, core_q, 480, seed=13, smooth_normals=False)
        c_b, U_b, _, r_b = _pca_frame(P_u)
        s_b = r_in / max(r_b, 1e-9)
        act_idx = np.flatnonzero(lod0["core_mask"]) if "core_mask" in lod0 else np.arange(len(V0))
        reg_props = []
        for O in OCT_ROTS:
            R = U_in @ O @ U_b.T
            t = c_in - s_b * (R @ c_b)
            sc = _score_pose_fast(P_u, N_u, R, s_b, t, kdtree_in, N_in, P_check, full_reverse=True)
            reg_props.append((sc, R, s_b, t, f"global:{tpl.id}", act_idx))
        reg_props.sort(key=lambda x: x[0])
        for sc, R, s, t, tag, act in reg_props:
            if all(_rotation_angle_deg(R, p["R"]) >= 28.0 for p in per_region_selected):
                per_region_selected.append({"init_score": sc, "R": R, "s": s, "t": t, "tag": tag, "active_idx": act})
                if len(per_region_selected) >= 8:
                    break
        eval_P, eval_N = P_u, N_u
        full_rev = True
        eval_relief = None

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
        refined.append({"rigid_score": sc_eval, "R": R_r, "s": s_r, "t": t_r, "tag": cand["tag"]})

    refined.sort(key=lambda x: x["rigid_score"])
    best = refined[0]
    runner_up = best["rigid_score"] * 1.5
    for cand in refined[1:]:
        if _rotation_angle_deg(best["R"], cand["R"]) >= 35.0:
            runner_up = cand["rigid_score"]
            break
    margin = float(runner_up / max(best["rigid_score"], 1e-6))
    return refined, margin


def _fit_basis_head_parametric(
    tpl: LibraryTemplate,
    R0: np.ndarray,
    s0: float,
    t0: np.ndarray,
    kdtree_in: cKDTree,
    P_in: np.ndarray,
    N_in: np.ndarray,
    *,
    iters: int = 8,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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
        if int(valid.sum()) < 60:
            valid = ho1 & (d_rel < 0.14) & (dots > 0.05)
            if int(valid.sum()) < 30:
                break
        sigma = max(0.015, float(np.median(d_rel[valid])) * 1.5)
        w = np.zeros(len(V1_rest), dtype=np.float64)
        region_boost = np.where(fc1, 2.2, 0.7)
        w[valid] = region_boost[valid] * (np.clip(dots[valid], 0.05, 1.0) ** 2) / (1.0 + (d_rel[valid] / sigma) ** 2)
        R, s, t = _umeyama_weighted(V_loc[valid], P_in[idx[valid]], w[valid], allow_scale=True, s_min=s_lo, s_max=s_hi)

        Y_loc = ((P_in[idx[valid]] - t) @ R) / max(s, 1e-12)
        res = Y_loc - V1_rest[valid]
        Bv = B1[:, valid, :]
        wv = w[valid]
        B_flat = Bv.reshape(K, -1)
        w_flat = np.repeat(wv, 3)
        H = (B_flat * w_flat[None, :]) @ B_flat.T
        H[np.diag_indices(K)] += 0.012 * float(wv.sum())
        rhs = (B_flat * w_flat[None, :]) @ res.reshape(-1)
        beta = np.clip(np.linalg.solve(H, rhs), -2.0, 2.0)

    V_loc_hi = lod2["V"] + np.tensordot(beta, B_hi, axes=(0, 0))
    V_param_hi = s * (V_loc_hi @ R.T) + t
    return R, s, t, beta, V_loc_hi, V_param_hi


def _fit_lbs_generic(
    tpl: LibraryTemplate,
    R0: np.ndarray,
    s0: float,
    t0: np.ndarray,
    kdtree_in: cKDTree,
    P_in: np.ndarray,
    N_in: np.ndarray,
    *,
    scale_bounds: tuple[float, float] = (0.80, 1.24),
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lod0 = tpl.lods[0]
    lod2 = tpl.lods[2]
    V0, Q0, W0 = lod0["V"], lod0["Q"], lod0["W"]
    assert tpl.joint_names is not None and tpl.joint_parents is not None and tpl.joint_pos is not None
    jnames = tpl.joint_names
    parents = tpl.joint_parents
    jpos = tpl.joint_pos
    jmap = {n: i for i, n in enumerate(jnames)}
    core0 = lod0.get("core_mask", np.ones(len(V0), dtype=bool))
    core0_idx = np.flatnonzero(core0)

    R, s, t = R0.copy(), float(s0), t0.copy()
    scale_xyz = np.ones(3, dtype=np.float64)
    rotvecs = np.zeros((len(jnames), 3), dtype=np.float64)
    P_sub = P_in[::3]

    def eval_v0(sxyz: np.ndarray, rv: np.ndarray) -> np.ndarray:
        return lbs_pose_body(V0 * sxyz[None, :], jpos * sxyz[None, :], parents, W0, rv)

    def objective(sxyz: np.ndarray, rv: np.ndarray, R_c: np.ndarray, s_c: float, t_c: np.ndarray, subset: np.ndarray | None = None) -> float:
        Vl = eval_v0(sxyz, rv)
        Vt = s_c * (Vl @ R_c.T) + t_c
        Nl = compute_vertex_normals(Vl, Q0)
        Nt = Nl @ R_c.T
        sub_eff = subset if subset is not None else core0_idx
        Vt_q, Nt_q = Vt[sub_eff], Nt[sub_eff]
        d, idx = kdtree_in.query(Vt_q, workers=1)
        d_rel = d / max(s_c, 1e-12)
        dots = np.sum(Nt_q * N_in[idx], axis=1)
        e_fwd = float(np.mean(np.minimum(d_rel, 0.14) + 0.06 * (1.0 - np.clip(dots, -0.3, 1.0))))
        if subset is None:
            tr_tpl = cKDTree(Vt)
            d_rev, _ = tr_tpl.query(P_sub, workers=1)
            d_rev_rel = np.minimum(d_rev / max(s_c, 1e-12), 0.14)
            k_rev = max(1, int(0.90 * len(d_rev_rel)))
            e_rev = float(np.partition(d_rev_rel, k_rev - 1)[:k_rev].mean())
            return 0.52 * e_fwd + 0.48 * e_rev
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

    dof_specs = tpl.dof_specs or []
    joint_subsets: dict[str, np.ndarray] = {}
    for ds in dof_specs:
        jn = ds["joint"]
        if jn in jmap:
            st = subtree(jmap[jn])
            idx_s = np.flatnonzero(W0[:, st].sum(axis=1) > 0.15)
            joint_subsets[jn] = idx_s if len(idx_s) >= 10 else core0_idx

    for macro in range(2):
        Vl = eval_v0(scale_xyz, rotvecs)
        Nl = compute_vertex_normals(Vl, Q0)
        R, s, t = _rigid_icp_refine(
            Vl[core0_idx], Nl[core0_idx], R, s, t, kdtree_in, P_in, N_in, iters=12, s_bounds=(s0 * 0.70, s0 * 1.42)
        )
        step_sc = 0.05 if macro == 0 else 0.025
        cur_obj = objective(scale_xyz, rotvecs, R, s, t)
        for ax in range(3):
            for delta in (-step_sc, step_sc):
                cand = scale_xyz.copy()
                cand[ax] = float(np.clip(cand[ax] + delta, scale_bounds[0], scale_bounds[1]))
                val = objective(cand, rotvecs, R, s, t)
                if val < cur_obj - 1e-5:
                    scale_xyz = cand
                    cur_obj = val
        step_deg_list = [12.0, 5.0] if macro == 0 else [5.0, 2.5]
        for ds in dof_specs:
            jn = ds["joint"]
            if jn not in jmap:
                continue
            ji = jmap[jn]
            sub = joint_subsets[jn]
            lim_rad = math.radians(float(ds["lim_deg"]))
            cur_val = objective(scale_xyz, rotvecs, R, s, t, sub)
            for step_deg in step_deg_list:
                step_r = math.radians(step_deg)
                for ax in ds["axes"]:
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

    Vl = eval_v0(scale_xyz, rotvecs)
    Nl = compute_vertex_normals(Vl, Q0)
    R, s, t = _rigid_icp_refine(
        Vl[core0_idx], Nl[core0_idx], R, s, t, kdtree_in, P_in, N_in, iters=12, s_bounds=(s0 * 0.70, s0 * 1.42)
    )
    V_loc_hi = lbs_pose_body(lod2["V"] * scale_xyz[None, :], jpos * scale_xyz[None, :], parents, lod2["W"], rotvecs)
    V_param_hi = s * (V_loc_hi @ R.T) + t
    return R, s, t, scale_xyz, rotvecs, V_param_hi


def _fit_anisotropic_scale(
    tpl: LibraryTemplate,
    R0: np.ndarray,
    s0: float,
    t0: np.ndarray,
    kdtree_in: cKDTree,
    P_in: np.ndarray,
    N_in: np.ndarray,
    *,
    scale_bounds: tuple[float, float] = (0.78, 1.28),
    radial_xz_tie: bool = False,
    iters: int = 8,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]:
    """Fit rigid (R, s, t) + per-axis anisotropic scale `scale_xyz` cleanly on LOD1."""
    lod1 = tpl.lods[1]
    lod2 = tpl.lods[2]
    V1, Q1 = lod1["V"], lod1["Q"]
    core1 = lod1.get("core_mask", np.ones(len(V1), dtype=bool))
    R, s, t = R0.copy(), float(s0), t0.copy()
    # Initialize per-axis anisotropic scale from rotated input extents vs template extents!
    P_loc0 = ((P_in - t) @ R) / max(s, 1e-12)
    std_in_loc = np.maximum(np.std(P_loc0, axis=0), 1e-6)
    std_tpl_loc = np.maximum(np.std(V1, axis=0), 1e-6)
    sxyz = np.clip(std_in_loc / std_tpl_loc, scale_bounds[0], scale_bounds[1])
    if radial_xz_tie:
        r0 = 0.5 * (sxyz[0] + sxyz[2])
        sxyz[0] = r0
        sxyz[2] = r0
    gm0 = float(np.prod(sxyz) ** (1.0 / 3.0))
    if gm0 > 1e-6:
        sxyz /= gm0
        s = float(np.clip(s * gm0, s0 * 0.65, s0 * 1.55))
    s_lo, s_hi = s0 * 0.60, s0 * 1.65

    for it in range(iters):
        V_loc = V1 * sxyz[None, :]
        N_loc = compute_vertex_normals(V_loc, Q1)
        Vt = s * (V_loc @ R.T) + t
        Nt = N_loc @ R.T
        d, idx = kdtree_in.query(Vt, workers=1)
        d_rel = d / max(s, 1e-12)
        dots = np.sum(Nt * N_in[idx], axis=1)
        cutoff = 0.10 if it < 3 else 0.06
        valid = core1 & (d_rel < cutoff) & (dots > 0.25)
        if int(valid.sum()) < 30:
            valid = core1 & (d_rel < 0.18) & (dots > 0.0)
            if int(valid.sum()) < 20:
                break
        sigma = max(0.015, float(np.median(d_rel[valid])) * 1.5)
        w = np.zeros(len(V1), dtype=np.float64)
        w[valid] = (np.clip(dots[valid], 0.05, 1.0) ** 2) / (1.0 + (d_rel[valid] / sigma) ** 2)
        R, s, t = _umeyama_weighted(V_loc[valid], P_in[idx[valid]], w[valid], allow_scale=True, s_min=s_lo, s_max=s_hi)

        Y_loc = ((P_in[idx[valid]] - t) @ R) / max(s, 1e-12)
        V_v = V1[valid]
        wv = w[valid]
        new_sxyz = sxyz.copy()
        for ax in range(3):
            num = float(np.sum(wv * V_v[:, ax] * Y_loc[:, ax]))
            den = float(np.sum(wv * V_v[:, ax] * V_v[:, ax]))
            if den > 1e-9:
                new_sxyz[ax] = float(np.clip(num / den, scale_bounds[0], scale_bounds[1]))
        if radial_xz_tie:
            r_avg = 0.5 * (new_sxyz[0] + new_sxyz[2])
            new_sxyz[0] = r_avg
            new_sxyz[2] = r_avg
        # Keep geometric mean of sxyz near 1.0 (absorb isotropic factor into s)
        gm = float(np.prod(new_sxyz) ** (1.0 / 3.0))
        if gm > 1e-6:
            new_sxyz /= gm
            s = float(np.clip(s * gm, s_lo, s_hi))
        sxyz = new_sxyz

    V_param_hi = s * ((lod2["V"] * sxyz[None, :]) @ R.T) + t
    return R, s, t, sxyz, V_param_hi


def _compute_local_symmetry_x(V_rest: np.ndarray, V_final_hi: np.ndarray, mask: np.ndarray, P_in: np.ndarray) -> tuple[float, float]:
    R, s_fit, t_fit = _umeyama_weighted(V_rest[mask], V_final_hi[mask], np.ones(int(mask.sum())))
    Pi_loc = ((P_in - t_fit) @ R) / max(s_fit, 1e-12)
    lo = V_rest.min(0) - 0.06
    hi = V_rest.max(0) + 0.06
    in_reg = np.all((Pi_loc >= lo) & (Pi_loc <= hi), axis=1)
    P_h = Pi_loc[in_reg]
    if len(P_h) < 60:
        return 1.0, 1.0
    P_mir = P_h.copy()
    P_mir[:, 0] = -P_mir[:, 0]
    d_sym, _ = cKDTree(P_h).query(P_mir, workers=1)
    return float(np.median(d_sym)), float(np.quantile(d_sym, 0.85))


def _compute_generic_head_anatomy(
    tpl: LibraryTemplate,
    V_final_hi: np.ndarray,
    P_in: np.ndarray,
) -> dict[str, float]:
    V2_rest = tpl.lods[2]["V"]
    ff = tpl.face_front_hi if tpl.face_front_hi is not None else np.ones(len(V2_rest), dtype=bool)
    sym_med, sym_p85 = _compute_local_symmetry_x(V2_rest, V_final_hi, ff, P_in)
    out: dict[str, float] = {"local_sym_med": round(sym_med, 4), "local_sym_p85": round(sym_p85, 4)}

    R, s_fit, t_fit = _umeyama_weighted(V2_rest[ff], V_final_hi[ff], np.ones(int(ff.sum())))
    Pi_loc = ((P_in - t_fit) @ R) / max(s_fit, 1e-12)

    if tpl.nose_idx_hi is not None and tpl.mouth_idx_hi is not None and len(tpl.mouth_idx_hi) >= 3:
        front_p = Pi_loc[Pi_loc[:, 2] > 0.04]
        if len(front_p) >= 30:
            t2 = cKDTree(front_p[:, :2])

            def _outer_z_at(xy_pts: np.ndarray) -> np.ndarray:
                vals = np.full(len(xy_pts), np.nan, dtype=np.float64)
                hits = t2.query_ball_point(xy_pts, r=0.009)
                d2, i2 = t2.query(xy_pts, workers=1)
                for ii, h in enumerate(hits):
                    if h:
                        vals[ii] = float(np.max(front_p[h, 2]))
                    elif d2[ii] < 0.04:
                        vals[ii] = float(front_p[i2[ii], 2])
                return vals

            p_nose = V2_rest[tpl.nose_idx_hi]
            p_mth = V2_rest[tpl.mouth_idx_hi]
            z_n = _outer_z_at(p_nose[None, :2])
            z_m = _outer_z_at(p_mth[:, :2])
            dz_tpl = float(p_nose[2] - np.mean(p_mth[:, 2]))
            if np.isfinite(z_n[0]) and np.any(np.isfinite(z_m)) and abs(dz_tpl) > 1e-6:
                out["nose_mth_ratio"] = round(float((float(z_n[0]) - float(np.nanmean(z_m))) / dz_tpl), 3)
            else:
                out["nose_mth_ratio"] = 0.0
        else:
            out["nose_mth_ratio"] = 0.0

    if tpl.manifest.fit_mode == "animal_head":
        # Muzzle relief: forward +Z extent of front half over mid-cranium z-median
        in_h = np.linalg.norm(Pi_loc, axis=1) <= 0.65
        Ph = Pi_loc[in_h]
        if len(Ph) >= 50:
            out["muzzle_relief"] = round(float(np.quantile(Ph[:, 2], 0.95) - np.median(Ph[:, 2])), 4)
        else:
            out["muzzle_relief"] = 0.0

    return out


def _fit_single_orientation(
    tpl: LibraryTemplate,
    V_in: np.ndarray,
    F_in: np.ndarray,
    P_in: np.ndarray,
    N_in: np.ndarray,
    kdtree_in: cKDTree,
    *,
    trim_partial: bool,
    mirrored: bool,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    mode = tpl.manifest.fit_mode
    profile = tpl.manifest.gate_profile
    lod2 = tpl.lods[2]
    Q_hi = lod2["Q"]

    partial_head = mode in ("head_generic", "animal_head")
    use_relief = mode == "head_generic"

    t_init0 = time.perf_counter()
    starts, rigid_margin = _multistart_generic(
        tpl, P_in, N_in, kdtree_in, partial_head_mode=partial_head, use_relief=use_relief
    )
    t_init = time.perf_counter() - t_init0

    # Stage 2: Parametric / LBS / Anisotropic fit on top distinct starts
    t_param0 = time.perf_counter()
    if mode == "primitive":
        # For exact geometric primitives (capsule, rounded box), directly test the 6 PCA-aligned
        # axis permutations with per-axis std matching before ICP can skew the rotation!
        c_in, U_in, std_in, r_in = _pca_frame(P_in)
        c_tp, U_tp, std_tp, r_tp = _pca_frame(lod2["V"])
        s_init_p = r_in / max(r_tp, 1e-9)
        distinct_try = []
        seen_perms: set[tuple[int, int, int]] = set()
        for O in OCT_ROTS:
            # Canonical axis permutation signature (absolute permutation of 3 axes)
            perm = tuple(int(np.argmax(np.abs(O[r]))) for r in range(3))
            if perm in seen_perms:
                continue
            seen_perms.add(perm)
            R_p0 = U_in @ O @ U_tp.T
            t_p0 = c_in - s_init_p * (R_p0 @ c_tp)
            distinct_try.append({"R": R_p0, "s": s_init_p, "t": t_p0, "tag": f"pca_perm:{perm}"})
    else:
        n_try = 4 if partial_head else 2
        distinct_try = [starts[0]]
        seen_regions = {starts[0]["tag"].split(":")[0]}
        if partial_head:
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

    if tpl.face_front_hi is not None:
        core_hi = tpl.face_front_hi
    elif "core_mask" in lod2:
        core_hi = lod2["core_mask"]
    else:
        core_hi = np.ones(len(lod2["V"]), dtype=bool)

    param_runs = []
    for cand in distinct_try:
        rcorr: float | None = None
        if mode in ("head_generic", "animal_head") and tpl.shape_basis is not None:
            R_p, s_p, t_p, beta, V_loc_hi, V_param_hi = _fit_basis_head_parametric(
                tpl, cand["R"], cand["s"], cand["t"], kdtree_in, P_in, N_in
            )
            if use_relief and "central_face" in lod2:
                rcorr = _compute_face_relief_corr(V_loc_hi, R_p, s_p, t_p, lod2["central_face"], kdtree_in, P_in)
            extra = {"beta_norm": round(float(np.linalg.norm(beta)), 3)}
        elif mode in ("lbs_quadruped", "lbs_hand") and tpl.joint_names is not None:
            R_p, s_p, t_p, sxyz, rv, V_param_hi = _fit_lbs_generic(
                tpl, cand["R"], cand["s"], cand["t"], kdtree_in, P_in, N_in
            )
            extra = {
                "scale_xyz": [round(float(x), 3) for x in sxyz],
                "max_joint_deg": round(float(np.rad2deg(np.linalg.norm(rv, axis=1).max())), 2),
            }
        elif mode == "primitive":
            radial = tpl.id == "primitive_capsule"
            R_p, s_p, t_p, sxyz, V_param_hi = _fit_anisotropic_scale(
                tpl, cand["R"], cand["s"], cand["t"], kdtree_in, P_in, N_in,
                scale_bounds=(0.40, 2.50), radial_xz_tie=radial, iters=14,
            )
            extra = {"scale_xyz": [round(float(x), 3) for x in sxyz]}
        else:
            R_p, s_p, t_p, sxyz, V_param_hi = _fit_anisotropic_scale(
                tpl, cand["R"], cand["s"], cand["t"], kdtree_in, P_in, N_in,
                scale_bounds=(0.80, 1.25), radial_xz_tie=False, iters=8,
            )
            extra = {"scale_xyz": [round(float(x), 3) for x in sxyz]}

        Np = compute_vertex_normals(V_param_hi, Q_hi)
        dp, ip = kdtree_in.query(V_param_hi[core_hi], workers=1)
        dp_rel = dp / max(s_p, 1e-12)
        dotp = np.sum(Np[core_hi] * N_in[ip], axis=1)
        p_cost = np.minimum(dp_rel, 0.14) + 0.08 * (1.0 - np.clip(dotp, -0.5, 1.0))
        k_keep = max(1, int(0.85 * len(p_cost)))
        p_score = float(np.partition(p_cost, k_keep - 1)[:k_keep].mean())
        if not partial_head:
            # Bidirectional check for full-object templates prevents shrinking into a sub-region
            d_rev, _ = cKDTree(V_param_hi).query(P_in[::4], workers=1)
            d_rev_rel = np.minimum(d_rev / max(s_p, 1e-12), 0.14)
            k_rev = max(1, int(0.90 * len(d_rev_rel)))
            p_score = 0.55 * p_score + 0.45 * float(np.partition(d_rev_rel, k_rev - 1)[:k_rev].mean())
        if rcorr is not None:
            p_score += 0.032 * (1.0 - max(-0.5, rcorr))
        param_runs.append({
            "p_score": p_score, "R": R_p, "s": s_p, "t": t_p,
            "V_param_hi": V_param_hi, "face_relief_corr": rcorr,
            "tag": cand["tag"], "extra": extra,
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

    # Stage 3: Coarse-to-fine Non-Rigid ICP (primitives stay ultra-stiff to reject non-primitives!)
    t_nicp0 = time.perf_counter()
    if mode == "primitive":
        V_final_hi = _fine_biharmonic_nicp(
            V_param_hi, Q_hi, kdtree_in, P_in, N_in, scale_ref,
            schedule=((24.0, 80.0), (14.0, 48.0)), inner_iters=2,
        )
    else:
        V_param_lo = _project_hi_to_coarse_lod(V_param_hi, tpl.lods[0])
        V_nicp_lo = _amberg_affine_nicp(
            V_param_lo, tpl.lods[0]["Q"], kdtree_in, P_in, N_in, scale_ref,
            alphas=(35.0, 14.0, 6.0, 2.5), inner_iters=3,
        )
        # Re-use T1 harmonic prolongation helper via lightweight adapter
        V_prol_hi = _prolongate_lod0_to_lod2(tpl, V_param_hi, V_param_lo, V_nicp_lo)  # type: ignore[arg-type]
        V_final_hi = _fine_biharmonic_nicp(
            V_prol_hi, Q_hi, kdtree_in, P_in, N_in, scale_ref,
            schedule=((16.0, 55.0), (8.0, 24.0), (4.0, 11.0)), inner_iters=2,
        )
    t_nicp = time.perf_counter() - t_nicp0

    # Stage 4: Evaluate metrics & explicit readable gates
    N_param = compute_vertex_normals(V_param_hi, Q_hi)
    dp, ip = kdtree_in.query(V_param_hi[core_hi], workers=1)
    dp_rel = dp / max(scale_ref, 1e-12)
    dot_p = np.sum(N_param[core_hi] * N_in[ip], axis=1)
    sup_p = (dp_rel <= 0.045) & (dot_p >= 0.25)
    param_core_cov = float(sup_p.mean())
    param_core_med = float(np.median(dp_rel[sup_p])) if np.any(sup_p) else 1.0
    param_normal_cos_med = float(np.median(dot_p[sup_p])) if np.any(sup_p) else -1.0

    N_fin = compute_vertex_normals(V_final_hi, Q_hi)
    df, idx_f = kdtree_in.query(V_final_hi[core_hi], workers=1)
    df_rel = df / max(scale_ref, 1e-12)
    dot_f = np.sum(N_fin[core_hi] * N_in[idx_f], axis=1)
    sup_f = (df_rel <= 0.025) & (dot_f >= 0.30)
    final_core_cov = float(sup_f.mean())
    final_core_med = float(np.median(df_rel[sup_f])) if np.any(sup_f) else 1.0
    final_core_p85 = float(np.quantile(df_rel[sup_f], 0.85)) if np.any(sup_f) else 1.0
    normal_cos_med = float(np.median(dot_f[sup_f])) if np.any(sup_f) else -1.0

    Q_core = Q_hi[core_hi[Q_hi].all(axis=1)]
    if len(Q_core) < 10:
        Q_core = Q_hi
    edge_stretch_p95 = _compute_edge_stretch_p95(V_param_hi, V_final_hi, Q_core)

    d_in, _ = cKDTree(V_final_hi).query(P_in, workers=1)
    d_in_rel = d_in / max(scale_ref, 1e-12)
    input_explained = float((d_in_rel <= 0.035).mean())
    unexplained_share = float(1.0 - input_explained)

    metrics: dict[str, Any] = {
        "template_id": tpl.id,
        "template_kind": tpl.kind,
        "mirrored": bool(mirrored),
        "scale_tpl": round(float(scale_ref), 6),
        "param_core_cov": round(param_core_cov, 4),
        "param_core_med": round(param_core_med, 5),
        "param_normal_cos_med": round(param_normal_cos_med, 4),
        "final_core_cov": round(final_core_cov, 4),
        "final_core_med": round(final_core_med, 5),
        "final_core_p85": round(final_core_p85, 5),
        "normal_cos_med": round(normal_cos_med, 4),
        "edge_stretch_p95": round(edge_stretch_p95, 4),
        "start_margin": round(float(eff_margin), 4),
        "rigid_start_margin": round(float(rigid_margin), 4),
        "param_start_margin": round(float(param_margin), 4),
        "input_explained_share": round(input_explained, 4),
        "unexplained_input_share": round(unexplained_share, 4),
        "init_tag": best_p["tag"],
        **best_p["extra"],
    }
    if best_p["face_relief_corr"] is not None:
        metrics["face_relief_corr"] = round(float(best_p["face_relief_corr"]), 4)
    if mode in ("head_generic", "animal_head"):
        metrics.update(_compute_generic_head_anatomy(tpl, V_final_hi, P_in))
    elif mode == "lbs_quadruped":
        sm, sp85 = _compute_local_symmetry_x(lod2["V"], V_final_hi, np.ones(len(lod2["V"]), dtype=bool), P_in)
        metrics["local_sym_med"] = round(sm, 4)
        metrics["local_sym_p85"] = round(sp85, 4)

    accepted, gate_evidence, reasons = _format_gate_table(profile, metrics)

    # Stage 5: Consistent 3-LOD ladder from fitted LOD2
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

    # Stage 6: Feature-loop alignment
    d_all_hi, _ = kdtree_in.query(V_final_hi, workers=1)
    sup_mask_hi = (d_all_hi / max(scale_ref, 1e-12)) <= 0.045
    loop_align = compute_feature_loop_alignment(
        V_final_hi, lod2["loops"], V_in, F_in, kdtree_in, scale_ref, sup_mask_hi
    )

    wall_s = time.perf_counter() - t0
    return {
        "accepted": accepted,
        "template_id": tpl.id,
        "template_kind": tpl.kind,
        "source": tpl.source,
        "license": tpl.license,
        "decline_reasons": reasons,
        "gate_evidence": gate_evidence,
        "metrics": metrics,
        "feature_loop_alignment": loop_align,
        "timings_s": {
            "init": round(t_init, 3),
            "parametric": round(t_param, 3),
            "nicp": round(t_nicp, 3),
            "total": round(wall_s, 3),
        },
        "lods_fitted": lods_fitted,
        "rest_V_hi": lod2["V"],
    }


def fit_library_template(
    tpl: LibraryTemplate,
    V_in: np.ndarray,
    F_in: np.ndarray,
    *,
    n_samples: int = 12000,
    seed: int = 42,
    trim_partial: bool = True,
    precomputed_samples: tuple[np.ndarray, np.ndarray, cKDTree] | None = None,
) -> dict[str, Any]:
    """Fit any LibraryTemplate to `(V_in, F_in)` and return full metrics, readable gates, and 3 fitted LODs."""
    mode = tpl.manifest.fit_mode

    # Delegate T1's exact human_head & human_body paths for bit-identical zero regression!
    if mode in ("pca_head", "lbs_body"):
        lt = _to_t1_loaded_template(tpl)
        res = fit_template_to_mesh(lt, V_in, F_in, n_samples=n_samples, seed=seed, trim_partial=trim_partial)
        profile = tpl.manifest.gate_profile
        _, gate_ev, _ = _format_gate_table(profile, res["metrics"])
        res["template_id"] = tpl.id
        res["template_kind"] = tpl.kind
        res["metrics"]["template_id"] = tpl.id
        res["metrics"]["template_kind"] = tpl.kind
        res["gate_evidence"] = gate_ev
        res["rest_V_hi"] = tpl.lods[2]["V"]
        return res

    if precomputed_samples is not None:
        P_in, N_in, kdtree_in = precomputed_samples
    else:
        P_in, N_in = sample_surface_uniform(V_in, F_in, n_samples=n_samples, seed=seed, smooth_normals=True)
        kdtree_in = cKDTree(P_in)

    # Chiral templates (hand, foot) quickly screen both native and X-mirrored chirality via rigid multi-start
    if tpl.manifest.symmetry_plane.get("handedness") == "chiral_mirror_ok":
        tpl_mir = _mirror_template_x(tpl)
        s_nat, _ = _multistart_generic(tpl, P_in, N_in, kdtree_in, partial_head_mode=False)
        s_mir, _ = _multistart_generic(tpl_mir, P_in, N_in, kdtree_in, partial_head_mode=False)
        if s_mir[0]["rigid_score"] < s_nat[0]["rigid_score"]:
            return _fit_single_orientation(tpl_mir, V_in, F_in, P_in, N_in, kdtree_in, trim_partial=trim_partial, mirrored=True)
        return _fit_single_orientation(tpl, V_in, F_in, P_in, N_in, kdtree_in, trim_partial=trim_partial, mirrored=False)

    return _fit_single_orientation(tpl, V_in, F_in, P_in, N_in, kdtree_in, trim_partial=trim_partial, mirrored=False)
