"""FYM-K4 Step 3: Curvature & feature-size (SDF) sizing field with clamped ratio.

Computes a smooth per-vertex relative target edge-length multiplier `s(v) in [min_ratio, max_ratio]`
(median ~ 1.0; smaller `s(v)` = finer mesh on high-curvature / thin features like snout, ears,
horns, eyes, fingers; larger `s(v)` = coarser mesh on smooth broad flanks/back/forehead).

Applies `s(v)` directly to a shallow copy of K3's `LayoutGraph` by measuring branch lengths and
areas in the Riemannian metric `ds / s(x)` so K3's `quantise.solve_budget_h` runs UNCHANGED!
"""
from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from common import MeshData, heat_diffuse
from layout_graph import BranchSpec, LayoutGraph, SaddleSpec


def compute_sizing_field(
    md: MeshData,
    fields: dict[str, Any],
    *,
    min_ratio: float = 0.72,
    max_ratio: float = 1.35,
    smooth_sigma: float = 0.042,
    curv_strength: float = 0.55,
    sdf_strength: float = 0.35,
) -> dict[str, Any]:
    """Compute smooth clamped relative sizing multiplier `s(v) in [min_ratio, max_ratio]`.

    Uses square-root feature-size scaling (`s ~ (1 + a*|H| + b/SDF)^(-1/2)`), matching the optimal
    L2 surface-approximation density (and toposcore C10's `sqrt(LFS)`).
    """
    n_v = len(md.Vn)
    L_psd = fields["L_psd"]
    M = fields["M"]

    # 1. Multi-scale curvature magnitude (combine fine s1 + medium s2 so snouts/ears/eyes stand out)
    ms_c = fields["ms_mean_curv"]
    h1 = np.abs(np.asarray(ms_c["s1"], dtype=np.float64))
    h2 = np.abs(np.asarray(ms_c["s2"], dtype=np.float64))
    h_mag = 0.65 * h1 + 0.35 * h2
    h_med = max(float(np.median(h_mag)), 1e-6)
    h_p95 = max(float(np.percentile(h_mag, 95.0)), h_med * 1.5)
    h_norm = np.clip((h_mag - h_med) / max(h_p95 - h_med, 1e-6), 0.0, 2.0)

    # 2. Inverse feature thickness from Shape Diameter Function (small SDF = thin ears/horns/limbs/snout)
    sdf_raw = np.asarray(fields["sdf"]["raw"], dtype=np.float64)
    sdf_med = max(float(np.median(sdf_raw)), 1e-4)
    sdf_p10 = max(float(np.percentile(sdf_raw, 10.0)), 0.015)
    # High score where SDF is much thinner than median
    thin_score = np.clip((sdf_med - sdf_raw) / max(sdf_med - sdf_p10, 1e-4), 0.0, 1.5)

    # 3. Combine into target local edge length via sqrt scaling (s < 1 where curved or thin)
    detail = curv_strength * h_norm + sdf_strength * thin_score
    s_raw = 1.0 / np.sqrt(1.0 + detail)

    # 4. Heat-diffuse for Lipschitz-smooth edge transitions (avoids abrupt edge-CV jumps!)
    s_smooth = heat_diffuse(L_psd, M, s_raw, sigma=smooth_sigma)

    # 5. Area-weighted normalization so median ~ 1.0, then clamp strictly to [min_ratio, max_ratio]
    v_area = np.zeros(n_v, dtype=np.float64)
    for k in range(3):
        np.add.at(v_area, md.F[:, k], md.FA / 3.0)
    order = np.argsort(s_smooth)
    cdf = np.cumsum(v_area[order])
    cdf /= max(float(cdf[-1]), 1e-12)
    med_s = float(np.interp(0.5, cdf, s_smooth[order]))
    s_norm = s_smooth / max(med_s, 1e-6)
    s_clamped = np.clip(s_norm, float(min_ratio), float(max_ratio))

    # Build fast nearest-vertex evaluator for arbitrary normalized 3D query points
    tree = cKDTree(md.Vn)

    def _eval_fn(pts_norm: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts_norm, dtype=np.float64)
        if len(pts) == 0:
            return np.zeros(0, dtype=np.float64)
        _, idx = tree.query(pts, k=1)
        return s_clamped[idx]

    return {
        "sizing_vertex": s_clamped,
        "eval_fn": _eval_fn,
        "min_val": round(float(s_clamped.min()), 4),
        "max_val": round(float(s_clamped.max()), 4),
        "ratio": round(float(s_clamped.max() / max(float(s_clamped.min()), 1e-9)), 4),
        "cv": round(float(np.std(s_clamped) / max(float(np.mean(s_clamped)), 1e-9)), 4),
    }


def apply_sizing_to_layout_graph(
    lg: LayoutGraph,
    sizing_eval_fn: Any,
) -> LayoutGraph:
    """Return a copy of `lg` whose branch lengths/areas and saddle dimensions are measured in metric `ds / s(x)`.

    Passing the returned `LayoutGraph` directly into K3's unchanged `quantise.solve_budget_h`
    automatically allocates finer integer edge/ring counts where `s(x) < 1` (snout, ears, horns)
    and coarser counts where `s(x) > 1` (smooth torso/back/forehead), while still hitting the
    exact target quad budget!
    """
    assert lg.md_work is not None
    md_w = lg.md_work
    s_work = np.asarray(sizing_eval_fn(md_w.Vn), dtype=np.float64)

    v_area = np.zeros(len(md_w.Vn), dtype=np.float64)
    for k in range(3):
        np.add.at(v_area, md_w.F[:, k], md_w.FA / 3.0)

    new_branches: dict[int, BranchSpec] = {}
    for nid, br in lg.branches.items():
        nd = lg.nodes.get(nid)
        b_verts = [v for v in nd.verts if 0 <= v < len(md_w.Vn)] if nd is not None else []
        if b_verts:
            va = v_area[b_verts]
            sv = s_work[b_verts]
            w_sum = max(float(va.sum()), 1e-12)
            # Metric-mean sizing factor s_bar (harmonic mean for 1/s scaling!)
            inv_s_mean = float(np.sum(va / np.maximum(sv, 1e-6)) / w_sum)
            s_bar = 1.0 / max(inv_s_mean, 1e-6)
            # For leaf branches, also evaluate near the landmark apex so top rim gets finer sizing
            if br.is_leaf and br.landmark_pos_norm is not None:
                s_apex = float(sizing_eval_fn(np.asarray([br.landmark_pos_norm], dtype=np.float64))[0])
                s_top = 0.55 * s_apex + 0.45 * s_bar
            else:
                s_top = s_bar
            s_bot = s_bar
        else:
            s_bar = s_top = s_bot = 1.0

        br_new = copy.copy(br)
        br_new.L_top = br.L_top / s_top
        br_new.L_mid = br.L_mid / s_bar
        br_new.L_bot = br.L_bot / s_bot
        br_new.H_merid = br.H_merid / s_bar
        br_new.area = br.area / (s_bar * s_bar)
        new_branches[nid] = br_new

    new_saddles: dict[int, SaddleSpec] = {}
    for sid, sd in lg.saddles.items():
        sp_pos = np.asarray([sd.saddle_pos_norm], dtype=np.float64)
        s_sd = float(sizing_eval_fn(sp_pos)[0])
        sd_new = copy.copy(sd)
        sd_new.L_w = sd.L_w / s_sd
        sd_new.L_h = sd.L_h / s_sd
        new_saddles[sid] = sd_new

    # Recompute metric-weighted total area so solve_budget_h's initial h guess is accurate
    mult_full = 2.0 if lg.is_half else 1.0
    tot_area_sized = mult_full * sum(br.area for br in new_branches.values())

    lg_sized = copy.copy(lg)
    lg_sized.branches = new_branches
    lg_sized.saddles = new_saddles
    lg_sized.total_area_full = max(tot_area_sized, 1e-6)
    return lg_sized
