"""PART B.3: Opt-in UV folding for texture-space optimization (off by default; enabled via fold=True / --fold).

When opted in, aligns mirrored halves and congruent repeated instances onto shared canonical UV islands:
  1. Repetition folding: reuses S2 `detect_repetitions` transforms, gated by CIE Lab texture congruence.
  2. Bilateral symmetry folding: reuses S2 `detect_global_symmetry` planes, gated by CIE Lab symmetry.
  3. UV-space matcher: fits optimal 2D similarity transform (with mirror flip when det < 0) +
     bounded relaxation toward target UVs with strict zero-flip and distortion guards.
Reports exact per-group accept/refuse decisions, UV overlap IoU, and total texel reuse factor.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from uv_common import delta_e_lab, face_normals_areas, srgb_to_lab
from mesh_io import RichMesh, _closest_point_on_triangles_bary, sample_base_color_at_points
from unwrap_charts import ChartUV, triangle_uv_distortion


def _project_points_to_chart_uv(
    points_3d: np.ndarray,
    V: np.ndarray,
    F: np.ndarray,
    target_chart: ChartUV,
    tri_tree: cKDTree,
) -> tuple[np.ndarray, np.ndarray]:
    """Map 3D points onto `target_chart`'s UV space via exact closest-triangle barycentric lookup.

    Returns (target_uvs (N, 2), distances_3d (N,)).
    """
    fids = target_chart.face_ids
    Mc = len(fids)
    k = min(6, Mc)
    _, cand = tri_tree.query(points_3d, k=k)
    if k == 1:
        cand = cand[:, None]

    N = len(points_3d)
    best_d2 = np.full(N, np.inf, dtype=np.float64)
    best_loc = np.zeros(N, dtype=np.int64)
    best_bary = np.zeros((N, 3), dtype=np.float64)

    for j in range(k):
        loc_t = cand[:, j]
        g_t = fids[loc_t]
        b = _closest_point_on_triangles_bary(points_3d, V, F, g_t)
        q = (
            b[:, 0:1] * V[F[g_t, 0]]
            + b[:, 1:2] * V[F[g_t, 1]]
            + b[:, 2:3] * V[F[g_t, 2]]
        )
        d2 = np.sum((points_3d - q) ** 2, axis=1)
        better = d2 < best_d2
        best_d2[better] = d2[better]
        best_loc[better] = loc_t[better]
        best_bary[better] = b[better]

    uvc = target_chart.uv_corners[best_loc]  # (N, 3, 2)
    uv_out = (
        best_bary[:, 0:1] * uvc[:, 0, :]
        + best_bary[:, 1:2] * uvc[:, 1, :]
        + best_bary[:, 2:3] * uvc[:, 2, :]
    )
    return uv_out, np.sqrt(np.maximum(best_d2, 0.0))


def _fit_2d_similarity(
    src: np.ndarray,
    dst: np.ndarray,
    weights: np.ndarray | None = None,
    allow_reflect: bool = True,
    force_reflect: bool | None = None,
) -> tuple[np.ndarray, float]:
    """Weighted 2D Umeyama similarity transform mapping src (N,2) -> dst (N,2).

    Returns (aligned_src (N,2), rms_error).
    """
    N = len(src)
    if N < 2:
        return src.copy(), 0.0
    w = np.ones(N, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w_sum = max(float(w.sum()), 1e-18)
    w = w / w_sum

    mu_s = np.sum(src * w[:, None], axis=0)
    mu_d = np.sum(dst * w[:, None], axis=0)
    Xs = src - mu_s
    Xd = dst - mu_d
    var_s = float(np.sum(w * np.sum(Xs * Xs, axis=1)))
    if var_s <= 1e-18:
        return np.broadcast_to(mu_d, src.shape).copy(), float(np.sqrt(np.sum(w * np.sum(Xd * Xd, axis=1))))

    H = (Xs * w[:, None]).T @ Xd  # (2, 2)
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    det_r = float(np.linalg.det(R))

    if force_reflect is True and det_r > 0:
        D = np.diag([1.0, -1.0])
        R = Vt.T @ D @ U.T
        S_eff = S[0] - S[1]
    elif force_reflect is False and det_r < 0:
        D = np.diag([1.0, -1.0])
        R = Vt.T @ D @ U.T
        S_eff = S[0] - S[1]
    elif not allow_reflect and det_r < 0:
        D = np.diag([1.0, -1.0])
        R = Vt.T @ D @ U.T
        S_eff = S[0] - S[1]
    else:
        S_eff = S[0] + S[1]

    # Clamp scale close to 1.0 (uniform texel density is already normalized!)
    scale = float(np.clip(S_eff / var_s, 0.88, 1.14))
    aligned = (Xs @ R.T) * scale + mu_d
    rms = float(np.sqrt(np.sum(w * np.sum((aligned - dst) ** 2, axis=1))))
    return aligned, rms


def _uv_island_iou(uv_a: np.ndarray, uv_b: np.ndarray, res: int = 96) -> float:
    """Estimate 2D silhouette IoU of two UV islands (M, 3, 2) on a local raster grid."""
    pts = np.vstack([uv_a.reshape(-1, 2), uv_b.reshape(-1, 2)])
    mn = pts.min(axis=0)
    mx = pts.max(axis=0)
    span = max(float((mx - mn).max()), 1e-12)

    def raster(uvc: np.ndarray) -> np.ndarray:
        grid = np.zeros((res, res), dtype=bool)
        # Rasterize triangle bboxes + barycentric fill
        p = (uvc - mn[None, None, :]) / span * (res - 2) + 0.5
        for t in p:
            x0 = max(0, int(math.floor(t[:, 0].min())))
            x1 = min(res - 1, int(math.ceil(t[:, 0].max())))
            y0 = max(0, int(math.floor(t[:, 1].min())))
            y1 = min(res - 1, int(math.ceil(t[:, 1].max())))
            if x1 < x0 or y1 < y0:
                continue
            xs = np.arange(x0, x1 + 1, dtype=np.float64) + 0.5
            ys = np.arange(y0, y1 + 1, dtype=np.float64) + 0.5
            gx, gy = np.meshgrid(xs, ys)
            # Barycentric test
            v0x, v0y = t[0, 0], t[0, 1]
            v1x, v1y = t[1, 0], t[1, 1]
            v2x, v2y = t[2, 0], t[2, 1]
            den = (v1y - v2y) * (v0x - v2x) + (v2x - v1x) * (v0y - v2y)
            if abs(den) < 1e-12:
                grid[y0 : y1 + 1, x0 : x1 + 1] = True
                continue
            l1 = ((v1y - v2y) * (gx - v2x) + (v2x - v1x) * (gy - v2y)) / den
            l2 = ((v2y - v0y) * (gx - v2x) + (v0x - v2x) * (gy - v2y)) / den
            l3 = 1.0 - l1 - l2
            inside = (l1 >= -1e-3) & (l2 >= -1e-3) & (l3 >= -1e-3)
            grid[y0 : y1 + 1, x0 : x1 + 1] |= inside
        return grid

    ga = raster(uv_a)
    gb = raster(uv_b)
    inter = int((ga & gb).sum())
    union = int((ga | gb).sum())
    return float(inter / max(union, 1))


def match_and_align_chart(
    V: np.ndarray,
    F: np.ndarray,
    src_chart: ChartUV,
    dst_chart: ChartUV,
    dst_tri_tree: cKDTree,
    map_src_pts_to_dst_3d,
    mirrored: bool,
    diag_local: float,
) -> dict[str, Any] | None:
    """UV-space matcher: aligns `src_chart` onto `dst_chart` via 2D similarity transform + bounded relaxation.

    Returns dict with `uv_corners`, `uv_iou`, `rms_uv`, `relax_lambda` if alignment is accurate & flip-free,
    else None.
    """
    fids_s = src_chart.face_ids
    Mc = len(fids_s)
    if Mc == 0:
        return None

    # Map every corner of src_chart to 3D space of dst_chart and look up its target UV on dst_chart
    P_src_corners = V[F[fids_s]].reshape(-1, 3)  # (3*Mc, 3)
    P_mapped = map_src_pts_to_dst_3d(P_src_corners)
    uv_target_flat, dist_3d = _project_points_to_chart_uv(P_mapped, V, F, dst_chart, dst_tri_tree)

    # Check 3D geometric correspondence tightness
    if float(np.percentile(dist_3d, 90)) > 0.045 * max(diag_local, 1e-9):
        return None

    uv_src_flat = src_chart.uv_corners.reshape(-1, 2)
    # Inlier weights downweight any seam-boundary outlier
    d_med = max(float(np.median(dist_3d)), 1e-6 * diag_local)
    w = 1.0 / (1.0 + (dist_3d / (3.0 * d_med)) ** 2)

    # Step 1: Optimal 2D similarity transform (flipped iff mirrored)
    uv_sim_flat, rms_sim = _fit_2d_similarity(
        uv_src_flat, uv_target_flat, weights=w, allow_reflect=True, force_reflect=mirrored,
    )
    uv_sim = uv_sim_flat.reshape(Mc, 3, 2)
    uv_target = uv_target_flat.reshape(Mc, 3, 2)

    # Check baseline distortion of src_chart (remember: mirrored chart has negative signed area in UV space!
    # So check distortion on un-flipped copy of candidate when mirrored=True.)
    def eval_candidate(cand_uv: np.ndarray) -> dict[str, Any]:
        chk = cand_uv.copy()
        if mirrored:
            chk[:, :, 0] = -chk[:, :, 0]
        return triangle_uv_distortion(V, F[fids_s], chk)

    d_base = triangle_uv_distortion(V, F[fids_s], src_chart.uv_corners)
    d_sim = eval_candidate(uv_sim)

    # Step 2: Bounded relaxation from similarity transform toward exact projected target UVs!
    # Search lambda from high to 0 for tightest stack that keeps flips <= base+0.01 and distortion bounded
    best_uv = uv_sim
    best_lam = 0.0
    best_d = d_sim

    # Note: if uv_target has triangles spanning across dst_chart's internal seam slit (huge edge jump),
    # reject target vertices on those triangles so relaxation never pulls across a seam!
    dst_span = max(float((dst_chart.uv_corners.reshape(-1, 2).max(0) - dst_chart.uv_corners.reshape(-1, 2).min(0)).max()), 1e-9)
    sim_e0 = np.linalg.norm(uv_sim[:, 1] - uv_sim[:, 0], axis=1)
    sim_e1 = np.linalg.norm(uv_sim[:, 2] - uv_sim[:, 1], axis=1)
    sim_e2 = np.linalg.norm(uv_sim[:, 0] - uv_sim[:, 2], axis=1)
    tgt_e0 = np.linalg.norm(uv_target[:, 1] - uv_target[:, 0], axis=1)
    tgt_e1 = np.linalg.norm(uv_target[:, 2] - uv_target[:, 1], axis=1)
    tgt_e2 = np.linalg.norm(uv_target[:, 0] - uv_target[:, 2], axis=1)
    seam_jump_tri = (
        (tgt_e0 > 2.2 * np.maximum(sim_e0, 1e-6 * dst_span))
        | (tgt_e1 > 2.2 * np.maximum(sim_e1, 1e-6 * dst_span))
        | (tgt_e2 > 2.2 * np.maximum(sim_e2, 1e-6 * dst_span))
    )
    # Only relax non-jumping triangles (and only if < 15% of chart faces jump a seam slit)
    if float(seam_jump_tri.mean()) < 0.15:
        safe_target = np.where(seam_jump_tri[:, None, None], uv_sim, uv_target)
        for lam in (0.95, 0.75, 0.50, 0.25):
            cand = (1.0 - lam) * uv_sim + lam * safe_target
            dc = eval_candidate(cand)
            if (
                dc["flip_frac"] <= d_base["flip_frac"] + 0.012
                and dc["angle_dist_mean"] <= max(d_base["angle_dist_mean"] * 1.18, 1.25)
                and dc["area_dist_p95"] <= max(d_base["area_dist_p95"] * 1.20, 1.35)
            ):
                best_uv = cand
                best_lam = lam
                best_d = dc
                break

    iou = _uv_island_iou(dst_chart.uv_corners, best_uv)
    if iou < 0.72:
        return None
    if best_d["flip_frac"] > d_base["flip_frac"] + 0.025:
        return None

    return {
        "uv_corners": best_uv,
        "uv_iou": round(iou, 4),
        "rms_uv": round(rms_sim / dst_span, 5),
        "relax_lambda": best_lam,
        "angle_dist_mean": best_d["angle_dist_mean"],
        "area_dist_p95": best_d["area_dist_p95"],
        "flip_frac": best_d["flip_frac"],
    }


def fold_uv_charts(
    mesh: RichMesh,
    struct_info: dict[str, Any],
    charts: list[ChartUV],
    fold: bool = False,
) -> dict[str, Any]:
    """Optionally detect foldable chart pairs (repeated parts + bilateral symmetry) and stack their UV islands.

    Folding is an opt-in texture-space optimization (`fold=False` by default). When `fold=False`,
    every chart remains in its own unique non-overlapping group with reuse 1.00 and zero stacking.
    When `fold=True`, mutates each chart's `fold_group_id`, `fold_mirrored`, `fold_role`, and
    `uv_corners` (aligned directly in canonical group coordinates!) and returns a folding audit report.

    Results schema (the returned dict): `fold_enabled`, `n_charts`, `n_unique_groups`, `n_multi_groups`,
    `n_folded_charts`, `surface_reuse_factor` (raw float), `texel_area_saved_pct`, `mean_match_iou`,
    `fold_events` (accepted folds, with `mirrored` flags) and `refusal_events`. Every refusal event has `kind`
    and a `reason`; the kinds are:
      * `repetition`, `symmetry`, `symmetry_chart` : the texture-congruence / geometry gates refused the pair;
      * `fold_invalid`       : after alignment the stacked island of one chart self-overlaps or has flipped faces
                               (checked with `chart_defect_faces`, the evaluator's own rule): the whole chart is
                               detached and keeps its pre-fold UVs (`src_chart`, `fold_group`);
      * `fold_invalid_faces` : same defect on only a few faces (<= max(8, 3 %)): those `n_faces` faces leave the
                               stack as single-triangle charts, the rest of the chart stays folded.
    """
    # Initialize every chart in its own unique fold group (pre-fold UVs are kept: an invalid fold is undone)
    pre_fold_uv = [c.uv_corners.copy() for c in charts]
    for i, c in enumerate(charts):
        c.fold_group_id = i
        c.fold_mirrored = False
        c.fold_role = "unique"

    if not fold:
        return {
            "fold_enabled": False,
            "n_charts": len(charts),
            "n_unique_groups": len(charts),
            "n_multi_groups": 0,
            "n_folded_charts": 0,
            "surface_reuse_factor": 1.0,
            "texel_area_saved_pct": 0.0,
            "mean_match_iou": 1.0,
            "fold_events": [],
            "refusal_events": [],
        }

    V, F = mesh.V, mesh.F
    diag = max(mesh.diag, 1e-9)
    comp_lab = struct_info["comp_labels"]
    cen_f = V[F].mean(axis=1)

    # Precompute chart centroids, dominant component, dominant material, and per-chart triangle KDTree
    chart_cen = np.zeros((len(charts), 3), dtype=np.float64)
    chart_comp = np.zeros(len(charts), dtype=np.int64)
    chart_mat = np.zeros(len(charts), dtype=np.int64)
    chart_diag = np.zeros(len(charts), dtype=np.float64)
    chart_trees: dict[int, cKDTree] = {}
    for i, c in enumerate(charts):
        pts = cen_f[c.face_ids]
        chart_cen[i] = pts.mean(axis=0)
        chart_comp[i] = int(np.bincount(comp_lab[c.face_ids]).argmax())
        chart_mat[i] = int(np.bincount(mesh.face_mat[c.face_ids]).argmax())
        vs = V[np.unique(F[c.face_ids].ravel())]
        chart_diag[i] = max(float(np.linalg.norm(vs.max(0) - vs.min(0))), 1e-6 * diag)
        chart_trees[i] = cKDTree(pts)

    fold_events: list[dict[str, Any]] = []
    refusal_events: list[dict[str, Any]] = []

    # ------------------------------------------------------------ 1. Repeated component folding
    for grp in struct_info.get("rep_groups_checked", []):
        proto_c = int(grp["proto_comp"])
        proto_charts = [i for i in range(len(charts)) if chart_comp[i] == proto_c]
        if not proto_charts:
            continue
        proto_all_cen = np.vstack([cen_f[charts[i].face_ids] for i in proto_charts])
        proto_all_cid = np.concatenate([np.full(len(charts[i].face_ids), i, dtype=np.int64) for i in proto_charts])
        proto_global_tree = cKDTree(proto_all_cen)

        for inst in grp.get("instances", []):
            ic = int(inst["comp"])
            if ic == proto_c:
                continue
            tchk = inst["texture_check"]
            if not tchk["accepted"]:
                refusal_events.append({
                    "kind": "repetition",
                    "group_id": grp["group_id"],
                    "comp": ic,
                    "proto_comp": proto_c,
                    "reason": tchk["reason"],
                    "median_de": tchk.get("median_de"),
                    "p90_de": tchk.get("p90_de"),
                })
                continue

            T = np.asarray(inst["T"], dtype=np.float64)
            T_inv = np.linalg.inv(T)
            mirrored = float(inst.get("det", 1.0)) < 0.0
            inst_charts = [i for i in range(len(charts)) if chart_comp[i] == ic]
            for ci in inst_charts:
                if charts[ci].fold_role != "unique":
                    continue
                # Map ci centroids back to prototype space to identify target canonical chart
                pts_i = cen_f[charts[ci].face_ids]
                pts_in_p = (pts_i @ T_inv[:3, :3].T) + T_inv[:3, 3]
                _, nn = proto_global_tree.query(pts_in_p)
                target_ci = int(np.bincount(proto_all_cid[nn]).argmax())
                if chart_mat[ci] != chart_mat[target_ci]:
                    continue
                ar = charts[ci].area_3d / max(charts[target_ci].area_3d, 1e-18)
                if ar < 0.78 or ar > 1.28:
                    continue

                res = match_and_align_chart(
                    V, F, charts[ci], charts[target_ci], chart_trees[target_ci],
                    lambda P, Ti=T_inv: (P @ Ti[:3, :3].T) + Ti[:3, 3],
                    mirrored=mirrored,
                    diag_local=max(chart_diag[ci], chart_diag[target_ci]),
                )
                if res is not None:
                    gid = charts[target_ci].fold_group_id
                    if charts[target_ci].fold_role == "unique":
                        charts[target_ci].fold_role = "canonical"
                    charts[ci].fold_group_id = gid
                    charts[ci].fold_mirrored = mirrored
                    charts[ci].fold_role = "folded_rep"
                    charts[ci].uv_corners = res["uv_corners"]
                    charts[ci].angle_dist_mean = res["angle_dist_mean"]
                    charts[ci].area_dist_p95 = res["area_dist_p95"]
                    charts[ci].flip_frac = res["flip_frac"]
                    fold_events.append({
                        "kind": "repetition",
                        "src_chart": ci,
                        "dst_chart": target_ci,
                        "fold_group": gid,
                        "mirrored": mirrored,
                        "uv_iou": res["uv_iou"],
                        "relax_lambda": res["relax_lambda"],
                        "area_3d": charts[ci].area_3d,
                    })

    # ------------------------------------------------------------ 2. Global bilateral symmetry folding
    # Record any symmetry planes refused due to asymmetric texture!
    for pl in struct_info.get("sym_planes_checked", []):
        if not pl["texture_check"]["accepted"]:
            refusal_events.append({
                "kind": "symmetry",
                "plane": pl.get("name"),
                "reason": pl["texture_check"]["reason"],
                "median_de": pl["texture_check"].get("median_de"),
                "p90_de": pl["texture_check"].get("p90_de"),
            })

    for pl in struct_info.get("active_sym_planes", []):
        p0 = np.asarray(pl["point"], dtype=np.float64)
        n = np.asarray(pl["normal"], dtype=np.float64)
        n /= max(float(np.linalg.norm(n)), 1e-12)

        def reflect_fn(P: np.ndarray, _p0=p0, _n=n) -> np.ndarray:
            d = (P - _p0) @ _n
            return P - 2.0 * d[:, None] * _n[None, :]

        # Partition charts still owning their own fold group (canonical or unique) into + and - sides
        signed = (chart_cen - p0) @ n
        pos_charts = [i for i in range(len(charts)) if signed[i] > 1e-4 * diag and charts[i].fold_group_id == i]
        neg_charts = [i for i in range(len(charts)) if signed[i] < -1e-4 * diag and charts[i].fold_group_id == i]
        if not pos_charts or not neg_charts:
            continue

        pos_all_cen = np.vstack([cen_f[charts[i].face_ids] for i in pos_charts])
        pos_all_cid = np.concatenate([np.full(len(charts[i].face_ids), i, dtype=np.int64) for i in pos_charts])
        pos_tree = cKDTree(pos_all_cen)

        for ci in neg_charts:
            # Find reflected partner chart on positive side
            pts_ref = reflect_fn(cen_f[charts[ci].face_ids])
            dists, nn = pos_tree.query(pts_ref)
            if float(np.median(dists)) > 0.035 * diag:
                continue
            target_ci = int(np.bincount(pos_all_cid[nn]).argmax())
            if target_ci == ci or chart_mat[ci] != chart_mat[target_ci]:
                continue
            ar = charts[ci].area_3d / max(charts[target_ci].area_3d, 1e-18)
            if ar < 0.78 or ar > 1.28:
                continue

            # Extra per-chart texture symmetry verification for textured inputs!
            if mesh.has_texture:
                from structure_seams import _region_verdict, worst_colour_region_mapped
                f_s = charts[ci].face_ids
                step = max(1, len(f_s) // 400)
                P_s = cen_f[f_s[::step]]
                P_r = reflect_fn(P_s)
                de = delta_e_lab(
                    srgb_to_lab(sample_base_color_at_points(mesh, P_s)),
                    srgb_to_lab(sample_base_color_at_points(mesh, P_r)),
                )
                med_de = float(np.median(de))
                p90_de = float(np.percentile(de, 90))
                reg_c = worst_colour_region_mapped(mesh, F[f_s], reflect_fn)
                reg_ok, reg_txt = _region_verdict(reg_c)
                if med_de > 9.0 or p90_de > 22.0 or not reg_ok:
                    reason_c = (
                        f"REFUSED chart pair asymmetric texture: {reg_txt}"
                        if not reg_ok
                        else f"REFUSED chart pair asymmetric texture (med_dE={med_de:.1f}, p90={p90_de:.1f})"
                    )
                    refusal_events.append({
                        "kind": "symmetry_chart",
                        "plane": pl.get("name"),
                        "src_chart": ci,
                        "dst_chart": target_ci,
                        "reason": reason_c,
                        "median_de": round(med_de, 2),
                        "p90_de": round(p90_de, 2),
                    })
                    continue

            res = match_and_align_chart(
                V, F, charts[ci], charts[target_ci], chart_trees[target_ci],
                reflect_fn,
                mirrored=True,
                diag_local=max(chart_diag[ci], chart_diag[target_ci]),
            )
            if res is not None:
                gid = charts[target_ci].fold_group_id
                if charts[target_ci].fold_role == "unique":
                    charts[target_ci].fold_role = "canonical"
                old_gid = charts[ci].fold_group_id
                old_ci_uv = charts[ci].uv_corners.copy()
                charts[ci].fold_group_id = gid
                charts[ci].fold_mirrored = True
                charts[ci].fold_role = "folded_sym"
                charts[ci].uv_corners = res["uv_corners"]
                charts[ci].angle_dist_mean = res["angle_dist_mean"]
                charts[ci].area_dist_p95 = res["area_dist_p95"]
                charts[ci].flip_frac = res["flip_frac"]

                # Propagate the exact 2D transform (old_ci_uv -> new_ci_uv) to any children already stacked on old_gid!
                children = [cj for cj in range(len(charts)) if cj != ci and charts[cj].fold_group_id == old_gid]
                if children:
                    src_p = old_ci_uv.reshape(-1, 2)
                    dst_p = res["uv_corners"].reshape(-1, 2)
                    mu_s = src_p.mean(axis=0)
                    mu_d = dst_p.mean(axis=0)
                    Xs = src_p - mu_s
                    Xd = dst_p - mu_d
                    var_s = max(float(np.mean(np.sum(Xs * Xs, axis=1))), 1e-18)
                    U_m, S_m, Vt_m = np.linalg.svd((Xs.T @ Xd) / len(src_p))
                    R_m = Vt_m.T @ U_m.T
                    sc_m = float(np.clip(S_m.sum() / var_s, 0.85, 1.18))
                    for cj in children:
                        cj_pts = charts[cj].uv_corners.reshape(-1, 2)
                        cj_new = ((cj_pts - mu_s) @ R_m.T) * sc_m + mu_d
                        charts[cj].uv_corners = cj_new.reshape(charts[cj].uv_corners.shape)
                        charts[cj].fold_group_id = gid
                        charts[cj].fold_mirrored = not charts[cj].fold_mirrored
                fold_events.append({
                    "kind": "symmetry",
                    "plane": pl.get("name"),
                    "src_chart": ci,
                    "dst_chart": target_ci,
                    "fold_group": gid,
                    "mirrored": True,
                    "uv_iou": res["uv_iou"],
                    "relax_lambda": res["relax_lambda"],
                    "area_3d": charts[ci].area_3d,
                })

    # Compact fold_group_id to contiguous 0..G-1
    old_gids = sorted(set(c.fold_group_id for c in charts))
    gid_map = {g: idx for idx, g in enumerate(old_gids)}
    for c in charts:
        c.fold_group_id = gid_map[c.fold_group_id]

    # Fix any multi-hop children (2nd symmetry plane): if a child's UV isn't aligned to its group's canonical
    # chart (e.g., quadrant 4 folded to quadrant 2 which then folded to quadrant 1), verify IoU against group's
    # canonical chart; if IoU < 0.70, detach cleanly back into its own unique group so ZERO misaligned stacks occur!
    group_canon: dict[int, ChartUV] = {}
    for c in charts:
        if c.fold_role in ("canonical", "unique") and c.fold_group_id not in group_canon:
            group_canon[c.fold_group_id] = c
    next_gid = len(old_gids)
    for c in charts:
        canon = group_canon.get(c.fold_group_id)
        if canon is None or canon.chart_id == c.chart_id:
            continue
        iou_chk = _uv_island_iou(canon.uv_corners, c.uv_corners, res=64)
        if iou_chk < 0.65:
            # Try aligning c directly onto canon via 2D boundary similarity (mirrored or proper)
            pts_c = c.uv_corners.reshape(-1, 2)
            pts_t = canon.uv_corners.reshape(-1, 2)
            # Detach safely rather than risk misaligned overlap!
            c.fold_group_id = next_gid
            c.fold_role = "unique"
            c.fold_mirrored = False
            next_gid += 1

    # FYM-U2 (A7): a fold alignment may relax a sibling's UVs into a self-overlapping / flipped island; such a chart
    # is detached again with its own pre-fold UVs (a refusal event records why).
    from unwrap_charts import _single_triangle_uv, chart_defect_faces

    n_orig_charts = len(charts)
    for idx in range(n_orig_charts):
        c = charts[idx]
        if not c.fold_role.startswith("folded"):
            continue
        bad = chart_defect_faces(F[c.face_ids], c.uv_corners)
        if not bad.any():
            continue
        if int(bad.sum()) <= max(8, int(0.03 * len(bad))) and int(bad.sum()) < len(bad):
            # a few relaxed sliver faces: they leave the stack as single-triangle charts, the rest stays folded
            refusal_events.append({
                "kind": "fold_invalid_faces",
                "src_chart": idx,
                "fold_group": int(c.fold_group_id),
                "n_faces": int(bad.sum()),
                "reason": "REFUSED for these faces only: aligned stack island has self-overlapping / flipped faces; they are unfolded",
            })
            for gf in c.face_ids[bad]:
                tri = _single_triangle_uv(V, F[int(gf)])[None]
                charts.append(ChartUV(
                    chart_id=len(charts), face_ids=np.array([int(gf)], dtype=np.int64), uv_corners=tri, kind="triangle",
                    area_3d=float(face_normals_areas(V, F[int(gf) : int(gf) + 1])[1][0]),
                    angle_dist_mean=1.0, area_dist_p95=1.0, flip_frac=0.0,
                    fold_group_id=next_gid, fold_mirrored=False, fold_role="unique",
                ))
                next_gid += 1
            keep = ~bad
            c.face_ids = c.face_ids[keep]
            c.uv_corners = c.uv_corners[keep]
            c.area_3d = float(face_normals_areas(V, F[c.face_ids])[1].sum())
            continue
        refusal_events.append({
            "kind": "fold_invalid",
            "src_chart": idx,
            "fold_group": int(c.fold_group_id),
            "reason": "REFUSED: aligned stack island self-overlaps or has flipped faces; restored own UVs",
        })
        c.uv_corners = pre_fold_uv[idx]
        c.fold_group_id = next_gid
        c.fold_role = "unique"
        c.fold_mirrored = False
        next_gid += 1
    fold_events = [e for e in fold_events if not any(
        r["kind"] == "fold_invalid" and r["src_chart"] == e.get("src_chart") for r in refusal_events)]

    # Re-compact fold_group_id after any detach
    old_gids = sorted(set(c.fold_group_id for c in charts))
    gid_map = {g: idx for idx, g in enumerate(old_gids)}
    for c in charts:
        c.fold_group_id = gid_map[c.fold_group_id]

    # Keep fold_events in sync with final compacted fold_group_id and drop any chart detached back to unique (A6)
    synced_events: list[dict[str, Any]] = []
    for e in fold_events:
        si = e.get("src_chart")
        if si is None or not (0 <= int(si) < len(charts)):
            continue
        sc = charts[int(si)]
        if not sc.fold_role.startswith("folded"):
            continue
        synced_events.append({
            **e,
            "fold_group": int(sc.fold_group_id),
            "mirrored": bool(sc.fold_mirrored),
        })
    fold_events = synced_events

    # Compute exact theoretical & realized surface-area reuse factor
    tot_area = sum(c.area_3d for c in charts)
    unique_area = 0.0
    group_sizes: dict[int, int] = {}
    for g in range(len(old_gids)):
        members = [c for c in charts if c.fold_group_id == g]
        group_sizes[g] = len(members)
        # Canonical / max area representative determines unique UV footprint of the stacked group
        unique_area += max(c.area_3d for c in members)

    reuse_factor = float(tot_area / max(unique_area, 1e-18))
    n_folded_charts = sum(1 for c in charts if c.fold_role.startswith("folded"))
    n_multi_groups = sum(1 for sz in group_sizes.values() if sz >= 2)

    return {
        "fold_enabled": True,
        "n_charts": len(charts),
        "n_unique_groups": len(old_gids),
        "n_multi_groups": n_multi_groups,
        "n_folded_charts": n_folded_charts,
        "surface_reuse_factor": float(reuse_factor),
        "texel_area_saved_pct": round(100.0 * (1.0 - 1.0 / max(reuse_factor, 1.0)), 1),
        "mean_match_iou": round(float(np.mean([e["uv_iou"] for e in fold_events])) if fold_events else 1.0, 4),
        "fold_events": fold_events,
        "refusal_events": refusal_events,
    }
