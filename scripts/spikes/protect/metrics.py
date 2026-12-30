"""Objective structure metrics evaluated identically on any candidate mesh vs reference structure.

Measures all 6 structure metrics required by FYM-X1:
  1. Planarity residual of regions that were planar (`planarity_p95_rel`, `planarity_mean_rel`, `planar_wobble_deg`)
  2. Triangle count on flat areas / wasted triangles (`flat_tris`, `flat_tris_min`, `flat_tris_wasted`, `flat_tri_share`)
  3. Circularity residual + segment regularity of rims (`rim_circ_p95_rel`, `rim_seg_cv`, `rim_intact_share`)
  4. Symmetry error (`sym_surf_p95_rel`, `sym_surf_haus_rel`, `sym_vert_max_rel`)
  5. Instance-topology identity (`inst_topo_id`, `inst_geom_p95_rel`)
  6. Crease straightness (`crease_straight_p95_rel`, `crease_straight_mean_rel`)
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from mesh_io import (
    bbox_diag,
    build_edge_adjacency,
    connected_face_components,
    face_normals_areas,
)
import widened as W

SEED = 1234


# ---------------------------------------------------------------- exact point-to-triangle distance (vectorized)

def _point_to_tris_dist(P: np.ndarray, A: np.ndarray, B: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Exact Euclidean distance from points `P (N, 3)` to triangles `(A, B, C)` each `(N, K, 3)`.

    Returns min distance over K for each of N points: shape `(N,)`.
    Implements Ericson (Real-Time Collision Detection §5.1.5) vectorized in NumPy.
    """
    # Expand P to (N, 1, 3)
    Pp = P[:, None, :]
    ab = B - A
    ac = C - A
    ap = Pp - A

    d1 = np.einsum("ijk,ijk->ij", ab, ap)
    d2 = np.einsum("ijk,ijk->ij", ac, ap)

    bp = Pp - B
    d3 = np.einsum("ijk,ijk->ij", ab, bp)
    d4 = np.einsum("ijk,ijk->ij", ac, bp)

    cp = Pp - C
    d5 = np.einsum("ijk,ijk->ij", ab, cp)
    d6 = np.einsum("ijk,ijk->ij", ac, cp)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    # Default interior barycentric projection
    denom = va + vb + vc
    safe_denom = np.where(np.abs(denom) > 1e-18, denom, 1.0)
    v_in = vb / safe_denom
    w_in = vc / safe_denom
    closest = A + v_in[..., None] * ab + w_in[..., None] * ac

    # Edge BC
    m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    t_bc = (d4 - d3) / np.maximum((d4 - d3) + (d5 - d6), 1e-18)
    closest = np.where(m_bc[..., None], B + np.clip(t_bc, 0.0, 1.0)[..., None] * (C - B), closest)

    # Edge AC
    m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    t_ac = d2 / np.maximum(d2 - d6, 1e-18)
    closest = np.where(m_ac[..., None], A + np.clip(t_ac, 0.0, 1.0)[..., None] * ac, closest)

    # Edge AB
    m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    t_ab = d1 / np.maximum(d1 - d3, 1e-18)
    closest = np.where(m_ab[..., None], A + np.clip(t_ab, 0.0, 1.0)[..., None] * ab, closest)

    # Vertex C
    m_c = (d6 >= 0.0) & (d5 <= d6)
    closest = np.where(m_c[..., None], C, closest)

    # Vertex B
    m_b = (d3 >= 0.0) & (d4 <= d3)
    closest = np.where(m_b[..., None], B, closest)

    # Vertex A
    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    closest = np.where(m_a[..., None], A, closest)

    dist2 = np.sum((Pp - closest) ** 2, axis=-1)
    return np.sqrt(np.min(dist2, axis=1))


def exact_points_to_mesh_dist(P: np.ndarray, V: np.ndarray, F: np.ndarray, k_near: int = 12) -> np.ndarray:
    """Fast accurate point-to-mesh distance combining centroid-kNN, vertex-incident triangles, and area-sample-kNN."""
    if len(P) == 0 or len(F) == 0:
        return np.zeros(len(P), dtype=np.float64)
    # Small meshes: exact brute-force over all triangles (vectorized, ~2 ms for <= 600 tris)
    if len(F) <= 600:
        fidx = np.broadcast_to(np.arange(len(F), dtype=np.int64)[None, :], (len(P), len(F)))
        return _point_to_tris_dist(P, V[F[fidx, 0]], V[F[fidx, 1]], V[F[fidx, 2]])

    cen = V[F].mean(axis=1)
    kc = min(max(k_near, 16), len(F))
    _, cidx = cKDTree(cen).query(P, k=kc)
    if kc == 1:
        cidx = cidx[:, None]
    d_best = _point_to_tris_dist(P, V[F[cidx, 0]], V[F[cidx, 1]], V[F[cidx, 2]])

    _, area = face_normals_areas(V, F)
    tot_a = float(area.sum())
    if tot_a > 1e-18:
        n_samp = min(24000, max(6000, len(F)))
        rng = np.random.default_rng(SEED)
        cdf = np.cumsum(area) / tot_a
        fi_s = np.minimum(np.searchsorted(cdf, rng.random(n_samp), side="right"), len(F) - 1)
        r1 = np.sqrt(rng.random(n_samp))
        r2 = rng.random(n_samp)
        pts_s = (
            (1.0 - r1)[:, None] * V[F[fi_s, 0]]
            + (r1 * (1.0 - r2))[:, None] * V[F[fi_s, 1]]
            + (r1 * r2)[:, None] * V[F[fi_s, 2]]
        )
        ks = min(max(k_near, 16), len(pts_s))
        _, sidx = cKDTree(pts_s).query(P, k=ks)
        if ks == 1:
            sidx = sidx[:, None]
        fidx_s = fi_s[sidx]
        d_samp = _point_to_tris_dist(P, V[F[fidx_s, 0]], V[F[fidx_s, 1]], V[F[fidx_s, 2]])
        d_best = np.minimum(d_best, d_samp)

    # Also test faces incident to the closest vertex for outlier distances (catches skinny long triangles fast!)
    dv, vidx = cKDTree(V).query(P)
    d_best = np.minimum(d_best, dv)
    diag_m = max(bbox_diag(V), 1e-9)
    cand_ref = np.nonzero(d_best > 5e-5 * diag_m)[0]
    if len(cand_ref) > 0:
        from mesh_io import vertex_face_lists
        vf = vertex_face_lists(len(V), F)
        # Refine at most the 400 largest-distance points so it's always < 10 ms
        if len(cand_ref) > 400:
            cand_ref = cand_ref[np.argsort(-d_best[cand_ref])[:400]]
        for pi in cand_ref:
            fids_v = vf[int(vidx[pi])]
            if not fids_v:
                continue
            fa_v = np.asarray(fids_v, dtype=np.int64)
            dv_tri = _point_to_tris_dist(P[pi : pi + 1], V[F[fa_v, 0]][None, :, :], V[F[fa_v, 1]][None, :, :], V[F[fa_v, 2]][None, :, :])[0]
            if dv_tri < d_best[pi]:
                d_best[pi] = dv_tri
    return d_best


# ---------------------------------------------------------------- Reference context (precomputed once per model)

class ReferenceStructureContext:
    """Precomputed lookup structures on the reference mesh for fast identical scoring of all arms."""

    def __init__(self, V_ref: np.ndarray, F_ref: np.ndarray, det_ref: dict[str, Any]):
        self.V = V_ref
        self.F = F_ref
        self.det = det_ref
        self.diag = max(float(det_ref["diag"]), 1e-9)
        self.h = float(det_ref["h"])

        # Dense area-uniform surface samples labeled with face index (for mapping candidate faces/verts -> reference planes)
        n_samp = min(40000, max(12000, len(F_ref)))
        fn, area = face_normals_areas(V_ref, F_ref)
        tot_a = float(area.sum())
        rng = np.random.default_rng(SEED)
        if tot_a > 1e-18 and len(F_ref) > 0:
            cdf = np.cumsum(area) / tot_a
            fi = np.minimum(np.searchsorted(cdf, rng.random(n_samp), side="right"), len(F_ref) - 1)
            r1 = np.sqrt(rng.random(n_samp))
            r2 = rng.random(n_samp)
            pts = (
                (1.0 - r1)[:, None] * V_ref[F_ref[fi, 0]]
                + (r1 * (1.0 - r2))[:, None] * V_ref[F_ref[fi, 1]]
                + (r1 * r2)[:, None] * V_ref[F_ref[fi, 2]]
            )
            self.samp_pts = pts
            self.samp_fid = fi
            self.samp_tree = cKDTree(pts)
        else:
            self.samp_pts = np.zeros((0, 3))
            self.samp_fid = np.zeros(0, dtype=np.int64)
            self.samp_tree = None

        # Precompute planar interior face mask (excludes boundary faces so edge transitions aren't penalized as plane wobble)
        self.face_plane_id = np.full(len(F_ref), -1, dtype=np.int32)
        self.face_plane_interior = np.zeros(len(F_ref), dtype=bool)
        for pl in det_ref["planes"]:
            self.face_plane_id[pl["fids"]] = pl["id"]
            if len(pl["interior_fids"]) > 0:
                self.face_plane_interior[pl["interior_fids"]] = True
            else:
                self.face_plane_interior[pl["fids"]] = True

        # Precompute reference rim KDTrees
        self.rim_trees = [cKDTree(V_ref[rm["vids"]]) for rm in det_ref["curves"]["rim_circles"]]
        # Precompute reference plane-plane line KDTrees
        self.line_trees = [cKDTree(V_ref[ln["vids"]]) for ln in det_ref["curves"]["plane_plane_lines"]]

        # Precompute reference repetition component centroids & sample clouds
        self.rep_comp_clouds: dict[int, np.ndarray] = {}
        comp_labels = det_ref["comp_labels"]
        for g in det_ref["repetitions"]:
            for inst in g["instances"]:
                cid = int(inst["comp"])
                if cid not in self.rep_comp_clouds:
                    Vc, Fc = W.extract_submesh(V_ref, F_ref, comp_labels == cid)
                    pts_c, _ = W.sample_surface_area(Vc, Fc, 600, seed=SEED)
                    self.rep_comp_clouds[cid] = pts_c


# ---------------------------------------------------------------- Evaluate all 6 structure metrics

def evaluate_structure_metrics(
    ctx: ReferenceStructureContext,
    V_cand: np.ndarray,
    F_cand: np.ndarray,
) -> dict[str, Any]:
    """Compute all 6 structure metrics on candidate mesh `(V_cand, F_cand)` against `ctx`."""
    out: dict[str, Any] = {
        "planarity_p95_rel": None,
        "planarity_mean_rel": None,
        "planar_wobble_deg": None,
        "flat_tris": None,
        "flat_tris_min": None,
        "flat_tris_wasted": None,
        "flat_tri_share": None,
        "rim_circ_p95_rel": None,
        "rim_seg_cv": None,
        "rim_intact_share": None,
        "sym_surf_p95_rel": None,
        "sym_surf_haus_rel": None,
        "sym_vert_max_rel": None,
        "inst_topo_id": None,
        "inst_geom_p95_rel": None,
        "crease_straight_p95_rel": None,
        "crease_straight_mean_rel": None,
    }
    if len(V_cand) == 0 or len(F_cand) == 0 or ctx.samp_tree is None:
        return out

    diag = ctx.diag
    det = ctx.det
    fn_c, area_c = face_normals_areas(V_cand, F_cand)
    cen_c = V_cand[F_cand].mean(axis=1)
    _, fa_c, fb_c, ie_c, bnd_c = build_edge_adjacency(F_cand)

    # Candidate feature vertices (on edges with dihedral >= 20 deg or open boundary)
    feat_v_mask = np.zeros(len(V_cand), dtype=bool)
    if len(fa_c) > 0:
        dots_c = np.clip(np.einsum("ij,ij->i", fn_c[fa_c], fn_c[fb_c]), -1.0, 1.0)
        sh = dots_c < math.cos(math.radians(20.0))
        if np.any(sh):
            feat_v_mask[ie_c[sh].ravel()] = True
    if len(bnd_c) > 0:
        feat_v_mask[bnd_c.ravel()] = True
    feat_vids = np.nonzero(feat_v_mask)[0]

    # ---- 1 & 2. Planarity residual & flat-area triangle count (wasted triangles)
    planes = det["planes"]
    if planes:
        match_tol = max(0.03 * diag, 3.0 * ctx.h)
        d_fc, j_fc = ctx.samp_tree.query(cen_c)
        matched_ref_f = ctx.samp_fid[j_fc]
        matched_pid = np.where(d_fc <= match_tol, ctx.face_plane_id[matched_ref_f], -1)
        matched_int = (d_fc <= match_tol) & ctx.face_plane_interior[matched_ref_f]

        flat_mask = matched_pid >= 0
        flat_tris = int(flat_mask.sum())
        flat_tris_min = int(sum(pl["min_tris_est"] for pl in planes))
        out["flat_tris"] = flat_tris
        out["flat_tris_min"] = flat_tris_min
        out["flat_tris_wasted"] = max(0, flat_tris - flat_tris_min)
        out["flat_tri_share"] = round(flat_tris / max(len(F_cand), 1), 4)

        # Measure planarity residual & normal wobble on candidate faces matched to originally-planar patches
        planes_by_id = {pl["id"]: pl for pl in planes}
        res_vals = []
        wob_vals = []
        w_vals = []
        for fi in np.nonzero(flat_mask)[0]:
            pid = int(matched_pid[fi])
            pl = planes_by_id[pid]
            c_p = np.asarray(pl["c"], dtype=np.float64)
            n_p = np.asarray(pl["n"], dtype=np.float64)
            # Only measure vertices of faces matched strictly to interior OR all 3 vertices if face normal is near plane
            ang = math.degrees(math.acos(min(1.0, abs(float(fn_c[fi] @ n_p)))))
            if matched_int[fi] or ang < 25.0:
                pts_f = V_cand[F_cand[fi]]
                d_pl = np.abs((pts_f - c_p) @ n_p) / diag
                res_vals.append(float(d_pl.mean()))
                wob_vals.append(ang)
                w_vals.append(float(area_c[fi]))
        if res_vals:
            ra = np.asarray(res_vals, dtype=np.float64)
            wa = np.asarray(wob_vals, dtype=np.float64)
            wt = np.maximum(np.asarray(w_vals, dtype=np.float64), 1e-18)
            wt /= wt.sum()
            out["planarity_mean_rel"] = round(float(np.sum(ra * wt)), 6)
            out["planarity_p95_rel"] = round(float(np.percentile(ra, 95)), 6)
            out["planar_wobble_deg"] = round(float(np.sum(wa * wt)), 3)

    # ---- 3. Rim circularity residual + segment regularity
    rims = det["curves"]["rim_circles"]
    if rims:
        circ_res_all: list[float] = []
        seg_cvs: list[float] = []
        intact = 0
        cand_pool = feat_vids if len(feat_vids) >= 6 else np.arange(len(V_cand))
        P_pool = V_cand[cand_pool]
        for rm, rtree in zip(rims, ctx.rim_trees):
            cen_c = np.asarray(rm["c"], dtype=np.float64)
            nc = np.asarray(rm["n"], dtype=np.float64)
            uc = np.asarray(rm["u"], dtype=np.float64)
            vc = np.asarray(rm["v"], dtype=np.float64)
            r_c = float(rm["r"])
            tol_r = max(0.03 * diag, 0.25 * r_c)
            dr, _ = rtree.query(P_pool)
            sel = cand_pool[dr <= tol_r]
            if len(sel) < 4:
                # Fall back to all candidate vertices near the rim if crease was smoothed out
                dr_all, _ = rtree.query(V_cand)
                sel = np.nonzero(dr_all <= min(tol_r, 0.03 * diag))[0]
            if len(sel) < 4:
                continue
            Pm = V_cand[sel]
            D = Pm - cen_c
            z_off = D @ nc
            D_pl = D - np.outer(z_off, nc)
            rho = np.linalg.norm(D_pl, axis=1)
            err_rel = np.hypot(rho - r_c, z_off) / max(r_c, 1e-9)
            circ_res_all.append(float(np.percentile(err_rel, 95)))

            th = np.arctan2(D_pl @ vc, D_pl @ uc)
            # Deduplicate near-identical angles (e.g. stacked vertices on thin rims)
            th_s = np.sort((th + 2.0 * math.pi) % (2.0 * math.pi))
            if rm["closed"]:
                diffs = np.diff(np.concatenate([th_s, [th_s[0] + 2.0 * math.pi]]))
                diffs = diffs[diffs > 1e-3]
                if len(diffs) >= 4:
                    seg_cvs.append(float(np.std(diffs) / max(float(np.mean(diffs)), 1e-12)))
                sec = np.floor(th_s / (2.0 * math.pi) * 16.0).astype(int) % 16
                if len(np.unique(sec)) >= 12 and len(diffs) >= 6:
                    intact += 1
            else:
                # Open arc: remove wrap gap
                diffs_all = np.diff(np.concatenate([th_s, [th_s[0] + 2.0 * math.pi]]))
                max_i = int(np.argmax(diffs_all))
                diffs = np.delete(diffs_all, max_i)
                diffs = diffs[diffs > 1e-3]
                if len(diffs) >= 3:
                    seg_cvs.append(float(np.std(diffs) / max(float(np.mean(diffs)), 1e-12)))
                    intact += 1
        if circ_res_all:
            out["rim_circ_p95_rel"] = round(float(np.median(circ_res_all)), 5)
        if seg_cvs:
            out["rim_seg_cv"] = round(float(np.median(seg_cvs)), 4)
        out["rim_intact_share"] = round(intact / len(rims), 4)

    # ---- 4. Symmetry error (exact point-to-triangle surface mirror distance + vertex mirror error!)
    if det["symmetry_planes"]:
        sym = det["symmetry_planes"][0]
        p0 = np.asarray(sym["point"], dtype=np.float64)
        n_s = np.asarray(sym["normal"], dtype=np.float64)
        n_s = n_s / max(float(np.linalg.norm(n_s)), 1e-12)
        # Vertex mirror error
        V_ref_m = V_cand - 2.0 * np.outer((V_cand - p0) @ n_s, n_s)
        dv_m, _ = cKDTree(V_cand).query(V_ref_m)
        out["sym_vert_max_rel"] = round(float(dv_m.max() / diag), 6)
        # Exact reflected surface-sample-to-mesh distance (literally 0.000000 for exact mirrored topology!)
        S_q, _ = W.sample_surface_area(V_cand, F_cand, 4000, seed=SEED)
        S_q_all = np.vstack([S_q, V_cand]) if len(V_cand) <= 4000 else S_q
        S_mir = S_q_all - 2.0 * np.outer((S_q_all - p0) @ n_s, n_s)
        ds_m = exact_points_to_mesh_dist(S_mir, V_cand, F_cand, k_near=12) / diag
        out["sym_surf_p95_rel"] = round(float(np.percentile(ds_m, 95)), 6)
        out["sym_surf_haus_rel"] = round(float(ds_m.max()), 6)

    # ---- 5. Instance-topology identity (for repeated parts!)
    if det["repetitions"]:
        n_cc_c, clab_c = connected_face_components(len(V_cand), F_cand)
        # Build quick centroid + vertex cloud per candidate component
        cand_comps: list[dict[str, Any]] = []
        for cid in range(n_cc_c):
            m = clab_c == cid
            if not np.any(m):
                continue
            Vc_i, Fc_i = W.extract_submesh(V_cand, F_cand, m)
            deg = np.bincount(Fc_i.ravel(), minlength=len(Vc_i))
            cand_comps.append({
                "cid": cid,
                "V": Vc_i,
                "F": Fc_i,
                "nv": len(Vc_i),
                "nf": len(Fc_i),
                "deg_sig": tuple(np.sort(deg).tolist()),
                "cen": Vc_i.mean(axis=0),
                "tree": cKDTree(Vc_i),
            })

        total_pairs = 0
        exact_topo_matches = 0
        geom_errs: list[float] = []
        if cand_comps:
            comp_cens = np.asarray([c["cen"] for c in cand_comps])
            for g in det["repetitions"]:
                # Match each reference instance to its best-overlapping candidate component
                matched: list[tuple[dict[str, Any], dict[str, Any]]] = []
                for inst in g["instances"]:
                    ref_pts = ctx.rep_comp_clouds[int(inst["comp"])]
                    ref_cen = ref_pts.mean(axis=0)
                    # Check 5 closest candidate components by centroid
                    dists_c = np.linalg.norm(comp_cens - ref_cen, axis=1)
                    top_k = np.argsort(dists_c)[: min(5, len(cand_comps))]
                    best_cc = None
                    for ci in top_k:
                        cc = cand_comps[int(ci)]
                        d_r, _ = cc["tree"].query(ref_pts)
                        sc = float(np.median(d_r))
                        if best_cc is None or sc < best_cc[0]:
                            best_cc = (sc, cc)
                    if best_cc is not None and best_cc[0] <= 0.08 * diag:
                        matched.append((inst, best_cc[1]))

                if len(matched) < 2:
                    continue
                # Find prototype entry (or first matched instance as reference)
                proto_inst, proto_cc = matched[0]
                T0 = np.asarray(proto_inst["T"], dtype=np.float64)
                T0_inv = np.linalg.inv(T0)
                for inst_i, cc_i in matched[1:]:
                    total_pairs += 1
                    Ti = np.asarray(inst_i["T"], dtype=np.float64)
                    # Map proto_cc -> copy i via Ti @ T0_inv
                    T_rel = Ti @ T0_inv
                    Vp_tr = proto_cc["V"] @ T_rel[:3, :3].T + T_rel[:3, 3]
                    # Vertex Hausdorff between transformed proto and copy i
                    d1, _ = cc_i["tree"].query(Vp_tr)
                    d2, _ = cKDTree(Vp_tr).query(cc_i["V"])
                    v_haus = max(float(d1.max()), float(d2.max())) / diag
                    geom_errs.append(float(max(np.percentile(d1, 95), np.percentile(d2, 95)) / diag))
                    same_topo = (
                        proto_cc["nv"] == cc_i["nv"]
                        and proto_cc["nf"] == cc_i["nf"]
                        and proto_cc["deg_sig"] == cc_i["deg_sig"]
                        and v_haus <= 5e-4
                    )
                    if same_topo:
                        exact_topo_matches += 1

        if total_pairs > 0:
            out["inst_topo_id"] = round(exact_topo_matches / total_pairs, 4)
            out["inst_geom_p95_rel"] = round(float(np.mean(geom_errs)), 6)

    # ---- 6. Crease straightness (plane-plane crease lines)
    lines = det["curves"]["plane_plane_lines"]
    if lines and len(feat_vids) > 0:
        P_feat = V_cand[feat_vids]
        line_p95s: list[float] = []
        line_means: list[float] = []
        tube_tol = min(0.03 * diag, max(0.012 * diag, 2.0 * ctx.h))
        for ln, ltree in zip(lines, ctx.line_trees):
            lp0 = np.asarray(ln["p0"], dtype=np.float64)
            ldir = np.asarray(ln["dir"], dtype=np.float64)
            dl, _ = ltree.query(P_feat)
            sel = P_feat[dl <= tube_tol]
            if len(sel) < 2:
                continue
            t = (sel - lp0) @ ldir
            proj = lp0 + np.outer(t, ldir)
            perp = np.linalg.norm(sel - proj, axis=1) / diag
            line_p95s.append(float(np.percentile(perp, 95)))
            line_means.append(float(perp.mean()))
        if line_p95s:
            out["crease_straight_p95_rel"] = round(float(np.median(line_p95s)), 6)
            out["crease_straight_mean_rel"] = round(float(np.mean(line_means)), 6)

    return out
