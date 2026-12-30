"""FYM-TQ1 Topology Quality Score: 10 components -> FOLLOWS & USABLE sub-scores.

Frozen v1.0 definition (pre-registered before scoring any candidate benchmark meshes).
Works on quad, quad-dominant, and triangle meshes; every component is in [0, 1].
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from .input_analysis import InputAnalysis, _fibonacci_sphere, analyze_input
from .loops_and_patches import compute_motorcycle_base_complex, decompose_quad_edge_loops
from .mesh_io import PolyMeshData, compute_euler_pole_budget, load_poly_mesh

SCORE_VERSION = "1.0.0"


def _scaled_jacobian_face(V: np.ndarray, face: list[int]) -> float:
    """Knupp/Verdict scaled Jacobian in [-1, 1] for quads/ngons and normalized [0, 1] for triangles."""
    m = len(face)
    pts = V[face]
    if m == 4:
        n = np.cross(pts[2] - pts[0], pts[3] - pts[1])
        nl = float(np.linalg.norm(n))
        if nl < 1e-15:
            return 0.0
        n /= nl
        sjs = []
        for k in range(4):
            prev_e = pts[(k - 1) % 4] - pts[k]
            next_e = pts[(k + 1) % 4] - pts[k]
            l1 = float(np.linalg.norm(next_e))
            l2 = float(np.linalg.norm(prev_e))
            if l1 < 1e-15 or l2 < 1e-15:
                return 0.0
            sjs.append(float(np.dot(np.cross(next_e, prev_e), n)) / (l1 * l2))
        return float(min(sjs))
    if m == 3:
        e0 = pts[1] - pts[0]
        e1 = pts[2] - pts[1]
        e2 = pts[0] - pts[2]
        l0 = float(np.linalg.norm(e0))
        l1 = float(np.linalg.norm(e1))
        l2 = float(np.linalg.norm(e2))
        if l0 < 1e-15 or l1 < 1e-15 or l2 < 1e-15:
            return 0.0
        cr = float(np.linalg.norm(np.cross(e0, -e2)))
        sin_min = min(cr / (l0 * l2), cr / (l0 * l1), cr / (l1 * l2))
        # Normalized so equilateral triangle (sin 60 = sqrt(3)/2) -> 1.0
        return float(min(1.0, (2.0 / math.sqrt(3.0)) * sin_min))
    # General n-gon fallback
    c = pts.mean(axis=0)
    rel = pts - c[None, :]
    n = np.cross(rel, np.roll(rel, -1, axis=0)).sum(axis=0)
    nl = float(np.linalg.norm(n))
    if nl < 1e-15:
        return 0.0
    n /= nl
    sjs = []
    for k in range(m):
        prev_e = pts[(k - 1) % m] - pts[k]
        next_e = pts[(k + 1) % m] - pts[k]
        l1 = float(np.linalg.norm(next_e))
        l2 = float(np.linalg.norm(prev_e))
        if l1 < 1e-15 or l2 < 1e-15:
            return 0.0
        sjs.append(float(np.dot(np.cross(next_e, prev_e), n)) / (l1 * l2))
    return float(min(sjs))


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    if len(values) == 0:
        return 1.0
    order = np.argsort(values)
    v_s = values[order]
    w_s = weights[order]
    tot = float(w_s.sum())
    if tot <= 1e-18:
        return float(np.median(values))
    cum = np.cumsum(w_s)
    idx = int(np.searchsorted(cum, 0.5 * tot))
    return float(v_s[min(idx, len(v_s) - 1)])


# ----------------------------------------------------------------------------
# FOLLOWS components (C1 .. C5)
# ----------------------------------------------------------------------------


def _comp1_curv_align(mesh: PolyMeshData, V_norm: np.ndarray, inp: InputAnalysis) -> dict[str, Any]:
    """C1: Area-weighted 4-RoSy alignment cos^2(2*theta) with principal curvature where anisotropic."""
    if inp.aniso_mean < 0.03 or len(inp.sample_pts) == 0 or not mesh.edge_faces:
        return {
            "score": None,
            "applicable": False,
            "reason": f"isotropic_or_flat (aniso_mean={inp.aniso_mean:.4f} < 0.03)",
        }

    edges = list(mesh.edge_faces.keys())
    ea = np.fromiter((e[0] for e in edges), dtype=np.int64, count=len(edges))
    eb = np.fromiter((e[1] for e in edges), dtype=np.int64, count=len(edges))
    pa = V_norm[ea]
    pb = V_norm[eb]
    ev = pb - pa
    el = np.linalg.norm(ev, axis=1)
    valid = el > 1e-12
    if not np.any(valid):
        return {"score": 0.0, "applicable": True, "reason": "zero_length_edges"}

    # Dual area per edge: sum_{f ni e} A(f) / |f|
    dual_a = np.zeros(len(edges), dtype=np.float64)
    for i, ek in enumerate(edges):
        acc = 0.0
        for fi in mesh.edge_faces[ek]:
            acc += mesh.face_areas[fi] / max(len(mesh.faces[fi]), 1)
        dual_a[i] = acc

    mids = 0.5 * (pa[valid] + pb[valid])
    eu = ev[valid] / el[valid, None]
    w_area = dual_a[valid]

    _, nn = inp.sample_tree.query(mids, k=1, workers=1)
    w_aniso = inp.aniso_weight[nn]
    d1 = inp.d1[nn]
    d2 = inp.d2[nn]

    c1 = np.abs(np.einsum("ij,ij->i", eu, d1))
    c2 = np.abs(np.einsum("ij,ij->i", eu, d2))
    t_norm = np.hypot(c1, c2)
    # Edges nearly orthogonal to surface normal project onto (d1, d2); cos^2(2*theta)
    phi = np.arctan2(c2, c1)  # in [0, pi/2]
    theta = np.minimum(phi, 0.5 * math.pi - phi)  # in [0, pi/4]
    align = np.where(t_norm > 1e-6, np.cos(2.0 * theta) ** 2, 0.0)

    weights = w_area * w_aniso
    w_sum = float(weights.sum())
    if w_sum <= 1e-18:
        return {"score": None, "applicable": False, "reason": "zero_anisotropic_weight"}

    score = float(np.sum(weights * align) / w_sum)
    mean_deg = float(np.sum(weights * np.degrees(theta)) / w_sum)
    return {
        "score": round(float(max(0.0, min(1.0, score))), 5),
        "applicable": True,
        "mean_angle_deg": round(float(mean_deg), 2),
        "aniso_mean": float(inp.aniso_mean),
    }


def _comp2_feature_capture(mesh: PolyMeshData, V_norm: np.ndarray, inp: InputAnalysis) -> dict[str, Any]:
    """C2: Length-weighted share of input crease/boundary curves lying along aligned candidate mesh edges."""
    feat = inp.features
    tot_len = float(feat["total_len"])
    if tot_len < 0.15 or len(feat["pts"]) == 0:
        return {
            "score": None,
            "applicable": False,
            "reason": f"no_macroscopic_features (len={tot_len:.4f}d < 0.15d)",
        }
    if not mesh.edge_faces:
        return {"score": 0.0, "applicable": True, "feature_len_d": round(tot_len, 4)}

    # Build subdivided candidate edge sample cloud for exact point-to-segment projection
    edges = list(mesh.edge_faces.keys())
    e_pa = np.empty((len(edges), 3), dtype=np.float64)
    e_pb = np.empty((len(edges), 3), dtype=np.float64)
    e_tan = np.empty((len(edges), 3), dtype=np.float64)
    e_len = np.empty(len(edges), dtype=np.float64)

    sub_pts: list[np.ndarray] = []
    sub_eid: list[int] = []
    step = 0.008
    for ei, (a, b) in enumerate(edges):
        pa, pb = V_norm[a], V_norm[b]
        v = pb - pa
        el = float(np.linalg.norm(v))
        e_pa[ei] = pa
        e_pb[ei] = pb
        e_len[ei] = el
        if el < 1e-12:
            e_tan[ei] = 0.0
            continue
        e_tan[ei] = v / el
        n_sub = max(1, min(20, int(math.ceil(el / step))))
        for s in range(n_sub):
            sub_pts.append(pa + ((s + 0.5) / n_sub) * v)
            sub_eid.append(ei)

    if not sub_pts:
        return {"score": 0.0, "applicable": True, "feature_len_d": round(tot_len, 4)}

    sub_pts_arr = np.asarray(sub_pts, dtype=np.float64)
    sub_eid_arr = np.asarray(sub_eid, dtype=np.int64)
    etree = cKDTree(sub_pts_arr)

    fpts = feat["pts"]
    ftans = feat["tangents"]
    fw = feat["weights"]

    k_q = min(8, len(sub_pts_arr))
    _, nn = etree.query(fpts, k=k_q, workers=1)
    if k_q == 1:
        nn = nn[:, None]

    cos_30 = math.cos(math.radians(30.0))
    cand_eids = sub_eid_arr[nn]  # (M, K)
    pa_k = e_pa[cand_eids]
    pb_k = e_pb[cand_eids]
    ab_k = pb_k - pa_k
    ab2_k = np.maximum(np.sum(ab_k * ab_k, axis=2), 1e-24)
    frac_k = np.clip(np.sum((fpts[:, None, :] - pa_k) * ab_k, axis=2) / ab2_k, 0.0, 1.0)
    proj_k = pa_k + frac_k[:, :, None] * ab_k
    dist_k = np.linalg.norm(fpts[:, None, :] - proj_k, axis=2)

    tau_k = np.clip(0.35 * e_len[cand_eids], 0.006, 0.025)
    d_score_k = np.exp(-((dist_k / tau_k) ** 2))
    dot_k = np.abs(np.einsum("md,mkd->mk", ftans, e_tan[cand_eids]))
    a_score_k = np.clip((dot_k - cos_30) / (1.0 - cos_30), 0.0, 1.0)

    best_credit = np.max(d_score_k * a_score_k, axis=1)
    score = float(np.sum(fw * best_credit) / max(float(fw.sum()), 1e-18))
    return {
        "score": round(max(0.0, min(1.0, score)), 5),
        "applicable": True,
        "feature_source": inp.features_source,
        "feature_len_d": round(tot_len, 4),
        "captured_share_50": round(float(np.sum(fw[best_credit >= 0.5]) / max(float(fw.sum()), 1e-18)), 4),
    }


def _loop_encircles_landmark(
    loop_pts: np.ndarray,
    center: np.ndarray,
    r_target: float,
) -> bool:
    """Strict geometric check: closed pure quad loop wraps tightly around landmark (center, r_target)."""
    if len(loop_pts) < 4:
        return False
    cent = loop_pts.mean(axis=0)
    if float(np.linalg.norm(cent - center)) > 1.8 * r_target:
        return False
    rads = np.linalg.norm(loop_pts - center[None, :], axis=1)
    mean_r = float(np.mean(rads))
    max_r = float(np.max(rads))
    if not (0.25 * r_target <= mean_r <= 2.5 * r_target):
        return False
    if max_r > 3.5 * r_target:
        return False
    segs = np.roll(loop_pts, -1, axis=0) - loop_pts
    perim = float(np.sum(np.linalg.norm(segs, axis=1)))
    if perim > 2.0 * math.pi * 3.5 * r_target:
        return False

    centered = loop_pts - cent[None, :]
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    n_plane = vh[2]
    z_off = abs(float(np.dot(cent - center, n_plane)))
    if z_off > 1.5 * mean_r:
        return False
    u = (loop_pts - center[None, :]) @ vh[0]
    v = (loop_pts - center[None, :]) @ vh[1]
    ang = np.arctan2(v, u)
    dang = np.diff(np.append(ang, ang[0]))
    dang = (dang + math.pi) % (2.0 * math.pi) - math.pi
    winding = abs(float(np.sum(dang))) / (2.0 * math.pi)
    return 0.85 <= winding <= 1.15


def _comp3_landmark_loops(
    V_norm: np.ndarray,
    inp: InputAnalysis,
    pure_closed_loops: list[list[int]],
) -> dict[str, Any]:
    """C3: Share of K1-detected organic landmarks encircled by a non-spiral pure closed quad loop."""
    if inp.landmarks_declined or not inp.landmarks:
        return {
            "score": None,
            "applicable": False,
            "reason": "k1_declined:" + ",".join(inp.landmarks_decline_reasons),
            "n_landmarks": 0,
            "n_encircled": 0,
        }

    loop_pts_list = [V_norm[lv] for lv in pure_closed_loops]
    n_enc = 0
    hits: list[dict[str, Any]] = []
    for lm in inp.landmarks:
        c = np.asarray(lm["pos_norm"], dtype=np.float64)
        r = max(float(lm["radius_norm"]), 0.015)
        ok = any(_loop_encircles_landmark(lp, c, r) for lp in loop_pts_list)
        if ok:
            n_enc += 1
        hits.append({"id": lm["id"], "kind": lm["kind"], "encircled": ok})

    score = n_enc / len(inp.landmarks)
    return {
        "score": round(score, 5),
        "applicable": True,
        "n_landmarks": len(inp.landmarks),
        "n_encircled": n_enc,
        "per_landmark": hits,
    }


def _loop_matches_tube_station(
    loop_pts: np.ndarray,
    center: np.ndarray,
    axis: np.ndarray,
    radius: float,
) -> bool:
    """Check whether a non-spiral pure closed quad loop forms a cross-section ring at tube station."""
    if len(loop_pts) < 4:
        return False
    cent = loop_pts.mean(axis=0)
    if float(np.linalg.norm(cent - center)) > 1.2 * radius:
        return False
    centered = loop_pts - cent[None, :]
    ax_dev = np.abs(centered @ axis)
    if float(np.max(ax_dev)) > 0.75 * radius:
        return False
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    n_plane = vh[2]
    if abs(float(np.dot(n_plane, axis))) < math.cos(math.radians(30.0)):
        return False

    helper = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(helper, axis)
    e1 /= max(float(np.linalg.norm(e1)), 1e-12)
    e2 = np.cross(axis, e1)
    rel = loop_pts - center[None, :]
    u = rel @ e1
    v = rel @ e2
    rads = np.sqrt(u * u + v * v)
    mean_r = float(np.mean(rads))
    if not (0.4 * radius <= mean_r <= 1.8 * radius):
        return False
    ang = np.arctan2(v, u)
    dang = np.diff(np.append(ang, ang[0]))
    dang = (dang + math.pi) % (2.0 * math.pi) - math.pi
    winding = abs(float(np.sum(dang))) / (2.0 * math.pi)
    return 0.85 <= winding <= 1.15


def _comp4_sweep_loops(
    V_norm: np.ndarray,
    inp: InputAnalysis,
    pure_closed_loops: list[list[int]],
) -> dict[str, Any]:
    """C4: On verified tube-like parts, share of cross-section stations matched by a closed quad loop."""
    stations = inp.tube_stations
    if len(stations) < 2:
        return {
            "score": None,
            "applicable": False,
            "reason": f"no_tubular_parts (stations={len(stations)} < 2)",
            "n_stations": len(stations),
            "n_matched": 0,
        }

    loop_pts_list = [V_norm[lv] for lv in pure_closed_loops]
    n_matched = 0
    for st in stations:
        if any(_loop_matches_tube_station(lp, st["center"], st["axis"], st["radius"]) for lp in loop_pts_list):
            n_matched += 1
    score = n_matched / len(stations)
    return {
        "score": round(score, 5),
        "applicable": True,
        "n_stations": len(stations),
        "n_matched": n_matched,
    }


def _comp5_symmetry(mesh: PolyMeshData, V_norm: np.ndarray, inp: InputAnalysis) -> dict[str, Any]:
    """C5: Bilateral mirror consistency of vertex positions, degrees, and edges when input is symmetric."""
    sym = inp.symmetry
    if not sym["is_symmetric"]:
        return {
            "score": None,
            "applicable": False,
            "reason": f"input_asymmetric (med={sym['asym_med']:.4f}, p80={sym['asym_p80']:.4f})",
        }
    n_v = len(V_norm)
    if n_v == 0 or not mesh.edge_faces:
        return {"score": 0.0, "applicable": True}

    n_sym = sym["normal"]
    d_sym = float(sym["offset"])
    signed = V_norm @ n_sym - d_sym
    V_ref = V_norm - 2.0 * signed[:, None] * n_sym[None, :]

    vtree = cKDTree(V_norm)
    dists, pi = vtree.query(V_ref, k=1, workers=1)
    h_m = max(mesh.median_edge_len / inp.diag, 1e-6)
    delta = dists / h_m

    s_vert = float(np.mean(np.exp(-((delta / 0.5) ** 2))))

    degs = np.fromiter((len(a) for a in mesh.vert_adj), dtype=np.int64, count=n_v)
    val_ok = (degs == degs[pi]) & (delta <= 0.75)
    s_val = float(np.mean(val_ok))

    edge_set = set(mesh.edge_faces.keys())
    e_hits = 0
    for a, b in edge_set:
        if delta[a] > 0.75 or delta[b] > 0.75:
            continue
        pa, pb = int(pi[a]), int(pi[b])
        if pa == pb:
            continue
        ek_m = (pa, pb) if pa < pb else (pb, pa)
        if ek_m in edge_set:
            e_hits += 1
    s_edge = e_hits / max(len(edge_set), 1)
    s_conn = 0.5 * (s_edge + s_val)
    score = 0.5 * (s_vert + s_conn)
    return {
        "score": round(max(0.0, min(1.0, score)), 5),
        "applicable": True,
        "s_vert": round(s_vert, 4),
        "s_edge": round(s_edge, 4),
        "s_val": round(s_val, 4),
        "input_asym_med": sym["asym_med"],
    }


# ----------------------------------------------------------------------------
# USABLE components (C6 .. C10)
# ----------------------------------------------------------------------------


def _comp6_poles(mesh: PolyMeshData, V_norm: np.ndarray, inp: InputAnalysis) -> dict[str, Any]:
    """C6: Irregular vertex count vs Euler/Gauss-Bonnet minimum + placement off creases/rims/hinges/silhouettes."""
    n_v = len(V_norm)
    if n_v == 0 or not mesh.faces:
        return {"score": 0.0, "applicable": True}

    budget = compute_euler_pole_budget(mesh)
    n_min = int(budget["n_min_poles"])

    int_verts = [vi for vi in range(n_v) if vi not in mesh.bnd_verts and len(mesh.vert_adj[vi]) > 0]
    n_int = len(int_verts)
    irr_verts = [vi for vi in int_verts if len(mesh.vert_adj[vi]) != 4]
    n_irr = len(irr_verts)

    if n_int == 0:
        return {
            "score": 1.0,
            "applicable": True,
            "n_interior": 0,
            "n_irregular": 0,
            "n_min_poles": n_min,
            "s_count": 1.0,
            "s_place": 1.0,
            "star_excess": 0,
        }

    # Sub-term 6a: count vs Gauss-Bonnet minimum + star/doublet penalty
    w_irr = 0.0
    star_excess = 0
    val_hist: dict[int, int] = {}
    for vi in irr_verts:
        deg = len(mesh.vert_adj[vi])
        val_hist[deg] = val_hist.get(deg, 0) + 1
        if deg in (3, 5):
            w_irr += 1.0
        else:
            w_irr += 2.0 * abs(deg - 4)
            star_excess += max(0, abs(deg - 4) - 1)

    w_excess = max(0.0, w_irr - n_min)
    rho_exc = w_excess / max(n_int, 1)
    s_count = math.exp(-8.0 * rho_exc) * math.exp(-0.15 * star_excess)

    # Sub-term 6b: placement hazard of irregular vertices
    if n_irr == 0:
        s_place = 1.0
        mean_hazards = {"crease": 0.0, "rim": 0.0, "hinge": 0.0, "curv_sil": 0.0}
    else:
        pole_pts = V_norm[irr_verts]
        pole_degs = np.fromiter((len(mesh.vert_adj[vi]) for vi in irr_verts), dtype=np.int64, count=n_irr)
        pole_nrms = mesh.vertex_normals[irr_verts]
        h_m = max(mesh.median_edge_len / inp.diag, 1e-5)

        # (1) On crease (exempting valence-3 poles at true geometric corners!)
        b_crease = np.zeros(n_irr, dtype=np.float64)
        ftree = inp.features["tree"]
        if ftree is not None and inp.features["total_len"] >= 0.15:
            df, _ = ftree.query(pole_pts, k=1, workers=1)
            b_crease = np.exp(-((df / (0.75 * h_m)) ** 2))
            corners = inp.features["corners"]
            if len(corners) > 0:
                dc, _ = cKDTree(corners).query(pole_pts, k=1, workers=1)
                is_true_corner = (pole_degs == 3) & (dc <= 1.0 * h_m)
                b_crease = np.where(is_true_corner, 0.0, b_crease)

        # (2) On landmark rim
        b_rim = np.zeros(n_irr, dtype=np.float64)
        if not inp.landmarks_declined and inp.landmarks:
            for lm in inp.landmarks:
                c = np.asarray(lm["pos_norm"], dtype=np.float64)
                r = max(float(lm["radius_norm"]), 0.015)
                rho = np.linalg.norm(pole_pts - c[None, :], axis=1)
                b_rim = np.maximum(b_rim, np.exp(-(((rho - r) / (0.30 * r)) ** 2)))

        # (3) On tube hinge / mid-cylinder shaft
        b_hinge = np.zeros(n_irr, dtype=np.float64)
        if len(inp.tube_stations) >= 2:
            for st in inp.tube_stations:
                c = st["center"]
                ax = st["axis"]
                r = max(float(st["radius"]), 0.015)
                rel = pole_pts - c[None, :]
                z_proj = rel @ ax
                r_perp = np.linalg.norm(rel - z_proj[:, None] * ax[None, :], axis=1)
                in_band = np.abs(z_proj) <= 0.55 * r
                val = np.where(in_band, np.exp(-(((r_perp - r) / (0.35 * r)) ** 2)), 0.0)
                b_hinge = np.maximum(b_hinge, val)

        # (4) High relative curvature x silhouette visibility exposure
        b_curv_sil = np.zeros(n_irr, dtype=np.float64)
        if len(inp.sample_pts) > 0:
            _, nn = inp.sample_tree.query(pole_pts, k=1, workers=1)
            k_rel = np.clip(
                (inp.kappa_mag[nn] - inp.kappa_med) / (inp.kappa_p95 - inp.kappa_med + 1.0),
                0.0,
                1.0,
            )
            # Silhouette exposure via 26 Fibonacci grazing rays (capped at 1000 poles for speed on triangle meshes)
            sil_vis = np.ones(n_irr, dtype=np.float64)
            if len(inp.T) > 0:
                ray_dirs = _fibonacci_sphere(26)
                eval_idx = np.arange(n_irr) if n_irr <= 800 else np.linspace(0, n_irr - 1, 800, dtype=np.int64)
                sub_p = pole_pts[eval_idx]
                sub_n = pole_nrms[eval_idx]
                # For each evaluated pole, shoot grazing rays (|n . d| <= 0.35)
                dots = np.abs(sub_n @ ray_dirs.T)  # (M, 26)
                pi_list, di_list = np.where(dots <= 0.35)
                if len(pi_list) > 0:
                    origs = sub_p[pi_list] + 2e-3 * sub_n[pi_list]
                    rdirs = ray_dirs[di_list]
                    hit_mask = inp.ray_mesh.ray.intersects_any(ray_origins=origs, ray_directions=rdirs)
                    tot_g = np.bincount(pi_list, minlength=len(eval_idx)).astype(np.float64)
                    vis_g = np.bincount(pi_list, weights=(~hit_mask).astype(np.float64), minlength=len(eval_idx))
                    sub_vis = np.where(tot_g > 0, vis_g / np.maximum(tot_g, 1.0), 1.0)
                    if n_irr <= 800:
                        sil_vis = sub_vis
                    else:
                        sil_vis[:] = float(np.mean(sub_vis))
            b_curv_sil = 0.8 * k_rel * sil_vis

        hazard = np.maximum.reduce([b_crease, b_rim, b_hinge, b_curv_sil])
        s_place = float(1.0 - np.mean(hazard))
        mean_hazards = {
            "crease": round(float(np.mean(b_crease)), 4),
            "rim": round(float(np.mean(b_rim)), 4),
            "hinge": round(float(np.mean(b_hinge)), 4),
            "curv_sil": round(float(np.mean(b_curv_sil)), 4),
        }

    score = math.sqrt(max(0.0, s_count) * max(0.0, s_place))
    return {
        "score": round(max(0.0, min(1.0, score)), 5),
        "applicable": True,
        "n_interior": n_int,
        "n_irregular": n_irr,
        "irregular_share": round(n_irr / max(n_int, 1), 4),
        "n_min_poles": n_min,
        "star_excess": star_excess,
        "valence_hist": {str(k): int(v) for k, v in sorted(val_hist.items())},
        "s_count": round(s_count, 4),
        "s_place": round(s_place, 4),
        "mean_hazards": mean_hazards,
    }


def _comp7_loop_structure(mesh: PolyMeshData, loop_info: dict[str, Any]) -> dict[str, Any]:
    """C7: Clean non-spiral closed/b2b quad edge-loop share, edge-weighted median length, and spiral penalty."""
    n_f = len(mesh.faces)
    if n_f == 0 or loop_info["quad_edges"] == 0:
        return {
            "score": 0.0,
            "applicable": True,
            "clean_edge_share": 0.0,
            "non_spiral_score": 0.0,
            "median_loop_len": 0.0,
            "edge_weighted_median_loop_len": 0.0,
            "s_len": 0.0,
            "spiral_loop_count": 0,
        }

    tri_equiv = sum(max(1, len(f) - 2) for f in mesh.faces)
    q_eq = max(tri_equiv / 2.0, 1.0)
    f_clean = float(loop_info["clean_non_spiral_edge_share"])
    s_non_spiral = float(loop_info["non_spiral_score"])
    ew_med = float(loop_info["edge_weighted_median_loop_len"])
    target_len = max(4.0, 0.35 * math.sqrt(q_eq))
    s_len = max(0.0, min(1.0, ew_med / target_len))
    score = s_non_spiral * 0.5 * (f_clean + s_len)
    return {
        "score": round(max(0.0, min(1.0, score)), 5),
        "applicable": True,
        "clean_edge_share": round(f_clean, 4),
        "non_spiral_score": round(s_non_spiral, 4),
        "median_loop_len": loop_info["median_loop_len"],
        "edge_weighted_median_loop_len": ew_med,
        "s_len": round(s_len, 4),
        "spiral_loop_count": loop_info["spiral_loop_count"],
        "pure_closed_loops": len(loop_info["pure_closed_loops"]),
    }


def _comp8_patch_layout(mesh: PolyMeshData) -> dict[str, Any]:
    """C8: Base-complex simplicity via Eppstein (2008) Motorcycle Graph patches per 1,000 quad-equivalents."""
    bc = compute_motorcycle_base_complex(mesh)
    p1k = float(bc["patches_per_1k_quads"])
    if bc["n_patches"] == 0:
        return {"score": 0.0, "applicable": True, **bc}
    score = 1.0 / (1.0 + p1k / 60.0)
    return {
        "score": round(max(0.0, min(1.0, score)), 5),
        "applicable": True,
        **bc,
    }


def _comp9_element_quality(mesh: PolyMeshData) -> dict[str, Any]:
    """C9: Mean of clamped Scaled Jacobian (with inversion penalty), aspect, local edge uniformity, and quad area share."""
    n_f = len(mesh.faces)
    if n_f == 0:
        return {"score": 0.0, "applicable": True}

    areas = mesh.face_areas
    tot_a = float(areas.sum())
    if tot_a <= 1e-18:
        return {"score": 0.0, "applicable": True}

    sjs = np.empty(n_f, dtype=np.float64)
    aspects = np.empty(n_f, dtype=np.float64)
    mean_el = np.empty(n_f, dtype=np.float64)
    quad_area = 0.0

    for fi, f in enumerate(mesh.faces):
        sjs[fi] = _scaled_jacobian_face(mesh.V, f)
        pts = mesh.V[f]
        el = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
        emax = float(np.max(el))
        emin = float(np.min(el))
        aspects[fi] = emin / emax if emax > 1e-15 else 0.0
        mean_el[fi] = float(np.mean(el))
        if len(f) == 4:
            quad_area += areas[fi]

    sj_pos = np.maximum(0.0, sjs)
    sj_neg_frac = float(np.mean(sjs <= 0.0))
    s_sj = float(np.sum(areas * sj_pos) / tot_a) * math.exp(-10.0 * sj_neg_frac)
    s_aspect = float(np.sum(areas * aspects) / tot_a)
    s_quad = quad_area / tot_a

    # Local edge-length uniformity across adjacent face pairs * gentle global log-std factor
    adj_ratios: list[float] = []
    for fl in mesh.edge_faces.values():
        if len(fl) == 2:
            l1, l2 = mean_el[fl[0]], mean_el[fl[1]]
            mx = max(l1, l2)
            if mx > 1e-15:
                adj_ratios.append(min(l1, l2) / mx)
    adj_mean = float(np.mean(adj_ratios)) if adj_ratios else 1.0

    all_el = np.fromiter(
        (float(np.linalg.norm(mesh.V[b] - mesh.V[a])) for a, b in mesh.edge_faces.keys()),
        dtype=np.float64,
        count=len(mesh.edge_faces),
    )
    pos_el = all_el[all_el > 1e-15]
    log_std = float(np.std(np.log(pos_el))) if len(pos_el) > 1 else 0.0
    s_unif = adj_mean * math.exp(-0.25 * log_std)

    score = 0.25 * (s_sj + s_aspect + s_unif + s_quad)
    return {
        "score": round(float(max(0.0, min(1.0, score))), 5),
        "applicable": True,
        "s_sj": round(float(s_sj), 4),
        "sj_mean_raw": round(float(np.sum(areas * sjs) / tot_a), 4),
        "sj_neg_count": int(np.sum(sjs <= 0.0)),
        "s_aspect": round(float(s_aspect), 4),
        "s_unif": round(float(s_unif), 4),
        "s_quad": round(float(s_quad), 4),
        "quad_count": sum(1 for f in mesh.faces if len(f) == 4),
        "tri_count": sum(1 for f in mesh.faces if len(f) == 3),
        "ngon_count": sum(1 for f in mesh.faces if len(f) > 4),
    }


def _comp10_density_fit(mesh: PolyMeshData, V_norm: np.ndarray, inp: InputAnalysis) -> dict[str, Any]:
    """C10: Agreement between local candidate edge length h(f) and budget-matched sqrt(LFS(q*))."""
    n_f = len(mesh.faces)
    if n_f == 0 or len(inp.sample_pts) == 0:
        return {"score": 0.0, "applicable": True}

    areas = mesh.face_areas
    tot_a = float(areas.sum())
    if tot_a <= 1e-18:
        return {"score": 0.0, "applicable": True}

    h_f = np.empty(n_f, dtype=np.float64)
    cents_n = np.empty((n_f, 3), dtype=np.float64)
    for fi, f in enumerate(mesh.faces):
        pts = V_norm[f]
        cents_n[fi] = pts.mean(axis=0)
        h_f[fi] = float(np.mean(np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)))

    _, nn = inp.sample_tree.query(cents_n, k=1, workers=1)
    target_shape = np.sqrt(np.maximum(inp.lfs[nn], 1e-6))

    valid = (h_f > 1e-12) & (areas > 1e-18)
    if not np.any(valid):
        return {"score": 0.0, "applicable": True}

    ratios = h_f[valid] / target_shape[valid]
    c_scale = _weighted_median(ratios, areas[valid])
    h_hat = max(c_scale, 1e-12) * target_shape[valid]
    log_err = np.log(h_f[valid] / h_hat)
    rms_log = math.sqrt(float(np.sum(areas[valid] * (log_err ** 2)) / float(areas[valid].sum())))
    score = math.exp(-1.5 * rms_log)
    return {
        "score": round(max(0.0, min(1.0, score)), 5),
        "applicable": True,
        "rms_log_err": round(rms_log, 4),
        "lfs_p10": round(float(np.percentile(inp.lfs, 10.0)), 4),
        "lfs_p90": round(float(np.percentile(inp.lfs, 90.0)), 4),
    }


# ----------------------------------------------------------------------------
# Public scoring API
# ----------------------------------------------------------------------------


def score_mesh(
    candidate: str | Path | PolyMeshData,
    input_ref: str | Path | PolyMeshData | InputAnalysis | None = None,
    *,
    fymesher_bin: str | Path | None = None,
    features_mode: str = "auto",
    detect_landmarks: bool = True,
    landmarks_override: list[dict[str, Any]] | None = None,
    weld: bool = True,
) -> dict[str, Any]:
    """Evaluate the 10-component topology score on any quad, quad-dominant, or triangle mesh.

    If `input_ref` is None, the triangulated candidate mesh itself serves as the reference surface.
    Pass a cached `InputAnalysis` when scoring multiple candidate arms for the same input mesh.
    """
    t0 = time.perf_counter()
    cand = candidate if isinstance(candidate, PolyMeshData) else load_poly_mesh(candidate, weld=weld)

    if isinstance(input_ref, InputAnalysis):
        inp = input_ref
    else:
        ref_src = cand if input_ref is None else input_ref
        inp = analyze_input(
            ref_src,
            fymesher_bin=fymesher_bin,
            features_mode=features_mode,
            detect_landmarks=detect_landmarks,
            landmarks_override=landmarks_override,
        )

    t_score_start = time.perf_counter()
    V_norm = (cand.V - inp.center[None, :]) / inp.diag if len(cand.V) else np.zeros((0, 3), dtype=np.float64)

    loop_info = decompose_quad_edge_loops(cand)
    pure_closed = loop_info["pure_closed_loops"]

    # FOLLOWS (5 components)
    c1 = _comp1_curv_align(cand, V_norm, inp)
    c2 = _comp2_feature_capture(cand, V_norm, inp)
    c3 = _comp3_landmark_loops(V_norm, inp, pure_closed)
    c4 = _comp4_sweep_loops(V_norm, inp, pure_closed)
    c5 = _comp5_symmetry(cand, V_norm, inp)

    # USABLE (5 components)
    c6 = _comp6_poles(cand, V_norm, inp)
    c7 = _comp7_loop_structure(cand, loop_info)
    c8 = _comp8_patch_layout(cand)
    c9 = _comp9_element_quality(cand)
    c10 = _comp10_density_fit(cand, V_norm, inp)

    follows_map = {
        "curv_align": c1,
        "feature_capture": c2,
        "landmark_loops": c3,
        "sweep_loops": c4,
        "symmetry": c5,
    }
    usable_map = {
        "poles": c6,
        "loop_structure": c7,
        "patch_layout": c8,
        "element_quality": c9,
        "density_fit": c10,
    }

    follows_vals = [v["score"] for v in follows_map.values() if v["applicable"] and v["score"] is not None]
    usable_vals = [v["score"] for v in usable_map.values() if v["applicable"] and v["score"] is not None]

    follows_score = round(float(np.mean(follows_vals)), 5) if follows_vals else None
    usable_score = round(float(np.mean(usable_vals)), 5) if usable_vals else 0.0
    topo_score = (
        round(0.5 * (follows_score + usable_score), 5)
        if follows_score is not None
        else usable_score
    )

    score_s = round(time.perf_counter() - t_score_start, 4)
    total_s = round(time.perf_counter() - t0, 4)

    return {
        "version": SCORE_VERSION,
        "follows": follows_score,
        "usable": usable_score,
        "topo_score": topo_score,
        "follows_applicable": [k for k, v in follows_map.items() if v["applicable"]],
        "components": {**follows_map, **usable_map},
        "mesh_summary": {
            "vertices": len(cand.V),
            "faces": len(cand.faces),
            "edges": len(cand.edge_faces),
            "boundary_edges": len(cand.bnd_edges),
            "nonmanifold_edges": len(cand.nm_edges),
            "quads": c9.get("quad_count", 0),
            "tris": c9.get("tri_count", 0),
            "ngons": c9.get("ngon_count", 0),
            "tri_equiv": sum(max(1, len(f) - 2) for f in cand.faces),
        },
        "timing": {
            "input_analysis_s": inp.analysis_seconds,
            "score_s": score_s,
            "total_s": total_s,
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score a candidate mesh's topology (FOLLOWS + USABLE).")
    ap.add_argument("candidate", type=Path, help="Candidate mesh (.obj/.glb/.gltf)")
    ap.add_argument("--input", type=Path, default=None, help="Reference input mesh (default: candidate itself)")
    ap.add_argument("--fymesher-bin", type=Path, default=None, help="Optional fymesher CLI binary")
    ap.add_argument("--no-landmarks", action="store_true", help="Disable K1 landmark detector")
    ap.add_argument("--out", type=Path, default=None, help="Write JSON report here")
    args = ap.parse_args(argv)

    res = score_mesh(
        args.candidate,
        args.input,
        fymesher_bin=args.fymesher_bin,
        detect_landmarks=not args.no_landmarks,
    )
    txt = json.dumps(res, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt + "\n", encoding="utf-8")
    else:
        print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
