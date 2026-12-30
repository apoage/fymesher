"""Independent geometric & topological measurements for FYM-K2 guided quad meshes.

Measures across ANY polygon mesh (guided Route A, unguided Route A, K1 rings_quad, Blender QuadriFlow):
  1. Guide-ring edge-loop presence: distance from each guide ring to the nearest winding-1 closed edge cycle
     on the output mesh's edge graph, plus tangent alignment angle AND topological straight-through quad-loop
     continuity (separating real anatomical quad loops from vertex-snapped 90-degree staircases!).
  2. Irregular-vertex placement relative to detected landmarks (core vs rim vs buffer/saddle zone).
  3. Output bilateral symmetry across both K1's detected plane and the axis-aligned guide plane.
  4. Parsing of fymesher's `quad_report.json` and `lod<k>_guides_check_v01.json` (kept/released/why).
"""
from __future__ import annotations

import heapq
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from common import load_obj_poly
from quad_metrics import analyze_poly_mesh


def _build_poly_graph(V: np.ndarray, faces: list[list[int]]) -> tuple[list[list[int]], dict[tuple[int, int], list[int]], float]:
    """Return vertex adjacency list, undirected edge -> incident face indices, and mean edge length."""
    n = len(V)
    adj_sets: list[set[int]] = [set() for _ in range(n)]
    edge_faces: dict[tuple[int, int], list[int]] = {}
    for fi, f in enumerate(faces):
        m = len(f)
        for i in range(m):
            a, b = int(f[i]), int(f[(i + 1) % m])
            if a == b:
                continue
            adj_sets[a].add(b)
            adj_sets[b].add(a)
            k = (a, b) if a < b else (b, a)
            edge_faces.setdefault(k, []).append(fi)
    adj = [sorted(s) for s in adj_sets]
    if edge_faces:
        elens = [float(np.linalg.norm(V[a] - V[b])) for (a, b) in edge_faces]
        h = float(np.mean(elens))
    else:
        h = 1e-6
    return adj, edge_faces, max(h, 1e-12)


def _polyline_closest(pts_loop: np.ndarray, query_pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """For each query point, find closest point on closed polyline `pts_loop` (dense segments).

    Returns (dists, arc_params, unit_tangents, total_len).
    """
    m = len(pts_loop)
    a = pts_loop
    b = np.roll(pts_loop, -1, axis=0)
    ab = b - a
    seg_lens = np.linalg.norm(ab, axis=1)
    total_len = float(np.sum(seg_lens))
    if total_len < 1e-12 or m < 3:
        z = np.zeros(len(query_pts), dtype=np.float64)
        return np.full(len(query_pts), 1e9), z, np.zeros((len(query_pts), 3)), 0.0
    cum = np.concatenate([[0.0], np.cumsum(seg_lens[:-1])])
    unit_t = ab / np.maximum(seg_lens[:, None], 1e-15)

    # Dense sample approximation along segments (subdivide each segment into 4 samples -> exact within <0.001*diag)
    sub_pts = []
    sub_t = []
    sub_tan = []
    for i in range(m):
        for s in (0.0, 0.25, 0.5, 0.75):
            sub_pts.append(a[i] + s * ab[i])
            sub_t.append(cum[i] + s * seg_lens[i])
            sub_tan.append(unit_t[i])
    sub_pts_arr = np.asarray(sub_pts, dtype=np.float64)
    sub_t_arr = np.asarray(sub_t, dtype=np.float64)
    sub_tan_arr = np.asarray(sub_tan, dtype=np.float64)

    tree = cKDTree(sub_pts_arr)
    dists, idx = tree.query(query_pts, k=1)
    # Refine projection onto the hit segment for sub-sample precision
    seg_i = idx // 4
    p_a = a[seg_i]
    v_ab = ab[seg_i]
    l2 = np.maximum(np.sum(v_ab * v_ab, axis=1), 1e-24)
    frac = np.clip(np.sum((query_pts - p_a) * v_ab, axis=1) / l2, 0.0, 1.0)
    proj = p_a + frac[:, None] * v_ab
    dists_exact = np.linalg.norm(query_pts - proj, axis=1)
    params_exact = (cum[seg_i] + frac * seg_lens[seg_i]) % total_len
    return dists_exact, params_exact, unit_t[seg_i], total_len


def find_nearest_closed_edge_loop(
    V: np.ndarray,
    faces: list[list[int]],
    adj: list[list[int]],
    edge_faces: dict[tuple[int, int], list[int]],
    mean_edge: float,
    loop_pts: np.ndarray,
    diag: float,
) -> dict[str, Any]:
    """Find the minimum-cost winding-1 closed edge cycle in `(V, faces)` tracking closed curve `loop_pts`.

    Returns distance stats (mean/max in diag units and mean-edge units), tangent error (deg),
    topological straight-through quad-loop continuity (`quad_straight_share`), and cycle vertex count.
    """
    n = len(V)
    if n == 0 or len(loop_pts) < 3:
        return {
            "found": False, "cycle_verts": 0, "mean_dist_norm": None, "max_dist_norm": None,
            "mean_dist_h": None, "tangent_err_deg": None, "quad_straight_share": 0.0,
            "is_exact_tol": False, "is_clean_quad_loop": False,
        }

    d_v, t_v, tan_v, L = _polyline_closest(loop_pts, V)
    if L < 1e-12:
        return {
            "found": False, "cycle_verts": 0, "mean_dist_norm": None, "max_dist_norm": None,
            "mean_dist_h": None, "tangent_err_deg": None, "quad_straight_share": 0.0,
            "is_exact_tol": False, "is_clean_quad_loop": False,
        }

    # Restrict corridor progressively (2.5h, 4.5h, 8h) for speed + guaranteed finding
    best_cycle: list[int] | None = None
    best_cost = float("inf")

    for rad_mult in (2.5, 4.5, 9.0):
        rad = max(rad_mult * mean_edge, 0.04 * diag)
        in_corr = (d_v <= rad) & np.array([len(adj[i]) > 0 for i in range(n)], dtype=bool)
        corr_idx = np.where(in_corr)[0]
        if len(corr_idx) < 3:
            continue

        # Pick up to 6 seed vertices nearest the t=0 cut (with minimal distance to loop)
        dt0 = np.minimum(t_v[corr_idx], L - t_v[corr_idx])
        seed_scores = d_v[corr_idx] + 0.35 * dt0
        order = np.argsort(seed_scores)[:6]
        seeds = [int(corr_idx[i]) for i in order]

        # Run lifted-winding Dijkstra from (seed, 0) to (seed, +1) (and -1)
        for s in seeds:
            dist_map: dict[tuple[int, int], float] = {(s, 0): 0.0}
            parent: dict[tuple[int, int], tuple[int, int]] = {}
            pq: list[tuple[float, int, int]] = [(0.0, s, 0)]
            found_target: tuple[int, int] | None = None

            while pq:
                c, u, w = heapq.heappop(pq)
                if c > dist_map.get((u, w), float("inf")) + 1e-12:
                    continue
                if c >= best_cost:
                    break
                if u == s and abs(w) == 1:
                    found_target = (u, w)
                    break
                tu = t_v[u]
                pu = V[u]
                du = d_v[u]
                for v in adj[u]:
                    if not in_corr[v]:
                        continue
                    dt = t_v[v] - tu
                    dw = 0
                    if dt < -0.5 * L:
                        dt += L
                        dw = 1
                    elif dt > 0.5 * L:
                        dt -= L
                        dw = -1
                    if abs(dt) >= 0.48 * L:
                        continue
                    nw = w + dw
                    if abs(nw) > 1:
                        continue
                    elen = float(np.linalg.norm(V[v] - pu))
                    mid_d = 0.5 * (du + d_v[v])
                    # Strongly penalize drifting away from the guide ring (relative to mean edge)
                    ec = elen * (1.0 + 30.0 * (mid_d / mean_edge) ** 2)
                    nc = c + ec
                    st = (v, nw)
                    if nc < dist_map.get(st, float("inf")):
                        dist_map[st] = nc
                        parent[st] = (u, w)
                        heapq.heappush(pq, (nc, v, nw))

            if found_target is not None and dist_map[found_target] < best_cost:
                # Reconstruct simple vertex cycle
                path: list[int] = []
                cur = found_target
                while cur != (s, 0):
                    path.append(cur[0])
                    cur = parent[cur]
                path.reverse()
                # If a vertex was visited at both w=0 and w=1, extract the simple winding-1 sub-cycle
                if len(set(path)) < len(path):
                    seen_pos: dict[int, int] = {}
                    for idx_p, vp in enumerate(path):
                        if vp in seen_pos:
                            sub = path[seen_pos[vp]:idx_p]
                            if len(sub) >= 3 and len(set(sub)) == len(sub):
                                path = sub
                                break
                        else:
                            seen_pos[vp] = idx_p
                if len(path) >= 3 and len(set(path)) == len(path):
                    best_cost = dist_map[found_target]
                    best_cycle = path
        if best_cycle is not None:
            break

    if best_cycle is None:
        return {
            "found": False, "cycle_verts": 0, "mean_dist_norm": None, "max_dist_norm": None,
            "mean_dist_h": None, "tangent_err_deg": None, "quad_straight_share": 0.0,
            "is_exact_tol": False, "is_clean_quad_loop": False,
        }

    k = len(best_cycle)
    cyc_pts = V[best_cycle]
    # Evaluate bidirectional distance: cycle vertices & edge midpoints -> loop, AND loop samples -> cycle edges!
    mids = 0.5 * (cyc_pts + np.roll(cyc_pts, -1, axis=0))
    d_mids, _, _, _ = _polyline_closest(loop_pts, mids)
    d_verts = d_v[best_cycle]
    all_c2l = np.concatenate([d_verts, d_mids])

    # Also sample cycle edges densely and measure distance from loop_pts -> cycle
    cyc_sub = []
    for i in range(k):
        pa = cyc_pts[i]
        pb = cyc_pts[(i + 1) % k]
        for f in (0.0, 0.25, 0.5, 0.75):
            cyc_sub.append(pa + f * (pb - pa))
    d_l2c, _ = cKDTree(np.asarray(cyc_sub)).query(loop_pts, k=1)

    mean_dist = 0.5 * (float(np.mean(all_c2l)) + float(np.mean(d_l2c)))
    max_dist = max(float(np.max(all_c2l)), float(np.max(d_l2c)))

    # Tangent error: angle in [0, 90] deg between each cycle edge and guide ring tangent at edge midpoint
    _, _, tan_mids, _ = _polyline_closest(loop_pts, mids)
    edge_vecs = np.roll(cyc_pts, -1, axis=0) - cyc_pts
    edge_lens = np.linalg.norm(edge_vecs, axis=1)
    edge_u = edge_vecs / np.maximum(edge_lens[:, None], 1e-15)
    cos_ang = np.clip(np.abs(np.einsum("ij,ij->i", edge_u, tan_mids)), 0.0, 1.0)
    tan_errs = np.degrees(np.arccos(cos_ang))
    tan_err_mean = float(np.average(tan_errs, weights=np.maximum(edge_lens, 1e-12)))

    # Topological quad-loop continuity: at each cycle vertex v with incoming edge (prev, v) and outgoing (v, next),
    # do those two edges share a face? If YES -> 90-deg staircase corner; if NO -> straight-through edge loop!
    straight_cnt = 0
    reg_straight_cnt = 0
    for i in range(k):
        u_prev = best_cycle[(i - 1) % k]
        v = best_cycle[i]
        u_next = best_cycle[(i + 1) % k]
        k1 = (u_prev, v) if u_prev < v else (v, u_prev)
        k2 = (v, u_next) if v < u_next else (u_next, v)
        f1 = set(edge_faces.get(k1, []))
        f2 = set(edge_faces.get(k2, []))
        if not (f1 & f2):
            straight_cnt += 1
            if len(adj[v]) == 4:
                reg_straight_cnt += 1

    straight_share = straight_cnt / max(k, 1)
    reg_straight_share = reg_straight_cnt / max(k, 1)
    mean_norm = mean_dist / max(diag, 1e-12)
    max_norm = max_dist / max(diag, 1e-12)

    return {
        "found": True,
        "cycle_verts": k,
        "mean_dist_norm": round(mean_norm, 6),
        "max_dist_norm": round(max_norm, 6),
        "mean_dist_h": round(mean_dist / mean_edge, 4),
        "max_dist_h": round(max_dist / mean_edge, 4),
        "tangent_err_deg": round(tan_err_mean, 2),
        "quad_straight_share": round(straight_share, 4),
        "reg_straight_share": round(reg_straight_share, 4),
        # Within fymesher's exact tolerance (max <= 0.0025 diag & mean <= 0.0012 diag)
        "is_exact_tol": bool(max_norm <= 0.0025 and mean_norm <= 0.0012),
        # Genuine anatomical quad edge loop: close to guide ring AND topologically straight (not a staircase!)
        "is_clean_quad_loop": bool(mean_norm <= 0.012 and straight_share >= 0.80 and tan_err_mean <= 20.0),
    }


def trace_pure_closed_quad_loops(
    V: np.ndarray,
    faces: list[list[int]],
    adj: list[list[int]],
    edge_faces: dict[tuple[int, int], list[int]],
) -> list[list[int]]:
    """Trace every pure straight-through closed valence-4 edge loop (Blender Alt+Click edge loop).

    At each interior valence-4 vertex v entering from u, the continuation edge (v, w) is the unique
    edge sharing ZERO incident faces with (u, v). Loops stop at triangles, boundaries, or valence != 4 poles.
    """
    def _next_straight(u: int, v: int) -> int | None:
        if len(adj[v]) != 4:
            return None
        k_in = (u, v) if u < v else (v, u)
        f_in = set(edge_faces.get(k_in, []))
        # Require both incident faces of incoming edge to be quads
        if len(f_in) != 2 or any(len(faces[fi]) != 4 for fi in f_in):
            return None
        cands = []
        for w in adj[v]:
            if w == u:
                continue
            k_out = (v, w) if v < w else (w, v)
            f_out = set(edge_faces.get(k_out, []))
            if not (f_in & f_out):
                cands.append(w)
        return cands[0] if len(cands) == 1 else None

    visited_dir: set[tuple[int, int]] = set()
    closed_loops: list[list[int]] = []
    for (a, b) in edge_faces:
        for start in ((a, b), (b, a)):
            if start in visited_dir:
                continue
            path = [start[0], start[1]]
            cur = start
            seen_local = {cur}
            closed = False
            while True:
                nxt = _next_straight(cur[0], cur[1])
                if nxt is None:
                    break
                nd = (cur[1], nxt)
                if nd == start:
                    closed = True
                    break
                if nd in seen_local:
                    break
                seen_local.add(nd)
                path.append(nxt)
                cur = nd
            if closed:
                lv = path[:-1]
                for i in range(len(lv)):
                    u, v = lv[i], lv[(i + 1) % len(lv)]
                    visited_dir.add((u, v))
                    visited_dir.add((v, u))
                if len(lv) >= 3:
                    closed_loops.append(lv)
    return closed_loops


def measure_mesh_against_guides(
    obj_path: str | Path,
    guides: dict[str, Any],
    *,
    saddles_world: list[list[float]] | None = None,
) -> dict[str, Any]:
    """Run all geometric & topological guide metrics on one output polygon OBJ."""
    V, faces = load_obj_poly(obj_path)
    qm = analyze_poly_mesh(V, faces)
    meta = guides.get("meta", {})
    diag = float(meta.get("mesh_diag_world", 1.0))
    center = np.asarray(meta.get("mesh_center_world", [0.0, 0.0, 0.0]), dtype=np.float64)

    adj, edge_faces, mean_edge = _build_poly_graph(V, faces)

    # 1. Guide rings -> nearest closed edge loop
    per_ring: list[dict[str, Any]] = []
    ring_meta_by_id = {r["id"]: r for r in meta.get("rings", [])}
    ring_items: list[tuple[str, str, int, np.ndarray]] = []
    for lp in guides.get("loops", []):
        ring_items.append((lp["id"], lp.get("keep", "soft"), int(lp.get("priority", 0)), np.asarray(lp["points"], dtype=np.float64)))
    for st in guides.get("strokes", []):
        if st.get("kind") == "feature" and st.get("closed", False):
            rm = ring_meta_by_id.get(st["id"], {})
            ring_items.append((st["id"], "feature_stroke", int(rm.get("priority", 0)), np.asarray(st["points"], dtype=np.float64)))

    for lid, keep_kind, prio, pts_w in ring_items:
        res = find_nearest_closed_edge_loop(V, faces, adj, edge_faces, mean_edge, pts_w, diag)
        rm = ring_meta_by_id.get(lid, {})
        per_ring.append({
            "id": lid,
            "keep": keep_kind,
            "priority": prio,
            "ring_index": rm.get("ring_index"),
            "landmark_kind": rm.get("landmark_kind"),
            "symmetry_role": rm.get("symmetry_role"),
            **res,
        })

    # 1b. Pure topological closed valence-4 edge loops (Blender Alt+Click artist edge loops!)
    pure_loops = trace_pure_closed_quad_loops(V, faces, adj, edge_faces)
    pure_loop_pts = [V[lv] for lv in pure_loops]
    r0_items = [(lid, pts_w) for (lid, keep_kind, _, pts_w) in ring_items if ring_meta_by_id.get(lid, {}).get("ring_index") == 0]
    r0_pure_dists: list[float] = []
    for _, pts_w in r0_items:
        if not pure_loop_pts:
            continue
        best_d = float("inf")
        for lpts in pure_loop_pts:
            d1, _, _, _ = _polyline_closest(pts_w, lpts)
            d2, _, _, _ = _polyline_closest(lpts, pts_w)
            md = 0.5 * (float(np.mean(d1)) + float(np.mean(d2))) / max(diag, 1e-12)
            if md < best_d:
                best_d = md
        if math.isfinite(best_d):
            r0_pure_dists.append(best_d)
    pure_quad_loops_summary = {
        "total_pure_closed_loops": len(pure_loops),
        "r0_count": len(r0_items),
        "r0_hits_025": sum(1 for d in r0_pure_dists if d <= 0.025),
        "r0_hits_015": sum(1 for d in r0_pure_dists if d <= 0.015),
        "r0_mean_dist_norm": round(float(np.mean(r0_pure_dists)), 5) if r0_pure_dists else None,
        "r0_min_dist_norm": round(float(np.min(r0_pure_dists)), 5) if r0_pure_dists else None,
    }

    exact_rings = [r for r in per_ring if r["keep"] in ("exact", "feature_stroke")]
    r0_rings = [r for r in exact_rings if r.get("ring_index") == 0]

    def _agg(subset: list[dict[str, Any]]) -> dict[str, Any]:
        if not subset:
            return {
                "count": 0, "found": 0, "exact_tol_hits": 0, "clean_quad_loops": 0,
                "mean_dist_norm": None, "max_dist_norm": None, "mean_dist_h": None,
                "tangent_err_deg": None, "quad_straight_share": None,
            }
        found = [r for r in subset if r["found"]]
        return {
            "count": len(subset),
            "found": len(found),
            "exact_tol_hits": sum(1 for r in subset if r["is_exact_tol"]),
            "clean_quad_loops": sum(1 for r in subset if r["is_clean_quad_loop"]),
            "mean_dist_norm": round(float(np.mean([r["mean_dist_norm"] for r in found])), 5) if found else None,
            "max_dist_norm": round(float(np.max([r["max_dist_norm"] for r in found])), 5) if found else None,
            "mean_dist_h": round(float(np.mean([r["mean_dist_h"] for r in found])), 3) if found else None,
            "tangent_err_deg": round(float(np.mean([r["tangent_err_deg"] for r in found])), 2) if found else None,
            "quad_straight_share": round(float(np.mean([r["quad_straight_share"] for r in found])), 4) if found else None,
        }

    # 2. Irregular vertex placement relative to landmarks (core vs rim vs buffer/saddle)
    lms = meta.get("landmarks", [])
    pole_pos = np.asarray(qm["pole_positions"], dtype=np.float64) if qm["pole_positions"] else np.zeros((0, 3))
    pole_val = np.asarray(qm["pole_valences"], dtype=np.int64) if qm["pole_valences"] else np.zeros((0,), dtype=np.int64)
    in_core = 0
    on_rim = 0
    in_buffer = 0
    near_saddle = 0
    pole_lm_dists = []
    if len(pole_pos) > 0 and lms:
        lm_c = np.asarray([lm["pos_world"] for lm in lms], dtype=np.float64)
        lm_r = np.asarray([max(0.02, float(lm["radius_norm"])) * diag for lm in lms], dtype=np.float64)
        saddle_tree = cKDTree(np.asarray(saddles_world, dtype=np.float64)) if saddles_world else None
        for p in pole_pos:
            ds = np.linalg.norm(lm_c - p[None, :], axis=1)
            j = int(np.argmin(ds))
            d_min = float(ds[j])
            pole_lm_dists.append(d_min / max(diag, 1e-12))
            rel_r = d_min / lm_r[j]
            if rel_r <= 0.85:
                in_core += 1
            elif rel_r <= 1.85:
                on_rim += 1
            else:
                in_buffer += 1
            if saddle_tree is not None:
                dsad, _ = saddle_tree.query(p, k=1)
                if float(dsad) <= 0.06 * diag:
                    near_saddle += 1

    n_irr = len(pole_pos)
    irr_placement = {
        "total": n_irr,
        "share": qm["irregular_share"],
        "val_lt4": int(np.sum(pole_val < 4)) if n_irr else 0,
        "val_5": int(np.sum(pole_val == 5)) if n_irr else 0,
        "val_gt5": int(np.sum(pole_val > 5)) if n_irr else 0,
        "in_landmark_core": in_core,
        "on_landmark_rim": on_rim,
        "in_buffer_zone": in_buffer,
        "near_morse_saddle": near_saddle,
        "rim_share": round(on_rim / max(n_irr, 1), 4),
        "core_share": round(in_core / max(n_irr, 1), 4),
        "buffer_share": round(in_buffer / max(n_irr, 1), 4),
        "mean_dist_to_lm_norm": round(float(np.mean(pole_lm_dists)), 4) if pole_lm_dists else None,
    }

    # 3. Output symmetry across K1 detected plane AND axis-aligned guide plane
    sym_info = meta.get("symmetry_info", {})
    sym_metrics: dict[str, Any] = {}
    if len(V) > 0:
        tree_v = cKDTree(V)
        if "detected_normal" in sym_info:
            n_det = np.asarray(sym_info["detected_normal"], dtype=np.float64)
            n_det = n_det / max(float(np.linalg.norm(n_det)), 1e-12)
            d_w = float(sym_info["detected_offset_world"])
            sgn = V @ n_det - d_w
            V_ref = V - 2.0 * sgn[:, None] * n_det[None, :]
            dv_det, _ = tree_v.query(V_ref, k=1)
            sym_metrics["k1_plane_med_norm"] = round(float(np.median(dv_det)) / diag, 5)
            sym_metrics["k1_plane_p95_norm"] = round(float(np.percentile(dv_det, 95.0)) / diag, 5)
            sym_metrics["k1_plane_max_norm"] = round(float(np.max(dv_det)) / diag, 5)
        if "symmetry" in guides and guides["symmetry"] is not None:
            ax_i = {"x": 0, "y": 1, "z": 2}[guides["symmetry"]["axis"]]
            off = float(guides["symmetry"]["offset"])
            V_ax = V.copy()
            V_ax[:, ax_i] = 2.0 * off - V_ax[:, ax_i]
            dv_ax, _ = tree_v.query(V_ax, k=1)
            sym_metrics["axis_plane_med_norm"] = round(float(np.median(dv_ax)) / diag, 5)
            sym_metrics["axis_plane_p95_norm"] = round(float(np.percentile(dv_ax, 95.0)) / diag, 5)
            sym_metrics["axis_plane_max_norm"] = round(float(np.max(dv_ax)) / diag, 5)

    qm_clean = {k: v for k, v in qm.items() if k not in ("pole_positions", "pole_valences")}
    return {
        "mesh_metrics": qm_clean,
        "mean_edge_norm": round(mean_edge / max(diag, 1e-12), 6),
        "exact_rings_summary": _agg(exact_rings),
        "r0_rings_summary": _agg(r0_rings),
        "all_rings_summary": _agg(per_ring),
        "pure_quad_loops": pure_quad_loops_summary,
        "per_ring": per_ring,
        "irregular_placement": irr_placement,
        "symmetry": sym_metrics,
    }


def parse_quad_run_report(run_dir: str | Path, lod_idx: int = 0) -> dict[str, Any]:
    """Extract kept/released loops, release reason, lock share, imprint stats, symmetry gate, and guide-check from quad dir."""
    run_dir = Path(run_dir)
    qrep_path = run_dir / "quad_report.json"
    gchk_path = run_dir / f"lod{lod_idx}_guides_check_v01.json"

    out: dict[str, Any] = {"has_report": qrep_path.exists(), "has_guide_check": gchk_path.exists()}
    if qrep_path.exists():
        qr = json.loads(qrep_path.read_text())
        rep = qr.get("report", {})
        gr = rep.get("guides")
        lods = rep.get("lods", [])
        lod = lods[lod_idx] if lod_idx < len(lods) else {}
        lg = lod.get("guides")
        out["seconds_total"] = qr.get("seconds")
        out["peak_rss_mb"] = qr.get("peak_rss_mb")
        out["work_faces"] = rep.get("work_faces")
        out["tri_fallback"] = lod.get("tri_fallback")
        out["flipped_vs_high"] = lod.get("flipped_vs_high")
        out["rings_collapsed"] = lod.get("reduce", {}).get("rings_collapsed")
        out["diagonal_collapses"] = lod.get("reduce", {}).get("diagonal_collapses")
        out["refused_lock"] = lod.get("reduce", {}).get("refused_lock")
        if gr:
            out["s0"] = gr.get("s0")
            out["work_feature_edges"] = gr.get("work_feature_edges")
            out["work_paths_failed"] = gr.get("work_paths_failed")
            out["snaps_dropped_near_guides"] = gr.get("snaps_dropped_near_guides")
            out["field_flow_mean_deg"] = gr.get("field_flow_mean_deg")
            out["symmetry_gate"] = gr.get("symmetry_gate")
            out["mirror_seams"] = gr.get("mirror_seams")
            out["symmetrize_notes_count"] = len(gr.get("symmetrize_notes", []))
            out["imprint_extract_found"] = sum(1 for x in gr.get("imprint_extract", []) if x.get("found"))
            out["imprint_extract_total"] = len(gr.get("imprint_extract", []))
        if lg:
            out["released"] = lg.get("released", [])
            out["lock_share_before"] = lg.get("lock_share", [None, None])[0]
            out["lock_share_after"] = lg.get("lock_share", [None, None])[1]
            out["locked_vertices"] = lg.get("locked_vertices")
            out["rings_refused_lock"] = lg.get("rings_refused_lock")
            imp_f = lg.get("imprint_final", [])
            out["imprint_final_found"] = sum(1 for x in imp_f if x.get("found") and not x.get("id", "").startswith("mirror_seam"))
            out["imprint_final_total"] = sum(1 for x in imp_f if not x.get("id", "").startswith("mirror_seam"))
            out["imprint_final_failed_ids"] = [x["id"] for x in imp_f if not x.get("found") and not x.get("id", "").startswith("mirror_seam")]
            out["exists_probe"] = lg.get("exists_probe", [])

    if gchk_path.exists():
        gc = json.loads(gchk_path.read_text())
        ex = gc.get("exact_loops", [])
        fs = gc.get("feature_strokes", [])
        out["check_exact_total"] = len(ex)
        out["check_exact_kept"] = sum(1 for x in ex if not x.get("released"))
        out["check_exact_released"] = sum(1 for x in ex if x.get("released"))
        out["check_exact_exists_kept"] = sum(1 for x in ex if (not x.get("released")) and x.get("exists"))
        out["check_exact_exists_all"] = sum(1 for x in ex if x.get("exists"))
        out["check_exact_all_exist_gate"] = gc.get("exact_loops_all_exist")
        out["check_exact_loops"] = ex
        out["check_feature_total"] = len(fs)
        out["check_feature_exists"] = sum(1 for x in fs if x.get("exists"))
        out["check_flow_mean_deg"] = gc.get("flow_mean_deg")
        out["check_flow_p95_deg"] = gc.get("flow_p95_deg")
        out["check_soft_loops_mean_deg"] = (
            round(float(np.mean([x["mean_deg"] for x in gc.get("soft_loops", []) if x.get("samples", 0) > 0])), 2)
            if any(x.get("samples", 0) > 0 for x in gc.get("soft_loops", [])) else None
        )
        out["check_mirror"] = gc.get("mirror")
        out["check_poles_matched"] = sum(1 for x in gc.get("poles", []) if x.get("matched"))
        out["check_poles_total"] = len(gc.get("poles", []))
    return out
