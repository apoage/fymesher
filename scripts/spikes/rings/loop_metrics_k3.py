"""Topological & geometric quality metrics for FYM-K3, faithful to FYM-K2's `guides_metrics.py` pure loop detector.

Computes:
  - Pure closed valence-4 edge loops (Blender Alt+Click loop tracing) and landmark `r0` ring hits (`<= 0.025 * diag`).
  - Irregular vertex count, share, valence histogram, and spatial breakdown (landmark core / landmark rim / saddle / elsewhere).
  - Edge-length uniformity (CV = std / mean, p95 / p05 ratio).
  - Bilateral symmetry error (median / p95 / max in bbox-diag units) across K1's detected symmetry plane.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from quad_metrics import analyze_poly_mesh


def _build_poly_graph(
    V: np.ndarray,
    faces: list[list[int]],
) -> tuple[list[list[int]], dict[tuple[int, int], list[int]], np.ndarray]:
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
        e_arr = np.array(list(edge_faces.keys()), dtype=np.int64)
        elens = np.linalg.norm(V[e_arr[:, 0]] - V[e_arr[:, 1]], axis=1)
    else:
        elens = np.array([], dtype=np.float64)
    return adj, edge_faces, elens


def _polyline_closest_dists(pts_loop: np.ndarray, query_pts: np.ndarray) -> np.ndarray:
    """Exact point-to-closed-polyline distance for each query point (faithful to K2 `guides_metrics.py`)."""
    m = len(pts_loop)
    if m < 3 or len(query_pts) == 0:
        return np.full(len(query_pts), 1e9, dtype=np.float64)
    a = pts_loop
    b = np.roll(pts_loop, -1, axis=0)
    ab = b - a
    sub_pts = []
    for i in range(m):
        for s in (0.0, 0.25, 0.5, 0.75):
            sub_pts.append(a[i] + s * ab[i])
    tree = cKDTree(np.asarray(sub_pts, dtype=np.float64))
    _, idx = tree.query(query_pts, k=1)
    seg_i = idx // 4
    p_a = a[seg_i]
    v_ab = ab[seg_i]
    l2 = np.maximum(np.sum(v_ab * v_ab, axis=1), 1e-24)
    frac = np.clip(np.sum((query_pts - p_a) * v_ab, axis=1) / l2, 0.0, 1.0)
    proj = p_a + frac[:, None] * v_ab
    return np.linalg.norm(query_pts - proj, axis=1)


def trace_pure_closed_quad_loops(
    V: np.ndarray,
    faces: list[list[int]],
    adj: list[list[int]],
    edge_faces: dict[tuple[int, int], list[int]],
) -> list[list[int]]:
    """Trace every pure straight-through closed valence-4 edge loop (exact K2 `guides_metrics.py` algorithm).

    At each interior valence-4 vertex v entering from u, continues along the unique edge (v, w)
    sharing zero incident faces with (u, v). Stops at triangles, boundaries, or valence != 4 poles.
    """
    def _next_straight(u: int, v: int) -> int | None:
        if len(adj[v]) != 4:
            return None
        k_in = (u, v) if u < v else (v, u)
        f_in = set(edge_faces.get(k_in, []))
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
                # Stopping on an already-visited edge is safe and keeps the walk inside its own component:
                # straight-through valence-4 continuation is a 1-to-1 map on interior quad edges, so directed
                # components are strictly disjoint cycles and open paths.
                if nd in seen_local or nd in visited_dir:
                    break
                seen_local.add(nd)
                path.append(nxt)
                cur = nd
            # Every edge walked (open or closed) belongs to this one component and must never be walked again.
            # Marking only closed loops made every directed edge of an open quad spiral re-walk the whole path:
            # O(E^2) (25.6k edges: 145 s; a real 17.4k-edge quad mesh: 15.7 s).
            for u, v in seen_local:
                visited_dir.add((u, v))
                visited_dir.add((v, u))
            if closed:
                lv = path[:-1]
                if len(lv) >= 3:
                    closed_loops.append(lv)
    return closed_loops


def measure_k3_topology_and_loops(
    V_world: np.ndarray,
    faces: list[list[int]],
    *,
    center: np.ndarray,
    diag: float,
    sym: dict[str, Any],
    landmarks_dict: list[dict[str, Any]],
    local_rings_norm: dict[str, list[np.ndarray]],
    saddles_world: list[list[float]] | None = None,
) -> dict[str, Any]:
    """Compute all K3 topology, loop survival, pole placement, edge CV, and symmetry metrics."""
    qm = analyze_poly_mesh(V_world, faces)
    adj, edge_faces, elens = _build_poly_graph(V_world, faces)

    # 1. Edge-length uniformity
    if len(elens) > 0:
        em = float(np.mean(elens))
        es = float(np.std(elens))
        edge_cv = es / max(em, 1e-12)
        p05 = float(np.percentile(elens, 5.0))
        p95 = float(np.percentile(elens, 95.0))
        edge_p95_p05 = p95 / max(p05, 1e-12)
    else:
        em, edge_cv, edge_p95_p05 = 0.0, 0.0, 0.0

    # 2. Pure closed valence-4 Alt+Click loops matching K1's `r0` landmark rings
    pure_loops = trace_pure_closed_quad_loops(V_world, faces, adj, edge_faces)
    pure_loop_pts = [V_world[lv] for lv in pure_loops]

    r0_dists: list[float] = []
    r0_ids_checked: list[str] = []
    for lm in landmarks_dict:
        lid = lm["id"]
        loops_n = local_rings_norm.get(lid, [])
        if not loops_n:
            continue
        r0_ids_checked.append(lid)
        r0_w = np.asarray(loops_n[0], dtype=np.float64) * diag + center[None, :]
        if not pure_loop_pts:
            r0_dists.append(1.0)
            continue
        best_d = float("inf")
        for lpts in pure_loop_pts:
            d1 = _polyline_closest_dists(r0_w, lpts)
            d2 = _polyline_closest_dists(lpts, r0_w)
            md = 0.5 * (float(np.mean(d1)) + float(np.mean(d2))) / max(diag, 1e-12)
            if md < best_d:
                best_d = md
        r0_dists.append(best_d if math.isfinite(best_d) else 1.0)

    # Also check how many landmarks have a pure loop encircling them within 0.035*diag (when r0 ring shifted slightly)
    pure_summary = {
        "total_pure_closed_loops": len(pure_loops),
        "r0_count": len(r0_ids_checked),
        "r0_hits_025": sum(1 for d in r0_dists if d <= 0.025),
        "r0_hits_015": sum(1 for d in r0_dists if d <= 0.015),
        "r0_mean_dist_norm": round(float(np.mean(r0_dists)), 5) if r0_dists else None,
    }

    # 3. Irregular-vertex placement (on landmark rim / in core / at saddle / elsewhere)
    pole_pos = np.asarray(qm["pole_positions"], dtype=np.float64) if qm["pole_positions"] else np.zeros((0, 3))
    pole_val = np.asarray(qm["pole_valences"], dtype=np.int64) if qm["pole_valences"] else np.zeros((0,), dtype=np.int64)
    in_core = 0
    on_rim = 0
    at_saddle = 0
    elsewhere = 0
    if len(pole_pos) > 0 and landmarks_dict:
        lm_c = np.asarray([lm["pos_world"] for lm in landmarks_dict], dtype=np.float64)
        lm_r = np.asarray([max(0.02, float(lm["radius_norm"])) * diag for lm in landmarks_dict], dtype=np.float64)
        sad_tree = cKDTree(np.asarray(saddles_world, dtype=np.float64)) if saddles_world else None
        for p in pole_pos:
            ds = np.linalg.norm(lm_c - p[None, :], axis=1)
            j = int(np.argmin(ds))
            rel_r = float(ds[j]) / lm_r[j]
            is_sad = False
            if sad_tree is not None:
                dsad, _ = sad_tree.query(p, k=1)
                if float(dsad) <= 0.065 * diag:
                    is_sad = True
            if rel_r <= 0.85:
                in_core += 1
            elif rel_r <= 1.85:
                on_rim += 1
            elif is_sad:
                at_saddle += 1
            else:
                elsewhere += 1

    # 4. Bilateral symmetry error across K1 detected plane
    V_norm = (V_world - center[None, :]) / max(diag, 1e-12)
    n_sym = np.asarray(sym["normal"], dtype=np.float64)
    n_sym /= max(float(np.linalg.norm(n_sym)), 1e-12)
    d_sym = float(sym["offset"])
    sym_med = sym_p95 = sym_max = 0.0
    if len(V_norm) > 0:
        sgn = V_norm @ n_sym - d_sym
        V_ref = V_norm - 2.0 * sgn[:, None] * n_sym[None, :]
        dv, _ = cKDTree(V_norm).query(V_ref, k=1)
        sym_med = float(np.median(dv))
        sym_p95 = float(np.percentile(dv, 95.0))
        sym_max = float(np.max(dv))

    n_quads = max(qm["quads"], 1)
    sj_neg_share = qm["sj_neg_count"] / n_quads

    return {
        "vertices": qm["vertices"],
        "quads": qm["quads"],
        "tris": qm["tris"],
        "quad_share": qm["quad_share"],
        "sj_mean": qm["sj_mean"],
        "sj_p05": qm["sj_p05"],
        "sj_min": qm["sj_min"],
        "sj_neg_count": qm["sj_neg_count"],
        "sj_neg_share": round(sj_neg_share, 5),
        "irregular_interior": qm["irregular_interior"],
        "irregular_share": qm["irregular_share"],
        "valence_hist": qm["valence_hist"],
        "boundary_edges": qm["boundary_edges"],
        "nonmanifold_edges": qm["nonmanifold_edges"],
        "pole_placement": {
            "in_core": in_core,
            "on_rim": on_rim,
            "at_saddle": at_saddle,
            "elsewhere": elsewhere,
            "val_3": int(np.sum(pole_val == 3)) if len(pole_val) else 0,
            "val_5": int(np.sum(pole_val == 5)) if len(pole_val) else 0,
            "val_6plus": int(np.sum(pole_val >= 6)) if len(pole_val) else 0,
        },
        "pure_quad_loops": pure_summary,
        "edge_len_mean_norm": round(em / max(diag, 1e-12), 6),
        "edge_len_cv": round(edge_cv, 4),
        "edge_p95_p05": round(edge_p95_p05, 3),
        "sym_med_norm": round(sym_med, 6),
        "sym_p95_norm": round(sym_p95, 6),
        "sym_max_norm": round(sym_max, 6),
    }
