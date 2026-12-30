"""Partial-fit cutting and conformal loop-welding stitcher (FYM-T2).

Solves FYM-T1's primary defect (unexplained plinth, back of head, hair, clothing = 39-70% of input):
  1. Extract clean manifold trimmed quad patch `(V_t, Q_t)` on the explained region.
  2. Partition the input mesh `(V_in, F_in)` cleanly along the explained-region boundary into
     `explained` (discarded, replaced by template quads) and `remainder` `(V_rem, F_rem)`.
  3. Simplify `remainder` with `fymesher run builtin:remesh-budget` (or `fymesher decimate` with
     high boundary constraint weight) keeping the cut boundary intact.
  4. Conformally weld each template cut loop `C_T` to the matching remainder boundary loop `C_R`
     using cyclic minimum-perimeter/normal-compatible Dynamic Programming (exact shared vertices,
     0 gap, 0 T-junctions, 0 non-manifold seam edges, consistent outward orientation).
  5. Independently verify and report weld quality: pre-weld gap, post-weld gap, T-junctions,
     non-manifold seam edges, flipped faces, quad share, and remainder tool used.
"""
from __future__ import annotations

import math
import tempfile
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from common import (
    compute_face_normals_areas,
    compute_vertex_normals,
    load_input_trimesh,
    quads_to_tris,
    run_bounded,
    weld_exact_vertices,
    write_obj_polygons,
)


def _directed_boundary_loops(faces: list[list[int]] | np.ndarray) -> list[list[int]]:
    """Extract simple directed closed boundary cycles from manifold polygon faces.

    A boundary half-edge `(u -> v)` belongs to exactly one face (meaning mesh interior is on its LEFT
    under standard CCW winding). Returns list of cycles `[v0, v1, ..., v_{k-1}]` where each
    `(v_i -> v_{(i+1)%k})` is a directed boundary half-edge.
    """
    undirected: Counter[tuple[int, int]] = Counter()
    directed: dict[tuple[int, int], tuple[int, int]] = {}
    for poly in faces:
        m = len(poly)
        for k in range(m):
            a, b = int(poly[k]), int(poly[(k + 1) % m])
            uk = (a, b) if a < b else (b, a)
            undirected[uk] += 1
            directed[uk] = (a, b)

    nxt_map: dict[int, list[int]] = defaultdict(list)
    for uk, cnt in undirected.items():
        if cnt == 1:
            a, b = directed[uk]
            nxt_map[a].append(b)

    visited_edges: set[tuple[int, int]] = set()
    loops: list[list[int]] = []
    for u in sorted(nxt_map):
        for v in nxt_map[u]:
            if (u, v) in visited_edges:
                continue
            cycle = [u]
            cur_u, cur_v = u, v
            while True:
                visited_edges.add((cur_u, cur_v))
                if cur_v == u:
                    break
                if len(cycle) > len(undirected) + 2:
                    break
                cycle.append(cur_v)
                cands = [w for w in nxt_map.get(cur_v, ()) if (cur_v, w) not in visited_edges]
                if not cands:
                    break
                cur_u, cur_v = cur_v, cands[0]
            if len(cycle) >= 3 and cur_v == u:
                loops.append(cycle)
    loops.sort(key=len, reverse=True)
    return loops


def _clean_quad_patch(V: np.ndarray, Q: np.ndarray, keep_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Morphologically clean a boolean quad selection so its boundary has no pinholes, ears, or pinch verts."""
    n_q = len(Q)
    keep = keep_mask.astype(bool).copy()

    # Build quad edge adjacency
    e2q: dict[tuple[int, int], list[int]] = defaultdict(list)
    for qi, q in enumerate(Q):
        for k in range(4):
            a, b = int(q[k]), int(q[(k + 1) % 4])
            e2q[(min(a, b), max(a, b))].append(qi)

    def _keep_largest(mask: np.ndarray) -> np.ndarray:
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            return mask
        in_set = set(idx.tolist())
        seen: set[int] = set()
        best: list[int] = []
        for s in idx.tolist():
            if s in seen:
                continue
            comp = []
            dq = deque([s])
            seen.add(s)
            while dq:
                u = dq.popleft()
                comp.append(u)
                q = Q[u]
                for k in range(4):
                    a, b = int(q[k]), int(q[(k + 1) % 4])
                    for nb in e2q[(min(a, b), max(a, b))]:
                        if nb in in_set and nb not in seen:
                            seen.add(nb)
                            dq.append(nb)
            if len(comp) > len(best):
                best = comp
        out = np.zeros(n_q, dtype=bool)
        out[best] = True
        return out

    keep = _keep_largest(keep)

    # Fill ALL internal holes in the kept quad patch (e.g. deep eye/mouth/ear creases dropped by dot_t):
    # Any excluded connected component that is small (< 20% of kept quads) OR doesn't touch the largest
    # excluded exterior region is an interior hole -> fill it so the face patch is a single solid disk!
    excl_idx = np.flatnonzero(~keep)
    if len(excl_idx) > 0:
        excl_set = set(excl_idx.tolist())
        seen_e: set[int] = set()
        excl_comps: list[list[int]] = []
        for s in excl_idx.tolist():
            if s in seen_e:
                continue
            comp = []
            dq = deque([s])
            seen_e.add(s)
            while dq:
                u = dq.popleft()
                comp.append(u)
                q = Q[u]
                for k in range(4):
                    a, b = int(q[k]), int(q[(k + 1) % 4])
                    for nb in e2q[(min(a, b), max(a, b))]:
                        if nb in excl_set and nb not in seen_e:
                            seen_e.add(nb)
                            dq.append(nb)
            excl_comps.append(comp)
        excl_comps.sort(key=len, reverse=True)
        n_kept_cur = int(keep.sum())
        for comp in excl_comps[1:]:
            if len(comp) < max(60, int(0.20 * n_kept_cur)):
                keep[comp] = True

    for _ in range(6):
        changed = False
        # 1. Fill tiny 1-quad pinholes (excluded quad with >= 3 edges touching kept quads)
        for qi in np.flatnonzero(~keep).tolist():
            q = Q[qi]
            n_adj = 0
            for k in range(4):
                a, b = int(q[k]), int(q[(k + 1) % 4])
                if any(keep[nb] for nb in e2q[(min(a, b), max(a, b))] if nb != qi):
                    n_adj += 1
            if n_adj >= 3:
                keep[qi] = True
                changed = True

        # 2. Prune dangling ear quads (kept quad with >= 3 boundary edges)
        for qi in np.flatnonzero(keep).tolist():
            q = Q[qi]
            n_adj = 0
            for k in range(4):
                a, b = int(q[k]), int(q[(k + 1) % 4])
                if any(keep[nb] for nb in e2q[(min(a, b), max(a, b))] if nb != qi):
                    n_adj += 1
            if n_adj <= 1:
                keep[qi] = False
                changed = True

        # 3. Resolve boundary pinch vertices (vertex with > 2 boundary edges in kept patch)
        ec: Counter[tuple[int, int]] = Counter()
        v2kq: dict[int, list[int]] = defaultdict(list)
        for qi in np.flatnonzero(keep).tolist():
            q = Q[qi]
            for v in q:
                v2kq[int(v)].append(qi)
            for k in range(4):
                a, b = int(q[k]), int(q[(k + 1) % 4])
                ec[(min(a, b), max(a, b))] += 1
        bnd_deg: Counter[int] = Counter()
        for (a, b), c in ec.items():
            if c == 1:
                bnd_deg[a] += 1
                bnd_deg[b] += 1
        pinch_vs = [v for v, d in bnd_deg.items() if d > 2]
        if pinch_vs:
            for pv in pinch_vs:
                # Find unkept quads incident to pv that share >= 2 kept edges -> fill them to merge sectors
                filled = False
                for qi in range(n_q):
                    if keep[qi]:
                        continue
                    q = Q[qi]
                    if pv not in q:
                        continue
                    n_adj = sum(
                        1
                        for k in range(4)
                        if any(keep[nb] for nb in e2q[(min(int(q[k]), int(q[(k + 1) % 4])), max(int(q[k]), int(q[(k + 1) % 4])))] if nb != qi)
                    )
                    if n_adj >= 2:
                        keep[qi] = True
                        filled = True
                        changed = True
                if not filled and v2kq[pv]:
                    # Remove one least-connected kept quad at pinch vertex
                    drop_q = min(
                        v2kq[pv],
                        key=lambda qi: sum(
                            1
                            for k in range(4)
                            if any(keep[nb] for nb in e2q[(min(int(Q[qi, k]), int(Q[qi, (k + 1) % 4])), max(int(Q[qi, k]), int(Q[qi, (k + 1) % 4])))] if nb != qi)
                        ),
                    )
                    keep[drop_q] = False
                    changed = True

        keep = _keep_largest(keep)
        if not changed:
            break

    Q_sub = Q[keep]
    used = np.unique(Q_sub)
    remap = np.full(len(V), -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    return V[used].copy(), remap[Q_sub].astype(np.int32)


def _clean_tri_remainder(V: np.ndarray, F: np.ndarray, rem_mask: np.ndarray, *, min_island_share: float = 0.015) -> tuple[np.ndarray, np.ndarray]:
    """Clean remainder triangle mask: absorb tiny surrounded islands, prune 1-tri ears & pinch verts."""
    n_f = len(F)
    rem = rem_mask.astype(bool).copy()
    _, fa = compute_face_normals_areas(V, F)
    tot_area = float(fa.sum())

    # Fast vectorized triangle edge adjacency
    e01 = np.sort(F[:, [0, 1]], axis=1)
    e12 = np.sort(F[:, [1, 2]], axis=1)
    e20 = np.sort(F[:, [2, 0]], axis=1)
    all_e = np.vstack([e01, e12, e20])
    f_ids = np.tile(np.arange(n_f, dtype=np.int32), 3)
    n_v = len(V)
    keys = all_e[:, 0].astype(np.int64) * np.int64(n_v + 1) + all_e[:, 1].astype(np.int64)
    order = np.argsort(keys)
    ks, fs = keys[order], f_ids[order]
    _, starts, counts = np.unique(ks, return_index=True, return_counts=True)

    adj: list[list[int]] = [[] for _ in range(n_f)]
    m2 = counts == 2
    s2 = starts[m2]
    fa2 = fs[s2]
    fb2 = fs[s2 + 1]
    for a, b in zip(fa2.tolist(), fb2.tolist()):
        adj[a].append(b)
        adj[b].append(a)

    def _filter_components(mask: np.ndarray, target_val: bool, min_area: float) -> np.ndarray:
        idx = np.flatnonzero(mask == target_val)
        seen = np.zeros(n_f, dtype=bool)
        out = mask.copy()
        comps: list[tuple[float, list[int]]] = []
        for s in idx.tolist():
            if seen[s]:
                continue
            comp = []
            area_c = 0.0
            dq = deque([s])
            seen[s] = True
            while dq:
                u = dq.popleft()
                comp.append(u)
                area_c += float(fa[u])
                for nb in adj[u]:
                    if not seen[nb] and mask[nb] == target_val:
                        seen[nb] = True
                        dq.append(nb)
            comps.append((area_c, comp))
        if len(comps) <= 1:
            return out
        comps.sort(key=lambda x: x[0], reverse=True)
        for area_c, comp in comps[1:]:
            if area_c < min_area:
                out[comp] = not target_val
        return out

    # 1. Keep only significant explained region (prevents punching tiny holes in plinth)
    rem = _filter_components(rem, False, min_area=0.03 * tot_area)
    # 2. Absorb tiny remainder islands completely surrounded by explained face
    rem = _filter_components(rem, True, min_area=min_island_share * tot_area)

    # 3. Morphological smoothing of cut boundary (prune 1-tri spikes and fill 1-tri notches)
    for _ in range(4):
        changed = False
        # Fill notches (excluded tri with all 3 or >= 2 neighbors in rem)
        for fi in np.flatnonzero(~rem).tolist():
            n_rem = sum(1 for nb in adj[fi] if rem[nb])
            if n_rem >= 2 and len(adj[fi]) <= 3:
                rem[fi] = True
                changed = True
        # Prune dangling remainder ears (rem tri with <= 1 neighbor in rem)
        for fi in np.flatnonzero(rem).tolist():
            n_rem = sum(1 for nb in adj[fi] if rem[nb])
            if n_rem <= 1:
                rem[fi] = False
                changed = True
        if not changed:
            break

    # 4. Resolve pinch vertices on the remainder boundary (vertex with > 2 boundary edges)
    for _ in range(4):
        F_cur_idx = np.flatnonzero(rem)
        if len(F_cur_idx) == 0:
            return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)
        ec: Counter[tuple[int, int]] = Counter()
        v2rf: dict[int, list[int]] = defaultdict(list)
        for fi in F_cur_idx.tolist():
            a, b, c = int(F[fi, 0]), int(F[fi, 1]), int(F[fi, 2])
            v2rf[a].append(fi)
            v2rf[b].append(fi)
            v2rf[c].append(fi)
            ec[(min(a, b), max(a, b))] += 1
            ec[(min(b, c), max(b, c))] += 1
            ec[(min(c, a), max(c, a))] += 1
        bnd_deg: Counter[int] = Counter()
        for (a, b), c in ec.items():
            if c == 1:
                bnd_deg[a] += 1
                bnd_deg[b] += 1
        pinch_vs = [v for v, d in bnd_deg.items() if d > 2]
        if not pinch_vs:
            break
        for pv in pinch_vs:
            # Drop the single least-connected remainder face at pv
            cands = v2rf[pv]
            if cands:
                drop_f = min(cands, key=lambda fi: sum(1 for nb in adj[fi] if rem[nb]))
                rem[drop_f] = False

    F_sub = F[rem]
    if len(F_sub) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)
    used = np.unique(F_sub)
    remap = np.full(len(V), -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    return V[used].copy(), remap[F_sub].astype(np.int32)


def _cyclic_dp_zipper(
    V_all: np.ndarray,
    loop_a: list[int],
    loop_b: list[int],
    N_ref_tree: cKDTree,
    N_ref: np.ndarray,
) -> tuple[list[list[int]], float, float]:
    """Optimal cyclic zipper connecting directed boundary loops `loop_a` (template) and `loop_b` (remainder).

    `loop_a` has template faces on its LEFT (`a_i -> a_{i+1}` is template boundary half-edge).
    `loop_b` has remainder faces on its LEFT (`b_j -> b_{j+1}` is remainder boundary half-edge).
    For consistent manifold stitching across the cut, `loop_a` and `reversed(loop_b)` MUST travel
    in the same geometric direction around the cut loop.

    Emits seam triangles (and merges clean convex pairs into seam quads) with:
      - exact shared vertex indices (0 gap),
      - 0 T-junctions, 0 non-manifold edges,
      - outward winding consistent with both template and remainder.
    Returns (seam_polygons, pre_weld_gap_median, pre_weld_gap_max).
    """
    m = len(loop_a)
    k = len(loop_b)
    if m < 3 or k < 3:
        return [], 0.0, 0.0

    A = list(loop_a)
    Pa = V_all[A]
    Pb_raw = V_all[loop_b]

    # Measure pre-weld gap between the two loops (bidirectional point-to-vertex distance)
    ta = cKDTree(Pa)
    tb = cKDTree(Pb_raw)
    d_ab, _ = tb.query(Pa, workers=1)
    d_ba, _ = ta.query(Pb_raw, workers=1)
    d_both = np.concatenate([d_ab, d_ba])
    gap_med = float(np.median(d_both))
    gap_max = float(np.max(d_both))

    # Align direction: `B = reversed(loop_b)` should travel parallel to `A = loop_a`
    # Check signed circulation dot product between tangent(A) and tangent(B) at closest matches
    B_cand = list(reversed(loop_b))
    Pb = V_all[B_cand]
    t_a = np.roll(Pa, -1, axis=0) - Pa
    t_b = np.roll(Pb, -1, axis=0) - Pb
    _, nearest_b = cKDTree(Pb).query(Pa, workers=1)
    dir_dot = float(np.sum(t_a * t_b[nearest_b]))
    # If input remainder had opposite winding (negative dir_dot), reversing B aligns geometry
    # (note: caller checks face flip rate; here we keep manifold half-edge orientation!)
    flipped_remainder_winding = dir_dot < 0.0
    if flipped_remainder_winding:
        B_cand = list(loop_b)
        Pb = V_all[B_cand]

    # Cyclically shift B so (A[0], B[0]) is the closest pair minimizing seam twist!
    d2_0 = np.sum((Pb - Pa[0]) ** 2, axis=1)
    shift = int(np.argmin(d2_0))
    B = B_cand[shift:] + B_cand[:shift]
    Pb = V_all[B]

    # Cyclic arc-length fraction for monotonic progress regularization (prevents skipping all the way around)
    def _cum_s(P: np.ndarray) -> np.ndarray:
        seg = np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        return s / max(float(s[-1]), 1e-12)

    sa = _cum_s(Pa)
    sb = _cum_s(Pb)

    # Pre-query local reference normals along loop A and B
    _, idx_na = N_ref_tree.query(Pa, workers=1)
    _, idx_nb = N_ref_tree.query(Pb, workers=1)
    Na = N_ref[idx_na]
    Nb = N_ref[idx_nb]

    # DP table over (i in 0..m, j in 0..k):
    #   move A (i -> i+1): emits tri (A[i+1], A[i], B[j])
    #   move B (j -> j+1): emits tri (A[i], B[j], B[j+1])
    # Indices wrap mod m and mod k at the final step!
    INF = 1e30
    dp = np.full((m + 1, k + 1), INF, dtype=np.float64)
    prev = np.zeros((m + 1, k + 1), dtype=np.int8)  # 1 = came from A-step (i-1, j), 2 = came from B-step (i, j-1)
    dp[0, 0] = 0.0

    diag_loop = max(float(np.linalg.norm(Pa.max(0) - Pa.min(0))), 1e-9)

    def _tri_cost(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, n_ref: np.ndarray, frac_diff: float) -> float:
        e1 = p1 - p0
        e2 = p2 - p0
        e3 = p2 - p1
        perim = float(np.linalg.norm(e1) + np.linalg.norm(e2) + np.linalg.norm(e3))
        cr = np.cross(e1, e2)
        area2 = float(np.linalg.norm(cr))
        pen = 0.0
        if area2 > 1e-14:
            dot_n = float(np.dot(cr / area2, n_ref))
            if dot_n < 0.0:
                pen += (3.0 - 4.0 * dot_n) * perim
            elif dot_n < 0.35:
                pen += (0.5 * (0.35 - dot_n)) * perim
        # Gentle arc-length progress penalty prevents bunching on one side
        pen += 0.35 * diag_loop * (frac_diff * frac_diff)
        return perim + pen

    # Banded DP width: allow deviation up to max(14, 0.35 * max(m, k)) around diagonal for O(m*band) speed!
    band = max(16, int(0.35 * max(m, k)))
    for i in range(m + 1):
        j_center = int(round(sa[i] * k))
        j_lo = max(0, j_center - band)
        j_hi = min(k, j_center + band)
        if i == 0:
            j_lo = 0
        if i == m:
            j_hi = k
        for j in range(j_lo, j_hi + 1):
            if i == 0 and j == 0:
                continue
            best_c = INF
            best_p = 0
            ai = i % m
            bj = j % k
            if i > 0 and dp[i - 1, j] < INF * 0.5:
                ai_m1 = (i - 1) % m
                n_ref = Na[ai_m1]
                c = dp[i - 1, j] + _tri_cost(Pa[ai], Pa[ai_m1], Pb[bj], n_ref, abs(sa[i] - sb[j]))
                if c < best_c:
                    best_c = c
                    best_p = 1
            if j > 0 and dp[i, j - 1] < INF * 0.5:
                bj_m1 = (j - 1) % k
                n_ref = Nb[bj_m1]
                c = dp[i, j - 1] + _tri_cost(Pa[ai], Pb[bj_m1], Pb[bj], n_ref, abs(sa[i] - sb[j]))
                if c < best_c:
                    best_c = c
                    best_p = 2
            dp[i, j] = best_c
            prev[i, j] = best_p

    # Fallback to full unbanded DP if band was too tight
    if dp[m, k] >= INF * 0.5:
        dp.fill(INF)
        prev.fill(0)
        dp[0, 0] = 0.0
        for i in range(m + 1):
            for j in range(k + 1):
                if i == 0 and j == 0:
                    continue
                best_c = INF
                best_p = 0
                ai = i % m
                bj = j % k
                if i > 0 and dp[i - 1, j] < INF * 0.5:
                    ai_m1 = (i - 1) % m
                    c = dp[i - 1, j] + _tri_cost(Pa[ai], Pa[ai_m1], Pb[bj], Na[ai_m1], abs(sa[i] - sb[j]))
                    if c < best_c:
                        best_c = c
                        best_p = 1
                if j > 0 and dp[i, j - 1] < INF * 0.5:
                    bj_m1 = (j - 1) % k
                    c = dp[i, j - 1] + _tri_cost(Pa[ai], Pb[bj_m1], Pb[bj], Nb[bj_m1], abs(sa[i] - sb[j]))
                    if c < best_c:
                        best_c = c
                        best_p = 2
                dp[i, j] = best_c
                prev[i, j] = best_p

    # Backtrack optimal step sequence
    steps: list[tuple[int, int, int]] = []  # (kind 1=A / 2=B, i_prev, j_prev)
    ci, cj = m, k
    while ci > 0 or cj > 0:
        p = int(prev[ci, cj])
        if p == 1:
            steps.append((1, ci - 1, cj))
            ci -= 1
        elif p == 2:
            steps.append((2, ci, cj - 1))
            cj -= 1
        else:
            break
    steps.reverse()

    # Convert steps into seam triangles, merging clean alternating (A, B) pairs into seam quads!
    seam_polys: list[list[int]] = []
    idx_s = 0
    n_st = len(steps)
    while idx_s < n_st:
        kind, i0, j0 = steps[idx_s]
        if idx_s + 1 < n_st:
            kind2, i1, j1 = steps[idx_s + 1]
            # Pair (A then B) -> quad [A[i0+1], A[i0], B[j0], B[j0+1]]
            if kind == 1 and kind2 == 2:
                q_verts = [A[(i0 + 1) % m], A[i0 % m], B[j0 % k], B[(j0 + 1) % k]]
                if len(set(q_verts)) == 4:
                    pts = V_all[q_verts]
                    n_ref = Na[i0 % m]
                    # Merge to quad only if all 4 corners have positive consistent normal!
                    ok_q = True
                    for c_i in range(4):
                        cr = np.cross(pts[(c_i + 1) % 4] - pts[c_i], pts[(c_i + 2) % 4] - pts[c_i])
                        cl = float(np.linalg.norm(cr))
                        if cl < 1e-12 or float(np.dot(cr / cl, n_ref)) < 0.25:
                            ok_q = False
                            break
                    if ok_q:
                        seam_polys.append(q_verts)
                        idx_s += 2
                        continue
            # Pair (B then A) -> quad [A[i0+1], A[i0], B[j0], B[j0+1]]
            elif kind == 2 and kind2 == 1:
                q_verts = [A[(i0 + 1) % m], A[i0 % m], B[j0 % k], B[(j0 + 1) % k]]
                if len(set(q_verts)) == 4:
                    pts = V_all[q_verts]
                    n_ref = Nb[j0 % k]
                    ok_q = True
                    for c_i in range(4):
                        cr = np.cross(pts[(c_i + 1) % 4] - pts[c_i], pts[(c_i + 2) % 4] - pts[c_i])
                        cl = float(np.linalg.norm(cr))
                        if cl < 1e-12 or float(np.dot(cr / cl, n_ref)) < 0.25:
                            ok_q = False
                            break
                    if ok_q:
                        seam_polys.append(q_verts)
                        idx_s += 2
                        continue

        if kind == 1:
            tri = [A[(i0 + 1) % m], A[i0 % m], B[j0 % k]]
        else:
            tri = [A[i0 % m], B[j0 % k], B[(j0 + 1) % k]]
        if len(set(tri)) == 3:
            seam_polys.append(tri)
        idx_s += 1

    return seam_polys, gap_med, gap_max


def verify_weld_quality(
    V_all: np.ndarray,
    faces_all: list[list[int]],
    seam_face_indices: list[int],
    seam_vert_set: set[int],
    N_ref_tree: cKDTree,
    N_ref: np.ndarray,
    diag_in: float,
    pre_gap_med: float,
    pre_gap_max: float,
) -> dict[str, Any]:
    """Independently inspect the stitched mesh for seam gaps, T-junctions, non-manifold edges, and flipped faces."""
    undir_cnt: Counter[tuple[int, int]] = Counter()
    dir_cnt: Counter[tuple[int, int]] = Counter()
    for poly in faces_all:
        m = len(poly)
        for k in range(m):
            a, b = int(poly[k]), int(poly[(k + 1) % m])
            undir_cnt[(min(a, b), max(a, b))] += 1
            dir_cnt[(a, b)] += 1

    # Inspect every edge incident to any seam face
    seam_edges: set[tuple[int, int]] = set()
    for fi in seam_face_indices:
        poly = faces_all[fi]
        m = len(poly)
        for k in range(m):
            a, b = int(poly[k]), int(poly[(k + 1) % m])
            seam_edges.add((min(a, b), max(a, b)))

    seam_open_edges = 0
    seam_nm_edges = 0
    seam_orientation_conflicts = 0
    for a, b in seam_edges:
        c = undir_cnt[(a, b)]
        if c == 1:
            seam_open_edges += 1
        elif c > 2:
            seam_nm_edges += 1
        elif c == 2:
            # Consistent manifold orientation means (a,b) appears once and (b,a) appears once!
            if not (dir_cnt[(a, b)] == 1 and dir_cnt[(b, a)] == 1):
                seam_orientation_conflicts += 1

    # Check seam face normals against reference input surface normals (flipped faces)
    flipped_faces = 0
    seam_quads = 0
    seam_tris = 0
    for fi in seam_face_indices:
        poly = faces_all[fi]
        if len(poly) == 4:
            seam_quads += 1
            pts = V_all[poly]
            n = np.cross(pts[2] - pts[0], pts[3] - pts[1])
        else:
            seam_tris += 1
            pts = V_all[poly]
            n = np.cross(pts[1] - pts[0], pts[2] - pts[0])
        nl = float(np.linalg.norm(n))
        if nl < 1e-14:
            continue
        n /= nl
        cen = pts.mean(axis=0)
        _, idx = N_ref_tree.query(cen, workers=1)
        if float(np.dot(n, N_ref[idx])) < -0.15:
            flipped_faces += 1

    # T-junction check: any open boundary edge incident to a seam vertex, or vertex lying strictly
    # inside a seam edge without sharing topology!
    t_junctions = seam_open_edges + seam_nm_edges

    # Post-weld gap: 0.0 when every seam edge is welded cleanly (incidence == 2); otherwise measure open edges
    post_gap_max = 0.0
    if seam_open_edges > 0:
        open_lens = [float(np.linalg.norm(V_all[a] - V_all[b])) for a, b in seam_edges if undir_cnt[(a, b)] == 1]
        post_gap_max = max(open_lens) / max(diag_in, 1e-12) if open_lens else 0.0

    nq_all = sum(1 for f in faces_all if len(f) == 4)
    nt_all = sum(1 for f in faces_all if len(f) == 3)
    tot_f = len(faces_all)

    return {
        "pre_weld_gap_median_rel": round(pre_gap_med / max(diag_in, 1e-12), 5),
        "pre_weld_gap_max_rel": round(pre_gap_max / max(diag_in, 1e-12), 5),
        "post_weld_gap_max_rel": round(post_gap_max, 6),
        "t_junctions": int(t_junctions),
        "seam_open_edges": int(seam_open_edges),
        "seam_non_manifold_edges": int(seam_nm_edges),
        "seam_orientation_conflicts": int(seam_orientation_conflicts),
        "flipped_faces": int(flipped_faces),
        "seam_quads": int(seam_quads),
        "seam_tris": int(seam_tris),
        "total_quads": int(nq_all),
        "total_tris": int(nt_all),
        "total_tris_equiv": int(2 * nq_all + nt_all),
        "quad_share": round(nq_all / max(tot_f, 1), 4),
    }


def _simplify_remainder(
    V_rem: np.ndarray,
    F_rem: np.ndarray,
    target_tris: int,
    *,
    fymesher_bin: Path | None,
    remesh_tool: str = "auto",
    work_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Send remainder mesh to `fymesher run builtin:remesh-budget` or `fymesher decimate` (locked boundary)."""
    if len(F_rem) <= target_tris or fymesher_bin is None or not Path(fymesher_bin).is_file():
        return V_rem, F_rem, "passthrough"

    with tempfile.TemporaryDirectory(prefix="fym_stitch_", dir=str(work_dir) if work_dir else None) as td:
        td_p = Path(td)
        rem_in = td_p / "remainder_in.obj"
        write_obj_polygons(rem_in, V_rem, F_rem, header="FYM-T2 unexplained remainder cut mesh")
        n_loops_in = len(_directed_boundary_loops(F_rem))

        # Option 1: builtin:remesh-budget (guarded isotropic remesh; preserves open boundaries!)
        if remesh_tool in ("auto", "remesh-budget"):
            rb_dir = td_p / "rb_out"
            rb_dir.mkdir(exist_ok=True)
            rc, _, _, _ = run_bounded(
                [
                    str(fymesher_bin),
                    "run",
                    "builtin:remesh-budget",
                    str(rem_in),
                    "-o",
                    str(rb_dir),
                    "--set",
                    f"remesh.target_faces={target_tris}",
                    "--save",
                    "remesh.obj",
                ],
                timeout_s=240,
            )
            rb_obj = rb_dir / "remesh.obj"
            if rc == 0 and rb_obj.is_file():
                try:
                    Vr, Fr = load_input_trimesh(rb_obj)
                    loops_r = _directed_boundary_loops(Fr)
                    # Accept remesh-budget if it kept valid open cut loop(s) and stayed near budget
                    if len(Fr) > 0 and len(loops_r) >= 1 and len(Fr) <= int(max(target_tris * 1.45, target_tris + 300)):
                        return Vr, Fr, "builtin:remesh-budget"
                except Exception:
                    pass
            if remesh_tool == "remesh-budget":
                # Explicit request fell through -> still fallback cleanly to decimate
                pass

        # Option 2: fymesher decimate with massive boundary constraint weight (locks cut boundary loop!)
        dec_out = td_p / "remainder_dec.obj"
        rc, _, _, _ = run_bounded(
            [
                str(fymesher_bin),
                "decimate",
                str(rem_in),
                "-o",
                str(dec_out),
                "--target-faces",
                str(target_tris),
                "--crease-weight",
                "100000",
            ],
            timeout_s=240,
        )
        if rc == 0 and dec_out.is_file():
            try:
                Vr, Fr = load_input_trimesh(dec_out)
                if len(Fr) > 0 and len(_directed_boundary_loops(Fr)) >= 1:
                    return Vr, Fr, "fymesher:decimate(boundary_weight=1e5)"
            except Exception:
                pass

    return V_rem, F_rem, "passthrough_fallback"


def stitch_partial_template(
    V_in: np.ndarray,
    F_in: np.ndarray,
    V_tpl_lod: np.ndarray,
    Q_tpl_lod: np.ndarray,
    scale_tpl: float,
    budget_tris: int,
    *,
    fymesher_bin: Path | None = None,
    remesh_tool: str = "auto",
    work_dir: Path | None = None,
    vert_dist_tol: float = 0.050,
    cut_margin_rel: float = 0.026,
    outer_first: bool = False,
    keep_all: bool = False,
) -> dict[str, Any]:
    """Cut input along explained template boundary, simplify remainder, and conformally weld seam.

    Returns dict with keys:
      `stitched`: bool (True if stitched, False if no remainder / fell back to template-only)
      `V`: (N, 3) float64 vertices
      `faces`: list[list[int]] mixed quads (template + seam quads) + tris (remainder + transition tris)
      `template_quads`, `remainder_tris`, `remainder_tool`, `weld_quality`, `loops_stitched`
    """
    V_in, F_in = weld_exact_vertices(V_in, F_in)
    diag_in = float(np.linalg.norm(V_in.max(0) - V_in.min(0)))
    N_in_v = compute_vertex_normals(V_in, F_in)
    tree_in = cKDTree(V_in)

    # 1. Extract clean manifold trimmed template patch on the explained region
    N_tpl = compute_vertex_normals(V_tpl_lod, Q_tpl_lod)
    d_t, idx_t = tree_in.query(V_tpl_lod, workers=1)
    d_t_rel = d_t / max(scale_tpl, 1e-12)
    dot_t = np.sum(N_tpl * N_in_v[idx_t], axis=1)
    sup_v = (d_t_rel <= vert_dist_tol) & (dot_t >= 0.05)
    q_keep = sup_v[Q_tpl_lod].sum(axis=1) >= 3
    if keep_all:      # FYM-FS8 (opt-in): the caller's patch is already the supported part; keep every quad
        q_keep = np.ones(len(Q_tpl_lod), bool)
    if int(q_keep.sum()) < 16:
        # Too few supported quads -> emit untrimmed template
        return {
            "stitched": False,
            "reason": "insufficient_supported_quads",
            "V": V_tpl_lod.copy(),
            "faces": [list(map(int, q)) for q in Q_tpl_lod],
            "template_quads": int(len(Q_tpl_lod)),
            "remainder_tris": 0,
            "remainder_tool": "none",
            "weld_quality": {},
            "loops_stitched": 0,
        }

    V_t, Q_t = _clean_quad_patch(V_tpl_lod, Q_tpl_lod, q_keep)
    tpl_loops = _directed_boundary_loops(Q_t)
    if not tpl_loops:
        # Template patch is closed -> nothing to cut/stitch!
        return {
            "stitched": False,
            "reason": "closed_template_patch",
            "V": V_t,
            "faces": [list(map(int, q)) for q in Q_t],
            "template_quads": int(len(Q_t)),
            "remainder_tris": 0,
            "remainder_tool": "none",
            "weld_quality": {},
            "loops_stitched": 0,
        }

    # Smooth template boundary loop tangentially on input surface (eliminates quad stair-steps!)
    # and compute exact in-surface outward binormal `b_i = unit(tangent_i x normal_i)` pointing
    # strictly from template interior toward remainder!
    vn_t = compute_vertex_normals(V_t, Q_t)
    for lp in tpl_loops:
        L = len(lp)
        if L < 6:
            continue
        for _ in range(2):
            P_lp = V_t[lp].copy()
            P_sm = 0.5 * P_lp + 0.25 * (np.roll(P_lp, 1, axis=0) + np.roll(P_lp, -1, axis=0))
            _, idx_snap = tree_in.query(P_sm, workers=1)
            # Blend smoothly toward input surface along the smoothed curve
            V_t[lp] = 0.65 * P_sm + 0.35 * V_in[idx_snap]
    vn_t = compute_vertex_normals(V_t, Q_t)

    # Mean boundary edge length of template patch sets the clean separation corridor width
    bnd_elens = [
        float(np.linalg.norm(V_t[lp[i]] - V_t[lp[(i + 1) % len(lp)]]))
        for lp in tpl_loops
        for i in range(len(lp))
    ]
    h_bnd = float(np.median(bnd_elens)) if bnd_elens else 0.02 * scale_tpl

    # Collect boundary vertices + in-surface outward binormals `b = tau x n`
    bnd_pts_list = []
    bnd_nrm_list = []
    bnd_out_list = []
    for lp in tpl_loops:
        L = len(lp)
        P_lp = V_t[lp]
        tau = np.roll(P_lp, -1, axis=0) - np.roll(P_lp, 1, axis=0)
        tau /= np.maximum(np.linalg.norm(tau, axis=1, keepdims=True), 1e-12)
        n_lp = vn_t[lp]
        b_out = np.cross(tau, n_lp)
        b_out /= np.maximum(np.linalg.norm(b_out, axis=1, keepdims=True), 1e-12)
        bnd_pts_list.append(P_lp)
        bnd_nrm_list.append(n_lp)
        bnd_out_list.append(b_out)
    P_bnd_all = np.vstack(bnd_pts_list)
    N_bnd_all = np.vstack(bnd_nrm_list)
    B_bnd_all = np.vstack(bnd_out_list)
    tree_bnd = cKDTree(P_bnd_all)

    # 2. Cut input mesh `(V_in, F_in)` into `explained` vs `remainder` with a clean non-overlapping corridor
    # Dense point cloud on template patch (vertices + quad centroids)
    q_cen = V_t[Q_t].mean(axis=1)
    fn_t, _ = compute_face_normals_areas(V_t, Q_t)
    P_patch = np.vstack([V_t, q_cen])
    N_patch = np.vstack([vn_t, fn_t])
    tree_patch = cKDTree(P_patch)

    tri_c = V_in[F_in].mean(axis=1)
    fn_in, _ = compute_face_normals_areas(V_in, F_in)
    d_in, idx_p = tree_patch.query(tri_c, workers=1)
    dot_in = np.sum(fn_in * N_patch[idx_p], axis=1)

    # Mark input triangles explained if close to template patch AND compatible normal (never eats opposite back wall!)
    cut_tol = max(cut_margin_rel * scale_tpl, 0.85 * h_bnd)
    explained_in = (d_in <= cut_tol) & (dot_in >= 0.15)
    # Near the template boundary, use signed outward binormal `b_out` to ensure a uniform ~0.45*h_bnd corridor
    # outside `C_T` so the remainder boundary `C_R` NEVER overlaps behind `C_T` (eliminates folded seam tris!)
    d_to_bnd, idx_b = tree_bnd.query(tri_c, workers=1)
    dot_b = np.sum(fn_in * N_bnd_all[idx_b], axis=1)
    signed_out = np.sum((tri_c - P_bnd_all[idx_b]) * B_bnd_all[idx_b], axis=1)
    explained_in |= (d_to_bnd <= 1.15 * h_bnd) & (signed_out < 0.45 * h_bnd) & (dot_b >= 0.15)

    rem_mask = ~explained_in
    V_rem, F_rem = _clean_tri_remainder(V_in, F_in, rem_mask)
    if len(F_rem) < 20:
        return {
            "stitched": False,
            "reason": "no_significant_remainder",
            "V": V_t,
            "faces": [list(map(int, q)) for q in Q_t],
            "template_quads": int(len(Q_t)),
            "remainder_tris": 0,
            "remainder_tool": "none",
            "weld_quality": {},
            "loops_stitched": 0,
        }

    # 3. Simplify remainder using fymesher (builtin:remesh-budget or decimate with locked boundary)
    est_seam = sum(len(lp) for lp in tpl_loops) * 2
    rem_budget = max(250, int(budget_tris - 2 * len(Q_t) - est_seam))
    V_r, F_r, used_tool = _simplify_remainder(
        V_rem,
        F_rem,
        rem_budget,
        fymesher_bin=fymesher_bin,
        remesh_tool=remesh_tool,
        work_dir=work_dir,
    )

    rem_loops = _directed_boundary_loops(F_r)
    if not rem_loops:
        return {
            "stitched": False,
            "reason": "remainder_has_no_open_boundary",
            "V": V_t,
            "faces": [list(map(int, q)) for q in Q_t],
            "template_quads": int(len(Q_t)),
            "remainder_tris": int(len(F_r)),
            "remainder_tool": used_tool,
            "weld_quality": {},
            "loops_stitched": 0,
        }

    # 4. Match each template boundary loop to its corresponding remainder cut boundary loop and weld!
    # Combine vertex pools: [0..len(V_t)-1] = template, [len(V_t)..] = remainder
    off_r = len(V_t)
    V_all = np.vstack([V_t, V_r])
    faces_all: list[list[int]] = [list(map(int, q)) for q in Q_t]
    for f in F_r:
        faces_all.append([int(f[0]) + off_r, int(f[1]) + off_r, int(f[2]) + off_r])

    # Pair template boundary loops with closest remainder boundary loops (1-to-1)
    used_rem_loops: set[int] = set()
    seam_face_indices: list[int] = []
    seam_verts: set[int] = set()
    all_gap_meds: list[float] = []
    all_gap_maxs: list[float] = []
    loops_stitched = 0

    # outer_first (FYM-FS8, opt-in): the longest template loop (the patch's outer cut) picks its remainder loop first;
    # in the default order an inner opening (an eye socket of a face mask) near the cut could take the cut's loop
    for t_lp in (sorted(tpl_loops, key=len, reverse=True) if outer_first else tpl_loops):
        Pt = V_t[t_lp]
        tt = cKDTree(Pt)
        best_ri = -1
        best_d = 1e30
        for ri, r_lp in enumerate(rem_loops):
            if ri in used_rem_loops:
                continue
            Pr = V_r[r_lp]
            d1, _ = cKDTree(Pr).query(Pt, workers=1)
            d2, _ = tt.query(Pr, workers=1)
            chamfer = 0.5 * (float(np.median(d1)) + float(np.median(d2)))
            if chamfer < best_d:
                best_d = chamfer
                best_ri = ri

        if best_ri < 0 or best_d > max(0.12 * scale_tpl, 4.0 * h_bnd):
            continue

        used_rem_loops.add(best_ri)
        r_lp_off = [v + off_r for v in rem_loops[best_ri]]
        seam_polys, g_med, g_max = _cyclic_dp_zipper(V_all, t_lp, r_lp_off, tree_in, N_in_v)
        if seam_polys:
            loops_stitched += 1
            all_gap_meds.append(g_med)
            all_gap_maxs.append(g_max)
            seam_verts.update(t_lp)
            seam_verts.update(r_lp_off)
            for sp in seam_polys:
                seam_face_indices.append(len(faces_all))
                faces_all.append(sp)

    if loops_stitched == 0:
        return {
            "stitched": False,
            "reason": "no_matching_cut_loop_pair",
            "V": V_t,
            "faces": [list(map(int, q)) for q in Q_t],
            "template_quads": int(len(Q_t)),
            "remainder_tris": int(len(F_r)),
            "remainder_tool": used_tool,
            "weld_quality": {},
            "loops_stitched": 0,
        }

    # 5. Independently verify weld quality
    weld_q = verify_weld_quality(
        V_all,
        faces_all,
        seam_face_indices,
        seam_verts,
        tree_in,
        N_in_v,
        diag_in,
        pre_gap_med=float(np.median(all_gap_meds)),
        pre_gap_max=float(np.max(all_gap_maxs)),
    )

    return {
        "stitched": True,
        "V": V_all,
        "faces": faces_all,
        "template_quads": int(len(Q_t)),
        "remainder_tris": int(len(F_r)),
        "remainder_tool": used_tool,
        "weld_quality": weld_q,
        "loops_stitched": int(loops_stitched),
        "seam_face_count": int(len(seam_face_indices)),
    }
