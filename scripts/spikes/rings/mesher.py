"""Part B Step 4: Budget-controlled all-quad mesh emitter from the global harmonic Reeb merge tree.

Topologically guaranteed all-quad construction on genus-0 closed surfaces (and open-back scans):
  - Every leaf landmark disk is capped by an even-perimeter all-quad grid cap (4 valence-3 N-poles).
  - Every merge-tree branch is meshed as concentric harmonic isoline rings with phase-aligned spokes.
  - Every binary Morse saddle merges two loops (n_L, n_R) via a 1-quad saddle bridge into a single
    merged outer loop of length (n_L + n_R), placing 4 valence-5 E-poles at the saddle junction.
  - The far-field sink on closed meshes is capped by an all-quad grid cap (open meshes stay open).
  - Final surface-projected tangential relaxation snaps every vertex tightly onto the input mesh.
"""
from __future__ import annotations

import math
from typing import Any

import igl
import numpy as np

from common import MeshData, save_obj_poly
from landmarks import Landmark
from quad_metrics import analyze_poly_mesh, scaled_jacobian_quad
from rings_layout import (
    MergeTreeNode,
    extract_isolines_at_level,
    resample_closed_loop,
)


def _subtree_vertices(nodes: dict[int, MergeTreeNode], nid: int) -> set[int]:
    s = set(nodes[nid].verts)
    for c in nodes[nid].children:
        s |= _subtree_vertices(nodes, c)
    return s


def _select_loop_for_component(
    polys: list[dict[str, Any]],
    comp_verts: set[int],
    ref_centroid: np.ndarray,
) -> np.ndarray | None:
    """Pick the unique closed isoline enclosing `comp_verts` (by high_verts overlap + centroid proximity)."""
    closed = [p for p in polys if p["closed"] and len(p["points"]) >= 4]
    if not closed:
        return None
    best_p = None
    best_score = -1e9
    for p in closed:
        hv = p["high_verts"]
        overlap = len(hv & comp_verts) / max(len(hv), 1)
        cdist = float(np.linalg.norm(p["points"].mean(axis=0) - ref_centroid))
        score = 3.0 * overlap - cdist
        if score > best_score:
            best_score = score
            best_p = p
    return best_p["points"] if best_p is not None else None


def _align_loop_phase(prev_pts: np.ndarray, next_pts: np.ndarray) -> np.ndarray:
    """Circularly roll `next_pts` to minimize sum of squared distances to `prev_pts` (zero twist)."""
    n = len(prev_pts)
    best_s = 0
    best_err = 1e18
    for s in range(n):
        rolled = np.roll(next_pts, -s, axis=0)
        err = float(np.sum((prev_pts - rolled) ** 2))
        if err < best_err:
            best_err = err
            best_s = s
    return np.roll(next_pts, -best_s, axis=0)


def _loop_perimeter(pts: np.ndarray) -> float:
    nxt = np.roll(pts, -1, axis=0)
    return float(np.sum(np.linalg.norm(nxt - pts, axis=1)))


def _add_grid_cap(
    verts: list[np.ndarray],
    quads: list[list[int]],
    loop_ids: list[int],
    reverse_winding: bool,
) -> None:
    """Cap an even-length boundary loop (n >= 4) with a clean a x b all-quad Coons grid patch.

    Boundary half-edge convention:
      - If `reverse_winding=False` (landmark top cap): existing tube quads used `loop[k+1] -> loop[k]`,
        so cap quads must traverse the perimeter in FORWARD order `loop[k] -> loop[k+1]`.
      - If `reverse_winding=True` (sink bottom cap): existing tube quads used `loop[k] -> loop[k+1]`,
        so cap quads must traverse the perimeter in REVERSE order `loop[k+1] -> loop[k]`.
    """
    n = len(loop_ids)
    assert n >= 4 and n % 2 == 0, f"Cap requires even n>=4, got {n}"
    a = max(1, n // 4)
    b = n // 2 - a
    assert 2 * (a + b) == n

    # Build (a+1) x (b+1) grid of vertex indices
    # Perimeter in CCW order of (r, c) grid:
    #   bottom (r=0, c=0..b), right (r=1..a, c=b), top (r=a, c=b-1..0), left (r=a-1..1, c=0)
    perim_coords: list[tuple[int, int]] = []
    for c in range(0, b + 1):
        perim_coords.append((0, c))
    for r in range(1, a + 1):
        perim_coords.append((r, b))
    for c in range(b - 1, -1, -1):
        perim_coords.append((a, c))
    for r in range(a - 1, 0, -1):
        perim_coords.append((r, 0))
    assert len(perim_coords) == n

    ordered_loop = list(reversed(loop_ids)) if reverse_winding else list(loop_ids)
    grid = [[-1] * (b + 1) for _ in range(a + 1)]
    for idx, (r, c) in enumerate(perim_coords):
        grid[r][c] = ordered_loop[idx]

    # Bilinear Coons patch interpolation for interior grid vertices
    p00 = verts[grid[0][0]]
    p0b = verts[grid[0][b]]
    pa0 = verts[grid[a][0]]
    pab = verts[grid[a][b]]
    for r in range(1, a):
        v = r / a
        for c in range(1, b):
            u = c / b
            p = (
                (1.0 - v) * verts[grid[0][c]]
                + v * verts[grid[a][c]]
                + (1.0 - u) * verts[grid[r][0]]
                + u * verts[grid[r][b]]
                - (1.0 - u) * (1.0 - v) * p00
                - u * (1.0 - v) * p0b
                - (1.0 - u) * v * pa0
                - u * v * pab
            )
            vid = len(verts)
            verts.append(p.copy())
            grid[r][c] = vid

    # Emit a x b quads with CCW orientation in (r, c):
    # cell (r, c) -> [grid[r][c], grid[r][c+1], grid[r+1][c+1], grid[r+1][c]]
    # Check boundary traversal: along r=0, bottom edge goes (0,c) -> (0,c+1), matching `ordered_loop`!
    for r in range(a):
        for c in range(b):
            quads.append([grid[r][c], grid[r][c + 1], grid[r + 1][c + 1], grid[r + 1][c]])


def _choose_facing_edges_for_bridge(
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    saddle_pos: np.ndarray,
) -> tuple[int, int]:
    """Find best pair of facing edges (i_a -> i_a+1) on A and (i_b -> i_b+1) on B nearest to the saddle.

    Returns (roll_a, roll_b) such that after rolling, edge `(n-1 -> 0)` on both loops is the bridge edge.
    """
    na, nb = len(pts_a), len(pts_b)
    mid_a = 0.5 * (pts_a + np.roll(pts_a, -1, axis=0))
    mid_b = 0.5 * (pts_b + np.roll(pts_b, -1, axis=0))
    tan_a = np.roll(pts_a, -1, axis=0) - pts_a
    tan_b = np.roll(pts_b, -1, axis=0) - pts_b
    tan_a /= np.maximum(np.linalg.norm(tan_a, axis=1, keepdims=True), 1e-12)
    tan_b /= np.maximum(np.linalg.norm(tan_b, axis=1, keepdims=True), 1e-12)

    da = np.linalg.norm(mid_a - saddle_pos[None, :], axis=1)
    db = np.linalg.norm(mid_b - saddle_pos[None, :], axis=1)

    best_score = 1e18
    best_ia, best_ib = 0, 0
    # Restrict search to top-6 nearest edges on each side for speed + locality
    cand_a = np.argsort(da)[: min(8, na)]
    cand_b = np.argsort(db)[: min(8, nb)]
    for ia in cand_a:
        for ib in cand_b:
            pair_d = float(np.linalg.norm(mid_a[ia] - mid_b[ib]))
            # Opposing tangents across the neck: dot(tan_a, tan_b) should be negative (anti-parallel)!
            anti_pen = 0.04 * (1.0 + float(np.dot(tan_a[ia], tan_b[ib])))
            # Also prefer non-crossing pairing: (a_{ia} -> b_{ib+1}) and (a_{ia+1} -> b_{ib})
            a0, a1 = pts_a[ia], pts_a[(ia + 1) % na]
            b0, b1 = pts_b[ib], pts_b[(ib + 1) % nb]
            cross_d = float(np.linalg.norm(a1 - b0) + np.linalg.norm(a0 - b1))
            sc = pair_d + 0.35 * (da[ia] + db[ib]) + 0.25 * cross_d + anti_pen
            if sc < best_score:
                best_score = sc
                best_ia = int(ia)
                best_ib = int(ib)

    # Edge (best_ia -> best_ia+1) becomes (n-1 -> 0) when we roll by (best_ia + 1) % n!
    return (best_ia + 1) % na, (best_ib + 1) % nb


def _relax_and_project_quads(
    V_q: np.ndarray,
    quads: list[list[int]],
    ref_Vn: np.ndarray,
    ref_F: np.ndarray,
    anchor_verts: set[int],
    n_iters: int = 16,
    step: float = 0.45,
) -> np.ndarray:
    """Iterative tangential Laplacian smoothing + exact nearest-surface projection via libigl."""
    n = len(V_q)
    V = V_q.copy()
    nbrs: list[set[int]] = [set() for _ in range(n)]
    edge_cnt: dict[tuple[int, int], int] = {}
    for q in quads:
        for k in range(4):
            u, v = q[k], q[(k + 1) % 4]
            nbrs[u].add(v); nbrs[v].add(u)
            ek = (u, v) if u < v else (v, u)
            edge_cnt[ek] = edge_cnt.get(ek, 0) + 1
    bnd = {u for (u, v), c in edge_cnt.items() if c == 1} | {v for (u, v), c in edge_cnt.items() if c == 1}
    nbr_lists = [list(s) for s in nbrs]

    # Initial exact snap onto reference surface
    _, _, C = igl.point_mesh_squared_distance(V, ref_Vn, ref_F)
    V = C.copy()

    # Build vertex -> incident quad indices for guarded untangling
    v_quads: list[list[int]] = [[] for _ in range(n)]
    for qi, q in enumerate(quads):
        for vi in q:
            v_quads[vi].append(qi)

    for _ in range(n_iters):
        V_new = V.copy()
        for i in range(n):
            nb = nbr_lists[i]
            if not nb or i in bnd:
                continue
            avg = V[nb].mean(axis=0)
            lam = 0.25 * step if i in anchor_verts else step
            V_new[i] = (1.0 - lam) * V[i] + lam * avg
        _, _, C = igl.point_mesh_squared_distance(V_new, ref_Vn, ref_F)
        V = C.copy()

    # Guarded SJ-barrier untangling (BATCHED surface projection -> ~0.04s per round!)
    def _min_inc_sj(vi: int, pos_i: np.ndarray) -> float:
        old = V[vi].copy()
        V[vi] = pos_i
        msj = 1.0
        for qi in v_quads[vi]:
            q = quads[qi]
            sj = scaled_jacobian_quad(V[q[0]], V[q[1]], V[q[2]], V[q[3]])
            if sj < msj:
                msj = sj
        V[vi] = old
        return msj

    lambdas = (0.65, 0.40, 0.20, 0.85)
    for _ in range(10):
        bad_verts: list[int] = []
        bad_set: set[int] = set()
        for q in quads:
            sj = scaled_jacobian_quad(V[q[0]], V[q[1]], V[q[2]], V[q[3]])
            if sj < 0.28:
                for vi in q:
                    if vi not in bnd and vi not in bad_set and nbr_lists[vi]:
                        bad_set.add(vi)
                        bad_verts.append(vi)
        if not bad_verts:
            break
        # Build all candidate positions in ONE batch array and project ONCE!
        cand_list = []
        for vi in bad_verts:
            target = V[nbr_lists[vi]].mean(axis=0)
            for lam in lambdas:
                cand_list.append((1.0 - lam) * V[vi] + lam * target)
        cand_arr = np.asarray(cand_list, dtype=np.float64)
        _, _, proj_all = igl.point_mesh_squared_distance(cand_arr, ref_Vn, ref_F)

        moved = 0
        n_lam = len(lambdas)
        for idx_b, vi in enumerate(bad_verts):
            cur_sj = _min_inc_sj(vi, V[vi])
            best_pos = None
            best_sj = cur_sj
            base = idx_b * n_lam
            for li in range(n_lam):
                p_proj = proj_all[base + li]
                sj_new = _min_inc_sj(vi, p_proj)
                if sj_new > best_sj + 1e-4:
                    best_sj = sj_new
                    best_pos = p_proj
            if best_pos is not None:
                V[vi] = best_pos
                moved += 1
        if moved == 0:
            break

    return V


def emit_ring_landmark_quad_mesh(
    md: MeshData,
    landmarks: list[Landmark],
    layout: dict[str, Any],
    budget_tris: int = 5000,
) -> dict[str, Any]:
    """Emit an all-quad mesh directly from the global harmonic Reeb merge tree at target `budget_tris`."""
    phi: np.ndarray = layout["phi"]
    nodes: dict[int, MergeTreeNode] = layout["nodes"]
    root_id: int = layout["root_id"]
    is_open_sink: bool = bool(layout["is_open_sink"])
    K = len(landmarks)

    target_quads = max(120, budget_tris // 2)
    total_area = float(md.FA.sum())
    # Account for grid-cap & tree-branch overhead (~1.18x) so emitted quad count tracks budget_tris / 2 closely
    target_edge = 1.18 * math.sqrt(max(total_area, 1e-8) / target_quads)

    # 1. Assign even spoke counts n_u along the merge tree so root waist matches budget cleanly
    est_waist = int(round(1.45 / max(target_edge, 0.01)))
    max_waist = max(K * 6, min(84, est_waist))
    base_leaf_n = max(6, 2 * int(round((max_waist / max(K, 1)) / 2.0)))
    base_leaf_n = min(base_leaf_n, 10)

    spoke_count: dict[int, int] = {}
    subtree_v: dict[int, set[int]] = {}
    subtree_cent: dict[int, np.ndarray] = {}

    def _assign_spokes(nid: int) -> int:
        nd = nodes[nid]
        sv = _subtree_vertices(nodes, nid)
        subtree_v[nid] = sv
        subtree_cent[nid] = md.Vn[list(sv)].mean(axis=0) if sv else np.zeros(3)
        if nd.is_leaf:
            # Slightly more spokes on larger landmarks (still even, in [6, 12])
            lm = next((l for l in landmarks if l.id == nd.landmark_id), None)
            if lm is not None and lm.radius_norm >= 0.065 and base_leaf_n < 10:
                n_s = base_leaf_n + 2
            else:
                n_s = base_leaf_n
            spoke_count[nid] = n_s
            return n_s
        n_tot = sum(_assign_spokes(ch) for ch in nd.children)
        spoke_count[nid] = n_tot
        return n_tot

    _assign_spokes(root_id)

    # 2. Compute vertex-area weights for area-uniform isoline spacing along each branch cylinder
    vert_area = np.zeros(len(md.Vn), dtype=np.float64)
    for k in range(3):
        np.add.at(vert_area, md.F[:, k], md.FA / 3.0)

    verts: list[np.ndarray] = []
    quads: list[list[int]] = []
    anchor_verts: set[int] = set()
    pole_vertices_idx: list[int] = []

    def _add_ring_verts(pts: np.ndarray, is_anchor: bool = False) -> list[int]:
        ids = []
        for p in pts:
            vid = len(verts)
            verts.append(p.copy())
            if is_anchor:
                anchor_verts.add(vid)
            ids.append(vid)
        return ids

    def _sample_branch_rings(
        nid: int,
        phi_top: float,
        phi_bot: float,
        n_spokes: int,
        n_rings_min: int,
        n_rings_max: int,
    ) -> list[np.ndarray]:
        """Extract clean closed isoline rings along tree branch `nid` spaced by meridional width."""
        nd = nodes[nid]
        sv = subtree_v[nid]
        # Branch-only vertices sit in (phi_bot, phi_top)
        b_verts = [v for v in nd.verts if phi_bot < phi[v] < phi_top]
        b_area = float(np.sum(vert_area[b_verts])) if b_verts else 0.002

        # Margin away from exact critical values so contours are strictly clean simple loops
        span = phi_top - phi_bot
        if span < 1e-4:
            mid = 0.5 * (phi_top + phi_bot)
            polys = extract_isolines_at_level(md.Vn, md.F, phi, mid)
            lp = _select_loop_for_component(polys, sv, subtree_cent[nid])
            if lp is not None:
                return [resample_closed_loop(lp, n_spokes)]
            return []

        margin_hi = min(0.14 * span, 0.03) if nd.is_leaf else min(0.10 * span, 0.015)
        margin_lo = min(0.10 * span, 0.015)
        hi_l = phi_top - margin_hi
        lo_l = phi_bot + margin_lo
        if hi_l <= lo_l:
            hi_l = phi_top - 0.2 * span
            lo_l = phi_bot + 0.2 * span

        # Estimate mid-branch circumference to pick meridional ring count matching target_edge
        mid_l = 0.5 * (hi_l + lo_l)
        mid_polys = extract_isolines_at_level(md.Vn, md.F, phi, mid_l)
        mid_lp = _select_loop_for_component(mid_polys, sv, subtree_cent[nid])
        perim = _loop_perimeter(mid_lp) if mid_lp is not None else max(n_spokes * target_edge, 0.08)
        est_height = b_area / max(perim, 1e-4)
        n_rings = int(round(est_height / max(target_edge, 0.008))) + 1
        n_rings = max(n_rings_min, min(n_rings_max, n_rings))

        # Choose ring levels by area-weighted quantiles of branch vertices' phi values!
        if len(b_verts) >= 8:
            bp = np.array([phi[v] for v in b_verts], dtype=np.float64)
            bw = np.array([vert_area[v] for v in b_verts], dtype=np.float64)
            order = np.argsort(-bp)  # high to low
            bp_s = bp[order]
            cdf = np.cumsum(bw[order])
            cdf /= max(float(cdf[-1]), 1e-12)
            qs = np.linspace(0.08, 0.92, n_rings)
            levels = [float(np.clip(np.interp(q, cdf, bp_s), lo_l, hi_l)) for q in qs]
            # Enforce strictly decreasing spacing
            levels_clean = [levels[0]]
            for lv in levels[1:]:
                if levels_clean[-1] - lv >= 1e-4:
                    levels_clean.append(lv)
            levels = levels_clean
        else:
            levels = np.linspace(hi_l, lo_l, n_rings).tolist()

        rings: list[np.ndarray] = []
        for lv in levels:
            polys = extract_isolines_at_level(md.Vn, md.F, phi, float(lv))
            lp = _select_loop_for_component(polys, sv, subtree_cent[nid])
            if lp is not None:
                resamp = resample_closed_loop(lp, n_spokes)
                # Guard against collapsing micro-loops
                if _loop_perimeter(resamp) >= 1e-4:
                    rings.append(resamp)
        return rings

    def _emit_tube(top_ids: list[int], top_pts: np.ndarray, ring_pts_list: list[np.ndarray], is_landmark_tube: bool = False) -> tuple[list[int], np.ndarray]:
        cur_ids = top_ids
        cur_pts = top_pts
        for r_idx, nxt_pts_raw in enumerate(ring_pts_list):
            nxt_pts = _align_loop_phase(cur_pts, nxt_pts_raw)
            nxt_ids = _add_ring_verts(nxt_pts, is_anchor=(is_landmark_tube and r_idx == 0))
            n = len(cur_ids)
            for k in range(n):
                kn = (k + 1) % n
                # Outward quad winding: [hi[k], lo[k], lo[k+1], hi[k+1]]
                quads.append([cur_ids[k], nxt_ids[k], nxt_ids[kn], cur_ids[kn]])
            cur_ids = nxt_ids
            cur_pts = nxt_pts
        return cur_ids, cur_pts

    def _build_subtree(nid: int) -> tuple[list[int], np.ndarray]:
        """Recursively build all-quad topology for subtree `nid`; return its bottom open loop `(ids, pts)`."""
        nd = nodes[nid]
        n_s = spoke_count[nid]

        if nd.is_leaf:
            rings = _sample_branch_rings(nid, phi_top=1.0, phi_bot=nd.phi_lo, n_spokes=n_s, n_rings_min=2, n_rings_max=8)
            if not rings:
                # Fallback tiny circle around landmark center in tangent plane
                lm = next(l for l in landmarks if l.id == nd.landmark_id)
                c = np.asarray(lm.pos_norm)
                n_vec = md.N[lm.vertex]
                h = np.array([1.0, 0.0, 0.0]) if abs(n_vec[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
                t1 = np.cross(h, n_vec); t1 /= np.linalg.norm(t1)
                t2 = np.cross(n_vec, t1)
                ang = np.linspace(0, 2 * math.pi, n_s, endpoint=False)
                r0 = max(0.015, 0.45 * lm.radius_norm)
                ring0 = c[None, :] + r0 * (np.cos(ang)[:, None] * t1 + np.sin(ang)[:, None] * t2)
                rings = [ring0]
            top_ids = _add_ring_verts(rings[0], is_anchor=True)
            # Cap the landmark leaf top loop with an all-quad grid cap!
            _add_grid_cap(verts, quads, top_ids, reverse_winding=False)
            return _emit_tube(top_ids, rings[0], rings[1:], is_landmark_tube=True)

        # Internal binary Morse saddle node: build left & right children, then bridge across saddle!
        ch_a, ch_b = nd.children
        ids_a, pts_a = _build_subtree(ch_a)
        ids_b, pts_b = _build_subtree(ch_b)
        saddle_pos = np.asarray(nd.saddle_pos_norm, dtype=np.float64)

        roll_a, roll_b = _choose_facing_edges_for_bridge(pts_a, pts_b, saddle_pos)
        ids_a = ids_a[roll_a:] + ids_a[:roll_a]
        pts_a = np.roll(pts_a, -roll_a, axis=0)
        ids_b = ids_b[roll_b:] + ids_b[:roll_b]
        pts_b = np.roll(pts_b, -roll_b, axis=0)

        # Exact 1-quad saddle bridge: [a_0, a_{n_A-1}, b_0, b_{n_B-1}]
        # Cancels bottom edge (a_{n_A-1} -> a_0) of A and (b_{n_B-1} -> b_0) of B!
        # Places 4 valence-5 E-poles right at the saddle junction!
        a0, a_last = ids_a[0], ids_a[-1]
        b0, b_last = ids_b[0], ids_b[-1]
        quads.append([a0, a_last, b0, b_last])
        pole_vertices_idx.extend([a0, a_last, b0, b_last])

        # Merged outer boundary loop: a_0 -> a_1 -> ... -> a_{n_A-1} -> b_0 -> b_1 -> ... -> b_{n_B-1} -> a_0
        merged_ids = ids_a + ids_b
        merged_pts = np.vstack([pts_a, pts_b])
        assert len(merged_ids) == n_s

        # Extrude downward along the merged outer branch down to nd.phi_lo!
        phi_bot_target = 0.0 if nd.parent is None else nd.phi_lo
        n_max_r = 16 if nd.parent is None else 7
        n_min_r = 3 if nd.parent is None else 1
        rings = _sample_branch_rings(nid, phi_top=nd.phi_hi, phi_bot=phi_bot_target, n_spokes=n_s, n_rings_min=n_min_r, n_rings_max=n_max_r)
        return _emit_tube(merged_ids, merged_pts, rings, is_landmark_tube=False)

    # 3. Build entire quad mesh from root down
    bot_ids, bot_pts = _build_subtree(root_id)

    # Cap the far-field sink on closed meshes (leave open on open-back scans like helen_bust)
    if not is_open_sink:
        _add_grid_cap(verts, quads, bot_ids, reverse_winding=True)

    V_norm_raw = np.asarray(verts, dtype=np.float64)

    # 4. Iterative surface-projected tangential relaxation for crisp quad quality & tight surface fit
    V_norm_opt = _relax_and_project_quads(
        V_norm_raw, quads, md.Vn, md.F, anchor_verts=anchor_verts, n_iters=18, step=0.45
    )

    # Map back to original mesh world coordinates
    V_world = V_norm_opt * md.diag + md.center[None, :]
    metrics = analyze_poly_mesh(V_world, quads)
    # Record 3D positions of saddle E-poles in normalized coords
    uniq_poles = sorted(set(pole_vertices_idx))
    saddle_pole_pos_norm = [V_norm_opt[vi].tolist() for vi in uniq_poles]

    return {
        "V_world": V_world,
        "V_norm": V_norm_opt,
        "quads": quads,
        "metrics": metrics,
        "anchor_verts": sorted(anchor_verts),
        "saddle_pole_indices": uniq_poles,
        "saddle_pole_pos_norm": saddle_pole_pos_norm,
    }
