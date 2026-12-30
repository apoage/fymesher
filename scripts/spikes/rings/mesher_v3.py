"""FYM-K4 Ring Mesher v3: Per-Patch 2D Bijective Conformal/SLIM Parameterization +
Global Tangential Quad Shape-Up & Strict Untangling + Curvature/SDF Sizing Field +
Genus > 0 Handle Cutting + Opt-in Consensus Colour Landmarks.

Imports K3's layout graph (`layout_graph.py`) and global MILP (`quantise.py`) UNCHANGED,
plus bridge-solver patterns from `scripts/spikes/bridge/`.
Supports cumulative ablation switches (`use_conformal`, `use_global_relax`, `use_sizing`,
`handle_genus`, `use_colour_landmarks`) so every step's exact delta is measured cleanly.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

RINGS_DIR = Path(__file__).resolve().parent
BRIDGE_DIR = RINGS_DIR.parent / "bridge"
for _p in (str(RINGS_DIR), str(BRIDGE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common import MeshData
from embed import SurfaceProjector
from landmarks import Landmark
from layout_graph import (
    LayoutGraph,
    _polyline_length,
    _select_isoline_for_branch,
    build_layout_graph,
)
from mesher import _align_loop_phase
from mesher_v2 import (
    _build_tiled_half_reducer_patch,
    _emit_closed_annulus_reducer,
    _emit_closed_to_open_bridge,
    _emit_full_cap,
    _emit_full_saddle_bridge,
    _emit_half_annulus_reducer,
    _emit_half_cap,
    _emit_mirror_pair_bridge,
    _emit_on_plane_bridge,
    _pick_seam_start_mirror_pair,
    _pick_seam_starts_closed_closed,
    _pick_seam_starts_closed_open,
    _project_to_plane,
    _resample_arc_aligned_to_prev,
    mirror_and_weld_half_mesh,
    resample_open_arc,
)
from quad_metrics import analyze_poly_mesh, scaled_jacobian_quad
from quantise import QuantisationSolution, quantise_layout, solve_budget_h
from rings_layout import extract_isolines_at_level, resample_closed_loop
from search import search_bridge_pattern
from weld import verify_welded_mesh

from colour_landmarks_k4 import extract_consensus_colour_landmarks
from genus_cut import (
    _mesh_genus_stats,
    build_genus_cut_layout_graph,
    detect_and_cut_handles,
)
from global_relax import project_same_side, relax_and_untangle_quad_mesh
from patch_conformal import (
    _arc_length_params,
    _oriented_chain_between,
    compact_submesh,
    cut_annulus_along_spoke,
    extract_boundary_loops,
    find_interior_shortest_path,
    map_4sided_disk_patch,
    map_disk_to_convex_domain,
    map_nsided_disk_to_circle,
    map_quad_pattern_in_domain,
    project_points_to_polyline_param,
    pullback_uv_to_3d,
    slice_mesh_at_levels,
    slit_mesh_along_paths,
    split_boundary_spanning_triangles,
    submesh_euler_and_manifold,
)
from sizing_field import apply_sizing_to_layout_graph, compute_sizing_field


# ---------------------------------------------------------------------------
# Sliced-Mesh Face Adjacency & Patch Submesh Extraction Helpers
# ---------------------------------------------------------------------------

def _build_face_adjacency(F: np.ndarray) -> list[list[int]]:
    edge_f: dict[tuple[int, int], list[int]] = {}
    for fi, (a, b, c) in enumerate(F):
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            ek = (u, v) if u < v else (v, u)
            edge_f.setdefault(ek, []).append(fi)
    f_nbrs: list[list[int]] = [[] for _ in range(len(F))]
    for fl in edge_f.values():
        if len(fl) == 2:
            f_nbrs[fl[0]].append(fl[1])
            f_nbrs[fl[1]].append(fl[0])
    return f_nbrs


def _flood_face_component(
    f_nbrs: list[list[int]],
    allowed_mask: np.ndarray,
    seed_faces: list[int],
) -> np.ndarray:
    """Return sorted array of face indices in `allowed_mask` reachable from `seed_faces`."""
    vis: set[int] = set()
    stack = [int(f) for f in seed_faces if 0 <= f < len(allowed_mask) and allowed_mask[f]]
    while stack:
        fi = stack.pop()
        if fi in vis:
            continue
        vis.add(fi)
        for nb in f_nbrs[fi]:
            if nb not in vis and allowed_mask[nb]:
                stack.append(nb)
    return np.array(sorted(vis), dtype=np.int64)


def _nearest_loop_vertex(V: np.ndarray, loop: list[int], target_pt: np.ndarray) -> int:
    pts = V[loop]
    idx = int(np.argmin(np.linalg.norm(pts - target_pt[None, :], axis=1)))
    return loop[idx]


def _classify_half_boundary_on_plane(
    V: np.ndarray,
    loop: list[int],
    n_sym: np.ndarray,
    d_sym: float,
    tol: float = 2e-4,
) -> np.ndarray:
    return np.abs(V[loop] @ n_sym - d_sym) <= tol


def _extract_plane_and_arc_segments(
    V: np.ndarray,
    loop: list[int],
    n_sym: np.ndarray,
    d_sym: float,
) -> list[tuple[bool, list[int]]]:
    """Partition CCW boundary loop of a half-mesh patch into alternating (is_on_plane, chain) segments.

    Each chain runs from corner k to corner k+1 (inclusive), where transitions occur whenever a
    boundary edge switches between lying on symmetry plane Pi vs lying off Pi!
    """
    n = len(loop)
    # Classify each directed edge loop[i] -> loop[(i+1)%n] as on_plane iff BOTH endpoints sit on Pi
    on_pl = _classify_half_boundary_on_plane(V, loop, n_sym, d_sym)
    edge_pl = [bool(on_pl[i] and on_pl[(i + 1) % n]) for i in range(n)]
    if all(edge_pl) or not any(edge_pl):
        return [(edge_pl[0], loop + [loop[0]])]

    # Find first transition edge (edge_pl[i] != edge_pl[i-1])
    start = next(i for i in range(n) if edge_pl[i] != edge_pl[(i - 1) % n])
    segs: list[tuple[bool, list[int]]] = []
    cur_flag = edge_pl[start]
    cur_chain = [loop[start]]
    for step in range(n):
        idx = (start + step) % n
        nxt = (idx + 1) % n
        if edge_pl[idx] != cur_flag:
            segs.append((cur_flag, cur_chain))
            cur_flag = edge_pl[idx]
            cur_chain = [loop[idx]]
        cur_chain.append(loop[nxt])
    segs.append((cur_flag, cur_chain))
    return segs


# ---------------------------------------------------------------------------
# Per-Patch 2D Conformal Placement Helpers (Caps, Annuli, Reducers, Pants)
# ---------------------------------------------------------------------------

def _place_full_cap_conformal(
    verts: list[np.ndarray],
    quads: list[list[int]],
    loop_ids: list[int],
    p: int,
    q: int,
    reverse_winding: bool,
    V_cap: np.ndarray,
    F_cap: np.ndarray,
    n_slim_iters: int = 10,
) -> tuple[bool, int | None]:
    """Place a p x q full closed cap by 2D conformal/SLIM mapping of the cap submesh onto [0, W] x [0, H]."""
    n = len(loop_ids)
    assert n == 2 * (p + q) and p >= 1 and q >= 1

    # Rotate loop so long side `q` aligns with principal tangent axis (exact K3 convention)
    pts = np.asarray([verts[i] for i in loop_ids], dtype=np.float64)
    cent = pts.mean(axis=0)
    _, _, vh = np.linalg.svd(pts - cent[None, :], full_matrices=False)
    axis0 = vh[0]
    if p != q and len(pts) >= 4:
        best_rot = 0
        best_sc = -1e18
        for rot in range(n):
            v_q = pts[(rot + q) % n] - pts[rot]
            v_p = pts[(rot + q + p) % n] - pts[(rot + q) % n]
            sc = abs(float(np.dot(v_q, axis0))) - 0.5 * abs(float(np.dot(v_p, axis0)))
            if q < p:
                sc = -sc
            if sc > best_sc:
                best_sc = sc
                best_rot = rot
        loop_ids = loop_ids[best_rot:] + loop_ids[:best_rot]

    ordered = list(reversed(loop_ids)) if reverse_winding else list(loop_ids)
    # Perimeter grid coordinates in [0, q] x [0, p] (CCW: bottom q, right p, top q, left p)
    perim_coords: list[tuple[int, int]] = []
    for c in range(0, q + 1):
        perim_coords.append((0, c))
    for r in range(1, p + 1):
        perim_coords.append((r, q))
    for c in range(q - 1, -1, -1):
        perim_coords.append((p, c))
    for r in range(p - 1, 0, -1):
        perim_coords.append((r, 0))
    grid = [[-1] * (q + 1) for _ in range(p + 1)]
    for idx, (r, c) in enumerate(perim_coords):
        grid[r][c] = ordered[idx]

    # Try 2D conformal/SLIM mapping of the cap triangle submesh!
    # If p == 1 or q == 1 there are zero interior vertices; boundary loop determines the cap exactly.
    ok_2d = (p == 1 or q == 1)
    if (not ok_2d) and len(F_cap) >= 4:
        loops = extract_boundary_loops(F_cap)
        if len(loops) == 1:
            bnd = loops[0]
            # Locate the 4 corner vertices on `bnd` closest to grid[0][0], grid[0][q], grid[p][q], grid[p][0]
            c_vids = [
                _nearest_loop_vertex(V_cap, bnd, verts[grid[0][0]]),
                _nearest_loop_vertex(V_cap, bnd, verts[grid[0][q]]),
                _nearest_loop_vertex(V_cap, bnd, verts[grid[p][q]]),
                _nearest_loop_vertex(V_cap, bnd, verts[grid[p][0]]),
            ]
            if len(set(c_vids)) == 4:
                # Check cyclic order of corners along `bnd` (must be strictly cyclic CCW or CW)
                pos_c = [bnd.index(cv) for cv in c_vids]
                # Check if corners proceed in forward CCW order around `bnd`
                diffs = [(pos_c[(k + 1) % 4] - pos_c[k]) % len(bnd) for k in range(4)]
                if sum(diffs) == len(bnd) and all(d >= 1 for d in diffs):
                    ch0 = _oriented_chain_between(bnd, c_vids[0], c_vids[1])
                    ch1 = _oriented_chain_between(bnd, c_vids[1], c_vids[2])
                    ch2 = _oriented_chain_between(bnd, c_vids[2], c_vids[3])
                    ch3 = _oriented_chain_between(bnd, c_vids[3], c_vids[0])
                    mres = map_4sided_disk_patch(V_cap, F_cap, ch0, ch1, ch2, ch3, n_slim_iters=n_slim_iters)
                    if mres["valid"]:
                        W, H = mres["W"], mres["H"]
                        q_uv = np.array(
                            [[(c / q) * W, (r / p) * H] for r in range(1, p) for c in range(1, q)],
                            dtype=np.float64,
                        )
                        pts3, hits = pullback_uv_to_3d(mres["V_disk"], mres["F_disk"], mres["uv"], q_uv)
                        if np.all(hits):
                            ki = 0
                            for r in range(1, p):
                                for c in range(1, q):
                                    vid = len(verts)
                                    verts.append(pts3[ki].copy())
                                    grid[r][c] = vid
                                    ki += 1
                            ok_2d = True

    if not ok_2d:
        return False, None

    for r in range(p):
        for c in range(q):
            quads.append([grid[r][c], grid[r][c + 1], grid[r + 1][c + 1], grid[r + 1][c]])
    apex_vid = grid[p // 2][q // 2] if (p >= 2 and q >= 2) else None
    return True, apex_vid


def _place_half_cap_conformal(
    verts: list[np.ndarray],
    quads: list[list[int]],
    plane_verts: set[int],
    arc_ids: list[int],
    p_half: int,
    q: int,
    reverse_winding: bool,
    n_sym: np.ndarray,
    d_sym: float,
    V_cap: np.ndarray,
    F_cap: np.ndarray,
    n_slim_iters: int = 10,
) -> tuple[bool, int | None]:
    """Place a p_half x q half-cap on S+ via 2D conformal/SLIM map of the half-cap submesh."""
    m = len(arc_ids) - 1
    assert m == 2 * p_half + q and p_half >= 1 and q >= 1
    if len(F_cap) < 3:
        return False, None
    loops = extract_boundary_loops(F_cap)
    if len(loops) != 1:
        return False, None
    bnd = loops[0]
    segs = _extract_plane_and_arc_segments(V_cap, bnd, n_sym, d_sym)
    pl_segs = [ch for is_pl, ch in segs if is_pl]
    arc_segs = [ch for is_pl, ch in segs if not is_pl]
    if len(pl_segs) != 1 or len(arc_segs) != 1:
        return False, None

    ch_pl = pl_segs[0]    # plane segment on Pi (runs along CCW boundary)
    ch_arc = arc_segs[0]  # semicircular isoline arc (runs along CCW boundary)

    # Orient arc_ids to match the two endpoints of ch_pl on Pi:
    # In half-cap grid[r][c] (r=0 on Pi, c=0..q):
    #   grid[0][0] = arc_ids[0], grid[0][q] = arc_ids[m]
    #   If ch_pl runs from arc_ids[0] -> arc_ids[m], then CCW boundary is:
    #     bottom (r=0, c: 0->q) = ch_pl
    #     right  (c=q, r: 0->p_half) + top (r=p_half, c: q->0) + left (c=0, r: p_half->0) = ch_arc!
    #   If ch_pl runs from arc_ids[m] -> arc_ids[0], swap bottom/top sense (flip c -> q - c)!
    d_fwd = float(np.linalg.norm(V_cap[ch_pl[0]] - verts[arc_ids[0]]) + np.linalg.norm(V_cap[ch_pl[-1]] - verts[arc_ids[-1]]))
    d_rev = float(np.linalg.norm(V_cap[ch_pl[0]] - verts[arc_ids[-1]]) + np.linalg.norm(V_cap[ch_pl[-1]] - verts[arc_ids[0]]))
    flip_c = d_rev < d_fwd

    # Split ch_arc into 3 sub-chains (right, top, left) at corners matching arc_ids[p_half+q] and arc_ids[p_half]!
    if not flip_c:
        pt_c_rt = verts[arc_ids[p_half + q]]  # grid[p_half][q]
        pt_c_lt = verts[arc_ids[p_half]]      # grid[p_half][0]
    else:
        pt_c_rt = verts[arc_ids[p_half]]      # reversed c=q -> grid[p_half][0]
        pt_c_lt = verts[arc_ids[p_half + q]]

    if len(ch_arc) < 4:
        return False, None
    i_rt = int(np.argmin(np.linalg.norm(V_cap[ch_arc[1:-2]] - pt_c_rt[None, :], axis=1))) + 1
    i_lt = int(np.argmin(np.linalg.norm(V_cap[ch_arc[i_rt + 1 : -1]] - pt_c_lt[None, :], axis=1))) + (i_rt + 1) if (i_rt + 1 < len(ch_arc) - 1) else -1
    if not (1 <= i_rt < i_lt <= len(ch_arc) - 2):
        # Fallback: split ch_arc by exact edge-count ratio (p_half : q : p_half)
        ts_arc, _ = _arc_length_params(V_cap[ch_arc], closed=False)
        i_rt = int(np.clip(np.searchsorted(ts_arc, p_half / m), 1, len(ch_arc) - 3))
        i_lt = int(np.clip(np.searchsorted(ts_arc, (p_half + q) / m), i_rt + 1, len(ch_arc) - 2))

    ch_bot = ch_pl
    ch_right = ch_arc[: i_rt + 1]
    ch_top = ch_arc[i_rt : i_lt + 1]
    ch_left = ch_arc[i_lt:]

    mres = map_4sided_disk_patch(V_cap, F_cap, ch_bot, ch_right, ch_top, ch_left, n_slim_iters=n_slim_iters)
    if not mres["valid"]:
        return False, None

    W, H = mres["W"], mres["H"]
    # Sample plane interior (r=0, c=1..q-1) AND interior (r=1..p_half-1, c=1..q-1)
    q_uvs = []
    q_rc = []
    for r in range(0, p_half):
        for c in range(1, q):
            u_val = ((q - c) / q) * W if flip_c else (c / q) * W
            v_val = (r / p_half) * H
            q_uvs.append([u_val, v_val])
            q_rc.append((r, c))

    if q_uvs:
        pts3, hits = pullback_uv_to_3d(mres["V_disk"], mres["F_disk"], mres["uv"], np.asarray(q_uvs, dtype=np.float64))
        if not np.all(hits):
            return False, None
    else:
        pts3 = np.zeros((0, 3), dtype=np.float64)

    grid = [[-1] * (q + 1) for _ in range(p_half + 1)]
    for r in range(p_half + 1):
        grid[r][0] = arc_ids[r]
    for c in range(1, q + 1):
        grid[p_half][c] = arc_ids[p_half + c]
    for r in range(p_half - 1, -1, -1):
        grid[r][q] = arc_ids[p_half + q + (p_half - r)]
    plane_verts.add(grid[0][0])
    plane_verts.add(grid[0][q])

    for (r, c), pt in zip(q_rc, pts3):
        p_use = _project_to_plane(pt, n_sym, d_sym) if r == 0 else pt.copy()
        vid = len(verts)
        verts.append(p_use)
        grid[r][c] = vid
        if r == 0:
            plane_verts.add(vid)

    for r in range(p_half):
        for c in range(q):
            if not reverse_winding:
                quads.append([grid[r][c], grid[r + 1][c], grid[r + 1][c + 1], grid[r][c + 1]])
            else:
                quads.append([grid[r][c + 1], grid[r + 1][c + 1], grid[r + 1][c], grid[r][c]])

    apex_vid = grid[0][q // 2] if q >= 2 else None
    return True, apex_vid


def _place_regular_closed_annulus_conformal(
    verts: list[np.ndarray],
    quads: list[list[int]],
    rim_anchor_verts: set[int],
    top_ids: list[int],
    r_total: int,
    V_ann: np.ndarray,
    F_ann: np.ndarray,
    phi_ann: np.ndarray,
    phi_top: float,
    phi_bot: float,
    is_leaf: bool,
    n_slim_iters: int = 10,
) -> tuple[bool, list[int], np.ndarray]:
    """Cut closed annulus `(V_ann, F_ann)` along 1 spoke, map via seamless periodic SLIM, pull back r x n grid."""
    n = len(top_ids)
    loops = extract_boundary_loops(F_ann)
    if len(loops) != 2 or len(F_ann) < 6:
        return False, [], np.zeros((0, 3))

    # Identify top_loop (phi near phi_top) vs bot_loop (phi near phi_bot)
    p_l0 = float(phi_ann[loops[0]].mean())
    p_l1 = float(phi_ann[loops[1]].mean())
    top_lp, bot_lp = (loops[0], loops[1]) if p_l0 >= p_l1 else (loops[1], loops[0])

    # Anchor spoke at vertex on top_lp closest to top_ids[0]
    v_start = _nearest_loop_vertex(V_ann, top_lp, verts[top_ids[0]])
    cut = cut_annulus_along_spoke(V_ann, F_ann, top_lp, bot_lp, start_top_v=v_start, n_slim_iters=n_slim_iters)
    if not cut["valid"]:
        return False, [], np.zeros((0, 3))

    W, H = cut["W"], cut["H"]
    V_d, F_d, uv_d = cut["V_disk"], cut["F_disk"], cut["uv"]
    ch_top = cut["ch_top"]  # runs x: W -> 0 in CCW rectangle, so ch_top[::-1] runs x: 0 -> W!
    ch_top_fwd = list(reversed(ch_top))
    top_pts_3d = V_d[ch_top_fwd]

    # Locate exact continuous 1D parameter u_top[k] in [0, W) for each existing top_ids[k] along ch_top_fwd!
    top_existing = np.asarray([verts[vi] for vi in top_ids], dtype=np.float64)
    u_top_raw = (project_points_to_polyline_param(top_existing, top_pts_3d, closed=False) * W) % W

    # Verify winding direction of `top_ids` relative to `ch_top_fwd` (x: 0 -> W) using 3D tangent dot products
    # (100% immune to small-n=6 nearest-vertex duplicates!).
    t_exist = np.roll(top_existing, -1, axis=0) - top_existing
    m_exist = 0.5 * (top_existing + np.roll(top_existing, -1, axis=0))
    t_mesh = np.diff(top_pts_3d, axis=0)
    m_mesh = 0.5 * (top_pts_3d[:-1] + top_pts_3d[1:])
    if len(m_mesh) > 0:
        _, nn_m = cKDTree(m_mesh).query(m_exist, k=1)
        dot_dir = float(np.sum(np.einsum("ij,ij->i", t_exist, t_mesh[nn_m])))
        rev_u = dot_dir < 0.0
    else:
        du = (np.roll(u_top_raw, -1) - u_top_raw) % W
        rev_u = int(np.sum((du > 1e-6) & (du < 0.5 * W))) < (n // 2)

    # Smoothly interpolate u from top_ids's actual u_top at j=0 toward uniform spacing across rings
    u_start = u_top_raw[0]
    if not rev_u:
        rel_top = (u_top_raw - u_start) % W
    else:
        rel_top = (u_start - u_top_raw) % W
    rel_top[0] = 0.0

    # Enforce strict monotonicity of rel_top to guard against tiny tip polyline noise
    if np.any(np.diff(rel_top) <= 1e-6 * W):
        rel_top = np.linspace(0.0, W, n, endpoint=False)
    rel_unif = np.linspace(0.0, W, n, endpoint=False)

    # Query all (r_total x n) interior + bottom grid points in ONE vectorized pullback!
    q_uvs = []
    for j in range(1, r_total + 1):
        frac = j / r_total
        # Gentle tangential blend so j=1 stays orthogonal to top_ids (zero sudden shear on r=2 annuli!)
        u_blend = 0.30 * frac
        rel_j = (1.0 - u_blend) * rel_top + u_blend * rel_unif
        u_j = (u_start - rel_j) % W if rev_u else (u_start + rel_j) % W
        v_j = (1.0 - frac) * H
        for k in range(n):
            q_uvs.append([u_j[k], v_j])

    pts3, hits = pullback_uv_to_3d(V_d, F_d, uv_d, np.asarray(q_uvs, dtype=np.float64), periodic_W=W)
    if not np.all(hits):
        return False, [], np.zeros((0, 3))

    # Sanity-check first ring SJ: reject if twisted/inverted (> 1 negative quad in ring 0)
    r1_pts = pts3[:n]
    r0_neg = 0
    for k in range(n):
        kn = (k + 1) % n
        if scaled_jacobian_quad(top_existing[k], r1_pts[k], r1_pts[kn], top_existing[kn]) <= 0.0:
            r0_neg += 1
    if r0_neg > max(1, n // 4):
        return False, [], np.zeros((0, 3))

    # Emit rings & quads preserving exact K3 orientation `[cur[k], nxt[k], nxt[kn], cur[kn]]`
    cur_ids = list(top_ids)
    for j in range(r_total):
        ring_pts = pts3[j * n : (j + 1) * n]
        nxt_ids = []
        for p in ring_pts:
            vid = len(verts)
            verts.append(p.copy())
            if is_leaf and j == 0:
                rim_anchor_verts.add(vid)
            nxt_ids.append(vid)
        for k in range(n):
            kn = (k + 1) % n
            quads.append([cur_ids[k], nxt_ids[k], nxt_ids[kn], cur_ids[kn]])
        cur_ids = nxt_ids

    bot_pts = np.asarray([verts[vi] for vi in cur_ids], dtype=np.float64)
    return True, cur_ids, bot_pts


def _place_regular_half_annulus_conformal(
    verts: list[np.ndarray],
    quads: list[list[int]],
    plane_verts: set[int],
    rim_anchor_verts: set[int],
    top_ids: list[int],
    r_total: int,
    n_sym: np.ndarray,
    d_sym: float,
    V_ann: np.ndarray,
    F_ann: np.ndarray,
    phi_ann: np.ndarray,
    n_slim_iters: int = 10,
) -> tuple[bool, list[int], np.ndarray]:
    """Map an open half-annulus 4-sided disk submesh to [0, W] x [0, H] via MVC+SLIM and pull back r x m grid."""
    m = len(top_ids) - 1
    loops = extract_boundary_loops(F_ann)
    if len(loops) != 1 or len(F_ann) < 4:
        return False, [], np.zeros((0, 3))

    segs = _extract_plane_and_arc_segments(V_ann, loops[0], n_sym, d_sym)
    if len(segs) != 4:
        return False, [], np.zeros((0, 3))
    # Find the two arc segments (top has higher mean phi, bot has lower mean phi)
    arc_idxs = [i for i, (is_pl, _) in enumerate(segs) if not is_pl]
    if len(arc_idxs) != 2:
        return False, [], np.zeros((0, 3))
    i_a0, i_a1 = arc_idxs
    p0 = float(phi_ann[segs[i_a0][1]].mean())
    p1 = float(phi_ann[segs[i_a1][1]].mean())
    i_bot = i_a0 if p0 <= p1 else i_a1
    ch_bot = segs[i_bot][1]
    ch_right = segs[(i_bot + 1) % 4][1]
    ch_top = segs[(i_bot + 2) % 4][1]
    ch_left = segs[(i_bot + 3) % 4][1]

    mres = map_4sided_disk_patch(V_ann, F_ann, ch_bot, ch_right, ch_top, ch_left, n_slim_iters=n_slim_iters)
    if not mres["valid"]:
        return False, [], np.zeros((0, 3))

    W, H = mres["W"], mres["H"]
    # Check whether ch_top[::-1] (running x: 0 -> W) matches top_ids[0] -> top_ids[m]
    p_x0 = V_ann[ch_top[-1]]  # (0, H)
    p_xW = V_ann[ch_top[0]]   # (W, H)
    d_same = float(np.linalg.norm(verts[top_ids[0]] - p_x0) + np.linalg.norm(verts[top_ids[-1]] - p_xW))
    d_flip = float(np.linalg.norm(verts[top_ids[0]] - p_xW) + np.linalg.norm(verts[top_ids[-1]] - p_x0))
    flip_u = d_flip < d_same

    # Match top_ids's exact continuous arc-length parameter along ch_top to avoid shear at j=0
    ch_top_u = list(ch_top) if flip_u else list(reversed(ch_top))
    top_mesh_pts = V_ann[ch_top_u]
    top_existing = np.asarray([verts[vi] for vi in top_ids], dtype=np.float64)
    t_top = project_points_to_polyline_param(top_existing, top_mesh_pts, closed=False)
    t_top[0] = 0.0
    t_top[-1] = 1.0
    if np.any(np.diff(t_top) <= 1e-6):
        t_top = np.linspace(0.0, 1.0, m + 1)
    t_unif = np.linspace(0.0, 1.0, m + 1)

    q_uvs = []
    for j in range(1, r_total + 1):
        frac = j / r_total
        u_blend = 0.30 * frac
        t_j = (1.0 - u_blend) * t_top + u_blend * t_unif
        t_j[0] = 0.0
        t_j[-1] = 1.0
        u_j = (1.0 - t_j) * W if flip_u else t_j * W
        v_j = (1.0 - frac) * H
        for k in range(m + 1):
            q_uvs.append([u_j[k], v_j])

    pts3, hits = pullback_uv_to_3d(mres["V_disk"], mres["F_disk"], mres["uv"], np.asarray(q_uvs, dtype=np.float64))
    if not np.all(hits):
        return False, [], np.zeros((0, 3))

    cur_ids = list(top_ids)
    for j in range(r_total):
        ring_pts = pts3[j * (m + 1) : (j + 1) * (m + 1)]
        nxt_ids = []
        for k, p in enumerate(ring_pts):
            vid = len(verts)
            if k in (0, m):
                verts.append(_project_to_plane(p.copy(), n_sym, d_sym))
                plane_verts.add(vid)
            else:
                verts.append(p.copy())
            if j == 0:
                pass
            nxt_ids.append(vid)
        for k in range(m):
            quads.append([cur_ids[k], nxt_ids[k], nxt_ids[k + 1], cur_ids[k + 1]])
        cur_ids = nxt_ids

    bot_pts = np.asarray([verts[vi] for vi in cur_ids], dtype=np.float64)
    return True, cur_ids, bot_pts


def _place_half_reducer_conformal(
    verts: list[np.ndarray],
    quads: list[list[int]],
    plane_verts: set[int],
    top_ids: list[int],
    m_bot: int,
    r_height: int,
    n_sym: np.ndarray,
    d_sym: float,
    V_ann: np.ndarray,
    F_ann: np.ndarray,
    phi_ann: np.ndarray,
    n_slim_iters: int = 10,
) -> tuple[bool, list[int], np.ndarray]:
    """Place a tiled 4-to-2 half-annulus reducer via 2D conformal/SLIM mapping of the half-annulus submesh."""
    m_top = len(top_ids) - 1
    loops = extract_boundary_loops(F_ann)
    if len(loops) != 1 or len(F_ann) < 4:
        return False, [], np.zeros((0, 3))
    segs = _extract_plane_and_arc_segments(V_ann, loops[0], n_sym, d_sym)
    if len(segs) != 4:
        return False, [], np.zeros((0, 3))
    arc_idxs = [i for i, (is_pl, _) in enumerate(segs) if not is_pl]
    if len(arc_idxs) != 2:
        return False, [], np.zeros((0, 3))
    i_a0, i_a1 = arc_idxs
    i_bot = i_a0 if float(phi_ann[segs[i_a0][1]].mean()) <= float(phi_ann[segs[i_a1][1]].mean()) else i_a1
    ch_bot, ch_right, ch_top, ch_left = (
        segs[i_bot][1], segs[(i_bot + 1) % 4][1], segs[(i_bot + 2) % 4][1], segs[(i_bot + 3) % 4][1],
    )
    mres = map_4sided_disk_patch(V_ann, F_ann, ch_bot, ch_right, ch_top, ch_left, n_slim_iters=n_slim_iters)
    if not mres["valid"]:
        return False, [], np.zeros((0, 3))

    W, H = mres["W"], mres["H"]
    p_x0 = V_ann[ch_top[-1]]
    p_xW = V_ann[ch_top[0]]
    flip_u = (
        float(np.linalg.norm(verts[top_ids[0]] - p_xW) + np.linalg.norm(verts[top_ids[-1]] - p_x0))
        < float(np.linalg.norm(verts[top_ids[0]] - p_x0) + np.linalg.norm(verts[top_ids[-1]] - p_xW))
    )

    expanding = m_bot > m_top
    m_hi, m_lo = (m_bot, m_top) if expanding else (m_top, m_bot)
    patch = _build_tiled_half_reducer_patch(m_hi, m_lo, r_height)

    # Side chains in patch: s0 (m_hi), s1 (r_height), s2 (m_lo), s3 (r_height) CCW!
    if not expanding:
        top_chain = list(patch.side_chains[0])                  # top_ids[0..m_top]
        right_chain = list(patch.side_chains[1])                # top[-1] -> bot[-1]
        bot_chain = list(reversed(patch.side_chains[2]))        # bot[0..m_bot]
        left_chain = list(reversed(patch.side_chains[3]))       # top[0] -> bot[0]
    else:
        top_chain = list(patch.side_chains[2])                  # top_ids[0..m_top]
        right_chain = list(patch.side_chains[3])                # top[-1] -> bot[-1]
        bot_chain = list(reversed(patch.side_chains[0]))        # bot[0..m_bot]
        left_chain = list(reversed(patch.side_chains[1]))       # top[0] -> bot[0]

    # Map the 4 boundary chains of `patch` strictly onto [0, W] x [0, H]
    fixed_map: dict[int, np.ndarray] = {}
    for k, lv in enumerate(top_chain):
        t = k / m_top
        fixed_map[lv] = np.array([(1.0 - t) * W if flip_u else t * W, H], dtype=np.float64)
    for k, lv in enumerate(bot_chain):
        t = k / m_bot
        fixed_map[lv] = np.array([(1.0 - t) * W if flip_u else t * W, 0.0], dtype=np.float64)
    for k, lv in enumerate(left_chain):
        t = k / r_height
        fixed_map[lv] = np.array([W if flip_u else 0.0, (1.0 - t) * H], dtype=np.float64)
    for k, lv in enumerate(right_chain):
        t = k / r_height
        fixed_map[lv] = np.array([0.0 if flip_u else W, (1.0 - t) * H], dtype=np.float64)

    fixed_vids = sorted(fixed_map.keys())
    fixed_uv = np.asarray([fixed_map[lv] for lv in fixed_vids], dtype=np.float64)
    quad_uv = map_quad_pattern_in_domain(len(patch.uv), patch.faces, fixed_vids, fixed_uv)

    pts3, hits = pullback_uv_to_3d(mres["V_disk"], mres["F_disk"], mres["uv"], quad_uv)
    if not np.all(hits):
        return False, [], np.zeros((0, 3))

    loc_plane_set = set(left_chain) | set(right_chain)
    local_to_global: dict[int, int] = {}
    for lv, gv in zip(top_chain, top_ids):
        local_to_global[lv] = gv
    bot_ids: list[int] = []
    for lv in bot_chain:
        if lv in local_to_global:
            bot_ids.append(local_to_global[lv])
        else:
            p_use = _project_to_plane(pts3[lv], n_sym, d_sym) if lv in loc_plane_set else pts3[lv].copy()
            gid = len(verts); verts.append(p_use)
            local_to_global[lv] = gid
            bot_ids.append(gid)
            if lv in loc_plane_set:
                plane_verts.add(gid)
    for lv in range(len(pts3)):
        if lv not in local_to_global:
            p_use = _project_to_plane(pts3[lv], n_sym, d_sym) if lv in loc_plane_set else pts3[lv].copy()
            gid = len(verts); verts.append(p_use)
            local_to_global[lv] = gid
            if lv in loc_plane_set:
                plane_verts.add(gid)

    fwd_pair = (top_chain[0], top_chain[1])
    has_fwd = any((f[i], f[(i + 1) % len(f)]) == fwd_pair for f in patch.faces for i in range(len(f)))
    for f in patch.faces:
        ordered = list(reversed(f)) if has_fwd else list(f)
        quads.append([local_to_global[v] for v in ordered])
    return True, bot_ids, np.asarray([verts[vi] for vi in bot_ids], dtype=np.float64)


def _place_closed_reducer_conformal(
    verts: list[np.ndarray],
    quads: list[list[int]],
    top_ids: list[int],
    n_bot: int,
    r_height: int,
    V_ann: np.ndarray,
    F_ann: np.ndarray,
    phi_ann: np.ndarray,
    n_slim_iters: int = 10,
) -> tuple[bool, list[int], np.ndarray]:
    """Place a closed annulus reducer (`bridge/search.py` annulus_reduced) via 2D periodic conformal/SLIM map."""
    n_top = len(top_ids)
    loops = extract_boundary_loops(F_ann)
    if len(loops) != 2 or len(F_ann) < 6:
        return False, [], np.zeros((0, 3))
    top_lp, bot_lp = (loops[0], loops[1]) if float(phi_ann[loops[0]].mean()) >= float(phi_ann[loops[1]].mean()) else (loops[1], loops[0])
    v_start = _nearest_loop_vertex(V_ann, top_lp, verts[top_ids[0]])
    cut = cut_annulus_along_spoke(V_ann, F_ann, top_lp, bot_lp, start_top_v=v_start, n_slim_iters=n_slim_iters)
    if not cut["valid"]:
        return False, [], np.zeros((0, 3))

    res = search_bridge_pattern("annulus", [n_top, n_bot], target_rings=max(2, r_height))
    if not (res.accepted and res.patch is not None and res.patch.n_tris == 0):
        return False, [], np.zeros((0, 3))
    patch = res.patch
    out_local = patch.side_chains[0]
    in_local = patch.side_chains[1]
    W, H = cut["W"], cut["H"]

    # Determine direction of top_ids along [0, W]
    ch_top_fwd = list(reversed(cut["ch_top"]))
    top_pts_3d = cut["V_disk"][ch_top_fwd]
    ts_mesh, _ = _arc_length_params(top_pts_3d, closed=False)
    _, nn_t = cKDTree(top_pts_3d).query(np.asarray([verts[vi] for vi in top_ids], dtype=np.float64), k=1)
    u_raw = ts_mesh[nn_t] * W
    du = (np.roll(u_raw, -1) - u_raw) % W
    rev_u = int(np.sum(du < 0.5 * W)) < (n_top // 2)

    # Convert patch's polar UV (r in [r_in, r_out], theta in [0, 2*pi)) directly into periodic [0, W] x [0, H]!
    p_uv = np.asarray(patch.uv, dtype=np.float64)
    p_r = np.linalg.norm(p_uv, axis=1)
    p_th = np.arctan2(p_uv[:, 1], p_uv[:, 0]) % (2.0 * math.pi)
    r_in = float(p_r[in_local].mean())
    r_out = float(p_r[out_local].mean())
    th0 = float(p_th[out_local[0]])
    # Check whether out_local runs CCW or CW in patch.uv
    dth_out = (p_th[out_local[1]] - p_th[out_local[0]]) % (2.0 * math.pi)
    out_ccw = dth_out < math.pi

    rel_th = ((p_th - th0) % (2.0 * math.pi)) if out_ccw else ((th0 - p_th) % (2.0 * math.pi))
    u_q = ((u_raw[0] - (rel_th / (2.0 * math.pi)) * W) % W) if rev_u else ((u_raw[0] + (rel_th / (2.0 * math.pi)) * W) % W)
    v_q = np.clip((p_r - r_in) / max(r_out - r_in, 1e-6), 0.0, 1.0) * H
    # Snap exact boundary chains onto y=H and y=0
    v_q[out_local] = H
    v_q[in_local] = 0.0

    pts3, hits = pullback_uv_to_3d(cut["V_disk"], cut["F_disk"], cut["uv"], np.column_stack([u_q, v_q]), periodic_W=W)
    if not np.all(hits):
        return False, [], np.zeros((0, 3))

    local_to_global: dict[int, int] = {}
    for lv, gv in zip(out_local, top_ids):
        local_to_global[lv] = gv
    bot_ids: list[int] = []
    for lv in in_local:
        gid = len(verts); verts.append(pts3[lv].copy())
        local_to_global[lv] = gid
        bot_ids.append(gid)
    for lv in range(len(pts3)):
        if lv not in local_to_global:
            gid = len(verts); verts.append(pts3[lv].copy())
            local_to_global[lv] = gid

    out_pair = (out_local[0], out_local[1])
    has_fwd = any((f[i], f[(i + 1) % len(f)]) == out_pair for f in patch.faces for i in range(len(f)))
    for f in patch.faces:
        ordered = list(reversed(f)) if has_fwd else list(f)
        quads.append([local_to_global[v] for v in ordered])
    return True, bot_ids, np.asarray([verts[vi] for vi in bot_ids], dtype=np.float64)


def _conformal_reposition_pants_patch(
    verts: list[np.ndarray],
    pants_quads: list[list[int]],
    fixed_child_ids: set[int],
    plane_verts: set[int],
    kind: str,
    ids_a: list[int],
    ids_b: list[int] | None,
    bot_ids: list[int],
    start_a: int,
    start_b: int,
    bh: int,
    n_sym: np.ndarray | None,
    d_sym: float,
    V_p: np.ndarray,
    F_p: np.ndarray,
    phi_p: np.ndarray,
    n_slim_iters: int = 10,
) -> bool:
    """Reposition ALL interior & bottom vertices of a saddle/pants quad patch `(bridge + 1 transition ring)`
    using a bijective 2D conformal/SLIM map of the cut-open pants surface submesh `(V_p, F_p)`!

    Modifies `verts[vi]` in-place for every vertex in `pants_quads` NOT in `fixed_child_ids`
    (so neighbouring child boundaries stay 100% EXACT and shared!).
    """
    if len(F_p) < 6 or not pants_quads:
        return False

    loops = extract_boundary_loops(F_p)

    # Collect unique local vertices of the quad patch and build local quad connectivity
    q_vids = sorted({v for q in pants_quads for v in q})
    g2l = {gv: i for i, gv in enumerate(q_vids)}
    l_quads = [[g2l[v] for v in q] for q in pants_quads]
    n_ql = len(q_vids)

    # Build boundary loops of the local quad patch (ordered CCW with interior on LEFT!)
    q_dir: set[tuple[int, int]] = set()
    for q in l_quads:
        for k in range(4):
            q_dir.add((q[k], q[(k + 1) % 4]))
    q_nxt: dict[int, list[int]] = {}
    for u, v in q_dir:
        if (v, u) not in q_dir:
            q_nxt.setdefault(u, []).append(v)

    def _trace_quad_bnd_loops() -> list[list[int]]:
        vis: set[tuple[int, int]] = set()
        out = []
        for u0, tgs in q_nxt.items():
            for v0 in tgs:
                if (u0, v0) in vis:
                    continue
                lp = [u0]
                vis.add((u0, v0))
                cur = v0
                while cur != u0:
                    lp.append(cur)
                    cands = [w for w in q_nxt.get(cur, []) if (cur, w) not in vis]
                    if not cands:
                        break
                    vis.add((cur, cands[0]))
                    cur = cands[0]
                if cur == u0 and len(lp) >= 3:
                    out.append(lp)
        return out

    # Step 1: Cut `(V_p, F_p)` to a topological disk (0 cuts for on_plane, 1 for mirror_pair/closed_to_open, 2 for full)
    # Track exact corresponding corner pairs `(mesh_corner_vid, quad_corner_vid)` so EVERY boundary segment
    # maps 1-to-1 topologically with ZERO ambiguity across duplicated cut spokes!
    mesh_cut_pairs_all: list[list[tuple[int, int]]] = []
    q_cut_pairs_all: list[list[tuple[int, int]]] = []

    if kind == "on_plane":
        if len(loops) != 1 or n_sym is None:
            return False
        V_disk, F_disk = V_p, F_p
        q_loops = _trace_quad_bnd_loops()
        if len(q_loops) != 1:
            return False
        q_bnd = q_loops[0]
        l_quads_cut = l_quads
        n_ql_cut = n_ql
        orig_of_q = list(range(n_ql))
    else:
        need_loops = 2 if kind in ("mirror_pair", "closed_to_open") else 3
        if len(loops) != need_loops:
            return False

        def _loop_dist_to_pts(lp: list[int], target_pts: np.ndarray) -> float:
            d, _ = cKDTree(V_p[lp]).query(target_pts, k=1)
            return float(np.mean(d))

        pts_a_arr = np.asarray([verts[v] for v in ids_a], dtype=np.float64)
        pts_p_arr = np.asarray([verts[v] for v in bot_ids], dtype=np.float64)

        if need_loops == 2:
            d0a = _loop_dist_to_pts(loops[0], pts_a_arr)
            d1a = _loop_dist_to_pts(loops[1], pts_a_arr)
            lp_a, lp_out = (loops[0], loops[1]) if d0a <= d1a else (loops[1], loops[0])
            na = len(ids_a)
            ka_mid = (start_a + bh + max(1, (na - bh) // 2)) % na
            va_surf = _nearest_loop_vertex(V_p, lp_a, verts[ids_a[ka_mid]])
            out_targets = set(lp_out)
            if n_sym is not None:
                pl_out = {v for v in lp_out if abs(float(V_p[v] @ n_sym) - d_sym) < 2e-4}
                cand_t = out_targets - pl_out
                if cand_t:
                    out_targets = cand_t
            forb = (set(lp_a) - {va_surf}) | (set(lp_out) - out_targets)
            spoke_a = find_interior_shortest_path(V_p, F_p, va_surf, out_targets, forbidden_verts=forb)
            if spoke_a is None or len(spoke_a) < 2:
                return False
            V_disk, F_disk, mesh_cut_pairs_all = slit_mesh_along_paths(V_p, F_p, [spoke_a])
            cut_g_starts = [ids_a[ka_mid]]
            cut_target_3d = [V_p[spoke_a[-1]]]
        else:
            assert ids_b is not None
            pts_b_arr = np.asarray([verts[v] for v in ids_b], dtype=np.float64)
            import itertools
            best_perm = None
            best_cost = 1e18
            for perm in itertools.permutations(range(3)):
                c = (
                    _loop_dist_to_pts(loops[perm[0]], pts_a_arr)
                    + _loop_dist_to_pts(loops[perm[1]], pts_b_arr)
                    + _loop_dist_to_pts(loops[perm[2]], pts_p_arr)
                )
                if c < best_cost:
                    best_cost = c
                    best_perm = perm
            assert best_perm is not None
            lp_a, lp_b, lp_p = loops[best_perm[0]], loops[best_perm[1]], loops[best_perm[2]]
            na, nb = len(ids_a), len(ids_b)
            ka_mid = (start_a + bh + max(1, (na - bh) // 2)) % na
            kb_mid = (start_b + bh + max(1, (nb - bh) // 2)) % nb
            va_surf = _nearest_loop_vertex(V_p, lp_a, verts[ids_a[ka_mid]])
            vb_surf = _nearest_loop_vertex(V_p, lp_b, verts[ids_b[kb_mid]])

            forb_a = (set(lp_a) - {va_surf}) | set(lp_b)
            spoke_a = find_interior_shortest_path(V_p, F_p, va_surf, set(lp_p), forbidden_verts=forb_a)
            if spoke_a is None or len(spoke_a) < 2:
                return False
            forb_b = (set(lp_b) - {vb_surf}) | set(lp_a) | set(spoke_a)
            spoke_b = find_interior_shortest_path(V_p, F_p, vb_surf, set(lp_p) - {spoke_a[-1]}, forbidden_verts=forb_b)
            if spoke_b is None or len(spoke_b) < 2:
                return False

            V_disk, F_disk, mesh_cut_pairs_all = slit_mesh_along_paths(V_p, F_p, [spoke_a, spoke_b])
            cut_g_starts = [ids_a[ka_mid], ids_b[kb_mid]]
            cut_target_3d = [V_p[spoke_a[-1]], V_p[spoke_b[-1]]]

        # Slit LOCAL QUAD PATCH along shortest quad edge path(s) from cut_g_starts to the SPECIFIC
        # vertex in `bot_l_set` closest to `cut_target_3d[k]` (zero artificial twist across pants!)
        bot_l_list = [g2l[gv] for gv in bot_ids]
        bot_l_set = set(bot_l_list)
        q_adj: list[list[int]] = [[] for _ in range(n_ql)]
        for q in l_quads:
            for k in range(4):
                u, v = q[k], q[(k + 1) % 4]
                if v not in q_adj[u]:
                    q_adj[u].append(v)
                if u not in q_adj[v]:
                    q_adj[v].append(u)

        q_paths: list[list[int]] = []
        used_qv: set[int] = set()
        for gs, tgt_pt3 in zip(cut_g_starts, cut_target_3d):
            s_l = g2l[gs]
            # Rank candidate bottom vertices by 3D proximity to `tgt_pt3` (avoid plane endpoints if interior exists)
            cand_bot = [bl for bl in bot_l_list if bl not in used_qv and bl != s_l]
            if n_sym is not None:
                cand_non_pl = [bl for bl in cand_bot if q_vids[bl] not in plane_verts]
                if cand_non_pl:
                    cand_bot = cand_non_pl
            cand_bot.sort(key=lambda bl: float(np.linalg.norm(verts[q_vids[bl]] - tgt_pt3)))
            if not cand_bot:
                return False
            target_set = set(cand_bot[: min(2, len(cand_bot))])

            from collections import deque
            found_p = None
            for t_set_try in (target_set, set(cand_bot)):
                dq = deque([[s_l]])
                vis_q = {s_l}
                while dq:
                    pth = dq.popleft()
                    u = pth[-1]
                    if u != s_l and u in t_set_try and u not in used_qv:
                        found_p = pth
                        break
                    for nb in q_adj[u]:
                        if nb not in vis_q and nb not in used_qv:
                            if nb not in bot_l_set and q_vids[nb] in fixed_child_ids:
                                continue
                            if nb in bot_l_set and nb not in t_set_try:
                                continue
                            vis_q.add(nb)
                            dq.append(pth + [nb])
                if found_p is not None:
                    break
            if found_p is None:
                return False
            q_paths.append(found_p)
            used_qv.update(found_p)

        l_quads_cut = [list(q) for q in l_quads]
        orig_of_q = list(range(n_ql))
        n_ql_cut = n_ql
        for qp in q_paths:
            q_he: dict[tuple[int, int], int] = {}
            for qi, q in enumerate(l_quads_cut):
                for k in range(4):
                    q_he[(q[k], q[(k + 1) % 4])] = qi
            cut_e = set()
            for i in range(len(qp) - 1):
                u, v = qp[i], qp[i + 1]
                cut_e.add((u, v) if u < v else (v, u))
            rmap = {}
            qp_pairs: list[tuple[int, int]] = []
            for pv in qp:
                rmap[pv] = n_ql_cut
                orig_of_q.append(orig_of_q[pv])
                qp_pairs.append((pv, n_ql_cut))
                n_ql_cut += 1
            q_cut_pairs_all.append(qp_pairs)
            for idx_p, pv in enumerate(qp):
                seeds = []
                if idx_p < len(qp) - 1 and (qp[idx_p + 1], pv) in q_he:
                    seeds.append(q_he[(qp[idx_p + 1], pv)])
                if idx_p > 0 and (pv, qp[idx_p - 1]) in q_he:
                    seeds.append(q_he[(pv, qp[idx_p - 1])])
                rfaces: set[int] = set()
                st = list(seeds)
                while st:
                    qi = st.pop()
                    if qi in rfaces:
                        continue
                    rfaces.add(qi)
                    q = l_quads_cut[qi]
                    pos = q.index(pv)
                    vp = q[(pos - 1) % 4]
                    vn = q[(pos + 1) % 4]
                    e1 = (pv, vp) if pv < vp else (vp, pv)
                    e2 = (pv, vn) if pv < vn else (vn, pv)
                    if e1 not in cut_e and (pv, vp) in q_he and q_he[(pv, vp)] not in rfaces:
                        st.append(q_he[(pv, vp)])
                    if e2 not in cut_e and (vn, pv) in q_he and q_he[(vn, pv)] not in rfaces:
                        st.append(q_he[(vn, pv)])
                nv = rmap[pv]
                for qi in rfaces:
                    for slot in range(4):
                        if l_quads_cut[qi][slot] == pv:
                            l_quads_cut[qi][slot] = nv

        q_dir2: set[tuple[int, int]] = set()
        for q in l_quads_cut:
            for k in range(4):
                q_dir2.add((q[k], q[(k + 1) % 4]))
        q_nxt = {}
        for u, v in q_dir2:
            if (v, u) not in q_dir2:
                q_nxt.setdefault(u, []).append(v)
        q_loops = _trace_quad_bnd_loops()
        if len(q_loops) != 1:
            return False
        q_bnd = q_loops[0]

    # Step 2: Map cut-open surface disk `(V_disk, F_disk)` onto the unit circle by exact arc length (MVC + SLIM!)
    V_d, F_d = split_boundary_spanning_triangles(V_disk, F_disk)
    d_loops2 = extract_boundary_loops(F_d)
    if len(d_loops2) != 1:
        return False
    mesh_bnd = d_loops2[0]
    info_d = submesh_euler_and_manifold(F_d)
    if info_d["euler"] != 1 or info_d["n_nm"] != 0:
        return False

    pts_mb = V_d[mesh_bnd]
    ts_mb, tot_mb = _arc_length_params(pts_mb, closed=True)
    if tot_mb < 1e-6:
        return False
    ang_mb = 2.0 * math.pi * ts_mb
    bnd_uv_m = np.column_stack([np.cos(ang_mb), np.sin(ang_mb)])
    mb_pos = {v: i for i, v in enumerate(mesh_bnd)}

    mres = map_disk_to_convex_domain(V_d, F_d, mesh_bnd, bnd_uv_m, n_slim_iters=n_slim_iters)
    if mres["n_flips"] > 0:
        return False

    # Determine whether `l_quads` has the SAME 3D face normal orientation as `F_p` (critical so left/right
    # cut banks match without mirroring the quad patch inside-out!).
    fc_p = V_p[F_p].mean(axis=1)
    fn_p = np.cross(V_p[F_p[:, 1]] - V_p[F_p[:, 0]], V_p[F_p[:, 2]] - V_p[F_p[:, 0]])
    fn_p /= np.maximum(np.linalg.norm(fn_p, axis=1, keepdims=True), 1e-12)
    q_arr_loc = np.asarray(pants_quads, dtype=np.int64)
    Vp_all = np.asarray([verts[v] for v in q_vids], dtype=np.float64)
    ql_arr = np.asarray(l_quads, dtype=np.int64)
    qc_p = Vp_all[ql_arr].mean(axis=1)
    qn_p = (
        np.cross(Vp_all[ql_arr[:, 1]] - Vp_all[ql_arr[:, 0]], Vp_all[ql_arr[:, 2]] - Vp_all[ql_arr[:, 0]])
        + np.cross(Vp_all[ql_arr[:, 2]] - Vp_all[ql_arr[:, 0]], Vp_all[ql_arr[:, 3]] - Vp_all[ql_arr[:, 0]])
    )
    qn_p /= np.maximum(np.linalg.norm(qn_p, axis=1, keepdims=True), 1e-12)
    _, nn_fn = cKDTree(fc_p).query(qc_p, k=1)
    same_orient = float(np.median(np.einsum("ij,ij->i", qn_p, fn_p[nn_fn]))) >= 0.0

    # Step 3: Exact 1-to-1 topological boundary segment mapping from `q_bnd` onto `mesh_bnd` (ZERO cut-spoke confusion!)
    # Collect corresponding corner pairs `(m_corner_vid, q_corner_vid)` in cyclic order around `mesh_bnd`!
    corner_pairs: list[tuple[int, int]] = []
    if kind == "on_plane":
        assert ids_b is not None
        # 6 corners on symmetry plane Pi: endpoints of ids_a, ids_b, and bot_ids
        q_plane_corners_g = [ids_a[0], ids_a[-1], ids_b[0], ids_b[-1], bot_ids[0], bot_ids[-1]]
        seen_q = set()
        for gv in q_plane_corners_g:
            ql = g2l[gv]
            if ql in seen_q or ql not in q_bnd:
                continue
            seen_q.add(ql)
            mv = _nearest_loop_vertex(V_d, mesh_bnd, verts[gv])
            corner_pairs.append((mv, ql))
    else:
        # Exact cut-spoke corner pairs from `mesh_cut_pairs_all` and `q_cut_pairs_all`!
        # If `l_quads` has opposite face winding from `F_p`, its LEFT bank is `F_p`'s RIGHT bank -> swap (qL, qR)!
        for mp, qp in zip(mesh_cut_pairs_all, q_cut_pairs_all):
            mL0, mR0 = mp[0]
            mLk, mRk = mp[-1]
            qL0, qR0 = qp[0]
            qLk, qRk = qp[-1]
            if same_orient:
                corner_pairs.extend([(mL0, qL0), (mLk, qLk), (mRk, qRk), (mR0, qR0)])
            else:
                corner_pairs.extend([(mL0, qR0), (mLk, qRk), (mRk, qLk), (mR0, qL0)])
        # For mirror_pair / closed_to_open, also anchor endpoints of bot_ids on symmetry plane Pi
        # so the plane segment aligns cleanly!
        if kind in ("mirror_pair", "closed_to_open"):
            for gv in (bot_ids[0], bot_ids[-1]):
                ql = g2l[gv]
                if ql in q_bnd and all(qc != ql for _, qc in corner_pairs):
                    mv = _nearest_loop_vertex(V_d, mesh_bnd, verts[gv])
                    if all(mc != mv for mc, _ in corner_pairs):
                        corner_pairs.append((mv, ql))
            if kind == "closed_to_open" and ids_b is not None:
                for gv in (ids_b[0], ids_b[-1]):
                    ql = g2l[gv]
                    if ql in q_bnd and all(qc != ql for _, qc in corner_pairs):
                        mv = _nearest_loop_vertex(V_d, mesh_bnd, verts[gv])
                        if all(mc != mv for mc, _ in corner_pairs):
                            corner_pairs.append((mv, ql))

    # Filter & sort corners strictly by cyclic index along `mesh_bnd`
    corner_pairs = [(mc, qc) for mc, qc in corner_pairs if mc in mb_pos and qc in q_bnd]
    if len(corner_pairs) < 3:
        return False
    # Deduplicate mesh corners & quad corners
    uniq_cp: list[tuple[int, int]] = []
    seen_m, seen_q = set(), set()
    for mc, qc in sorted(corner_pairs, key=lambda x: mb_pos[x[0]]):
        if mc not in seen_m and qc not in seen_q:
            seen_m.add(mc); seen_q.add(qc)
            uniq_cp.append((mc, qc))
    if len(uniq_cp) < 3:
        return False

    # Orient `q_bnd` to match `F_p`'s exact CCW orientation (NEVER mirror the quad patch inside-out!):
    q_bnd_ord = list(q_bnd) if same_orient else list(reversed(q_bnd))
    q_pos_ord = {v: i for i, v in enumerate(q_bnd_ord)}
    q_idxs = [q_pos_ord[qc] for _, qc in uniq_cp]
    nq = len(q_bnd_ord)
    ord_span = sum((q_idxs[(k + 1) % len(q_idxs)] - q_idxs[k]) % nq for k in range(len(q_idxs)))
    if ord_span != nq:
        return False

    # Map each topological boundary segment k (from corner k to corner k+1) onto its EXACT angular span on `mesh_bnd`!
    q_ang_map: dict[int, float] = {}
    n_seg = len(uniq_cp)
    for k in range(n_seg):
        mc0, qc0 = uniq_cp[k]
        mc1, qc1 = uniq_cp[(k + 1) % n_seg]
        a0 = float(ang_mb[mb_pos[mc0]])
        a1 = float(ang_mb[mb_pos[mc1]])
        d_ang = (a1 - a0) % (2.0 * math.pi)
        if d_ang < 1e-8:
            d_ang = 2.0 * math.pi / n_seg
        q_chain = _oriented_chain_between(q_bnd_ord, qc0, qc1)
        m_q = len(q_chain) - 1
        if m_q < 1:
            return False
        # Use 3D arc-length spacing if endpoints are distinct & segment is long, else uniform step spacing
        q_pts = np.asarray([verts[q_vids[orig_of_q[qv]]] for qv in q_chain], dtype=np.float64)
        ts_q, l_q = _arc_length_params(q_pts, closed=False)
        ts_u = np.linspace(0.0, 1.0, m_q + 1)
        # If segment is a fixed child curve, preserve its actual 3D arc-length parameterization;
        # if it's a cut spoke or free bottom arc, blend smoothly with uniform spacing!
        all_child = all(q_vids[orig_of_q[qv]] in fixed_child_ids for qv in q_chain)
        ts_use = ts_q if (all_child and l_q > 1e-5) else (0.5 * ts_q + 0.5 * ts_u if l_q > 1e-5 else ts_u)
        for i in range(m_q):
            q_ang_map[q_chain[i]] = (a0 + float(ts_use[i]) * d_ang) % (2.0 * math.pi)

    if len(q_ang_map) != len(q_bnd_ord):
        return False
    q_ang_final = np.array([q_ang_map[qv] for qv in q_bnd_ord], dtype=np.float64)

    # Interpolate STRICTLY along the inscribed polygon edges of `bnd_uv_m` so every boundary point
    # lies exactly on d(Phi(T)) (zero chord overhang outside the triangulated 2D polygon!).
    ang_cl = np.append(ang_mb, 2.0 * math.pi)
    uv_cl = np.vstack([bnd_uv_m, bnd_uv_m[0:1]])
    q_bnd_uv = np.column_stack([
        np.interp(q_ang_final, ang_cl, uv_cl[:, 0]),
        np.interp(q_ang_final, ang_cl, uv_cl[:, 1]),
    ])

    # Step 4: Solve harmonic quad Laplacian inside convex polygon & pull EVERY interior/free vertex back to 3D!
    quad_uv = map_quad_pattern_in_domain(n_ql_cut, l_quads_cut, q_bnd_ord, q_bnd_uv)
    pts3_all, hits = pullback_uv_to_3d(V_d, F_d, mres["uv"], quad_uv)
    if not np.all(hits):
        return False

    # Average duplicated cut-path copies back to their unique global vertex ID, updating ONLY non-child vertices!
    acc_p: dict[int, list[np.ndarray]] = {}
    for l_cut_i in range(n_ql_cut):
        gv = q_vids[orig_of_q[l_cut_i]]
        if gv in fixed_child_ids:
            continue
        acc_p.setdefault(gv, []).append(pts3_all[l_cut_i])

    cand_pos: dict[int, np.ndarray] = {}
    for gv, plist in acc_p.items():
        p_new = np.mean(plist, axis=0)
        if gv in plane_verts and n_sym is not None:
            p_new = _project_to_plane(p_new, n_sym, d_sym)
        cand_pos[gv] = p_new.copy()

    # Quality & orientation verification: never overwrite a clean saddle bridge with a folded/degraded one!
    sjs_old = [scaled_jacobian_quad(verts[q[0]], verts[q[1]], verts[q[2]], verts[q[3]]) for q in pants_quads]
    sjs_new = [
        scaled_jacobian_quad(
            cand_pos.get(q[0], verts[q[0]]),
            cand_pos.get(q[1], verts[q[1]]),
            cand_pos.get(q[2], verts[q[2]]),
            cand_pos.get(q[3], verts[q[3]]),
        )
        for q in pants_quads
    ]
    neg_old = sum(s <= 0.0 for s in sjs_old)
    neg_new = sum(s <= 0.0 for s in sjs_new)
    mean_old = float(np.mean(sjs_old))
    mean_new = float(np.mean(sjs_new))
    if neg_new > max(neg_old + 1, 2) or (mean_new < mean_old - 0.08 and neg_new > 0):
        return False

    for gv, p_new in cand_pos.items():
        verts[gv] = p_new
    return True


# ---------------------------------------------------------------------------
# Core K4 Assembly Pipeline
# ---------------------------------------------------------------------------

def _assemble_k4_mesh(
    lg: LayoutGraph,
    sol: QuantisationSolution,
    *,
    use_conformal: bool = True,
    use_global_relax: bool = True,
    sizing_eval_fn: Any = None,
    handle_cut_pairs: list[dict[str, Any]] | None = None,
    n_slim_iters: int = 10,
) -> dict[str, Any]:
    """Assemble the quantised quad mesh from `(lg, sol)` using 2D conformal patches + global Shape-Up relax."""
    assert lg.md_work is not None and lg.md_full is not None and lg.phi is not None
    md_w = lg.md_work
    md_full = lg.md_full
    phi = lg.phi
    n_sym = lg.sym_normal
    d_sym = lg.sym_offset
    projector_w = SurfaceProjector(md_w.Vn, md_w.F)

    vert_area = np.zeros(len(md_w.Vn), dtype=np.float64)
    for k in range(3):
        np.add.at(vert_area, md_w.F[:, k], md_w.FA / 3.0)

    # Map handle-cut leaf IDs -> their cut-pair metadata (if genus > 0 cut mode)
    hcut_by_nid: dict[int, tuple[dict[str, Any], str]] = {}
    if handle_cut_pairs:
        for hc in handle_cut_pairs:
            hcut_by_nid[hc["nid_pos"]] = (hc, "pos")
            hcut_by_nid[hc["nid_neg"]] = (hc, "neg")

    # 1. Precompute branch harmonic ring levels (same calibrated quantiles as K3, with clean saddle breathing room)
    def _branch_ring_levels(nid: int, n_rings_needed: int) -> list[float]:
        br = lg.branches[nid]
        nd = lg.nodes[nid]
        phi_top = br.phi_hi
        phi_bot = br.phi_lo
        span = phi_top - phi_bot
        if n_rings_needed <= 0:
            return []
        if span < 1e-4:
            return [0.5 * (phi_top + phi_bot)] * n_rings_needed

        m_hi = min(0.08 * span, 0.020) if br.is_leaf else min(0.06 * span, 0.012)
        # Leave slightly more breathing room above saddle when conformal pants patch is enabled
        m_lo = min(0.10 * span, 0.018) if (nd.parent is not None and use_conformal) else min(0.06 * span, 0.012)
        hi_l = max(phi_bot + 0.12 * span, phi_top - m_hi)
        lo_l = min(phi_top - 0.12 * span, phi_bot + m_lo)
        if hi_l <= lo_l:
            hi_l = phi_top - 0.15 * span
            lo_l = phi_bot + 0.15 * span

        q_end = 0.82 if (nd.parent is None and not lg.is_open_sink) else (0.90 if (nd.parent is not None and use_conformal) else 0.96)
        b_verts = [v for v in nd.verts if phi_bot < phi[v] < phi_top]
        if len(b_verts) >= max(8, n_rings_needed * 2):
            bp = np.array([phi[v] for v in b_verts], dtype=np.float64)
            bw = np.array([vert_area[v] for v in b_verts], dtype=np.float64)
            order = np.argsort(-bp)
            bp_s = bp[order]
            cdf = np.cumsum(bw[order])
            cdf /= max(float(cdf[-1]), 1e-12)
            q_start = 0.14 if br.is_leaf else 0.04
            qs = np.linspace(q_start, q_end, n_rings_needed) if n_rings_needed > 1 else np.array([0.5 * (q_start + q_end)])
            levels = [float(np.clip(np.interp(q, cdf, bp_s), lo_l, hi_l)) for q in qs]
            for k in range(1, len(levels)):
                if levels[k] >= levels[k - 1] - 1e-5:
                    levels[k] = max(lo_l, levels[k - 1] - max(1e-4, 0.3 * (levels[k - 1] - lo_l) / max(n_rings_needed - k, 1)))
            return levels
        return np.linspace(hi_l, lo_l, n_rings_needed).tolist()

    # Pre-plan all branch boundary levels so we slice `md_w` ONCE for ALL 2D conformal patches!
    branch_levels: dict[int, list[float]] = {}
    slice_levels_set: set[float] = set()
    for nid, br in lg.branches.items():
        rr = sol.r_rings[nid]
        if br.is_leaf:
            if nid in hcut_by_nid:
                # Handle cut starts directly at the boundary loop (phi=1.0); need `rr` levels below it
                lvs = _branch_ring_levels(nid, rr)
                branch_levels[nid] = lvs
                if lvs:
                    slice_levels_set.add(lvs[-1])
            else:
                lvs = _branch_ring_levels(nid, rr + 1)
                branch_levels[nid] = lvs
                if len(lvs) >= 1:
                    slice_levels_set.add(lvs[0])   # cap boundary
                if len(lvs) >= 2:
                    slice_levels_set.add(lvs[-1])  # branch bottom
                # If reducer on leaf with buffer ring, also slice at ring 1 and reducer bottom!
                nt, nb = sol.n_top[nid], sol.n_bot[nid]
                if nt != nb and rr >= 3 and len(lvs) >= 4:
                    slice_levels_set.add(lvs[1])
                    r_red = min(len(lvs) - 2, 2 if abs(nt - nb) <= 4 else min(3, len(lvs) - 2))
                    r_red = max(2, r_red) if len(lvs) - 2 >= 2 else len(lvs) - 2
                    slice_levels_set.add(lvs[1 + r_red])
        else:
            lvs = _branch_ring_levels(nid, rr)
            branch_levels[nid] = lvs
            if len(lvs) >= 1:
                slice_levels_set.add(lvs[0])       # bottom of pants patch (ring 1 below saddle!)
                slice_levels_set.add(lvs[-1])      # bottom of branch
            nt, nb = sol.n_top[nid], sol.n_bot[nid]
            if nt != nb and len(lvs) >= 3:
                rem = len(lvs) - 1
                r_red = min(rem, 2 if abs(nt - nb) <= 4 else min(3, rem))
                r_red = max(2, r_red) if rem >= 2 else rem
                slice_levels_set.add(lvs[r_red])

    if use_conformal and slice_levels_set:
        V_sl, F_sl, phi_sl = slice_mesh_at_levels(md_w.Vn, md_w.F, phi, sorted(slice_levels_set))
        f_phi_sl = phi_sl[F_sl].mean(axis=1)
        f_cent_sl = V_sl[F_sl].mean(axis=1)
        f_nbrs_sl = _build_face_adjacency(F_sl)
        claimed_sl = np.zeros(len(F_sl), dtype=bool)
        f_tree_sl = cKDTree(f_cent_sl)
    else:
        V_sl = F_sl = phi_sl = f_phi_sl = f_cent_sl = f_nbrs_sl = claimed_sl = f_tree_sl = None

    def _claim_submesh_band(
        phi_lo: float,
        phi_hi: float,
        seed_pts: np.ndarray,
        only_unclaimed: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Extract & claim the connected submesh of `(V_sl, F_sl)` inside `(phi_lo, phi_hi)` near `seed_pts`."""
        assert F_sl is not None and f_phi_sl is not None and claimed_sl is not None and f_nbrs_sl is not None
        allowed = (f_phi_sl > phi_lo) & (f_phi_sl < phi_hi)
        if only_unclaimed:
            allowed &= (~claimed_sl)
        cand_f = np.where(allowed)[0]
        if len(cand_f) == 0:
            return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), np.zeros(0), np.zeros(0, dtype=np.int64)
        # Seed from nearest allowed faces to `seed_pts`
        c_tree = cKDTree(f_cent_sl[cand_f])
        _, nn = c_tree.query(np.atleast_2d(seed_pts), k=1)
        seeds = [int(cand_f[int(i)]) for i in np.unique(nn)]
        comp = _flood_face_component(f_nbrs_sl, allowed, seeds)
        if len(comp) == 0:
            return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), np.zeros(0), np.zeros(0, dtype=np.int64)
        claimed_sl[comp] = True
        Vs, Fs, used = compact_submesh(V_sl, F_sl[comp], keep_largest_face_comp=True)
        return Vs, Fs, phi_sl[used].copy(), comp

    verts: list[np.ndarray] = []
    quads: list[list[int]] = []
    plane_verts: set[int] = set()
    pinned_verts: set[int] = set()
    rim_anchor_verts: set[int] = set()
    saddle_pole_indices: list[int] = []
    reducer_events: list[dict[str, Any]] = []
    patch_stats = {
        "cap_2d": 0, "cap_fb": 0,
        "annulus_2d": 0, "annulus_fb": 0,
        "reducer_2d": 0, "reducer_fb": 0,
        "saddle_2d": 0, "saddle_fb": 0,
    }

    # Pre-create shared vertex IDs for each handle-cut pair so alpha_k^+ and alpha_k^- weld EXACTLY!
    hcut_shared_ids: dict[int, list[int]] = {}
    if handle_cut_pairs:
        for hc in handle_cut_pairs:
            ci = hc["cut_index"]
            n_cut = sol.n_top[hc["nid_pos"]]
            assert n_cut == sol.n_top[hc["nid_neg"]], (
                f"MILP failed to match handle cut {ci} counts: {n_cut} != {sol.n_top[hc['nid_neg']]}"
            )
            pts_c = resample_closed_loop(hc["loop_pts_norm"], n_cut)
            ids_c = []
            for p in pts_c:
                ids_c.append(len(verts))
                verts.append(p.copy())
            hcut_shared_ids[ci] = ids_c

    def _add_ring_verts(pts: np.ndarray, is_open_arc: bool, is_rim_anchor: bool = False) -> list[int]:
        ids = []
        last_i = len(pts) - 1
        for i, p in enumerate(pts):
            vid = len(verts)
            if is_open_arc and i in (0, last_i) and n_sym is not None:
                verts.append(_project_to_plane(p.copy(), n_sym, d_sym))
                plane_verts.add(vid)
            else:
                verts.append(p.copy())
            if is_rim_anchor:
                rim_anchor_verts.add(vid)
            ids.append(vid)
        return ids

    def _extract_ring_pts(
        nid: int,
        lv: float,
        n_edges: int,
        is_open_arc: bool,
        fallback_pts: np.ndarray | None = None,
        align_prev: np.ndarray | None = None,
    ) -> np.ndarray:
        sv = lg.subtree_verts[nid]
        sc = lg.subtree_cents[nid]
        polys = extract_isolines_at_level(md_w.Vn, md_w.F, phi, float(lv))
        lp = _select_isoline_for_branch(
            polys, sv, sc, is_open_arc,
            sym_normal=n_sym if lg.is_half else None, sym_offset=d_sym,
        )
        if lp is not None and _polyline_length(lp, not is_open_arc) >= 1e-4:
            if align_prev is not None and ((len(align_prev) - 1 if is_open_arc else len(align_prev)) == n_edges):
                return _resample_arc_aligned_to_prev(
                    align_prev, lp, is_open_arc, n_sym if lg.is_half else None, d_sym, uniform_blend=0.72,
                )
            if is_open_arc:
                return resample_open_arc(lp, n_edges, n_sym, d_sym)
            return resample_closed_loop(lp, n_edges)
        if fallback_pts is not None:
            return resample_open_arc(fallback_pts, n_edges, n_sym, d_sym) if is_open_arc else resample_closed_loop(fallback_pts, n_edges)
        br = lg.branches[nid]
        c = np.asarray(br.landmark_pos_norm if br.landmark_pos_norm else sc, dtype=np.float64)
        _, n_f, _ = projector_w.project(c[None, :])
        nv = n_f[0]
        if is_open_arc and n_sym is not None:
            c = _project_to_plane(c, n_sym, d_sym)
            t2 = np.cross(nv, n_sym); t2n = float(np.linalg.norm(t2))
            t2 = t2 / t2n if t2n > 1e-8 else np.array([0.0, 1.0, 0.0])
            ang = np.linspace(0.0, math.pi, n_edges + 1)
            pts = c[None, :] + 0.020 * (np.sin(ang)[:, None] * n_sym + np.cos(ang)[:, None] * t2)
            pts[0] = _project_to_plane(pts[0], n_sym, d_sym)
            pts[-1] = _project_to_plane(pts[-1], n_sym, d_sym)
            return pts
        h_v = np.array([1.0, 0.0, 0.0]) if abs(nv[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        t1 = np.cross(h_v, nv); t1 /= max(float(np.linalg.norm(t1)), 1e-12)
        t2 = np.cross(nv, t1)
        ang = np.linspace(0.0, 2.0 * math.pi, n_edges, endpoint=False)
        return c[None, :] + 0.020 * (np.cos(ang)[:, None] * t1 + np.sin(ang)[:, None] * t2)

    def _emit_regular_tube_fallback(
        top_ids: list[int],
        top_pts: np.ndarray,
        rings_pts: list[np.ndarray],
        is_open_arc: bool,
        rim_ring_idx: int = -1,
    ) -> tuple[list[int], np.ndarray]:
        cur_ids, cur_pts = top_ids, top_pts
        n_edges = len(cur_ids) - 1 if is_open_arc else len(cur_ids)
        for r_i, nxt_raw in enumerate(rings_pts):
            if is_open_arc:
                d_same = float(np.linalg.norm(cur_pts[0] - nxt_raw[0]) + np.linalg.norm(cur_pts[-1] - nxt_raw[-1]))
                d_flip = float(np.linalg.norm(cur_pts[0] - nxt_raw[-1]) + np.linalg.norm(cur_pts[-1] - nxt_raw[0]))
                nxt_pts = nxt_raw[::-1].copy() if d_flip < d_same else nxt_raw
            else:
                nxt_pts = _align_loop_phase(cur_pts, nxt_raw)
            nxt_ids = _add_ring_verts(nxt_pts, is_open_arc, is_rim_anchor=(r_i == rim_ring_idx))
            if is_open_arc:
                for k in range(n_edges):
                    quads.append([cur_ids[k], nxt_ids[k], nxt_ids[k + 1], cur_ids[k + 1]])
            else:
                for k in range(n_edges):
                    kn = (k + 1) % n_edges
                    quads.append([cur_ids[k], nxt_ids[k], nxt_ids[kn], cur_ids[kn]])
            cur_ids, cur_pts = nxt_ids, nxt_pts
        return cur_ids, cur_pts

    def _emit_annulus_band(
        nid: int,
        top_ids: list[int],
        top_pts: np.ndarray,
        phi_hi_band: float,
        levels_band: list[float],
        n_edges: int,
        is_open_arc: bool,
        is_leaf_start: bool,
    ) -> tuple[list[int], np.ndarray]:
        """Emit a regular annulus/half-annulus band via 2D conformal/SLIM map (or clean fallback)."""
        r_b = len(levels_band)
        if r_b <= 0:
            return top_ids, top_pts
        if use_conformal and V_sl is not None:
            phi_lo_band = levels_band[-1]
            Va, Fa, pa, _ = _claim_submesh_band(phi_lo_band, phi_hi_band, top_pts)
            if len(Fa) >= 4:
                if is_open_arc and n_sym is not None:
                    ok, bids, bpts = _place_regular_half_annulus_conformal(
                        verts, quads, plane_verts, rim_anchor_verts, top_ids, r_b,
                        n_sym, d_sym, Va, Fa, pa, n_slim_iters=n_slim_iters,
                    )
                    if ok:
                        if is_leaf_start:
                            # Mark ring 0 (first emitted ring right outside cap) as rim anchor
                            # Its vertices are the first (m+1) vertices emitted after top_ids!
                            m_e = len(top_ids) - 1
                            r0_start = len(verts) - r_b * (m_e + 1)
                            for vi in range(r0_start, r0_start + m_e + 1):
                                rim_anchor_verts.add(vi)
                        patch_stats["annulus_2d"] += 1
                        return bids, bpts
                else:
                    ok, bids, bpts = _place_regular_closed_annulus_conformal(
                        verts, quads, rim_anchor_verts, top_ids, r_b,
                        Va, Fa, pa, phi_hi_band, phi_lo_band, is_leaf=is_leaf_start, n_slim_iters=n_slim_iters,
                    )
                    if ok:
                        patch_stats["annulus_2d"] += 1
                        return bids, bpts
            patch_stats["annulus_fb"] += 1

        rings = []
        prev_p = top_pts
        for lv in levels_band:
            rp = _extract_ring_pts(nid, lv, n_edges, is_open_arc, fallback_pts=prev_p, align_prev=prev_p)
            rings.append(rp)
            prev_p = rp
        return _emit_regular_tube_fallback(top_ids, top_pts, rings, is_open_arc, rim_ring_idx=(0 if is_leaf_start else -1))

    def _emit_branch_body(
        nid: int,
        top_ids: list[int],
        top_pts: np.ndarray,
        phi_start: float,
        levels: list[float],
        n_top: int,
        n_bot: int,
        is_open_arc: bool,
        is_leaf: bool,
    ) -> tuple[list[int], np.ndarray]:
        r_total = len(levels)
        if r_total <= 0:
            return top_ids, top_pts

        if n_top == n_bot:
            return _emit_annulus_band(nid, top_ids, top_pts, phi_start, levels, n_top, is_open_arc, is_leaf_start=is_leaf)

        # Reducer fires on this branch!
        cur_ids, cur_pts = top_ids, top_pts
        cur_phi = phi_start
        start_idx = 0
        if is_leaf and r_total >= 3:
            cur_ids, cur_pts = _emit_annulus_band(
                nid, cur_ids, cur_pts, cur_phi, [levels[0]], n_top, is_open_arc, is_leaf_start=True,
            )
            cur_phi = levels[0]
            start_idx = 1

        rem_levels = levels[start_idx:]
        r_red = min(len(rem_levels), 2 if abs(n_top - n_bot) <= 4 else min(3, len(rem_levels)))
        r_red = max(2, r_red) if len(rem_levels) >= 2 else len(rem_levels)
        bot_red_lv = rem_levels[r_red - 1]

        ok_red_2d = False
        if use_conformal and V_sl is not None:
            Vr, Fr, pr, _ = _claim_submesh_band(bot_red_lv, cur_phi, cur_pts)
            if len(Fr) >= 4:
                if is_open_arc and n_sym is not None:
                    ok_r, r_ids, r_pts = _place_half_reducer_conformal(
                        verts, quads, plane_verts, cur_ids, n_bot, max(2, r_red),
                        n_sym, d_sym, Vr, Fr, pr, n_slim_iters=n_slim_iters,
                    )
                else:
                    ok_r, r_ids, r_pts = _place_closed_reducer_conformal(
                        verts, quads, cur_ids, n_bot, max(2, r_red), Vr, Fr, pr, n_slim_iters=n_slim_iters,
                    )
                if ok_r:
                    ok_red_2d, cur_ids, cur_pts = True, r_ids, r_pts
            if ok_red_2d:
                patch_stats["reducer_2d"] += 1
            else:
                patch_stats["reducer_fb"] += 1

        if not ok_red_2d:
            bot_red_pts = _extract_ring_pts(nid, bot_red_lv, n_bot, is_open_arc, fallback_pts=cur_pts)
            if is_open_arc:
                assert n_sym is not None
                d_same = float(np.linalg.norm(cur_pts[0] - bot_red_pts[0]) + np.linalg.norm(cur_pts[-1] - bot_red_pts[-1]))
                d_flip = float(np.linalg.norm(cur_pts[0] - bot_red_pts[-1]) + np.linalg.norm(cur_pts[-1] - bot_red_pts[0]))
                if d_flip < d_same:
                    bot_red_pts = bot_red_pts[::-1].copy()
                cur_ids, cur_pts = _emit_half_annulus_reducer(
                    verts, quads, plane_verts, cur_ids, cur_pts, bot_red_pts,
                    r_height=max(2, r_red), ref_Vn=md_w.Vn, ref_F=md_w.F, normal=n_sym, offset=d_sym,
                )
            else:
                cur_ids, cur_pts = _emit_closed_annulus_reducer(
                    verts, quads, cur_ids, cur_pts, bot_red_pts,
                    r_height=max(2, r_red), ref_Vn=md_w.Vn, ref_F=md_w.F,
                )

        reducer_events.append({
            "node_id": nid, "is_open_arc": is_open_arc,
            "n_top": n_top, "n_bot": n_bot, "r_red": r_red, "conformal": ok_red_2d,
        })

        tail_levels = rem_levels[r_red:]
        if tail_levels:
            cur_ids, cur_pts = _emit_annulus_band(
                nid, cur_ids, cur_pts, bot_red_lv, tail_levels, n_bot, is_open_arc, is_leaf_start=False,
            )
        return cur_ids, cur_pts

    # Track each node's bottom phi level for pants submesh extraction
    node_bot_phi: dict[int, float] = {}

    def _build_subtree(nid: int) -> tuple[list[int], np.ndarray]:
        br = lg.branches[nid]
        nt = sol.n_top[nid]
        nb = sol.n_bot[nid]
        rr = sol.r_rings[nid]
        lvs = branch_levels[nid]

        if br.is_leaf:
            # Special case: genus-cut open handle leaf (shares exact vertex IDs across cut pair, NO cap!)
            if nid in hcut_by_nid:
                hc, side_tag = hcut_by_nid[nid]
                shared = hcut_shared_ids[hc["cut_index"]]
                # Check cyclic orientation against first interior ring so outward normal matches!
                r0_pts_ref = _extract_ring_pts(nid, lvs[0], nt, False)
                p_fwd = np.asarray([verts[vi] for vi in shared], dtype=np.float64)
                # Pick orientation (fwd vs rev) whose tangent aligns with r0_pts_ref (which has phi > level on LEFT)
                t_r0 = np.roll(r0_pts_ref, -1, axis=0) - r0_pts_ref
                t_fwd = np.roll(p_fwd, -1, axis=0) - p_fwd
                # Nearest-segment dot product vote
                m_r0 = 0.5 * (r0_pts_ref + np.roll(r0_pts_ref, -1, axis=0))
                m_f = 0.5 * (p_fwd + np.roll(p_fwd, -1, axis=0))
                _, nn_m = cKDTree(m_r0).query(m_f, k=1)
                dot_vote = float(np.sum(np.einsum("ij,ij->i", t_fwd, t_r0[nn_m])))
                top_ids = list(shared) if dot_vote >= 0.0 else list(reversed(shared))
                top_pts = np.asarray([verts[vi] for vi in top_ids], dtype=np.float64)
                node_bot_phi[nid] = lvs[-1] if lvs else 0.5
                return _emit_branch_body(
                    nid, top_ids, top_pts, phi_start=1.01, levels=lvs,
                    n_top=nt, n_bot=nb, is_open_arc=False, is_leaf=False,
                )

            # Standard landmark leaf: cap + branch body
            top_lv = lvs[0]
            top_pts = _extract_ring_pts(nid, top_lv, nt, br.is_open_arc)
            top_ids = _add_ring_verts(top_pts, br.is_open_arc, is_rim_anchor=False)
            cap_p, cap_q = sol.cap_dims[f"leaf_{nid}"]
            apex_np = np.asarray(br.landmark_pos_norm, dtype=np.float64) if br.landmark_pos_norm else None

            cap_ok = False
            ap_v: int | None = None
            if use_conformal and V_sl is not None:
                seed_cap = apex_np if apex_np is not None else top_pts.mean(axis=0)
                Vc, Fc, _, _ = _claim_submesh_band(top_lv, 1.05, seed_cap)
                if len(Fc) >= 3:
                    if br.is_open_arc and n_sym is not None:
                        cap_ok, ap_v = _place_half_cap_conformal(
                            verts, quads, plane_verts, top_ids, p_half=cap_p, q=cap_q,
                            reverse_winding=False, n_sym=n_sym, d_sym=d_sym,
                            V_cap=Vc, F_cap=Fc, n_slim_iters=n_slim_iters,
                        )
                    else:
                        cap_ok, ap_v = _place_full_cap_conformal(
                            verts, quads, top_ids, p=cap_p, q=cap_q, reverse_winding=False,
                            V_cap=Vc, F_cap=Fc, n_slim_iters=n_slim_iters,
                        )
                if cap_ok:
                    patch_stats["cap_2d"] += 1
                else:
                    patch_stats["cap_fb"] += 1

            if not cap_ok:
                if br.is_open_arc:
                    ap_v = _emit_half_cap(
                        verts, quads, plane_verts, top_ids, p_half=cap_p, q=cap_q,
                        reverse_winding=False, normal=n_sym, offset=d_sym,
                        apex_pos_norm=apex_np, projector=projector_w,
                    )
                else:
                    ap_v = _emit_full_cap(
                        verts, quads, top_ids, p=cap_p, q=cap_q,
                        reverse_winding=False, apex_pos_norm=apex_np, projector=projector_w,
                    )
            if ap_v is not None:
                pinned_verts.add(ap_v)

            node_bot_phi[nid] = lvs[-1] if len(lvs) > 1 else top_lv
            return _emit_branch_body(
                nid, top_ids, top_pts, phi_start=top_lv, levels=lvs[1:],
                n_top=nt, n_bot=nb, is_open_arc=br.is_open_arc, is_leaf=True,
            )

        # Internal saddle node: build children first, then saddle/pants patch, then remaining parent branch!
        sd = lg.saddles[nid]
        bw = sol.bridge_w[nid]
        bh = sol.bridge_h[nid]
        sad_pos = np.asarray(sd.saddle_pos_norm, dtype=np.float64)

        ids_b_opt: list[int] | None = None
        sa = sb = 0

        if sd.kind in ("full_binary", "off_plane"):
            ca, cb = sd.children[0], sd.children[1]
            ids_a, pts_a = _build_subtree(ca)
            ids_b, pts_b = _build_subtree(cb)
            ids_b_opt = ids_b
            sa, sb = _pick_seam_starts_closed_closed(pts_a, pts_b, bh, sad_pos)
            q_start_idx = len(quads)
            merged_ids, poles = _emit_full_saddle_bridge(
                verts, quads, ids_a, ids_b, start_a=sa, start_b=sb, w=bw, h=bh,
                saddle_pos=sad_pos, projector=projector_w,
            )
            saddle_pole_indices.extend(poles)
            fixed_ch = set(ids_a) | set(ids_b)
            max_ch_phi = max(node_bot_phi[ca], node_bot_phi[cb])
        elif sd.kind == "mirror_pair":
            assert n_sym is not None
            ca = sd.children[0]
            ids_a, pts_a = _build_subtree(ca)
            sa = _pick_seam_start_mirror_pair(pts_a, bh, n_sym, d_sym, sad_pos)
            q_start_idx = len(quads)
            merged_ids, poles = _emit_mirror_pair_bridge(
                verts, quads, plane_verts, ids_a, start_a=sa, w_half=bw, h=bh,
                normal=n_sym, offset=d_sym, saddle_pos=sad_pos, projector=projector_w,
            )
            saddle_pole_indices.extend(poles)
            fixed_ch = set(ids_a)
            max_ch_phi = node_bot_phi[ca]
        elif sd.kind == "on_plane":
            assert n_sym is not None
            ca, cb = sd.children[0], sd.children[1]
            ids_a, pts_a = _build_subtree(ca)
            ids_b, pts_b = _build_subtree(cb)
            ids_b_opt = ids_b
            q_start_idx = len(quads)
            merged_ids, poles = _emit_on_plane_bridge(
                verts, quads, plane_verts, ids_a, ids_b, w=bw, h_half=bh,
                normal=n_sym, offset=d_sym, saddle_pos=sad_pos, projector=projector_w,
            )
            saddle_pole_indices.extend(poles)
            fixed_ch = set(ids_a) | set(ids_b)
            max_ch_phi = max(node_bot_phi[ca], node_bot_phi[cb])
        elif sd.kind == "closed_to_open":
            ca, cb = sd.children[0], sd.children[1]
            ids_a, pts_a = _build_subtree(ca)
            ids_b, pts_b = _build_subtree(cb)
            ids_b_opt = ids_b
            sa, sb = _pick_seam_starts_closed_open(pts_a, pts_b, bh, sad_pos)
            q_start_idx = len(quads)
            merged_ids, poles = _emit_closed_to_open_bridge(
                verts, quads, ids_a, ids_b, start_a=sa, start_b=sb, w=bw, h=bh,
                saddle_pos=sad_pos, projector=projector_w,
            )
            saddle_pole_indices.extend(poles)
            fixed_ch = set(ids_a) | set(ids_b)
            max_ch_phi = max(node_bot_phi[ca], node_bot_phi[cb])
        else:
            raise ValueError(f"Unknown saddle kind {sd.kind}")

        merged_pts = np.asarray([verts[vi] for vi in merged_ids], dtype=np.float64)

        # If we have at least 1 regular transition ring before any reducer (i.e., n_top == n_bot OR rr >= 3),
        # pair the saddle bridge + ring 0 into ONE 2D conformal pants patch spanning child_bots -> lvs[0]!
        can_pants_ring = (len(lvs) >= 1) and ((nt == nb) or (rr >= 3))
        if use_conformal and can_pants_ring and V_sl is not None:
            lv_p_bot = lvs[0]
            p_bot_raw = _extract_ring_pts(nid, lv_p_bot, nt, br.is_open_arc, fallback_pts=merged_pts, align_prev=merged_pts)
            p_bot_ids, _ = _emit_regular_tube_fallback(merged_ids, merged_pts, [p_bot_raw], br.is_open_arc)
            pants_quads = quads[q_start_idx:]

            # Claim unclaimed pants submesh strictly above lv_p_bot touching the saddle!
            Vp, Fp, phip, _ = _claim_submesh_band(lv_p_bot, max_ch_phi + 0.02, sad_pos, only_unclaimed=True)
            ok_sad = False
            if len(Fp) >= 6:
                ok_sad = _conformal_reposition_pants_patch(
                    verts, pants_quads, fixed_ch, plane_verts,
                    sd.kind, ids_a, ids_b_opt, p_bot_ids, sa, sb, bh,
                    n_sym, d_sym, Vp, Fp, phip, n_slim_iters=n_slim_iters,
                )
            if ok_sad:
                patch_stats["saddle_2d"] += 1
            else:
                patch_stats["saddle_fb"] += 1

            p_bot_pts = np.asarray([verts[vi] for vi in p_bot_ids], dtype=np.float64)
            node_bot_phi[nid] = lvs[-1] if lvs else lv_p_bot
            if len(lvs) > 1:
                return _emit_branch_body(
                    nid, p_bot_ids, p_bot_pts, phi_start=lv_p_bot, levels=lvs[1:],
                    n_top=nt, n_bot=nb, is_open_arc=br.is_open_arc, is_leaf=False,
                )
            return p_bot_ids, p_bot_pts

        # Fallback path when use_conformal=False or rr==2 with reducer
        if use_conformal:
            patch_stats["saddle_fb"] += 1
        node_bot_phi[nid] = lvs[-1] if lvs else br.phi_lo
        return _emit_branch_body(
            nid, merged_ids, merged_pts, phi_start=br.phi_hi, levels=lvs,
            n_top=nt, n_bot=nb, is_open_arc=br.is_open_arc, is_leaf=False,
        )

    bot_ids, _ = _build_subtree(lg.root_id)

    # Cap closed far-field sink (leave open on open-back scans like helen_bust)
    if not lg.is_open_sink:
        cap_p, cap_q = sol.cap_dims[f"sink_{lg.root_id}"]
        sink_cap_spec = next(c for c in lg.caps if c.is_sink)
        sink_ap = np.asarray(sink_cap_spec.apex_pos_norm, dtype=np.float64) if sink_cap_spec.apex_pos_norm else None
        root_bot_lv = node_bot_phi.get(lg.root_id, 0.15)
        sink_ok = False
        if use_conformal and V_sl is not None:
            seed_sk = sink_ap if sink_ap is not None else np.asarray([verts[vi] for vi in bot_ids]).mean(axis=0)
            Vs, Fs, _, _ = _claim_submesh_band(-0.05, root_bot_lv + 1e-4, seed_sk, only_unclaimed=True)
            if len(Fs) >= 3:
                if lg.branches[lg.root_id].is_open_arc and n_sym is not None:
                    sink_ok, _ = _place_half_cap_conformal(
                        verts, quads, plane_verts, bot_ids, p_half=cap_p, q=cap_q,
                        reverse_winding=True, n_sym=n_sym, d_sym=d_sym,
                        V_cap=Vs, F_cap=Fs, n_slim_iters=n_slim_iters,
                    )
                else:
                    sink_ok, _ = _place_full_cap_conformal(
                        verts, quads, bot_ids, p=cap_p, q=cap_q, reverse_winding=True,
                        V_cap=Vs, F_cap=Fs, n_slim_iters=n_slim_iters,
                    )
            if sink_ok:
                patch_stats["cap_2d"] += 1
            else:
                patch_stats["cap_fb"] += 1
        if not sink_ok:
            if lg.branches[lg.root_id].is_open_arc:
                _emit_half_cap(
                    verts, quads, plane_verts, bot_ids, p_half=cap_p, q=cap_q,
                    reverse_winding=True, normal=n_sym, offset=d_sym,
                    apex_pos_norm=sink_ap, projector=projector_w,
                )
            else:
                _emit_full_cap(
                    verts, quads, bot_ids, p=cap_p, q=cap_q,
                    reverse_winding=True, apex_pos_norm=sink_ap, projector=projector_w,
                )

    V_work_raw = np.asarray(verts, dtype=np.float64)

    # 2. Mirror/weld & Step 2 Pure-Tangential Area-Equalized Conformal Shape-Up + Strict Untangle
    if lg.is_half:
        assert n_sym is not None
        # Snap half-mesh onto md_w to get reliable outward half-mesh normals BEFORE mirroring
        V_half_snap, N_half_snap, _ = projector_w.project(V_work_raw)
        for pv in plane_verts:
            V_half_snap[pv] = _project_to_plane(V_half_snap[pv], n_sym, d_sym)

        V_full_init, quads_full, plane_full = mirror_and_weld_half_mesh(
            V_half_snap, quads, plane_verts, n_sym, d_sym,
        )

        # Build exact mirror pairs `(i_pos, i_neg)`, mirrored normal hints (prevents thin-shell back-wall snap!),
        # and mirrored rim_anchor_verts so BOTH sides keep closed landmark loops!
        mir_pairs: list[tuple[int, int]] = []
        mir_of: dict[int, int] = {}
        n_full_hints = np.zeros_like(V_full_init)
        n_full_hints[: len(V_half_snap)] = N_half_snap
        nxt_idx = len(V_half_snap)
        for i in range(len(V_half_snap)):
            if i in plane_verts:
                mir_of[i] = i
            else:
                mir_of[i] = nxt_idx
                mir_pairs.append((i, nxt_idx))
                nh = N_half_snap[i]
                n_full_hints[nxt_idx] = nh - 2.0 * float(nh @ n_sym) * n_sym
                nxt_idx += 1

        rim_full_set = set(rim_anchor_verts)
        if lg.mode == "exact_mirror":
            for rv in list(rim_anchor_verts):
                rim_full_set.add(mir_of[rv])
        # Initial same-side projection onto md_full gives accurate starting positions on both sides!
        proj_full = SurfaceProjector(md_full.Vn, md_full.F)
        if lg.mode == "topo_mirror":
            V_full_proj, N_full_proj = project_same_side(
                V_full_init, n_full_hints, md_full.Vn, md_full.F, proj_full,
            )
            # On topo_mirror (asymmetric left side like armadillo's hand / lincoln's cheek), ONLY anchor
            # mirrored S- rim vertices whose reflection was already within 0.014 of md_full!
            # Far-shifted asymmetric limbs stay free to slide onto the true surface during ridge refit!
            for rv in list(rim_anchor_verts):
                mv = mir_of[rv]
                if mv != rv and float(np.linalg.norm(V_full_proj[mv] - V_full_init[mv])) <= 0.014:
                    rim_full_set.add(mv)
        else:
            V_full_proj = V_full_init
            N_full_proj = n_full_hints

        if not use_global_relax:
            # Step 1 ONLY ablation: raw 2D conformal pullback -> mirror & same-side snap
            V_norm_opt = V_full_proj
        elif lg.mode == "exact_mirror":
            rim_full_init = {vi: V_full_proj[vi].copy() for vi in rim_full_set}
            V_norm_opt = relax_and_untangle_quad_mesh(
                V_full_proj, quads_full, md_full.Vn, md_full.F,
                pinned_verts=set(),
                rim_anchor_verts=rim_full_set,
                rim_init_pos=rim_full_init,
                rim_max_drift=0.009,
                plane_verts=plane_full,
                mir_pairs=mir_pairs,
                normal_hints=N_full_proj,
                sym_normal=n_sym, sym_offset=d_sym,
                enforce_exact_mirror=True,
                sizing_vertex_fn=sizing_eval_fn,
                n_shape_iters=104, size_blend=0.36,
            )
        else:
            # topo_mirror: full-mesh tangential Shape-Up + same-side projection + strict untangle
            rim_full_init = {vi: V_full_proj[vi].copy() for vi in rim_full_set}
            V_norm_opt = relax_and_untangle_quad_mesh(
                V_full_proj, quads_full, md_full.Vn, md_full.F,
                pinned_verts=set(),
                rim_anchor_verts=rim_full_set,
                rim_init_pos=rim_full_init,
                rim_max_drift=0.009,
                normal_hints=N_full_proj,
                enforce_exact_mirror=False,
                sizing_vertex_fn=sizing_eval_fn,
                n_shape_iters=104, size_blend=0.36,
            )
    else:
        quads_full = quads
        plane_full = set()
        rim_init_work = {vi: V_work_raw[vi].copy() for vi in rim_anchor_verts}
        if not use_global_relax:
            V_norm_opt, _, _ = SurfaceProjector(md_full.Vn, md_full.F).project(V_work_raw)
        else:
            V_norm_opt = relax_and_untangle_quad_mesh(
                V_work_raw, quads_full, md_full.Vn, md_full.F,
                pinned_verts=set(),
                rim_anchor_verts=rim_anchor_verts,
                rim_init_pos=rim_init_work,
                rim_max_drift=0.009,
                enforce_exact_mirror=False,
                sizing_vertex_fn=sizing_eval_fn,
                n_shape_iters=104, size_blend=0.36,
            )

    V_world = V_norm_opt * md_full.diag + md_full.center[None, :]
    metrics = analyze_poly_mesh(V_world, quads_full)
    weld_rep = verify_welded_mesh(V_world, quads_full)

    sym_err_med = sym_err_p95 = 0.0
    if n_sym is not None and len(V_norm_opt) > 0:
        sgn = V_norm_opt @ n_sym - d_sym
        V_ref = V_norm_opt - 2.0 * sgn[:, None] * n_sym[None, :]
        d_sym_v, _ = cKDTree(V_norm_opt).query(V_ref, k=1)
        sym_err_med = float(np.median(d_sym_v))
        sym_err_p95 = float(np.percentile(d_sym_v, 95.0))

    uniq_e: set[tuple[int, int]] = set()
    for q in quads_full:
        for k in range(4):
            a, b = q[k], q[(k + 1) % 4]
            uniq_e.add((a, b) if a < b else (b, a))
    if uniq_e:
        e_arr = np.array(list(uniq_e), dtype=np.int64)
        elens = np.linalg.norm(V_norm_opt[e_arr[:, 0]] - V_norm_opt[e_arr[:, 1]], axis=1)
        edge_len_mean = float(np.mean(elens))
        edge_len_cv = float(np.std(elens) / max(edge_len_mean, 1e-12))
    else:
        edge_len_mean = edge_len_cv = 0.0

    n_2d = patch_stats["cap_2d"] + patch_stats["annulus_2d"] + patch_stats["reducer_2d"] + patch_stats["saddle_2d"]
    n_fb = patch_stats["cap_fb"] + patch_stats["annulus_fb"] + patch_stats["reducer_fb"] + patch_stats["saddle_fb"]
    patch_stats["total_2d"] = n_2d
    patch_stats["total_fb"] = n_fb
    patch_stats["conformal_share"] = round(n_2d / max(n_2d + n_fb, 1), 4)

    return {
        "status": "ok",
        "V_world": V_world,
        "V_norm": V_norm_opt,
        "quads": quads_full,
        "metrics": metrics,
        "weld_report": weld_rep,
        "symmetry_mode": lg.mode,
        "symmetry_err_med_norm": round(sym_err_med, 7),
        "symmetry_err_p95_norm": round(sym_err_p95, 7),
        "edge_len_mean_norm": round(edge_len_mean, 6),
        "edge_len_cv": round(edge_len_cv, 4),
        "plane_verts_full": sorted(plane_full),
        "reducer_events": reducer_events,
        "patch_stats": patch_stats,
    }


# ---------------------------------------------------------------------------
# Public Entry Point: FYM-K4 Conformal Ring Mesher v3
# ---------------------------------------------------------------------------

def emit_conformal_ring_mesh(
    md: MeshData,
    fields: dict[str, Any],
    landmarks: list[Landmark],
    sym: dict[str, Any],
    *,
    budget_tris: int = 5000,
    symmetry_mode: str = "auto",
    reducer_pole_weight: float = 0.24,
    use_conformal: bool = True,
    use_global_relax: bool = True,
    use_sizing: bool = True,
    handle_genus: bool = True,
    use_colour_landmarks: bool = False,
    raw_mesh_path: str | Path | None = None,
    precomputed_layout: LayoutGraph | None = None,
    precomputed_sizing: dict[str, Any] | None = None,
    precomputed_genus_cut: dict[str, Any] | None = None,
    n_slim_iters: int = 10,
) -> dict[str, Any]:
    """Run complete FYM-K4 pipeline with cumulative feature switches."""
    t0 = time.time()

    # Step 5 (opt-in): Consensus colour landmarks from texture
    colour_info: dict[str, Any] = {"used": False, "stats": {}}
    lms_use = landmarks
    if use_colour_landmarks:
        colour_info = extract_consensus_colour_landmarks(md, raw_mesh_path, sym, landmarks)
        if colour_info.get("used") and colour_info.get("added_landmarks"):
            lms_use = colour_info["merged_landmarks"]
            precomputed_layout = None  # rebuild layout with expanded landmarks

    # Step 4: Genus > 0 handle detection & cutting (ONLY for closed manifold meshes; open scans like helen_bust
    # have open boundary edges `n_bnd > 0` and use the open-sink genus-0 layout!)
    g_stats = _mesh_genus_stats(md.F)
    is_closed_manifold = (int(g_stats.get("n_bnd", 0)) == 0 and int(g_stats.get("n_nm", 0)) == 0)
    input_genus = max(0, int(g_stats["genus"])) if is_closed_manifold else 0
    handle_cut_pairs: list[dict[str, Any]] | None = None
    genus_info: dict[str, Any] = {
        "input_genus": input_genus,
        "n_bnd": int(g_stats.get("n_bnd", 0)),
        "mode": "genus_zero" if is_closed_manifold else "open_boundary_shell",
    }

    if input_genus > 0 and handle_genus:
        gcut = precomputed_genus_cut if precomputed_genus_cut is not None else detect_and_cut_handles(md)
        if gcut.get("status") != "cut_ok":
            return {
                "status": "declined_genus",
                "input_genus": input_genus,
                "reason": gcut.get("reason", "genus_cut_failed"),
                "genus_info": {**genus_info, "mode": "declined", "cut_result": gcut},
                "wall_s": round(time.time() - t0, 3),
            }
        g_layout = build_genus_cut_layout_graph(md, gcut, lms_use, sym)
        lg = g_layout["layout_graph"]
        handle_cut_pairs = g_layout["handle_cut_pairs"]
        genus_info = {
            "input_genus": input_genus,
            "mode": "genus_cut_ok",
            "n_cut_pairs": len(handle_cut_pairs),
            "cut_lengths": gcut.get("cut_lengths", []),
        }
    else:
        lg = (
            precomputed_layout
            if precomputed_layout is not None
            else build_layout_graph(md, fields["L_psd"], lms_use, sym, symmetry_mode=symmetry_mode)
        )

    # Step 3: Curvature / feature-size sizing field
    sizing_info: dict[str, Any] | None = None
    sizing_eval_fn = None
    if use_sizing:
        sizing_info = precomputed_sizing if precomputed_sizing is not None else compute_sizing_field(md, fields)
        sizing_eval_fn = sizing_info["eval_fn"]
        lg_milp = apply_sizing_to_layout_graph(lg, sizing_eval_fn)
    else:
        lg_milp = lg

    target_quads = max(100, int(budget_tris) // 2)
    sol = solve_budget_h(
        lg_milp, target_quads=target_quads, tol_rel=0.04, max_iters=12,
        reducer_pole_weight=reducer_pole_weight,
    )
    out = _assemble_k4_mesh(
        lg, sol,
        use_conformal=use_conformal,
        use_global_relax=use_global_relax,
        sizing_eval_fn=sizing_eval_fn,
        handle_cut_pairs=handle_cut_pairs,
        n_slim_iters=n_slim_iters,
    )

    # Fine-tune h once if actual quad count drifted > 8.5%
    actual_q = len(out["quads"])
    if abs(actual_q - target_quads) / target_quads > 0.085:
        h_adj = sol.target_h * math.sqrt(actual_q / target_quads)
        min_cn = 4 if target_quads <= 1100 else 6
        sol2 = quantise_layout(
            lg_milp, target_h=h_adj, reducer_pole_weight=reducer_pole_weight, min_closed_n=min_cn,
        )
        if sol2.success:
            out2 = _assemble_k4_mesh(
                lg, sol2,
                use_conformal=use_conformal,
                use_global_relax=use_global_relax,
                sizing_eval_fn=sizing_eval_fn,
                handle_cut_pairs=handle_cut_pairs,
                n_slim_iters=n_slim_iters,
            )
            if abs(len(out2["quads"]) - target_quads) < abs(actual_q - target_quads):
                sol = sol2
                out = out2

    # Strict genus-cut verification: check topological invariants (watertight, manifold, exact Euler)
    # AND geometric viability (when global relax is enabled); decline cleanly on genus > 0 if micro-handles collapse!
    if input_genus > 0 and handle_genus:
        wr = out["weld_report"]
        m_out = out["metrics"]
        exp_euler = 2 - 2 * input_genus
        n_v_q = wr["vertices"]
        n_q_f = wr["quads"]
        # For closed pure-quad mesh: E = 2*F => chi = V - 2*F + F = V - F!
        got_euler = n_v_q - n_q_f
        sj_neg_sh = float(m_out["sj_neg_count"]) / max(n_q_f, 1)
        genus_info["out_watertight"] = bool(wr["watertight"])
        genus_info["out_nonmanifold"] = int(wr["nonmanifold_edges"])
        genus_info["out_euler"] = int(got_euler)
        genus_info["expected_euler"] = int(exp_euler)
        genus_info["out_sj_mean"] = round(float(m_out["sj_mean"]), 4)
        genus_info["out_sj_neg"] = int(m_out["sj_neg_count"])
        genus_info["out_sj_neg_share"] = round(sj_neg_sh, 4)
        genus_info["out_edge_cv"] = out["edge_len_cv"]
        if (not wr["watertight"]) or wr["nonmanifold_edges"] > 0 or got_euler != exp_euler:
            return {
                "status": "declined_genus",
                "input_genus": input_genus,
                "reason": (
                    f"genus_cut_weld_invariant_failed(wt={wr['watertight']},nm={wr['nonmanifold_edges']},"
                    f"euler={got_euler}!=exp={exp_euler})"
                ),
                "genus_info": {**genus_info, "mode": "declined_post_weld"},
                "wall_s": round(time.time() - t0, 3),
            }
        if use_global_relax and (sj_neg_sh > 0.02 or float(m_out["sj_mean"]) < 0.78):
            return {
                "status": "declined_genus",
                "input_genus": input_genus,
                "reason": (
                    f"genus_cut_microhandle_quality_failed(topo_ok:euler={got_euler},wt=True,"
                    f"sj_mean={m_out['sj_mean']:.3f}<0.78_or_neg={m_out['sj_neg_count']}({sj_neg_sh*100:.1f}%)>2%:"
                    "micro-handles collapse into immediate saddles when treated as phi=1 leaves; "
                    "needs paired source-sink handle tubes or micro-handle defeaturing)"
                ),
                "genus_info": {**genus_info, "mode": "declined_quality_after_cut"},
                "diag_V_world": out["V_world"],
                "diag_quads": out["quads"],
                "patch_stats": out["patch_stats"],
                "wall_s": round(time.time() - t0, 3),
            }

    out["layout_graph"] = lg
    out["quantisation"] = sol
    out["budget_tris"] = budget_tris
    out["target_quads"] = target_quads
    out["budget_err_rel"] = round((len(out["quads"]) - target_quads) / target_quads, 4)
    out["genus_info"] = genus_info
    out["sizing_stats"] = {k: v for k, v in sizing_info.items() if k not in ("sizing_vertex", "eval_fn")} if sizing_info else None
    out["colour_stats"] = colour_info.get("stats", {})
    out["wall_s"] = round(time.time() - t0, 3)
    return out
