"""FYM-K3 Steps 3, 4 & 5: Pattern-based all-quad mesher v2 with bilateral mirroring, global MILP quantisation,
tangential area-weighted relaxation, and iterative budget control.

Imports patch patterns, search, embedding, and weld verification read-only from `scripts/spikes/bridge/`.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any

import igl
import numpy as np
from scipy.spatial import cKDTree

RINGS_DIR = Path(__file__).resolve().parent
BRIDGE_DIR = RINGS_DIR.parent / "bridge"
for _p in (str(RINGS_DIR), str(BRIDGE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common import MeshData
from landmarks import Landmark
from mesher import _align_loop_phase, _choose_facing_edges_for_bridge, _loop_perimeter
from quad_metrics import analyze_poly_mesh, scaled_jacobian_quad
from rings_layout import extract_isolines_at_level, resample_closed_loop

# Read-only imports from FYM-G2 bridge solver
from embed import SurfaceProjector, align_annulus_loops, embed_and_relax_patch
from patterns import (
    PatchMesh,
    gen_grid_4,
    gen_quad_4_diamond,
    glue_two_discs_along_side,
)
from search import search_bridge_pattern
from weld import verify_welded_mesh

from layout_graph import (
    LayoutGraph,
    _polyline_length,
    _select_isoline_for_branch,
    build_layout_graph,
)
from quantise import QuantisationSolution, quantise_layout, solve_budget_h


# ---------------------------------------------------------------------------
# Open-Arc & Plane Helpers
# ---------------------------------------------------------------------------

def resample_open_arc(
    pts: np.ndarray,
    n_edges: int,
    sym_normal: np.ndarray | None = None,
    sym_offset: float = 0.0,
) -> np.ndarray:
    """Resample an open 3D polyline to `n_edges + 1` arc-length-uniform points (snapping ends to Pi)."""
    assert n_edges >= 1
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) < 2:
        out = np.repeat(pts[0:1], n_edges + 1, axis=0)
    else:
        diffs = np.diff(pts, axis=0)
        seglens = np.linalg.norm(diffs, axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seglens)])
        total = float(cum[-1])
        if total < 1e-12:
            out = np.repeat(pts[0:1], n_edges + 1, axis=0)
        else:
            targets = np.linspace(0.0, total, n_edges + 1)
            out = np.column_stack([np.interp(targets, cum, pts[:, k]) for k in range(3)])
    if sym_normal is not None:
        for idx in (0, -1):
            out[idx] = out[idx] - (float(out[idx] @ sym_normal) - sym_offset) * sym_normal
    return out


def _resample_arc_aligned_to_prev(
    prev_pts: np.ndarray,
    raw_pts: np.ndarray,
    is_open_arc: bool,
    sym_normal: np.ndarray | None = None,
    sym_offset: float = 0.0,
    uniform_blend: float = 0.32,
) -> np.ndarray:
    """Resample `raw_pts` to match `prev_pts` count with minimal spoke shear (orthogonal projection + monotone blend).

    Eliminates 70-deg diagonal shearing right after saddle bridges where `prev_pts` is non-uniform,
    while smoothly relaxing toward uniform arc-length spacing (`uniform_blend`) over consecutive rings.
    """
    n_prev = len(prev_pts)
    n_edges = (n_prev - 1) if is_open_arc else n_prev
    raw = np.asarray(raw_pts, dtype=np.float64)
    if len(raw) < 3 or n_edges < 2:
        if is_open_arc:
            return resample_open_arc(raw, max(1, n_edges), sym_normal, sym_offset)
        return resample_closed_loop(raw, max(3, n_edges))

    if is_open_arc:
        # Orient raw endpoints to match prev endpoints
        d_same = float(np.linalg.norm(prev_pts[0] - raw[0]) + np.linalg.norm(prev_pts[-1] - raw[-1]))
        d_flip = float(np.linalg.norm(prev_pts[0] - raw[-1]) + np.linalg.norm(prev_pts[-1] - raw[0]))
        if d_flip < d_same:
            raw = raw[::-1].copy()
        diffs = np.diff(raw, axis=0)
        seglens = np.linalg.norm(diffs, axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seglens)])
        total = float(cum[-1])
        if total < 1e-12:
            return resample_open_arc(raw, n_edges, sym_normal, sym_offset)
        # Dense sample raw polyline to project prev_pts onto arc-length parameter s in [0, total]
        n_dense = max(128, 8 * n_edges)
        s_dense = np.linspace(0.0, total, n_dense)
        p_dense = np.column_stack([np.interp(s_dense, cum, raw[:, k]) for k in range(3)])
        _, idx = cKDTree(p_dense).query(prev_pts, k=1)
        s_proj = s_dense[idx].copy()
        s_proj[0] = 0.0
        s_proj[-1] = total
        # Enforce strict monotonicity + blend toward uniform spacing
        s_unif = np.linspace(0.0, total, n_edges + 1)
        s_targ = (1.0 - uniform_blend) * s_proj + uniform_blend * s_unif
        s_targ[0] = 0.0
        s_targ[-1] = total
        # Monotone smoothing (isotonic enforcement via forward-backward pass)
        min_step = 0.18 * (total / n_edges)
        for i in range(1, n_edges):
            if s_targ[i] < s_targ[i - 1] + min_step:
                s_targ[i] = s_targ[i - 1] + min_step
        if s_targ[-2] > total - min_step:
            # Rescale interior smoothly if compressed near end
            span = max(s_targ[-2] - s_targ[0], 1e-12)
            s_targ[1:-1] = s_targ[0] + (s_targ[1:-1] - s_targ[0]) * ((total - min_step) / span)
        out = np.column_stack([np.interp(s_targ, cum, raw[:, k]) for k in range(3)])
        if sym_normal is not None:
            out[0] = _project_to_plane(out[0], sym_normal, sym_offset)
            out[-1] = _project_to_plane(out[-1], sym_normal, sym_offset)
        return out

    # Closed loop: dense sample + circular projection + cyclic monotone blend
    p_cl = np.vstack([raw, raw[0:1]])
    seglens = np.linalg.norm(np.diff(p_cl, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seglens)])
    total = float(cum[-1])
    if total < 1e-12:
        return resample_closed_loop(raw, n_edges)

    n_dense = max(128, 8 * n_edges)
    s_dense = np.linspace(0.0, total, n_dense, endpoint=False)
    p_dense = np.column_stack([np.interp(s_dense, cum, p_cl[:, k]) for k in range(3)])
    _, idx = cKDTree(p_dense).query(prev_pts, k=1)
    s_proj = s_dense[idx].copy()

    # Unwrap s_proj relative to s_proj[0] in forward cyclic direction
    s0 = float(s_proj[0])
    rel = (s_proj - s0) % total
    # Check cyclic winding consistency; if mostly decreasing, fall back to uniform aligned
    diffs_cyc = np.diff(np.append(rel, total))
    if np.sum(diffs_cyc > 0) < 0.65 * n_edges:
        return _align_loop_phase(prev_pts, resample_closed_loop(raw, n_edges))

    s_unif = np.linspace(0.0, total, n_edges, endpoint=False)
    # Use circularly-unwrapped monotonic targets
    rel_mono = np.maximum.accumulate(rel)
    s_rel = (1.0 - uniform_blend) * rel_mono + uniform_blend * s_unif
    min_step = 0.18 * (total / n_edges)
    for i in range(1, n_edges):
        if s_rel[i] < s_rel[i - 1] + min_step:
            s_rel[i] = s_rel[i - 1] + min_step
    if s_rel[-1] > total - min_step:
        s_rel = s_rel * ((total - min_step) / max(s_rel[-1], 1e-12))
    s_final = (s0 + s_rel) % total
    return np.column_stack([np.interp(s_final, cum, p_cl[:, k]) for k in range(3)])


def _project_to_plane(p: np.ndarray, normal: np.ndarray, offset: float) -> np.ndarray:
    return p - (float(p @ normal) - offset) * normal


def _reflect_point(p: np.ndarray, normal: np.ndarray, offset: float) -> np.ndarray:
    return p - 2.0 * (float(p @ normal) - offset) * normal


# ---------------------------------------------------------------------------
# Cap Emitters (Full Closed Grid Cap & Symmetry-Plane Half-Cap)
# ---------------------------------------------------------------------------

def _emit_full_cap(
    verts: list[np.ndarray],
    quads: list[list[int]],
    loop_ids: list[int],
    p: int,
    q: int,
    reverse_winding: bool,
    apex_pos_norm: np.ndarray | None = None,
    projector: SurfaceProjector | None = None,
) -> int | None:
    """Emit a p x q all-quad Coons grid cap on even loop `loop_ids` (2*(p+q) == len(loop_ids)).

    Aligns longer side `q` with the loop's principal axis and returns center apex vertex ID if interior.
    """
    n = len(loop_ids)
    assert n == 2 * (p + q) and p >= 1 and q >= 1, f"Invalid full cap ({p},{q}) for n={n}"

    # Rotate loop so long side `q` aligns with principal tangent direction of loop
    pts = np.asarray([verts[i] for i in loop_ids], dtype=np.float64)
    cent = pts.mean(axis=0)
    _, _, vh = np.linalg.svd(pts - cent[None, :], full_matrices=False)
    axis0 = vh[0]
    if p != q and len(pts) >= 4:
        best_rot = 0
        best_score = -1e18
        for rot in range(n):
            # Side 0 runs rot -> rot + q (along q)
            v_q = pts[(rot + q) % n] - pts[rot]
            v_p = pts[(rot + q + p) % n] - pts[(rot + q) % n]
            sc = abs(float(np.dot(v_q, axis0))) - 0.5 * abs(float(np.dot(v_p, axis0)))
            if q < p:
                sc = -sc
            if sc > best_score:
                best_score = sc
                best_rot = rot
        loop_ids = loop_ids[best_rot:] + loop_ids[:best_rot]

    # Use bridge pattern `gen_grid_4(q, p)` connectivity convention:
    # grid[r][c] for r=0..p, c=0..q, CCW perimeter: bottom(q), right(p), top(q), left(p)
    perim_coords: list[tuple[int, int]] = []
    for c in range(0, q + 1):
        perim_coords.append((0, c))
    for r in range(1, p + 1):
        perim_coords.append((r, q))
    for c in range(q - 1, -1, -1):
        perim_coords.append((p, c))
    for r in range(p - 1, 0, -1):
        perim_coords.append((r, 0))
    assert len(perim_coords) == n

    ordered = list(reversed(loop_ids)) if reverse_winding else list(loop_ids)
    grid = [[-1] * (q + 1) for _ in range(p + 1)]
    for idx, (r, c) in enumerate(perim_coords):
        grid[r][c] = ordered[idx]

    p00 = verts[grid[0][0]]
    p0q = verts[grid[0][q]]
    pp0 = verts[grid[p][0]]
    ppq = verts[grid[p][q]]
    new_vids: list[int] = []
    for r in range(1, p):
        v = r / p
        for c in range(1, q):
            u = c / q
            pos = (
                (1.0 - v) * verts[grid[0][c]]
                + v * verts[grid[p][c]]
                + (1.0 - u) * verts[grid[r][0]]
                + u * verts[grid[r][q]]
                - (1.0 - u) * (1.0 - v) * p00
                - u * (1.0 - v) * p0q
                - (1.0 - u) * v * pp0
                - u * v * ppq
            )
            vid = len(verts)
            verts.append(pos.copy())
            grid[r][c] = vid
            new_vids.append(vid)

    # Pull interior center toward true landmark apex so tips of ears/horns/noses stay crisp!
    apex_vid: int | None = None
    if p >= 2 and q >= 2:
        apex_vid = grid[p // 2][q // 2]
        if apex_pos_norm is not None:
            for r in range(1, p):
                for c in range(1, q):
                    # Smooth bump toward apex_pos_norm (1.0 at center, 0 on boundary)
                    w_bump = math.sin(math.pi * r / p) * math.sin(math.pi * c / q)
                    verts[grid[r][c]] = (1.0 - 0.65 * w_bump) * verts[grid[r][c]] + (0.65 * w_bump) * apex_pos_norm
            verts[apex_vid] = apex_pos_norm.copy()

    if projector is not None and new_vids:
        pts_new = np.asarray([verts[vi] for vi in new_vids], dtype=np.float64)
        proj_new, _, _ = projector.project(pts_new)
        for vi, pv in zip(new_vids, proj_new):
            verts[vi] = pv.copy()
        if apex_vid is not None and apex_pos_norm is not None:
            pa, _, _ = projector.project(apex_pos_norm[None, :])
            verts[apex_vid] = pa[0].copy()

    for r in range(p):
        for c in range(q):
            quads.append([grid[r][c], grid[r][c + 1], grid[r + 1][c + 1], grid[r + 1][c]])
    return apex_vid


def _emit_half_cap(
    verts: list[np.ndarray],
    quads: list[list[int]],
    plane_verts: set[int],
    arc_ids: list[int],
    p_half: int,
    q: int,
    reverse_winding: bool,
    normal: np.ndarray | None = None,
    offset: float = 0.0,
    apex_pos_norm: np.ndarray | None = None,
    projector: SurfaceProjector | None = None,
) -> int | None:
    """Emit a p_half x q all-quad half-cap on open semicircular arc `arc_ids` anchored on Pi.

    Exact edge relation: len(arc_ids) - 1 == 2 * p_half + q (p_half >= 1, q >= 1).
    Side r=0 lies strictly on the symmetry plane Pi (`plane_verts`), keeping EVERY plane vertex
    at q+ = 2 (valence 4 after mirroring) and placing 2 interior val-3 N-poles (4 mirrored).
    """
    m = len(arc_ids) - 1
    assert m == 2 * p_half + q and p_half >= 1 and q >= 1, (
        f"Invalid half-cap (p_half={p_half}, q={q}) for m={m}"
    )

    grid = [[-1] * (q + 1) for _ in range(p_half + 1)]
    # Left side (c=0, r=0..p_half)
    for r in range(p_half + 1):
        grid[r][0] = arc_ids[r]
    # Top side (r=p_half, c=0..q)
    for c in range(1, q + 1):
        grid[p_half][c] = arc_ids[p_half + c]
    # Right side (c=q, r=p_half-1..0)
    for r in range(p_half - 1, -1, -1):
        grid[r][q] = arc_ids[p_half + q + (p_half - r)]

    plane_verts.add(grid[0][0])
    plane_verts.add(grid[0][q])

    # Plane seam interior vertices (r=0, c=1..q-1)
    p_start = verts[grid[0][0]]
    p_end = verts[grid[0][q]]
    new_plane: list[int] = []
    for c in range(1, q):
        u = c / q
        pos = (1.0 - u) * p_start + u * p_end
        if apex_pos_norm is not None:
            w_b = math.sin(math.pi * u)
            ap_pl = _project_to_plane(apex_pos_norm, normal, offset) if normal is not None else apex_pos_norm
            pos = (1.0 - 0.7 * w_b) * pos + (0.7 * w_b) * ap_pl
        if normal is not None:
            pos = _project_to_plane(pos, normal, offset)
        vid = len(verts)
        verts.append(pos.copy())
        grid[0][c] = vid
        plane_verts.add(vid)
        new_plane.append(vid)

    # Interior vertices (r=1..p_half-1, c=1..q-1) by Coons interpolation
    p00 = verts[grid[0][0]]
    p0q = verts[grid[0][q]]
    pp0 = verts[grid[p_half][0]]
    ppq = verts[grid[p_half][q]]
    new_int: list[int] = []
    for r in range(1, p_half):
        v = r / p_half
        for c in range(1, q):
            u = c / q
            pos = (
                (1.0 - v) * verts[grid[0][c]]
                + v * verts[grid[p_half][c]]
                + (1.0 - u) * verts[grid[r][0]]
                + u * verts[grid[r][q]]
                - (1.0 - u) * (1.0 - v) * p00
                - u * (1.0 - v) * p0q
                - (1.0 - u) * v * pp0
                - u * v * ppq
            )
            vid = len(verts)
            verts.append(pos.copy())
            grid[r][c] = vid
            new_int.append(vid)

    if projector is not None:
        if new_int:
            pi_arr = np.asarray([verts[vi] for vi in new_int], dtype=np.float64)
            proj_i, _, _ = projector.project(pi_arr)
            for vi, pv in zip(new_int, proj_i):
                verts[vi] = pv.copy()
        if new_plane:
            pp_arr = np.asarray([verts[vi] for vi in new_plane], dtype=np.float64)
            proj_p, _, _ = projector.project(pp_arr)
            for vi, pv in zip(new_plane, proj_p):
                verts[vi] = _project_to_plane(pv, normal, offset) if normal is not None else pv.copy()

    # Emit quads with exact outward half-edge match on arc_ids:
    # reverse_winding=False (top cap): forward along arc_ids[0..m] -> [G[r][c], G[r+1][c], G[r+1][c+1], G[r][c+1]]
    # reverse_winding=True (sink cap): reverse along arc_ids[m..0] -> [G[r][c+1], G[r+1][c+1], G[r+1][c], G[r][c]]
    for r in range(p_half):
        for c in range(q):
            if not reverse_winding:
                quads.append([grid[r][c], grid[r + 1][c], grid[r + 1][c + 1], grid[r][c + 1]])
            else:
                quads.append([grid[r][c + 1], grid[r + 1][c + 1], grid[r + 1][c], grid[r][c]])

    # Return midpoint on plane seam as apex pin (if q >= 2)
    return grid[0][q // 2] if q >= 2 else None


# ---------------------------------------------------------------------------
# All 4 Saddle-Bridge Emitters (Exact Manifold Orientation & P5 Pole Counts)
# ---------------------------------------------------------------------------

def _emit_full_saddle_bridge(
    verts: list[np.ndarray],
    quads: list[list[int]],
    ids_a: list[int],
    ids_b: list[int],
    start_a: int,
    start_b: int,
    w: int,
    h: int,
    saddle_pos: np.ndarray | None = None,
    projector: SurfaceProjector | None = None,
) -> tuple[list[int], list[int]]:
    """Connect two closed bottom loops `ids_a` (len na) and `ids_b` (len nb) via a w x h quad bridge.

    Returns (merged_closed_ids [len na + nb + 2*(w - h)], [4 valence-5 corner vertex IDs]).
    """
    na, nb = len(ids_a), len(ids_b)
    assert w >= 1 and 1 <= h <= min(na, nb) - 1

    grid = [[-1] * (h + 1) for _ in range(w + 1)]
    for c in range(h + 1):
        grid[0][c] = ids_a[(start_a + h - c) % na]
        grid[w][c] = ids_b[(start_b + c) % nb]

    new_vids: list[int] = []
    for r in range(1, w):
        t = r / w
        for c in range(h + 1):
            pos = (1.0 - t) * verts[grid[0][c]] + t * verts[grid[w][c]]
            if saddle_pos is not None:
                wb = 0.25 * math.sin(math.pi * t) * math.sin(math.pi * (c + 0.5) / (h + 1.0))
                pos = (1.0 - wb) * pos + wb * saddle_pos
            vid = len(verts)
            verts.append(pos.copy())
            grid[r][c] = vid
            new_vids.append(vid)

    if projector is not None and new_vids:
        arr = np.asarray([verts[vi] for vi in new_vids], dtype=np.float64)
        proj, _, _ = projector.project(arr)
        for vi, pv in zip(new_vids, proj):
            verts[vi] = pv.copy()

    for r in range(w):
        for c in range(h):
            quads.append([grid[r][c], grid[r][c + 1], grid[r + 1][c + 1], grid[r + 1][c]])

    # Merged outer loop (forward CCW): free_A + bridge(c=h, r=1..w-1) + free_B + bridge(c=0, r=w-1..1)
    merged: list[int] = []
    for k in range(na - h + 1):
        merged.append(ids_a[(start_a + h + k) % na])
    for r in range(1, w):
        merged.append(grid[r][h])
    for k in range(nb - h + 1):
        merged.append(ids_b[(start_b + h + k) % nb])
    for r in range(w - 1, 0, -1):
        merged.append(grid[r][0])

    poles = [grid[0][0], grid[0][h], grid[w][0], grid[w][h]]
    assert len(merged) == na + nb + 2 * (w - h)
    return merged, poles


def _emit_mirror_pair_bridge(
    verts: list[np.ndarray],
    quads: list[list[int]],
    plane_verts: set[int],
    ids_a: list[int],
    start_a: int,
    w_half: int,
    h: int,
    normal: np.ndarray,
    offset: float,
    saddle_pos: np.ndarray | None = None,
    projector: SurfaceProjector | None = None,
) -> tuple[list[int], list[int]]:
    """Connect closed interior loop `ids_a` (len na) to symmetry plane Pi via w_half x h half-bridge.

    Returns (merged_open_arc_ids [len na + 2*w_half - h + 1], [2 valence-5 corner vertex IDs in S+]).
    """
    na = len(ids_a)
    assert w_half >= 1 and 1 <= h <= na - 1

    grid = [[-1] * (h + 1) for _ in range(w_half + 1)]
    for c in range(h + 1):
        grid[0][c] = ids_a[(start_a + h - c) % na]

    # Create plane seam vertices at r = w_half by projecting seam_A onto Pi
    new_plane: list[int] = []
    for c in range(h + 1):
        p_pl = _project_to_plane(verts[grid[0][c]], normal, offset)
        if saddle_pos is not None:
            sp_pl = _project_to_plane(saddle_pos, normal, offset)
            wb = 0.25 * math.sin(math.pi * (c + 0.5) / (h + 1.0))
            p_pl = (1.0 - wb) * p_pl + wb * sp_pl
            p_pl = _project_to_plane(p_pl, normal, offset)
        vid = len(verts)
        verts.append(p_pl.copy())
        grid[w_half][c] = vid
        plane_verts.add(vid)
        new_plane.append(vid)

    if projector is not None and new_plane:
        arr = np.asarray([verts[vi] for vi in new_plane], dtype=np.float64)
        proj, _, _ = projector.project(arr)
        for vi, pv in zip(new_plane, proj):
            verts[vi] = _project_to_plane(pv, normal, offset)

    # Interior rows r = 1..w_half-1
    new_int: list[int] = []
    for r in range(1, w_half):
        t = r / w_half
        for c in range(h + 1):
            pos = (1.0 - t) * verts[grid[0][c]] + t * verts[grid[w_half][c]]
            vid = len(verts)
            verts.append(pos.copy())
            grid[r][c] = vid
            new_int.append(vid)

    if projector is not None and new_int:
        arr = np.asarray([verts[vi] for vi in new_int], dtype=np.float64)
        proj, _, _ = projector.project(arr)
        for vi, pv in zip(new_int, proj):
            verts[vi] = pv.copy()

    for r in range(w_half):
        for c in range(h):
            quads.append([grid[r][c], grid[r][c + 1], grid[r + 1][c + 1], grid[r + 1][c]])

    # Merged open arc (forward, endpoints on Pi):
    # G[w_half][0] -> ... -> G[0][0] (= a[start_a+h]) -> free_A -> a[start_a] (= G[0][h]) -> ... -> G[w_half][h]
    merged: list[int] = []
    for r in range(w_half, 0, -1):
        merged.append(grid[r][0])
    for k in range(na - h + 1):
        merged.append(ids_a[(start_a + h + k) % na])
    for r in range(1, w_half + 1):
        merged.append(grid[r][h])

    poles = [grid[0][0], grid[0][h]]
    assert len(merged) == (na + 2 * w_half - h) + 1
    assert merged[0] in plane_verts and merged[-1] in plane_verts
    return merged, poles


def _emit_on_plane_bridge(
    verts: list[np.ndarray],
    quads: list[list[int]],
    plane_verts: set[int],
    ids_a: list[int],
    ids_b: list[int],
    w: int,
    h_half: int,
    normal: np.ndarray,
    offset: float,
    saddle_pos: np.ndarray | None = None,
    projector: SurfaceProjector | None = None,
) -> tuple[list[int], list[int]]:
    """Connect two open plane-anchored arcs `ids_a` (m_a edges) and `ids_b` (m_b edges) along Pi.

    Automatically orders (A, B) so A[-1] faces B[0] along Pi.
    Returns (merged_open_arc_ids [m_a + m_b + w - 2*h_half + 1], [2 valence-5 corner IDs in S+]).
    """
    # Orient order so a[-1] faces b[0] across the saddle
    d_ab = float(np.linalg.norm(verts[ids_a[-1]] - verts[ids_b[0]]))
    d_ba = float(np.linalg.norm(verts[ids_b[-1]] - verts[ids_a[0]]))
    if d_ba < d_ab:
        ids_a, ids_b = ids_b, ids_a

    ma = len(ids_a) - 1
    mb = len(ids_b) - 1
    assert w >= 1 and 1 <= h_half <= min(ma, mb) - 1

    grid = [[-1] * (h_half + 1) for _ in range(w + 1)]
    for c in range(h_half + 1):
        grid[0][c] = ids_a[ma - c]
        grid[w][c] = ids_b[c]

    plane_verts.add(grid[0][0])
    plane_verts.add(grid[w][0])

    new_plane: list[int] = []
    new_int: list[int] = []
    for r in range(1, w):
        t = r / w
        for c in range(h_half + 1):
            pos = (1.0 - t) * verts[grid[0][c]] + t * verts[grid[w][c]]
            if c == 0:
                if saddle_pos is not None:
                    wb = 0.30 * math.sin(math.pi * t)
                    pos = (1.0 - wb) * pos + wb * _project_to_plane(saddle_pos, normal, offset)
                pos = _project_to_plane(pos, normal, offset)
                vid = len(verts)
                verts.append(pos.copy())
                grid[r][0] = vid
                plane_verts.add(vid)
                new_plane.append(vid)
            else:
                vid = len(verts)
                verts.append(pos.copy())
                grid[r][c] = vid
                new_int.append(vid)

    if projector is not None:
        if new_plane:
            arr = np.asarray([verts[vi] for vi in new_plane], dtype=np.float64)
            proj, _, _ = projector.project(arr)
            for vi, pv in zip(new_plane, proj):
                verts[vi] = _project_to_plane(pv, normal, offset)
        if new_int:
            arr = np.asarray([verts[vi] for vi in new_int], dtype=np.float64)
            proj, _, _ = projector.project(arr)
            for vi, pv in zip(new_int, proj):
                verts[vi] = pv.copy()

    for r in range(w):
        for c in range(h_half):
            quads.append([grid[r][c], grid[r][c + 1], grid[r + 1][c + 1], grid[r + 1][c]])

    # Merged open arc (forward, from a[0] to b[mb]):
    merged = (
        list(ids_a[: ma - h_half + 1])
        + [grid[r][h_half] for r in range(1, w)]
        + list(ids_b[h_half:])
    )
    poles = [grid[0][h_half], grid[w][h_half]]
    assert len(merged) == (ma + mb + w - 2 * h_half) + 1
    assert merged[0] in plane_verts and merged[-1] in plane_verts
    return merged, poles


def _emit_closed_to_open_bridge(
    verts: list[np.ndarray],
    quads: list[list[int]],
    ids_a: list[int],
    ids_b: list[int],
    start_a: int,
    start_b: int,
    w: int,
    h: int,
    saddle_pos: np.ndarray | None = None,
    projector: SurfaceProjector | None = None,
) -> tuple[list[int], list[int]]:
    """Connect closed interior loop `ids_a` (len na) to interior of open arc `ids_b` (mb edges).

    Requires 1 <= start_b and start_b + h <= mb - 1 so endpoints of `ids_b` on Pi stay untouched!
    Returns (merged_open_arc_ids [na + mb + 2*(w - h) + 1], [4 valence-5 corner IDs]).
    """
    na = len(ids_a)
    mb = len(ids_b) - 1
    assert w >= 1 and 1 <= h <= min(na - 1, mb - 2)
    start_b = max(1, min(mb - 1 - h, start_b))

    grid = [[-1] * (h + 1) for _ in range(w + 1)]
    for c in range(h + 1):
        grid[0][c] = ids_a[(start_a + h - c) % na]
        grid[w][c] = ids_b[start_b + c]

    new_vids: list[int] = []
    for r in range(1, w):
        t = r / w
        for c in range(h + 1):
            pos = (1.0 - t) * verts[grid[0][c]] + t * verts[grid[w][c]]
            if saddle_pos is not None:
                wb = 0.25 * math.sin(math.pi * t) * math.sin(math.pi * (c + 0.5) / (h + 1.0))
                pos = (1.0 - wb) * pos + wb * saddle_pos
            vid = len(verts)
            verts.append(pos.copy())
            grid[r][c] = vid
            new_vids.append(vid)

    if projector is not None and new_vids:
        arr = np.asarray([verts[vi] for vi in new_vids], dtype=np.float64)
        proj, _, _ = projector.project(arr)
        for vi, pv in zip(new_vids, proj):
            verts[vi] = pv.copy()

    for r in range(w):
        for c in range(h):
            quads.append([grid[r][c], grid[r][c + 1], grid[r + 1][c + 1], grid[r + 1][c]])

    # Merged open arc (forward, from b[0] to b[mb]):
    merged: list[int] = list(ids_b[: start_b + 1])
    for r in range(w - 1, 0, -1):
        merged.append(grid[r][0])
    for k in range(na - h + 1):
        merged.append(ids_a[(start_a + h + k) % na])
    for r in range(1, w):
        merged.append(grid[r][h])
    merged.extend(ids_b[start_b + h :])

    poles = [grid[0][0], grid[0][h], grid[w][0], grid[w][h]]
    assert len(merged) == (na + mb + 2 * (w - h)) + 1
    return merged, poles


# ---------------------------------------------------------------------------
# Facing Seam Selection Helpers
# ---------------------------------------------------------------------------

def _pick_seam_starts_closed_closed(
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    h: int,
    saddle_pos: np.ndarray,
) -> tuple[int, int]:
    """Choose seam starts (start_a, start_b) so the h-edge seams directly face each other near saddle_pos."""
    na, nb = len(pts_a), len(pts_b)
    roll_a, roll_b = _choose_facing_edges_for_bridge(pts_a, pts_b, saddle_pos)
    # In K1 convention, facing edge is (roll - 1 -> roll), so center the h-edge seam around (roll - 1)!
    edge_a = (roll_a - 1) % na
    edge_b = (roll_b - 1) % nb
    half = (h - 1) // 2
    start_a = (edge_a - half) % na
    start_b = (edge_b - (h - 1 - half)) % nb
    return start_a, start_b


def _pick_seam_start_mirror_pair(
    pts_a: np.ndarray,
    h: int,
    normal: np.ndarray,
    offset: float,
    saddle_pos: np.ndarray,
) -> int:
    """Choose `start_a` on closed loop `pts_a` whose h-edge seam sits closest to symmetry plane Pi."""
    na = len(pts_a)
    mids = 0.5 * (pts_a + np.roll(pts_a, -1, axis=0))
    d_pl = np.abs(mids @ normal - offset)
    d_sd = np.linalg.norm(mids - saddle_pos[None, :], axis=1)
    best_s = 0
    best_sc = 1e18
    for s in range(na):
        idx = [(s + c) % na for c in range(h)]
        sc = float(np.mean(d_pl[idx])) + 0.35 * float(np.mean(d_sd[idx]))
        if sc < best_sc:
            best_sc = sc
            best_s = s
    return best_s


def _pick_seam_starts_closed_open(
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    h: int,
    saddle_pos: np.ndarray,
) -> tuple[int, int]:
    """Choose `start_a` on closed loop `pts_a` and interior `start_b` in [1, mb-1-h] on open arc `pts_b`."""
    na = len(pts_a)
    mb = len(pts_b) - 1
    mid_a = 0.5 * (pts_a + np.roll(pts_a, -1, axis=0))
    mid_b = 0.5 * (pts_b[:-1] + pts_b[1:])
    tan_a = np.roll(pts_a, -1, axis=0) - pts_a
    tan_a /= np.maximum(np.linalg.norm(tan_a, axis=1, keepdims=True), 1e-12)
    tan_b = pts_b[1:] - pts_b[:-1]
    tan_b /= np.maximum(np.linalg.norm(tan_b, axis=1, keepdims=True), 1e-12)

    da = np.linalg.norm(mid_a - saddle_pos[None, :], axis=1)
    db = np.linalg.norm(mid_b - saddle_pos[None, :], axis=1)
    best_sc = 1e18
    best_ia, best_ib = 0, 1
    for ia in np.argsort(da)[: min(10, na)]:
        for ib in range(1, max(2, mb - 1)):
            pair_d = float(np.linalg.norm(mid_a[ia] - mid_b[ib]))
            anti = 0.04 * (1.0 + float(np.dot(tan_a[ia], tan_b[ib])))
            sc = pair_d + 0.30 * (float(da[ia]) + float(db[ib])) + anti
            if sc < best_sc:
                best_sc = sc
                best_ia, best_ib = int(ia), int(ib)

    half = (h - 1) // 2
    start_a = (best_ia - half) % na
    start_b = max(1, min(mb - 1 - h, best_ib - (h - 1 - half)))
    return start_a, start_b


# ---------------------------------------------------------------------------
# Bridge-Solver Reducer Emitters (Closed Annulus & Half-Annulus 4-Sided)
# ---------------------------------------------------------------------------

def _build_tiled_half_reducer_patch(m_hi: int, m_lo: int, r_height: int) -> PatchMesh:
    """Build a 4-sided pure-quad reducer patch [m_hi, r_height, m_lo, r_height] from `bridge/patterns.py`.

    Guarantees ZERO boundary defects on left/right sides (sides 1 & 3 lying on symmetry plane Pi)
    by tiling `k = (m_hi - m_lo) // 2` diamond reducers (`gen_quad_4_diamond` with a_left>=1, a_right>=1).
    """
    assert m_hi > m_lo and (m_hi - m_lo) % 2 == 0 and r_height >= 2
    k = (m_hi - m_lo) // 2
    assert 4 * k <= m_hi and m_lo >= 2 * k

    # Partition m_lo into k chunks each >= 2 (each gets w_hi = w_lo + 2 >= 4!)
    base_lo = m_lo // k
    rem_lo = m_lo % k
    chunks: list[PatchMesh] = []
    for i in range(k):
        w_lo = base_lo + (1 if i < rem_lo else 0)
        a_l = w_lo // 2
        a_r = w_lo - a_l
        assert a_l >= 1 and a_r >= 1
        ch = gen_quad_4_diamond(a_left=a_l, a_right=a_r, t1=1, t2=1, h=r_height - 1)
        chunks.append(ch)

    cur = chunks[0]
    for nxt in chunks[1:]:
        cur = glue_two_discs_along_side(
            cur, 1, nxt, 3,
            [[(1, 0), (2, 0)], (2, 1), [(2, 2), (1, 2)], (1, 3)],
            "tiled_4to2_half", {},
        )
    assert cur.side_counts == [m_hi, r_height, m_lo, r_height], f"Got {cur.side_counts}"
    return cur


def _emit_half_annulus_reducer(
    verts: list[np.ndarray],
    quads: list[list[int]],
    plane_verts: set[int],
    top_ids: list[int],
    top_pts: np.ndarray,
    bot_pts: np.ndarray,
    r_height: int,
    ref_Vn: np.ndarray,
    ref_F: np.ndarray,
    normal: np.ndarray,
    offset: float,
) -> tuple[list[int], np.ndarray]:
    """Bridge open half-arc `top_ids` (m_top edges) -> `bot_pts` (m_bot edges) via tiled 4-to-2 kites."""
    m_top = len(top_ids) - 1
    m_bot = len(bot_pts) - 1
    assert abs(m_top - m_bot) >= 2 and (m_top - m_bot) % 2 == 0 and r_height >= 2

    expanding = m_bot > m_top
    m_hi, m_lo = (m_bot, m_top) if expanding else (m_top, m_bot)
    patch = _build_tiled_half_reducer_patch(m_hi, m_lo, r_height)

    # Build 4 boundary polylines matching patch.side_chains = [s0 (m_hi), s1 (r), s2 (m_lo), s3 (r)]
    # In our half-tube: top_pts runs left->right (index 0 -> m_top), bot_pts runs left->right (0 -> m_bot).
    # Side chains in PatchMesh are CCW:
    #   if not expanding (top=m_hi on s0, bot=m_lo on s2):
    #     s0 = top_pts (0 -> m_top)
    #     s1 = right plane seam top_pts[-1] -> bot_pts[-1]
    #     s2 = bot_pts reversed (m_bot -> 0)
    #     s3 = left plane seam bot_pts[0] -> top_pts[0]
    #   if expanding (bot=m_hi on s0, top=m_lo on s2):
    #     s0 = bot_pts reversed (m_bot -> 0)
    #     s1 = left plane seam bot_pts[0] -> top_pts[0]
    #     s2 = top_pts (0 -> m_top)
    #     s3 = right plane seam top_pts[-1] -> bot_pts[-1]
    def _plane_seg(p0: np.ndarray, p1: np.ndarray, steps: int) -> np.ndarray:
        ts = np.linspace(0.0, 1.0, steps + 1)
        seg = (1.0 - ts[:, None]) * p0[None, :] + ts[:, None] * p1[None, :]
        for i in range(len(seg)):
            seg[i] = _project_to_plane(seg[i], normal, offset)
        return seg

    right_seam = _plane_seg(top_pts[-1], bot_pts[-1], r_height)
    left_seam = _plane_seg(bot_pts[0], top_pts[0], r_height)

    if not expanding:
        bnd_chains_3d = [top_pts, right_seam, bot_pts[::-1].copy(), left_seam]
        top_side_idx, bot_side_idx = 0, 2
        plane_side_idxs = (1, 3)
        top_is_rev, bot_is_rev = False, True
    else:
        bnd_chains_3d = [bot_pts[::-1].copy(), left_seam, top_pts, right_seam]
        top_side_idx, bot_side_idx = 2, 0
        plane_side_idxs = (1, 3)
        top_is_rev, bot_is_rev = False, True

    emb = embed_and_relax_patch(
        patch, bnd_chains_3d, ref_Vn, ref_F, n_iters=12, step=0.45,
    )

    # Identify local vertices lying on the two plane sides
    loc_plane_set: set[int] = set()
    for si in plane_side_idxs:
        loc_plane_set.update(patch.side_chains[si])

    local_to_global: dict[int, int] = {}
    top_chain = list(reversed(patch.side_chains[top_side_idx])) if top_is_rev else list(patch.side_chains[top_side_idx])
    for lv, gv in zip(top_chain, top_ids):
        local_to_global[lv] = gv

    bot_chain = list(reversed(patch.side_chains[bot_side_idx])) if bot_is_rev else list(patch.side_chains[bot_side_idx])
    bot_ids: list[int] = []
    for lv in bot_chain:
        if lv in local_to_global:
            bot_ids.append(local_to_global[lv])
        else:
            pos = _project_to_plane(emb.V[lv], normal, offset) if lv in loc_plane_set else emb.V[lv].copy()
            gid = len(verts)
            verts.append(pos)
            local_to_global[lv] = gid
            bot_ids.append(gid)
            if lv in loc_plane_set:
                plane_verts.add(gid)

    for lv in range(len(emb.V)):
        if lv not in local_to_global:
            pos = _project_to_plane(emb.V[lv], normal, offset) if lv in loc_plane_set else emb.V[lv].copy()
            gid = len(verts)
            verts.append(pos)
            local_to_global[lv] = gid
            if lv in loc_plane_set:
                plane_verts.add(gid)

    # Match exact outward winding: previous tube bottom boundary used top_ids[0] -> top_ids[1],
    # so this patch's faces MUST traverse top_ids[1] -> top_ids[0] (reverse of top_chain)!
    fwd_pair = (top_chain[0], top_chain[1])
    has_fwd = any(
        (f[i], f[(i + 1) % len(f)]) == fwd_pair
        for f in patch.faces for i in range(len(f))
    )
    for f in patch.faces:
        ordered = list(reversed(f)) if has_fwd else list(f)
        quads.append([local_to_global[v] for v in ordered])

    bot_pts_out = np.asarray([verts[vi] for vi in bot_ids], dtype=np.float64)
    return bot_ids, bot_pts_out


def _emit_closed_annulus_reducer(
    verts: list[np.ndarray],
    quads: list[list[int]],
    top_ids: list[int],
    top_pts: np.ndarray,
    bot_pts_raw: np.ndarray,
    r_height: int,
    ref_Vn: np.ndarray,
    ref_F: np.ndarray,
) -> tuple[list[int], np.ndarray]:
    """Bridge closed loop `top_ids` (n_top) -> `bot_pts_raw` (n_bot) via `bridge/search.py` annulus_reduced."""
    n_top = len(top_ids)
    n_bot = len(bot_pts_raw)
    res = search_bridge_pattern("annulus", [n_top, n_bot], target_rings=max(2, r_height))
    assert res.accepted and res.patch is not None and res.patch.n_tris == 0, (
        f"Bridge annulus_reduced failed for ({n_top}, {n_bot}): {res.decline_report}"
    )
    patch = res.patch
    out_local = patch.side_chains[0]
    in_local = patch.side_chains[1]

    # Align bot_pts_raw to top_pts preserving CCW orientation (no reversal!)
    ang_out = np.arctan2(patch.uv[out_local, 1], patch.uv[out_local, 0]) % (2.0 * math.pi)
    ang_in = np.arctan2(patch.uv[in_local, 1], patch.uv[in_local, 0]) % (2.0 * math.pi)
    order_o = np.argsort(ang_out)
    ao_s = np.concatenate([ang_out[order_o], [ang_out[order_o[0]] + 2.0 * math.pi]])
    po_s = np.vstack([top_pts[order_o], top_pts[order_o[0] : order_o[0] + 1]])
    targ = np.column_stack([np.interp(ang_in, ao_s, po_s[:, d]) for d in range(3)])
    best_s = min(range(n_bot), key=lambda s: float(np.sum((np.roll(bot_pts_raw, -s, axis=0) - targ) ** 2)))
    bot_aligned = np.roll(bot_pts_raw, -best_s, axis=0)

    emb = embed_and_relax_patch(
        patch, [top_pts, bot_aligned], ref_Vn, ref_F,
        n_iters=14, step=0.45, auto_align_annulus=False,
    )

    local_to_global: dict[int, int] = {}
    for lv, gv in zip(out_local, top_ids):
        local_to_global[lv] = gv
    bot_ids: list[int] = []
    for lv in in_local:
        gid = len(verts)
        verts.append(emb.V[lv].copy())
        local_to_global[lv] = gid
        bot_ids.append(gid)
    for lv in range(len(emb.V)):
        if lv not in local_to_global:
            gid = len(verts)
            verts.append(emb.V[lv].copy())
            local_to_global[lv] = gid

    out_pair = (out_local[0], out_local[1])
    has_fwd = any(
        (f[i], f[(i + 1) % len(f)]) == out_pair
        for f in patch.faces for i in range(len(f))
    )
    for f in patch.faces:
        ordered = list(reversed(f)) if has_fwd else list(f)
        quads.append([local_to_global[v] for v in ordered])

    return bot_ids, bot_aligned


# ---------------------------------------------------------------------------
# Mirroring & Welding Across Symmetry Plane
# ---------------------------------------------------------------------------

def mirror_and_weld_half_mesh(
    V_half: np.ndarray,
    quads_half: list[list[int]],
    plane_verts: set[int],
    normal: np.ndarray,
    offset: float,
) -> tuple[np.ndarray, list[list[int]], set[int]]:
    """Mirror half-mesh `(V_half, quads_half)` across plane `(normal, offset)` and weld strictly on `plane_verts`.

    Returns `(V_full, quads_full, plane_verts_full)` with exact zero seam gap and reversed mirrored winding.
    """
    n = np.asarray(normal, dtype=np.float64)
    n = n / max(float(np.linalg.norm(n)), 1e-12)
    d = float(offset)

    V_h = np.asarray(V_half, dtype=np.float64).copy()
    for pv in plane_verts:
        if 0 <= pv < len(V_h):
            V_h[pv] = _project_to_plane(V_h[pv], n, d)

    verts_full: list[np.ndarray] = [V_h[i].copy() for i in range(len(V_h))]
    mir_map: dict[int, int] = {}
    for i in range(len(V_h)):
        if i in plane_verts:
            mir_map[i] = i
        else:
            vid = len(verts_full)
            verts_full.append(_reflect_point(V_h[i], n, d))
            mir_map[i] = vid

    quads_full: list[list[int]] = [list(q) for q in quads_half]
    for q in quads_half:
        # Reflection flips orientation -> reverse quad order to restore exact outward CCW winding!
        quads_full.append([mir_map[q[3]], mir_map[q[2]], mir_map[q[1]], mir_map[q[0]]])

    return np.asarray(verts_full, dtype=np.float64), quads_full, set(plane_verts)


# ---------------------------------------------------------------------------
# Tangential Area-Weighted Surface Relaxation + Guarded SJ Untangling
# ---------------------------------------------------------------------------

def _relax_tangential_and_untangle(
    V_init: np.ndarray,
    quads: list[list[int]],
    ref_Vn: np.ndarray,
    ref_F: np.ndarray,
    *,
    pinned_verts: set[int],
    rim_anchor_verts: set[int],
    plane_verts: set[int] | None = None,
    sym_normal: np.ndarray | None = None,
    sym_offset: float = 0.0,
    enforce_exact_mirror: bool = False,
    n_iters: int = 24,
    step: float = 0.45,
) -> np.ndarray:
    """Curvature-preserving tangential area-weighted Laplacian + batched guarded SJ untangling.

    Projects smoothing displacements into the local surface tangent plane BEFORE nearest-surface
    reprojection so thin convex features (ears, horns, snout, fingers) keep crisp silhouettes.
    When `enforce_exact_mirror=True`, operates strictly on the half-mesh vertices & plane seam.
    """
    n_v = len(V_init)
    V = V_init.copy()
    pl_set = plane_verts or set()
    n_sym = None
    if sym_normal is not None:
        n_sym = np.asarray(sym_normal, dtype=np.float64)
        n_sym = n_sym / max(float(np.linalg.norm(n_sym)), 1e-12)

    # Topology tables
    nbrs: list[set[int]] = [set() for _ in range(n_v)]
    v_quads: list[list[int]] = [[] for _ in range(n_v)]
    edge_cnt: dict[tuple[int, int], int] = {}
    for qi, q in enumerate(quads):
        for k in range(4):
            u, v = q[k], q[(k + 1) % 4]
            nbrs[u].add(v)
            nbrs[v].add(u)
            ek = (u, v) if u < v else (v, u)
            edge_cnt[ek] = edge_cnt.get(ek, 0) + 1
            v_quads[u].append(qi)

    # Open boundary edges (excluding symmetry plane seam if relaxing a half-mesh)
    bnd_verts: set[int] = set()
    for (u, v), c in edge_cnt.items():
        if c == 1:
            if not (enforce_exact_mirror and (u in pl_set and v in pl_set)):
                bnd_verts.add(u)
                bnd_verts.add(v)

    # Precompute neighbor lists for plane seam vertices (ONLY along plane seam!)
    plane_nbrs: dict[int, list[int]] = {}
    if enforce_exact_mirror and pl_set:
        for pv in pl_set:
            plane_nbrs[pv] = [nb for nb in nbrs[pv] if nb in pl_set]

    nbr_lists = [list(s) for s in nbrs]
    projector = SurfaceProjector(ref_Vn, ref_F)

    # Initial snap onto reference surface
    C0, N0, _ = projector.project(V)
    V = C0.copy()
    if enforce_exact_mirror and n_sym is not None:
        for pv in pl_set:
            V[pv] = _project_to_plane(V[pv], n_sym, sym_offset)

    # Phase 1: Tangential area-weighted dual-centroid + 1-ring Laplacian (equalizes quad areas & angles!)
    for it in range(n_iters):
        C_cur, N_cur, _ = projector.project(V)
        q_arr = np.asarray(quads, dtype=np.int64)
        p0, p1, p2, p3 = V[q_arr[:, 0]], V[q_arr[:, 1]], V[q_arr[:, 2]], V[q_arr[:, 3]]
        q_cents = 0.25 * (p0 + p1 + p2 + p3)
        q_areas = 0.5 * np.linalg.norm(np.cross(p2 - p0, p3 - p1), axis=1) + 1e-12

        V_new = V.copy()
        s_eff = step * (1.0 - 0.32 * (it / max(n_iters, 1)))

        for i in range(n_v):
            if i in pinned_verts or i in bnd_verts:
                continue
            nb = nbr_lists[i]
            if not nb:
                continue

            if enforce_exact_mirror and i in pl_set and n_sym is not None:
                pnb = plane_nbrs.get(i, [])
                if len(pnb) != 2:
                    continue
                target = 0.5 * (V[pnb[0]] + V[pnb[1]])
                delta = target - V[i]
                ni = N_cur[i]
                delta = delta - float(np.dot(delta, ni)) * ni
                delta = delta - float(np.dot(delta, n_sym)) * n_sym
                lam = 0.20 * s_eff if i in rim_anchor_verts else s_eff
                V_new[i] = _project_to_plane(V[i] + lam * delta, n_sym, sym_offset)
                continue

            # Blend 52% area-weighted dual quad-centroid target (equalizes quad sizes -> lower mvis & cv!)
            # + 48% 1-ring neighbor average (keeps edge lines orthogonal & smooth!)
            nb_avg = V[nb].mean(axis=0)
            iqs = v_quads[i]
            if iqs:
                ws = q_areas[iqs]
                c_targ = np.sum(q_cents[iqs] * ws[:, None], axis=0) / float(np.sum(ws))
                target = 0.52 * c_targ + 0.48 * nb_avg
            else:
                target = nb_avg

            delta = target - V[i]
            ni = N_cur[i]
            delta_tan = delta - float(np.dot(delta, ni)) * ni
            lam = 0.22 * s_eff if i in rim_anchor_verts else s_eff
            V_new[i] = V[i] + lam * delta_tan

        C_next, _, _ = projector.project(V_new)
        V = C_next.copy()
        if enforce_exact_mirror and n_sym is not None:
            for pv in pl_set:
                V[pv] = _project_to_plane(V[pv], n_sym, sym_offset)

    # Helper: minimum incident scaled Jacobian + outward normal check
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

    # Vectorized scaled Jacobian across all quads (10x faster than Python loop at B=20k!)
    q_arr_sj = np.asarray(quads, dtype=np.int64)

    def _all_quads_sj() -> np.ndarray:
        p = V[q_arr_sj]  # (M, 4, 3)
        n = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
        n_len = np.linalg.norm(n, axis=1, keepdims=True)
        valid_n = n_len[:, 0] > 1e-15
        n_u = np.where(valid_n[:, None], n / np.maximum(n_len, 1e-15), 0.0)
        sjs = np.ones((len(q_arr_sj), 4), dtype=np.float64)
        for k in range(4):
            prev_e = p[:, (k - 1) % 4] - p[:, k]
            next_e = p[:, (k + 1) % 4] - p[:, k]
            l1 = np.linalg.norm(next_e, axis=1)
            l2 = np.linalg.norm(prev_e, axis=1)
            denom = l1 * l2
            c = np.cross(next_e, prev_e)
            dot = np.einsum("ij,ij->i", c, n_u)
            sjs[:, k] = np.where((denom > 1e-15) & valid_n, dot / np.maximum(denom, 1e-15), 0.0)
        return np.min(sjs, axis=1)

    # Helper: batched guarded SJ untangling pass targeting quads with SJ < sj_thresh
    def _run_sj_untangle(sj_thresh: float, max_rounds: int, lambdas: tuple[float, ...]) -> None:
        n_lam = len(lambdas)
        for _ in range(max_rounds):
            all_sj = _all_quads_sj()
            bad_q = np.where(all_sj < sj_thresh)[0]
            if len(bad_q) == 0:
                break
            bad_verts: list[int] = []
            bad_set: set[int] = set()
            for qi in bad_q:
                for vi in quads[int(qi)]:
                    if vi not in pinned_verts and vi not in bnd_verts and vi not in bad_set and nbr_lists[vi]:
                        if enforce_exact_mirror and vi in pl_set and len(plane_nbrs.get(vi, [])) != 2:
                            continue
                        bad_set.add(vi)
                        bad_verts.append(vi)
            if not bad_verts:
                break

            cand_list = []
            for vi in bad_verts:
                if enforce_exact_mirror and vi in pl_set and n_sym is not None:
                    pnb = plane_nbrs[vi]
                    targ = 0.5 * (V[pnb[0]] + V[pnb[1]])
                else:
                    targ = V[nbr_lists[vi]].mean(axis=0)
                for lam in lambdas:
                    cand_list.append((1.0 - lam) * V[vi] + lam * targ)

            proj_all, _, _ = projector.project(np.asarray(cand_list, dtype=np.float64))
            moved = 0
            for idx_b, vi in enumerate(bad_verts):
                cur_sj = _min_inc_sj(vi, V[vi])
                best_pos = None
                best_sj = cur_sj
                base = idx_b * n_lam
                for li in range(n_lam):
                    p_proj = proj_all[base + li]
                    if enforce_exact_mirror and vi in pl_set and n_sym is not None:
                        p_proj = _project_to_plane(p_proj, n_sym, sym_offset)
                    sj_new = _min_inc_sj(vi, p_proj)
                    if sj_new > best_sj + 1e-4:
                        best_sj = sj_new
                        best_pos = p_proj
                if best_pos is not None:
                    V[vi] = best_pos
                    moved += 1
            if moved == 0:
                break

    # Phase 2: Primary guarded SJ untangling (cleans all skewed/folded quads FIRST -> high SJ!)
    _run_sj_untangle(sj_thresh=0.45, max_rounds=14, lambdas=(0.20, 0.45, 0.70, 0.90))

    # Phase 3: Guarded ridge/protrusion refit (pulls vertices onto high-r2c ears/horns/chin/snout
    # while preserving SJ >= 0.36 so silhouette & mean_vis sharpen WITHOUT creating folded quads!)
    rng = np.random.default_rng(7)
    n_ref_s = min(6000, len(ref_Vn))
    ref_pts = ref_Vn[rng.choice(len(ref_Vn), size=n_ref_s, replace=False)] if len(ref_Vn) > n_ref_s else ref_Vn
    q_arr_all = np.asarray(quads, dtype=np.int64)
    tris_buf = np.empty((2 * len(quads), 3), dtype=np.int64)
    tris_buf[0::2] = q_arr_all[:, [0, 1, 2]]
    tris_buf[1::2] = q_arr_all[:, [0, 2, 3]]

    for _ in range(6):
        sqd_r2c, _, _ = igl.point_mesh_squared_distance(ref_pts, V, tris_buf)
        d_r2c = np.sqrt(np.maximum(np.asarray(sqd_r2c, dtype=np.float64), 0.0))
        thresh = max(float(np.percentile(d_r2c, 80.0)), 0.0020)
        hi_mask = d_r2c > thresh
        if not np.any(hi_mask):
            break
        hi_pts = ref_pts[hi_mask]
        hi_w = d_r2c[hi_mask]
        _, nn_v = cKDTree(V).query(hi_pts, k=1)

        w_sum = np.zeros(n_v, dtype=np.float64)
        p_sum = np.zeros((n_v, 3), dtype=np.float64)
        np.add.at(w_sum, nn_v, hi_w)
        for d_ax in range(3):
            np.add.at(p_sum[:, d_ax], nn_v, hi_pts[:, d_ax] * hi_w)

        cand_vids = [
            vi for vi in np.where(w_sum > 0.0)[0]
            if (vi not in bnd_verts)
            and (not (enforce_exact_mirror and vi in pl_set and len(plane_nbrs.get(vi, [])) != 2))
        ]
        if not cand_vids:
            break
        cands = []
        for vi in cand_vids:
            targ = p_sum[vi] / w_sum[vi]
            p_try = 0.55 * V[vi] + 0.45 * targ
            if enforce_exact_mirror and vi in pl_set and n_sym is not None:
                p_try = _project_to_plane(p_try, n_sym, sym_offset)
            cands.append(p_try)
        proj_c, _, _ = projector.project(np.asarray(cands, dtype=np.float64))
        moved = 0
        for vi, p_proj in zip(cand_vids, proj_c):
            if enforce_exact_mirror and vi in pl_set and n_sym is not None:
                p_proj = _project_to_plane(p_proj, n_sym, sym_offset)
            old_sj = _min_inc_sj(vi, V[vi])
            new_sj = _min_inc_sj(vi, p_proj)
            if new_sj >= min(0.36, old_sj - 0.02):
                V[vi] = p_proj
                moved += 1
        if moved == 0:
            break

    # Phase 4: Strict negative/near-zero SJ cleanup ONLY (never undoes healthy SJ>=0.36 ridge refit!)
    _run_sj_untangle(sj_thresh=0.14, max_rounds=6, lambdas=(0.25, 0.55, 0.85))

    return V


# ---------------------------------------------------------------------------
# Core Patch-Layout Assembly From a QuantisationSolution
# ---------------------------------------------------------------------------

def _assemble_mesh_from_solution(
    lg: LayoutGraph,
    sol: QuantisationSolution,
) -> dict[str, Any]:
    """Fill every patch of `lg` with the quantised counts in `sol`, mirror/weld, and relax onto input."""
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

    verts: list[np.ndarray] = []
    quads: list[list[int]] = []
    plane_verts: set[int] = set()
    pinned_verts: set[int] = set()
    rim_anchor_verts: set[int] = set()
    saddle_pole_indices: list[int] = []
    reducer_events: list[dict[str, Any]] = []

    def _add_ring_verts(
        pts: np.ndarray,
        is_open_arc: bool,
        is_rim_anchor: bool = False,
    ) -> list[int]:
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

    def _branch_ring_levels(nid: int, n_rings_needed: int) -> list[float]:
        """Choose `n_rings_needed` strictly decreasing area-quantile phi levels along branch `nid`."""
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
        m_lo = min(0.06 * span, 0.012)
        hi_l = max(phi_bot + 0.10 * span, phi_top - m_hi)
        lo_l = min(phi_top - 0.10 * span, phi_bot + m_lo)
        if hi_l <= lo_l:
            hi_l = phi_top - 0.15 * span
            lo_l = phi_bot + 0.15 * span

        # For a closed far-field sink, stop the root tube at ~82% area quantile so the sink grid cap
        # naturally covers the final antipodal dome without pinching 60+ edges into a tiny pinhole!
        q_end = 0.82 if (nd.parent is None and not lg.is_open_sink) else 0.96

        b_verts = [v for v in nd.verts if phi_bot < phi[v] < phi_top]
        if len(b_verts) >= max(8, n_rings_needed * 2):
            bp = np.array([phi[v] for v in b_verts], dtype=np.float64)
            bw = np.array([vert_area[v] for v in b_verts], dtype=np.float64)
            order = np.argsort(-bp)
            bp_s = bp[order]
            cdf = np.cumsum(bw[order])
            cdf /= max(float(cdf[-1]), 1e-12)
            qs = np.linspace(0.04, q_end, n_rings_needed) if n_rings_needed > 1 else np.array([0.5 * q_end])
            levels = [float(np.clip(np.interp(q, cdf, bp_s), lo_l, hi_l)) for q in qs]
            for k in range(1, len(levels)):
                if levels[k] >= levels[k - 1] - 1e-5:
                    levels[k] = max(lo_l, levels[k - 1] - max(1e-4, 0.3 * (levels[k - 1] - lo_l) / max(n_rings_needed - k, 1)))
            return levels
        return np.linspace(hi_l, lo_l, n_rings_needed).tolist()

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
            sym_normal=n_sym if lg.is_half else None,
            sym_offset=d_sym,
        )
        if lp is not None and _polyline_length(lp, not is_open_arc) >= 1e-4:
            if align_prev is not None and ((len(align_prev) - 1 if is_open_arc else len(align_prev)) == n_edges):
                return _resample_arc_aligned_to_prev(
                    align_prev, lp, is_open_arc, n_sym if lg.is_half else None, d_sym, uniform_blend=0.72
                )
            if is_open_arc:
                return resample_open_arc(lp, n_edges, n_sym, d_sym)
            return resample_closed_loop(lp, n_edges)
        if fallback_pts is not None:
            if is_open_arc:
                return resample_open_arc(fallback_pts, n_edges, n_sym, d_sym)
            return resample_closed_loop(fallback_pts, n_edges)
        # Geometric fallback tiny circle/semicircle around landmark or subtree centroid
        br = lg.branches[nid]
        c = np.asarray(br.landmark_pos_norm if br.landmark_pos_norm else sc, dtype=np.float64)
        _, n_f, _ = projector_w.project(c[None, :])
        nv = n_f[0]
        if is_open_arc and n_sym is not None:
            c = _project_to_plane(c, n_sym, d_sym)
            t2 = np.cross(nv, n_sym)
            t2n = float(np.linalg.norm(t2))
            t2 = t2 / t2n if t2n > 1e-8 else np.array([0.0, 1.0, 0.0])
            ang = np.linspace(0.0, math.pi, n_edges + 1)
            r0 = 0.020
            pts = c[None, :] + r0 * (np.sin(ang)[:, None] * n_sym + np.cos(ang)[:, None] * t2)
            pts[0] = _project_to_plane(pts[0], n_sym, d_sym)
            pts[-1] = _project_to_plane(pts[-1], n_sym, d_sym)
            return pts
        h_v = np.array([1.0, 0.0, 0.0]) if abs(nv[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
        t1 = np.cross(h_v, nv); t1 /= max(float(np.linalg.norm(t1)), 1e-12)
        t2 = np.cross(nv, t1)
        ang = np.linspace(0.0, 2.0 * math.pi, n_edges, endpoint=False)
        return c[None, :] + 0.020 * (np.cos(ang)[:, None] * t1 + np.sin(ang)[:, None] * t2)

    def _emit_regular_tube(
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
                # Ensure consistent endpoint alignment (no twisted cross-over!)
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

    def _emit_branch_body(
        nid: int,
        top_ids: list[int],
        top_pts: np.ndarray,
        r_total: int,
        n_top: int,
        n_bot: int,
        is_open_arc: bool,
        is_leaf: bool,
        explicit_levels: list[float] | None = None,
    ) -> tuple[list[int], np.ndarray]:
        """Extrude branch `nid` across `r_total` ring spans, inserting a bridge-solver reducer if n_top != n_bot."""
        if r_total <= 0:
            return top_ids, top_pts
        levels = explicit_levels if explicit_levels is not None else _branch_ring_levels(nid, r_total)

        if n_top == n_bot:
            rings = []
            prev_p = top_pts
            for lv in levels:
                rp = _extract_ring_pts(nid, lv, n_top, is_open_arc, fallback_pts=prev_p, align_prev=prev_p)
                rings.append(rp)
                prev_p = rp
            # On a leaf branch, ring index 0 (one ring outside the cap!) is the pure val-4 rim loop!
            return _emit_regular_tube(top_ids, top_pts, rings, is_open_arc, rim_ring_idx=(0 if is_leaf else -1))

        # Reducer fires on this branch!
        # On a leaf branch, emit 1 regular buffer ring FIRST so landmark rim `r0` stays 100% pure valence-4!
        cur_ids, cur_pts = top_ids, top_pts
        start_idx = 0
        if is_leaf and r_total >= 3:
            r0_pts = _extract_ring_pts(nid, levels[0], n_top, is_open_arc, fallback_pts=cur_pts)
            cur_ids, cur_pts = _emit_regular_tube(cur_ids, cur_pts, [r0_pts], is_open_arc, rim_ring_idx=0)
            start_idx = 1

        rem_levels = levels[start_idx:]
        r_red = min(len(rem_levels), 2 if abs(n_top - n_bot) <= 4 else min(3, len(rem_levels)))
        r_red = max(2, r_red) if len(rem_levels) >= 2 else len(rem_levels)
        bot_red_lv = rem_levels[r_red - 1]
        bot_red_pts = _extract_ring_pts(nid, bot_red_lv, n_bot, is_open_arc, fallback_pts=cur_pts)

        if is_open_arc:
            assert n_sym is not None
            d_same = float(np.linalg.norm(cur_pts[0] - bot_red_pts[0]) + np.linalg.norm(cur_pts[-1] - bot_red_pts[-1]))
            d_flip = float(np.linalg.norm(cur_pts[0] - bot_red_pts[-1]) + np.linalg.norm(cur_pts[-1] - bot_red_pts[0]))
            if d_flip < d_same:
                bot_red_pts = bot_red_pts[::-1].copy()
            cur_ids, cur_pts = _emit_half_annulus_reducer(
                verts, quads, plane_verts, cur_ids, cur_pts, bot_red_pts,
                r_height=max(2, r_red), ref_Vn=md_w.Vn, ref_F=md_w.F,
                normal=n_sym, offset=d_sym,
            )
        else:
            cur_ids, cur_pts = _emit_closed_annulus_reducer(
                verts, quads, cur_ids, cur_pts, bot_red_pts,
                r_height=max(2, r_red), ref_Vn=md_w.Vn, ref_F=md_w.F,
            )

        reducer_events.append({
            "node_id": nid,
            "is_open_arc": is_open_arc,
            "n_top": n_top,
            "n_bot": n_bot,
            "r_red": r_red,
        })

        # Extrude any remaining regular rings at n_bot
        tail_levels = rem_levels[r_red:]
        if tail_levels:
            tail_rings = []
            prev_p = cur_pts
            for lv in tail_levels:
                rp = _extract_ring_pts(nid, lv, n_bot, is_open_arc, fallback_pts=prev_p, align_prev=prev_p)
                tail_rings.append(rp)
                prev_p = rp
            cur_ids, cur_pts = _emit_regular_tube(cur_ids, cur_pts, tail_rings, is_open_arc)

        return cur_ids, cur_pts

    def _build_subtree(nid: int) -> tuple[list[int], np.ndarray]:
        br = lg.branches[nid]
        nt = sol.n_top[nid]
        nb = sol.n_bot[nid]
        rr = sol.r_rings[nid]

        if br.is_leaf:
            # Extract top cap ring close to landmark core (ring 0), cap it, then extrude `rr` rings!
            # Note: `rr` includes the inset ring(s) around r0 -> total rings = rr + 1 loops (rr quad bands)
            lv_all = _branch_ring_levels(nid, rr + 1)
            top_pts = _extract_ring_pts(nid, lv_all[0], nt, br.is_open_arc)
            top_ids = _add_ring_verts(top_pts, br.is_open_arc, is_rim_anchor=False)

            cap_p, cap_q = sol.cap_dims[f"leaf_{nid}"]
            apex_np = np.asarray(br.landmark_pos_norm, dtype=np.float64) if br.landmark_pos_norm else None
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

            return _emit_branch_body(
                nid, top_ids, top_pts, r_total=rr, n_top=nt, n_bot=nb,
                is_open_arc=br.is_open_arc, is_leaf=True, explicit_levels=lv_all[1:],
            )

        # Internal saddle node: build children, emit exact w x h saddle bridge, then extrude branch!
        sd = lg.saddles[nid]
        bw = sol.bridge_w[nid]
        bh = sol.bridge_h[nid]
        sad_pos = np.asarray(sd.saddle_pos_norm, dtype=np.float64)

        if sd.kind in ("full_binary", "off_plane"):
            ca, cb = sd.children[0], sd.children[1]
            ids_a, pts_a = _build_subtree(ca)
            ids_b, pts_b = _build_subtree(cb)
            sa, sb = _pick_seam_starts_closed_closed(pts_a, pts_b, bh, sad_pos)
            merged_ids, poles = _emit_full_saddle_bridge(
                verts, quads, ids_a, ids_b, start_a=sa, start_b=sb, w=bw, h=bh,
                saddle_pos=sad_pos, projector=projector_w,
            )
            saddle_pole_indices.extend(poles)

        elif sd.kind == "mirror_pair":
            assert n_sym is not None
            ca = sd.children[0]
            ids_a, pts_a = _build_subtree(ca)
            sa = _pick_seam_start_mirror_pair(pts_a, bh, n_sym, d_sym, sad_pos)
            merged_ids, poles = _emit_mirror_pair_bridge(
                verts, quads, plane_verts, ids_a, start_a=sa, w_half=bw, h=bh,
                normal=n_sym, offset=d_sym, saddle_pos=sad_pos, projector=projector_w,
            )
            saddle_pole_indices.extend(poles)

        elif sd.kind == "on_plane":
            assert n_sym is not None
            ca, cb = sd.children[0], sd.children[1]
            ids_a, pts_a = _build_subtree(ca)
            ids_b, pts_b = _build_subtree(cb)
            merged_ids, poles = _emit_on_plane_bridge(
                verts, quads, plane_verts, ids_a, ids_b, w=bw, h_half=bh,
                normal=n_sym, offset=d_sym, saddle_pos=sad_pos, projector=projector_w,
            )
            saddle_pole_indices.extend(poles)

        elif sd.kind == "closed_to_open":
            ca, cb = sd.children[0], sd.children[1]
            ids_a, pts_a = _build_subtree(ca)
            ids_b, pts_b = _build_subtree(cb)
            sa, sb = _pick_seam_starts_closed_open(pts_a, pts_b, bh, sad_pos)
            merged_ids, poles = _emit_closed_to_open_bridge(
                verts, quads, ids_a, ids_b, start_a=sa, start_b=sb, w=bw, h=bh,
                saddle_pos=sad_pos, projector=projector_w,
            )
            saddle_pole_indices.extend(poles)
        else:
            raise ValueError(f"Unknown saddle kind {sd.kind}")

        merged_pts = np.asarray([verts[vi] for vi in merged_ids], dtype=np.float64)
        exp_len = (nt + 1) if br.is_open_arc else nt
        assert len(merged_ids) == exp_len, (
            f"Node {nid} ({sd.kind}) merged len {len(merged_ids)} != expected {exp_len}"
        )

        return _emit_branch_body(
            nid, merged_ids, merged_pts, r_total=rr, n_top=nt, n_bot=nb,
            is_open_arc=br.is_open_arc, is_leaf=False,
        )

    bot_ids, _ = _build_subtree(lg.root_id)

    # Cap closed far-field sink (leave open on open-back scans like helen_bust)
    if not lg.is_open_sink:
        cap_p, cap_q = sol.cap_dims[f"sink_{lg.root_id}"]
        sink_cap_spec = next(c for c in lg.caps if c.is_sink)
        sink_ap = np.asarray(sink_cap_spec.apex_pos_norm, dtype=np.float64) if sink_cap_spec.apex_pos_norm else None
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

    # Mirror / weld & surface relaxation
    if lg.is_half:
        assert n_sym is not None
        if lg.mode == "exact_mirror":
            # Relax half-mesh strictly on S+ with plane constraint, THEN mirror & weld -> EXACT 0.00000 symmetry!
            V_half_opt = _relax_tangential_and_untangle(
                V_work_raw, quads, md_w.Vn, md_w.F,
                pinned_verts=pinned_verts, rim_anchor_verts=rim_anchor_verts,
                plane_verts=plane_verts, sym_normal=n_sym, sym_offset=d_sym,
                enforce_exact_mirror=True, n_iters=24, step=0.45,
            )
            V_norm_opt, quads_full, plane_full = mirror_and_weld_half_mesh(
                V_half_opt, quads, plane_verts, n_sym, d_sym,
            )
        else:
            # topo_mirror: light half-relax -> mirror & weld (exact symmetric topology + centerline loop!)
            # -> full-surface relaxation onto actual S so natural scan asymmetry incurs zero error floor!
            V_half_init = _relax_tangential_and_untangle(
                V_work_raw, quads, md_w.Vn, md_w.F,
                pinned_verts=pinned_verts, rim_anchor_verts=rim_anchor_verts,
                plane_verts=plane_verts, sym_normal=n_sym, sym_offset=d_sym,
                enforce_exact_mirror=True, n_iters=8, step=0.40,
            )
            V_full_init, quads_full, plane_full = mirror_and_weld_half_mesh(
                V_half_init, quads, plane_verts, n_sym, d_sym,
            )
            # Only pin positive-side apexes lightly; allow negative-side to adapt smoothly to real S!
            V_norm_opt = _relax_tangential_and_untangle(
                V_full_init, quads_full, md_full.Vn, md_full.F,
                pinned_verts=set(), rim_anchor_verts=rim_anchor_verts,
                enforce_exact_mirror=False, n_iters=22, step=0.45,
            )
    else:
        quads_full = quads
        plane_full = set()
        V_norm_opt = _relax_tangential_and_untangle(
            V_work_raw, quads_full, md_full.Vn, md_full.F,
            pinned_verts=pinned_verts, rim_anchor_verts=rim_anchor_verts,
            enforce_exact_mirror=False, n_iters=24, step=0.45,
        )

    # Map back to original world coordinates
    V_world = V_norm_opt * md_full.diag + md_full.center[None, :]
    metrics = analyze_poly_mesh(V_world, quads_full)
    weld_rep = verify_welded_mesh(V_world, quads_full)

    # Bilateral symmetry error across K1 detected plane (in normalized bbox diag units)
    sym_err_med = 0.0
    sym_err_p95 = 0.0
    if n_sym is not None and len(V_norm_opt) > 0:
        sgn = V_norm_opt @ n_sym - d_sym
        V_ref = V_norm_opt - 2.0 * sgn[:, None] * n_sym[None, :]
        d_sym_v, _ = cKDTree(V_norm_opt).query(V_ref, k=1)
        sym_err_med = float(np.median(d_sym_v))
        sym_err_p95 = float(np.percentile(d_sym_v, 95.0))

    # Edge-length uniformity CV (std / mean across all unique edges)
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
        edge_len_mean = 0.0
        edge_len_cv = 0.0

    return {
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
    }


# ---------------------------------------------------------------------------
# Public Entry Point: End-to-End K3 Quantised Ring Mesher With Budget Control
# ---------------------------------------------------------------------------

def emit_quantised_ring_mesh(
    md: MeshData,
    L_psd: Any,
    landmarks: list[Landmark],
    sym: dict[str, Any],
    *,
    budget_tris: int = 5000,
    symmetry_mode: str = "auto",
    reducer_pole_weight: float = 0.24,
    precomputed_layout: LayoutGraph | None = None,
) -> dict[str, Any]:
    """Run complete FYM-K3 pipeline: layout graph -> MILP budget h-search -> pattern mesh -> mirror/weld -> relax."""
    t0 = time.time()
    lg = (
        precomputed_layout
        if precomputed_layout is not None
        else build_layout_graph(md, L_psd, landmarks, sym, symmetry_mode=symmetry_mode)
    )

    target_quads = max(100, int(budget_tris) // 2)
    sol = solve_budget_h(
        lg, target_quads=target_quads, tol_rel=0.04, max_iters=12,
        reducer_pole_weight=reducer_pole_weight,
    )
    out = _assemble_mesh_from_solution(lg, sol)

    # Fine-tune h once if actual emitted quad count drifted > 8.5% from target_quads
    actual_q = len(out["quads"])
    if abs(actual_q - target_quads) / target_quads > 0.085:
        h_adj = sol.target_h * math.sqrt(actual_q / target_quads)
        min_cn = 4 if target_quads <= 1100 else 6
        sol2 = quantise_layout(
            lg, target_h=h_adj, reducer_pole_weight=reducer_pole_weight, min_closed_n=min_cn,
        )
        if sol2.success:
            out2 = _assemble_mesh_from_solution(lg, sol2)
            if abs(len(out2["quads"]) - target_quads) < abs(actual_q - target_quads):
                sol = sol2
                out = out2

    out["layout_graph"] = lg
    out["quantisation"] = sol
    out["budget_tris"] = budget_tris
    out["target_quads"] = target_quads
    out["budget_err_rel"] = round((len(out["quads"]) - target_quads) / target_quads, 4)
    out["wall_s"] = round(time.time() - t0, 3)
    return out
