"""FYM-K3 Step 1: Patch-and-arc layout graph from K1 landmarks + harmonic field (half-surface mirror & full modes).

Builds a structured topological + geometric layout graph:
  - Patches: closed landmark caps, symmetry-plane half-caps, closed & half-annulus branches,
    saddle bridges (`full_binary`, `off_plane`, `mirror_pair`, `on_plane`, `closed_to_open`),
    and closed/open far-field sinks.
  - Geometric measurements per arc: top/mid/bot circumferential lengths L_top/L_mid/L_bot,
    meridional height H_merid, branch surface area, saddle gap L_w and facing seam L_h,
    and cap aspect ratios.
  - Bilateral symmetry: clips input mesh along K1's symmetry plane Pi=(n, d) and solves the
    harmonic field with natural homogeneous Neumann BC on Pi (Schwarz reflection principle).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import igl
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from common import (
    MeshData,
    boundary_vertices,
    build_positive_laplacian,
    make_mesh_data,
    vertex_adjacency_list,
)
from landmarks import Landmark
from rings_layout import (
    MergeTreeNode,
    build_global_harmonic_layout,
    extract_isolines_at_level,
    solve_harmonic_dirichlet,
)


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass
class ArcSpec:
    arc_id: str
    kind: str                 # "circ_top" | "circ_bot" | "merid" | "bridge_w" | "bridge_h"
    length: float
    is_even: bool = False
    is_on_plane: bool = False


@dataclass
class BranchSpec:
    node_id: int
    is_leaf: bool
    is_open_arc: bool
    landmark_id: str | None
    L_top: float
    L_mid: float
    L_bot: float
    H_merid: float
    area: float
    parent: int | None = None
    children: list[int] = field(default_factory=list)
    phi_hi: float = 1.0
    phi_lo: float = 0.0
    landmark_pos_norm: list[float] | None = None
    landmark_ids_full: list[str] = field(default_factory=list)


@dataclass
class SaddleSpec:
    node_id: int
    kind: str                 # "full_binary" | "off_plane" | "mirror_pair" | "on_plane" | "closed_to_open"
    children: list[int]
    L_w: float
    L_h: float
    saddle_pos_norm: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    phi: float = 0.5


@dataclass
class CapSpec:
    cap_id: str
    node_id: int
    is_open_arc: bool         # True => half-cap on symmetry plane (m = 2*p_half + q)
    is_sink: bool
    aspect_ratio: float = 0.5 # target p_side / (p_side + q_side) in (0.15, 0.85)
    apex_pos_norm: list[float] | None = None


@dataclass
class LayoutGraph:
    mode: str                                       # "exact_mirror" | "topo_mirror" | "full"
    is_half: bool
    is_open_sink: bool
    root_id: int
    branches: dict[int, BranchSpec]
    saddles: dict[int, SaddleSpec]
    caps: list[CapSpec]
    mirror_branch_pairs: list[tuple[int, int]]      # used in full mode for paired landmarks
    total_area_full: float
    n_active_landmarks_full: int
    # Auxiliary geometry carried through to mesher_v2 (not needed for pure MILP unit tests)
    sym_normal: np.ndarray | None = None
    sym_offset: float = 0.0
    pt2surf_med: float = 0.0
    pt2surf_p95: float = 0.0
    md_work: MeshData | None = None                 # md_half if is_half else md_full
    md_full: MeshData | None = None
    phi: np.ndarray | None = None
    nodes: dict[int, MergeTreeNode] = field(default_factory=dict)
    subtree_verts: dict[int, set[int]] = field(default_factory=dict)
    subtree_cents: dict[int, np.ndarray] = field(default_factory=dict)
    plane_verts: set[int] = field(default_factory=set)
    sink_verts: list[int] = field(default_factory=list)
    active_landmarks_meta: list[dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Geometry Helpers: Half-Mesh Clipping & Point-to-Surface Symmetry Check
# ---------------------------------------------------------------------------

def measure_pt2surf_asymmetry(
    md: MeshData,
    normal: np.ndarray,
    offset: float,
    max_samples: int = 8000,
) -> tuple[float, float, float]:
    """Return (mean, median, p95) point-to-surface reflection distance across plane (normal, offset)."""
    n = np.asarray(normal, dtype=np.float64)
    n = n / max(float(np.linalg.norm(n)), 1e-12)
    pts = md.Vn
    if len(pts) > max_samples:
        rng = np.random.default_rng(1)
        idx = rng.choice(len(pts), size=max_samples, replace=False)
        pts = pts[idx]
    sgn = pts @ n - float(offset)
    ref = pts - 2.0 * sgn[:, None] * n[None, :]
    sqd, _, _ = igl.point_mesh_squared_distance(ref, md.Vn, md.F)
    d = np.sqrt(np.maximum(np.asarray(sqd, dtype=np.float64), 0.0))
    return float(np.mean(d)), float(np.median(d)), float(np.percentile(d, 95.0))


def clip_half_mesh(
    Vn: np.ndarray,
    F: np.ndarray,
    normal: np.ndarray,
    offset: float,
) -> dict[str, Any]:
    """Exact triangle clip of (Vn, F) keeping the positive half-space n . x >= offset.

    Keeps the largest connected component and reports plane vertices, original open-boundary
    vertices, and boundary loop count.
    """
    n = np.asarray(normal, dtype=np.float64)
    n = n / max(float(np.linalg.norm(n)), 1e-12)
    d = float(offset)

    s = Vn @ n - d
    # Nudge exact/near-zero vertices slightly positive so no zero-area degenerate splits occur
    on_zero = np.abs(s) < 1e-9
    s_eff = np.where(on_zero, 1e-9, s)

    verts: list[list[float]] = Vn.tolist()
    edge_mid: dict[tuple[int, int], int] = {}
    cut_verts: set[int] = set(int(i) for i in np.where(on_zero)[0])

    def _cut_v(a: int, b: int) -> int:
        key = (a, b) if a < b else (b, a)
        if key not in edge_mid:
            t = float(s_eff[a] / (s_eff[a] - s_eff[b]))
            t = max(0.0, min(1.0, t))
            p = (1.0 - t) * Vn[a] + t * Vn[b]
            p = p - (float(p @ n) - d) * n
            vid = len(verts)
            verts.append(p.tolist())
            edge_mid[key] = vid
            cut_verts.add(vid)
        return edge_mid[key]

    faces: list[list[int]] = []
    for tri in F:
        idx = [int(tri[0]), int(tri[1]), int(tri[2])]
        pos = [bool(s_eff[i] >= 0.0) for i in idx]
        np_cnt = sum(pos)
        if np_cnt == 0:
            continue
        if np_cnt == 3:
            faces.append(idx)
        elif np_cnt == 1:
            k = pos.index(True)
            a, b, c = idx[k], idx[(k + 1) % 3], idx[(k + 2) % 3]
            ab = _cut_v(a, b)
            ac = _cut_v(a, c)
            if len({a, ab, ac}) == 3:
                faces.append([a, ab, ac])
        else:
            k = pos.index(False)
            c, a, b = idx[k], idx[(k + 1) % 3], idx[(k + 2) % 3]
            ac = _cut_v(a, c)
            bc = _cut_v(b, c)
            if len({a, b, bc}) == 3:
                faces.append([a, b, bc])
            if len({a, bc, ac}) == 3:
                faces.append([a, bc, ac])

    V_raw = np.asarray(verts, dtype=np.float64)
    F_raw = np.asarray(faces, dtype=np.int64)
    if len(F_raw) == 0:
        return {"valid": False, "reason": "empty_half_clip"}

    # Drop tiny/degenerate clipped slivers
    e1 = V_raw[F_raw[:, 1]] - V_raw[F_raw[:, 0]]
    e2 = V_raw[F_raw[:, 2]] - V_raw[F_raw[:, 0]]
    dbl = np.linalg.norm(np.cross(e1, e2), axis=1)
    F_raw = F_raw[dbl > 1e-15]
    if len(F_raw) == 0:
        return {"valid": False, "reason": "degenerate_half_clip"}

    # Keep largest connected component by area
    edges = np.vstack([F_raw[:, [0, 1]], F_raw[:, [1, 2]], F_raw[:, [2, 0]]])
    adj = sp.csr_matrix(
        (np.ones(len(edges), dtype=np.int8), (edges[:, 0], edges[:, 1])),
        shape=(len(V_raw), len(V_raw)),
    )
    n_comp, labels = sp.csgraph.connected_components(adj + adj.T, directed=False)
    if n_comp > 1:
        f_comp = labels[F_raw[:, 0]]
        f_area = 0.5 * np.linalg.norm(
            np.cross(V_raw[F_raw[:, 1]] - V_raw[F_raw[:, 0]], V_raw[F_raw[:, 2]] - V_raw[F_raw[:, 0]]),
            axis=1,
        )
        comp_areas = np.bincount(f_comp, weights=f_area, minlength=n_comp)
        main_c = int(np.argmax(comp_areas))
        F_raw = F_raw[f_comp == main_c]

    used = np.unique(F_raw.ravel())
    remap = np.full(len(V_raw), -1, dtype=np.int64)
    remap[used] = np.arange(len(used), dtype=np.int64)
    Vh = V_raw[used].copy()
    Fh = remap[F_raw].copy()

    # Snap exact plane vertices strictly onto Pi and classify boundary vertices
    bnd = set(int(v) for v in boundary_vertices(Fh, len(Vh)))
    plane_dist = np.abs(Vh @ n - d)
    plane_verts: set[int] = set()
    orig_bnd_verts: set[int] = set()
    for v in bnd:
        if plane_dist[v] <= 1e-5:
            Vh[v] = Vh[v] - (float(Vh[v] @ n) - d) * n
            plane_verts.add(v)
        else:
            orig_bnd_verts.add(v)

    # Count boundary loops
    directed: set[tuple[int, int]] = set()
    for a, b, c in Fh:
        ia, ib, ic = int(a), int(b), int(c)
        directed.add((ia, ib)); directed.add((ib, ic)); directed.add((ic, ia))
    nxt_map: dict[int, list[int]] = {}
    for u, v in directed:
        if (v, u) not in directed:
            nxt_map.setdefault(u, []).append(v)
    vis: set[tuple[int, int]] = set()
    bnd_loops: list[list[int]] = []
    for u0, targets in nxt_map.items():
        for v0 in targets:
            if (u0, v0) in vis:
                continue
            lp = [u0]
            vis.add((u0, v0))
            cur = v0
            while cur != u0:
                lp.append(cur)
                cands = [w for w in nxt_map.get(cur, []) if (cur, w) not in vis]
                if not cands:
                    break
                vis.add((cur, cands[0]))
                cur = cands[0]
            bnd_loops.append(lp)

    # Build MeshData preserving the original normalized coordinate system (center=0, diag=1 on Vh)
    e1h = Vh[Fh[:, 1]] - Vh[Fh[:, 0]]
    e2h = Vh[Fh[:, 2]] - Vh[Fh[:, 0]]
    cross = np.cross(e1h, e2h)
    dbl_h = np.linalg.norm(cross, axis=1)
    FA = 0.5 * dbl_h
    FN = cross / np.maximum(dbl_h[:, None], 1e-15)
    N = np.zeros_like(Vh)
    for k in range(3):
        np.add.at(N, Fh[:, k], cross)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-15)
    md_half = MeshData(
        V=Vh.copy(), F=Fh, center=np.zeros(3, dtype=np.float64), diag=1.0,
        Vn=Vh, N=N, FN=FN, FA=FA,
    )

    return {
        "valid": True,
        "md_half": md_half,
        "plane_verts": plane_verts,
        "orig_bnd_verts": orig_bnd_verts,
        "n_bnd_loops": len(bnd_loops),
        "bnd_loop_lens": sorted([len(lp) for lp in bnd_loops], reverse=True),
    }


def _mesh_edge_graph(md: MeshData) -> sp.csr_matrix:
    n = len(md.Vn)
    edges = np.vstack([md.F[:, [0, 1]], md.F[:, [1, 2]], md.F[:, [2, 0]]])
    elens = np.linalg.norm(md.Vn[edges[:, 0]] - md.Vn[edges[:, 1]], axis=1)
    r = np.concatenate([edges[:, 0], edges[:, 1]])
    c = np.concatenate([edges[:, 1], edges[:, 0]])
    d = np.concatenate([elens, elens])
    return sp.csr_matrix((d, (r, c)), shape=(n, n))


def _polyline_length(pts: np.ndarray, closed: bool) -> float:
    if len(pts) < 2:
        return 0.0
    if closed:
        nxt = np.roll(pts, -1, axis=0)
        return float(np.sum(np.linalg.norm(nxt - pts, axis=1)))
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


def _select_isoline_for_branch(
    polys: list[dict[str, Any]],
    comp_verts: set[int],
    ref_centroid: np.ndarray,
    is_open_arc: bool,
    sym_normal: np.ndarray | None = None,
    sym_offset: float = 0.0,
) -> np.ndarray | None:
    """Select the unique closed loop or open plane-anchored semicircular arc enclosing `comp_verts`."""
    cands = [p for p in polys if (p["closed"] == (not is_open_arc)) and len(p["points"]) >= 3]
    if not cands:
        return None

    best_p = None
    best_score = -1e9
    for p in cands:
        hv = p["high_verts"]
        overlap = len(hv & comp_verts) / max(len(hv), 1)
        cdist = float(np.linalg.norm(p["points"].mean(axis=0) - ref_centroid))
        plane_pen = 0.0
        if is_open_arc and sym_normal is not None:
            pts = p["points"]
            e0 = abs(float(pts[0] @ sym_normal) - sym_offset)
            e1 = abs(float(pts[-1] @ sym_normal) - sym_offset)
            plane_pen = 10.0 * (e0 + e1)
        score = 3.5 * overlap - cdist - plane_pen
        if score > best_score:
            best_score = score
            best_p = p

    if best_p is None:
        return None
    pts = best_p["points"].copy()
    if is_open_arc and sym_normal is not None:
        # Snap endpoints strictly onto symmetry plane Pi
        for idx in (0, -1):
            pts[idx] = pts[idx] - (float(pts[idx] @ sym_normal) - sym_offset) * sym_normal
    return pts


def _estimate_cap_aspect(
    pts: np.ndarray,
    is_open_arc: bool,
    sym_normal: np.ndarray | None = None,
) -> float:
    """Return target aspect ratio p_side / (p_side + q_side) in [0.2, 0.8] for a grid cap."""
    if len(pts) < 3:
        return 0.5
    if is_open_arc and sym_normal is not None:
        # Side q runs along the chord on symmetry plane; p_half runs perpendicular into S+
        chord_vec = pts[-1] - pts[0]
        q_len = float(np.linalg.norm(chord_vec))
        # Height perpendicular to symmetry plane
        d_perp = np.abs((pts - pts[0]) @ sym_normal)
        p_half_len = float(np.max(d_perp))
        # In half-cap: m = 2*p_half + q -> target fraction for 2*p_half vs m
        tot = max(2.0 * p_half_len + q_len, 1e-6)
        return float(np.clip((2.0 * p_half_len) / tot, 0.22, 0.78))
    cent = pts.mean(axis=0)
    _, svals, _ = np.linalg.svd(pts - cent[None, :], full_matrices=False)
    if len(svals) < 2 or svals[0] < 1e-9:
        return 0.5
    # Ratio of minor to (major + minor)
    r = float(svals[1] / max(svals[0] + svals[1], 1e-9))
    return float(np.clip(r, 0.25, 0.75))


def _measure_saddle_gap_and_seam(
    pts_a: np.ndarray | None,
    pts_b: np.ndarray | None,
    kind: str,
    saddle_pos: np.ndarray,
    sym_normal: np.ndarray | None = None,
    sym_offset: float = 0.0,
) -> tuple[float, float]:
    """Measure geometric saddle gap distance L_w and facing seam length L_h directly from child isolines."""
    if kind == "mirror_pair":
        if pts_a is None or len(pts_a) < 3 or sym_normal is None:
            return 0.03, 0.06
        d_plane = np.abs(pts_a @ sym_normal - sym_offset)
        L_w_half = max(float(np.min(d_plane)), 0.008)
        # Facing sub-arc of closed loop A close to the symmetry plane
        perim_a = _polyline_length(pts_a, closed=True)
        thresh = max(2.2 * L_w_half, 0.035)
        near_frac = float(np.mean(d_plane <= thresh))
        L_h = float(np.clip(near_frac * perim_a, 0.16 * perim_a, 0.44 * perim_a))
        return L_w_half, max(L_h, 0.015)

    if pts_a is None or pts_b is None or len(pts_a) < 2 or len(pts_b) < 2:
        return 0.03, 0.06

    if kind == "on_plane":
        # Facing endpoints on Pi: either (a[-1], b[0]) or (b[-1], a[0])
        d1 = float(np.linalg.norm(pts_a[-1] - pts_b[0]))
        d2 = float(np.linalg.norm(pts_b[-1] - pts_a[0]))
        L_w = max(min(d1, d2), 0.010)
        la = _polyline_length(pts_a, closed=False)
        lb = _polyline_length(pts_b, closed=False)
        # Distance from A to B along the facing region near Pi
        d_ab, _ = cKDTree(pts_b).query(pts_a, k=1)
        thresh = max(2.2 * L_w, 0.04)
        near_frac = float(np.mean(d_ab <= thresh))
        l_min = min(la, lb)
        L_h_half = float(np.clip(near_frac * la, 0.16 * l_min, 0.45 * l_min))
        return L_w, max(L_h_half, 0.012)

    # full_binary / off_plane / closed_to_open
    closed_a = True
    closed_b = (kind != "closed_to_open")
    d_ab, _ = cKDTree(pts_b).query(pts_a, k=1)
    L_w = max(float(np.min(d_ab)), 0.010)
    la = _polyline_length(pts_a, closed=closed_a)
    lb = _polyline_length(pts_b, closed=closed_b)
    thresh = max(2.2 * L_w, 0.04)
    near_a = float(np.mean(d_ab <= thresh)) * la
    l_min = min(la, lb)
    L_h = float(np.clip(near_a, 0.16 * l_min, 0.44 * l_min))
    return L_w, max(L_h, 0.015)


# ---------------------------------------------------------------------------
# Half-Surface Harmonic Layout & Superlevel Sweep
# ---------------------------------------------------------------------------

def _build_half_harmonic_tree(
    md_full: MeshData,
    half_info: dict[str, Any],
    landmarks: list[Landmark],
    sym_normal: np.ndarray,
    sym_offset: float,
) -> dict[str, Any]:
    """Map symmetric landmarks onto S+, solve harmonic PDE with Neumann BC on Pi, extract half merge tree."""
    md_h: MeshData = half_info["md_half"]
    plane_verts: set[int] = half_info["plane_verts"]
    orig_bnd_verts: set[int] = half_info["orig_bnd_verts"]
    n_v = len(md_h.Vn)
    nbrs = vertex_adjacency_list(md_h.F, n_v)
    G = _mesh_edge_graph(md_h)
    L_half, _ = build_positive_laplacian(md_h.Vn, md_h.F)

    n_u = sym_normal / max(float(np.linalg.norm(sym_normal)), 1e-12)
    plane_list = sorted(plane_verts)
    plane_tree = cKDTree(md_h.Vn[plane_list])

    # Interior vertices at least 2 hops away from plane_verts (for off-plane landmarks)
    near_plane = set(plane_verts)
    for pv in list(plane_verts):
        near_plane.update(nbrs[pv])
    int_list = [v for v in range(n_v) if v not in near_plane]
    if not int_list:
        int_list = [v for v in range(n_v) if v not in plane_verts]
    int_tree = cKDTree(md_h.Vn[int_list])

    # Build deduplicated symmetric landmark set on S+
    by_id = {lm.id: lm for lm in landmarks}
    seen_pairs: set[str] = set()
    half_lms: list[dict[str, Any]] = []

    for lm in landmarks:
        if lm.id in seen_pairs:
            continue
        p = np.asarray(lm.pos_norm, dtype=np.float64)
        if lm.symmetry_role == "midline":
            seen_pairs.add(lm.id)
            p_proj = p - (float(p @ n_u) - sym_offset) * n_u
            _, idx_p = plane_tree.query(p_proj, k=1)
            v_h = int(plane_list[int(idx_p)])
            half_lms.append({
                "id": lm.id,
                "kind": lm.kind,
                "on_plane": True,
                "vertex": v_h,
                "pos_norm": md_h.Vn[v_h].tolist(),
                "radius_norm": float(lm.radius_norm),
                "full_ids": [lm.id],
            })
        elif lm.symmetry_role == "paired" and lm.paired_with and lm.paired_with in by_id:
            other = by_id[lm.paired_with]
            seen_pairs.add(lm.id)
            seen_pairs.add(other.id)
            p1 = np.asarray(lm.pos_norm, dtype=np.float64)
            p2 = np.asarray(other.pos_norm, dtype=np.float64)
            s1 = float(p1 @ n_u) - sym_offset
            s2 = float(p2 @ n_u) - sym_offset
            # Reflect the negative partner to the positive side and average for clean symmetric center
            if s1 >= s2:
                p_pos, p_neg, pos_lm = p1, p2, lm
            else:
                p_pos, p_neg, pos_lm = p2, p1, other
            s_neg = float(p_neg @ n_u) - sym_offset
            p_neg_ref = p_neg - 2.0 * s_neg * n_u
            p_avg = 0.5 * (p_pos + p_neg_ref)
            # Ensure strictly on positive side
            if float(p_avg @ n_u) - sym_offset < 0.01:
                p_avg = p_pos
            _, idx_i = int_tree.query(p_avg, k=1)
            v_h = int(int_list[int(idx_i)])
            half_lms.append({
                "id": pos_lm.id,
                "kind": pos_lm.kind,
                "on_plane": False,
                "vertex": v_h,
                "pos_norm": md_h.Vn[v_h].tolist(),
                "radius_norm": 0.5 * (float(lm.radius_norm) + float(other.radius_norm)),
                "full_ids": [lm.id, other.id],
            })

    # Spatial deduplication in case two projected landmarks collided on S+
    dedup_lms: list[dict[str, Any]] = []
    for hl in half_lms:
        ph = np.asarray(hl["pos_norm"], dtype=np.float64)
        if any(float(np.linalg.norm(ph - np.asarray(ex["pos_norm"]))) < 0.030 for ex in dedup_lms):
            continue
        dedup_lms.append(hl)
    half_lms = dedup_lms

    if len(half_lms) == 0:
        return {"valid": False, "reason": "no_symmetric_landmarks_on_half"}

    K_h = len(half_lms)
    d_per_lm = np.zeros((K_h, n_v), dtype=np.float64)
    for k, hl in enumerate(half_lms):
        d_per_lm[k] = sp.csgraph.dijkstra(G, directed=False, indices=hl["vertex"])

    pair_d = np.full((K_h, K_h), 1e9, dtype=np.float64)
    for i in range(K_h):
        for j in range(K_h):
            if i != j:
                pair_d[i, j] = d_per_lm[i, half_lms[j]["vertex"]]

    # Distance to symmetry plane for off-plane landmarks so their source disks stay strictly interior!
    d_to_plane = sp.csgraph.dijkstra(G, directed=False, indices=plane_list, min_only=True)

    source_disks: list[set[int]] = []
    used_src: set[int] = set()
    for k, hl in enumerate(half_lms):
        min_nb = float(pair_d[k].min()) if K_h > 1 else 0.5
        r_disk = min(float(np.clip(0.32 * hl["radius_norm"], 0.010, 0.028)), 0.24 * min_nb)
        if not hl["on_plane"]:
            r_disk = min(r_disk, 0.45 * float(d_to_plane[hl["vertex"]]))
        disk = set(int(v) for v in np.where(d_per_lm[k] <= r_disk)[0])
        disk.add(hl["vertex"])
        clean_disk: set[int] = set()
        for v in disk:
            if not hl["on_plane"]:
                if v in plane_verts or any(nb in plane_verts for nb in nbrs[v]):
                    continue
            if K_h == 1 or d_per_lm[k, v] < 0.72 * min(d_per_lm[j, v] for j in range(K_h) if j != k):
                if v not in used_src and all(nb not in used_src for nb in nbrs[v]):
                    clean_disk.add(v)
        if not clean_disk:
            clean_disk = {hl["vertex"]}
        source_disks.append(clean_disk)
        used_src |= clean_disk

    # Far-field sink on S+: open back boundary (orig_bnd_verts) OR antipodal half-disk ON plane_verts!
    d_to_any_src = np.min(d_per_lm, axis=0)
    is_open_sink = False
    sink_verts: set[int] = set()
    if len(orig_bnd_verts) >= 12:
        safe_bnd = [
            int(v) for v in orig_bnd_verts
            if v not in used_src and all(nb not in used_src for nb in nbrs[v])
        ]
        if len(safe_bnd) >= 10:
            sink_verts = set(safe_bnd)
            is_open_sink = True

    if not sink_verts:
        # Pick plane vertex farthest from all sources so the mirrored sink is ONE symmetric occiput cap!
        cand_plane = [
            v for v in plane_list
            if v not in used_src and all(nb not in used_src for nb in nbrs[v])
        ]
        if not cand_plane:
            cand_plane = [v for v in range(n_v) if v not in used_src]
        v_sink = max(cand_plane, key=lambda v: float(d_to_any_src[v]))
        d_sink = sp.csgraph.dijkstra(G, directed=False, indices=v_sink)
        r_sink = min(0.030, 0.24 * float(d_to_any_src[v_sink]))
        cand_sink = np.where(d_sink <= r_sink)[0]
        sink_verts = {
            int(v) for v in cand_sink
            if v not in used_src and all(nb not in used_src for nb in nbrs[v])
        }
        if not sink_verts:
            sink_verts = {v_sink}

    src_list = sorted(used_src)
    sink_list = sorted(sink_verts - used_src)
    fixed_idx = np.array(src_list + sink_list, dtype=np.int64)
    fixed_vals = np.concatenate([np.ones(len(src_list)), np.zeros(len(sink_list))])
    phi = solve_harmonic_dirichlet(L_half, fixed_idx, fixed_vals)

    # Superlevel sweep on S+ tracking `is_open_arc` (plane touch -> mirror_pair saddle!)
    nodes: dict[int, MergeTreeNode] = {}
    node_open: dict[int, bool] = {}
    saddle_kind_map: dict[int, str] = {}
    uf_parent: dict[int, int] = {}
    comp_to_node: dict[int, int] = {}
    active = np.zeros(n_v, dtype=bool)

    def _find(x: int) -> int:
        while uf_parent[x] != x:
            uf_parent[x] = uf_parent[uf_parent[x]]
            x = uf_parent[x]
        return x

    for k, (hl, disk) in enumerate(zip(half_lms, source_disks)):
        rep = min(disk)
        nodes[k] = MergeTreeNode(
            node_id=k, is_leaf=True, landmark_id=hl["id"],
            phi_hi=1.0, phi_lo=0.0, verts=sorted(disk),
        )
        node_open[k] = bool(hl["on_plane"])
        for v in disk:
            active[v] = True
            uf_parent[v] = rep
        comp_to_node[rep] = k

    next_nid = K_h
    sink_set = set(sink_list)
    free_verts = [v for v in range(n_v) if (not active[v]) and (v not in sink_set)]
    free_verts.sort(key=lambda v: (-float(phi[v]), v))

    def _promote_mirror_pair(rep: int, v_touch: int, phi_s: float) -> int:
        nonlocal next_nid
        child_id = comp_to_node[rep]
        nodes[child_id].phi_lo = phi_s
        new_id = next_nid
        next_nid += 1
        nodes[child_id].parent = new_id
        nodes[new_id] = MergeTreeNode(
            node_id=new_id, is_leaf=False, landmark_id=None,
            phi_hi=phi_s, phi_lo=0.0,
            children=[child_id],
            saddle_vertex=v_touch,
            saddle_pos_norm=md_h.Vn[v_touch].tolist(),
            verts=[v_touch],
        )
        node_open[new_id] = True
        saddle_kind_map[new_id] = "mirror_pair"
        comp_to_node[rep] = new_id
        return new_id

    for v in free_verts:
        active[v] = True
        adj_reps = {_find(nb) for nb in nbrs[v] if active[nb]}
        adj_valid = sorted([r for r in adj_reps if r in comp_to_node], key=lambda r: comp_to_node[r])
        if not adj_valid:
            uf_parent[v] = v
            continue

        phi_s = float(phi[v])
        on_pl = v in plane_verts

        # If vertex lies on symmetry plane, promote any touching closed interior component FIRST!
        if on_pl:
            for r in adj_valid:
                nid_r = comp_to_node[r]
                if not node_open[nid_r]:
                    _promote_mirror_pair(r, v, phi_s)

        if len(adj_valid) == 1:
            rep = adj_valid[0]
            uf_parent[v] = rep
            nodes[comp_to_node[rep]].verts.append(v)
        else:
            cur_rep = adj_valid[0]
            for other_rep in adj_valid[1:]:
                n_a = comp_to_node[cur_rep]
                n_b = comp_to_node[other_rep]
                oa = node_open[n_a]
                ob = node_open[n_b]

                if (not oa) and (not ob):
                    skind = "off_plane"
                    ch_pair = [n_a, n_b]
                    res_open = False
                elif oa and ob:
                    skind = "on_plane"
                    ch_pair = [n_a, n_b]
                    res_open = True
                else:
                    skind = "closed_to_open"
                    ch_pair = [n_a, n_b] if (not oa) else [n_b, n_a]
                    res_open = True

                nodes[n_a].phi_lo = phi_s
                nodes[n_b].phi_lo = phi_s
                new_id = next_nid
                next_nid += 1
                nodes[n_a].parent = new_id
                nodes[n_b].parent = new_id
                nodes[new_id] = MergeTreeNode(
                    node_id=new_id, is_leaf=False, landmark_id=None,
                    phi_hi=phi_s, phi_lo=0.0,
                    children=ch_pair,
                    saddle_vertex=v,
                    saddle_pos_norm=md_h.Vn[v].tolist(),
                    verts=[v],
                )
                node_open[new_id] = res_open
                saddle_kind_map[new_id] = skind
                uf_parent[other_rep] = cur_rep
                uf_parent[v] = cur_rep
                comp_to_node[cur_rep] = new_id

    # Attach any remaining disconnected roots cleanly (guard against numerical ties near sink)
    roots = [nid for nid, nd in nodes.items() if nd.parent is None]
    roots.sort(key=lambda nid: len(nodes[nid].verts), reverse=True)
    while len(roots) > 1:
        r_a, r_b = roots[0], roots[1]
        phi_s = min(nodes[r_a].phi_hi, nodes[r_b].phi_hi) * 0.5
        oa, ob = node_open[r_a], node_open[r_b]
        if (not oa) and (not ob):
            skind, ch_pair, res_open = "off_plane", [r_a, r_b], False
        elif oa and ob:
            skind, ch_pair, res_open = "on_plane", [r_a, r_b], True
        else:
            skind = "closed_to_open"
            ch_pair = [r_a, r_b] if (not oa) else [r_b, r_a]
            res_open = True
        nodes[r_a].phi_lo = phi_s
        nodes[r_b].phi_lo = phi_s
        new_id = next_nid
        next_nid += 1
        nodes[r_a].parent = new_id
        nodes[r_b].parent = new_id
        nodes[new_id] = MergeTreeNode(
            node_id=new_id, is_leaf=False, landmark_id=None,
            phi_hi=phi_s, phi_lo=0.0, children=ch_pair,
            saddle_vertex=sink_list[0],
            saddle_pos_norm=md_h.Vn[sink_list[0]].tolist(),
            verts=[],
        )
        node_open[new_id] = res_open
        saddle_kind_map[new_id] = skind
        roots = [new_id] + roots[2:]

    root_id = roots[0]
    # Ensure root touches symmetry plane so mirroring forms ONE connected symmetric surface
    if not node_open[root_id]:
        phi_s = max(0.05, 0.5 * nodes[root_id].phi_hi)
        v_pl = min(plane_list, key=lambda v: abs(float(phi[v]) - phi_s))
        nodes[root_id].phi_lo = phi_s
        new_id = next_nid
        next_nid += 1
        nodes[root_id].parent = new_id
        nodes[new_id] = MergeTreeNode(
            node_id=new_id, is_leaf=False, landmark_id=None,
            phi_hi=phi_s, phi_lo=0.0, children=[root_id],
            saddle_vertex=v_pl, saddle_pos_norm=md_h.Vn[v_pl].tolist(),
            verts=[],
        )
        node_open[new_id] = True
        saddle_kind_map[new_id] = "mirror_pair"
        root_id = new_id

    return {
        "valid": True,
        "md_half": md_h,
        "phi": phi,
        "nodes": nodes,
        "node_open": node_open,
        "saddle_kind_map": saddle_kind_map,
        "root_id": root_id,
        "is_open_sink": is_open_sink,
        "sink_verts": sink_list,
        "plane_verts": plane_verts,
        "half_lms": half_lms,
    }


# ---------------------------------------------------------------------------
# Public Entry Point: Build LayoutGraph (Half-Mirror OR Full)
# ---------------------------------------------------------------------------

def build_layout_graph(
    md: MeshData,
    L_psd: sp.csc_matrix,
    landmarks: list[Landmark],
    sym: dict[str, Any],
    symmetry_mode: str = "auto",
    exact_asym_med_gate: float = 0.0035,
    exact_p95_gate: float = 0.015,
    topo_asym_med_gate: float = 0.015,
    topo_p95_gate: float = 0.035,
) -> LayoutGraph:
    """Build the complete patch-and-arc LayoutGraph from K1 landmarks + harmonic field.

    symmetry_mode:
      - 'auto': 'exact_mirror' if asym_med<=0.0035 & p95<=0.015 & single-loop half,
                'topo_mirror' if asym_med<=0.015 & p95<=0.035 & single-loop half,
                else 'full' (with MILP paired-arc symmetry constraints).
      - 'exact_mirror' / 'topo_mirror' / 'full': force requested mode (falls back to 'full' if half-clip invalid).
    """
    n_sym = np.asarray(sym["normal"], dtype=np.float64)
    n_sym = n_sym / max(float(np.linalg.norm(n_sym)), 1e-12)
    d_sym = float(sym["offset"])
    asym_med = float(sym.get("asym_med", 1.0))
    _, pt2_med, pt2_p95 = measure_pt2surf_asymmetry(md, n_sym, d_sym)

    # Probe half-mesh clip when mirroring might be used
    use_half = False
    chosen_mode = "full"
    half_tree: dict[str, Any] | None = None

    want_half = symmetry_mode in ("auto", "exact_mirror", "topo_mirror")
    if want_half:
        if symmetry_mode == "auto":
            if asym_med <= exact_asym_med_gate and pt2_p95 <= exact_p95_gate:
                cand_mode = "exact_mirror"
            elif asym_med <= topo_asym_med_gate and pt2_p95 <= topo_p95_gate:
                cand_mode = "topo_mirror"
            else:
                cand_mode = "full"
        else:
            cand_mode = symmetry_mode

        if cand_mode in ("exact_mirror", "topo_mirror"):
            hclip = clip_half_mesh(md.Vn, md.F, n_sym, d_sym)
            if hclip.get("valid") and hclip["n_bnd_loops"] == 1:
                ht = _build_half_harmonic_tree(md, hclip, landmarks, n_sym, d_sym)
                if ht.get("valid"):
                    use_half = True
                    chosen_mode = cand_mode
                    half_tree = ht

    # Build either half-surface or full-surface harmonic tree
    if use_half and half_tree is not None:
        md_w: MeshData = half_tree["md_half"]
        phi: np.ndarray = half_tree["phi"]
        nodes: dict[int, MergeTreeNode] = half_tree["nodes"]
        node_open: dict[int, bool] = half_tree["node_open"]
        saddle_kind_map: dict[int, str] = half_tree["saddle_kind_map"]
        root_id: int = half_tree["root_id"]
        is_open_sink: bool = half_tree["is_open_sink"]
        sink_verts: list[int] = half_tree["sink_verts"]
        plane_verts: set[int] = half_tree["plane_verts"]
        half_lms = half_tree["half_lms"]
        lm_by_id = {h["id"]: h for h in half_lms}
        n_active_full = sum(len(h["full_ids"]) for h in half_lms)
        active_meta = half_lms
        mirror_pairs: list[tuple[int, int]] = []
    else:
        chosen_mode = "full"
        use_half = False
        glob = build_global_harmonic_layout(md, L_psd, landmarks)
        md_w = md
        phi = glob["phi"]
        nodes = glob["nodes"]
        node_open = {nid: False for nid in nodes}
        saddle_kind_map = {nid: "full_binary" for nid, nd in nodes.items() if not nd.is_leaf}
        root_id = glob["root_id"]
        is_open_sink = bool(glob["is_open_sink"])
        sink_verts = list(glob["sink_verts"])
        plane_verts = set()
        lm_by_id = {
            lm.id: {
                "id": lm.id,
                "kind": lm.kind,
                "on_plane": False,
                "vertex": lm.vertex,
                "pos_norm": lm.pos_norm,
                "radius_norm": lm.radius_norm,
                "full_ids": [lm.id],
                "paired_with": lm.paired_with,
            }
            for lm in landmarks
        }
        n_active_full = len(landmarks)
        active_meta = list(lm_by_id.values())

        # Identify mirrored leaf pairs (and any mirrored internal branch pairs) for MILP equality
        lid_to_nid = {nd.landmark_id: nid for nid, nd in nodes.items() if nd.is_leaf and nd.landmark_id}
        pair_map: dict[int, int] = {}
        mirror_pairs = []
        seen_p: set[tuple[int, int]] = set()
        for lm in landmarks:
            if lm.symmetry_role == "paired" and lm.paired_with:
                n1 = lid_to_nid.get(lm.id)
                n2 = lid_to_nid.get(lm.paired_with)
                if n1 is not None and n2 is not None and n1 != n2:
                    key = (min(n1, n2), max(n1, n2))
                    if key not in seen_p:
                        seen_p.add(key)
                        mirror_pairs.append(key)
                    pair_map[n1] = n2
                    pair_map[n2] = n1
        # Propagate mirror pairing upward to internal nodes whose children are mirrored pairs!
        changed = True
        while changed:
            changed = False
            internal_ids = [nid for nid, nd in nodes.items() if not nd.is_leaf and nid not in pair_map]
            for i in range(len(internal_ids)):
                u = internal_ids[i]
                cu = set(nodes[u].children)
                cu_m = {pair_map.get(c, c) for c in cu}
                for j in range(i + 1, len(internal_ids)):
                    v = internal_ids[j]
                    if v in pair_map:
                        continue
                    if set(nodes[v].children) == cu_m and cu != cu_m:
                        key = (min(u, v), max(u, v))
                        if key not in seen_p:
                            seen_p.add(key)
                            mirror_pairs.append(key)
                        pair_map[u] = v
                        pair_map[v] = u
                        changed = True
                        break

    # Precompute subtree vertex sets, centroids, and vertex areas on md_w
    vert_area = np.zeros(len(md_w.Vn), dtype=np.float64)
    for k in range(3):
        np.add.at(vert_area, md_w.F[:, k], md_w.FA / 3.0)

    subtree_v: dict[int, set[int]] = {}
    subtree_c: dict[int, np.ndarray] = {}

    def _collect_sub(nid: int) -> set[int]:
        if nid in subtree_v:
            return subtree_v[nid]
        s = set(nodes[nid].verts)
        for ch in nodes[nid].children:
            s |= _collect_sub(ch)
        subtree_v[nid] = s
        subtree_c[nid] = md_w.Vn[list(s)].mean(axis=0) if s else np.zeros(3)
        return s

    _collect_sub(root_id)

    # Extract sample top/mid/bot isolines for every branch and measure true geometric lengths
    top_iso: dict[int, np.ndarray | None] = {}
    mid_iso: dict[int, np.ndarray | None] = {}
    bot_iso: dict[int, np.ndarray | None] = {}
    branches: dict[int, BranchSpec] = {}
    caps: list[CapSpec] = []

    for nid, nd in nodes.items():
        is_open = bool(node_open[nid])
        phi_hi = 1.0 if nd.is_leaf else float(nd.phi_hi)
        phi_lo = 0.0 if nd.parent is None else float(nd.phi_lo)
        span = max(phi_hi - phi_lo, 0.0)

        # Area of this branch's own vertices
        b_verts = [v for v in nd.verts if phi_lo < phi[v] < phi_hi]
        b_area = float(np.sum(vert_area[b_verts])) if b_verts else 0.002

        if span >= 2e-4:
            # Place sample isolines tightly inside branch span using area quantiles when available
            m_hi = min(0.10 * span, 0.025) if nd.is_leaf else min(0.08 * span, 0.012)
            m_lo = min(0.08 * span, 0.012)
            hi_l = max(phi_lo + 0.15 * span, phi_hi - m_hi)
            lo_l = min(phi_hi - 0.15 * span, phi_lo + m_lo)
            if len(b_verts) >= 8:
                bp = np.array([phi[v] for v in b_verts], dtype=np.float64)
                bw = np.array([vert_area[v] for v in b_verts], dtype=np.float64)
                order = np.argsort(-bp)
                cdf = np.cumsum(bw[order])
                cdf /= max(float(cdf[-1]), 1e-12)
                lv_top = float(np.clip(np.interp(0.06, cdf, bp[order]), lo_l, hi_l))
                lv_mid = float(np.clip(np.interp(0.48, cdf, bp[order]), lo_l, hi_l))
                q_bot = 0.80 if (nd.parent is None and not is_open_sink) else 0.92
                lv_bot = float(np.clip(np.interp(q_bot, cdf, bp[order]), lo_l, hi_l))
            else:
                lv_top, lv_mid, lv_bot = hi_l, 0.5 * (hi_l + lo_l), lo_l
        else:
            lv_top = lv_mid = lv_bot = 0.5 * (phi_hi + phi_lo)

        sv = subtree_v[nid]
        sc = subtree_c[nid]
        pts_t = _select_isoline_for_branch(
            extract_isolines_at_level(md_w.Vn, md_w.F, phi, lv_top), sv, sc, is_open, n_sym, d_sym
        )
        pts_m = _select_isoline_for_branch(
            extract_isolines_at_level(md_w.Vn, md_w.F, phi, lv_mid), sv, sc, is_open, n_sym, d_sym
        )
        pts_b = _select_isoline_for_branch(
            extract_isolines_at_level(md_w.Vn, md_w.F, phi, lv_bot), sv, sc, is_open, n_sym, d_sym
        )
        # Fill missing samples from available sibling level
        avail = pts_m if pts_m is not None else (pts_t if pts_t is not None else pts_b)
        pts_t = pts_t if pts_t is not None else avail
        pts_m = pts_m if pts_m is not None else avail
        pts_b = pts_b if pts_b is not None else avail

        top_iso[nid] = pts_t
        mid_iso[nid] = pts_m
        bot_iso[nid] = pts_b

        closed_flag = not is_open
        L_top = _polyline_length(pts_t, closed_flag) if pts_t is not None else 0.08
        L_mid = _polyline_length(pts_m, closed_flag) if pts_m is not None else L_top
        L_bot = _polyline_length(pts_b, closed_flag) if pts_b is not None else L_mid

        L_top = max(L_top, 0.025 if not is_open else 0.015)
        L_mid = max(L_mid, 0.025 if not is_open else 0.015)
        L_bot = max(L_bot, 0.025 if not is_open else 0.015)

        # Meridional height: area/perimeter blended with direct 3D top-to-bot ring distance
        H_area = b_area / max(L_mid, 1e-4)
        H_dist = 0.0
        if pts_t is not None and pts_b is not None and len(pts_t) >= 2 and len(pts_b) >= 2:
            d_tb, _ = cKDTree(pts_b).query(pts_t, k=1)
            H_dist = float(np.median(d_tb))
        H_merid = max(0.5 * (H_area + H_dist) if H_dist > 1e-4 else H_area, 0.012)

        lm_info = lm_by_id.get(nd.landmark_id) if nd.is_leaf and nd.landmark_id else None
        branches[nid] = BranchSpec(
            node_id=nid,
            is_leaf=nd.is_leaf,
            is_open_arc=is_open,
            landmark_id=nd.landmark_id,
            L_top=L_top,
            L_mid=L_mid,
            L_bot=L_bot,
            H_merid=H_merid,
            area=b_area,
            parent=nd.parent,
            children=list(nd.children),
            phi_hi=phi_hi,
            phi_lo=phi_lo,
            landmark_pos_norm=lm_info["pos_norm"] if lm_info else None,
            landmark_ids_full=list(lm_info["full_ids"]) if lm_info else [],
        )

        if nd.is_leaf:
            aspect = _estimate_cap_aspect(pts_t, is_open, n_sym if use_half else None) if pts_t is not None else 0.5
            caps.append(CapSpec(
                cap_id=f"leaf_{nid}",
                node_id=nid,
                is_open_arc=is_open,
                is_sink=False,
                aspect_ratio=aspect,
                apex_pos_norm=lm_info["pos_norm"] if lm_info else None,
            ))

    # Sink cap (if closed mesh)
    if not is_open_sink:
        pts_sink = bot_iso.get(root_id)
        is_open_root = bool(node_open[root_id])
        aspect_s = _estimate_cap_aspect(pts_sink, is_open_root, n_sym if use_half else None) if pts_sink is not None else 0.5
        sink_apex = md_w.Vn[sink_verts].mean(axis=0).tolist() if sink_verts else None
        caps.append(CapSpec(
            cap_id=f"sink_{root_id}",
            node_id=root_id,
            is_open_arc=is_open_root,
            is_sink=True,
            aspect_ratio=aspect_s,
            apex_pos_norm=sink_apex,
        ))

    # Saddle measurements
    saddles: dict[int, SaddleSpec] = {}
    for nid, nd in nodes.items():
        if nd.is_leaf:
            continue
        skind = saddle_kind_map[nid]
        sad_pos = np.asarray(nd.saddle_pos_norm, dtype=np.float64) if nd.saddle_pos_norm else np.zeros(3)
        ch = list(nd.children)
        pts_a = bot_iso.get(ch[0]) if len(ch) >= 1 else None
        pts_b = bot_iso.get(ch[1]) if len(ch) >= 2 else None
        L_w, L_h = _measure_saddle_gap_and_seam(
            pts_a, pts_b, skind, sad_pos,
            sym_normal=n_sym if use_half else None,
            sym_offset=d_sym,
        )
        saddles[nid] = SaddleSpec(
            node_id=nid,
            kind=skind,
            children=ch,
            L_w=L_w,
            L_h=L_h,
            saddle_pos_norm=sad_pos.tolist(),
            phi=float(nd.phi_hi),
        )

    total_area_full = float(md.FA.sum())
    return LayoutGraph(
        mode=chosen_mode,
        is_half=use_half,
        is_open_sink=is_open_sink,
        root_id=root_id,
        branches=branches,
        saddles=saddles,
        caps=caps,
        mirror_branch_pairs=mirror_pairs,
        total_area_full=total_area_full,
        n_active_landmarks_full=n_active_full,
        sym_normal=n_sym,
        sym_offset=d_sym,
        pt2surf_med=pt2_med,
        pt2surf_p95=pt2_p95,
        md_work=md_w,
        md_full=md,
        phi=phi,
        nodes=nodes,
        subtree_verts=subtree_v,
        subtree_cents=subtree_c,
        plane_verts=plane_verts,
        sink_verts=sink_verts,
        active_landmarks_meta=active_meta,
    )
