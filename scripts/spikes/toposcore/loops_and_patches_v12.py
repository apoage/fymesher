"""FYM-TQ3 v1.2 copy of loops_and_patches.py: only the spiral winding check uses a pose-free extent (see _compute_loop_spiral_severity)."""
from __future__ import annotations

import math
from collections import deque
from typing import Any

import numpy as np

from .mesh_io import PolyMeshData


def _point_set_diameter(pts: np.ndarray) -> float:
    """Largest pairwise distance of a point set (exact up to 2500 points, else of a strided subset)."""
    n = len(pts)
    if n < 2:
        return 0.0
    if n > 2500:
        step = int(math.ceil(n / 2500))
        pts = pts[::step]
    from scipy.spatial.distance import pdist

    return float(pdist(pts).max())


def _edge_key(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)


def _is_quad_edge(mesh: PolyMeshData, ek: tuple[int, int]) -> bool:
    fl = mesh.edge_faces.get(ek)
    if not fl or len(fl) > 2:
        return False
    return all(len(mesh.faces[fi]) == 4 for fi in fl)


def _next_straight_interior(mesh: PolyMeshData, u: int, v: int) -> int | None:
    """Return unique straight-through continuation vertex w from edge (u -> v) at interior valence-4 vertex v."""
    if v in mesh.bnd_verts or len(mesh.vert_adj[v]) != 4:
        return None
    ek_in = _edge_key(u, v)
    f_in = mesh.edge_faces.get(ek_in, [])
    if len(f_in) != 2 or any(len(mesh.faces[fi]) != 4 for fi in f_in):
        return None
    f_in_set = set(f_in)
    cands: list[int] = []
    for w in mesh.vert_adj[v]:
        if w == u:
            continue
        ek_out = _edge_key(v, w)
        f_out = mesh.edge_faces.get(ek_out, [])
        if len(f_out) != 2 or any(len(mesh.faces[fi]) != 4 for fi in f_out):
            continue
        if not (f_in_set & set(f_out)):
            cands.append(w)
    return cands[0] if len(cands) == 1 else None


def _next_boundary_quad(mesh: PolyMeshData, u: int, v: int) -> int | None:
    """Continue a boundary edge loop across a regular boundary vertex (deg 3, 2 boundary edges, all quad faces)."""
    if v not in mesh.bnd_verts:
        return None
    ek_in = _edge_key(u, v)
    if ek_in not in mesh.bnd_edges:
        return None
    if len(mesh.faces[mesh.edge_faces[ek_in][0]]) != 4:
        return None
    # Smooth regular quad boundary has deg 3 (2 boundary edges + 1 interior edge); also allow corners deg 2 on closed boundary loop?
    # Keep strict regular boundary continuity (deg == 3) so sharp corners split boundary loops cleanly into sides,
    # EXCEPT when checking closed boundary loops around open sockets (handled separately by trace_pure_closed_quad_loops).
    if len(mesh.vert_adj[v]) != 3:
        return None
    cands: list[int] = []
    for w in mesh.vert_adj[v]:
        if w == u:
            continue
        ek_out = _edge_key(v, w)
        if ek_out in mesh.bnd_edges and len(mesh.faces[mesh.edge_faces[ek_out][0]]) == 4:
            cands.append(w)
    return cands[0] if len(cands) == 1 else None


def _next_edge_loop(mesh: PolyMeshData, u: int, v: int) -> int | None:
    ek = _edge_key(u, v)
    if ek in mesh.bnd_edges:
        return _next_boundary_quad(mesh, u, v)
    return _next_straight_interior(mesh, u, v)


def _compute_loop_spiral_severity(
    mesh: PolyMeshData,
    verts: list[int],
    is_closed: bool,
) -> dict[str, Any]:
    """Detect helical spirals along a traced edge loop via 2-hop parallel same-side self-adjacency + length winding.

    Why signed forward tangent (dot > 0.7) + same-side normal (dot > 0.3) within 2 mesh hops:
      - U-turn loop reducers travel anti-parallel (t_i . t_j ~ -1) -> NOT flagged.
      - Opposite sides of a thin fin have opposing normals (n_i . n_j ~ -1) -> NOT flagged.
      - Orthogonal figure-8 self-crossings have (t_i . t_j ~ 0) -> NOT flagged.
      - True 1-strand or 2-strand helical spirals around tubes/torsos/heads travel parallel
        in the same forward direction on the same surface side 1-2 quad strips apart -> FLAGGED.
    """
    m = len(verts)
    n_edges = m if is_closed else max(0, m - 1)
    if n_edges < 6:
        return {"severity": 0.0, "self_adj_frac": 0.0, "length_ratio": 0.0}

    pts = mesh.V[verts]
    if is_closed:
        seg = np.roll(pts, -1, axis=0) - pts
        seg_lens = np.linalg.norm(seg, axis=1)
        total_len = float(np.sum(seg_lens))
        seg_u = seg / np.maximum(seg_lens[:, None], 1e-15)
        tan = seg_u + np.roll(seg_u, 1, axis=0)
    else:
        seg = pts[1:] - pts[:-1]
        seg_lens = np.linalg.norm(seg, axis=1)
        total_len = float(np.sum(seg_lens))
        seg_u = seg / np.maximum(seg_lens[:, None], 1e-15)
        tan = np.zeros_like(pts)
        tan[0] = seg_u[0]
        tan[-1] = seg_u[-1]
        if m > 2:
            tan[1:-1] = seg_u[:-1] + seg_u[1:]

    tan_len = np.linalg.norm(tan, axis=1, keepdims=True)
    tan_u = np.where(tan_len > 1e-15, tan / np.maximum(tan_len, 1e-15), 0.0)
    norms = mesh.vertex_normals[verts]

    # Map vertex -> list of positions along this loop
    pos_map: dict[int, list[int]] = {}
    for idx, vi in enumerate(verts):
        pos_map.setdefault(vi, []).append(idx)

    # Check 1-hop and 2-hop mesh neighbors for parallel same-side self-adjacency
    self_adj_hits = 0
    min_loop_sep = 4
    for idx, vi in enumerate(verts):
        t_i = tan_u[idx]
        n_i = norms[idx]
        found_par = False
        # 1-hop & 2-hop neighbors in mesh graph
        nbrs1 = mesh.vert_adj[vi]
        cand_verts: set[int] = set(nbrs1)
        for u1 in nbrs1:
            cand_verts.update(mesh.vert_adj[u1])
        cand_verts.discard(vi)
        for nb in cand_verts:
            j_list = pos_map.get(nb)
            if not j_list:
                continue
            for j in j_list:
                sep = abs(j - idx)
                if is_closed:
                    sep = min(sep, m - sep)
                if sep < min_loop_sep:
                    continue
                # Same forward direction AND same surface side
                if float(np.dot(t_i, tan_u[j])) > 0.70 and float(np.dot(n_i, norms[j])) > 0.30:
                    found_par = True
                    break
            if found_par:
                break
        if found_par:
            self_adj_hits += 1

    self_adj_frac = self_adj_hits / max(m, 1)

    # Length-to-bounding-box-diagonal winding check (catches wider-pitch 3-4 strand spirals)
    # v1.2 (B2): pose-free extent. v1.0 used the axis-aligned bbox diagonal of the loop points, which changes
    # with the pose of the mesh. sqrt(2) * diameter (largest point distance) equals the old value for a circle
    # lying in an axis plane (2*sqrt(2)*R) and does not depend on the pose.
    bdiag = math.sqrt(2.0) * _point_set_diameter(pts)
    len_ratio = total_len / max(bdiag, 1e-12)
    # A simple circle has perimeter / bbox_diag ~ pi / sqrt(2) = 2.22 (axis-aligned) up to pi = 3.14.
    # Excess past 4.5 indicates multi-turn winding.
    winding_excess = max(0.0, min(1.0, (len_ratio / 4.5) - 1.0))

    severity = max(0.0, min(1.0, self_adj_frac + winding_excess))
    return {
        "severity": round(severity, 4),
        "self_adj_frac": round(self_adj_frac, 4),
        "length_ratio": round(len_ratio, 3),
    }


def decompose_quad_edge_loops(mesh: PolyMeshData) -> dict[str, Any]:
    """Decompose all quad-adjacent edges into maximal straight-through edge loops (closed, b2b, terminated).

    Also returns pure closed interior/boundary quad loops (for landmark & sweep loop matching).
    """
    all_edges = list(mesh.edge_faces.keys())
    n_edges_total = len(all_edges)
    if n_edges_total == 0:
        return {
            "total_edges": 0,
            "quad_edges": 0,
            "loops": [],
            "pure_closed_loops": [],
            "closed_edge_count": 0,
            "b2b_edge_count": 0,
            "terminated_edge_count": 0,
            "clean_non_spiral_edge_share": 0.0,
            "non_spiral_score": 0.0,
            "median_loop_len": 0.0,
            "edge_weighted_median_loop_len": 0.0,
            "spiral_loop_count": 0,
        }

    quad_edge_set = {ek for ek in all_edges if _is_quad_edge(mesh, ek)}
    visited_edges: set[tuple[int, int]] = set()
    loops: list[dict[str, Any]] = []
    pure_closed_loops: list[list[int]] = []

    for ek in sorted(quad_edge_set):
        if ek in visited_edges:
            continue
        a, b = ek
        # Trace forward from (a -> b)
        fwd: list[int] = [a, b]
        seen_dir: set[tuple[int, int]] = {(a, b)}
        is_closed = False
        cur_u, cur_v = a, b
        while True:
            nxt = _next_edge_loop(mesh, cur_u, cur_v)
            if nxt is None:
                break
            if (cur_v, nxt) == (a, b):
                is_closed = True
                break
            if (cur_v, nxt) in seen_dir:
                # Hit a lasso (rare non-manifold edge case)
                break
            ek_n = _edge_key(cur_v, nxt)
            if ek_n in visited_edges:
                break
            seen_dir.add((cur_v, nxt))
            fwd.append(nxt)
            cur_u, cur_v = cur_v, nxt

        if is_closed:
            # Closed loop: fwd[-1] == a, so unique ordered cycle vertices = fwd[:-1]
            cyc = fwd[:-1]
            loop_edges = [_edge_key(cyc[i], cyc[(i + 1) % len(cyc)]) for i in range(len(cyc))]
            for le in loop_edges:
                visited_edges.add(le)
            sp_info = _compute_loop_spiral_severity(mesh, cyc, is_closed=True)
            is_bnd_loop = all(le in mesh.bnd_edges for le in loop_edges)
            loops.append(
                {
                    "kind": "closed",
                    "is_boundary": is_bnd_loop,
                    "verts": cyc,
                    "n_edges": len(loop_edges),
                    **sp_info,
                }
            )
            if len(cyc) >= 3 and sp_info["severity"] < 0.5:
                pure_closed_loops.append(cyc)
        else:
            # Trace backward from (b -> a)
            bwd: list[int] = []
            cur_u, cur_v = b, a
            seen_bwd: set[tuple[int, int]] = {(b, a)}
            while True:
                nxt = _next_edge_loop(mesh, cur_u, cur_v)
                if nxt is None:
                    break
                if (cur_v, nxt) in seen_bwd or (nxt, cur_v) in seen_dir:
                    break
                ek_n = _edge_key(cur_v, nxt)
                if ek_n in visited_edges:
                    break
                seen_bwd.add((cur_v, nxt))
                bwd.append(nxt)
                cur_u, cur_v = cur_v, nxt
            chain = list(reversed(bwd)) + fwd
            loop_edges = [_edge_key(chain[i], chain[i + 1]) for i in range(len(chain) - 1)]
            for le in loop_edges:
                visited_edges.add(le)
            is_b2b = (chain[0] in mesh.bnd_verts) and (chain[-1] in mesh.bnd_verts) and not all(
                le in mesh.bnd_edges for le in loop_edges
            )
            kind = "b2b" if is_b2b else "terminated"
            sp_info = _compute_loop_spiral_severity(mesh, chain, is_closed=False)
            loops.append(
                {
                    "kind": kind,
                    "is_boundary": False,
                    "verts": chain,
                    "n_edges": len(loop_edges),
                    **sp_info,
                }
            )

    # Also collect closed pure-quad boundary loops (even if they have deg-2 corners, e.g., open eye hole!)
    bnd_quad_edges = [ek for ek in mesh.bnd_edges if len(mesh.faces[mesh.edge_faces[ek][0]]) == 4]
    if bnd_quad_edges:
        bnd_adj_q: dict[int, list[int]] = {}
        for u, v in bnd_quad_edges:
            bnd_adj_q.setdefault(u, []).append(v)
            bnd_adj_q.setdefault(v, []).append(u)
        seen_be: set[tuple[int, int]] = set()
        existing_sets = {frozenset(c) for c in pure_closed_loops}
        for ek in sorted(bnd_quad_edges):
            if ek in seen_be:
                continue
            u, v = ek
            cyc = [u, v]
            seen_be.add(ek)
            cur_prev, cur = u, v
            closed_b = False
            while True:
                nbrs = bnd_adj_q.get(cur, [])
                if len(nbrs) != 2:
                    break
                nxt = nbrs[0] if nbrs[1] == cur_prev else nbrs[1]
                ek_n = _edge_key(cur, nxt)
                if nxt == u:
                    seen_be.add(ek_n)
                    closed_b = True
                    break
                if ek_n in seen_be:
                    break
                seen_be.add(ek_n)
                cyc.append(nxt)
                cur_prev, cur = cur, nxt
            if closed_b and len(cyc) >= 4 and frozenset(cyc) not in existing_sets:
                pure_closed_loops.append(cyc)
                existing_sets.add(frozenset(cyc))

    n_quad_edges = len(quad_edge_set)
    closed_edges = sum(lp["n_edges"] for lp in loops if lp["kind"] == "closed")
    b2b_edges = sum(lp["n_edges"] for lp in loops if lp["kind"] == "b2b")
    term_edges = sum(lp["n_edges"] for lp in loops if lp["kind"] == "terminated")

    clean_non_spiral_edges = sum(
        lp["n_edges"] * (1.0 - lp["severity"])
        for lp in loops
        if lp["kind"] in ("closed", "b2b")
    )
    spiral_weighted_edges = sum(lp["n_edges"] * lp["severity"] for lp in loops)
    non_spiral_score = (1.0 - spiral_weighted_edges / n_quad_edges) if n_quad_edges > 0 else 0.0
    clean_share = clean_non_spiral_edges / max(n_edges_total, 1)

    lens = [lp["n_edges"] for lp in loops]
    med_len = float(np.median(lens)) if lens else 0.0
    if lens:
        # Edge-weighted median loop length
        pairs = sorted((lp["n_edges"], lp["n_edges"]) for lp in loops)
        half = 0.5 * sum(w for _, w in pairs)
        acc = 0.0
        ew_med = float(pairs[-1][0])
        for val, w in pairs:
            acc += w
            if acc >= half:
                ew_med = float(val)
                break
    else:
        ew_med = 0.0

    spiral_count = sum(1 for lp in loops if lp["severity"] >= 0.35)

    return {
        "total_edges": n_edges_total,
        "quad_edges": n_quad_edges,
        "loops": loops,
        "pure_closed_loops": pure_closed_loops,
        "closed_edge_count": closed_edges,
        "b2b_edge_count": b2b_edges,
        "terminated_edge_count": term_edges,
        "clean_non_spiral_edge_share": round(clean_share, 5),
        "non_spiral_score": round(max(0.0, min(1.0, non_spiral_score)), 5),
        "median_loop_len": round(med_len, 2),
        "edge_weighted_median_loop_len": round(ew_med, 2),
        "spiral_loop_count": spiral_count,
    }


def compute_motorcycle_base_complex(mesh: PolyMeshData) -> dict[str, Any]:
    """Canonical discrete Motorcycle Graph partitioning (Eppstein et al. 2008).

    Synchronous lockstep tracing from all irregular vertices along quad-interior edges
    until crashing into a visited vertex, boundary, non-quad barrier, or another motorcycle.
    Returns exact base-complex patch count and patches per 1,000 quad-equivalents.
    """
    n_f = len(mesh.faces)
    n_v = len(mesh.V)
    if n_f == 0 or n_v == 0:
        return {
            "n_patches": 0,
            "n_quad_patches": 0,
            "n_non_quad_faces": 0,
            "quad_equiv": 0.0,
            "patches_per_1k_quads": 0.0,
            "n_wall_edges": 0,
        }

    is_quad_face = [len(f) == 4 for f in mesh.faces]
    n_quads = sum(1 for q in is_quad_face if q)
    n_non_quad = n_f - n_quads
    tri_equiv = sum(max(1, len(f) - 2) for f in mesh.faces)
    quad_equiv = max(tri_equiv / 2.0, 1.0)

    # Pre-mark walls: boundary edges, non-manifold edges, and any edge incident to a non-quad face
    wall_edges: set[tuple[int, int]] = set(mesh.bnd_edges) | set(mesh.nm_edges)
    touches_non_quad = np.zeros(n_v, dtype=bool)
    for fi, f in enumerate(mesh.faces):
        if not is_quad_face[fi]:
            m = len(f)
            for i in range(m):
                a, b = f[i], f[(i + 1) % m]
                touches_non_quad[a] = True
                wall_edges.add(_edge_key(a, b))

    visited_v = np.zeros(n_v, dtype=bool)
    for vi in mesh.bnd_verts:
        visited_v[vi] = True
    visited_v |= touches_non_quad

    # Identify irregular seeds & launch initial motorcycles
    active: list[tuple[int, int]] = []  # (from_u, to_v)
    for vi in range(n_v):
        deg = len(mesh.vert_adj[vi])
        if deg == 0:
            continue
        is_seed = False
        if vi in mesh.bnd_verts:
            # Irregular boundary vertex with extra interior edges (deg >= 4) launches interior separatrices
            if deg >= 4:
                is_seed = True
        else:
            if deg != 4 or touches_non_quad[vi]:
                is_seed = True
        if is_seed:
            visited_v[vi] = True
            for nb in mesh.vert_adj[vi]:
                ek = _edge_key(vi, nb)
                if ek not in wall_edges:
                    active.append((vi, nb))

    # Synchronous lockstep wave expansion (order-independent, O(|E|) worst case)
    max_ticks = len(mesh.edge_faces) + 1
    tick = 0
    while active and tick < max_ticks:
        tick += 1
        # Mark all edges traversed in this tick as walls
        arrivals: dict[int, list[int]] = {}
        for u, v in active:
            ek = _edge_key(u, v)
            if ek in wall_edges:
                continue
            wall_edges.add(ek)
            arrivals.setdefault(v, []).append(u)

        next_active: list[tuple[int, int]] = []
        for v, senders in arrivals.items():
            # Crash if vertex was already visited before this tick OR multiple motorcycles collide at v
            if visited_v[v] or len(senders) > 1:
                visited_v[v] = True
                continue
            visited_v[v] = True
            u = senders[0]
            w = _next_straight_interior(mesh, u, v)
            if w is not None:
                ek_next = _edge_key(v, w)
                if ek_next not in wall_edges:
                    next_active.append((v, w))
        active = next_active

    # Count connected components of quad faces across non-wall edges
    face_seen = np.zeros(n_f, dtype=bool)
    n_quad_patches = 0
    for fi in range(n_f):
        if face_seen[fi] or not is_quad_face[fi]:
            continue
        n_quad_patches += 1
        face_seen[fi] = True
        q = deque([fi])
        while q:
            cur = q.popleft()
            f = mesh.faces[cur]
            for i in range(4):
                ek = _edge_key(f[i], f[(i + 1) % 4])
                if ek in wall_edges:
                    continue
                for nb_f in mesh.edge_faces.get(ek, []):
                    if not face_seen[nb_f] and is_quad_face[nb_f]:
                        face_seen[nb_f] = True
                        q.append(nb_f)

    n_patches = n_quad_patches + n_non_quad
    p1k = 1000.0 * n_patches / quad_equiv
    return {
        "n_patches": int(n_patches),
        "n_quad_patches": int(n_quad_patches),
        "n_non_quad_faces": int(n_non_quad),
        "quad_equiv": round(quad_equiv, 2),
        "patches_per_1k_quads": round(p1k, 2),
        "n_wall_edges": len(wall_edges),
    }
