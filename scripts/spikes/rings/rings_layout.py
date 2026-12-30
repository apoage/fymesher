"""Part B Steps 2 & 3: Local harmonic concentric rings + spokes, and global multi-source harmonic layout + Morse-Smale merge tree."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from common import MeshData, boundary_vertices, vertex_adjacency_list
from landmarks import Landmark
from quad_metrics import measure_ring_encirclement


def _mesh_edge_graph(md: MeshData) -> sp.csr_matrix:
    n = len(md.Vn)
    edges = np.vstack([md.F[:, [0, 1]], md.F[:, [1, 2]], md.F[:, [2, 0]]])
    elens = np.linalg.norm(md.Vn[edges[:, 0]] - md.Vn[edges[:, 1]], axis=1)
    r = np.concatenate([edges[:, 0], edges[:, 1]])
    c = np.concatenate([edges[:, 1], edges[:, 0]])
    d = np.concatenate([elens, elens])
    return sp.csr_matrix((d, (r, c)), shape=(n, n))


def solve_harmonic_dirichlet(
    L_psd: sp.csc_matrix,
    fixed_idx: np.ndarray,
    fixed_vals: np.ndarray,
) -> np.ndarray:
    """Solve L_psd * u = 0 on free vertices with Dirichlet BCs u[fixed_idx] = fixed_vals."""
    n = L_psd.shape[0]
    u = np.zeros(n, dtype=np.float64)
    is_fixed = np.zeros(n, dtype=bool)
    is_fixed[fixed_idx] = True
    u[fixed_idx] = fixed_vals

    free = np.where(~is_fixed)[0]
    if len(free) == 0:
        return u

    L_ff = L_psd[free, :][:, free].tocsc()
    L_fb = L_psd[free, :][:, fixed_idx]
    rhs = -(L_fb @ fixed_vals)
    u[free] = spla.spsolve(L_ff, rhs)
    # Clamp tiny floating-point overshoot so discrete max principle holds strictly
    u[free] = np.clip(u[free], float(fixed_vals.min()), float(fixed_vals.max()))
    return u


def extract_isolines_at_level(
    Vn: np.ndarray,
    F: np.ndarray,
    phi: np.ndarray,
    level: float,
) -> list[dict[str, Any]]:
    """Exact marching-triangles contour extractor returning consistently oriented polylines.

    Each segment is directed so higher-phi (phi > level) lies to the LEFT when viewed from outside
    (i.e. CCW around each landmark maximum). Returns list of dicts:
      {'points': (K, 3) ndarray, 'closed': bool, 'high_verts': set[int], 'tris': list[int]}
    """
    # Deterministic tiny tie-break so no vertex sits strictly on `level`
    n = len(Vn)
    eps = 1e-11
    phi_p = phi.copy()
    eq = np.abs(phi_p - level) < 1e-13
    if np.any(eq):
        idx_eq = np.where(eq)[0]
        phi_p[idx_eq] = level + eps * ((idx_eq % 2) * 2 - 1)

    p0 = phi_p[F[:, 0]]
    p1 = phi_p[F[:, 1]]
    p2 = phi_p[F[:, 2]]
    hi0 = p0 > level
    hi1 = p1 > level
    hi2 = p2 > level
    n_hi = hi0.astype(np.int8) + hi1.astype(np.int8) + hi2.astype(np.int8)
    cross_tris = np.where((n_hi == 1) | (n_hi == 2))[0]
    if len(cross_tris) == 0:
        return []

    # Map directed crossing edge -> (next_edge, pt_start, pt_end, tri_idx, high_v)
    # Each undirected mesh edge crossed by level is keyed as (min(u,v), max(u,v))
    edge_pt: dict[tuple[int, int], np.ndarray] = {}
    edge_next: dict[tuple[int, int], tuple[tuple[int, int], int, int]] = {}
    edge_in_deg: dict[tuple[int, int], int] = {}

    def crossing_pt(u: int, v: int) -> np.ndarray:
        key = (u, v) if u < v else (v, u)
        if key not in edge_pt:
            t = (level - phi_p[u]) / (phi_p[v] - phi_p[u])
            t = float(np.clip(t, 0.0, 1.0))
            edge_pt[key] = (1.0 - t) * Vn[u] + t * Vn[v]
        return edge_pt[key]

    for ti in cross_tris:
        v = [int(F[ti, 0]), int(F[ti, 1]), int(F[ti, 2])]
        hi = [bool(hi0[ti]), bool(hi1[ti]), bool(hi2[ti])]
        nh = int(n_hi[ti])
        if nh == 1:
            # Find unique high vertex at local slot k; other two are k+1, k+2 in CCW order
            k = hi.index(True)
            a, b, c = v[k], v[(k + 1) % 3], v[(k + 2) % 3]
            # Segment from edge(a,b) -> edge(a,c) keeps `a` (high) on LEFT!
            e_in = (a, b) if a < b else (b, a)
            e_out = (a, c) if a < c else (c, a)
            high_v = a
        else:
            # Find unique low vertex at local slot k; other two are k+1, k+2 (both high)
            k = hi.index(False)
            a, b, c = v[k], v[(k + 1) % 3], v[(k + 2) % 3]
            # Segment from edge(a,c) -> edge(a,b) keeps (b,c) (high) on LEFT!
            e_in = (a, c) if a < c else (c, a)
            e_out = (a, b) if a < b else (b, a)
            high_v = b
        crossing_pt(e_in[0], e_in[1])
        crossing_pt(e_out[0], e_out[1])
        edge_next[e_in] = (e_out, int(ti), high_v)
        edge_in_deg[e_out] = edge_in_deg.get(e_out, 0) + 1
        edge_in_deg.setdefault(e_in, 0)

    visited: set[tuple[int, int]] = set()
    polylines: list[dict[str, Any]] = []

    # Trace open chains first (starting from in-degree 0 edges), then closed loops
    starts = [e for e, deg in edge_in_deg.items() if deg == 0 and e in edge_next]
    for e_start in starts:
        if e_start in visited:
            continue
        pts = [edge_pt[e_start]]
        hverts: set[int] = set()
        tris: list[int] = []
        cur = e_start
        while cur in edge_next and cur not in visited:
            visited.add(cur)
            nxt, ti, hv = edge_next[cur]
            pts.append(edge_pt[nxt])
            hverts.add(hv)
            tris.append(ti)
            cur = nxt
        if len(pts) >= 2:
            polylines.append({
                "points": np.asarray(pts, dtype=np.float64),
                "closed": False,
                "high_verts": hverts,
                "tris": tris,
            })

    for e_start in list(edge_next.keys()):
        if e_start in visited:
            continue
        pts = []
        hverts = set()
        tris = []
        cur = e_start
        closed = False
        while cur in edge_next and cur not in visited:
            visited.add(cur)
            pts.append(edge_pt[cur])
            nxt, ti, hv = edge_next[cur]
            hverts.add(hv)
            tris.append(ti)
            cur = nxt
            if cur == e_start:
                closed = True
                break
        if len(pts) >= 3:
            polylines.append({
                "points": np.asarray(pts, dtype=np.float64),
                "closed": closed,
                "high_verts": hverts,
                "tris": tris,
            })

    return polylines


def resample_closed_loop(pts: np.ndarray, n_samples: int) -> np.ndarray:
    """Resample a closed 3D polyline to `n_samples` arc-length-uniform points."""
    p_closed = np.vstack([pts, pts[0:1]])
    diffs = np.diff(p_closed, axis=0)
    seglens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seglens)])
    total = float(cum[-1])
    if total < 1e-12:
        return np.repeat(pts[0:1], n_samples, axis=0)
    targets = np.linspace(0.0, total, n_samples, endpoint=False)
    out = np.zeros((n_samples, 3), dtype=np.float64)
    for k in range(3):
        out[:, k] = np.interp(targets, cum, p_closed[:, k])
    return out


def _build_face_gradient_structures(md: MeshData, phi: np.ndarray) -> tuple[np.ndarray, list[list[int]]]:
    """Compute per-face constant tangent gradient of piecewise-linear scalar phi and face-edge adjacency."""
    v0 = md.Vn[md.F[:, 0]]
    v1 = md.Vn[md.F[:, 1]]
    v2 = md.Vn[md.F[:, 2]]
    n = md.FN
    dbl_area = np.maximum(2.0 * md.FA, 1e-15)
    # Standard FEM gradient: grad(phi) = (1 / 2A) * sum_i phi_i * (n x e_opposite)
    e0 = v2 - v1  # opposite v0
    e1 = v0 - v2  # opposite v1
    e2 = v1 - v0  # opposite v2
    grad = (
        phi[md.F[:, 0], None] * np.cross(n, e0)
        + phi[md.F[:, 1], None] * np.cross(n, e1)
        + phi[md.F[:, 2], None] * np.cross(n, e2)
    ) / dbl_area[:, None]

    # Map vertex -> incident faces
    v_faces: list[list[int]] = [[] for _ in range(len(md.Vn))]
    for ti in range(len(md.F)):
        v_faces[int(md.F[ti, 0])].append(ti)
        v_faces[int(md.F[ti, 1])].append(ti)
        v_faces[int(md.F[ti, 2])].append(ti)
    return grad, v_faces


def trace_gradient_curve_on_graph(
    md: MeshData,
    phi: np.ndarray,
    nbrs: list[list[int]],
    start_vertex: int,
    direction: int = -1,
    stop_level: float = 0.05,
    max_steps: int = 300,
) -> np.ndarray:
    """Trace steepest-descent (direction=-1) or steepest-ascent (direction=+1) curve along mesh edges."""
    cur = int(start_vertex)
    path = [md.Vn[cur].copy()]
    visited = {cur}
    for _ in range(max_steps):
        if direction < 0 and phi[cur] <= stop_level:
            break
        if direction > 0 and phi[cur] >= stop_level:
            break
        best_nb = -1
        best_slope = 0.0
        p_cur = md.Vn[cur]
        for nb in nbrs[cur]:
            if nb in visited:
                continue
            dphi = (phi[nb] - phi[cur]) * direction
            if dphi <= 0.0:
                continue
            dist = float(np.linalg.norm(md.Vn[nb] - p_cur))
            slope = dphi / max(dist, 1e-12)
            if slope > best_slope:
                best_slope = slope
                best_nb = nb
        if best_nb < 0:
            break
        cur = best_nb
        visited.add(cur)
        path.append(md.Vn[cur].copy())
    return np.asarray(path, dtype=np.float64)


def trace_spokes_from_ring(
    md: MeshData,
    phi: np.ndarray,
    ring_pts: np.ndarray,
    nbrs: list[list[int]],
    n_spokes: int = 8,
    stop_level: float = 0.15,
) -> list[np.ndarray]:
    """Trace `n_spokes` orthogonal gradient spokes radiating downhill from an innermost landmark ring."""
    from scipy.spatial import cKDTree
    sampled = resample_closed_loop(ring_pts, n_spokes)
    tree = cKDTree(md.Vn)
    _, v_starts = tree.query(sampled, k=1)
    spokes = []
    for sp_pt, vi in zip(sampled, v_starts):
        curve = trace_gradient_curve_on_graph(md, phi, nbrs, int(vi), direction=-1, stop_level=stop_level, max_steps=160)
        if len(curve) >= 2:
            # Prepend exact start point on ring
            spokes.append(np.vstack([sp_pt[None, :], curve]))
    return spokes


def build_local_rings_and_spokes(
    md: MeshData,
    L_psd: sp.csc_matrix,
    landmarks: list[Landmark],
    ring_levels: tuple[float, ...] = (0.85, 0.62, 0.40, 0.20),
    n_spokes: int = 8,
) -> dict[str, Any]:
    """Part B Step 2: Solve a local harmonic field around each landmark and extract concentric rings + spokes."""
    G = _mesh_edge_graph(md)
    nbrs = vertex_adjacency_list(md.F, len(md.Vn))

    local_rings: dict[str, list[np.ndarray]] = {}
    local_spokes: dict[str, list[np.ndarray]] = {}
    lm_dicts = [lm.to_public_dict() for lm in landmarks]

    for lm in landmarks:
        d_geo = sp.csgraph.dijkstra(G, directed=False, indices=lm.vertex)
        r_rim = float(np.clip(0.65 * lm.radius_norm, 0.018, 0.055))
        r_out = float(np.clip(2.6 * lm.radius_norm, r_rim + 0.05, 0.24))

        inner_v = np.where(d_geo <= r_rim)[0]
        if len(inner_v) < 6:
            inner_v = np.argsort(d_geo)[:7]
        outer_v = np.where(d_geo >= r_out)[0]
        if len(outer_v) < 10:
            outer_v = np.argsort(-d_geo)[:20]

        # Ensure disjoint
        outer_set = set(int(x) for x in outer_v) - set(int(x) for x in inner_v)
        outer_v = np.array(sorted(outer_set), dtype=np.int64)
        fixed_idx = np.concatenate([inner_v, outer_v])
        fixed_vals = np.concatenate([np.ones(len(inner_v)), np.zeros(len(outer_v))])
        u_loc = solve_harmonic_dirichlet(L_psd, fixed_idx, fixed_vals)

        loops: list[np.ndarray] = []
        for lv in ring_levels:
            polys = extract_isolines_at_level(md.Vn, md.F, u_loc, lv)
            closed_polys = [p for p in polys if p["closed"]]
            if not closed_polys:
                continue
            # Pick loop enclosing/nearest to landmark center
            c = np.asarray(lm.pos_norm)
            best = min(closed_polys, key=lambda p: float(np.linalg.norm(p["points"].mean(axis=0) - c)))
            loops.append(best["points"])

        local_rings[lm.id] = loops
        if loops:
            local_spokes[lm.id] = trace_spokes_from_ring(
                md, u_loc, loops[0], nbrs, n_spokes=n_spokes, stop_level=ring_levels[-1]
            )
        else:
            local_spokes[lm.id] = []

    encirclement = measure_ring_encirclement(local_rings, lm_dicts)
    return {
        "local_rings": local_rings,
        "local_spokes": local_spokes,
        "encirclement": encirclement,
    }


@dataclass
class MergeTreeNode:
    node_id: int
    is_leaf: bool
    landmark_id: str | None
    phi_hi: float
    phi_lo: float
    children: list[int] = field(default_factory=list)
    parent: int | None = None
    saddle_vertex: int | None = None
    saddle_pos_norm: list[float] | None = None
    verts: list[int] = field(default_factory=list)


def build_global_harmonic_layout(
    md: MeshData,
    L_psd: sp.csc_matrix,
    landmarks: list[Landmark],
) -> dict[str, Any]:
    """Part B Step 3: Global multi-source harmonic field (Phi=1 on landmark disks, Phi=0 on far sink)
    + exact superlevel Morse-Smale merge tree, saddles (poles), separatrices, and global isoline family.
    """
    n_v = len(md.Vn)
    G = _mesh_edge_graph(md)
    nbrs = vertex_adjacency_list(md.F, n_v)
    K = len(landmarks)

    # 1. Compute geodesic distances from each landmark center to build strictly disjoint source disks S_k
    d_per_lm = np.zeros((K, n_v), dtype=np.float64)
    for k, lm in enumerate(landmarks):
        d_per_lm[k] = sp.csgraph.dijkstra(G, directed=False, indices=lm.vertex)

    # Pairwise center geodesic distance matrix so source disks stay well separated
    pair_d = np.full((K, K), 1e9, dtype=np.float64)
    for i in range(K):
        for j in range(K):
            if i != j:
                pair_d[i, j] = d_per_lm[i, landmarks[j].vertex]

    source_disks: list[set[int]] = []
    used_src: set[int] = set()
    for k, lm in enumerate(landmarks):
        min_nb_dist = float(pair_d[k].min()) if K > 1 else 0.5
        r_disk = min(float(np.clip(0.45 * lm.radius_norm, 0.014, 0.042)), 0.28 * min_nb_dist)
        disk = set(int(v) for v in np.where(d_per_lm[k] <= r_disk)[0])
        # Always include landmark center + immediate non-conflicting neighbors
        disk.add(lm.vertex)
        if len(disk) < 4:
            for nb in nbrs[lm.vertex]:
                if all(nb != landmarks[j].vertex for j in range(K) if j != k):
                    disk.add(nb)
        # Keep only vertices strictly closer to landmark k than any other landmark (with 1-hop safety buffer)
        clean_disk = set()
        for v in disk:
            if K == 1 or d_per_lm[k, v] < 0.72 * min(d_per_lm[j, v] for j in range(K) if j != k):
                if v not in used_src and all(nb not in used_src for nb in nbrs[v]):
                    clean_disk.add(v)
        if not clean_disk:
            clean_disk = {lm.vertex}
        source_disks.append(clean_disk)
        used_src |= clean_disk

    # 2. Far-field sink T (Phi = 0):
    #    Use largest open boundary loop if mesh has a major open boundary (e.g. helen_bust back/plinth),
    #    else antipodal disk maximally far from all landmarks.
    bnd_v = boundary_vertices(md.F, n_v)
    d_to_any_src = np.min(d_per_lm, axis=0)
    is_open_sink = False
    sink_verts: set[int] = set()
    if len(bnd_v) >= 20:
        # Filter boundary vertices away from sources
        safe_bnd = [int(v) for v in bnd_v if v not in used_src and all(nb not in used_src for nb in nbrs[v])]
        if len(safe_bnd) >= 15:
            sink_verts = set(safe_bnd)
            is_open_sink = True

    if not sink_verts:
        # Pick antipodal vertex farthest from all landmarks
        cand_mask = np.ones(n_v, dtype=bool)
        for v in used_src:
            cand_mask[v] = False
            for nb in nbrs[v]:
                cand_mask[nb] = False
        scores = np.where(cand_mask, d_to_any_src, -1.0)
        v_sink = int(np.argmax(scores))
        d_sink = sp.csgraph.dijkstra(G, directed=False, indices=v_sink)
        r_sink = min(0.032, 0.25 * float(d_to_any_src[v_sink]))
        cand_sink = np.where(d_sink <= r_sink)[0]
        sink_verts = {
            int(v) for v in cand_sink
            if v not in used_src and all(nb not in used_src for nb in nbrs[v])
        }
        if not sink_verts:
            sink_verts = {v_sink}

    # 3. Solve global harmonic field Phi in [0, 1]
    src_list = sorted(used_src)
    sink_list = sorted(sink_verts - used_src)
    fixed_idx = np.array(src_list + sink_list, dtype=np.int64)
    fixed_vals = np.concatenate([np.ones(len(src_list)), np.zeros(len(sink_list))])
    phi = solve_harmonic_dirichlet(L_psd, fixed_idx, fixed_vals)

    # 4. Exact superlevel sweep (Phi = 1 -> 0) to construct binary Morse-Smale merge tree & locate all saddles!
    #    Initialize K distinct leaf nodes for the K landmark source disks.
    nodes: dict[int, MergeTreeNode] = {}
    uf_parent: dict[int, int] = {}
    comp_to_node: dict[int, int] = {}
    active = np.zeros(n_v, dtype=bool)

    def uf_find(x: int) -> int:
        while uf_parent[x] != x:
            uf_parent[x] = uf_parent[uf_parent[x]]
            x = uf_parent[x]
        return x

    for k, disk in enumerate(source_disks):
        rep = min(disk)
        nodes[k] = MergeTreeNode(
            node_id=k, is_leaf=True, landmark_id=landmarks[k].id,
            phi_hi=1.0, phi_lo=0.0, verts=sorted(disk),
        )
        for v in disk:
            active[v] = True
            uf_parent[v] = rep
        comp_to_node[rep] = k

    next_node_id = K
    saddles: list[dict[str, Any]] = []

    free_verts = [v for v in range(n_v) if not active[v]]
    # Sort strictly descending in phi
    free_verts.sort(key=lambda v: (-float(phi[v]), v))

    for v in free_verts:
        active[v] = True
        adj_reps: set[int] = set()
        for nb in nbrs[v]:
            if active[nb]:
                adj_reps.add(uf_find(nb))
        if not adj_reps:
            # Should never happen under discrete max principle on connected mesh, guard cleanly
            uf_parent[v] = v
            continue
        if len(adj_reps) == 1:
            rep = next(iter(adj_reps))
            uf_parent[v] = rep
            if rep in comp_to_node:
                nodes[comp_to_node[rep]].verts.append(v)
        else:
            # MORSE SADDLE! Two or more superlevel ring systems collide at vertex v!
            phi_s = float(phi[v])
            # Order touched components deterministically; split m-way merges into binary merges
            reps_sorted = sorted(
                [r for r in adj_reps if r in comp_to_node],
                key=lambda r: comp_to_node[r],
            )
            if len(reps_sorted) < 2:
                rep0 = next(iter(adj_reps))
                uf_parent[v] = rep0
                continue

            cur_rep = reps_sorted[0]
            for other_rep in reps_sorted[1:]:
                n_a = comp_to_node[cur_rep]
                n_b = comp_to_node[other_rep]
                nodes[n_a].phi_lo = phi_s
                nodes[n_b].phi_lo = phi_s
                new_id = next_node_id
                next_node_id += 1
                nodes[n_a].parent = new_id
                nodes[n_b].parent = new_id
                merged_node = MergeTreeNode(
                    node_id=new_id, is_leaf=False, landmark_id=None,
                    phi_hi=phi_s, phi_lo=0.0,
                    children=[n_a, n_b],
                    saddle_vertex=v,
                    saddle_pos_norm=md.Vn[v].tolist(),
                    verts=[v],
                )
                nodes[new_id] = merged_node
                uf_parent[other_rep] = cur_rep
                uf_parent[v] = cur_rep
                comp_to_node[cur_rep] = new_id
                saddles.append({
                    "node_id": new_id,
                    "vertex": v,
                    "phi": round(phi_s, 5),
                    "pos_norm": md.Vn[v].tolist(),
                    "pos_world": md.V[v].tolist(),
                    "children": [n_a, n_b],
                    "child_landmarks": [
                        nodes[n_a].landmark_id or f"M{n_a}",
                        nodes[n_b].landmark_id or f"M{n_b}",
                    ],
                })

    # Identify root node (node with parent is None and largest subtree)
    roots = [nid for nid, nd in nodes.items() if nd.parent is None]
    root_id = max(roots, key=lambda nid: len(nodes[nid].verts)) if roots else 0

    # 5. Trace Morse-Smale ascending & descending separatrices from every saddle!
    sep_asc: list[np.ndarray] = []
    sep_desc: list[np.ndarray] = []
    for sd in saddles:
        sv = sd["vertex"]
        # Ascending: start from two highest neighbors belonging to different child subtrees
        ch_a, ch_b = sd["children"]
        # Collect full vertex sets of child subtrees
        def _subtree_verts(nid: int) -> set[int]:
            s = set(nodes[nid].verts)
            for c in nodes[nid].children:
                s |= _subtree_verts(c)
            return s
        va_set = _subtree_verts(ch_a)
        vb_set = _subtree_verts(ch_b)
        for vset in (va_set, vb_set):
            cands = [nb for nb in nbrs[sv] if nb in vset and phi[nb] >= phi[sv]]
            if cands:
                best_up = max(cands, key=lambda x: phi[x])
                curve = trace_gradient_curve_on_graph(md, phi, nbrs, best_up, direction=+1, stop_level=0.999, max_steps=200)
                sep_asc.append(np.vstack([md.Vn[sv][None, :], curve]))
        # Descending: steepest descent toward sink
        curve_d = trace_gradient_curve_on_graph(md, phi, nbrs, sv, direction=-1, stop_level=0.005, max_steps=250)
        if len(curve_d) >= 2:
            sep_desc.append(curve_d)

    # 6. Extract a dense visual set of global isolines spanning [0.05, 0.92]
    #    Use quantile levels of free-vertex phi so isolines distribute evenly over surface area!
    free_phi = phi[(phi > 0.01) & (phi < 0.99)]
    if len(free_phi) > 20:
        iso_levels = np.unique(np.quantile(free_phi, np.linspace(0.08, 0.94, 14)))
    else:
        iso_levels = np.linspace(0.1, 0.9, 10)
    global_isolines: list[tuple[float, np.ndarray]] = []
    for lv in iso_levels:
        for poly in extract_isolines_at_level(md.Vn, md.F, phi, float(lv)):
            if len(poly["points"]) >= 6:
                global_isolines.append((float(lv), poly["points"]))

    return {
        "phi": phi,
        "source_disks": [sorted(d) for d in source_disks],
        "sink_verts": sink_list,
        "is_open_sink": is_open_sink,
        "nodes": nodes,
        "root_id": root_id,
        "saddles": saddles,
        "sep_asc": sep_asc,
        "sep_desc": sep_desc,
        "global_isolines": global_isolines,
    }
