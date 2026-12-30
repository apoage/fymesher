"""FYM-K4 Step 4: Genus > 0 handle detection, shortest non-separating handle-loop cutting,
and genus-0 layout + matching-count MILP closure.

For a closed orientable manifold mesh of genus g > 0:
  1. Iteratively finds g disjoint shortest non-separating simple closed loops (one per handle,
     using Tree-Cotree homology generators + local neck-tightening rooted on each handle).
  2. Slits the mesh along those g loops -> a clean genus-0 manifold surface with 2g matched
     open boundary loops (alpha_k^+, alpha_k^-), preserving 1 connected component and 0 non-manifold edges.
  3. Builds a genus-0 LayoutGraph where each cut loop alpha_k^+ and alpha_k^- is a Dirichlet
     source leaf (phi = 1, NO cap!) coupled via `mirror_branch_pairs` so K3's unchanged MILP
     enforces exact matching edge counts `n_top(alpha_k^+) == n_top(alpha_k^-)`.
  4. If cutting fails any topological invariant (non-manifold, tangled/degenerate handles, or
     genus > max_genus), returns a clean `status="declined"` report explaining what is missing.
"""
from __future__ import annotations

import heapq
import math
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from common import MeshData, build_positive_laplacian, make_mesh_data, vertex_adjacency_list
from landmarks import Landmark
from layout_graph import (
    BranchSpec,
    CapSpec,
    LayoutGraph,
    SaddleSpec,
    _estimate_cap_aspect,
    _measure_saddle_gap_and_seam,
    _mesh_edge_graph,
    _polyline_length,
    _select_isoline_for_branch,
)
from patch_conformal import extract_boundary_loops, submesh_euler_and_manifold
from rings_layout import MergeTreeNode, extract_isolines_at_level, solve_harmonic_dirichlet


# ---------------------------------------------------------------------------
# Tree-Cotree Shortest Non-Separating Loop Finder & Closed-Loop Slitter
# ---------------------------------------------------------------------------

def _mesh_genus_stats(F: np.ndarray) -> dict[str, int]:
    info = submesh_euler_and_manifold(F)
    loops = extract_boundary_loops(F)
    b = len(loops)
    # For 1 connected orientable manifold component: chi = 2 - 2g - b  =>  2g = 2 - chi - b
    two_g = 2 - info["euler"] - b
    g = two_g // 2 if (two_g >= 0 and two_g % 2 == 0) else -1
    return {**info, "n_bnd_loops": b, "genus": g}


def _face_components_count(F: np.ndarray) -> int:
    if len(F) == 0:
        return 0
    edge_f: dict[tuple[int, int], list[int]] = {}
    for fi, (a, b, c) in enumerate(F):
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            ek = (u, v) if u < v else (v, u)
            edge_f.setdefault(ek, []).append(fi)
    rows, cols = [], []
    for fl in edge_f.values():
        if len(fl) == 2:
            rows.extend([fl[0], fl[1]])
            cols.extend([fl[1], fl[0]])
    adj = sp.csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(len(F), len(F)))
    n_c, _ = sp.csgraph.connected_components(adj, directed=False)
    return int(n_c)


def _slit_along_closed_loop(
    V: np.ndarray,
    F: np.ndarray,
    loop: list[int],
) -> tuple[np.ndarray, np.ndarray, list[int], list[int]] | None:
    """Slit mesh `(V, F)` along a strictly interior simple closed vertex loop `loop = [v_0, ..., v_{k-1}]`.

    Duplicates every vertex on `loop` into LEFT copy (original IDs, `loop_pos`) and RIGHT copy
    (new IDs, `loop_neg`). Returns `(V_new, F_new, loop_pos, loop_neg)` or None if invalid.
    """
    k = len(loop)
    if k < 3 or len(set(loop)) != k:
        return None

    he_face: dict[tuple[int, int], int] = {}
    for fi, (a, b, c) in enumerate(F):
        ia, ib, ic = int(a), int(b), int(c)
        he_face[(ia, ib)] = fi
        he_face[(ib, ic)] = fi
        he_face[(ic, ia)] = fi

    cut_edges: set[tuple[int, int]] = set()
    for i in range(k):
        u, v = loop[i], loop[(i + 1) % k]
        if (u, v) not in he_face or (v, u) not in he_face:
            return None  # loop edge missing or already on boundary
        cut_edges.add((u, v) if u < v else (v, u))

    V_list = V.tolist()
    F_new = F.copy()
    right_map: dict[int, int] = {}
    loop_pos: list[int] = list(loop)
    loop_neg: list[int] = []
    for pv in loop:
        nv = len(V_list)
        V_list.append(list(V_list[pv]))
        right_map[pv] = nv
        loop_neg.append(nv)

    def _step_neighbors(fi: int, center_v: int) -> list[tuple[int | None, tuple[int, int]]]:
        tri = [int(F[fi, 0]), int(F[fi, 1]), int(F[fi, 2])]
        pos = tri.index(center_v)
        v_prev = tri[(pos - 1) % 3]
        v_next = tri[(pos + 1) % 3]
        e1 = (center_v, v_prev) if center_v < v_prev else (v_prev, center_v)
        e2 = (center_v, v_next) if center_v < v_next else (v_next, center_v)
        return [(he_face.get((center_v, v_prev)), e1), (he_face.get((v_next, center_v)), e2)]

    # For each vertex `pv = loop[i]`, fan strictly on the RIGHT side of directed loop edge `v_prev -> pv -> v_next`
    for i, pv in enumerate(loop):
        v_prev = loop[(i - 1) % k]
        v_next = loop[(i + 1) % k]
        # Face on RIGHT of `pv -> v_next` owns `(v_next, pv)`; face on RIGHT of `v_prev -> pv` owns `(pv, v_prev)`
        f_r1 = he_face.get((v_next, pv))
        f_r2 = he_face.get((pv, v_prev))
        right_faces: set[int] = set()
        stack = [f for f in (f_r1, f_r2) if f is not None]
        while stack:
            fi = stack.pop()
            if fi in right_faces:
                continue
            right_faces.add(fi)
            for fn, ek in _step_neighbors(fi, pv):
                if fn is not None and fn not in right_faces and ek not in cut_edges:
                    stack.append(fn)
        # Safety check: left-side face must NOT have been reached (would mean pinch/non-manifold loop!)
        f_l1 = he_face.get((pv, v_next))
        if f_l1 is not None and f_l1 in right_faces:
            return None
        nv = right_map[pv]
        for fi in right_faces:
            for slot in range(3):
                if int(F_new[fi, slot]) == pv:
                    F_new[fi, slot] = nv

    return np.asarray(V_list, dtype=np.float64), F_new, loop_pos, loop_neg


def _tree_cotree_generators(
    V: np.ndarray,
    F: np.ndarray,
    root: int,
    forbidden_verts: set[int],
) -> list[tuple[float, list[int]]]:
    """Run Tree-Cotree from `root` (avoiding `forbidden_verts`) and return candidate simple loops sorted by length."""
    n_v = len(V)
    n_f = len(F)
    edge_faces: dict[tuple[int, int], list[int]] = {}
    for fi, (a, b, c) in enumerate(F):
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            ek = (u, v) if u < v else (v, u)
            edge_faces.setdefault(ek, []).append(fi)

    adj: list[list[tuple[int, float]]] = [[] for _ in range(n_v)]
    for (u, v), fl in edge_faces.items():
        if len(fl) != 2:
            continue
        if u in forbidden_verts or v in forbidden_verts:
            continue
        w = float(np.linalg.norm(V[u] - V[v]))
        adj[u].append((v, w))
        adj[v].append((u, w))

    # Dijkstra shortest-path tree from `root` inside allowed interior vertices
    dist = np.full(n_v, np.inf, dtype=np.float64)
    parent = np.full(n_v, -1, dtype=np.int64)
    if root in forbidden_verts:
        return []
    dist[root] = 0.0
    pq: list[tuple[float, int]] = [(0.0, root)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                parent[v] = u
                heapq.heappush(pq, (nd, v))

    tree_edges: set[tuple[int, int]] = set()
    for v in range(n_v):
        p = int(parent[v])
        if p >= 0:
            tree_edges.add((v, p) if v < p else (p, v))

    # Build dual spanning forest over faces using non-tree edges (max cycle length first so leftovers are SHORTEST!)
    cand_dual: list[tuple[float, int, int, tuple[int, int]]] = []
    # Also connect across boundary-touching interior edges FIRST (infinite priority) so dual spans around boundaries
    for ek, fl in edge_faces.items():
        if len(fl) != 2 or ek in tree_edges:
            continue
        u, v = ek
        if (not math.isfinite(dist[u])) or (not math.isfinite(dist[v])):
            cand_dual.append((1e12, fl[0], fl[1], ek))
        else:
            clen = float(dist[u] + dist[v] + np.linalg.norm(V[u] - V[v]))
            cand_dual.append((clen, fl[0], fl[1], ek))
    cand_dual.sort(key=lambda x: x[0], reverse=True)

    df_par = list(range(n_f))

    def _dfind(x: int) -> int:
        while df_par[x] != x:
            df_par[x] = df_par[df_par[x]]
            x = df_par[x]
        return x

    loops: list[tuple[float, list[int]]] = []
    for clen, f0, f1, ek in cand_dual:
        r0, r1 = _dfind(f0), _dfind(f1)
        if r0 != r1:
            df_par[r0] = r1
            continue
        if clen >= 1e11:
            continue
        u, v = ek
        pu = [u]
        while pu[-1] != root and parent[pu[-1]] >= 0:
            pu.append(int(parent[pu[-1]]))
        pv = [v]
        while pv[-1] != root and parent[pv[-1]] >= 0:
            pv.append(int(parent[pv[-1]]))
        su = set(pu)
        lca = next((x for x in pv if x in su), -1)
        if lca < 0:
            continue
        loop = pu[: pu.index(lca) + 1] + list(reversed(pv[: pv.index(lca)]))
        if len(loop) >= 4 and len(set(loop)) == len(loop):
            pts = V[loop]
            elen = float(np.sum(np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)))
            loops.append((elen, loop))

    loops.sort(key=lambda x: x[0])
    return loops


def detect_and_cut_handles(
    md: MeshData,
    *,
    max_genus: int = 6,
) -> dict[str, Any]:
    """Detect handles on a closed manifold genus > 0 mesh and cut each along a shortest non-separating loop.

    Reduces genus g -> 0 iteratively, producing a clean genus-0 MeshData with 2g matched open boundary
    loops `(loop_pos_i, loop_neg_i)` (exact 1-to-1 vertex correspondence along each cut).
    """
    st0 = _mesh_genus_stats(md.F)
    if st0["n_nm"] > 0 or st0["n_bnd"] > 0:
        return {"status": "not_closed_manifold", "genus": 0, "stats": st0}
    g0 = st0["genus"]
    if g0 <= 0:
        return {"status": "genus_zero", "genus": 0, "md_cut": md, "cut_loop_pairs": []}
    if g0 > max_genus:
        return {"status": "declined", "genus": g0, "reason": f"genus={g0} > max_genus={max_genus}"}

    V_cur = md.Vn.copy()
    F_cur = md.F.copy()
    cut_pairs: list[tuple[list[int], list[int]]] = []
    cut_lengths: list[float] = []

    for step in range(g0):
        st_cur = _mesh_genus_stats(F_cur)
        g_cur = st_cur["genus"]
        if g_cur <= 0:
            break

        # Build forbidden vertex set: all current boundary vertices + their 1-ring (keeps cut loops strictly disjoint!)
        cur_loops = extract_boundary_loops(F_cur)
        bnd_v = {v for lp in cur_loops for v in lp}
        nbrs_cur = vertex_adjacency_list(F_cur, len(V_cur))
        forb = set(bnd_v)
        for bv in bnd_v:
            forb.update(nbrs_cur[bv])

        allowed = [v for v in range(len(V_cur)) if v not in forb]
        if not allowed:
            return {"status": "declined", "genus": g0, "reason": f"step_{step}:no_interior_vertices_for_cut"}

        # Stage 1: Global Tree-Cotree from centroid-nearest allowed vertex to locate handles
        cent = V_cur[allowed].mean(axis=0)
        root0 = min(allowed, key=lambda v: float(np.linalg.norm(V_cur[v] - cent)))
        base_gens = _tree_cotree_generators(V_cur, F_cur, root0, forb)

        # Stage 2: Tighten locally by re-running Tree-Cotree from midpoint vertices along each generator!
        cand_loops: list[tuple[float, list[int]]] = list(base_gens)
        probe_roots: set[int] = set()
        for _, glp in base_gens[: 2 * g_cur + 2]:
            L = len(glp)
            for frac in (0.33, 0.50, 0.67):
                rv = glp[int(frac * L) % L]
                if rv not in forb:
                    probe_roots.add(rv)
        for pr in list(probe_roots)[:12]:
            local_gens = _tree_cotree_generators(V_cur, F_cur, pr, forb)
            if local_gens:
                cand_loops.extend(local_gens[:3])

        cand_loops.sort(key=lambda x: x[0])

        # Pick the SHORTEST non-separating simple loop that cleanly reduces genus by 1!
        cut_done = False
        seen_sig: set[frozenset[int]] = set()
        for elen, lp in cand_loops:
            sig = frozenset(lp)
            if sig in seen_sig:
                continue
            seen_sig.add(sig)
            if any(v in forb for v in lp):
                continue
            slit = _slit_along_closed_loop(V_cur, F_cur, lp)
            if slit is None:
                continue
            V_try, F_try, lp_pos, lp_neg = slit
            if _face_components_count(F_try) != 1:
                continue  # separating loop! skip
            st_try = _mesh_genus_stats(F_try)
            if st_try["n_nm"] == 0 and st_try["genus"] == g_cur - 1 and st_try["n_bnd_loops"] == st_cur["n_bnd_loops"] + 2:
                V_cur, F_cur = V_try, F_try
                cut_pairs.append((lp_pos, lp_neg))
                cut_lengths.append(round(elen, 5))
                cut_done = True
                break

        if not cut_done:
            return {
                "status": "declined",
                "genus": g0,
                "reason": f"step_{step}:no_disjoint_non_separating_cut_loop_found (tried {len(seen_sig)})",
            }

    st_final = _mesh_genus_stats(F_cur)
    if st_final["genus"] != 0 or st_final["n_nm"] != 0 or st_final["n_bnd_loops"] != 2 * g0:
        return {
            "status": "declined",
            "genus": g0,
            "reason": f"final_topology_mismatch: {st_final}",
        }

    # Build MeshData preserving original (center, diag) coordinate frame!
    e1 = V_cur[F_cur[:, 1]] - V_cur[F_cur[:, 0]]
    e2 = V_cur[F_cur[:, 2]] - V_cur[F_cur[:, 0]]
    cross = np.cross(e1, e2)
    dbl = np.linalg.norm(cross, axis=1)
    FA = 0.5 * dbl
    FN = cross / np.maximum(dbl[:, None], 1e-15)
    N = np.zeros_like(V_cur)
    for k in range(3):
        np.add.at(N, F_cur[:, k], cross)
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-15)
    V_world_cut = V_cur * md.diag + md.center[None, :]
    md_cut = MeshData(
        V=V_world_cut, F=F_cur, center=md.center.copy(), diag=md.diag,
        Vn=V_cur, N=N, FN=FN, FA=FA,
    )

    return {
        "status": "cut_ok",
        "genus": g0,
        "md_cut": md_cut,
        "cut_loop_pairs": cut_pairs,
        "cut_lengths": cut_lengths,
        "cut_genus": st_final["genus"],
        "cut_n_bnd_loops": st_final["n_bnd_loops"],
    }


# ---------------------------------------------------------------------------
# Genus-0 LayoutGraph Builder on Handle-Cut Mesh (Matched Cut-Loop Counts!)
# ---------------------------------------------------------------------------

def build_genus_cut_layout_graph(
    md_orig: MeshData,
    cut_info: dict[str, Any],
    landmarks: list[Landmark],
    sym: dict[str, Any],
) -> dict[str, Any]:
    """Build a genus-0 LayoutGraph on `cut_info['md_cut']` where each handle cut `(alpha_k^+, alpha_k^-)`
    acts as a pair of uncapped leaf sources coupled in `lg.mirror_branch_pairs` (exact matching edge counts!).

    Returns `{"layout_graph": lg, "handle_cut_pairs": [(nid_pos, nid_neg, lp_pos_pts, lp_neg_pts), ...]}`.
    """
    md_cut: MeshData = cut_info["md_cut"]
    cut_pairs: list[tuple[list[int], list[int]]] = cut_info["cut_loop_pairs"]
    n_v = len(md_cut.Vn)
    nbrs = vertex_adjacency_list(md_cut.F, n_v)
    G = _mesh_edge_graph(md_cut)
    L_cut, _ = build_positive_laplacian(md_cut.Vn, md_cut.F)

    # All vertices on or within 2 hops of cut boundary loops
    cut_v_set: set[int] = set()
    for lp_p, lp_n in cut_pairs:
        cut_v_set.update(lp_p)
        cut_v_set.update(lp_n)
    near_cut = set(cut_v_set)
    for _ in range(2):
        for v in list(near_cut):
            near_cut.update(nbrs[v])

    # Build source list: first all 2g handle-cut loops, then non-colliding K1 landmarks
    sources: list[dict[str, Any]] = []
    used_src: set[int] = set()

    for ci, (lp_p, lp_n) in enumerate(cut_pairs):
        for side_tag, lp in (("pos", lp_p), ("neg", lp_n)):
            disk = set(lp)
            sources.append({
                "id": f"H{ci}_{side_tag}",
                "kind": "handle_cut",
                "is_handle_cut": True,
                "cut_index": ci,
                "cut_side": side_tag,
                "loop_verts": list(lp),
                "vertex": lp[0],
                "pos_norm": md_cut.Vn[lp].mean(axis=0).tolist(),
                "radius_norm": max(0.02, _polyline_length(md_cut.Vn[lp], closed=True) / (2.0 * math.pi)),
                "disk": disk,
                "full_ids": [],
            })
            used_src |= disk

    # Map K1 landmarks onto md_cut (skip any sitting on top of a handle cut!)
    cut_tree = cKDTree(md_cut.Vn)
    for lm in landmarks:
        p = np.asarray(lm.pos_norm, dtype=np.float64)
        _, vi = cut_tree.query(p, k=1)
        vi = int(vi)
        if vi in near_cut or vi in used_src:
            continue
        d_lm = sp.csgraph.dijkstra(G, directed=False, indices=vi)
        r_disk = float(np.clip(0.30 * lm.radius_norm, 0.010, 0.025))
        cand = set(int(v) for v in np.where(d_lm <= r_disk)[0])
        cand.add(vi)
        clean = {v for v in cand if v not in near_cut and v not in used_src and all(nb not in used_src for nb in nbrs[v])}
        if not clean:
            clean = {vi}
        sources.append({
            "id": lm.id,
            "kind": lm.kind,
            "is_handle_cut": False,
            "cut_index": -1,
            "cut_side": "",
            "loop_verts": [],
            "vertex": vi,
            "pos_norm": md_cut.Vn[vi].tolist(),
            "radius_norm": float(lm.radius_norm),
            "disk": clean,
            "full_ids": [lm.id],
            "paired_with": lm.paired_with,
            "symmetry_role": lm.symmetry_role,
        })
        used_src |= clean

    # Far-field sink: vertex farthest from ALL sources (landmarks + handle cuts)
    d_any = sp.csgraph.dijkstra(G, directed=False, indices=sorted(used_src), min_only=True)
    free_cands = [v for v in range(n_v) if v not in used_src and all(nb not in used_src for nb in nbrs[v])]
    v_sink = max(free_cands, key=lambda v: float(d_any[v]))
    d_sink = sp.csgraph.dijkstra(G, directed=False, indices=v_sink)
    r_sink = min(0.028, 0.22 * float(d_any[v_sink]))
    sink_verts = {
        int(v) for v in np.where(d_sink <= r_sink)[0]
        if v not in used_src and all(nb not in used_src for nb in nbrs[v])
    }
    if not sink_verts:
        sink_verts = {v_sink}

    src_list = sorted(used_src)
    sink_list = sorted(sink_verts - used_src)
    fixed_idx = np.array(src_list + sink_list, dtype=np.int64)
    fixed_vals = np.concatenate([np.ones(len(src_list)), np.zeros(len(sink_list))])
    phi = solve_harmonic_dirichlet(L_cut, fixed_idx, fixed_vals)

    # Superlevel merge tree on genus-0 `md_cut`!
    nodes: dict[int, MergeTreeNode] = {}
    uf_parent: dict[int, int] = {}
    comp_to_node: dict[int, int] = {}
    active = np.zeros(n_v, dtype=bool)

    def _find(x: int) -> int:
        while uf_parent[x] != x:
            uf_parent[x] = uf_parent[uf_parent[x]]
            x = uf_parent[x]
        return x

    for k, src in enumerate(sources):
        disk = src["disk"]
        rep = min(disk)
        nodes[k] = MergeTreeNode(
            node_id=k, is_leaf=True, landmark_id=src["id"],
            phi_hi=1.0, phi_lo=0.0, verts=sorted(disk),
        )
        for v in disk:
            active[v] = True
            uf_parent[v] = rep
        comp_to_node[rep] = k

    next_nid = len(sources)
    sink_set = set(sink_list)
    free_verts = [v for v in range(n_v) if (not active[v]) and (v not in sink_set)]
    free_verts.sort(key=lambda v: (-float(phi[v]), v))

    for v in free_verts:
        active[v] = True
        adj_reps = {_find(nb) for nb in nbrs[v] if active[nb]}
        adj_valid = sorted([r for r in adj_reps if r in comp_to_node], key=lambda r: comp_to_node[r])
        if not adj_valid:
            uf_parent[v] = v
            continue
        if len(adj_valid) == 1:
            rep = adj_valid[0]
            uf_parent[v] = rep
            nodes[comp_to_node[rep]].verts.append(v)
        else:
            cur_rep = adj_valid[0]
            phi_s = float(phi[v])
            for other_rep in adj_valid[1:]:
                n_a = comp_to_node[cur_rep]
                n_b = comp_to_node[other_rep]
                nodes[n_a].phi_lo = phi_s
                nodes[n_b].phi_lo = phi_s
                new_id = next_nid
                next_nid += 1
                nodes[n_a].parent = new_id
                nodes[n_b].parent = new_id
                nodes[new_id] = MergeTreeNode(
                    node_id=new_id, is_leaf=False, landmark_id=None,
                    phi_hi=phi_s, phi_lo=0.0, children=[n_a, n_b],
                    saddle_vertex=v, saddle_pos_norm=md_cut.Vn[v].tolist(),
                    verts=[v],
                )
                uf_parent[other_rep] = cur_rep
                uf_parent[v] = cur_rep
                comp_to_node[cur_rep] = new_id

    roots = [nid for nid, nd in nodes.items() if nd.parent is None]
    roots.sort(key=lambda nid: len(nodes[nid].verts), reverse=True)
    while len(roots) > 1:
        r_a, r_b = roots[0], roots[1]
        phi_s = min(nodes[r_a].phi_hi, nodes[r_b].phi_hi) * 0.5
        nodes[r_a].phi_lo = phi_s
        nodes[r_b].phi_lo = phi_s
        new_id = next_nid
        next_nid += 1
        nodes[r_a].parent = new_id
        nodes[r_b].parent = new_id
        nodes[new_id] = MergeTreeNode(
            node_id=new_id, is_leaf=False, landmark_id=None,
            phi_hi=phi_s, phi_lo=0.0, children=[r_a, r_b],
            saddle_vertex=sink_list[0], saddle_pos_norm=md_cut.Vn[sink_list[0]].tolist(),
            verts=[],
        )
        roots = [new_id] + roots[2:]
    root_id = roots[0]

    # Collect subtree vertices, centroids, and branch geometric specs
    vert_area = np.zeros(n_v, dtype=np.float64)
    for k in range(3):
        np.add.at(vert_area, md_cut.F[:, k], md_cut.FA / 3.0)

    subtree_v: dict[int, set[int]] = {}
    subtree_c: dict[int, np.ndarray] = {}

    def _collect(nid: int) -> set[int]:
        if nid in subtree_v:
            return subtree_v[nid]
        s = set(nodes[nid].verts)
        for ch in nodes[nid].children:
            s |= _collect(ch)
        subtree_v[nid] = s
        subtree_c[nid] = md_cut.Vn[list(s)].mean(axis=0) if s else np.zeros(3)
        return s

    _collect(root_id)

    src_by_id = {s["id"]: s for s in sources}
    top_iso: dict[int, np.ndarray | None] = {}
    bot_iso: dict[int, np.ndarray | None] = {}
    branches: dict[int, BranchSpec] = {}
    caps: list[CapSpec] = []
    handle_cut_leaf_nids: set[int] = set()

    for nid, nd in nodes.items():
        phi_hi = 1.0 if nd.is_leaf else float(nd.phi_hi)
        phi_lo = 0.0 if nd.parent is None else float(nd.phi_lo)
        span = max(phi_hi - phi_lo, 0.0)
        b_verts = [v for v in nd.verts if phi_lo < phi[v] < phi_hi]
        b_area = float(np.sum(vert_area[b_verts])) if b_verts else 0.002

        src_info = src_by_id.get(nd.landmark_id) if (nd.is_leaf and nd.landmark_id) else None
        is_hcut = bool(src_info is not None and src_info["is_handle_cut"])
        if is_hcut:
            handle_cut_leaf_nids.add(nid)

        if span >= 2e-4:
            m_hi = min(0.10 * span, 0.025) if nd.is_leaf else min(0.08 * span, 0.012)
            m_lo = min(0.08 * span, 0.012)
            hi_l = max(phi_lo + 0.15 * span, phi_hi - m_hi)
            lo_l = min(phi_hi - 0.15 * span, phi_lo + m_lo)
            lv_top, lv_mid, lv_bot = hi_l, 0.5 * (hi_l + lo_l), lo_l
        else:
            lv_top = lv_mid = lv_bot = 0.5 * (phi_hi + phi_lo)

        sv, sc = subtree_v[nid], subtree_c[nid]
        if is_hcut and src_info is not None:
            pts_t = md_cut.Vn[src_info["loop_verts"]].copy()
        else:
            pts_t = _select_isoline_for_branch(extract_isolines_at_level(md_cut.Vn, md_cut.F, phi, lv_top), sv, sc, False)
        pts_m = _select_isoline_for_branch(extract_isolines_at_level(md_cut.Vn, md_cut.F, phi, lv_mid), sv, sc, False)
        pts_b = _select_isoline_for_branch(extract_isolines_at_level(md_cut.Vn, md_cut.F, phi, lv_bot), sv, sc, False)
        avail = pts_m if pts_m is not None else (pts_t if pts_t is not None else pts_b)
        pts_t = pts_t if pts_t is not None else avail
        pts_m = pts_m if pts_m is not None else avail
        pts_b = pts_b if pts_b is not None else avail
        top_iso[nid], bot_iso[nid] = pts_t, pts_b

        L_top = max(_polyline_length(pts_t, True) if pts_t is not None else 0.06, 0.020)
        L_mid = max(_polyline_length(pts_m, True) if pts_m is not None else L_top, 0.020)
        L_bot = max(_polyline_length(pts_b, True) if pts_b is not None else L_mid, 0.020)
        H_area = b_area / max(L_mid, 1e-4)
        H_dist = 0.0
        if pts_t is not None and pts_b is not None and len(pts_t) >= 2 and len(pts_b) >= 2:
            d_tb, _ = cKDTree(pts_b).query(pts_t, k=1)
            H_dist = float(np.median(d_tb))
        H_merid = max(0.5 * (H_area + H_dist) if H_dist > 1e-4 else H_area, 0.012)

        branches[nid] = BranchSpec(
            node_id=nid, is_leaf=nd.is_leaf, is_open_arc=False,
            landmark_id=nd.landmark_id,
            L_top=L_top, L_mid=L_mid, L_bot=L_bot, H_merid=H_merid, area=b_area,
            parent=nd.parent, children=list(nd.children),
            phi_hi=phi_hi, phi_lo=phi_lo,
            landmark_pos_norm=src_info["pos_norm"] if (src_info and not is_hcut) else None,
            landmark_ids_full=list(src_info["full_ids"]) if src_info else [],
        )
        # Emit CapSpec ONLY for real landmarks (handle cuts stay OPEN so they weld directly together!)
        if nd.is_leaf and not is_hcut:
            aspect = _estimate_cap_aspect(pts_t, False) if pts_t is not None else 0.5
            caps.append(CapSpec(
                cap_id=f"leaf_{nid}", node_id=nid, is_open_arc=False, is_sink=False,
                aspect_ratio=aspect, apex_pos_norm=src_info["pos_norm"] if src_info else None,
            ))

    # Closed sink cap at root
    pts_sink = bot_iso.get(root_id)
    sink_aspect = _estimate_cap_aspect(pts_sink, False) if pts_sink is not None else 0.5
    caps.append(CapSpec(
        cap_id=f"sink_{root_id}", node_id=root_id, is_open_arc=False, is_sink=True,
        aspect_ratio=sink_aspect, apex_pos_norm=md_cut.Vn[sink_list].mean(axis=0).tolist(),
    ))

    # Saddles
    saddles: dict[int, SaddleSpec] = {}
    for nid, nd in nodes.items():
        if nd.is_leaf:
            continue
        sad_pos = np.asarray(nd.saddle_pos_norm, dtype=np.float64) if nd.saddle_pos_norm else np.zeros(3)
        ch = list(nd.children)
        pts_a = bot_iso.get(ch[0]) if len(ch) >= 1 else None
        pts_b = bot_iso.get(ch[1]) if len(ch) >= 2 else None
        L_w, L_h = _measure_saddle_gap_and_seam(pts_a, pts_b, "full_binary", sad_pos)
        saddles[nid] = SaddleSpec(
            node_id=nid, kind="full_binary", children=ch,
            L_w=L_w, L_h=L_h, saddle_pos_norm=sad_pos.tolist(), phi=float(nd.phi_hi),
        )

    # Couple EVERY handle-cut pair `(nid_pos, nid_neg)` in `mirror_branch_pairs` so K3's unchanged MILP
    # enforces `n_top(pos) == n_top(neg)` (exact matching edge counts across every handle cut!)
    mirror_pairs: list[tuple[int, int]] = []
    handle_cut_pairs_meta: list[dict[str, Any]] = []
    for ci in range(len(cut_pairs)):
        nid_pos = 2 * ci
        nid_neg = 2 * ci + 1
        mirror_pairs.append((nid_pos, nid_neg))
        lp_p, lp_n = cut_pairs[ci]
        # Note: keep both cut-loop lengths identical in the MILP target!
        L_avg = 0.5 * (branches[nid_pos].L_top + branches[nid_neg].L_top)
        branches[nid_pos].L_top = L_avg
        branches[nid_neg].L_top = L_avg
        handle_cut_pairs_meta.append({
            "cut_index": ci,
            "nid_pos": nid_pos,
            "nid_neg": nid_neg,
            "loop_pos_verts": lp_p,
            "loop_neg_verts": lp_n,
            "loop_pts_norm": md_cut.Vn[lp_p].copy(),
        })

    n_sym = np.asarray(sym["normal"], dtype=np.float64)
    n_sym /= max(float(np.linalg.norm(n_sym)), 1e-12)
    lg = LayoutGraph(
        mode="genus_cut_full",
        is_half=False,
        is_open_sink=False,
        root_id=root_id,
        branches=branches,
        saddles=saddles,
        caps=caps,
        mirror_branch_pairs=mirror_pairs,
        total_area_full=float(md_cut.FA.sum()),
        n_active_landmarks_full=sum(1 for s in sources if not s["is_handle_cut"]),
        sym_normal=n_sym,
        sym_offset=float(sym["offset"]),
        md_work=md_cut,
        md_full=md_orig,
        phi=phi,
        nodes=nodes,
        subtree_verts=subtree_v,
        subtree_cents=subtree_c,
        plane_verts=set(),
        sink_verts=sink_list,
        active_landmarks_meta=[s for s in sources if not s["is_handle_cut"]],
    )
    return {
        "layout_graph": lg,
        "handle_cut_leaf_nids": handle_cut_leaf_nids,
        "handle_cut_pairs": handle_cut_pairs_meta,
    }


def mesh_genus_nonzero_via_cuts(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Convenience re-export helper; full end-to-end execution lives in `mesher_v3.emit_conformal_ring_mesh`."""
    from mesher_v3 import emit_conformal_ring_mesh
    return emit_conformal_ring_mesh(*args, **kwargs)
