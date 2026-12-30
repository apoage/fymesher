"""FYM-K4 Step 1: Per-patch 2D bijective conformal / SLIM surface parameterization & quad-pattern pullback.

Cuts each quantised patch (cap, half-cap, closed annulus cut along 1 spoke, half-annulus,
and pants/saddle patch cut along 0/1/2 spokes) from the input triangle surface, maps it to
the pattern's convex planar domain with fixed arc-length boundary positions via:
  1. Floater Mean-Value Coordinates (strictly positive weights -> guaranteed bijective; Tutte fallback),
  2. Local-global Symmetric-Dirichlet (SLIM) iterations with exact max-step flip-prevention line search
     (plus exact seamless periodicity coupling along the spoke cut on closed annuli),
places the quantised quad pattern in the exact same planar domain via harmonic quad Laplacian,
and pulls interior vertices back to 3D via exact 2D barycentric lookup on the triangulated patch.
"""
from __future__ import annotations

import heapq
import math
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree


# ---------------------------------------------------------------------------
# Exact Harmonic-Level Mesh Slicing
# ---------------------------------------------------------------------------

def slice_mesh_at_levels(
    V: np.ndarray,
    F: np.ndarray,
    phi: np.ndarray,
    levels: list[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice triangle mesh `(V, F)` cleanly along every scalar isoline `phi == lv` in `levels`.

    Every resulting triangle lies strictly between consecutive levels, and every isoline is an
    exact manifold sequence of mesh edges.
    """
    lv_sorted = sorted(set(float(x) for x in levels))
    V_cur = np.asarray(V, dtype=np.float64).copy()
    F_cur = np.asarray(F, dtype=np.int64).copy()
    phi_cur = np.asarray(phi, dtype=np.float64).copy()

    # Deterministically nudge any original vertex sitting within 1e-10 of a target level
    for lv in lv_sorted:
        near = np.abs(phi_cur - lv) < 1e-10
        if np.any(near):
            idx = np.where(near)[0]
            phi_cur[idx] = np.where(phi_cur[idx] >= lv, lv + 1e-10, lv - 1e-10)

    for lv in lv_sorted:
        p0 = phi_cur[F_cur[:, 0]]
        p1 = phi_cur[F_cur[:, 1]]
        p2 = phi_cur[F_cur[:, 2]]
        hi0 = p0 > lv
        hi1 = p1 > lv
        hi2 = p2 > lv
        n_hi = hi0.astype(np.int8) + hi1.astype(np.int8) + hi2.astype(np.int8)
        cross = np.where((n_hi == 1) | (n_hi == 2))[0]
        if len(cross) == 0:
            continue

        keep_mask = (n_hi == 0) | (n_hi == 3)
        new_faces: list[list[int]] = F_cur[keep_mask].tolist()
        verts_list: list[list[float]] = V_cur.tolist()
        phi_list: list[float] = phi_cur.tolist()
        edge_mid: dict[tuple[int, int], int] = {}

        def _split_edge(u: int, v: int) -> int:
            key = (u, v) if u < v else (v, u)
            if key not in edge_mid:
                du = phi_cur[u] - lv
                dv = phi_cur[v] - lv
                denom = du - dv
                t = float(du / denom) if abs(denom) > 1e-18 else 0.5
                t = max(2e-3, min(1.0 - 2e-3, t))
                pt = (1.0 - t) * V_cur[u] + t * V_cur[v]
                vid = len(verts_list)
                verts_list.append(pt.tolist())
                phi_list.append(lv)
                edge_mid[key] = vid
            return edge_mid[key]

        for ti in cross:
            tri = [int(F_cur[ti, 0]), int(F_cur[ti, 1]), int(F_cur[ti, 2])]
            his = [bool(hi0[ti]), bool(hi1[ti]), bool(hi2[ti])]
            if int(n_hi[ti]) == 1:
                k = his.index(True)
            else:
                k = his.index(False)
            a, b, c = tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]
            ab = _split_edge(a, b)
            ac = _split_edge(a, c)
            # Emit 1 triangle on `a` side + 2 triangles on `(b, c)` side (preserving exact CCW winding!)
            new_faces.append([a, ab, ac])
            # Choose shorter diagonal of quad (ab, b, c, ac) for better triangle quality
            d1 = float(np.sum((np.asarray(verts_list[ab]) - np.asarray(verts_list[c])) ** 2))
            d2 = float(np.sum((np.asarray(verts_list[b]) - np.asarray(verts_list[ac])) ** 2))
            if d1 <= d2:
                new_faces.append([ab, b, c])
                new_faces.append([ab, c, ac])
            else:
                new_faces.append([ab, b, ac])
                new_faces.append([b, c, ac])

        V_cur = np.asarray(verts_list, dtype=np.float64)
        F_cur = np.asarray(new_faces, dtype=np.int64)
        phi_cur = np.asarray(phi_list, dtype=np.float64)

    return V_cur, F_cur, phi_cur


# ---------------------------------------------------------------------------
# Submesh Topology & Boundary Extraction
# ---------------------------------------------------------------------------

def extract_boundary_loops(F: np.ndarray) -> list[list[int]]:
    """Extract ordered boundary vertex loops (interior on LEFT of each directed boundary edge)."""
    directed: set[tuple[int, int]] = set()
    for a, b, c in F:
        ia, ib, ic = int(a), int(b), int(c)
        directed.add((ia, ib))
        directed.add((ib, ic))
        directed.add((ic, ia))

    nxt_map: dict[int, list[int]] = {}
    for u, v in directed:
        if (v, u) not in directed:
            nxt_map.setdefault(u, []).append(v)

    visited: set[tuple[int, int]] = set()
    loops: list[list[int]] = []
    for u0, targets in nxt_map.items():
        for v0 in targets:
            if (u0, v0) in visited:
                continue
            lp = [u0]
            visited.add((u0, v0))
            cur = v0
            guard = 0
            while cur != u0 and guard < 200000:
                guard += 1
                lp.append(cur)
                cands = [w for w in nxt_map.get(cur, []) if (cur, w) not in visited]
                if not cands:
                    break
                visited.add((cur, cands[0]))
                cur = cands[0]
            if len(lp) >= 3 and cur == u0:
                loops.append(lp)
    return loops


def submesh_euler_and_manifold(F: np.ndarray) -> dict[str, int]:
    """Compute (n_verts, n_edges, n_faces, euler, n_nonmanifold, n_bnd_edges) on submesh F."""
    if len(F) == 0:
        return {"n_v": 0, "n_e": 0, "n_f": 0, "euler": 0, "n_nm": 0, "n_bnd": 0}
    used = np.unique(F.ravel())
    edge_cnt: dict[tuple[int, int], int] = {}
    for a, b, c in F:
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            ek = (u, v) if u < v else (v, u)
            edge_cnt[ek] = edge_cnt.get(ek, 0) + 1
    n_v = len(used)
    n_e = len(edge_cnt)
    n_f = len(F)
    n_nm = sum(1 for c in edge_cnt.values() if c > 2)
    n_bnd = sum(1 for c in edge_cnt.values() if c == 1)
    return {
        "n_v": n_v,
        "n_e": n_e,
        "n_f": n_f,
        "euler": n_v - n_e + n_f,
        "n_nm": n_nm,
        "n_bnd": n_bnd,
    }


def compact_submesh(V: np.ndarray, F: np.ndarray, keep_largest_face_comp: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compact submesh vertices, optionally keeping the largest edge-connected face component."""
    if len(F) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.int64)

    F_sel = F
    if keep_largest_face_comp and len(F) > 1:
        # Face adjacency across shared manifold edges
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
        adj_f = sp.csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(len(F), len(F)))
        n_comp, labels = sp.csgraph.connected_components(adj_f, directed=False)
        if n_comp > 1:
            e1 = V[F[:, 1]] - V[F[:, 0]]
            e2 = V[F[:, 2]] - V[F[:, 0]]
            areas = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
            comp_a = np.bincount(labels, weights=areas, minlength=n_comp)
            main_c = int(np.argmax(comp_a))
            F_sel = F[labels == main_c]

    used = np.unique(F_sel.ravel())
    remap = np.full(len(V), -1, dtype=np.int64)
    remap[used] = np.arange(len(used), dtype=np.int64)
    return V[used].copy(), remap[F_sel].copy(), used


def split_boundary_spanning_triangles(
    V: np.ndarray,
    F: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Ensure ZERO interior edges connect two boundary vertices (and zero triangles have 3 boundary vertices).

    Splits any interior chord edge between two boundary vertices at its midpoint (1-to-2 split of its
    two incident triangles), which guarantees Tutte/MVC bijectivity even on convex polygons with flat sides!
    """
    V_list = V.tolist()
    F_cur = F.tolist()

    for _pass in range(2):
        edge_tris: dict[tuple[int, int], list[int]] = {}
        for fi, (a, b, c) in enumerate(F_cur):
            for u, v in ((a, b), (b, c), (c, a)):
                ek = (u, v) if u < v else (v, u)
                edge_tris.setdefault(ek, []).append(fi)

        bnd_edges = {ek for ek, fl in edge_tris.items() if len(fl) == 1}
        bnd_verts = {v for ek in bnd_edges for v in ek}

        # Interior edges whose BOTH endpoints sit on the boundary
        chord_edges = [ek for ek, fl in edge_tris.items() if len(fl) == 2 and ek[0] in bnd_verts and ek[1] in bnd_verts]
        if not chord_edges:
            break

        # Split every triangle touching at least one chord edge cleanly!
        # Simple 100% manifold rule: split each chord edge at its midpoint; for every triangle having
        # 1, 2, or 3 split edges, subdivide consistently along its split edges!
        chord_mid: dict[tuple[int, int], int] = {}
        for u, v in chord_edges:
            mid_p = 0.5 * (np.asarray(V_list[u]) + np.asarray(V_list[v]))
            vid = len(V_list)
            V_list.append(mid_p.tolist())
            chord_mid[(u, v)] = vid

        new_F: list[list[int]] = []
        for a, b, c in F_cur:
            e01 = (a, b) if a < b else (b, a)
            e12 = (b, c) if b < c else (c, b)
            e20 = (c, a) if c < a else (a, c)
            m01 = chord_mid.get(e01, -1)
            m12 = chord_mid.get(e12, -1)
            m20 = chord_mid.get(e20, -1)
            n_sp = int(m01 >= 0) + int(m12 >= 0) + int(m20 >= 0)
            if n_sp == 0:
                new_F.append([a, b, c])
            elif n_sp == 1:
                if m01 >= 0:
                    new_F.append([a, m01, c])
                    new_F.append([m01, b, c])
                elif m12 >= 0:
                    new_F.append([a, b, m12])
                    new_F.append([a, m12, c])
                else:
                    new_F.append([a, b, m20])
                    new_F.append([m20, b, c])
            elif n_sp == 2:
                # Rotate so unsplit edge is (b, c) => m01 >= 0 and m20 >= 0
                if m12 >= 0 and m20 >= 0:
                    a, b, c = c, a, b
                    m01, m12, m20 = m20, m01, m12
                elif m01 >= 0 and m12 >= 0:
                    a, b, c = b, c, a
                    m01, m12, m20 = m12, m20, m01
                new_F.append([a, m01, m20])
                new_F.append([m01, b, c])
                new_F.append([m01, c, m20])
            else:
                new_F.append([a, m01, m20])
                new_F.append([m01, b, m12])
                new_F.append([m20, m12, c])
                new_F.append([m01, m12, m20])
        F_cur = new_F

    return np.asarray(V_list, dtype=np.float64), np.asarray(F_cur, dtype=np.int64)


# ---------------------------------------------------------------------------
# Spoke Cutting (Turn Annulus / Pants Into Topological Disk)
# ---------------------------------------------------------------------------

def find_interior_shortest_path(
    V: np.ndarray,
    F: np.ndarray,
    start_v: int,
    target_set: set[int],
    forbidden_verts: set[int],
) -> list[int] | None:
    """Shortest edge path from `start_v` to any vertex in `target_set` avoiding `forbidden_verts`."""
    n = len(V)
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    seen: set[tuple[int, int]] = set()
    for a, b, c in F:
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            ek = (u, v) if u < v else (v, u)
            if ek not in seen:
                seen.add(ek)
                w = float(np.linalg.norm(V[u] - V[v]))
                adj[u].append((v, w))
                adj[v].append((u, w))

    dist = np.full(n, np.inf, dtype=np.float64)
    parent = np.full(n, -1, dtype=np.int64)
    dist[start_v] = 0.0
    pq: list[tuple[float, int]] = [(0.0, start_v)]
    hit = -1
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        if u != start_v and u in target_set:
            hit = u
            break
        for v, w in adj[u]:
            if v in forbidden_verts and v not in target_set:
                continue
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                parent[v] = u
                heapq.heappush(pq, (nd, v))

    if hit < 0:
        return None
    path = [hit]
    cur = hit
    while cur != start_v:
        cur = int(parent[cur])
        if cur < 0:
            return None
        path.append(cur)
    path.reverse()
    return path


def slit_mesh_along_paths(
    V: np.ndarray,
    F: np.ndarray,
    paths: list[list[int]],
) -> tuple[np.ndarray, np.ndarray, list[list[tuple[int, int]]]]:
    """Slit triangle mesh `(V, F)` open along vertex-disjoint simple boundary-to-boundary paths.

    Each path `[p_0, p_1, ..., p_k]` (with `p_0, p_k` on boundary loops and `p_1..p_{k-1}` interior)
    duplicates every vertex along the path into a LEFT copy (kept as original ID on the left side of
    directed path `p_0 -> p_k`) and a RIGHT copy (new vertex IDs on the right side).

    Returns `(V_new, F_new, cut_pairs_per_path)` where `cut_pairs_per_path[i]` is the list of
    `(left_vid, right_vid)` along path `i` from `p_0` to `p_k`.
    """
    V_list = V.tolist()
    F_cur = F.copy()
    all_pairs: list[list[tuple[int, int]]] = []

    for path in paths:
        if len(path) < 2:
            all_pairs.append([])
            continue
        # Build incident triangle map & directed half-edge -> face map
        he_face: dict[tuple[int, int], int] = {}
        v_faces: dict[int, list[int]] = {}
        for fi, (a, b, c) in enumerate(F_cur):
            ia, ib, ic = int(a), int(b), int(c)
            he_face[(ia, ib)] = fi
            he_face[(ib, ic)] = fi
            he_face[(ic, ia)] = fi
            v_faces.setdefault(ia, []).append(fi)
            v_faces.setdefault(ib, []).append(fi)
            v_faces.setdefault(ic, []).append(fi)

        # Path directed edges (p_i -> p_{i+1}); RIGHT side of directed path is face owning (p_{i+1}, p_i)!
        cut_undir: set[tuple[int, int]] = set()
        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            cut_undir.add((u, v) if u < v else (v, u))

        # Duplicate every vertex on the path -> right_map[orig] = new_vid
        right_map: dict[int, int] = {}
        pairs_this: list[tuple[int, int]] = []
        for pv in path:
            nv = len(V_list)
            V_list.append(list(V_list[pv]))
            right_map[pv] = nv
            pairs_this.append((pv, nv))
        all_pairs.append(pairs_this)

        # For each vertex `pv = path[idx]`, fan around `pv` strictly on the RIGHT side of the path
        # without crossing any `cut_undir` edge!
        def _next_ccw_face(fi: int, center_v: int) -> tuple[int | None, tuple[int, int]]:
            tri = [int(F_cur[fi, 0]), int(F_cur[fi, 1]), int(F_cur[fi, 2])]
            pos = tri.index(center_v)
            v_prev = tri[(pos - 1) % 3]
            ek = (center_v, v_prev) if center_v < v_prev else (v_prev, center_v)
            return he_face.get((center_v, v_prev)), ek

        def _next_cw_face(fi: int, center_v: int) -> tuple[int | None, tuple[int, int]]:
            tri = [int(F_cur[fi, 0]), int(F_cur[fi, 1]), int(F_cur[fi, 2])]
            pos = tri.index(center_v)
            v_next = tri[(pos + 1) % 3]
            ek = (center_v, v_next) if center_v < v_next else (v_next, center_v)
            return he_face.get((v_next, center_v)), ek

        # Collect faces around each path vertex that belong to the RIGHT side of `path`
        for idx, pv in enumerate(path):
            seed_faces: list[int] = []
            if idx < len(path) - 1:
                f_r = he_face.get((path[idx + 1], pv))
                if f_r is not None:
                    seed_faces.append(f_r)
            if idx > 0:
                f_r = he_face.get((pv, path[idx - 1]))
                if f_r is not None:
                    seed_faces.append(f_r)

            right_faces: set[int] = set()
            stack = list(seed_faces)
            while stack:
                fi = stack.pop()
                if fi in right_faces:
                    continue
                right_faces.add(fi)
                for fn, ek in (_next_ccw_face(fi, pv), _next_cw_face(fi, pv)):
                    if fn is not None and fn not in right_faces and ek not in cut_undir:
                        stack.append(fn)

            nv = right_map[pv]
            for fi in right_faces:
                for slot in range(3):
                    if int(F_cur[fi, slot]) == pv:
                        F_cur[fi, slot] = nv

    return np.asarray(V_list, dtype=np.float64), F_cur, all_pairs


# ---------------------------------------------------------------------------
# Bijective 2D Map: Mean-Value Coordinates + Vectorized SLIM (Flip-Prevented)
# ---------------------------------------------------------------------------

def _signed_tri_areas_2d(U: np.ndarray, F: np.ndarray) -> np.ndarray:
    p0 = U[F[:, 0]]
    p1 = U[F[:, 1]]
    p2 = U[F[:, 2]]
    return 0.5 * ((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0]))


def _solve_mvc_or_tutte(
    V: np.ndarray,
    F: np.ndarray,
    bnd_loop: list[int],
    bnd_uv: np.ndarray,
    use_tutte: bool = False,
) -> np.ndarray:
    """Solve fixed-boundary Floater Mean-Value Coordinates (or uniform Tutte) linear system."""
    n = len(V)
    bnd_set = set(bnd_loop)
    U = np.zeros((n, 2), dtype=np.float64)
    for vid, uv in zip(bnd_loop, bnd_uv):
        U[vid] = uv

    free = np.array([i for i in range(n) if i not in bnd_set], dtype=np.int64)
    if len(free) == 0:
        return U

    # Accumulate positive weights W[i, j] for every directed interior->neighbor edge
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []

    if use_tutte:
        seen_e: set[tuple[int, int]] = set()
        for a, b, c in F:
            for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
                ek = (u, v) if u < v else (v, u)
                if ek not in seen_e:
                    seen_e.add(ek)
                    if u not in bnd_set:
                        rows.append(u); cols.append(v); vals.append(1.0)
                    if v not in bnd_set:
                        rows.append(v); cols.append(u); vals.append(1.0)
    else:
        # Vectorized Mean-Value Coordinates weights: tan(angle/2) / ||x_j - x_i||
        p0 = V[F[:, 0]]
        p1 = V[F[:, 1]]
        p2 = V[F[:, 2]]
        e01 = p1 - p0; l01 = np.maximum(np.linalg.norm(e01, axis=1), 1e-12)
        e12 = p2 - p1; l12 = np.maximum(np.linalg.norm(e12, axis=1), 1e-12)
        e20 = p0 - p2; l20 = np.maximum(np.linalg.norm(e20, axis=1), 1e-12)

        def _half_tan(u_vec: np.ndarray, v_vec: np.ndarray, lu: np.ndarray, lv: np.ndarray) -> np.ndarray:
            cos_a = np.clip(np.einsum("ij,ij->i", u_vec, v_vec) / (lu * lv), -0.999999, 0.999999)
            ang = np.arccos(cos_a)
            return np.clip(np.tan(0.5 * ang), 1e-4, 1e3)

        t0 = _half_tan(e01, -e20, l01, l20)
        t1 = _half_tan(e12, -e01, l12, l01)
        t2 = _half_tan(e20, -e12, l20, l12)

        i0, i1, i2 = F[:, 0], F[:, 1], F[:, 2]
        w_tri = [
            (i0, i1, t0 / l01), (i0, i2, t0 / l20),
            (i1, i2, t1 / l12), (i1, i0, t1 / l01),
            (i2, i0, t2 / l20), (i2, i1, t2 / l12),
        ]
        r_all = np.concatenate([x[0] for x in w_tri])
        c_all = np.concatenate([x[1] for x in w_tri])
        v_all = np.concatenate([x[2] for x in w_tri])
        is_free = np.ones(n, dtype=bool)
        is_free[list(bnd_set)] = False
        keep = is_free[r_all]
        rows = r_all[keep].tolist()
        cols = c_all[keep].tolist()
        vals = v_all[keep].tolist()

    W = sp.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)
    row_sum = np.asarray(W.sum(axis=1)).ravel()
    row_sum_safe = np.where(row_sum > 1e-18, row_sum, 1.0)
    W_norm = sp.diags(1.0 / row_sum_safe) @ W
    A = (sp.eye(n, format="csr") - W_norm).tocsc()

    A_ff = A[free, :][:, free].tocsc()
    A_fb = A[free, :][:, bnd_loop]
    rhs = -(A_fb @ bnd_uv)
    sol = spla.spsolve(A_ff, rhs)
    if sol.ndim == 1:
        sol = sol.reshape(-1, 2)
    U[free] = sol
    return U


def _svd2x2_signed_batch(J: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form vectorized signed 2x2 SVD for (M, 2, 2) positive-det Jacobians J = U diag(s1, s2) V^T.

    Returns (s1, s2, R, V00, V01, V10, V11) -> actually returns (s1, s2, R, V_mat) where R = U V^T.
    """
    a = J[:, 0, 0]
    b = J[:, 0, 1]
    c = J[:, 1, 0]
    d = J[:, 1, 1]
    E = 0.5 * (a + d)
    F = 0.5 * (a - d)
    G = 0.5 * (c + b)
    H = 0.5 * (c - b)

    Q = np.hypot(E, H)
    R_val = np.hypot(F, G)
    s1 = np.maximum(Q + R_val, 1e-8)
    s2 = np.maximum(Q - R_val, 1e-8)

    a1 = np.arctan2(G, F)
    a2 = np.arctan2(H, E)
    theta = 0.5 * (a1 - a2)  # right singular angle V = R(theta)
    ct, st = np.cos(theta), np.sin(theta)
    # R_rot = U V^T = R(psi - theta) = R(a2)
    inv_Q = np.where(Q > 1e-12, 1.0 / Q, 0.0)
    ca2 = np.where(Q > 1e-12, E * inv_Q, 1.0)
    sa2 = np.where(Q > 1e-12, H * inv_Q, 0.0)
    return s1, s2, ca2, sa2, ct, st


def map_disk_to_convex_domain(
    V_disk: np.ndarray,
    F_disk: np.ndarray,
    bnd_loop: list[int],
    bnd_uv: np.ndarray,
    *,
    periodic_pairs: list[tuple[int, int]] | None = None,
    periodic_W: float = 0.0,
    n_slim_iters: int = 10,
) -> dict[str, Any]:
    """Compute a flip-free, low-distortion 2D parameterization of disk `(V_disk, F_disk)` onto `bnd_uv`.

    1. Initializes with Floater Mean-Value Coordinates (falls back to Tutte if any flip).
    2. Refines interior vertices via vectorized Symmetric-Dirichlet SLIM local-global iterations with
       exact max-step flip-prevention line search.
    3. If `periodic_pairs` & `periodic_W > 0` are supplied (cut-open closed annulus), couples
       `(v_left, v_right)` periodically (`U[v_right] = U[v_left] + (periodic_W, 0)`) during SLIM
       so the spoke cut becomes completely seamless!
    """
    n = len(V_disk)
    m = len(F_disk)
    bnd_uv = np.asarray(bnd_uv, dtype=np.float64)

    # Ensure CCW boundary polygon orientation (positive 2D area)
    poly_area2 = float(np.sum(bnd_uv[:, 0] * np.roll(bnd_uv[:, 1], -1) - np.roll(bnd_uv[:, 0], -1) * bnd_uv[:, 1]))
    flipped_domain = False
    if poly_area2 < 0.0:
        bnd_uv_work = bnd_uv.copy()
        bnd_uv_work[:, 1] *= -1.0
        flipped_domain = True
    else:
        bnd_uv_work = bnd_uv

    U = _solve_mvc_or_tutte(V_disk, F_disk, bnd_loop, bnd_uv_work, use_tutte=False)
    areas2d = _signed_tri_areas_2d(U, F_disk)
    n_flips = int(np.sum(areas2d <= 0.0))
    method = "mvc"
    if n_flips > 0:
        U_t = _solve_mvc_or_tutte(V_disk, F_disk, bnd_loop, bnd_uv_work, use_tutte=True)
        a_t = _signed_tri_areas_2d(U_t, F_disk)
        if int(np.sum(a_t <= 0.0)) <= n_flips:
            U = U_t
            areas2d = a_t
            n_flips = int(np.sum(areas2d <= 0.0))
            method = "tutte"

    # Precompute isometric 2D reference triangle frames (normalized to match 2D domain area!)
    p0 = V_disk[F_disk[:, 0]]
    p1 = V_disk[F_disk[:, 1]]
    p2 = V_disk[F_disk[:, 2]]
    e1 = p1 - p0
    e2 = p2 - p0
    l1 = np.maximum(np.linalg.norm(e1, axis=1), 1e-12)
    x_hat = e1 / l1[:, None]
    x2 = np.einsum("ij,ij->i", e2, x_hat)
    perp = e2 - x2[:, None] * x_hat
    y2 = np.maximum(np.linalg.norm(perp, axis=1), 1e-12)
    area3d = 0.5 * l1 * y2
    tot_a3 = max(float(area3d.sum()), 1e-12)
    tot_a2 = max(0.5 * abs(poly_area2), 1e-12)
    iso_scale = math.sqrt(tot_a2 / tot_a3)

    l1_s = l1 * iso_scale
    x2_s = x2 * iso_scale
    y2_s = y2 * iso_scale
    area_w = (area3d / tot_a3).astype(np.float64)  # normalized weights summing to 1

    # Per-triangle gradient rows gx, gy (M, 3)
    inv_l1 = 1.0 / l1_s
    inv_y2 = 1.0 / y2_s
    r_x = x2_s * inv_l1
    gx = np.column_stack([-inv_l1, inv_l1, np.zeros(m)])
    gy = np.column_stack([(r_x - 1.0) * inv_y2, -r_x * inv_y2, inv_y2])

    def _compute_J(U_arr: np.ndarray) -> np.ndarray:
        ux = U_arr[F_disk, 0]  # (M, 3)
        uy = U_arr[F_disk, 1]
        J = np.empty((m, 2, 2), dtype=np.float64)
        J[:, 0, 0] = np.einsum("ij,ij->i", gx, ux)
        J[:, 0, 1] = np.einsum("ij,ij->i", gy, ux)
        J[:, 1, 0] = np.einsum("ij,ij->i", gx, uy)
        J[:, 1, 1] = np.einsum("ij,ij->i", gy, uy)
        return J

    def _sd_energy(J: np.ndarray) -> tuple[float, float]:
        det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
        min_det = float(det.min()) if len(det) else 1.0
        if min_det <= 0.0:
            return float("inf"), min_det
        frob2 = J[:, 0, 0] ** 2 + J[:, 0, 1] ** 2 + J[:, 1, 0] ** 2 + J[:, 1, 1] ** 2
        e_tri = frob2 * (1.0 + 1.0 / np.maximum(det * det, 1e-24))
        return float(np.sum(area_w * e_tri)), min_det

    J0 = _compute_J(U)
    sd_init, min_det0 = _sd_energy(J0)
    sd_cur = sd_init

    # Build variable reduction map for SLIM:
    #   - Fixed boundary vertices stay fixed.
    #   - If periodic_pairs provided (cut-open closed annulus), interior spoke pairs `(vl, vr)` become
    #     FREE coupled variables: `U[vr] = U[vl] + (periodic_W, 0)`.
    bnd_set = set(bnd_loop)
    per_right_to_left: dict[int, int] = {}
    per_left_set: set[int] = set()
    if periodic_pairs and periodic_W > 0.0:
        for vl, vr in periodic_pairs:
            if vl != vr and vl in bnd_set and vr in bnd_set:
                per_right_to_left[vr] = vl
                per_left_set.add(vl)

    fixed_mask = np.zeros(n, dtype=bool)
    for v in bnd_loop:
        if v not in per_left_set and v not in per_right_to_left:
            fixed_mask[v] = True

    # Map every original vertex i -> reduced DOF index `dof[i]` (-1 if fixed) + constant x-offset `off_x[i]`
    dof_of = np.full(n, -1, dtype=np.int64)
    off_x = np.zeros(n, dtype=np.float64)
    n_dof = 0
    for i in range(n):
        if fixed_mask[i] or i in per_right_to_left:
            continue
        dof_of[i] = n_dof
        n_dof += 1
    for vr, vl in per_right_to_left.items():
        dof_of[vr] = dof_of[vl]
        off_x[vr] = float(periodic_W)

    if n_flips == 0 and n_dof > 0 and n_slim_iters > 0 and math.isfinite(sd_init):
        method = f"{method}+slim"
        # Precompute triangle vertex indices and their DOF indices
        f_dof = dof_of[F_disk]  # (M, 3)
        f_offx = off_x[F_disk]  # (M, 3)
        J_cur = J0

        # Precompute fixed coordinates array (0 for free DOFs, exact U for fixed, off_x for periodic right)
        c_x = np.where(fixed_mask, U[:, 0], off_x)
        c_y = np.where(fixed_mask, U[:, 1], 0.0)

        for _it in range(n_slim_iters):
            s1, s2, ca2, sa2, ct, st = _svd2x2_signed_batch(J_cur)
            # SLIM weights w_k^2 = 1 + s_k^-1 + s_k^-2 + s_k^-3 (clamped for conditioning)
            w1_sq = np.clip(1.0 + 1.0 / s1 + 1.0 / (s1 ** 2) + 1.0 / (s1 ** 3), 1.0, 1e4)
            w2_sq = np.clip(1.0 + 1.0 / s2 + 1.0 / (s2 ** 2) + 1.0 / (s2 ** 3), 1.0, 1e4)
            # W^2 = V diag(w1_sq, w2_sq) V^T (symmetric 2x2 per triangle)
            W00 = w1_sq * ct * ct + w2_sq * st * st
            W01 = (w1_sq - w2_sq) * ct * st
            W11 = w1_sq * st * st + w2_sq * ct * ct

            # Weighted element stiffness M_t = area_w * G_t^T W^2 G_t (M, 3, 3)
            # First compute H = W^2 G_t: Hx = W00*gx + W01*gy, Hy = W01*gx + W11*gy
            Hx = W00[:, None] * gx + W01[:, None] * gy
            Hy = W01[:, None] * gx + W11[:, None] * gy
            aw = area_w[:, None, None]
            M_elem = aw * (
                gx[:, :, None] * Hx[:, None, :]
                + gy[:, :, None] * Hy[:, None, :]
            )  # (M, 3, 3)

            # Target R_t = [[ca2, -sa2], [sa2, ca2]]
            # RHS_x_t = area_w * (Hx * ca2 + Hy * (-sa2)) ->Wait: check!
            # We minimize sum_t area_w * || (G_t u_x - R_x)^T W ||^2
            # d/du_x = 2 * area_w * (G_t^T W^2 G_t u_x - G_t^T W^2 R_x)
            # Notice G_t^T W^2 = [Hx, Hy]^T, so G_t^T W^2 [rx0, rx1]^T = Hx * rx0 + Hy * rx1!
            rhs_elem_x = area_w[:, None] * (Hx * ca2[:, None] - Hy * sa2[:, None])
            rhs_elem_y = area_w[:, None] * (Hx * sa2[:, None] + Hy * ca2[:, None])

            # Subtract constant contribution M_elem @ c_local from rhs_elem
            cx_loc = c_x[F_disk]
            cy_loc = c_y[F_disk]
            rhs_elem_x = rhs_elem_x - np.einsum("mij,mj->mi", M_elem, cx_loc)
            rhs_elem_y = rhs_elem_y - np.einsum("mij,mj->mi", M_elem, cy_loc)

            # Assemble sparse (n_dof, n_dof) matrix and (n_dof, 2) RHS
            ri = np.repeat(f_dof, 3, axis=1).ravel()
            cj = np.tile(f_dof, (1, 3)).ravel()
            vv = M_elem.ravel()
            valid = (ri >= 0) & (cj >= 0)
            A_sys = sp.csc_matrix((vv[valid], (ri[valid], cj[valid])), shape=(n_dof, n_dof))
            # Tiny diagonal regularization for numerical robustness
            A_sys = A_sys + sp.eye(n_dof, format="csc") * 1e-10

            bx = np.zeros(n_dof, dtype=np.float64)
            by = np.zeros(n_dof, dtype=np.float64)
            fd_flat = f_dof.ravel()
            vm = fd_flat >= 0
            np.add.at(bx, fd_flat[vm], rhs_elem_x.ravel()[vm])
            np.add.at(by, fd_flat[vm], rhs_elem_y.ravel()[vm])

            try:
                sol_xy = spla.spsolve(A_sys, np.column_stack([bx, by]))
            except Exception:
                break
            if not np.all(np.isfinite(sol_xy)):
                break

            U_cand = U.copy()
            free_v = dof_of >= 0
            U_cand[free_v, 0] = sol_xy[dof_of[free_v], 0] + off_x[free_v]
            U_cand[free_v, 1] = sol_xy[dof_of[free_v], 1]

            dU = U_cand - U
            if float(np.max(np.abs(dU))) < 1e-9:
                break

            # Exact flip-free max step alpha_max: solve det(J + alpha * dJ) = 0 across all triangles!
            dJ = _compute_J(dU)
            c0 = J_cur[:, 0, 0] * J_cur[:, 1, 1] - J_cur[:, 0, 1] * J_cur[:, 1, 0]
            c1 = (
                J_cur[:, 0, 0] * dJ[:, 1, 1]
                + dJ[:, 0, 0] * J_cur[:, 1, 1]
                - J_cur[:, 0, 1] * dJ[:, 1, 0]
                - dJ[:, 0, 1] * J_cur[:, 1, 0]
            )
            c2 = dJ[:, 0, 0] * dJ[:, 1, 1] - dJ[:, 0, 1] * dJ[:, 1, 0]

            alpha_max = 1.0
            # Linear case (|c2| tiny): c0 + c1*t = 0 => t = -c0/c1
            lin_mask = (np.abs(c2) < 1e-14) & (c1 < -1e-14)
            if np.any(lin_mask):
                t_lin = -c0[lin_mask] / c1[lin_mask]
                pos = t_lin[t_lin > 0.0]
                if len(pos):
                    alpha_max = min(alpha_max, float(pos.min()))
            # Quadratic case
            quad_mask = np.abs(c2) >= 1e-14
            if np.any(quad_mask):
                disc = c1[quad_mask] ** 2 - 4.0 * c2[quad_mask] * c0[quad_mask]
                has_r = disc >= 0.0
                if np.any(has_r):
                    sq = np.sqrt(np.maximum(disc[has_r], 0.0))
                    c1h = c1[quad_mask][has_r]
                    c2h = c2[quad_mask][has_r]
                    r1 = (-c1h - sq) / (2.0 * c2h)
                    r2 = (-c1h + sq) / (2.0 * c2h)
                    for rr in (r1, r2):
                        pos = rr[rr > 0.0]
                        if len(pos):
                            alpha_max = min(alpha_max, float(pos.min()))

            alpha = min(1.0, 0.85 * alpha_max)
            improved = False
            for _ls in range(14):
                U_try = U + alpha * dU
                J_try = J_cur + alpha * dJ
                sd_try, min_d_try = _sd_energy(J_try)
                if min_d_try > 0.0 and sd_try < sd_cur - 1e-9:
                    U = U_try
                    J_cur = J_try
                    sd_cur = sd_try
                    improved = True
                    break
                alpha *= 0.5
            if not improved:
                break

    if flipped_domain:
        U[:, 1] *= -1.0

    areas_final = _signed_tri_areas_2d(U, F_disk)
    if flipped_domain:
        areas_final = -areas_final
    n_flips_final = int(np.sum(areas_final <= 0.0))

    return {
        "uv": U,
        "n_flips": n_flips_final,
        "sd_init": round(float(sd_init), 5) if math.isfinite(sd_init) else float("inf"),
        "sd_final": round(float(sd_cur), 5) if math.isfinite(sd_cur) else float("inf"),
        "method": method,
    }


# ---------------------------------------------------------------------------
# Fast Exact 2D Barycentric Pullback to 3D Surface
# ---------------------------------------------------------------------------

def pullback_uv_to_3d(
    V_disk: np.ndarray,
    F_disk: np.ndarray,
    uv_disk: np.ndarray,
    query_uv: np.ndarray,
    *,
    periodic_W: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Pull 2D query points `(Q, 2)` back to exact 3D points on `(V_disk, F_disk)` via 2D barycentric lookup."""
    query = np.asarray(query_uv, dtype=np.float64)
    Q = len(query)
    if Q == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=bool)

    if periodic_W > 0.0:
        # Wrap query u into [0, W) and replicate triangles shifted by -W, 0, +W to cover periodic seam cleanly
        q_work = query.copy()
        q_work[:, 0] = np.mod(q_work[:, 0], periodic_W)
        uv_list = [uv_disk]
        f_orig_list = [np.arange(len(F_disk), dtype=np.int64)]
        uv_min_x = uv_disk[F_disk, 0].min(axis=1)
        uv_max_x = uv_disk[F_disk, 0].max(axis=1)
        # Triangles extending below 0 or above W, or near boundaries
        near_l = np.where(uv_min_x < 0.35 * periodic_W)[0]
        near_r = np.where(uv_max_x > 0.65 * periodic_W)[0]
        tri_uv = [uv_disk[F_disk]]
        tri_fid = [np.arange(len(F_disk), dtype=np.int64)]
        if len(near_l):
            t_shift = uv_disk[F_disk[near_l]].copy()
            t_shift[:, :, 0] += periodic_W
            tri_uv.append(t_shift)
            tri_fid.append(near_l)
        if len(near_r):
            t_shift = uv_disk[F_disk[near_r]].copy()
            t_shift[:, :, 0] -= periodic_W
            tri_uv.append(t_shift)
            tri_fid.append(near_r)
        T_uv = np.concatenate(tri_uv, axis=0)   # (M_ext, 3, 2)
        T_fid = np.concatenate(tri_fid, axis=0) # (M_ext,)
    else:
        q_work = query
        T_uv = uv_disk[F_disk]
        T_fid = np.arange(len(F_disk), dtype=np.int64)

    M_ext = len(T_uv)
    p0 = T_uv[:, 0, :]
    p1 = T_uv[:, 1, :]
    p2 = T_uv[:, 2, :]
    cents = (p0 + p1 + p2) / 3.0
    v0 = p1 - p0
    v1 = p2 - p0
    denom = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
    safe_den = np.where(np.abs(denom) > 1e-18, denom, 1.0)
    bmin = T_uv.min(axis=1)
    bmax = T_uv.max(axis=1)

    tree = cKDTree(cents)
    k_q = min(20, M_ext)
    _, nn = tree.query(q_work, k=k_q)
    if k_q == 1:
        nn = nn[:, None]

    pts3 = np.zeros((Q, 3), dtype=np.float64)
    hits = np.zeros(Q, dtype=bool)

    # Vectorized barycentric test on k_q nearest triangle centroids
    c_p0 = p0[nn]          # (Q, K, 2)
    c_v0 = v0[nn]
    c_v1 = v1[nn]
    c_den = safe_den[nn]   # (Q, K)
    dv = q_work[:, None, :] - c_p0
    l1 = (dv[:, :, 0] * c_v1[:, :, 1] - dv[:, :, 1] * c_v1[:, :, 0]) / c_den
    l2 = (c_v0[:, :, 0] * dv[:, :, 1] - c_v0[:, :, 1] * dv[:, :, 0]) / c_den
    l0 = 1.0 - l1 - l2
    min_b = np.minimum(np.minimum(l0, l1), l2)
    valid = (min_b >= -1e-6) & (np.abs(denom[nn]) > 1e-18)

    for qi in range(Q):
        hit_k = np.where(valid[qi])[0]
        if len(hit_k) > 0:
            # Pick best (largest min_bary) among hits
            bk = hit_k[int(np.argmax(min_b[qi, hit_k]))]
            t_ext = int(nn[qi, bk])
            fi = int(T_fid[t_ext])
            w0, w1, w2 = max(0.0, float(l0[qi, bk])), max(0.0, float(l1[qi, bk])), max(0.0, float(l2[qi, bk]))
            ws = max(w0 + w1 + w2, 1e-12)
            pts3[qi] = (w0 * V_disk[F_disk[fi, 0]] + w1 * V_disk[F_disk[fi, 1]] + w2 * V_disk[F_disk[fi, 2]]) / ws
            hits[qi] = True
            continue

        # Fallback: exact bbox scan across all triangles (handles long thin triangles!)
        qx, qy = float(q_work[qi, 0]), float(q_work[qi, 1])
        cand = np.where(
            (bmin[:, 0] - 1e-5 <= qx) & (qx <= bmax[:, 0] + 1e-5)
            & (bmin[:, 1] - 1e-5 <= qy) & (qy <= bmax[:, 1] + 1e-5)
            & (np.abs(denom) > 1e-18)
        )[0]
        best_fi = -1
        best_mb = -1e9
        best_w = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
        if len(cand) > 0:
            dv_c = q_work[qi][None, :] - p0[cand]
            l1_c = (dv_c[:, 0] * v1[cand, 1] - dv_c[:, 1] * v1[cand, 0]) / safe_den[cand]
            l2_c = (v0[cand, 0] * dv_c[:, 1] - v0[cand, 1] * dv_c[:, 0]) / safe_den[cand]
            l0_c = 1.0 - l1_c - l2_c
            mb_c = np.minimum(np.minimum(l0_c, l1_c), l2_c)
            j_best = int(np.argmax(mb_c))
            best_mb = float(mb_c[j_best])
            best_fi = int(T_fid[int(cand[j_best])])
            best_w = (float(l0_c[j_best]), float(l1_c[j_best]), float(l2_c[j_best]))
        else:
            # Nearest centroid fallback with clamped barycentrics
            bk = int(np.argmax(min_b[qi]))
            best_fi = int(T_fid[int(nn[qi, bk])])
            best_mb = float(min_b[qi, bk])
            best_w = (float(l0[qi, bk]), float(l1[qi, bk]), float(l2[qi, bk]))

        w0, w1, w2 = max(0.0, best_w[0]), max(0.0, best_w[1]), max(0.0, best_w[2])
        ws = max(w0 + w1 + w2, 1e-12)
        pts3[qi] = (w0 * V_disk[F_disk[best_fi, 0]] + w1 * V_disk[F_disk[best_fi, 1]] + w2 * V_disk[F_disk[best_fi, 2]]) / ws
        hits[qi] = bool(best_mb >= -2e-3)

    return pts3, hits


# ---------------------------------------------------------------------------
# Harmonic / Conformal Quad Pattern Placement in 2D Domain
# ---------------------------------------------------------------------------

def map_quad_pattern_in_domain(
    n_verts: int,
    quads: list[list[int]],
    fixed_vids: list[int],
    fixed_uv: np.ndarray,
    *,
    periodic_pairs: list[tuple[int, int]] | None = None,
    periodic_W: float = 0.0,
) -> np.ndarray:
    """Place a quad pattern's interior vertices inside a convex 2D domain via discrete quad Laplacian.

    Matches `fixed_uv` on `fixed_vids` exactly; if `periodic_pairs` & `periodic_W > 0` are passed,
    couples `(v_left, v_right)` periodically across the annulus cut seam.
    """
    U = np.zeros((n_verts, 2), dtype=np.float64)
    fixed_uv = np.asarray(fixed_uv, dtype=np.float64)
    fixed_set = set(fixed_vids)
    for vid, uv in zip(fixed_vids, fixed_uv):
        U[vid] = uv

    per_r2l: dict[int, int] = {}
    per_l: set[int] = set()
    if periodic_pairs and periodic_W > 0.0:
        for vl, vr in periodic_pairs:
            if vl != vr:
                per_r2l[vr] = vl
                per_l.add(vl)

    fixed_strict = fixed_set - per_l - set(per_r2l.keys())
    dof_of = np.full(n_verts, -1, dtype=np.int64)
    off_x = np.zeros(n_verts, dtype=np.float64)
    n_dof = 0
    for i in range(n_verts):
        if i in fixed_strict or i in per_r2l:
            continue
        dof_of[i] = n_dof
        n_dof += 1
    for vr, vl in per_r2l.items():
        dof_of[vr] = dof_of[vl]
        off_x[vr] = float(periodic_W)

    if n_dof == 0:
        return U

    # Assemble symmetric edge Laplacian (each unique undirected quad edge weight = 1.0)
    edges: set[tuple[int, int]] = set()
    for q in quads:
        m_q = len(q)
        for k in range(m_q):
            a, b = int(q[k]), int(q[(k + 1) % m_q])
            if a != b:
                edges.add((a, b) if a < b else (b, a))

    c_x = np.where([i in fixed_strict for i in range(n_verts)], U[:, 0], off_x)
    c_y = np.where([i in fixed_strict for i in range(n_verts)], U[:, 1], 0.0)

    rows, cols, vals = [], [], []
    bx = np.zeros(n_dof, dtype=np.float64)
    by = np.zeros(n_dof, dtype=np.float64)
    for a, b in edges:
        da, db = int(dof_of[a]), int(dof_of[b])
        dx_c = c_x[a] - c_x[b]
        dy_c = c_y[a] - c_y[b]
        # Energy term: 0.5 * ((u_a + c_a) - (u_b + c_b))^2
        if da >= 0:
            rows.append(da); cols.append(da); vals.append(1.0)
            bx[da] -= dx_c
            by[da] -= dy_c
        if db >= 0:
            rows.append(db); cols.append(db); vals.append(1.0)
            bx[db] += dx_c
            by[db] += dy_c
        if da >= 0 and db >= 0:
            rows.append(da); cols.append(db); vals.append(-1.0)
            rows.append(db); cols.append(da); vals.append(-1.0)

    A = sp.csc_matrix((vals, (rows, cols)), shape=(n_dof, n_dof)) + sp.eye(n_dof, format="csc") * 1e-11
    sol = spla.spsolve(A, np.column_stack([bx, by]))
    if sol.ndim == 1:
        sol = sol.reshape(-1, 2)
    for i in range(n_verts):
        di = int(dof_of[i])
        if di >= 0:
            U[i, 0] = sol[di, 0] + off_x[i]
            U[i, 1] = sol[di, 1]

    # 2D planar untangled conformal + Shape-Up polish on free interior vertices
    # (actively unfolds any inverted 2D quad inside the convex domain BEFORE pullback to 3D!)
    if not periodic_pairs and len(quads) > 0:
        q_arr = np.asarray([q for q in quads if len(q) == 4], dtype=np.int64)
        free_int = np.array([i for i in range(n_verts) if i not in fixed_strict], dtype=np.int64)
        if len(q_arr) > 0 and len(free_int) > 0:
            wx = np.array([-0.5, +0.5, +0.5, -0.5], dtype=np.float64)
            wy = np.array([-0.5, -0.5, +0.5, +0.5], dtype=np.float64)
            q_flat = q_arr.ravel()
            deg_q = np.zeros(n_verts, dtype=np.float64)
            np.add.at(deg_q, q_flat, 1.0)
            deg_q = np.maximum(deg_q, 1.0)
            # Determine dominant 2D winding sign of quads (from fixed boundary area)
            p0 = U[q_arr[:, 0]]; p1 = U[q_arr[:, 1]]; p2 = U[q_arr[:, 2]]; p3 = U[q_arr[:, 3]]
            area_s = 0.5 * ((p2[:, 0] - p0[:, 0]) * (p3[:, 1] - p1[:, 1]) - (p2[:, 1] - p0[:, 1]) * (p3[:, 0] - p1[:, 0]))
            sgn = 1.0 if float(np.sum(area_s)) >= 0.0 else -1.0
            wy_s = wy * sgn

            # Also build 2D boundary polygon bbox/centroid for clamping safety
            bnd_pts_2d = U[list(fixed_strict)]
            # Run 20 iterations of positive-scale rotated-square Shape-Up (clamping scale >= 0.25*mean_scale
            # actively unfolds inverted/degenerate 2D quads!)
            mean_h2 = math.sqrt(max(float(np.abs(area_s).mean()), 1e-8))
            for it2 in range(20):
                pts = U[q_arr]  # (M, 4, 2)
                c = pts.mean(axis=1)
                rel = pts - c[:, None, :]
                x, y = rel[:, :, 0], rel[:, :, 1]
                ar = 0.5 * np.sum(x * wx[None, :] + y * wy_s[None, :], axis=1)
                ai = 0.5 * np.sum(y * wx[None, :] - x * wy_s[None, :], axis=1)
                sc = np.hypot(ar, ai)
                # Keep scale strictly positive so degenerate/inverted quads open up cleanly!
                ux = np.where(sc > 1e-8, ar / np.maximum(sc, 1e-12), 1.0)
                uy = np.where(sc > 1e-8, ai / np.maximum(sc, 1e-12), 0.0)
                sc_pos = np.maximum(sc, 0.25 * mean_h2)
                ar_u = ux * sc_pos
                ai_u = uy * sc_pos
                tx = ar_u[:, None] * wx[None, :] - ai_u[:, None] * wy_s[None, :]
                ty = ar_u[:, None] * wy_s[None, :] + ai_u[:, None] * wx[None, :]
                targ_q = c[:, None, :] + np.stack([tx, ty], axis=2)
                acc = np.zeros((n_verts, 2), dtype=np.float64)
                tf = targ_q.reshape(-1, 2)
                np.add.at(acc[:, 0], q_flat, tf[:, 0])
                np.add.at(acc[:, 1], q_flat, tf[:, 1])
                U_new = acc / deg_q[:, None]
                step_w = 0.55 if it2 < 12 else 0.35
                U[free_int] = (1.0 - step_w) * U[free_int] + step_w * U_new[free_int]
    return U


def project_points_to_polyline_param(
    query_pts: np.ndarray,
    poly_pts: np.ndarray,
    closed: bool = False,
) -> np.ndarray:
    """Continuous normalized arc-length parameter t in [0, 1) (or [0, 1]) of each query point on `poly_pts`."""
    q = np.atleast_2d(np.asarray(query_pts, dtype=np.float64))
    p = np.asarray(poly_pts, dtype=np.float64)
    n = len(p)
    if n < 2:
        return np.zeros(len(q), dtype=np.float64)
    if closed:
        p0 = p
        p1 = np.roll(p, -1, axis=0)
    else:
        p0 = p[:-1]
        p1 = p[1:]
    seg = p1 - p0
    seg_len2 = np.einsum("ij,ij->i", seg, seg)
    seg_len = np.sqrt(np.maximum(seg_len2, 1e-24))
    tot = float(seg_len.sum())
    if tot < 1e-12:
        return np.zeros(len(q), dtype=np.float64)
    cum = np.concatenate([[0.0], np.cumsum(seg_len[:-1])])

    # Vectorized point-to-segment projection: (Q, S, 3)
    diff = q[:, None, :] - p0[None, :, :]
    t_loc = np.clip(
        np.einsum("qsd,sd->qs", diff, seg) / np.maximum(seg_len2[None, :], 1e-24),
        0.0, 1.0,
    )
    proj = p0[None, :, :] + t_loc[:, :, None] * seg[None, :, :]
    d2 = np.sum((q[:, None, :] - proj) ** 2, axis=2)
    best_s = np.argmin(d2, axis=1)
    best_t = t_loc[np.arange(len(q)), best_s]
    s_arc = (cum[best_s] + best_t * seg_len[best_s]) / tot
    return np.mod(s_arc, 1.0) if closed else np.clip(s_arc, 0.0, 1.0)


# ---------------------------------------------------------------------------
# High-Level Patch Parameterizers (Annulus Cut, Cap, Half-Annulus, Pants)
# ---------------------------------------------------------------------------

def _arc_length_params(pts: np.ndarray, closed: bool = False) -> tuple[np.ndarray, float]:
    """Return cumulative normalized arc-length parameter t in [0, 1] and total length."""
    if len(pts) < 2:
        return np.zeros(len(pts), dtype=np.float64), 0.0
    if closed:
        segs = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
        tot = float(segs.sum())
        if tot < 1e-12:
            return np.linspace(0.0, 1.0, len(pts), endpoint=False), 0.0
        cum = np.concatenate([[0.0], np.cumsum(segs[:-1])])
        return cum / tot, tot
    segs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    tot = float(segs.sum())
    if tot < 1e-12:
        return np.linspace(0.0, 1.0, len(pts)), 0.0
    cum = np.concatenate([[0.0], np.cumsum(segs)])
    return cum / tot, tot


def _oriented_chain_between(loop: list[int], v_start: int, v_end: int) -> list[int]:
    """Extract sub-chain along cyclic `loop` starting at `v_start` and ending at `v_end` (inclusive)."""
    n = len(loop)
    i0 = loop.index(v_start)
    i1 = loop.index(v_end)
    if i0 <= i1:
        return loop[i0 : i1 + 1]
    return loop[i0:] + loop[: i1 + 1]


def _rectangle_boundary_uv(
    chains: list[list[int]],
    V: np.ndarray,
    W: float,
    H: float,
) -> tuple[list[int], np.ndarray]:
    """Map 4 CCW boundary chains (bottom, right, top, left) onto rectangle [0, W] x [0, H] by arc length.

    Each chain `chains[k]` runs from corner k to corner (k+1)%4 (inclusive).
    """
    corners = [
        (np.array([0.0, 0.0]), np.array([W, 0.0])),
        (np.array([W, 0.0]), np.array([W, H])),
        (np.array([W, H]), np.array([0.0, H])),
        (np.array([0.0, H]), np.array([0.0, 0.0])),
    ]
    bnd_ids: list[int] = []
    bnd_uv: list[np.ndarray] = []
    for k in range(4):
        ch = chains[k]
        p_a, p_b = corners[k]
        ts, _ = _arc_length_params(V[ch], closed=False)
        for i in range(len(ch) - 1):  # exclude last vertex (it's corner k+1, added at start of next chain)
            bnd_ids.append(ch[i])
            bnd_uv.append((1.0 - ts[i]) * p_a + ts[i] * p_b)
    return bnd_ids, np.asarray(bnd_uv, dtype=np.float64)


def cut_annulus_along_spoke(
    V_ann: np.ndarray,
    F_ann: np.ndarray,
    top_loop: list[int],
    bot_loop: list[int],
    start_top_v: int | None = None,
    n_slim_iters: int = 10,
) -> dict[str, Any]:
    """Cut a triangulated topological annulus along 1 shortest geodesic spoke and map to [0, W] x [0, H]
    with seamless periodic SLIM!

    Convention:
      - `top_loop` is at y = H (runs left->right from u=0 to u=W, matching CCW loop order reversed so
        interior of annulus lies BELOW y=H).
      - `bot_loop` is at y = 0 (runs left->right from u=0 to u=W).
    """
    top_set = set(top_loop)
    bot_set = set(bot_loop)
    v0 = start_top_v if (start_top_v is not None and start_top_v in top_set) else top_loop[0]

    # Pick zero-twist target vertex on `bot_loop` by 3D phase-aligning `top_loop` (starting at v0)
    # against `bot_loop`! This prevents artificial Dehn twist when Dijkstra takes diagonal edges
    # across coarse triangulations or tiny ear/horn tips!
    i_t0 = top_loop.index(v0)
    top_rot = top_loop[i_t0:] + top_loop[:i_t0]
    ts_t, _ = _arc_length_params(V_ann[top_rot], closed=True)
    ts_b, _ = _arc_length_params(V_ann[bot_loop], closed=True)
    # Sample 24 uniform arc-length points around both loops
    s_grid = np.linspace(0.0, 1.0, 24, endpoint=False)
    def _sample_closed(pts_lp: np.ndarray, ts_lp: np.ndarray) -> np.ndarray:
        t_ext = np.append(ts_lp, 1.0)
        p_ext = np.vstack([pts_lp, pts_lp[0:1]])
        return np.column_stack([np.interp(s_grid, t_ext, p_ext[:, d]) for d in range(3)])

    st_pts = _sample_closed(V_ann[top_rot], ts_t)
    sb_pts = _sample_closed(V_ann[bot_loop], ts_b)
    # Match loop orientation (bot_loop in extract_boundary_loops has opposite 3D sense to top_loop)
    best_cost = 1e18
    best_t_bot = 0.0
    for cand_b, rev_b in ((sb_pts, False), (sb_pts[::-1], True)):
        for sh in range(len(s_grid)):
            rolled = np.roll(cand_b, -sh, axis=0)
            c = float(np.sum((st_pts - rolled) ** 2))
            if c < best_cost:
                best_cost = c
                best_t_bot = ((len(s_grid) - 1 - sh) / len(s_grid)) if rev_b else (sh / len(s_grid))

    # Nearest vertex on bot_loop to best_t_bot (plus 1-ring neighbors on bot_loop for path flexibility)
    d_tb = np.minimum(np.abs(ts_b - best_t_bot), 1.0 - np.abs(ts_b - best_t_bot))
    i_b0 = int(np.argmin(d_tb))
    nb_len = len(bot_loop)
    bot_win = {bot_loop[(i_b0 + dk) % nb_len] for dk in (-1, 0, 1)}

    forb_win = (top_set - {v0}) | (bot_set - bot_win)
    spoke = find_interior_shortest_path(V_ann, F_ann, v0, bot_win, forbidden_verts=forb_win)
    if spoke is None or len(spoke) < 2:
        forb = (top_set - {v0})
        spoke = find_interior_shortest_path(V_ann, F_ann, v0, bot_set, forbidden_verts=forb)
    if spoke is None or len(spoke) < 2:
        return {"valid": False, "reason": "no_spoke_path"}

    V_cut, F_cut, pairs_all = slit_mesh_along_paths(V_ann, F_ann, [spoke])
    V_cut, F_cut = split_boundary_spanning_triangles(V_cut, F_cut)
    loops = extract_boundary_loops(F_cut)
    if len(loops) != 1:
        return {"valid": False, "reason": f"cut_loops={len(loops)}"}
    bnd = loops[0]
    info = submesh_euler_and_manifold(F_cut)
    if info["euler"] != 1 or info["n_nm"] != 0:
        return {"valid": False, "reason": f"euler={info['euler']},nm={info['n_nm']}"}

    pairs = pairs_all[0]  # [(left_0, right_0), ..., (left_k, right_k)] from top -> bot!
    top_L, top_R = pairs[0]
    bot_L, bot_R = pairs[-1]

    # Check direction along `bnd` (which has interior on LEFT!)
    # Walking CCW around rectangle [0, W] x [0, H]:
    #   bottom (y=0): (0,0) -> (W,0)   [bot_R -> bot_L OR bot_L -> bot_R depending on slit orientation]
    # Verify which of (bot_L, bot_R) precedes the other along the bottom chain (all vertices in bot_set)
    # Wait: `slit_mesh_along_paths` puts LEFT on the left of `top -> bot`!
    # Moving from top->bot along the left side has interior on the LEFT -> so `top_L -> ... -> bot_L`
    # follows the CCW boundary loop `bnd` (left edge x=0 going DOWN from (0, H) to (0, 0))!
    # Therefore CCW order around [0, W] x [0, H] is:
    #   bottom: bot_L -> ... -> bot_R   (y=0, x: 0 -> W)
    #   right:  bot_R -> ... -> top_R   (x=W, y: 0 -> H)
    #   top:    top_R -> ... -> top_L   (y=H, x: W -> 0)
    #   left:   top_L -> ... -> bot_L   (x=0, y: H -> 0)
    try:
        ch_bot = _oriented_chain_between(bnd, bot_L, bot_R)
        ch_right = _oriented_chain_between(bnd, bot_R, top_R)
        ch_top = _oriented_chain_between(bnd, top_R, top_L)
        ch_left = _oriented_chain_between(bnd, top_L, bot_L)
    except ValueError:
        return {"valid": False, "reason": "corner_missing_on_bnd"}

    if len(ch_bot) + len(ch_right) + len(ch_top) + len(ch_left) - 4 != len(bnd):
        return {"valid": False, "reason": "chain_partition_mismatch"}

    _, L_bot = _arc_length_params(V_cut[ch_bot], closed=False)
    _, L_top = _arc_length_params(V_cut[ch_top], closed=False)
    _, L_spoke = _arc_length_params(V_cut[ch_left], closed=False)
    W = max(0.5 * (L_top + L_bot), 1e-4)
    H = max(L_spoke, 1e-4)

    bnd_ids, bnd_uv = _rectangle_boundary_uv([ch_bot, ch_right, ch_top, ch_left], V_cut, W, H)

    # Interior spoke pairs (excluding endpoints top_L/top_R and bot_L/bot_R) for seamless periodic SLIM!
    # Note: split_boundary_spanning_triangles never splits boundary edges, so pairs[1:-1] stay exact!
    per_pairs = [(vl, vr) for (vl, vr) in pairs[1:-1] if vl in set(bnd_ids) and vr in set(bnd_ids)]

    res = map_disk_to_convex_domain(
        V_cut, F_cut, bnd_ids, bnd_uv,
        periodic_pairs=per_pairs, periodic_W=W, n_slim_iters=n_slim_iters,
    )
    return {
        "valid": res["n_flips"] == 0,
        "V_disk": V_cut,
        "F_disk": F_cut,
        "uv": res["uv"],
        "W": W,
        "H": H,
        "ch_top": ch_top,     # runs x: W -> 0 (reversed is 0 -> W)
        "ch_bot": ch_bot,     # runs x: 0 -> W
        "ch_left": ch_left,   # runs y: H -> 0
        "ch_right": ch_right, # runs y: 0 -> H
        "top_start_v": v0,
        "bot_start_v": spoke[-1],
        "n_flips": res["n_flips"],
        "sd_init": res["sd_init"],
        "sd_final": res["sd_final"],
        "method": res["method"],
    }


def map_4sided_disk_patch(
    V_sub: np.ndarray,
    F_sub: np.ndarray,
    ch_bot: list[int],
    ch_right: list[int],
    ch_top: list[int],
    ch_left: list[int],
    *,
    W: float | None = None,
    H: float | None = None,
    n_slim_iters: int = 10,
) -> dict[str, Any]:
    """Map an already-4-sided disk submesh (half-annulus, cap, or half-cap) onto [0, W] x [0, H] via MVC+SLIM."""
    V_c, F_c = split_boundary_spanning_triangles(V_sub, F_sub)
    loops = extract_boundary_loops(F_c)
    if len(loops) != 1:
        return {"valid": False, "reason": f"loops={len(loops)}"}
    info = submesh_euler_and_manifold(F_c)
    if info["euler"] != 1 or info["n_nm"] != 0:
        return {"valid": False, "reason": f"euler={info['euler']},nm={info['n_nm']}"}

    _, Lb = _arc_length_params(V_c[ch_bot], closed=False)
    _, Lt = _arc_length_params(V_c[ch_top], closed=False)
    _, Ll = _arc_length_params(V_c[ch_left], closed=False)
    _, Lr = _arc_length_params(V_c[ch_right], closed=False)
    W_use = max(W if W is not None else 0.5 * (Lb + Lt), 1e-4)
    H_use = max(H if H is not None else 0.5 * (Ll + Lr), 1e-4)

    bnd_ids, bnd_uv = _rectangle_boundary_uv([ch_bot, ch_right, ch_top, ch_left], V_c, W_use, H_use)
    if len(bnd_ids) != len(loops[0]):
        return {"valid": False, "reason": f"bnd_len_mismatch:{len(bnd_ids)}!={len(loops[0])}"}

    res = map_disk_to_convex_domain(V_c, F_c, bnd_ids, bnd_uv, n_slim_iters=n_slim_iters)
    return {
        "valid": res["n_flips"] == 0,
        "V_disk": V_c,
        "F_disk": F_c,
        "uv": res["uv"],
        "W": W_use,
        "H": H_use,
        "n_flips": res["n_flips"],
        "sd_init": res["sd_init"],
        "sd_final": res["sd_final"],
        "method": res["method"],
    }


def map_nsided_disk_to_circle(
    V_sub: np.ndarray,
    F_sub: np.ndarray,
    side_chains: list[list[int]],
    *,
    n_slim_iters: int = 10,
) -> dict[str, Any]:
    """Map an n-sided topological disk (e.g. cut-open pants/saddle patch) onto the unit circle by exact arc length.

    Returns `side_angles`: list of `(theta_start, theta_end)` per side so the quad pattern's boundary
    vertices can be placed at the EXACT same circular arc coordinates!
    """
    V_c, F_c = split_boundary_spanning_triangles(V_sub, F_sub)
    loops = extract_boundary_loops(F_c)
    if len(loops) != 1:
        return {"valid": False, "reason": f"loops={len(loops)}"}
    info = submesh_euler_and_manifold(F_c)
    if info["euler"] != 1 or info["n_nm"] != 0:
        return {"valid": False, "reason": f"euler={info['euler']},nm={info['n_nm']}"}

    side_lens = []
    side_ts = []
    for ch in side_chains:
        ts, sl = _arc_length_params(V_c[ch], closed=False)
        side_lens.append(max(sl, 1e-4))
        side_ts.append(ts)

    tot_len = sum(side_lens)
    bnd_ids: list[int] = []
    bnd_uv: list[list[float]] = []
    side_angles: list[tuple[float, float]] = []
    cur_ang = 0.0
    for ch, ts, sl in zip(side_chains, side_ts, side_lens):
        d_ang = 2.0 * math.pi * (sl / tot_len)
        side_angles.append((cur_ang, cur_ang + d_ang))
        for i in range(len(ch) - 1):
            ang = cur_ang + ts[i] * d_ang
            bnd_ids.append(ch[i])
            bnd_uv.append([math.cos(ang), math.sin(ang)])
        cur_ang += d_ang

    if len(bnd_ids) != len(loops[0]):
        return {"valid": False, "reason": f"bnd_len_mismatch:{len(bnd_ids)}!={len(loops[0])}"}

    res = map_disk_to_convex_domain(
        V_c, F_c, bnd_ids, np.asarray(bnd_uv, dtype=np.float64), n_slim_iters=n_slim_iters,
    )
    return {
        "valid": res["n_flips"] == 0,
        "V_disk": V_c,
        "F_disk": F_c,
        "uv": res["uv"],
        "side_angles": side_angles,
        "n_flips": res["n_flips"],
        "sd_init": res["sd_init"],
        "sd_final": res["sd_final"],
        "method": res["method"],
    }
