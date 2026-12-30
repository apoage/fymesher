"""Part B Step 4: Weld solved quad parts + bridged gap patches into one watertight manifold mesh.

Verifies:
  - 0 T-junctions (explicit point-to-edge interior proximity test)
  - 0 seam gaps (0 open boundary edges when input surface S is closed; exact outer rim when open)
  - 0 non-manifold edges & 100% consistent manifold face winding
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.spatial import cKDTree


def weld_poly_meshes(
    parts: Sequence[tuple[np.ndarray, Sequence[Sequence[int]]]],
    tol: float | None = None,
    harmonize_orientation: bool = True,
) -> tuple[np.ndarray, list[list[int]]]:
    """Combine multiple polygon meshes, weld coincident vertices within ``tol``, harmonize winding."""
    v_chunks = [np.asarray(V, dtype=np.float64) for V, _ in parts if len(V) > 0]
    if not v_chunks:
        return np.zeros((0, 3), dtype=np.float64), []
    V_all = np.vstack(v_chunks)
    diag = float(np.linalg.norm(V_all.max(axis=0) - V_all.min(axis=0)))
    if tol is None:
        tol = max(1e-7 * max(diag, 1.0), 1e-9)

    # Concatenate faces with vertex offsets
    raw_faces: list[list[int]] = []
    off = 0
    for V, faces in parts:
        for f in faces:
            raw_faces.append([int(idx) + off for idx in f])
        off += len(V)

    # Spatial union-find vertex welding via KD-tree radius query
    n_raw = len(V_all)
    parent = np.arange(n_raw, dtype=np.int64)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = int(parent[x])
        return x

    tree = cKDTree(V_all)
    pairs = tree.query_pairs(r=tol, output_type="ndarray")
    for a, b in pairs:
        ra, rb = _find(int(a)), _find(int(b))
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    roots = np.array([_find(i) for i in range(n_raw)], dtype=np.int64)
    uniq_roots, inv = np.unique(roots, return_inverse=True)

    # Average merged positions for each cluster
    V_welded = np.zeros((len(uniq_roots), 3), dtype=np.float64)
    counts = np.bincount(inv, minlength=len(uniq_roots))
    for d in range(3):
        V_welded[:, d] = np.bincount(inv, weights=V_all[:, d], minlength=len(uniq_roots)) / np.maximum(counts, 1)

    faces_welded: list[list[int]] = []
    for f in raw_faces:
        nf = [int(inv[idx]) for idx in f]
        # Drop consecutive duplicate vertices if any collapsed
        clean = [nf[i] for i in range(len(nf)) if nf[i] != nf[(i - 1) % len(nf)]]
        if len(clean) >= 3 and len(set(clean)) == len(clean):
            faces_welded.append(clean)

    # Compact unused vertices
    used = sorted({v for f in faces_welded for v in f})
    remap = np.full(len(V_welded), -1, dtype=np.int64)
    remap[used] = np.arange(len(used), dtype=np.int64)
    V_out = V_welded[used].copy()
    faces_out = [[int(remap[v]) for v in f] for f in faces_welded]

    if harmonize_orientation and faces_out:
        faces_out = _harmonize_manifold_winding(V_out, faces_out)

    return V_out, faces_out


def _harmonize_manifold_winding(V: np.ndarray, faces: list[list[int]]) -> list[list[int]]:
    """Orient connected manifold components consistently (opposite shared half-edges) and outward if closed."""
    n_f = len(faces)
    edge_inc: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for fi, f in enumerate(faces):
        m = len(f)
        for i in range(m):
            u, v = f[i], f[(i + 1) % m]
            if u < v:
                edge_inc.setdefault((u, v), []).append((fi, +1))
            else:
                edge_inc.setdefault((v, u), []).append((fi, -1))

    adj: list[list[tuple[int, int]]] = [[] for _ in range(n_f)]
    for inc in edge_inc.values():
        if len(inc) == 2:
            (f1, d1), (f2, d2) = inc
            # Want opposite directions: d1 * sign1 == -(d2 * sign2) => sign2 = -(d1*d2)*sign1
            rel = -d1 * d2
            adj[f1].append((f2, rel))
            adj[f2].append((f1, rel))

    sign = np.zeros(n_f, dtype=np.int8)
    out = [list(f) for f in faces]
    for start in range(n_f):
        if sign[start] != 0:
            continue
        comp: list[int] = [start]
        sign[start] = 1
        q = deque([start])
        while q:
            cur = q.popleft()
            for nb, rel in adj[cur]:
                if sign[nb] == 0:
                    sign[nb] = int(sign[cur]) * rel
                    comp.append(nb)
                    q.append(nb)
        # Apply signs within component
        for fi in comp:
            if sign[fi] < 0:
                out[fi] = list(reversed(out[fi]))

        # Check if component is closed; if signed volume < 0, flip the whole component outward
        comp_edges: dict[tuple[int, int], int] = {}
        for fi in comp:
            f = out[fi]
            m = len(f)
            for i in range(m):
                a, b = f[i], f[(i + 1) % m]
                ek = (a, b) if a < b else (b, a)
                comp_edges[ek] = comp_edges.get(ek, 0) + 1
        if all(c == 2 for c in comp_edges.values()):
            vol6 = 0.0
            for fi in comp:
                f = out[fi]
                v0 = V[f[0]]
                for k in range(1, len(f) - 1):
                    vol6 += float(np.dot(v0, np.cross(V[f[k]], V[f[k + 1]])))
            if vol6 < 0.0:
                for fi in comp:
                    out[fi] = list(reversed(out[fi]))
    return out


def count_t_junctions(V: np.ndarray, faces: Sequence[Sequence[int]], rel_tol: float = 1e-3) -> int:
    """Explicit topological + geometric T-junction test.

    A T-junction exists only where a vertex touches the strict interior of a BOUNDARY (open) edge
    (a closed 2-manifold with 0 boundary edges and 0 non-manifold edges has 0 topological T-junctions).
    """
    edge_counts: dict[tuple[int, int], int] = {}
    for f in faces:
        m = len(f)
        for i in range(m):
            a, b = int(f[i]), int(f[(i + 1) % m])
            ek = (a, b) if a < b else (b, a)
            edge_counts[ek] = edge_counts.get(ek, 0) + 1
    bnd_edges = [ek for ek, c in edge_counts.items() if c == 1]
    if not bnd_edges:
        return 0
    E = np.array(sorted(bnd_edges), dtype=np.int64)
    A = V[E[:, 0]]
    B = V[E[:, 1]]
    AB = B - A
    elens = np.linalg.norm(AB, axis=1)
    med_e = max(float(np.median(elens)), 1e-12)
    eps_dist = rel_tol * med_e

    mids = 0.5 * (A + B)
    tree = cKDTree(V)
    tj = 0
    for ei in range(len(E)):
        L = float(elens[ei])
        if L < 1e-12:
            continue
        r = 0.5 * L + eps_dist
        cands = tree.query_ball_point(mids[ei], r=r)
        a_id, b_id = int(E[ei, 0]), int(E[ei, 1])
        ab_u = AB[ei] / L
        for vi in cands:
            if vi == a_id or vi == b_id:
                continue
            ap = V[vi] - A[ei]
            t = float(np.dot(ap, ab_u))
            if eps_dist < t < L - eps_dist:
                perp = float(np.linalg.norm(ap - t * ab_u))
                if perp <= eps_dist:
                    tj += 1
    return tj


def verify_welded_mesh(V: np.ndarray, faces: Sequence[Sequence[int]]) -> dict[str, Any]:
    """Compute complete watertightness, manifoldness, T-junction, pole, and quad-quality report."""
    n_v = len(V)
    directed: dict[tuple[int, int], int] = {}
    undirected: dict[tuple[int, int], int] = {}
    v_nbrs: list[set[int]] = [set() for _ in range(n_v)]

    for f in faces:
        m = len(f)
        for i in range(m):
            u, v = int(f[i]), int(f[(i + 1) % m])
            directed[(u, v)] = directed.get((u, v), 0) + 1
            ek = (u, v) if u < v else (v, u)
            undirected[ek] = undirected.get(ek, 0) + 1
            v_nbrs[u].add(v); v_nbrs[v].add(u)

    bnd_edges = [ek for ek, c in undirected.items() if c == 1]
    nm_edges = sum(1 for c in undirected.values() if c > 2)
    dup_dir = sum(1 for c in directed.values() if c > 1)
    bnd_verts = {u for u, v in bnd_edges} | {v for u, v in bnd_edges}

    irr_interior = 0
    used_interior = 0
    val_hist: dict[int, int] = {}
    pole_indices: list[int] = []
    for vi in range(n_v):
        deg = len(v_nbrs[vi])
        if deg == 0 or vi in bnd_verts:
            continue
        used_interior += 1
        val_hist[deg] = val_hist.get(deg, 0) + 1
        if deg != 4:
            irr_interior += 1
            pole_indices.append(vi)

    quads = [f for f in faces if len(f) == 4]
    tris = [f for f in faces if len(f) == 3]
    ngons = [f for f in faces if len(f) > 4]
    t_junc = count_t_junctions(V, faces)

    # Knupp scaled Jacobian across all quads
    from embed import scaled_jacobian_quad_3d
    sjs = [scaled_jacobian_quad_3d(V[f[0]], V[f[1]], V[f[2]], V[f[3]]) for f in quads]
    sj_arr = np.asarray(sjs, dtype=np.float64) if sjs else np.array([], dtype=np.float64)

    return {
        "vertices": n_v,
        "faces": len(faces),
        "quads": len(quads),
        "tris": len(tris),
        "ngons": len(ngons),
        "tri_equiv": len(tris) + 2 * len(quads) + sum(max(0, len(f) - 2) for f in ngons),
        "quad_share": round(len(quads) / max(len(faces), 1), 4),
        "boundary_edges": len(bnd_edges),
        "nonmanifold_edges": int(nm_edges),
        "duplicate_directed_edges": int(dup_dir),
        "t_junctions": int(t_junc),
        "watertight": (len(bnd_edges) == 0 and nm_edges == 0 and dup_dir == 0 and t_junc == 0),
        "manifold": (nm_edges == 0 and dup_dir == 0 and t_junc == 0),
        "irregular_interior": irr_interior,
        "irregular_share": round(irr_interior / max(used_interior, 1), 4),
        "valence_hist": {str(k): int(v) for k, v in sorted(val_hist.items())},
        "pole_indices": pole_indices,
        "sj_mean": round(float(np.mean(sj_arr)), 4) if len(sj_arr) else 0.0,
        "sj_p10": round(float(np.percentile(sj_arr, 10.0)), 4) if len(sj_arr) else 0.0,
        "sj_min": round(float(np.min(sj_arr)), 4) if len(sj_arr) else 0.0,
        "sj_neg_count": int(np.sum(sj_arr <= 0.0)) if len(sj_arr) else 0,
    }


def save_obj_poly(path: str | Path, V: np.ndarray, faces: Sequence[Sequence[int]], header: str = "") -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        if header:
            for ln in header.splitlines():
                fh.write(f"# {ln}\n")
        for x, y, z in V:
            fh.write(f"v {x:.7f} {y:.7f} {z:.7f}\n")
        for f in faces:
            fh.write("f " + " ".join(str(int(i) + 1) for i in f) + "\n")


def load_obj_poly(path: str | Path) -> tuple[np.ndarray, list[list[int]]]:
    vs: list[list[float]] = []
    fs: list[list[int]] = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("v "):
                parts = line.split()
                vs.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("f "):
                toks = line.split()[1:]
                idx = []
                for t in toks:
                    raw = int(t.split("/")[0])
                    idx.append(raw - 1 if raw > 0 else len(vs) + raw)
                if len(idx) >= 3:
                    fs.append(idx)
    return np.asarray(vs, dtype=np.float64), fs
