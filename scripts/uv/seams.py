"""Seams from sharp edges + cut-to-disk (FYM-X1b arm e; feeds Blender's `uv.unwrap`).

Blender's `uv.unwrap` (ABF / LSCM / Minimum Stretch) drops a closed chart with no seam (UV_PROBLEM_v02 G2-02), so
every chart must be a topological disk. Method (published, not new):
1. seams = edges whose dihedral angle exceeds `sharp_deg` (Blender's "Mark Sharp" / auto-smooth default 30 deg)
   plus non-manifold edges;
2. a chart with no border (closed) gets one cut: the shortest edge path between two far vertices (double sweep),
   the classic first cut of Seamster (Sheffer & Hart 2002) / Geometry Images (Gu, Gortler, Hoppe 2002);
3. handles / extra borders: the cut graph of Gu et al. 2002 / Erickson & Har-Peled 2002: the chart edges NOT
   crossed by a dual spanning tree (maximum tree on edge length, so cuts prefer short edges), pruned of dangling
   edges, are added as seams. The result makes every chart a disk.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra, minimum_spanning_tree


def edge_topology(F: np.ndarray):
    a = F.reshape(-1)
    b = F[:, [1, 2, 0]].reshape(-1)
    pairs = np.stack([np.minimum(a, b), np.maximum(a, b)], 1)
    E, key = np.unique(pairs, axis=0, return_inverse=True)
    key = key.reshape(-1)
    face_of_h = np.arange(len(a)) // 3
    ef: list[list[int]] = [[] for _ in range(len(E))]
    for h, e in enumerate(key):
        ef[e].append(int(face_of_h[h]))
    return E, key.reshape(len(F), 3), ef


def dihedral_deg(V, F, E, ef):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
    out = np.zeros(len(E))
    for e, fs in enumerate(ef):
        if len(fs) == 2:
            c = float(np.clip(np.dot(n[fs[0]], n[fs[1]]), -1, 1))
            out[e] = math.degrees(math.acos(c))
    return out


def sharp_disk_seams(V: np.ndarray, F: np.ndarray, sharp_deg: float = 30.0) -> np.ndarray:
    """Returns seam edges as (k, 2) vertex-id pairs (sorted ids)."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    E, fe, ef = edge_topology(F)
    nE = len(E)
    nfe = np.array([len(x) for x in ef])
    elen = np.linalg.norm(V[E[:, 1]] - V[E[:, 0]], axis=1)
    seam = (dihedral_deg(V, F, E, ef) > sharp_deg) | (nfe > 2)
    border = nfe == 1
    for _round in range(3):  # bounded: seams added below never need more than one more pass
        inner = (nfe == 2) & ~seam
        ii = np.flatnonzero(inner)
        fa = np.array([ef[e][0] for e in ii], dtype=np.int64)
        fb = np.array([ef[e][1] for e in ii], dtype=np.int64)
        G = coo_matrix((np.ones(len(ii)), (fa, fb)), shape=(len(F), len(F)))
        nc, lab = connected_components(G, directed=False)
        added = False
        for c in range(nc):
            faces = np.flatnonzero(lab == c)
            ce = np.unique(fe[faces].ravel())
            c_inner = ce[inner[ce]]
            c_bnd = ce[~inner[ce]]  # chart border: seams, mesh borders, non-manifold
            if len(c_bnd) == 0:
                # closed chart: cut the shortest path between two far vertices
                vs = np.unique(E[c_inner].ravel())
                loc = {int(v): i for i, v in enumerate(vs)}
                r = np.array([loc[int(v)] for v in E[c_inner, 0]])
                s = np.array([loc[int(v)] for v in E[c_inner, 1]])
                W = coo_matrix((np.r_[elen[c_inner], elen[c_inner]], (np.r_[r, s], np.r_[s, r])),
                               shape=(len(vs), len(vs))).tocsr()
                d0 = dijkstra(W, indices=0)
                a = int(np.argmax(np.where(np.isfinite(d0), d0, -1)))
                da, pred = dijkstra(W, indices=a, return_predecessors=True)
                b = int(np.argmax(np.where(np.isfinite(da), da, -1)))
                eid = {(int(E[e, 0]), int(E[e, 1])): int(e) for e in c_inner}
                cur = b
                for _ in range(len(vs)):
                    p = int(pred[cur])
                    if p < 0:
                        break
                    u, v = int(vs[cur]), int(vs[p])
                    seam[eid[(min(u, v), max(u, v))]] = True
                    cur = p
                added = True
                continue
            if len(c_inner) == 0:
                continue
            # cut graph: chart edges not crossed by a maximum dual spanning tree, pruned of dangling edges
            fl = {int(f): i for i, f in enumerate(faces)}
            ra = np.array([fl[ef[e][0]] for e in c_inner], dtype=np.int64)
            rb = np.array([fl[ef[e][1]] for e in c_inner], dtype=np.int64)
            wmax = elen[c_inner].max() + 1.0
            T = minimum_spanning_tree(coo_matrix((wmax - elen[c_inner] + 1e-9, (ra, rb)),
                                                 shape=(len(faces), len(faces))).tocsr()).tocoo()
            in_tree = set(zip(np.minimum(T.row, T.col).tolist(), np.maximum(T.row, T.col).tolist()))
            cut = [int(e) for e, x, y in zip(c_inner, ra, rb) if (min(x, y), max(x, y)) not in in_tree]
            if not cut:
                continue
            deg: dict[int, int] = {}
            inc: dict[int, set] = {}
            for e in list(c_bnd) + cut:
                for v in E[e]:
                    deg[int(v)] = deg.get(int(v), 0) + 1
            cutset = set(cut)
            for e in cut:
                for v in E[e]:
                    inc.setdefault(int(v), set()).add(e)
            stack = [v for v in inc if deg[v] == 1]
            guard = 0
            while stack and guard < 10 * nE:
                guard += 1
                v = stack.pop()
                if deg.get(v, 0) != 1:
                    continue
                es = [e for e in inc.get(v, ()) if e in cutset]
                if not es:
                    continue
                e = es[0]
                cutset.discard(e)
                for w in E[e]:
                    w = int(w)
                    deg[w] -= 1
                    if deg[w] == 1:
                        stack.append(w)
            if cutset:
                seam[list(cutset)] = True
                added = True
        if not added:
            break
    return E[seam & ~border]


def chart_euler(V, F, seam_pairs) -> list[int]:
    """Euler characteristic of every chart after opening the seams (1 = disk). Used by tests."""
    F = np.asarray(F, np.int64)
    E, fe, ef = edge_topology(F)
    sset = {(int(a), int(b)) for a, b in np.asarray(seam_pairs).reshape(-1, 2)}
    is_seam = np.array([(int(a), int(b)) in sset for a, b in E])
    nfe = np.array([len(x) for x in ef])
    inner = (nfe == 2) & ~is_seam
    ii = np.flatnonzero(inner)
    G = coo_matrix((np.ones(len(ii)), ([ef[e][0] for e in ii], [ef[e][1] for e in ii])), shape=(len(F), len(F)))
    nc, lab = connected_components(G, directed=False)
    out = []
    for c in range(nc):
        faces = np.flatnonzero(lab == c)
        # opened vertices: corners of the chart joined across inner edges
        corners = [(int(f), k) for f in faces for k in range(3)]
        idx = {ck: i for i, ck in enumerate(corners)}
        parent = list(range(len(corners)))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for f in faces:
            for k in range(3):
                e = fe[f, k]
                if not inner[e]:
                    continue
                g = ef[e][0] if ef[e][1] == f else ef[e][1]
                for vk in (k, (k + 1) % 3):
                    v = F[f, vk]
                    kg = int(np.flatnonzero(F[g] == v)[0])
                    a, b = find(idx[(int(f), vk)]), find(idx[(int(g), kg)])
                    parent[a] = b
        nv = len({find(i) for i in range(len(corners))})
        ce = np.unique(fe[faces].ravel())
        ne = int(inner[ce].sum()) + int((~inner[fe[faces].ravel()]).sum())
        out.append(nv - ne + len(faces))
    return out
