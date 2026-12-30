"""Measured topology of a benchmark mesh and the topology defect labels derived from it (FYM-L3r).

The degrader (and build_set for the clean meshes) MEASURES its output after every op: connected components per part
(a part = one vertex range the degrader wrote: main surface, double skin, inner copy, junk, debris, fragments),
boundary edges, non-manifold edges and vertices, crumbs (components whose area is < CRUMB_SHARE of their part's
area) and the major components in excess of the design's own surface components. The topology defect labels are a
function of that measurement only (`topology_defects`), never of the op list:

  holes                      closed loops of boundary edges > 0 (a fin's open boundary chain is not a hole: it
                             comes with a non-manifold edge)
  nonmanifold                non-manifold edges > 0
  remesh_crumbs              a surface part (main, double skin, inner copy) has crumbs
  thin_wall_under_resolved   the main surface or the inner copy has more major components than the design has
                             surface components (it shattered: walls or necks thinner than the sampling broke apart)
  floating_fragments         the floating-fragment part has components in the output
  hidden_junk                a hidden junk / debris part has components in the output
  double_skin                the double-skin part has components in the output
  double_shell               the inner-copy part (a hidden copy of the design) has components in the output
  interpenetrating           clean meshes: construction shells of two union terms cross (a sample point of one shell
                             lies strictly inside the other term), measured by `interpenetrating_pairs`

Measured like `fymesher info`: the stored float32 positions are welded by exact position first, components are
edge-connected (two faces sharing an edge; degenerate faces left out); a rebuild from the GLB gives the same numbers.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

CRUMB_SHARE = 1e-3
SURFACE_PARTS = ("main", "double_skin", "inner_copy")
EXCESS_PARTS = ("main", "inner_copy")  # parts whose surface components should equal the design's (a double skin is
# the level set at -d: features thinner than 2 d legitimately split it, so only its crumbs are labelled)
PART_LABELS = {"floating_fragments": "floating_fragments", "hidden_junk": "hidden_junk", "debris": "hidden_junk",
               "double_skin": "double_skin", "inner_copy": "double_shell"}


def edge_counts(F):
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, cnt = np.unique(E, axis=0, return_counts=True)
    return cnt


def boundary_runs(F, nV):
    """-> (closed loops, open chains) of the boundary edges (edges with one face): a removed patch leaves a closed
    loop (a hole); a dangling fin leaves an open chain whose ends sit on a non-manifold edge."""
    if len(F) == 0:
        return 0, 0
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    u, cnt = np.unique(E, axis=0, return_counts=True)
    B = u[cnt == 1]
    if len(B) == 0:
        return 0, 0
    g = coo_matrix((np.ones(len(B)), (B[:, 0], B[:, 1])), shape=(nV, nV))
    _, lab = connected_components(g, directed=False)
    deg = np.bincount(B.reshape(-1), minlength=nV)
    vs = np.unique(B)
    comps = np.unique(lab[vs])
    open_c = np.unique(lab[vs[deg[vs] % 2 == 1]])
    return int(len(comps) - len(open_c)), int(len(open_c))


def nonmanifold_vertices(F, nV) -> int:
    """Vertices whose incident faces do not form one edge-connected fan (bow-ties, touching sheets)."""
    if len(F) == 0:
        return 0
    m = len(F)
    corner_v = F.reshape(-1)  # corner c = 3 f + k at vertex F[f, k]
    nxt = F[:, [1, 2, 0]].reshape(-1)
    prv = F[:, [2, 0, 1]].reshape(-1)
    c = np.arange(3 * m)
    # a corner touches the edges (v, nxt) and (v, prv); corners at the same vertex sharing an edge are linked
    key_v = np.concatenate([corner_v, corner_v])
    key_o = np.concatenate([nxt, prv])
    cc = np.concatenate([c, c])
    order = np.lexsort((key_o, key_v))
    kv, ko, cs = key_v[order], key_o[order], cc[order]
    same = (kv[1:] == kv[:-1]) & (ko[1:] == ko[:-1])
    a, b = cs[:-1][same], cs[1:][same]
    g = coo_matrix((np.ones(len(a)), (a, b)), shape=(3 * m, 3 * m))
    _, lab = connected_components(g, directed=False)
    pairs = np.unique(np.stack([corner_v, lab], 1), axis=0)
    fans = np.bincount(pairs[:, 0], minlength=nV)
    return int((fans > 1).sum())


def face_components(F, nV):
    """-> (number of components, component label per face, -1 for degenerate faces): edge-connected components of
    the non-degenerate faces (two faces sharing an edge), the definition of `fymesher info`."""
    m = len(F)
    if m == 0:
        return 0, np.zeros(0, np.int64)
    good = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    fid = np.nonzero(good)[0]
    G = F[good]
    E = np.sort(np.concatenate([G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]]), axis=1)
    f3 = np.concatenate([np.arange(len(G))] * 3)
    order = np.lexsort((E[:, 1], E[:, 0]))
    E, f3 = E[order], f3[order]
    same = (E[1:] == E[:-1]).all(1)
    a, b = f3[:-1][same], f3[1:][same]
    g = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(G), len(G)))
    n, lab = connected_components(g, directed=False)
    out = np.full(m, -1, np.int64)
    out[fid] = lab
    return int(n), out


def face_areas(V, F):
    return 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)


def face_parts_from_ranges(F, parts):
    """Gen meshes: faces belong to the part of their first vertex (vertex ranges of the degrader log)."""
    names = []
    for p in parts:
        if p["part"] not in names:
            names.append(p["part"])
    owner = np.full(int(F.max()) + 1 if len(F) else 0, -1, np.int64)
    for p in parts:
        owner[p["v0"]:min(p["v1"], len(owner))] = names.index(p["part"])
    return (owner[F[:, 0]] if len(F) else np.zeros(0, np.int64)), names


def face_parts_from_counts(counts, names, subdiv):
    """Clean meshes: per construction shell / extra its face count before the midpoint subdivision (each level
    stacks four copies of the face list: tile by 4)."""
    fp = np.repeat(np.arange(len(counts)), counts)
    fp = np.tile(fp, 4 ** int(subdiv))
    uniq = []
    for n in names:
        if n not in uniq:
            uniq.append(n)
    return np.array([uniq.index(names[i]) for i in fp], np.int64) if len(fp) else fp, uniq


def measure(V, F, fpart=None, names=("main",), expected_components=None) -> dict:
    """Topology of a mesh. fpart: part index per face into names (None = everything is "main"); expected_components:
    surface components of the design (None = unknown: no excess is measured)."""
    V = np.asarray(V, np.float32)
    F = np.asarray(F, np.int64)
    # exact-position weld of the stored float32 positions (what `fymesher info` does before counting)
    Vw, inv = np.unique(V, axis=0, return_inverse=True)
    F = inv.reshape(-1)[F]
    V = Vw.astype(np.float64)
    nV = len(V)
    cnt = edge_counts(F) if len(F) else np.zeros(0, int)
    ncomp, lab = face_components(F, nV)
    area = face_areas(V, F)
    loops, chains = boundary_runs(F, nV)
    out = {"faces": int(len(F)), "vertices": int(nV), "components": int(ncomp),
           "boundary_edges": int((cnt == 1).sum()), "boundary_loops": loops, "boundary_chains": chains,
           "nonmanifold_edges": int((cnt > 2).sum()),
           "nonmanifold_vertices": nonmanifold_vertices(F, nV), "crumb_share": CRUMB_SHARE,
           "expected_components": expected_components, "parts": {}}
    if fpart is None:
        fpart = np.zeros(len(F), np.int64)
    ok = lab >= 0
    comp_area = np.bincount(lab[ok], weights=area[ok], minlength=ncomp) if ncomp else np.zeros(0)
    comp_part = np.full(ncomp, -1, np.int64)
    if ncomp:
        comp_part[lab[ok]] = fpart[ok]
    for i, name in enumerate(names):
        sel = comp_part == i
        a = comp_area[sel]
        tot = float(a.sum())
        crumbs = int((a < CRUMB_SHARE * tot).sum()) if tot > 0 else 0
        e = {"components": int(sel.sum()), "crumbs": crumbs, "major": int(sel.sum()) - crumbs}
        if name in EXCESS_PARTS and expected_components is not None:
            e["excess_major"] = max(0, e["major"] - int(expected_components))
        out["parts"][name] = e
    return out


def topology_defects(topo) -> list:
    """Topology defect labels from a measurement (sorted, see the module doc)."""
    d = set()
    if topo["boundary_loops"] > 0:
        d.add("holes")
    if topo["nonmanifold_edges"] > 0:
        d.add("nonmanifold")
    for name, e in topo["parts"].items():
        if name in SURFACE_PARTS:
            if e["crumbs"] > 0:
                d.add("remesh_crumbs")
            if e.get("excess_major", 0) > 0:
                d.add("thin_wall_under_resolved")
        if name in PART_LABELS and e["components"] > 0:
            d.add(PART_LABELS[name])
    if topo.get("interpenetrating_pairs"):
        d.add("interpenetrating")
    return sorted(d)


TOPOLOGY_LABELS = ("holes", "nonmanifold", "remesh_crumbs", "thin_wall_under_resolved", "floating_fragments",
                   "hidden_junk", "double_skin", "double_shell", "interpenetrating")


# ---------------------------------------------------------------- the design's own surface components

def design_components(terms, shells, sdf_of, fuse_k=0.0, n_samples=4000, seed=0) -> int:
    """Surface components of a design (union of add terms, cavities): shells = [(term index, V, F)] of every add
    term's own closed shell and of every cavity; two add-term components are connected when a sample point of one
    (vertices + area-uniform samples) lies inside or within fuse_k / 2 of the other term. Each cavity shell is one
    more component (a hidden void bounded by its own surface)."""
    rng = np.random.default_rng(seed)
    nodes = []  # (term index, sample points)
    n_cav = 0
    for ti, V, F in shells:
        if terms[ti]["op"] != "add":
            n_cav += 1
            continue
        nc, lab = face_components(F, len(V))
        A = face_areas(V, F)
        for c in range(nc):
            Fc = F[lab == c]
            Ac = A[lab == c]
            k = min(n_samples, 4 * len(Fc))
            fi = rng.choice(len(Fc), size=k, p=Ac / Ac.sum())
            u = rng.random((k, 2))
            s = u.sum(1) > 1
            u[s] = 1 - u[s]
            T = V[Fc[fi]]
            P = T[:, 0] + u[:, :1] * (T[:, 1] - T[:, 0]) + u[:, 1:] * (T[:, 2] - T[:, 0])
            nodes.append((ti, np.concatenate([V[np.unique(Fc)], P])))
    n = len(nodes)
    par = list(range(n))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    thr = 0.5 * fuse_k if fuse_k > 0 else 0.0
    for i in range(n):
        for j in range(n):
            ti, tj = nodes[i][0], nodes[j][0]
            if ti == tj or find(i) == find(j):
                continue
            d = sdf_of(terms[tj], nodes[i][1])
            if (d <= thr + 1e-9).any():
                par[find(i)] = find(j)
    return len({find(i) for i in range(n)}) + n_cav


def interpenetrating_pairs(terms, shells, sdf_of, tol, n_samples=3000, seed=0) -> int:
    """Clean construction: pairs of add-term shells [(term index, V, F)] that cross (a sample of one lies deeper
    than tol inside the other term). Touching shells (sample on the other's boundary) do not count."""
    rng = np.random.default_rng(seed)
    S = []
    for ti, V, F in shells:
        if terms[ti]["op"] != "add":
            continue
        A = face_areas(V, F)
        k = min(n_samples, 4 * len(F))
        fi = rng.choice(len(F), size=k, p=A / A.sum())
        u = rng.random((k, 2))
        s = u.sum(1) > 1
        u[s] = 1 - u[s]
        T = V[F[fi]]
        S.append((ti, np.concatenate([V, T[:, 0] + u[:, :1] * (T[:, 1] - T[:, 0]) + u[:, 1:] * (T[:, 2] - T[:, 0])])))
    n = 0
    for i in range(len(S)):
        for j in range(i + 1, len(S)):
            if S[i][0] == S[j][0]:
                continue
            if (sdf_of(terms[S[j][0]], S[i][1]) < -tol).any() or (sdf_of(terms[S[i][0]], S[j][1]) < -tol).any():
                n += 1
    return n
