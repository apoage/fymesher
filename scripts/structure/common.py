"""FYM-S1 structure spike: shared geometry helpers (numpy + scipy only; throwaway spike code).

Nothing here is imported by the product. Every function is deterministic for a given input.
"""
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

REPO = Path(__file__).resolve().parents[2]


def out_dir(sub=""):
    base = Path(os.environ.get("TMPDIR", "/tmp")) / "structure"
    d = base / sub if sub else base
    d.mkdir(parents=True, exist_ok=True)
    return d


def find_cli():
    """Release CLI, found like the MCP tests do: $FYMESHER_BIN, then <repo>/target/release, then the shared target dir, then PATH."""
    cands = []
    if os.environ.get("FYMESHER_BIN"):
        cands.append(Path(os.environ["FYMESHER_BIN"]))
    cands.append(REPO / "target/release/fymesher")
    if os.environ.get("CARGO_TARGET_DIR"):
        cands.append(Path(os.environ["CARGO_TARGET_DIR"]) / "release/fymesher")
    cands.append(Path.home() / ".cache/orch-target/fymesher-shared/release/fymesher")
    for c in cands:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    w = shutil.which("fymesher")
    if w:
        return Path(w)
    raise SystemExit("fymesher release CLI not found; set FYMESHER_BIN or build `cargo build --release -p fymesher-cli`")


def run_features(cli, mesh_path, dump_path, mode="voting", params=None):
    from fym_io import _run_fymesher
    args = ["features", str(mesh_path), "--mode", mode, "--weld", "-1", "--dump", str(dump_path)]
    if params:
        args += ["--params", json.dumps(params)]
    rc, out, err = _run_fymesher(Path(cli), args, 300)
    if rc != 0:
        raise RuntimeError(f"features failed ({rc}): {err.strip()}")
    summary = json.loads(out)
    edges = np.array(json.loads(Path(dump_path).read_text())["edges"], dtype=np.int64).reshape(-1, 2)
    return summary, edges


# ---------------------------------------------------------------- mesh I/O + surface extraction

def save_obj(path, V, F):
    """Vertices are renumbered in order of first reference by the faces, so the CLI's OBJ loader (tobj, which
    re-indexes by first reference) and this file agree on vertex indices (needed to read `features --dump`)."""
    order = np.unique(F.ravel(), return_index=True)
    first = np.full(len(V), np.iinfo(np.int64).max)
    first[order[0]] = order[1]
    perm = np.argsort(first, kind="stable")[: len(order[0])]
    remap = np.empty(len(V), np.int64)
    remap[perm] = np.arange(len(perm))
    V, F = V[perm], remap[F]
    with open(path, "w") as f:
        f.write("".join(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in V))
        f.write("".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in F))


def load_obj(path):
    V, F = [], []
    with open(path) as f:
        for line in f:
            if line.startswith("v "):
                V.append([float(t) for t in line.split()[1:4]])
            elif line.startswith("f "):
                F.append([int(t.split("/")[0]) - 1 for t in line.split()[1:4]])
    return np.array(V), np.array(F, dtype=np.int64)


_CORNERS = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1)]
_CEDGES = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]


def surface_nets(f, origin, h):
    """Naive surface nets on a scalar grid f (<0 inside). Returns (V, F) oriented outward.
    The vertex of a cell is the mean of its edge crossings, so creases come out rounded by ~1 voxel even unblurred."""
    n0, n1, n2 = f.shape
    sub = lambda a, di, dj, dk: a[di:n0 - 1 + di, dj:n1 - 1 + dj, dk:n2 - 1 + dk]
    ins = f < 0
    code = np.zeros((n0 - 1, n1 - 1, n2 - 1), np.uint16)
    for b, (di, dj, dk) in enumerate(_CORNERS):
        code |= sub(ins, di, dj, dk).astype(np.uint16) << b
    active = (code != 0) & (code != 255)
    cid = -np.ones(code.shape, np.int64)
    ii, jj, kk = np.nonzero(active)
    cid[ii, jj, kk] = np.arange(len(ii))
    acc = np.zeros((len(ii), 3))
    cnt = np.zeros(len(ii))
    base = np.stack([ii, jj, kk], 1).astype(float)
    for a, b in _CEDGES:
        ca, cb = np.array(_CORNERS[a]), np.array(_CORNERS[b])
        fa = sub(f, *ca)[ii, jj, kk]
        fb = sub(f, *cb)[ii, jj, kk]
        cr = (fa < 0) != (fb < 0)
        t = np.where(cr, fa / np.where(cr, fa - fb, 1.0), 0.0)
        p = base + ca + t[:, None] * (cb - ca)
        acc += p * cr[:, None]
        cnt += cr
    V = origin + h * acc / cnt[:, None]
    quads = []
    # grid edges along axis ax at grid point g; the 4 cells around it; orientation by the sign at the start point
    for ax in range(3):
        o1, o2 = (ax + 1) % 3, (ax + 2) % 3
        sl = [slice(None)] * 3
        sl[ax] = slice(0, -1)
        s0 = ins[tuple(sl)]
        sl[ax] = slice(1, None)
        s1 = ins[tuple(sl)]
        ch = s0 != s1
        g = np.stack(np.nonzero(ch), 1)
        keep = (g[:, o1] >= 1) & (g[:, o1] <= f.shape[o1] - 2) & (g[:, o2] >= 1) & (g[:, o2] <= f.shape[o2] - 2)
        g = g[keep]
        start_inside = s0[tuple(g.T)]
        cells = []
        for d1, d2 in [(-1, -1), (0, -1), (0, 0), (-1, 0)]:
            c = g.copy()
            c[:, o1] += d1
            c[:, o2] += d2
            cells.append(cid[c[:, 0], c[:, 1], c[:, 2]])
        q = np.stack(cells, 1)
        q[~start_inside] = q[~start_inside][:, ::-1]
        quads.append(q[(q >= 0).all(1)])
    Q = np.concatenate(quads)
    d02 = np.linalg.norm(V[Q[:, 0]] - V[Q[:, 2]], axis=1)
    d13 = np.linalg.norm(V[Q[:, 1]] - V[Q[:, 3]], axis=1)
    a = d02 <= d13
    F = np.concatenate([Q[a][:, [0, 1, 2]], Q[a][:, [0, 2, 3]], Q[~a][:, [0, 1, 3]], Q[~a][:, [1, 2, 3]]])
    used = np.unique(F)
    remap = -np.ones(len(V), np.int64)
    remap[used] = np.arange(len(used))
    return V[used], remap[F]


# ---------------------------------------------------------------- mesh topology

def face_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    a = np.linalg.norm(n, axis=1)
    return n / np.maximum(a, 1e-30)[:, None], 0.5 * a


def signed_volume(V, F):
    return np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6.0


def edge_faces(F):
    """Unique undirected edges (E,2) and, per edge, the list of incident faces (as a CSR-ish pair of arrays)."""
    fe = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    fe.sort(1)
    fid = np.tile(np.arange(len(F)), 3)
    E, inv = np.unique(fe, axis=0, return_inverse=True)
    inv = inv.ravel()
    return E, inv, fid


def segment_regions(V, F, feat_edges):
    """Faces connected across non-feature manifold edges -> region label per face."""
    E, inv, fid = edge_faces(F)
    key = E[:, 0] * (len(V) + 1) + E[:, 1]
    fk = np.sort(feat_edges, 1)
    fkey = fk[:, 0] * (len(V) + 1) + fk[:, 1]
    is_feat = np.isin(key, fkey)
    order = np.argsort(inv, kind="stable")
    inv_s, fid_s = inv[order], fid[order]
    cnt = np.bincount(inv_s, minlength=len(E))
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    two = np.nonzero((cnt == 2) & ~is_feat)[0]
    a = fid_s[start[two]]
    b = fid_s[start[two] + 1]
    A = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(F), len(F)))
    _, lab = connected_components(A, directed=False)
    # boundary edges between regions (manifold edges only)
    two_all = np.nonzero(cnt == 2)[0]
    fa = fid_s[start[two_all]]
    fb = fid_s[start[two_all] + 1]
    bmask = lab[fa] != lab[fb]
    return lab, E[two_all[bmask]], fa[bmask], fb[bmask]


def walk_cycles(edges, split_at_junctions=False):
    """Chain an undirected edge list into polylines. Returns list of (vertex list, closed bool).
    split_at_junctions: chains end at vertices of degree != 2 (feature-curve chaining); otherwise walk through them."""
    from collections import defaultdict
    adj = defaultdict(list)
    for i, (a, b) in enumerate(edges):
        adj[a].append((b, i))
        adj[b].append((a, i))
    used = np.zeros(len(edges), bool)
    deg = {v: len(n) for v, n in adj.items()}
    out = []

    def walk(v0, e0):
        path = [v0]
        v, e = v0, e0
        while True:
            used[e] = True
            a, b = edges[e]
            w = b if a == v else a
            path.append(w)
            if w == v0:
                return path[:-1], True
            if split_at_junctions and deg[w] != 2:
                return path, False
            nxt = [(x, j) for x, j in adj[w] if not used[j]]
            if not nxt:
                return path, False
            v, e = w, nxt[0][1]

    starts = [v for v in adj if deg[v] != 2] if split_at_junctions else []
    for v in starts:
        for _, e in adj[v]:
            if not used[e]:
                out.append(walk(v, e))
    for e in range(len(edges)):
        if not used[e]:
            out.append(walk(edges[e][0], e))
    return out


# ---------------------------------------------------------------- polylines, planes, 2D

def resample(P, n, closed=True):
    P = np.asarray(P, float)
    Q = np.vstack([P, P[:1]]) if closed else P
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] <= 0:
        return np.repeat(P[:1], n, 0)
    t = np.linspace(0, s[-1], n, endpoint=not closed)
    return np.stack([np.interp(t, s, Q[:, k]) for k in range(Q.shape[1])], 1)


def poly_length(P, closed=True):
    Q = np.vstack([P, P[:1]]) if closed else P
    return float(np.linalg.norm(np.diff(Q, axis=0), axis=1).sum())


def fit_plane(P):
    c = P.mean(0)
    _, s, vt = np.linalg.svd(P - c, full_matrices=False)
    n = vt[2]
    return c, n, vt[0], np.cross(n, vt[0])


def plane_frame(n):
    n = n / np.linalg.norm(n)
    a = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(n, a)
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)


def diameter(P):
    P = P[:: max(1, len(P) // 200)]
    return float(np.max(np.linalg.norm(P[:, None] - P[None], axis=2)))


def hausdorff(A, B, q=100):
    """Symmetric Hausdorff distance; q < 100 gives the robust q-th percentile variant (H95 with q=95)."""
    da, _ = cKDTree(B).query(A)
    db, _ = cKDTree(A).query(B)
    return float(max(np.percentile(da, q), np.percentile(db, q)))


def point_in_poly(px, py, poly):
    """Even-odd rule, vectorised over points. poly (K,2)."""
    inside = np.zeros(px.shape, bool)
    x0, y0 = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    for a, b, c, d in zip(x0, y0, x1, y1):
        cond = (b > py) != (d > py)
        with np.errstate(divide="ignore", invalid="ignore"):
            xi = a + (py - b) * (c - a) / (d - b)
        inside ^= cond & (px < xi)
    return inside


def interior_point(poly2):
    """A point well inside a 2D polygon (approx. pole of inaccessibility on a 24x24 grid)."""
    lo, hi = poly2.min(0), poly2.max(0)
    g = np.stack(np.meshgrid(np.linspace(lo[0], hi[0], 26)[1:-1], np.linspace(lo[1], hi[1], 26)[1:-1]), -1).reshape(-1, 2)
    ins = point_in_poly(g[:, 0], g[:, 1], poly2)
    if not ins.any():
        return poly2.mean(0), 0.0
    g = g[ins]
    d, _ = cKDTree(resample(poly2, 400)).query(g)
    return g[np.argmax(d)], float(d.max())


# ---------------------------------------------------------------- inside test, slicing

def winding_number(V, F, Q, chunk=16):
    """Generalized winding number (Jacobson 2013, solid-angle sum). Robust to nested shells (double shell -> 2)."""
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    out = np.zeros(len(Q))
    for s in range(0, len(Q), chunk):
        q = Q[s:s + chunk, None, :]
        a, b, c = A[None] - q, B[None] - q, C[None] - q
        la, lb, lc = (np.linalg.norm(x, axis=2) for x in (a, b, c))
        num = np.einsum("mfi,mfi->mf", a, np.cross(b, c))
        den = la * lb * lc + np.einsum("mfi,mfi->mf", a, b) * lc + np.einsum("mfi,mfi->mf", b, c) * la + np.einsum("mfi,mfi->mf", c, a) * lb
        out[s:s + chunk] = (2 * np.arctan2(num, den)).sum(1) / (4 * np.pi)
    return out


def slice_points(V, F, p0, n):
    """Intersection points of the mesh with the plane (p0, n): one point per crossed triangle edge (dense polyline samples)."""
    s = (V - p0) @ n
    sf = s[F]
    cross = (sf.min(1) < 0) & (sf.max(1) > 0)
    Fc = F[cross]
    pts = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        a, b = Fc[:, i], Fc[:, j]
        sa, sb = s[a], s[b]
        m = (sa < 0) != (sb < 0)
        t = sa[m] / (sa[m] - sb[m])
        pts.append(V[a[m]] + t[:, None] * (V[b[m]] - V[a[m]]))
    return np.concatenate(pts) if pts else np.zeros((0, 3))


# ---------------------------------------------------------------- solids (for IoU / explained volume)

def solid_occupancy(spec, P):
    t = spec["type"]
    if t == "box":
        R = np.array(spec["R"])  # columns = box axes
        q = (P - np.array(spec["c"])) @ R
        return (np.abs(q) <= np.array(spec["half"])).all(1)
    if t == "cyl":
        a = np.array(spec["axis"]) / np.linalg.norm(spec["axis"])
        d = P - np.array(spec["c"])
        h = d @ a
        rho = np.linalg.norm(d - h[:, None] * a, axis=1)
        return (h >= spec["h0"]) & (h <= spec["h1"]) & (rho <= spec["r"])
    if t == "cone":
        a = np.array(spec["axis"]) / np.linalg.norm(spec["axis"])
        d = P - np.array(spec["c"])
        h = d @ a
        rho = np.linalg.norm(d - h[:, None] * a, axis=1)
        return (h >= spec["h0"]) & (h <= spec["h1"]) & (rho <= spec["alpha"] * h + spec["beta"])
    if t == "sphere":
        return np.linalg.norm(P - np.array(spec["c"]), axis=1) <= spec["r"]
    if t == "extrusion":
        o, u, v, w = (np.array(spec[k]) for k in ("origin", "u", "v", "w"))
        d = P - o
        h = d @ w
        m = (h >= 0) & (h <= spec["depth"])
        out = np.zeros(len(P), bool)
        idx = np.nonzero(m)[0]
        if len(idx):
            poly = np.array(spec["poly"])
            out[idx] = point_in_poly(d[idx] @ u, d[idx] @ v, poly)
        return out
    raise ValueError(t)


def grid_points(n=72, lo=-1.1, hi=1.1):
    x = np.linspace(lo, hi, n)
    return np.stack(np.meshgrid(x, x, x, indexing="ij"), -1).reshape(-1, 3)


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


# ---------------------------------------------------------------- denoising (spike pre-step before CLI features)

def bilateral_denoise(V, F, h, radius_vox=2.5, sigma_r=0.35, normal_iters=6, vertex_iters=12):
    """Bilateral normal filtering (Zheng et al. 2011 style) + vertex update from filtered normals (Sun et al. 2007).
    Crease-preserving: the range kernel on normal difference keeps the two sides of a crease apart."""
    from scipy.sparse import csr_matrix
    n, area = face_normals(V, F)
    c = V[F].mean(1)
    pairs = cKDTree(c).query_pairs(radius_vox * h, output_type="ndarray")
    i = np.concatenate([pairs[:, 0], pairs[:, 1], np.arange(len(F))])
    j = np.concatenate([pairs[:, 1], pairs[:, 0], np.arange(len(F))])
    ws = np.exp(-np.sum((c[i] - c[j]) ** 2, 1) / (2 * (radius_vox * h / 2) ** 2)) * area[j]
    for _ in range(normal_iters):
        wr = np.exp(-np.sum((n[i] - n[j]) ** 2, 1) / (2 * sigma_r ** 2))
        W = csr_matrix((ws * wr, (i, j)), shape=(len(F), len(F)))
        n = W @ n
        n /= np.linalg.norm(n, axis=1, keepdims=True)
    V = V.copy()
    vf = csr_matrix((np.ones(3 * len(F)), (F.ravel(), np.repeat(np.arange(len(F)), 3))), shape=(len(V), len(F)))
    deg = np.asarray(vf.sum(1)).ravel()
    for _ in range(vertex_iters):
        c = V[F].mean(1)
        # per (vertex, face) incidence: n_f (n_f . (c_f - v))
        acc = np.zeros_like(V)
        for k in range(3):
            v = F[:, k]
            d = np.einsum("ij,ij->i", n, c - V[v])
            np.add.at(acc, v, n * d[:, None])
        V += acc / deg[:, None]
    return V


def face_pairs(F):
    """Pairs of faces sharing a manifold edge, with that edge."""
    E, inv, fid = edge_faces(F)
    order = np.argsort(inv, kind="stable")
    inv_s, fid_s = inv[order], fid[order]
    cnt = np.bincount(inv_s, minlength=len(E))
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    two = np.nonzero(cnt == 2)[0]
    return fid_s[start[two]], fid_s[start[two] + 1], E[two]


def segment_closed(V, F, feat_edges, area, k_rings=2, min_rel=0.002):
    """Gap-tolerant segmentation: feature vertices dilated by k rings form a wall; non-wall faces are flood-filled;
    components below min_rel of the area and wall faces are then re-attached to the neighbouring region (BFS label
    propagation). A morphological closing of the crease band: gaps up to ~2k edges no longer leak."""
    from scipy.sparse import coo_matrix as _coo
    nv = len(V)
    E, _, _ = edge_faces(F)
    A = _coo((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(nv, nv)).tocsr()
    mark = np.zeros(nv, bool)
    mark[np.unique(feat_edges)] = True
    for _ in range(k_rings):
        mark = mark | (A @ mark.astype(np.float64) > 0)
    wall = mark[F].any(1)
    fa, fb, _ = face_pairs(F)
    m = ~wall[fa] & ~wall[fb]
    G = _coo((np.ones(m.sum()), (fa[m], fb[m])), shape=(len(F), len(F)))
    _, lab = connected_components(G, directed=False)
    lab = lab.astype(np.int64)
    if wall.all():  # crease band covers every face (e.g. raw noisy input): no seeds, one region
        wall = np.zeros(len(F), bool)
        lab[:] = 0
    lab[wall] = -1
    ar = np.bincount(lab[lab >= 0], weights=area[lab >= 0])
    small = ar < min_rel * area.sum()
    lab[(lab >= 0) & small[np.maximum(lab, 0)]] = -1
    for _ in range(10000):
        un = lab < 0
        if not un.any():
            break
        s1 = (lab[fa] >= 0) & un[fb]
        s2 = (lab[fb] >= 0) & un[fa]
        if not (s1.any() or s2.any()):
            break
        lab[fb[s1]] = lab[fa[s1]]
        lab[fa[s2]] = lab[fb[s2]]
    _, lab = np.unique(lab, return_inverse=True)
    lab = lab.ravel()
    bm = lab[fa] != lab[fb]
    _, _, Ep = face_pairs(F)
    return lab, Ep[bm], fa[bm], fb[bm]
