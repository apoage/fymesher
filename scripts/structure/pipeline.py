"""FYM-S1 steps 2-5 (blind: never reads the ground truth). One mesh in, one JSON of detections out.

  2 feature curves : [bilateral denoise] -> `fymesher features --mode voting --dump` -> chain edges into curves
  3 loops          : (a) region-boundary loops (faces flood-filled across non-feature edges), (b) shortest cycles on
                     the curve junction graph; plane fit -> planar loops
  4 primitives     : per region least-squares plane / sphere / cylinder / cone (+ Efficient-RANSAC-lite fallback on
                     regions no single model explains), then box assembly from 3 orthogonal antiparallel plane pairs
  5 profile casting: each planar loop -> inward side(s) by winding number -> candidate far loops on parallel planes,
                     2D Hausdorff of the projected loops, sweep check (mesh slices at 8 intermediate depths must
                     contain the profile); open sweeps for loops with no far partner; template profiles (circle /
                     square / hexagon / triangle) on PCA slices for amorphous shapes
The extrusion decision is deferred: all candidate pairs with their scores are stored so evaluate.py can sweep tol.

usage: python scripts/spikes/structure/pipeline.py <mesh.obj> [--no-denoise] [--rings 4] [--out file.json]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
from common import (bilateral_denoise, diameter, face_normals, find_cli, fit_plane, hausdorff, interior_point,  # noqa: E402
                    load_obj, out_dir, plane_frame, poly_length, resample, run_features, save_obj,
                    segment_regions, slice_points, walk_cycles, winding_number)

SEED = 1234
CFG = dict(denoise=True, dn=(2.5, 0.35, 6, 12), rings=4, min_region_rel=0.002, plane_rel=0.03, thin=0.06,
           max_pair_rel=0.25, n_slices=8, ransac_iters=250, k_rings=3, merge=True, refine=True, split=True)


# ---------------------------------------------------------------- step 2

def feature_curves(V, E, h):
    chains = walk_cycles([tuple(e) for e in E], split_at_junctions=True)
    curves = []
    for vs, closed in chains:
        P = V[vs]
        L = poly_length(P, closed)
        curves.append({"v": vs, "closed": closed, "length": L})
    return curves


# ---------------------------------------------------------------- step 3

def smooth_loop(P, h, passes=3, win=7):
    """Circular moving average: removes the mesh-edge zigzag of region boundaries (arc-length resampled first)."""
    R = resample(P, max(32, int(poly_length(P) / h)))
    k = np.ones(win) / win
    for _ in range(passes):
        R = np.stack([np.convolve(np.r_[R[-win:, j], R[:, j], R[:win, j]], k, "same")[win:-win] for j in range(3)], 1)
    return R


def planar_info(P, h):
    R = resample(P, 256)
    c, n, _, _ = fit_plane(R)
    d = diameter(R)
    res = np.percentile(np.abs((R - c) @ n), 90)
    _, s, _ = np.linalg.svd(R - c, full_matrices=False)
    return {"c": c.tolist(), "n": n.tolist(), "diam": d, "planarity": float(res / max(d, 1e-9)),
            "thin": float(s[1] / max(s[0], 1e-12)), "length": poly_length(P)}


def _wall_faces(V, F, E, k):
    from scipy.sparse import coo_matrix as _coo
    from common import edge_faces
    Ee, _, _ = edge_faces(F)
    nv = len(V)
    A = _coo((np.ones(2 * len(Ee)), (np.r_[Ee[:, 0], Ee[:, 1]], np.r_[Ee[:, 1], Ee[:, 0]])), shape=(nv, nv)).tocsr()
    mark = np.zeros(nv, bool)
    mark[np.unique(E)] = True
    for _ in range(k):
        mark = mark | (A @ mark.astype(np.float64) > 0)
    return mark[F].any(1)


def merge_regions(V, F, lab, fa, fb, h, size, cen, fn, area):
    """Region merging: adjacent regions whose union is still explained by one primitive (plane / sphere / cylinder /
    cone, same test as step 4) are merged, longest shared boundary first, until nothing merges (removes the splits
    that noise-induced spurious feature lines cause)."""
    tau = 1.0 * h
    lab = lab.copy()
    while True:
        a, b = lab[fa], lab[fb]
        m = a != b
        if not m.any():
            break
        pa, pb = np.minimum(a[m], b[m]), np.maximum(a[m], b[m])
        key, cnt = np.unique(np.stack([pa, pb], 1), axis=0, return_counts=True)
        merged = False
        for (r1, r2) in key[np.argsort(-cnt, kind="stable")]:
            f = np.nonzero((lab == r1) | (lab == r2))[0]
            ch = choose(fit_all(cen[f], fn[f]), tau, size)
            if ch is None:
                continue
            g1, g2 = np.nonzero(lab == r1)[0], np.nonzero(lab == r2)[0]
            big = g1 if len(g1) >= len(g2) else g2
            own = choose(fit_all(cen[big], fn[big]), tau, size) if len(big) >= 30 else None
            if own is not None and own[0] != ch[0]:
                continue  # e.g. two planes must merge into a plane, not into a cylinder
            if all((_model_dist(ch[0], ch[1], cen[g], fn[g]) < 2 * tau).mean() >= 0.85 for g in (g1, g2)):
                lab[lab == r2] = r1
                merged = True
                break
        if not merged:
            break
    _, lab = np.unique(lab, return_inverse=True)
    return lab.ravel()


def _model_dist(t, p, X, N):
    """Pure geometric distance to a model (no normal term)."""
    return model_residual(t, p, X, N, 0.0)


def model_residual(t, p, X, N, h):
    """Distance of points to a fitted model + a normal-disagreement term (in units of 4h)."""
    if t == "plane":
        return np.abs((X - p["c"]) @ p["n"]) + 4 * h * (1 - np.abs(N @ p["n"]))
    if t == "sphere":
        d = X - p["c"]
        dl = np.linalg.norm(d, axis=1)
        return np.abs(dl - p["r"]) + 4 * h * (1 - np.abs(np.einsum("ij,ij->i", d, N)) / np.maximum(dl, 1e-12))
    a = p["axis"]
    d = X - p["c"]
    hh = d @ a
    radial = d - np.outer(hh, a)
    rho = np.linalg.norm(radial, axis=1)
    if t == "cyl":
        nm = radial / np.maximum(rho, 1e-12)[:, None]
        return np.abs(rho - p["r"]) + 4 * h * (1 - np.abs(np.einsum("ij,ij->i", nm, N)))
    al, be = p["alpha"], p["beta"]
    return np.abs(rho - (al * hh + be)) / np.sqrt(1 + al * al)


def refine_boundaries(lab, F, cen, fn, h, size, wall, rounds=40, outer=2):
    for _ in range(outer):
        lab = _refine_once(lab, F, cen, fn, h, size, np.ones(len(lab), bool), rounds)
    return lab


def _refine_once(lab, F, cen, fn, h, size, wall, rounds):
    """VSA-like boundary snapping: faces in the crease band take the label of the adjacent region whose primitive fits
    them best (candidates = own + edge neighbours' labels), so loops follow the true crease, not the BFS front."""
    from common import face_pairs
    fa, fb, _ = face_pairs(F)
    nreg = lab.max() + 1
    models = {}
    for r in range(nreg):
        f = np.nonzero(lab == r)[0]
        f = f[~wall[f]] if (~wall[f]).sum() >= 30 else f
        if len(f) < 30:
            continue
        ch = choose(fit_all(cen[f], fn[f]), 1.0 * h, size)
        if ch:
            models[r] = (ch[0], ch[1])
    W = np.nonzero(wall)[0]
    if not len(W) or not models:
        return lab
    R = np.full((len(W), nreg), np.inf)
    for r, (t, p) in models.items():
        R[:, r] = model_residual(t, p, cen[W], fn[W], h)
    pos = -np.ones(len(lab), np.int64)
    pos[W] = np.arange(len(W))
    nb = [[] for _ in range(3)]
    # neighbour table (3 per face; -1 if boundary)
    NB = -np.ones((len(lab), 3), np.int64)
    fill = np.zeros(len(lab), np.int64)
    for x, y in ((fa, fb), (fb, fa)):
        for i in range(len(x)):
            pass
    order = np.argsort(np.r_[fa, fb], kind="stable")
    src = np.r_[fa, fb][order]
    dst = np.r_[fb, fa][order]
    cnt = np.bincount(src, minlength=len(lab))
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    for k in range(3):
        ok = cnt > k
        NB[ok, k] = dst[start[ok] + k]
    lab = lab.copy()
    for _ in range(rounds):
        cand = np.c_[lab[W], np.where(NB[W] >= 0, lab[np.maximum(NB[W], 0)], lab[W][:, None])]
        cost = np.take_along_axis(R, cand, 1)
        own = R[np.arange(len(W)), lab[W]]
        best = cand[np.arange(len(W)), np.argmin(cost, 1)]
        better = np.min(cost, 1) < own - 1e-12
        if not better.any():
            break
        lab[W[better]] = best[better]
    return lab


def propagate(lab, fa, fb):
    for _ in range(100000):
        un = lab < 0
        if not un.any():
            break
        s1 = (lab[fa] >= 0) & un[fb]
        s2 = (lab[fb] >= 0) & un[fa]
        if not (s1.any() or s2.any()):
            break
        lab[fb[s1]] = lab[fa[s1]]
        lab[fa[s2]] = lab[fb[s2]]
    return lab


def split_unexplained(lab, cen, fn, h, size, rng, fa, fb, iters):
    """Regions no single primitive explains (feature-line gaps let two faces leak together) are partitioned by
    RANSAC (connected inlier sets); leftovers re-attach to a neighbour."""
    lab = lab.copy()
    nxt = lab.max() + 1
    for r in range(lab.max() + 1):
        fids = np.nonzero(lab == r)[0]
        if len(fids) < 200 or choose(fit_all(cen[fids], fn[fids]), 1.0 * h, size) is not None:
            continue
        loc = -np.ones(len(lab), np.int64)
        loc[fids] = np.arange(len(fids))
        m = (loc[fa] >= 0) & (loc[fb] >= 0)
        found = ransac(cen[fids], fn[fids], 1.0 * h, rng, iters, max(150, int(0.05 * len(fids))), (loc[fa[m]], loc[fb[m]]), size)
        if not found:
            continue
        lab[fids] = -1
        for f in found:
            lab[fids[f["sel"]]] = nxt
            nxt += 1
    lab = propagate(lab, fa, fb)
    lab[lab < 0] = nxt
    _, lab = np.unique(lab, return_inverse=True)
    return lab.ravel()


def directed_boundary_loops(F, lab, r):
    """Boundary cycles of region r from directed half-edges (region on the left): outer boundary and holes stay
    separate cycles; at a pinch vertex the first unused outgoing half-edge is taken."""
    fr = F[lab == r]
    he = np.concatenate([fr[:, [0, 1]], fr[:, [1, 2]], fr[:, [2, 0]]])
    key = he[:, 0] * (F.max() + 1) + he[:, 1]
    rkey = he[:, 1] * (F.max() + 1) + he[:, 0]
    bnd = he[~np.isin(rkey, key)]
    from collections import defaultdict
    out_e = defaultdict(list)
    for i, (a, b) in enumerate(bnd):
        out_e[a].append(i)
    used = np.zeros(len(bnd), bool)
    res = []
    for i0 in range(len(bnd)):
        if used[i0]:
            continue
        cyc = [bnd[i0][0]]
        i = i0
        closed = False
        while True:
            used[i] = True
            b = bnd[i][1]
            if b == cyc[0]:
                closed = True
                break
            cyc.append(b)
            nxt = [j for j in out_e[b] if not used[j]]
            if not nxt:
                break
            i = nxt[0]
        res.append((cyc, closed))
    return res


def region_loops(V, F, E, area, h, cfg, rng=None):
    from common import segment_closed
    lab, bE, fa, fb = segment_closed(V, F, E, area, cfg["k_rings"], cfg["min_region_rel"])
    from common import face_pairs as _fp
    fa, fb, _ = _fp(F)  # all manifold face pairs (merge / split / propagation need full adjacency)
    fn, _ = face_normals(V, F)
    cen = V[F].mean(1)
    size = float(np.linalg.norm(V.max(0) - V.min(0)))
    n_before = int(lab.max() + 1)
    if cfg["merge"]:
        lab = merge_regions(V, F, lab, fa, fb, h, size, cen, fn, area)
    if cfg["split"]:
        lab = split_unexplained(lab, cen, fn, h, size, rng if rng is not None else np.random.default_rng(SEED), fa, fb, cfg["ransac_iters"])
        lab = merge_regions(V, F, lab, fa, fb, h, size, cen, fn, area)
    if cfg["refine"]:
        wall = _wall_faces(V, F, E, cfg["k_rings"] + 1)
        lab = refine_boundaries(lab, F, cen, fn, h, size, wall)
    from common import face_pairs
    fa, fb, Ep = face_pairs(F)
    models = {}
    for r in range(lab.max() + 1):
        f = np.nonzero(lab == r)[0]
        if len(f) >= 30:
            ch = choose(fit_all(cen[f], fn[f]), 1.0 * h, size)
            if ch:
                models[r] = ch
    bm = lab[fa] != lab[fb]
    bE, fa, fb = Ep[bm], fa[bm], fb[bm]
    nreg = lab.max() + 1
    rarea = np.bincount(lab, weights=area, minlength=nreg)
    sig = np.arange(nreg)
    loops = []
    for r in sig:  # also regions with no neighbour: an isolated open sheet still has a rim (closed ones yield [])
        for vs, closed in directed_boundary_loops(F, lab, r):
            if closed and len(vs) >= 8:
                pl = models.get(int(r))
                pl = (pl[1]["c"], pl[1]["n"]) if pl is not None and pl[0] == "plane" else None
                loops.append({"pts": V[vs], "region": int(r), "src": "region", "plane": pl})
    # band-thinned feature curves = boundaries between each pair of adjacent regions
    pair_curves = []
    a, b = np.minimum(lab[fa], lab[fb]), np.maximum(lab[fa], lab[fb])
    for (r1, r2) in np.unique(np.stack([a, b], 1), axis=0):
        m = (a == r1) & (b == r2)
        for vs, closed in walk_cycles([tuple(e) for e in bE[m]], split_at_junctions=True):
            P = V[vs]
            pair_curves.append({"v": vs, "closed": closed, "length": poly_length(P, closed), "regions": (int(r1), int(r2))})
    return lab, rarea, sig, loops, pair_curves, n_before, models


def graph_loops(V, curves, h):
    """Shortest cycle through each chain of the junction graph (+ closed chains). Junctions within 3h are merged."""
    loops = [{"pts": V[c["v"]], "src": "graph"} for c in curves if c["closed"] and len(c["v"]) >= 8]
    opens = [c for c in curves if not c["closed"]]
    if not opens:
        return loops, 0
    ends = np.array([[c["v"][0], c["v"][-1]] for c in opens])
    pts = V[ends.ravel()]
    # cluster endpoints
    parent = np.arange(len(pts))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in cKDTree(pts).query_pairs(3 * h):
        parent[find(i)] = find(j)
    roots = np.array([find(i) for i in range(len(pts))])
    _, node = np.unique(roots, return_inverse=True)
    node = node.reshape(-1, 2)
    nn = node.max() + 1
    lens = np.array([c["length"] for c in opens])
    keep = (node[:, 0] != node[:, 1]) | (lens > 6 * h)
    rank = int(keep.sum() - nn + 1)  # cycle-space dimension if connected (approx; components ignored)
    idx = np.nonzero(keep)[0]
    seen = set()
    for e in idx:
        a, b = node[e]
        if a == b:
            loops.append({"pts": V[opens[e]["v"]], "src": "graph"})
            continue
        others = idx[idx != e]
        W = {}
        for o in others:
            p, q = node[o]
            if p == q:
                continue
            k = (min(p, q), max(p, q))
            if k not in W or lens[o] < lens[W[k]]:
                W[k] = o
        if not W:
            continue
        rows, cols, w, ids = [], [], [], []
        for (p, q), o in W.items():
            rows += [p, q]
            cols += [q, p]
            w += [lens[o]] * 2
        G = csr_matrix((w, (rows, cols)), shape=(nn, nn))
        dist, pred = dijkstra(G, indices=b, return_predecessors=True)
        if not np.isfinite(dist[a]):
            continue
        path = [a]
        while path[-1] != b:
            path.append(pred[path[-1]])
        # path a -> ... -> b over nodes; assemble the polyline b->a via chain e, then a->b via path chains
        seq = list(opens[e]["v"]) if node[e][0] == b else list(opens[e]["v"])[::-1]
        cyc_ids = [e]
        for p, q in zip(path[:-1], path[1:]):
            o = W[(min(p, q), max(p, q))]
            cyc_ids.append(o)
            vs = list(opens[o]["v"])
            seq += vs if node[o][0] == p else vs[::-1]
        key = frozenset(cyc_ids)
        if key in seen:
            continue
        seen.add(key)
        loops.append({"pts": V[seq], "src": "graph"})
    return loops, rank


def planar_loops(loops, h, cfg):
    out = []
    for L in loops:
        L = dict(L, pts=smooth_loop(L["pts"], h))
        info = planar_info(L["pts"], h)
        if L.get("plane") is not None:
            # loop on a planar region: the region's plane (fit on thousands of faces) is far more accurate than the
            # loop's own fit; project onto it
            c0, n0 = (np.asarray(x) for x in L["plane"])
            P = L["pts"] - np.outer((L["pts"] - c0) @ n0, n0)
            info = dict(info, c=P.mean(0).tolist(), n=n0.tolist())
            L = dict(L, pts=P)
        if info["planarity"] <= cfg["plane_rel"] and info["thin"] >= cfg["thin"] and info["diam"] >= 8 * h:
            out.append(dict(L, **info))
    # dedupe (same loop seen from two regions / both methods)
    keep = []
    for L in sorted(out, key=lambda x: -x["length"]):
        R = resample(L["pts"], 128)
        dup = False
        for K in keep:
            if np.linalg.norm(np.array(L["c"]) - np.array(K["c"])) < 0.08 * K["diam"] and abs(np.dot(L["n"], K["n"])) > 0.97:
                if hausdorff(R, K["_r"], 80) < max(0.05 * K["diam"], 3 * h):
                    dup = True
                    K["srcs"].add(L["src"])
                    break
        if not dup:
            keep.append(dict(L, _r=R, srcs={L["src"]}))
    return keep


# ---------------------------------------------------------------- step 4

def closest_point_to_lines(X, N, fix_axis=None):
    I = np.eye(3)
    A = len(X) * I - N.T @ N
    b = X.sum(0) - N.T @ np.einsum("ij,ij->i", N, X)
    if fix_axis is not None:
        A = A + len(X) * np.outer(fix_axis, fix_axis)
    return np.linalg.lstsq(A, b, rcond=None)[0]


def fit_all(X, N):
    """Least-squares plane / sphere / cylinder / cone on points with normals. Returns {type: (params, residuals)}."""
    out = {}
    c = X.mean(0)
    _, _, vt = np.linalg.svd(X - c, full_matrices=False)
    n = vt[2]
    if np.dot(n, N.mean(0)) < 0:
        n = -n
    out["plane"] = ({"c": c, "n": n}, np.abs((X - c) @ n))
    cs = closest_point_to_lines(X, N)
    rs = np.linalg.norm(X - cs, axis=1)
    r = np.median(rs)
    out["sphere"] = ({"c": cs, "r": r}, np.abs(rs - r))
    Nc = N - N.mean(0)
    w, U = np.linalg.eigh(Nc.T @ Nc)
    a = U[:, 0]
    p0 = closest_point_to_lines(X - np.outer(X @ a, a), N - np.outer(N @ a, a), fix_axis=a)
    d = X - p0
    hh = d @ a
    rho = np.linalg.norm(d - np.outer(hh, a), axis=1)
    rc = np.median(rho)
    out["cyl"] = ({"c": p0, "axis": a, "r": rc, "h0": float(np.percentile(hh, 1)), "h1": float(np.percentile(hh, 99))}, np.abs(rho - rc))
    A = np.c_[hh, np.ones_like(hh)]
    al, be = np.linalg.lstsq(A, rho, rcond=None)[0]
    out["cone"] = ({"c": p0, "axis": a, "alpha": al, "beta": be, "h0": float(np.percentile(hh, 1)), "h1": float(np.percentile(hh, 99))},
                   np.abs(rho - (al * hh + be)) / np.sqrt(1 + al * al))
    return out


def choose(fits, tau, size, min_frac=0.85):
    for t in ("plane", "sphere", "cyl", "cone"):
        p, res = fits[t]
        frac = float((res < 2 * tau).mean())
        if frac < min_frac:
            continue
        if t == "sphere" and (p["r"] > 2.5 * size or p["r"] < 5 * tau):
            continue
        if t == "cyl" and (p["r"] > 2.5 * size or p["r"] < 5 * tau):  # r < 5 voxels = a rounded crease band
            continue
        if t == "cone" and (abs(p["alpha"]) < 0.05 or abs(p["alpha"]) > 5):
            continue
        return t, p, frac, float(np.sqrt(np.mean(res ** 2)))
    return None


def _largest_cc(mask, adj):
    from scipy.sparse import coo_matrix as _coo
    from scipy.sparse.csgraph import connected_components as _cc
    a, b = adj
    m = mask[a] & mask[b]
    n = len(mask)
    G = _coo((np.ones(m.sum()), (a[m], b[m])), shape=(n, n))
    _, lab = _cc(G, directed=False)
    lab = np.where(mask, lab, -1)
    if not mask.any():
        return mask
    big = np.bincount(lab[mask]).argmax()
    return lab == big


def ransac(X, N, tau, rng, iters, min_support, adj, size):
    """Efficient-RANSAC-lite (Schnabel 2007): minimal sets with normals, score = largest connected inlier component,
    a plane wins ties within 15 % (simplest model first). No octree sampling."""
    found = []
    alive = np.ones(len(X), bool)
    cosn = np.cos(np.radians(20))
    for _ in range(12):
        idx = np.nonzero(alive)[0]
        if len(idx) < min_support:
            break
        Xa, Na = X[idx], N[idx]
        best = (0, None, None)
        for _ in range(iters):
            i, j = rng.integers(0, len(idx), 2)
            # plane
            res = np.abs((Xa - Xa[i]) @ Na[i])
            inl = (res < 2 * tau) & (Na @ Na[i] > cosn)
            if inl.sum() > best[0]:
                best = (inl.sum(), "plane", inl)
            # sphere: closest point of the two normal lines
            n1, n2 = Na[i], Na[j]
            w0 = Xa[i] - Xa[j]
            bb = n1 @ n2
            den = 1 - bb * bb
            if den > 1e-3:
                s = (bb * (n2 @ w0) - (n1 @ w0)) / den
                t = ((n2 @ w0) - bb * (n1 @ w0)) / den
                c = 0.5 * (Xa[i] + s * n1 + Xa[j] + t * n2)
                r = 0.5 * (np.linalg.norm(Xa[i] - c) + np.linalg.norm(Xa[j] - c))
                dv = Xa - c
                dl = np.linalg.norm(dv, axis=1)
                inl = (np.abs(dl - r) < 2 * tau) & (np.abs(np.einsum("ij,ij->i", dv, Na)) > cosn * dl)
                if inl.sum() > 1.15 * best[0] and r < 0.6 * size:
                    best = (inl.sum(), "sphere", inl)
                # cylinder: axis = n1 x n2
                a = np.cross(n1, n2)
                if np.linalg.norm(a) > 0.05:
                    a /= np.linalg.norm(a)
                    P2 = Xa - np.outer(Xa @ a, a)
                    p0 = closest_point_to_lines(P2[[i, j]], np.array([n1, n2]), fix_axis=a)
                    r = np.linalg.norm(P2[i] - p0 + (p0 @ a) * a)
                    dv = Xa - p0
                    dv = dv - np.outer(dv @ a, a)
                    dl = np.linalg.norm(dv, axis=1)
                    inl = (np.abs(dl - r) < 2 * tau) & (np.abs(np.einsum("ij,ij->i", dv, Na)) > cosn * dl)
                    if inl.sum() > 1.15 * best[0] and r < 0.6 * size:
                        best = (inl.sum(), "cyl", inl)
        if best[0] < min_support:
            break
        full = np.zeros(len(X), bool)
        full[idx[best[2]]] = True
        full = _largest_cc(full, adj)
        if full.sum() < min_support:
            alive[idx[best[2]]] = False  # unexplainable scatter: drop and continue
            continue
        sel = np.nonzero(full)[0]
        fits = fit_all(X[sel], N[sel])
        p, res = fits[best[1]]
        found.append({"type": best[1], "params": p, "n": int(len(sel)), "rms": float(np.sqrt(np.mean(res ** 2))), "sel": sel})
        alive[sel] = False
    return found


def box_support(c, axes, half, tree, tol):
    """Mean and min (over the 6 faces) fraction of face samples (inset 15 %) within tol of the mesh."""
    g = np.linspace(-0.85, 0.85, 12)
    U, W = np.meshgrid(g, g)
    fr = []
    for k in range(3):
        o1, o2 = (k + 1) % 3, (k + 2) % 3
        for s in (-1, 1):
            P = c + s * half[k] * axes[k] + (U.ravel()[:, None] * half[o1]) * axes[o1] + (W.ravel()[:, None] * half[o2]) * axes[o2]
            d, _ = tree.query(P)
            fr.append(float((d < tol).mean()))
    return float(np.mean(fr)), float(np.min(fr))


def assemble_boxes(planes, tree, h, bbox_diag):
    ca = np.cos(np.radians(6))
    slabs = []
    for i in range(len(planes)):
        for j in range(i + 1, len(planes)):
            ni, nj = planes[i]["n"], planes[j]["n"]
            if ni @ nj < -ca:
                a = ni - nj
                a /= np.linalg.norm(a)
                lo, hi = sorted([planes[i]["c"] @ a, planes[j]["c"] @ a])
                if hi - lo > 6 * h:
                    slabs.append((a, lo, hi))
    sa = np.sin(np.radians(6))
    cands = []
    for i in range(len(slabs)):
        for j in range(i + 1, len(slabs)):
            if abs(slabs[i][0] @ slabs[j][0]) > sa:
                continue
            for k in range(j + 1, len(slabs)):
                if abs(slabs[i][0] @ slabs[k][0]) > sa or abs(slabs[j][0] @ slabs[k][0]) > sa:
                    continue
                A = np.array([slabs[i][0], slabs[j][0], slabs[k][0]])
                Uq, _, Vt = np.linalg.svd(A)
                A = Uq @ Vt  # nearest orthonormal
                mid = np.array([(s[1] + s[2]) / 2 for s in (slabs[i], slabs[j], slabs[k])])
                half = np.array([(s[2] - s[1]) / 2 for s in (slabs[i], slabs[j], slabs[k])])
                c = np.linalg.solve(A, mid)
                if half.max() > bbox_diag:
                    continue
                mean_s, min_s = box_support(c, A, half, tree, 4 * h)
                if mean_s >= 0.8 and min_s >= 0.6:
                    cands.append({"type": "box", "c": c, "R": A.T, "half": half, "support": mean_s, "min_face": min_s})
    # NMS by solid overlap (sampled)
    rng = np.random.default_rng(SEED)
    keep = []
    for b in sorted(cands, key=lambda x: -(x["support"] + 1e-3 * np.prod(x["half"]))):
        S = b["c"] + (rng.uniform(-1, 1, (3000, 3)) * b["half"]) @ b["R"].T
        dup = False
        for k in keep:
            q = (S - k["c"]) @ k["R"]
            inside = (np.abs(q) <= k["half"]).all(1).mean()
            vol_ratio = np.prod(b["half"]) / np.prod(k["half"])
            ov = inside * min(1.0, vol_ratio) / max(1e-9, min(1.0, vol_ratio) + (1 - inside) * vol_ratio + max(0.0, 1 - vol_ratio))
            if inside > 0.7 and 0.5 < vol_ratio < 2.0 or ov > 0.6:
                dup = True
                break
        if not dup:
            keep.append(b)
    return keep


def primitives(V, F, lab, rarea, sig, h, cfg, rng):
    fn, area = face_normals(V, F)
    cen = V[F].mean(1)
    size = float(np.linalg.norm(V.max(0) - V.min(0)))
    tau = 1.0 * h
    from common import face_pairs
    FA, FB, _ = face_pairs(F)
    prims, unexplained = [], []
    for r in sig:
        fids = np.nonzero(lab == r)[0]
        X, N = cen[fids], fn[fids]
        if len(fids) < 30:
            continue
        ch = choose(fit_all(X, N), tau, size)
        if ch:
            t, p, frac, rms = ch
            prims.append({"type": t, "params": p, "region": int(r), "area": float(rarea[r]), "inlier_frac": frac, "rms": rms, "how": "region-lsq"})
            continue
        # RANSAC fallback inside the region
        loc = -np.ones(len(F), np.int64)
        loc[fids] = np.arange(len(fids))
        m = (loc[FA] >= 0) & (loc[FB] >= 0)
        found = ransac(X, N, tau, rng, cfg["ransac_iters"], max(150, int(0.05 * len(X))), (loc[FA[m]], loc[FB[m]]), size)
        expl = np.zeros(len(X), bool)
        for f in found:
            expl[f["sel"]] = True
            prims.append({"type": f["type"], "params": f["params"], "region": int(r), "area": float(area[fids[f["sel"]]].sum()),
                          "inlier_frac": 1.0, "rms": f["rms"], "how": "ransac"})
        left = float(area[fids[~expl]].sum())
        if left > 0.3 * rarea[r]:
            # loose (approximate) fit for amorphous regions: best of sphere/cyl by rms relative to radius
            fits = fit_all(X[~expl], N[~expl])
            sp, res = fits["sphere"]
            rel = float(np.sqrt(np.mean(res ** 2)) / max(sp["r"], 1e-9))
            unexplained.append({"region": int(r), "area": left, "sphere_rel_rms": rel})
            if rel < 0.08 and sp["r"] < size:
                prims.append({"type": "sphere", "params": sp, "region": int(r), "area": left, "inlier_frac": float((res < 0.05 * sp["r"]).mean()),
                              "rms": float(np.sqrt(np.mean(res ** 2))), "how": "loose", "approx": True})
    # composites
    tree = cKDTree(V)
    planes = [{"c": p["params"]["c"], "n": p["params"]["n"], "area": p["area"]} for p in prims if p["type"] == "plane"]
    boxes = assemble_boxes(planes, tree, h, size)
    solids = []
    for b in boxes:
        solids.append({"type": "box", "c": b["c"].tolist(), "R": b["R"].tolist(), "half": b["half"].tolist(), "support": b["support"], "min_face": b["min_face"]})
    for p in prims:
        q = p["params"]
        # a fitted patch only becomes a SOLID if it covers enough of the primitive's surface (else it is a surface
        # patch of something else, e.g. a bump on a stone)
        if p["type"] == "sphere" and p["area"] > 0.05 * area.sum() and p["area"] >= 0.3 * 4 * np.pi * float(q["r"]) ** 2:
            solids.append({"type": "sphere", "c": q["c"].tolist(), "r": float(q["r"]), "approx": p.get("approx", False)})
        elif p["type"] == "cyl" and p["area"] > 0.01 * area.sum():
            # extent from the region's own faces
            fids = np.nonzero(lab == p["region"])[0]
            hh = (cen[fids] - q["c"]) @ q["axis"]
            lat = 2 * np.pi * float(q["r"]) * max(float(np.percentile(hh, 99.5) - np.percentile(hh, 0.5)), 1e-9)
            if p["area"] < 0.4 * lat:
                continue
            solids.append({"type": "cyl", "c": q["c"].tolist(), "axis": q["axis"].tolist(), "r": float(q["r"]),
                           "h0": float(np.percentile(hh, 0.5)), "h1": float(np.percentile(hh, 99.5)), "how": p["how"]})
        elif p["type"] == "cone" and p["area"] > 0.01 * area.sum():
            solids.append({"type": "cone", "c": q["c"].tolist(), "axis": q["axis"].tolist(), "alpha": float(q["alpha"]), "beta": float(q["beta"]),
                           "h0": float(q["h0"]), "h1": float(q["h1"])})
    prim_out = [{k: (v if not isinstance(v, dict) else {kk: (vv.tolist() if hasattr(vv, "tolist") else vv) for kk, vv in v.items()})
                 for k, v in p.items()} for p in prims]
    return prim_out, solids, unexplained


# ---------------------------------------------------------------- step 5

def side_inside(V, F, L, h):
    n = np.array(L["n"])
    c = np.array(L["c"])
    u, v = plane_frame(n)
    P2 = np.c_[(L["pts"] - c) @ u, (L["pts"] - c) @ v]
    q2, clearance = interior_point(P2)
    q = c + q2[0] * u + q2[1] * v
    eps = 3 * h
    w = winding_number(V, F, np.array([q + eps * n, q - eps * n]))
    return w > 0.5, P2, (u, v)


def sweep_profile(V, F, P3, d, depths, h, diam):
    """95th-percentile distance from the cast profile to the mesh slice at each depth (inf if the slice is empty)."""
    out = []
    c = P3.mean(0)
    for t in depths:
        S = slice_points(V, F, c + t * d, d)
        if len(S) == 0:
            out.append([np.inf] * 4)
            continue
        dist, _ = cKDTree(S).query(P3 + t * d)
        out.append([float(x) for x in np.percentile(dist, [50, 70, 80, 95])])
    return out


def casting(V, F, loops, h, cfg):
    t0 = time.time()
    ca = np.cos(np.radians(8))
    meta = []
    for i, L in enumerate(loops):
        ins, P2, (u, v) = side_inside(V, F, L, h)
        n = np.array(L["n"])
        kind = {(True, False): "cap", (False, True): "cap", (True, True): "junction", (False, False): "rim"}[(bool(ins[0]), bool(ins[1]))]
        dirs = []
        if ins[0]:
            dirs.append(n)
        if ins[1]:
            dirs.append(-n)
        meta.append({"kind": kind, "dirs": dirs, "P2": P2, "u": u, "v": v})
    cands, opens = [], []
    for i, L in enumerate(loops):
        Pi = resample(L["pts"], 160)
        ci = np.array(L["c"])
        for d in meta[i]["dirs"]:
            matched = False
            for j, K in enumerate(loops):
                if j == i or abs(np.dot(K["n"], d)) < ca:
                    continue
                t = float((np.array(K["c"]) - ci) @ d)
                if t < 4 * h:
                    continue
                Qj = resample(K["pts"], 160)
                Qp = Qj - np.outer((Qj - ci) @ d, d)  # project onto loop i's plane
                Hrel = hausdorff(Pi, Qp, 80) / L["diam"]
                if Hrel > cfg["max_pair_rel"]:
                    continue
                depths = t * (np.arange(cfg["n_slices"]) + 0.5) / cfg["n_slices"]
                sw = sweep_profile(V, F, Pi, d, depths, h, L["diam"])
                cands.append({"i": i, "j": j, "d": d.tolist(), "depth": t, "hrel": Hrel, "sweep_abs": sw})
                matched = True
            if not matched and meta[i]["kind"] == "cap":
                # open sweep: march until the profile stops being present
                step = 3 * h
                depths = np.arange(2 * h, 2.5, step)
                last = 0.0
                for t in depths:
                    S = slice_points(V, F, ci + t * d, d)
                    if len(S) == 0:
                        break
                    dist, _ = cKDTree(S).query(Pi + t * d)
                    if np.percentile(dist, 80) > 0.05 * L["diam"] + 3 * h:
                        break
                    last = t
                opens.append({"i": i, "d": d.tolist(), "depth": float(last)})
    return meta, cands, opens, time.time() - t0


def extrusion_solid(L, m, d, depth):
    d = np.asarray(d)
    c = np.array(L["c"])
    u, v = plane_frame(d)
    P2 = np.c_[(L["pts"] - c) @ u, (L["pts"] - c) @ v]
    P2 = resample(P2, 200)
    return {"type": "extrusion", "origin": c.tolist(), "u": u.tolist(), "v": v.tolist(), "w": d.tolist(), "poly": P2.tolist(), "depth": float(depth)}


SWEEP_Q = {50: 0, 70: 1, 80: 2, 95: 3}


def decide_extrusions(res, tol, slack_vox=3.0, min_sweep=0.75, pair_slack_vox=2.0, sweep_q=70):
    """Apply the match tolerance + sweep presence; dedupe reverse pairs.
    pair : H80(projected far loop, profile) <= tol * diam + pair_slack_vox * h
    sweep: at >= min_sweep of the 8 intermediate slices, the sweep_q-th percentile distance from the cast profile to
           the slice is <= tol * diam + slack_vox * h. sweep_q = 70 lets up to 30 % of the profile be absent: the
           edges of a profile that lie on a merge junction are interior and never appear in a slice."""
    h = res["h"]
    loops = res["planar_loops"]
    best = {}
    for c in res["cands"]:
        L = loops[c["i"]]
        if c["hrel"] * L["diam"] > tol * L["diam"] + pair_slack_vox * h:
            continue
        sw = np.array(c["sweep_abs"])[:, SWEEP_Q[sweep_q]]
        ok = float((sw <= tol * L["diam"] + slack_vox * h).mean())
        if ok < min_sweep:
            continue
        key = (c["i"], tuple(np.round(c["d"], 3)))
        if key not in best or c["depth"] < best[key]["depth"]:
            best[key] = dict(c, sweep_ok=ok)
    out, seen = [], set()
    for c in best.values():
        pair = frozenset([c["i"], c["j"]])
        if pair in seen:
            continue
        seen.add(pair)
        out.append(dict(c, solid=extrusion_solid(loops[c["i"]], None, c["d"], c["depth"])))
    return out


# ---------------------------------------------------------------- step 5b: template profiles (amorphous shapes)

def fit_templates(S2):
    c = S2.mean(0)
    X = S2 - c
    rho = np.linalg.norm(X, axis=1)
    phi = np.arctan2(X[:, 1], X[:, 0])
    out = {"circle": (float(np.mean(np.abs(rho - np.median(rho))) / np.median(rho)), float(np.median(rho)))}
    for name, k in (("triangle", 3), ("square", 4), ("hexagon", 6)):
        best = (np.inf, 0)
        for th in np.linspace(0, 2 * np.pi / k, 36, endpoint=False):
            f = np.mod(phi - th + np.pi / k, 2 * np.pi / k) - np.pi / k
            x = rho * np.cos(f)
            apo = np.median(x)
            r = float(np.mean(np.abs(x - apo)) / apo)
            if r < best[0]:
                best = (r, apo / np.cos(np.pi / k))
        out[name] = (best[0], float(best[1]))
    return out


def template_profiles(V, F):
    c = V.mean(0)
    _, _, vt = np.linalg.svd(V - c, full_matrices=False)
    res = []
    for k in range(3):
        a = vt[k]
        hh = (V - c) @ a
        lo, hi = np.percentile(hh, [2, 98])
        rows = []
        for t in np.linspace(lo, hi, 9)[1:-1]:
            S = slice_points(V, F, c + t * a, a)
            if len(S) < 30:
                continue
            u, v = plane_frame(a)
            S2 = np.c_[(S - c) @ u, (S - c) @ v]
            f = fit_templates(S2)
            bestn = min(f, key=lambda n: f[n][0])
            rows.append({"t": float(t), "best": bestn, "resid": f[bestn][0], "R": f[bestn][1], "all": {n: f[n][0] for n in f}})
        if not rows:
            continue
        Rs = np.array([r["R"] for r in rows])
        names = [r["best"] for r in rows]
        dom = max(set(names), key=names.count)
        const = float(Rs.std() / Rs.mean())
        res.append({"axis": a.tolist(), "dominant": dom, "dominant_frac": names.count(dom) / len(names),
                    "median_resid": float(np.median([r["resid"] for r in rows])), "scale_cv": const,
                    "profile": "extrusion-like" if const < 0.05 else "varying", "rows": rows})
    return res


# ---------------------------------------------------------------- driver

def analyse(mesh_path, cfg=CFG, work=None):
    rng = np.random.default_rng(SEED)
    work = Path(work or out_dir("work"))
    T = {}
    t0 = time.time()
    V, F = load_obj(mesh_path)
    el = np.linalg.norm(V[F[:, 0]] - V[F[:, 1]], axis=1)
    h = float(np.median(el))  # blind voxel-size estimate (surface nets edge ~ 1 voxel)
    T["load"] = time.time() - t0
    t = time.time()
    stem = Path(mesh_path).stem
    fpath = Path(mesh_path)
    if cfg["denoise"]:
        V = bilateral_denoise(V, F, h, *cfg["dn"])
        fpath = work / f"{stem}_dn.obj"
        save_obj(fpath, V, F)
        V, F = load_obj(fpath)  # same order as the CLI sees
    T["denoise"] = time.time() - t
    t = time.time()
    summ, E = run_features(find_cli(), fpath, work / f"{stem}_feat.json", "voting", {"rings": cfg["rings"]})
    T["features_cli"] = time.time() - t
    t = time.time()
    curves = feature_curves(V, E, h)
    T["curves"] = time.time() - t
    t = time.time()
    _, area = face_normals(V, F)
    lab, rarea, sig, rl, pcurves, n_before_merge, rmodels = region_loops(V, F, E, area, h, cfg, rng)
    # merge pieces of the same region-pair boundary that walk_cycles split at junctions: keep >= 3h
    pcurves = [c for c in pcurves if c["length"] >= 3 * h]
    gl, rank = graph_loops(V, pcurves, h)
    pl_region = planar_loops(rl, h, cfg)
    pl_graph = planar_loops(gl, h, cfg)
    loops = planar_loops(rl + gl, h, cfg)
    T["loops"] = time.time() - t
    t = time.time()
    prims, solids, unexpl = primitives(V, F, lab, rarea, sig, h, cfg, rng)
    T["primitives"] = time.time() - t
    meta, cands, opens, tc = casting(V, F, loops, h, cfg)
    T["casting"] = tc
    t = time.time()
    tmpl = template_profiles(V, F)
    T["templates"] = time.time() - t
    T["total"] = time.time() - t0
    ser = lambda Ls: [{"pts": resample(L["pts"], 200).tolist(), "c": L["c"], "n": L["n"], "diam": L["diam"], "planarity": L["planarity"],
                       "srcs": sorted(L.get("srcs", {L["src"]}))} for L in Ls]
    return {"mesh": str(mesh_path), "faces": int(len(F)), "h": h, "cfg": {k: v for k, v in cfg.items()}, "times": T,
            "cli_summary": summ, "n_feature_edges": int(len(E)),
            "feature_edges_pts": (V[E].reshape(-1, 3)).tolist(),
            "curves": [{"length": c["length"], "closed": c["closed"], "n": len(c["v"])} for c in curves],
            "n_regions": int(lab.max() + 1), "n_regions_before_merge": n_before_merge, "cycle_rank": rank,
            "pair_curves": [{"length": c["length"], "closed": c["closed"], "n": len(c["v"]), "regions": c["regions"],
                             "pts": resample(V[c["v"]], max(4, int(c["length"] / h)), c["closed"]).tolist()} for c in pcurves],
            "loops_region": ser(pl_region), "loops_graph": ser(pl_graph), "n_raw_loops_region": len(rl), "n_raw_loops_graph": len(gl),
            "planar_loops": [dict(s, kind=m["kind"]) for s, m in zip(ser(loops), meta)],
            "cands": cands, "opens": opens, "prims": prims, "solids": solids, "unexplained_regions": unexpl, "templates": tmpl}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh")
    ap.add_argument("--no-denoise", action="store_true")
    ap.add_argument("--rings", type=int, default=4)
    ap.add_argument("--out")
    a = ap.parse_args()
    cfg = dict(CFG, denoise=not a.no_denoise, rings=a.rings)
    res = analyse(a.mesh, cfg)
    out = Path(a.out) if a.out else out_dir("results") / (Path(a.mesh).stem + ".json")
    out.write_text(json.dumps(res, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(json.dumps({"out": str(out), "times": res["times"], "planar_loops": len(res["planar_loops"]), "cands": len(res["cands"]),
                      "solids": [s["type"] for s in res["solids"]]}, indent=None))


if __name__ == "__main__":
    main()
