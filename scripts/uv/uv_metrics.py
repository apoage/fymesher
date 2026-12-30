"""UV quality metrics (FYM-X1b): one implementation used for every unwrapper arm and by `unwrap.py`'s check.

Input: V (nv, 3) float, F (nf, 3) int, UV per triangle corner (nf, 3, 2) float.

Published measures used (sources in docs/research/UV_PROBLEM_v02.md section 4.3):
- stretch L2 / Linf: Sander, Snyder, Gortler, Hoppe 2001 ("Texture mapping progressive meshes"): per triangle the
  singular values G >= g of the Jacobian of the map UV -> surface; L2 = sqrt((G^2 + g^2) / 2), Linf = G; mesh L2 =
  sqrt(sum A3 L2^2 / sum A3) with the UV scaled so that total UV area = total surface area (optimum 1.0).
- angle distortion: Shay, Solomon, Stein 2022: s1/s2 + s2/s1 - 2 per triangle (0 = conformal); area-weighted mean
  and max.
- packing ratio: UV area / area of the layout's square bounding box (= the 0-1 tile when an arm fills it).
- texel-density spread: per-triangle density sqrt(A_uv / A_3d); area-weighted p95 / p5 (1.0 = uniform).
- readability proxies of section 4.3 (defined here, no published reference implementation):
  straight_share: share of island-border length (single-triangle islands excluded) that lies on straight runs:
    each border loop is split at corners that turn more than 10 deg; a run counts as straight when its
    chord / arc ratio >= 0.99 and it is at least 5 % of its loop's length;
  axis_share: share of island-border length whose direction is within 3 deg of the U or V axis;
  big_island_share: share of surface area in islands holding more than 5 % of the total surface area;
  sym_congruent_share: if the mesh has a reflection symmetry about a principal plane (>= 50 % of the area has a
    mirror face within 1 % of the bounding-box diagonal), the share of mirrored face pairs whose UV triangles are
    congruent (sorted UV edge lengths equal within 5 %); None when no such plane is found.
- flipped: UV triangles with negative signed area (CCW = front); zero_area: |area| <= 1e-12 x layout scale^2;
  overlap_faces: triangles whose UV interior intersects another triangle's interior (exact separating-axis test,
  touching along an edge or a vertex is not an overlap).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

TURN_DEG = 10.0
STRAIGHT_CHORD = 0.99
STRAIGHT_MIN_FRAC = 0.05
AXIS_DEG = 3.0
BIG_ISLAND_FRAC = 0.05


# ---------------------------------------------------------------------------------------------- topology

def _edge_table(F: np.ndarray):
    """Half-edges h = 3 f + k (corner k -> k+1). Returns (a, b, key) with key = undirected edge id."""
    a = F.reshape(-1)
    b = F[:, [1, 2, 0]].reshape(-1)
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    pairs = np.stack([lo, hi], 1)
    uniq, key = np.unique(pairs, axis=0, return_inverse=True)
    return a, b, key.reshape(-1), uniq


def uv_islands(F: np.ndarray, UV: np.ndarray, tol: float | None = None) -> dict[str, Any]:
    """Faces are joined when they share a mesh edge and the UVs at both edge ends agree within `tol`."""
    nf = len(F)
    uvf = UV.reshape(-1, 2)
    ext = float(np.ptp(uvf, axis=0).max()) if nf else 1.0
    tol = 1e-6 * max(ext, 1e-12) if tol is None else tol
    a, b, key, uniq = _edge_table(F)
    h = np.arange(3 * nf)
    fa = h // 3
    k = h % 3
    uv_a = UV[fa, k]
    uv_b = UV[fa, (k + 1) % 3]
    # canonical orientation: UV at the lower vertex id first
    swap = a > b
    u_lo = np.where(swap[:, None], uv_b, uv_a)
    u_hi = np.where(swap[:, None], uv_a, uv_b)
    order = np.argsort(key, kind="stable")
    ks = key[order]
    rows, cols = [], []
    cont_h = np.zeros(3 * nf, bool)  # half-edge has a UV-continuous twin
    starts = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    ends = np.r_[starts[1:], len(ks)]
    multi = np.flatnonzero(ends - starts >= 2)
    for s, e in zip(starts[multi], ends[multi]):
        hs = order[s:e]
        for i in range(len(hs)):
            for j in range(i + 1, len(hs)):
                p, q = hs[i], hs[j]
                if (np.abs(u_lo[p] - u_lo[q]).max() <= tol and np.abs(u_hi[p] - u_hi[q]).max() <= tol):
                    rows.append(fa[p]); cols.append(fa[q])
                    cont_h[p] = cont_h[q] = True
    G = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(nf, nf))
    n, lab = connected_components(G, directed=False)
    edge_nfaces = np.bincount(key, minlength=len(uniq))
    # edge is a cut when it is interior (>= 2 faces) and at least one of its half-edges has no continuous twin
    cut = np.zeros(len(uniq), bool)
    interior_h = edge_nfaces[key] >= 2
    np.logical_or.at(cut, key[interior_h & ~cont_h], True)
    return {"n": int(n), "label": lab, "cont_h": cont_h, "key": key, "edges": uniq, "cut": cut,
            "edge_nfaces": edge_nfaces}


# ---------------------------------------------------------------------------------------------- geometry

def _tri_areas3(V, F):
    return 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)


def signed_uv_area(UV: np.ndarray) -> np.ndarray:
    d1 = UV[:, 1] - UV[:, 0]
    d2 = UV[:, 2] - UV[:, 0]
    return 0.5 * (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])


def jacobian_singular_values(V, F, UV):
    """Singular values (G >= g) of the map UV -> surface per triangle (inf for zero-area UV triangles)."""
    p0 = V[F[:, 0]]
    e1, e2 = V[F[:, 1]] - p0, V[F[:, 2]] - p0
    # local orthonormal 2D frame of the 3D triangle
    n1 = np.linalg.norm(e1, axis=1, keepdims=True)
    x = e1 / np.maximum(n1, 1e-300)
    nrm = np.cross(e1, e2)
    y = np.cross(nrm, e1)
    y /= np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-300)
    P = np.stack([np.stack([np.sum(e1 * x, 1), np.sum(e1 * y, 1)], 1),
                  np.stack([np.sum(e2 * x, 1), np.sum(e2 * y, 1)], 1)], 2)  # (nf, 2, 2) columns e1, e2
    T = np.stack([UV[:, 1] - UV[:, 0], UV[:, 2] - UV[:, 0]], 2)  # (nf, 2, 2)
    det = T[:, 0, 0] * T[:, 1, 1] - T[:, 0, 1] * T[:, 1, 0]
    ok = np.abs(det) > 0
    G = np.full(len(F), np.inf)
    g = np.zeros(len(F))
    if ok.any():
        Ti = np.linalg.inv(T[ok])
        J = P[ok] @ Ti
        s = np.linalg.svd(J, compute_uv=False)
        G[ok], g[ok] = s[:, 0], s[:, 1]
    return G, g


def _wquantile(x, w, q):
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    cw /= cw[-1]
    return float(x[o][min(np.searchsorted(cw, q), len(x) - 1)])


# ---------------------------------------------------------------------------------------------- overlaps

def overlap_faces(UV: np.ndarray, rel_eps: float = 1e-9) -> np.ndarray:
    """Boolean per face: its UV triangle interior intersects another one's (separating-axis test on 2D triangles;
    a gap or a touch along an axis of at most eps does not count)."""
    nf = len(UV)
    out = np.zeros(nf, bool)
    if nf < 2:
        return out
    ext = float(np.ptp(UV.reshape(-1, 2), axis=0).max())
    eps = rel_eps * max(ext, 1e-300)
    lo, hi = UV.min(1), UV.max(1)
    # broad phase: uniform grid over the bboxes
    cell = max(ext / max(int(math.sqrt(nf)), 1), 1e-300)
    org = lo.min(0)
    c0 = np.floor((lo - org) / cell).astype(np.int64)
    c1 = np.floor((hi - org) / cell).astype(np.int64)
    buckets: dict[tuple[int, int], list[int]] = {}
    for f in range(nf):
        for i in range(c0[f, 0], c1[f, 0] + 1):
            for j in range(c0[f, 1], c1[f, 1] + 1):
                buckets.setdefault((i, j), []).append(f)
    cand = set()
    for fs in buckets.values():
        if len(fs) > 1:
            arr = np.array(fs)
            ii, jj = np.triu_indices(len(arr), 1)
            for p, q in zip(arr[ii].tolist(), arr[jj].tolist()):
                cand.add((p, q))
    if not cand:
        return out
    pq = np.array(sorted(cand))
    P, Q = pq[:, 0], pq[:, 1]
    bb = np.all(lo[P] < hi[Q] - eps, 1) & np.all(lo[Q] < hi[P] - eps, 1)
    P, Q = P[bb], Q[bb]
    if len(P) == 0:
        return out
    A, B = UV[P], UV[Q]
    sep = np.zeros(len(P), bool)
    for tri in (A, B):
        for k in range(3):
            d = tri[:, (k + 1) % 3] - tri[:, k]
            n = np.stack([-d[:, 1], d[:, 0]], 1)
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
            pa = np.einsum("nij,nj->ni", A, n)
            pb = np.einsum("nij,nj->ni", B, n)
            sep |= (pa.max(1) <= pb.min(1) + eps) | (pb.max(1) <= pa.min(1) + eps)
    hit = ~sep
    # degenerate (zero-area) triangles have no interior
    area = np.abs(signed_uv_area(UV))
    tiny = area <= (eps * eps)
    hit &= ~tiny[P] & ~tiny[Q]
    out[P[hit]] = True
    out[Q[hit]] = True
    return out


# ---------------------------------------------------------------------------------------------- borders

def _border_loops(F, UV, isl):
    """Island border loops as lists of UV points (a border half-edge = no UV-continuous twin)."""
    nf = len(F)
    lab = isl["label"]
    cont = isl["cont_h"]
    hs = np.flatnonzero(~cont)
    fa = hs // 3
    k = hs % 3
    p = UV[fa, k]
    q = UV[fa, (k + 1) % 3]
    ext = float(np.ptp(UV.reshape(-1, 2), axis=0).max()) or 1.0
    qz = 1e-6 * ext

    def key(isl_id, pt):
        return (int(isl_id), int(round(pt[0] / qz)), int(round(pt[1] / qz)))

    start: dict[tuple, list[int]] = {}
    for i in range(len(hs)):
        start.setdefault(key(lab[fa[i]], p[i]), []).append(i)
    used = np.zeros(len(hs), bool)
    loops = []
    for i0 in range(len(hs)):
        if used[i0]:
            continue
        pts = [p[i0]]
        isl_id = lab[fa[i0]]
        i = i0
        for _ in range(len(hs) + 1):  # bounded walk
            used[i] = True
            pts.append(q[i])
            nxt = [j for j in start.get(key(isl_id, q[i]), []) if not used[j]]
            if not nxt:
                break
            i = nxt[0]
        loops.append((int(isl_id), np.array(pts)))
    return loops


def _straight_and_axis(loops, single_islands):
    tot = straight = axis = 0.0
    cos_turn = math.cos(math.radians(TURN_DEG))
    sin_axis = math.sin(math.radians(AXIS_DEG))
    for isl_id, pts in loops:
        if isl_id in single_islands or len(pts) < 3:
            continue
        seg = np.diff(pts, axis=0)
        ln = np.linalg.norm(seg, axis=1)
        keep = ln > 0
        seg, ln = seg[keep], ln[keep]
        if len(seg) == 0:
            continue
        per = ln.sum()
        tot += per
        d = seg / ln[:, None]
        axis += ln[(np.abs(d[:, 0]) <= sin_axis) | (np.abs(d[:, 1]) <= sin_axis)].sum()
        # split at corners turning more than TURN_DEG (closed loop: roll so a corner is first)
        turn = np.sum(d * np.roll(d, 1, axis=0), 1) < cos_turn  # corner before edge i
        if not turn.any():
            runs = [np.arange(len(seg))]
        else:
            first = int(np.flatnonzero(turn)[0])
            idx = np.roll(np.arange(len(seg)), -first)
            t = turn[idx]
            cuts = np.flatnonzero(t)
            runs = np.split(idx, cuts[1:])
        for r in runs:
            arc = ln[r].sum()
            chord = np.linalg.norm(seg[r].sum(0))
            if arc >= STRAIGHT_MIN_FRAC * per and chord >= STRAIGHT_CHORD * arc:
                straight += arc
    if tot == 0:
        return None, None
    return straight / tot, axis / tot


# ---------------------------------------------------------------------------------------------- symmetry

def _symmetry_pairs(V, F, A3):
    c = (V[F].mean(1))
    w = A3 / max(A3.sum(), 1e-300)
    ctr = (c * w[:, None]).sum(0)
    X = c - ctr
    cov = (X * w[:, None]).T @ X
    _, vecs = np.linalg.eigh(cov)
    diag = float(np.linalg.norm(V.max(0) - V.min(0))) or 1.0
    tree = cKDTree(X)
    best = None
    for ax in range(3):
        n = vecs[:, ax]
        R = X - 2.0 * (X @ n)[:, None] * n[None, :]
        dist, j = tree.query(R)
        ok = (dist <= 0.01 * diag) & (np.abs(A3[j] - A3) <= 0.1 * np.maximum(A3, A3[j])) & (j != np.arange(len(F)))
        frac = float(A3[ok].sum() / max(A3.sum(), 1e-300))
        if best is None or frac > best[0]:
            best = (frac, np.flatnonzero(ok), j[ok])
    if best is None or best[0] < 0.5:
        return None
    i, j = best[1], best[2]
    keep = i < j
    return i[keep], j[keep]


# ---------------------------------------------------------------------------------------------- main

def uv_metrics(V: np.ndarray, F: np.ndarray, UV: np.ndarray) -> dict[str, Any]:
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    UV = np.asarray(UV, float).reshape(len(F), 3, 2)
    nf = len(F)
    missing = int((~np.isfinite(UV).all(axis=(1, 2))).sum())
    if missing:
        return {"faces": nf, "missing_uv_faces": missing, "valid": False}
    A3 = _tri_areas3(V, F)
    Auv_s = signed_uv_area(UV)
    Auv = np.abs(Auv_s)
    uvf = UV.reshape(-1, 2)
    lo, hi = uvf.min(0), uvf.max(0)
    side = float(max(hi - lo))
    zero_eps = 1e-12 * side * side
    flipped = int((Auv_s < -zero_eps).sum())
    zero_area = int((Auv <= zero_eps).sum())
    ov = overlap_faces(UV)

    isl = uv_islands(F, UV)
    lab = isl["label"]
    nis = isl["n"]
    fc = np.bincount(lab, minlength=nis)
    single = set(np.flatnonzero(fc == 1).tolist())
    E = isl["edges"]
    elen = np.linalg.norm(V[E[:, 1]] - V[E[:, 0]], axis=1)
    seam_ratio = float(elen[isl["cut"]].sum() / max(elen.sum(), 1e-300))

    # stretch (UV scaled so that total UV area = total surface area)
    s = math.sqrt(A3.sum() / max(Auv.sum(), 1e-300))
    G, g = jacobian_singular_values(V, F, UV * s)
    w = A3 / max(A3.sum(), 1e-300)
    fin = np.isfinite(G)
    L2 = float(math.sqrt(np.sum(w[fin] * (G[fin] ** 2 + g[fin] ** 2) / 2.0) / max(w[fin].sum(), 1e-300)))
    Linf = float(G.max()) if fin.all() else float("inf")
    with np.errstate(divide="ignore", invalid="ignore"):
        ang = np.where(fin & (g > 0), G / g + g / G - 2.0, np.inf)
    angf = np.isfinite(ang)
    ang_mean = float(np.sum(w[angf] * ang[angf]) / max(w[angf].sum(), 1e-300))
    ang_max = float(ang.max()) if angf.all() else float("inf")

    packing = float(Auv.sum() / max(side * side, 1e-300))
    dens = np.sqrt(Auv / np.maximum(A3, 1e-300))
    good = A3 > 0
    td_spread = float(_wquantile(dens[good], A3[good], 0.95) / max(_wquantile(dens[good], A3[good], 0.05), 1e-300))

    isl_area = np.bincount(lab, weights=A3, minlength=nis)
    big_share = float(isl_area[isl_area > BIG_ISLAND_FRAC * A3.sum()].sum() / max(A3.sum(), 1e-300))
    straight, axis = _straight_and_axis(_border_loops(F, UV, isl), single)

    sym = _symmetry_pairs(V, F, A3)
    if sym is None:
        sym_share = None
        sym_pairs = 0
    else:
        i, j = sym
        def sl(fs):
            t = UV[fs]
            return np.sort(np.linalg.norm(t - np.roll(t, -1, axis=1), axis=2), axis=1)
        li, lj = sl(i), sl(j)
        cong = np.all(np.abs(li - lj) <= 0.05 * np.maximum(li, lj) + zero_eps, axis=1)
        sym_share = float(cong.mean()) if len(i) else None
        sym_pairs = int(len(i))
    return {
        "faces": nf, "missing_uv_faces": 0, "valid": True,
        "islands": nis, "single_tri_islands": len(single), "seam_ratio": seam_ratio,
        "stretch_l2": L2, "stretch_linf": Linf, "angle_dist_mean": ang_mean, "angle_dist_max": ang_max,
        "packing": packing, "td_spread": td_spread,
        "flipped": flipped, "zero_area": zero_area, "overlap_faces": int(ov.sum()),
        "straight_share": straight, "axis_share": axis, "big_island_share": big_share,
        "sym_congruent_share": sym_share, "sym_pairs": sym_pairs,
        "uv_min": [float(lo[0]), float(lo[1])], "uv_max": [float(hi[0]), float(hi[1])],
    }


def qualified(m: dict[str, Any]) -> bool:
    """The hard gate of the ranking rule and of unwrap.py: valid UVs, 0 flipped, 0 overlapping triangles."""
    return bool(m.get("valid")) and m["flipped"] == 0 and m["overlap_faces"] == 0
