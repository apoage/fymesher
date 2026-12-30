"""FYM-FS13 `--regions partial`: primitive regions INSIDE one welded component + partial acceptance.

Method (docs/design/FUNCTION_SEARCH_FS13.md has the citations):

1. PROPOSALS (`propose`): Efficient-RANSAC-style shape detection on the component's faces (Schnabel, Wahl & Klein 2007):
   minimal sets with normals (plane: 1 face, cylinder / sphere: 2 faces from one neighbourhood), inliers = faces whose
   centroid lies within EPS_H x h of the surface and whose normal is within ALPHA_DEG of the surface normal, the score is
   the inlier area on a fixed sample, the best candidates get their largest CONNECTED inlier set on the face graph
   (Schnabel's connectivity step on the mesh instead of a bitmap), a least-squares refit and one region-growing pass
   with the refit model; a cylinder region is refit as a cone when that lowers the residual by more than the price of
   one parameter. The detected region leaves the pool; repeat while a region of >= MIN_AREA_SHARE is found.
2. ACCEPTANCE (per region): residual = mean |distance| + W_NRM x mean normal deviation, in units of h; accepted when it is
   <= terms.ACCEPT_LOSS (the existing per-term bound) and the 90th percentile distance <= terms.MDL_COVER_H.
3. EMISSION (`apply_to_mesh`): after the caller cooked the component (decimate / voxel, as today), the faces of the
   cooked mesh that lie on an accepted region are found (nearest input face carries the region's label, centroid and
   every vertex within the transfer tolerance of the surface, normal within ALPHA_DEG). Each connected piece is
   REDRAWN FROM ITS OWN BOUNDARY LOOPS: plane (any number of loops: ear clipping for one loop, a constrained-check
   Delaunay triangulation for more), cylinder / cone (two rings around the axis: a two-contour strip, Fuchs, Kedem &
   Uselton 1977 style greedy zip; one loop not around the axis: ear clipping in the unrolled (r theta, z) domain).
   These are ruled surfaces, so the boundary alone defines them: the piece's interior vertices disappear (the saving)
   and the stitch is by construction on the SAME boundary vertices (no gap, no T-junction). A piece is dropped (mesh
   kept there) when: its boundary is not simple, the topology is not the expected one, the triangulation fails, the
   new boundary half-edges differ from the old ones, a new edge duplicates an edge of the rest (non-manifold), a new
   triangle deviates from the surface by more than the tolerance or folds against the surface normal, or it saves no
   face. The whole result is re-checked (every edge used exactly twice when the cooked mesh was closed).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

EPS_H = 1.5               # inlier distance (units of h)
ALPHA_DEG = 25.0          # inlier normal angle (smoothed normals)
MIN_AREA_SHARE = 0.01     # a region must hold >= 1 % of its component's area ...
MIN_FACES = 40            # ... and >= 40 faces (terms.PROPOSAL_MIN_FACES)
MAX_REGIONS = 12          # per component
ROUNDS_CAND = 160         # minimal-set candidates per family per detection round
SCORE_SAMPLE = 6000       # faces scored per candidate
TOP_EVAL = 4              # candidates that get the full connected-region evaluation
FIT_SAMPLE = 4000         # least-squares refit sample
NEIGH_FRAC = 0.08         # the second face of a minimal set is drawn within this share of the diagonal
SEED = 1234
CONE_MIN_DEG = 1.0        # a cone flatter than this (half-angle) is a cylinder
TRANSFER_TOL_H = 3.0      # cooked faces: distance tolerance max(TRANSFER_TOL_H x h, TRANSFER_RES_FRAC x resolution)
TRANSFER_RES_FRAC = 0.25
MAX_LOOP = 4000           # a boundary loop longer than this is not triangulated (time)
EMIT_KINDS = ("plane", "cylinder", "cone")   # ruled surfaces: redrawn from the boundary alone


# ------------------------------------------------------------------ geometry

def face_geom(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    c = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    a = np.linalg.norm(c, axis=1)
    return V[F].mean(1), c / np.maximum(a, 1e-30)[:, None], 0.5 * a


def face_adjacency(F: np.ndarray) -> np.ndarray:
    """(k, 2) pairs of faces sharing a manifold edge (an edge with exactly two faces)."""
    E = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    fid = np.tile(np.arange(len(F)), 3)
    _, inv, cnt = np.unique(E, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    o = np.argsort(inv, kind="stable")
    inv_s, fid_s = inv[o], fid[o]
    two = cnt[inv_s] == 2
    inv_s, fid_s = inv_s[two], fid_s[two]
    return np.stack([fid_s[0::2], fid_s[1::2]], axis=1) if len(fid_s) else np.zeros((0, 2), np.int64)


NORMAL_SMOOTH_RINGS = 5   # detection normals: face normals averaged over this many face rings (noise-robust normals,
                          # the neighbourhood normal estimate RANSAC detectors use on point clouds)


def smooth_normals(N: np.ndarray, A: np.ndarray, adj: np.ndarray, rings: int = NORMAL_SMOOTH_RINGS) -> np.ndarray:
    n = len(N)
    if rings <= 0 or len(adj) == 0:
        return N
    g = coo_matrix((np.ones(2 * len(adj)), (np.r_[adj[:, 0], adj[:, 1]], np.r_[adj[:, 1], adj[:, 0]])),
                   shape=(n, n)).tocsr()
    X = N * A[:, None]
    for _ in range(rings):
        X = X + g @ X
        X /= np.maximum(np.linalg.norm(X, axis=1), 1e-30)[:, None]
    return X


def _components(n: int, adj: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Connected-component label per face inside `mask` (-1 outside)."""
    keep = mask[adj[:, 0]] & mask[adj[:, 1]]
    a = adj[keep]
    g = coo_matrix((np.ones(len(a)), (a[:, 0], a[:, 1])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    lab = np.where(mask, lab, -1)
    return lab


def _frame(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(a, t)
    u /= np.linalg.norm(u)
    return u, np.cross(a, u)


def surface_eval(kind: str, p: dict[str, Any], P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Signed distance of points P to the surface and the surface normal at their foot points."""
    if kind == "plane":
        n = np.asarray(p["normal"])
        d = (P - np.asarray(p["point"])) @ n
        return d, np.broadcast_to(n, P.shape)
    if kind == "sphere":
        v = P - np.asarray(p["center"])
        rr = np.linalg.norm(v, axis=1)
        return rr - p["radius"], v / np.maximum(rr, 1e-30)[:, None]
    a = np.asarray(p["axis"])
    if kind == "cylinder":
        v = P - np.asarray(p["point"])
        t = v @ a
        rad = v - t[:, None] * a
        rho = np.linalg.norm(rad, axis=1)
        return rho - p["radius"], rad / np.maximum(rho, 1e-30)[:, None]
    if kind == "cone":   # apex, axis (opening direction), half angle th: rho = t tan th
        th = p["half_angle"]
        v = P - np.asarray(p["apex"])
        t = v @ a
        rad = v - t[:, None] * a
        rho = np.linalg.norm(rad, axis=1)
        u = rad / np.maximum(rho, 1e-30)[:, None]
        d = rho * math.cos(th) - t * math.sin(th)
        nrm = u * math.cos(th) - a[None, :] * math.sin(th)
        return d, nrm
    raise ValueError(kind)


# ------------------------------------------------------------------ fits

def fit_plane(P: np.ndarray, w: np.ndarray) -> dict[str, Any]:
    c = (P * w[:, None]).sum(0) / w.sum()
    Q = (P - c) * np.sqrt(w)[:, None]
    _, _, vt = np.linalg.svd(Q, full_matrices=False)
    return {"point": c, "normal": vt[2]}


def fit_sphere(P: np.ndarray, init: dict[str, Any] | None = None) -> dict[str, Any] | None:
    A = np.c_[2 * P, np.ones(len(P))]
    b = (P ** 2).sum(1)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = x[:3] if init is None else np.asarray(init["center"])
    r0 = float(np.sqrt(max(x[3] + c @ c, 1e-30))) if init is None else float(init["radius"])
    res = least_squares(lambda q: np.linalg.norm(P - q[:3], axis=1) - q[3], np.r_[c, r0], max_nfev=200)
    return {"center": res.x[:3], "radius": float(abs(res.x[3]))}


def fit_cylinder(P: np.ndarray, N: np.ndarray, init: dict[str, Any] | None) -> dict[str, Any] | None:
    if init is not None:
        a0 = np.asarray(init["axis"])
    else:
        _, ev = np.linalg.eigh(N.T @ N)
        a0 = ev[:, 0]
    u, v = _frame(a0)
    c0 = P.mean(0) if init is None else np.asarray(init["point"])
    # circle in the plane perpendicular to a0 (Kasa algebraic fit) as the start
    x, y = (P - c0) @ u, (P - c0) @ v
    A = np.c_[2 * x, 2 * y, np.ones(len(x))]
    s, *_ = np.linalg.lstsq(A, x * x + y * y, rcond=None)
    r0 = float(np.sqrt(max(s[2] + s[0] ** 2 + s[1] ** 2, 1e-30)))
    q0 = np.array([0.0, 0.0, s[0], s[1], r0])

    def unpack(q):
        a = a0 + q[0] * u + q[1] * v
        a = a / np.linalg.norm(a)
        pt = c0 + q[2] * u + q[3] * v
        return a, pt, q[4]

    def resid(q):
        a, pt, r = unpack(q)
        w_ = P - pt
        t = w_ @ a
        return np.linalg.norm(w_ - t[:, None] * a, axis=1) - r

    try:
        res = least_squares(resid, q0, max_nfev=300)
    except Exception:
        return None
    a, pt, r = unpack(res.x)
    t = (P - pt) @ a
    pt = pt + a * float(np.median(t))
    return {"axis": a, "point": pt, "radius": float(abs(r))}


def fit_cone(P: np.ndarray, cyl: dict[str, Any], h: float) -> dict[str, Any] | None:
    a = np.asarray(cyl["axis"])
    pt = np.asarray(cyl["point"])
    v = P - pt
    t = v @ a
    rho = np.linalg.norm(v - t[:, None] * a, axis=1)
    A = np.c_[np.ones(len(t)), t]
    (c0, b), *_ = np.linalg.lstsq(A, rho, rcond=None)
    if abs(b) < math.tan(math.radians(CONE_MIN_DEG)):
        return None
    if b < 0:
        a, t, b, c0 = -a, -t, -b, c0
    t0 = -c0 / b
    apex0 = pt + a * t0
    th0 = math.atan(b)
    u, w = _frame(a)

    def unpack(q):
        ax = a + q[0] * u + q[1] * w
        ax = ax / np.linalg.norm(ax)
        return apex0 + q[2:5], ax, q[5]

    def resid(q):
        ap, ax, th = unpack(q)
        vv = P - ap
        tt = vv @ ax
        rr = np.linalg.norm(vv - tt[:, None] * ax, axis=1)
        return rr * math.cos(th) - tt * math.sin(th)

    try:
        res = least_squares(resid, np.array([0, 0, 0, 0, 0, th0], float), max_nfev=300)
    except Exception:
        return None
    ap, ax, th = unpack(res.x)
    if not (math.radians(CONE_MIN_DEG) < th < math.radians(80.0)):
        return None
    return {"apex": ap, "axis": ax, "half_angle": float(th)}


# ------------------------------------------------------------------ minimal-set candidates

def _cand_plane(c, n, i):
    return "plane", {"point": c[i], "normal": n[i]}


def _cand_cylinder(c, n, i, j):
    a = np.cross(n[i], n[j])
    s = np.linalg.norm(a)
    if s < 0.05:
        return None
    a /= s
    u, v = _frame(a)
    p1, p2 = np.array([c[i] @ u, c[i] @ v]), np.array([c[j] @ u, c[j] @ v])
    d1, d2 = np.array([n[i] @ u, n[i] @ v]), np.array([n[j] @ u, n[j] @ v])
    M = np.c_[d1, -d2]
    if abs(np.linalg.det(M)) < 1e-9:
        return None
    st = np.linalg.solve(M, p2 - p1)
    ctr = p1 + st[0] * d1
    r = 0.5 * (np.linalg.norm(p1 - ctr) + np.linalg.norm(p2 - ctr))
    point = ctr[0] * u + ctr[1] * v + a * (c[i] @ a)
    return "cylinder", {"axis": a, "point": point, "radius": float(r)}


def _cand_sphere(c, n, i, j):
    # closest points of the two normal lines
    d = c[i] - c[j]
    b = n[i] @ n[j]
    den = 1 - b * b
    if den < 1e-6:
        return None
    s = (b * (n[j] @ d) - (n[i] @ d)) / den
    t = ((n[j] @ d) - b * (n[i] @ d)) / den
    q1, q2 = c[i] + s * n[i], c[j] + t * n[j]
    ctr = 0.5 * (q1 + q2)
    r1, r2 = np.linalg.norm(c[i] - ctr), np.linalg.norm(c[j] - ctr)
    if abs(r1 - r2) > 0.1 * max(r1, r2) or np.linalg.norm(q1 - q2) > 0.1 * max(r1, r2):
        return None
    return "sphere", {"center": ctr, "radius": float(0.5 * (r1 + r2))}


def _cand_cone(c, n, i, j, k):
    """Schnabel et al. 2007 cone from three points with normals: the apex is the meeting point of the three tangent
    planes; the axis is the normal of the plane through the three unit directions apex -> point."""
    M = np.stack([n[i], n[j], n[k]])
    if abs(np.linalg.det(M)) < 1e-6:
        return None
    ap = np.linalg.solve(M, np.array([n[i] @ c[i], n[j] @ c[j], n[k] @ c[k]]))
    d = np.stack([c[i] - ap, c[j] - ap, c[k] - ap])
    d /= np.maximum(np.linalg.norm(d, axis=1), 1e-30)[:, None]
    a = np.cross(d[1] - d[0], d[2] - d[0])
    s = np.linalg.norm(a)
    if s < 1e-9:
        return None
    a /= s
    if (d @ a).mean() < 0:
        a = -a
    th = float(np.arccos(np.clip((d @ a).mean(), -1, 1)))
    if not (math.radians(3.0) < th < math.radians(80.0)):
        return None
    return "cone", {"apex": ap, "axis": a, "half_angle": th}


def _inliers(kind, p, C, N, eps, cos_a):
    d, sn = surface_eval(kind, p, C)
    return (np.abs(d) <= eps) & (np.abs((N * sn).sum(1)) >= cos_a)


def _residual(kind, p, C, N, A, h) -> dict[str, float]:
    d, sn = surface_eval(kind, p, C)
    w = A / max(A.sum(), 1e-30)
    ad = np.abs(d) / h
    nd = 1.0 - np.clip(np.abs((N * sn).sum(1)), 0, 1)
    o = np.argsort(ad)
    cw = np.cumsum(w[o])
    p90 = float(ad[o][min(np.searchsorted(cw, 0.9), len(o) - 1)])
    return {"mean_h": float((w * ad).sum()), "p90_h": p90, "nrm_dev": float((w * nd).sum())}


BIAS_CLUSTERS = 16    # systematic-error test: the region is cut into this many spatial patches ...
BIAS_H = 0.25         # ... and the area-weighted RMS of their MEAN signed residuals must stay <= this (h): noise
                      # averages out inside a patch, a shape that is not the term does not (organic bulges). Set on
                      # the FS13 synthetic props (true primitives <= 0.15 h at noise 0.3 h; free-form bands 0.22-0.58 h)
MAX_MISSES = 3        # detection rounds without a new region before the search stops


def _bias(kind, p, C, A, h) -> float:
    if len(C) < 2 * BIAS_CLUSTERS:
        return 0.0
    d, _ = surface_eval(kind, p, C)
    # farthest-point seeds (deterministic: start at the first face), nearest-seed patches
    seeds = [0]
    dist = np.linalg.norm(C - C[0], axis=1)
    for _ in range(BIAS_CLUSTERS - 1):
        k = int(np.argmax(dist))
        seeds.append(k)
        dist = np.minimum(dist, np.linalg.norm(C - C[k], axis=1))
    _, lab = cKDTree(C[seeds]).query(C)
    wa = np.bincount(lab, weights=A, minlength=len(seeds))
    md = np.bincount(lab, weights=A * d, minlength=len(seeds)) / np.maximum(wa, 1e-30)
    return float(np.sqrt((wa * md ** 2).sum() / max(wa.sum(), 1e-30)) / h)


def _nparams(kind):
    return {"plane": 3, "sphere": 4, "cylinder": 5, "cone": 6}[kind]


def _axis_init(P: np.ndarray, Nn: np.ndarray, w: np.ndarray) -> dict[str, Any] | None:
    """Axis of a surface of revolution from its normals: n . a is constant on a cylinder (0) and on a cone, so the axis
    is the direction of least variance of the normals; the axis point is the least-squares meeting point of the normal
    lines projected on the plane across the axis."""
    ww = w / w.sum()
    mu = (Nn * ww[:, None]).sum(0)
    Q = (Nn - mu) * np.sqrt(ww)[:, None]
    _, ev = np.linalg.eigh(Q.T @ Q)
    a = ev[:, 0]
    u, v = _frame(a)
    p2 = np.c_[P @ u, P @ v]
    n2 = np.c_[Nn @ u, Nn @ v]
    ln = np.linalg.norm(n2, axis=1)
    ok = ln > 0.2
    if ok.sum() < 6:
        return None
    n2 = n2[ok] / ln[ok, None]
    M = np.zeros((2, 2))
    b = np.zeros(2)
    for wi, ni, pi in zip(ww[ok], n2, p2[ok]):
        Pm = np.eye(2) - np.outer(ni, ni)
        M += wi * Pm
        b += wi * Pm @ pi
    if abs(np.linalg.det(M)) < 1e-12:
        return None
    c = np.linalg.solve(M, b)
    pt = c[0] * u + c[1] * v + a * float((P @ a).mean())
    rho = np.linalg.norm((P - pt) - np.outer((P - pt) @ a, a), axis=1)
    return {"axis": a, "point": pt, "radius": float(np.median(rho))}


def _refit(kind, p, C, N, A, sel, h, rng):
    """Least-squares refit on the region; plane / cylinder / cone compete by residual + terms.PRICE per parameter."""
    idx = np.nonzero(sel)[0]
    if len(idx) > FIT_SAMPLE:
        idx = np.sort(rng.choice(idx, FIT_SAMPLE, replace=False, p=A[idx] / A[idx].sum()))
    P, Nn, w = C[idx], N[idx], A[idx]
    if kind == "sphere":
        q = fit_sphere(P, p)
        return ("sphere", q) if q else (kind, p)
    cands = [("plane", fit_plane(P, w))]
    if kind != "plane":
        init = _axis_init(P, Nn, w)
        for ini in ([init] if init is not None else []) + ([p] if kind == "cylinder" else []):
            cone = fit_cone(P, ini, h)
            if cone is not None:
                cands.append(("cone", cone))
            cyl = fit_cylinder(P, Nn, ini)
            if cyl is not None:
                cands.append(("cylinder", cyl))
                cone = fit_cone(P, cyl, h)
                if cone is not None:
                    cands.append(("cone", cone))
    best = None
    for k, q in cands:
        r = _residual(k, q, P, Nn, w, h)
        score = r["mean_h"] + 0.05 * _nparams(k)
        if best is None or score < best[0]:
            best = (score, k, q)
    return best[1], best[2]


def propose(V: np.ndarray, F: np.ndarray, h: float, accept_h: float, cover_h: float, w_nrm: float,
            max_regions: int = MAX_REGIONS) -> list[dict[str, Any]]:
    """Primitive regions inside ONE component (V, F local). Returns a list of proposals:
    {kind, params, faces (local face ids), residual {...}, accepted, why}. Deterministic (fixed seed)."""
    rng = np.random.default_rng(SEED)
    C, N, A = face_geom(V, F)
    nF = len(F)
    if nF < MIN_FACES:
        return []
    adj = face_adjacency(F)
    N = smooth_normals(N, A, adj)
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    eps = EPS_H * h
    cos_a = math.cos(math.radians(ALPHA_DEG))
    atot = float(A.sum())
    tree = cKDTree(C)
    free = np.ones(nF, bool)
    out: list[dict[str, Any]] = []
    misses = 0
    for _round in range(max_regions + MAX_MISSES):
        if len(out) >= max_regions or misses >= MAX_MISSES:
            break
        fi = np.nonzero(free)[0]
        if len(fi) < MIN_FACES or A[fi].sum() < MIN_AREA_SHARE * atot:
            break
        pw = A[fi] / A[fi].sum()
        sample = fi if len(fi) <= SCORE_SAMPLE else np.sort(rng.choice(fi, SCORE_SAMPLE, replace=False, p=pw))
        cands = []
        firsts = rng.choice(fi, ROUNDS_CAND, p=pw)
        for i in firsts:
            cands.append(_cand_plane(C, N, i))
            nb = tree.query_ball_point(C[i], NEIGH_FRAC * diag)
            nb = [j for j in nb if free[j] and j != i]
            if not nb:
                continue
            j = nb[int(rng.integers(len(nb)))]
            for mk in (_cand_cylinder, _cand_sphere):
                c = mk(C, N, i, j)
                if c is not None:
                    if c[0] in ("cylinder", "sphere") and not (h < c[1]["radius"] < diag):
                        continue
                    cands.append(c)
            if len(nb) > 1:
                k2 = nb[int(rng.integers(len(nb)))]
                if k2 != j:
                    c = _cand_cone(C, N, i, j, k2)
                    if c is not None and np.linalg.norm(c[1]["apex"] - C[i]) < 2 * diag:
                        cands.append(c)
        scores = []
        for k, (kind, p) in enumerate(cands):
            s = float(A[sample][_inliers(kind, p, C[sample], N[sample], eps, cos_a)].sum())
            scores.append((-s, k))
        scores.sort()
        best = None
        for _s, k in scores[:TOP_EVAL]:
            kind, p = cands[k]
            sel = free & _inliers(kind, p, C, N, eps, cos_a)
            if sel.sum() < MIN_FACES:
                continue
            for _it in range(2):   # largest connected inlier set -> refit -> regrow
                lab = _components(nF, adj, sel)
                if (lab >= 0).sum() == 0:
                    break
                la = np.bincount(lab[lab >= 0], weights=A[lab >= 0])
                sel = lab == int(np.argmax(la))
                if sel.sum() < MIN_FACES:
                    break
                kind, p = _refit(kind, p, C, N, A, sel, h, rng)
                sel = free & _inliers(kind, p, C, N, eps, cos_a)
            lab = _components(nF, adj, sel)
            if (lab >= 0).sum() == 0:
                continue
            la = np.bincount(lab[lab >= 0], weights=A[lab >= 0])
            sel = lab == int(np.argmax(la))
            ar = float(A[sel].sum())
            if sel.sum() >= MIN_FACES and (best is None or ar > best[0]):
                best = (ar, kind, p, sel)
        if best is None or best[0] < MIN_AREA_SHARE * atot:
            misses += 1
            continue
        ar, kind, p, sel = best
        res = _residual(kind, p, C[sel], N[sel], A[sel], h)
        res["bias_h"] = _bias(kind, p, C[sel], A[sel], h)
        loss = res["mean_h"] + w_nrm * res["nrm_dev"]
        acc = loss <= accept_h and res["p90_h"] <= cover_h and res["bias_h"] <= BIAS_H
        why = (f"residual {loss:.2f} h <= {accept_h} h, p90 {res['p90_h']:.2f} h <= {cover_h} h, systematic "
               f"{res['bias_h']:.2f} h <= {BIAS_H} h" if acc else
               f"rejected: residual {loss:.2f} h (bound {accept_h}), p90 {res['p90_h']:.2f} h (bound {cover_h}), "
               f"systematic {res['bias_h']:.2f} h (bound {BIAS_H}): the surface is not this term")
        out.append({"kind": kind, "params": {k: (np.asarray(v).tolist() if isinstance(v, np.ndarray) else v)
                                             for k, v in p.items()},
                    "faces": np.nonzero(sel)[0], "area_share": ar / atot, "face_share": float(sel.sum() / nF),
                    "residual": {**res, "loss_h": loss}, "accepted": bool(acc), "why": why})
        free &= ~sel
    return out


# ------------------------------------------------------------------ triangulation helpers

def _boundary_loops(Fs: np.ndarray) -> list[list[int]] | None:
    """Directed boundary loops of a face set (half-edges used once, in the faces' orientation). None = not simple."""
    he = np.vstack([Fs[:, [0, 1]], Fs[:, [1, 2]], Fs[:, [2, 0]]])
    key = {}
    for a, b in he.tolist():
        key[(a, b)] = key.get((a, b), 0) + 1
    bnd = [(a, b) for (a, b), c in key.items() if c == 1 and (b, a) not in key]
    if any(c > 1 for c in key.values()):
        return None
    nxt: dict[int, int] = {}
    for a, b in bnd:
        if a in nxt:
            return None          # pinch: two boundary edges leave one vertex
        nxt[a] = b
    loops, seen = [], set()
    for s in sorted(nxt):
        if s in seen:
            continue
        lp, v = [], s
        for _ in range(len(nxt) + 1):
            if v in seen:
                break
            seen.add(v)
            lp.append(v)
            v = nxt.get(v, -1)
            if v == -1:
                return None
        if v != s:
            return None
        loops.append(lp)
    return loops


def _area2(P: np.ndarray) -> float:
    x, y = P[:, 0], P[:, 1]
    return float(0.5 * (x * np.roll(y, -1) - np.roll(x, -1) * y).sum())


def _point_in_tri(p, a, b, c):
    def cr(o, u, v):
        return (u[0] - o[0]) * (v[1] - o[1]) - (u[1] - o[1]) * (v[0] - o[0])
    d1, d2, d3 = cr(a, b, p), cr(b, c, p), cr(c, a, p)
    return d1 >= -1e-15 and d2 >= -1e-15 and d3 >= -1e-15


def ear_clip(P2: np.ndarray, ids: list[int] | None = None) -> list[tuple[int, int, int]] | None:
    """Ear clipping of a simple polygon (indices into P2, any orientation); triangles in CCW order of the 2D frame.
    `ids` (optional): the vertex each polygon corner stands for (a cut polygon repeats some): an ear whose three
    corners are not three different vertices is never clipped."""
    n = len(P2)
    if n < 3:
        return None
    idx = list(range(n))
    if _area2(P2) < 0:
        idx.reverse()
    tris = []
    guard = 0
    while len(idx) > 3 and guard < 4 * n * n:
        guard += 1
        m = len(idx)
        found = False
        for k in range(m):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % m]
            if ids is not None and len({ids[i0], ids[i1], ids[i2]}) < 3:
                continue
            a, b, c = P2[i0], P2[i1], P2[i2]
            cr = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if cr <= 1e-14 * max(1.0, float(np.abs(P2).max()) ** 2):
                continue
            ok = True
            for j in idx:
                if j in (i0, i1, i2) or (ids is not None and ids[j] in (ids[i0], ids[i1], ids[i2])):
                    continue
                if _point_in_tri(P2[j], a, b, c):
                    ok = False
                    break
            if ok:
                tris.append((i0, i1, i2))
                del idx[k]
                found = True
                break
        if not found:
            return None
    if len(idx) == 3:
        if ids is not None and len({ids[idx[0]], ids[idx[1]], ids[idx[2]]}) < 3:
            return None
        tris.append((idx[0], idx[1], idx[2]))
    return tris


def _seg_inside(P2loops: list[np.ndarray], q: np.ndarray) -> bool:
    inside = False
    for L in P2loops:
        x, y = L[:, 0], L[:, 1]
        x2, y2 = np.roll(x, -1), np.roll(y, -1)
        cond = ((y > q[1]) != (y2 > q[1]))
        xs = x + (q[1] - y) * (x2 - x) / np.where(y2 - y == 0, 1e-30, y2 - y)
        inside ^= bool((cond & (q[0] < xs)).sum() % 2)
    return inside


def delaunay_holes(P2: np.ndarray, loops_local: list[list[int]]) -> list[tuple[int, int, int]] | None:
    """Polygon with holes: Delaunay of the loop vertices, keep triangles inside (even-odd), accept only when every
    boundary edge is present and the count is n + 2 holes - 2 (else None: no Steiner points are added)."""
    from scipy.spatial import Delaunay
    try:
        dt = Delaunay(P2)
    except Exception:
        return None
    Ls = [P2[lp] for lp in loops_local]
    keep = [s for s in dt.simplices if _seg_inside(Ls, P2[s].mean(0))]
    nh = len(loops_local) - 1
    if len(keep) != len(P2) + 2 * nh - 2:
        return None
    E = set()
    for s in keep:
        for k in range(3):
            E.add(tuple(sorted((int(s[k]), int(s[(k + 1) % 3])))))
    for lp in loops_local:
        for k in range(len(lp)):
            if tuple(sorted((lp[k], lp[(k + 1) % len(lp)]))) not in E:
                return None
    out = []
    for s in keep:
        a, b, c = P2[s]
        cr = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        out.append((int(s[0]), int(s[1]), int(s[2])) if cr > 0 else (int(s[0]), int(s[2]), int(s[1])))
    return out


def zip_rings(ta: np.ndarray, tb: np.ndarray) -> list[tuple[str, int, str, int, str, int]]:
    """Two closed rings given by their angle (increasing, unwrapped, one full turn each). Greedy strip: advance the ring
    whose next vertex has the smaller angle (Fuchs-Kedem-Uselton style shortest-diagonal rule on the angle)."""
    m, n = len(ta), len(tb)
    # align: start b at the vertex nearest in angle to a[0]
    off = (tb - ta[0] + math.pi) % (2 * math.pi) - math.pi
    j0 = int(np.argmin(np.abs(off)))
    tb = np.roll(tb, -j0)
    tb = ta[0] + ((tb - ta[0] + math.pi) % (2 * math.pi) - math.pi)
    tb = np.r_[tb[0], tb[0] + np.cumsum(((np.diff(tb) + math.pi) % (2 * math.pi)) - math.pi)]
    order_b = [(k + j0) % n for k in range(n)]
    ta_ext = np.r_[ta, ta[0] + 2 * math.pi]
    tb_ext = np.r_[tb, tb[0] + 2 * math.pi]
    i = j = 0
    tris = []
    while i < m or j < n:
        adv_a = j >= n or (i < m and ta_ext[i + 1] <= tb_ext[j + 1])
        if adv_a:
            tris.append(("a", i % m, "a", (i + 1) % m, "b", order_b[j % n]))
            i += 1
        else:
            tris.append(("a", i % m, "b", order_b[(j + 1) % n], "b", order_b[j % n]))
            j += 1
    return tris


# ------------------------------------------------------------------ emission on the cooked mesh

def _unwrap_loop(theta: np.ndarray) -> np.ndarray:
    d = (np.diff(np.r_[theta, theta[0]]) + math.pi) % (2 * math.pi) - math.pi
    return float(d.sum()), np.r_[theta[0], theta[0] + np.cumsum(d[:-1])]


def _param2d(kind: str, p: dict[str, Any], X: np.ndarray, center_dir: np.ndarray | None = None):
    if kind == "plane":
        n = np.asarray(p["normal"])
        u, v = _frame(n)
        Q = X - np.asarray(p["point"])
        return np.c_[Q @ u, Q @ v], n
    a = np.asarray(p["axis"])
    u, v = _frame(a)
    base = np.asarray(p["point"] if kind == "cylinder" else p["apex"])
    Q = X - base
    th = np.arctan2(Q @ v, Q @ u)
    z = Q @ a
    return th, z


def _triangulate_piece(kind: str, p: dict[str, Any], V: np.ndarray, loops: list[list[int]],
                       ref_normal: np.ndarray) -> tuple[list[tuple[int, int, int]] | None, str]:
    """Triangles (global vertex ids) over the piece's boundary loops only; orientation fixed afterwards."""
    if any(len(lp) > MAX_LOOP for lp in loops):
        return None, "boundary loop too long"
    allv = [v for lp in loops for v in lp]
    if len(set(allv)) != len(allv):
        return None, "boundary loops share a vertex"
    if kind == "plane":
        P2, _n = _param2d(kind, p, V[allv])
        loc, k = [], 0
        for lp in loops:
            loc.append(list(range(k, k + len(lp))))
            k += len(lp)
        if len(loops) == 1:
            t = ear_clip(P2)
        else:
            t = delaunay_holes(P2, loc)
        if t is None:
            return None, "plane: the boundary polygon could not be triangulated without new points"
        return [(allv[a], allv[b], allv[c]) for a, b, c in t], "plane"
    # cylinder / cone
    turns, ths, zs = [], [], []
    for lp in loops:
        th, z = _param2d(kind, p, V[lp])
        tot, thu = _unwrap_loop(th)
        turns.append(tot / (2 * math.pi))
        ths.append(thu)
        zs.append(z)
    rings = [i for i, t in enumerate(turns) if abs(abs(t) - 1) < 0.25]
    discs = [i for i, t in enumerate(turns) if abs(t) < 0.25]
    if len(loops) == 2 and len(rings) == 2:
        out = []
        seqs = []
        for i in rings:
            lp, thu = loops[i], ths[i]
            if turns[i] < 0:
                lp, thu = lp[::-1], thu[::-1]
            seqs.append((lp, thu))
        if any(np.any(np.diff(t) <= 0) for _, t in seqs):
            return _unrolled_annulus(kind, p, V, seqs)
        (la, ta), (lb, tb) = seqs
        for tri in zip_rings(np.asarray(ta), np.asarray(tb)):
            ids = []
            for s, k in ((tri[0], tri[1]), (tri[2], tri[3]), (tri[4], tri[5])):
                ids.append(la[k] if s == "a" else lb[k])
            out.append(tuple(ids))
        return out, "two-ring strip"
    if len(loops) == 1 and len(discs) == 1:
        lp = loops[0]
        th, z = _param2d(kind, p, V[lp])
        _, thu = _unwrap_loop(th)
        if thu.max() - thu.min() >= 2 * math.pi - 1e-6:
            return None, "patch wraps the axis"
        r = float(p.get("radius", 1.0)) if kind == "cylinder" else float(np.mean(np.linalg.norm(
            V[lp] - np.asarray(p["apex"]), axis=1)) * math.sin(p["half_angle"]))
        t = ear_clip(np.c_[r * thu, z])
        if t is None:
            return None, "unrolled patch could not be ear-clipped"
        return [(lp[a], lp[b], lp[c]) for a, b, c in t], "unrolled ear clipping"
    return None, f"{kind}: unsupported boundary ({len(loops)} loops, turns {[round(t, 2) for t in turns]})"


def _unrolled_annulus(kind, p, V, seqs):
    """Annulus whose rings are not monotone around the axis: cut it open along the shortest link between the rings and
    ear-clip the unrolled (r theta, z) polygon (the cut vertices appear twice, at theta and theta + 2 pi)."""
    (la, ta), (lb, tb) = seqs
    za = _param2d(kind, p, V[la])[1]
    zb = _param2d(kind, p, V[lb])[1]
    r = (float(p["radius"]) if kind == "cylinder" else
         float(np.mean(np.linalg.norm(V[la + lb] - np.asarray(p["apex"]), axis=1)) * math.sin(p["half_angle"])))
    # cut at the pair (i, j) closest in the unrolled plane
    ta_m = np.asarray(ta) % (2 * math.pi)
    tb_m = np.asarray(tb) % (2 * math.pi)
    dth = np.abs(((ta_m[:, None] - tb_m[None, :]) + math.pi) % (2 * math.pi) - math.pi) * r
    dz = np.abs(za[:, None] - zb[None, :])
    i, j = np.unravel_index(int(np.argmin(dth ** 2 + dz ** 2)), dth.shape)
    ia = [(i + k) % len(la) for k in range(len(la) + 1)]
    ib = [(j - k) % len(lb) for k in range(len(lb) + 1)]
    # unwrap a's sequence relative to its start, b's likewise (b runs backwards)
    ta_u = ta_m[i] + np.r_[0.0, np.cumsum(((np.diff(np.asarray(ta)[ia]) + math.pi) % (2 * math.pi)) - math.pi)]
    tb_u = tb_m[j] + np.r_[0.0, np.cumsum(((np.diff(np.asarray(tb)[ib]) + math.pi) % (2 * math.pi)) - math.pi)]
    if abs(ta_m[i] - tb_m[j]) > math.pi:
        tb_u += 2 * math.pi * np.sign(ta_m[i] - tb_m[j])
    poly_ids = [la[k] for k in ia] + [lb[k] for k in ib]
    P2 = np.c_[np.r_[ta_u, tb_u] * r, np.r_[za[ia], zb[ib]]]
    t = ear_clip(P2, poly_ids)
    if t is None:
        return None, "unrolled annulus could not be ear-clipped"
    out = [(poly_ids[a], poly_ids[b], poly_ids[c]) for a, b, c in t]
    if any(len({a, b, c}) < 3 for a, b, c in out):
        return None, "unrolled annulus: degenerate triangle at the cut"
    return out, "unrolled annulus ear clipping"


def _edges_undirected(F: np.ndarray) -> np.ndarray:
    return np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)


def _fans_and_euler(F: np.ndarray):
    """({vertex: number of fans its faces form (faces joined through an edge at the vertex)}, V - E + F)."""
    F = np.asarray(F, np.int64)
    fans: dict[int, int] = {}
    inc: dict[int, list[int]] = {}                  # vertex -> its face rows, ascending; one pass over F, not one per vertex
    for r, row in enumerate(F.tolist()):
        for x in set(row):
            inc.setdefault(x, []).append(r)
    for v in sorted(inc):
        rows = inc[v]
        par = {r: r for r in rows}

        def find(r):
            while par[r] != r:
                par[r] = par[par[r]]
                r = par[r]
            return r
        by_nb: dict[int, int] = {}
        for r in rows:
            for x in F[r].tolist():
                if x != v:
                    if x in by_nb:
                        par[find(r)] = find(by_nb[x])
                    else:
                        by_nb[x] = r
        fans[v] = len({find(r) for r in rows})
    return fans, len(fans) - len(np.unique(_edges_undirected(F), axis=0)) + len(F)


def _check_patch(kind, p, V, S_F, T_F, rest_F, tol, closed) -> str | None:
    """None = valid stitch; else the reason it is dropped."""
    if len(T_F) >= len(S_F):
        return f"no saving ({len(T_F)} >= {len(S_F)} faces)"
    T_F = np.asarray(T_F, np.int64)
    # boundary half-edges must be identical (same vertices, same direction): no gap, no T-junction
    def bnd(Fx):
        he = np.vstack([Fx[:, [0, 1]], Fx[:, [1, 2]], Fx[:, [2, 0]]])
        s = {tuple(e) for e in he.tolist()}
        return {e for e in s if (e[1], e[0]) not in s}
    bS, bT = bnd(S_F), bnd(T_F)
    if bS != bT:
        return "boundary of the new triangles differs from the old one"
    # interior edges of T must be used exactly twice inside T and not exist in the rest (non-manifold otherwise)
    eT = _edges_undirected(T_F)
    u, c = np.unique(eT, axis=0, return_counts=True)
    if (c > 2).any():
        return "new triangles reuse an edge"
    inner = {tuple(e) for e, k in zip(u.tolist(), c.tolist()) if k == 2}
    if len(rest_F):
        eR = {tuple(e) for e in _edges_undirected(rest_F).tolist()}
        if inner & eR:
            return "a new edge duplicates an edge of the rest (non-manifold)"
    # topology: no vertex may split into more fans than before, and the Euler characteristic must stay (a pinch or a
    # cut-and-capped piece has the same boundary half-edges and edge counts but another surface)
    fS, xS = _fans_and_euler(S_F)
    fT, xT = _fans_and_euler(T_F)
    if any(n > fS.get(v, 1) for v, n in fT.items()):
        return "new triangles pinch a vertex (its link is not a single fan)"
    if xT != xS:
        return f"new triangles change the Euler characteristic ({xS} -> {xT})"
    # geometry: area, deviation from the surface, folds
    A = V[T_F]
    cr = np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0])
    ar = np.linalg.norm(cr, axis=1)
    if (ar <= 1e-14 * max(1.0, float(np.abs(V).max()) ** 2)).any():
        return "degenerate new triangle"
    bary = np.array([[1 / 3, 1 / 3, 1 / 3], [0.5, 0.5, 0], [0, 0.5, 0.5], [0.5, 0, 0.5],
                     [2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]])
    Q = np.einsum("kj,fjd->fkd", bary, A).reshape(-1, 3)
    d, _ = surface_eval(kind, p, Q)
    QS = np.einsum("kj,fjd->fkd", bary, V[S_F]).reshape(-1, 3)
    dS = float(np.abs(surface_eval(kind, p, QS)[0]).max())
    lim = max(tol, dS)
    if float(np.abs(d).max()) > lim:
        return (f"new triangles leave the surface by {float(np.abs(d).max()):.3g} > max(tolerance {tol:.3g}, "
                f"the old faces' {dS:.3g})")
    nT = cr / ar[:, None]
    _, sn = surface_eval(kind, p, A.mean(1))
    cosv = (nT * sn).sum(1)
    sgn = np.sign(np.median(cosv)) or 1.0
    if (cosv * sgn < math.cos(math.radians(60.0))).any():
        return "a new triangle folds against the surface normal"
    return None


CLEAN_PASSES = 8   # selection clean-up passes (hole fill, pinch removal)
HOLE_MIN_FACES = 20   # an unlabelled set enclosed by one region joins it up to max(20 faces, 25 % of the region) ...
HOLE_MEAN_COS = 0.3  # a filled hole must face like the surface on average (caps: ~0; folds of the cook: 0.45-0.6)
HOLE_FRAC = 0.25      # ... (the redraw then also replaces it: it is checked against the surface like every face)


def _clean_selection(F: np.ndarray, adj: np.ndarray, sel_lab: np.ndarray, on_surface=None) -> np.ndarray:
    """Make every labelled face set a set of simple pieces: (1) a face whose three neighbours all carry label k joins k
    (single-face holes); (2) at a pinch vertex (two boundary edges of one label leave it) the label's faces around that
    vertex are released. Bounded passes; deterministic."""
    sel = sel_lab.copy()
    n = len(F)
    nb = np.full((n, 3), -1)
    cnt = np.zeros(n, np.int64)
    for a, b in adj.tolist():
        if cnt[a] < 3:
            nb[a, cnt[a]] = b
            cnt[a] += 1
        if cnt[b] < 3:
            nb[b, cnt[b]] = a
            cnt[b] += 1
    for _ in range(2):
        cand = (sel < 0) & (cnt == 3)
        if not cand.any():
            break
        l3 = sel[nb[cand]]
        same = (l3[:, 0] >= 0) & (l3[:, 0] == l3[:, 1]) & (l3[:, 1] == l3[:, 2])
        idx = np.nonzero(cand)[0][same]
        for f_, k_ in zip(idx.tolist(), l3[same, 0].tolist()):
            if on_surface is None or bool(on_surface(k_, np.array([f_])).all()):
                sel[f_] = k_
    # holes: a connected set of unlabelled faces bordered only by label k, small against k, joins k
    free = sel < 0
    if free.any() and (sel >= 0).any():
        hl = _components(n, adj, free)
        cross = adj[(hl[adj[:, 0]] >= 0) != (hl[adj[:, 1]] >= 0)]
        hole_of = np.where(hl[cross[:, 0]] >= 0, hl[cross[:, 0]], hl[cross[:, 1]])
        lab_of = np.where(hl[cross[:, 0]] >= 0, sel[cross[:, 1]], sel[cross[:, 0]])
        nk = np.bincount(np.maximum(sel, 0), weights=(sel >= 0).astype(float))
        size = np.bincount(hl[hl >= 0])
        border: dict[int, set] = {}
        for hh, ll in zip(hole_of.tolist(), lab_of.tolist()):
            border.setdefault(hh, set()).add(ll)
        # a hole that also touches the mesh outside every labelled set has another label (-1) in its border
        for hh, labs in sorted(border.items()):
            if len(labs) == 1:
                k = next(iter(labs))
                if k >= 0 and size[hh] <= max(HOLE_MIN_FACES, HOLE_FRAC * nk[k]):
                    idx = np.nonzero(hl == hh)[0]
                    if on_surface is None or bool(on_surface(k, idx).all()):
                        sel[idx] = k
    for _ in range(CLEAN_PASSES):
        changed = False
        for k in sorted(set(sel[sel >= 0].tolist())):
            fk = np.nonzero(sel == k)[0]
            Fk = F[fk]
            he = np.vstack([Fk[:, [0, 1]], Fk[:, [1, 2]], Fk[:, [2, 0]]])
            hs = {tuple(e) for e in he.tolist()}
            out_deg: dict[int, int] = {}
            for a, b in hs:
                if (b, a) not in hs:
                    out_deg[a] = out_deg.get(a, 0) + 1
            pinch = np.array([v for v, d in out_deg.items() if d > 1], np.int64)
            if len(pinch):
                hit = np.isin(Fk, pinch).any(1)
                sel[fk[hit]] = -1
                changed = True
        if not changed:
            break
    return sel


def apply_to_mesh(V: np.ndarray, F: np.ndarray, props: list[dict[str, Any]], in_C: np.ndarray,
                  in_label: np.ndarray, h: float, resolution: float, closed: bool) -> tuple[np.ndarray, np.ndarray, list]:
    """Replace the faces of the cooked mesh (V, F) that lie on accepted ruled regions by triangulations of their own
    boundary loops. `in_C` = input face centroids, `in_label` = proposal index per input face (-1 = none).
    Returns (V', F', per-piece report). Never makes the mesh less closed: each piece is checked and dropped on failure."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    rows: list[dict[str, Any]] = []
    if len(F) == 0 or not props:
        return V, F, rows
    tol = max(TRANSFER_TOL_H * h, TRANSFER_RES_FRAC * resolution)   # face centroids (a coarse chord sags)
    tol_v = TRANSFER_TOL_H * h                                        # vertices: on the surface at the INPUT's scale,
    # so a cooked face that spans real detail (gear teeth, a fillet) is never taken, whatever the level's resolution
    C, N, _A = face_geom(V, F)
    _, nn = cKDTree(in_C).query(C)
    lab = in_label[nn]
    cos_a = math.cos(math.radians(ALPHA_DEG + 10.0))
    sel_lab = np.full(len(F), -1)
    for k, pr in enumerate(props):
        if not pr.get("accepted") or pr["kind"] not in EMIT_KINDS:
            continue
        m = lab == k
        if not m.any():
            continue
        kind, p = pr["kind"], pr["params"]
        d, sn = surface_eval(kind, p, C[m])
        ok = (np.abs(d) <= tol) & (np.abs((N[m] * sn).sum(1)) >= cos_a)
        dv = np.abs(surface_eval(kind, p, V[F[m]].reshape(-1, 3))[0]).reshape(-1, 3).max(1)
        ok &= dv <= tol_v
        idx = np.nonzero(m)[0][ok]
        sel_lab[idx] = k
    adj = face_adjacency(F)

    def on_surface(k: int, idx: np.ndarray) -> np.ndarray:
        """Hole faces join a region only when every vertex lies within the vertex tolerance of its surface and the
        hole as a whole faces like the surface (area-weighted mean |cos| >= HOLE_MEAN_COS: small folds of the cook
        pass and are removed by the redraw; a cap whose rim lies on a cylinder does not)."""
        kind, p = props[k]["kind"], props[k]["params"]
        dv = np.abs(surface_eval(kind, p, V[F[idx]].reshape(-1, 3))[0]).reshape(-1, 3).max(1)
        _, sn = surface_eval(kind, p, C[idx])
        cs = np.abs((N[idx] * sn).sum(1))
        mean_cos = float((cs * _A[idx]).sum() / max(float(_A[idx].sum()), 1e-30))
        return (dv <= tol_v) & (mean_cos >= HOLE_MEAN_COS)

    sel_lab = _clean_selection(F, adj, sel_lab, on_surface)
    alive = np.ones(len(F), bool)
    newF: list[np.ndarray] = []
    for k in sorted(set(sel_lab[sel_lab >= 0].tolist())):
        pr = props[k]
        comp = _components(len(F), adj, sel_lab == k)
        for c in sorted(set(comp[comp >= 0].tolist())):
            piece = np.nonzero(comp == c)[0]
            row = {"proposal": k, "kind": pr["kind"], "faces_before": int(len(piece))}
            if len(piece) < 2:
                rows.append({**row, "emitted": False, "why": "single face"})
                continue
            S_F = F[piece]
            loops = _boundary_loops(S_F)
            if loops is None or not loops:
                rows.append({**row, "emitted": False, "why": "boundary not simple (pinch or closed piece)"})
                continue
            Vn = V
            T, how = _triangulate_piece(pr["kind"], pr["params"], Vn, loops, np.zeros(3))
            if T is None:
                rows.append({**row, "emitted": False, "why": how})
                continue
            T = np.asarray(T, np.int64)
            # orientation: the new boundary half-edges must run as the old ones
            def bset(Fx):
                he = np.vstack([Fx[:, [0, 1]], Fx[:, [1, 2]], Fx[:, [2, 0]]])
                s = {tuple(e) for e in he.tolist()}
                return {e for e in s if (e[1], e[0]) not in s}
            bS = bset(S_F)
            if bset(T) != bS and bset(T[:, ::-1]) == bS:
                T = T[:, ::-1]
            rest = np.vstack([F[alive & ~np.isin(np.arange(len(F)), piece)]] + newF) if (alive.any() or newF) else F[:0]
            why = _check_patch(pr["kind"], pr["params"], Vn, S_F, T, rest, tol, closed)
            if why is not None:
                rows.append({**row, "emitted": False, "why": why, "how": how})
                continue
            alive[piece] = False
            newF.append(T)
            rows.append({**row, "emitted": True, "faces_after": int(len(T)), "how": how})
    if not newF:
        return V, F, rows
    F2 = np.vstack([F[alive]] + newF)
    used, inv = np.unique(F2, return_inverse=True)
    return V[used], inv.reshape(F2.shape).astype(np.int64), rows


__all__ = ["propose", "apply_to_mesh", "surface_eval", "ear_clip", "zip_rings", "face_adjacency"]
