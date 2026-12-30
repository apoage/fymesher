"""FYM-FS3 family 2: HORN / CURVED SWEEP (generalised cylinder).

Math. A circular profile swept along a 3D spine with a radius function (T. O. Binford, "Visual perception by
computer", IEEE Conf. Systems and Control 1971: the generalised cylinder):
    spine  C(s), s in [0, 1]: clamped uniform cubic B-spline with m control points (m = 4..8, picked by BIC)
    radius r(s) = r0 + r1 s + r2 s^2
    solid  { p : min_s (|p - C(s)| - r(s)) <= 0 }  (canal surface = envelope of spheres) cut by the two end planes
           (flat caps; `caps: [start, end]`)
    sdf(p) = max( min_s(|p - C(s)| - r(s)),  -(p - C(0)).T(0),  (p - C(1)).T(1) )

Fit. (1) spine initialisation by geodesic level sets (F. Lazarus and A. Verroust, "Level set diagrams of polyhedral
objects", ACM Solid Modeling 1999): Dijkstra distance on the mesh edge graph from an extreme vertex (double sweep),
binned; bin centroids = initial spine polyline, mean bin radius = initial r(s). (2) least squares of the control points
and radius coefficients on the sdf residual of the input samples (scipy least_squares, soft-L1), the closest spine
parameter re-found on every evaluation (ICP-style alternation). The number of control points is chosen by BIC.

Emit per level (res = LEVEL_RES[level] * diag):
    stations: Douglas-Peucker on the dense (spine, radius) polyline; a point's deviation from a chord =
              spine deviation x (1 + r kappa) (the outer fibre of a bend) + radius deviation; tolerance res.
              Elbows (turn > 30 deg between neighbouring stations) get one extra ring at the arc-length midpoint.
    sides:    multiple of 4 with sagitta r_max (1 - cos(pi/n)) <= res / 2 (sides use the tighter tolerance, so a level
              ladder drops rings first, then sides); minimum 4.
    frames:   rotation-minimising frames by the double-reflection method (W. Wang, B. Juttler, D. Zheng, Y. Liu,
              "Computation of rotation minimizing frames", ACM TOG 2008), so quads do not twist.
Guides: every station ring as a guide loop (keep "soft"), the spine as a `flow` stroke.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import BSpline
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

try:
    from . import _fs3_core as core
except ImportError:
    import _fs3_core as core

FAMILY = "horn"
NS = 160  # dense spine samples for the closest-parameter search


# ------------------------------------------------------------------ spine

def _knots(m, k=3):
    inner = np.linspace(0, 1, m - k + 1)
    return np.concatenate([[0] * k, inner, [1] * k])


def spine_eval(ctrl, s, der=0):
    ctrl = np.asarray(ctrl, float)
    b = BSpline(_knots(len(ctrl)), ctrl, 3)
    return b(s, nu=der)


def radius_eval(rc, s):
    rc = np.asarray(rc, float)
    return rc[0] + rc[1] * s + rc[2] * s * s


def sdf(Pw, p, ns=NS, return_s=False):
    s = np.linspace(0, 1, ns)
    C = spine_eval(p["ctrl"], s)
    r = np.maximum(radius_eval(p["radius"], s), 1e-6)
    d = np.empty(len(Pw))
    si = np.empty(len(Pw), np.int64)
    step = max(1, 2_000_000 // ns)
    for a in range(0, len(Pw), step):
        q = Pw[a:a + step]
        D = np.linalg.norm(q[:, None, :] - C[None], axis=2) - r[None]
        j = D.argmin(1)
        si[a:a + step] = j
        d[a:a + step] = D[np.arange(len(q)), j]
    T0 = spine_eval(p["ctrl"], 0.0, 1)
    T1 = spine_eval(p["ctrl"], 1.0, 1)
    T0 /= np.linalg.norm(T0)
    T1 /= np.linalg.norm(T1)
    if p.get("caps", [True, True])[0]:
        d = np.maximum(d, -(Pw - C[0]) @ T0)
    if p.get("caps", [True, True])[1]:
        d = np.maximum(d, (Pw - C[-1]) @ T1)
    return (d, s[si]) if return_s else d


# ------------------------------------------------------------------ geodesic level-set spine (Lazarus-Verroust 1999)

def _edge_graph(V, F):
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    E = np.unique(np.sort(E, 1), axis=0)
    w = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
    n = len(V)
    return coo_matrix((np.concatenate([w, w]), (np.concatenate([E[:, 0], E[:, 1]]), np.concatenate([E[:, 1], E[:, 0]]))),
                      shape=(n, n)).tocsr()


def geodesic_spine(V, F, nbins=24):
    """Bin centroids of the geodesic distance from an extreme vertex (double sweep). Returns (points, radii, stats)."""
    G = _edge_graph(V, F)
    # use the largest connected piece reachable from vertex 0's component
    d0 = dijkstra(G, indices=int(np.argmax(V[:, 0])), directed=False)
    fin = np.isfinite(d0)
    a = int(np.argmax(np.where(fin, d0, -1)))
    da = dijkstra(G, indices=a, directed=False)
    fin = np.isfinite(da)
    b = int(np.argmax(np.where(fin, da, -1)))
    dmax = da[b]
    bins = np.clip((da[fin] / dmax * nbins).astype(int), 0, nbins - 1)
    Vf = V[fin]
    pts, rad = [], []
    for i in range(nbins):
        m = bins == i
        if m.sum() < 3:
            continue
        c = Vf[m].mean(0)
        pts.append(c)
        rad.append(np.linalg.norm(Vf[m] - c, axis=1).mean())
    return np.asarray(pts), np.asarray(rad), {"geodesic_length": float(dmax), "extremes": [a, b]}


def _fit_ctrl(points, m):
    """Least-squares clamped cubic B-spline through ordered points (chord-length parameters)."""
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    u = d / d[-1]
    t = _knots(m)
    A = np.stack([BSpline(t, np.eye(m)[i], 3)(u) for i in range(m)], 1)
    ctrl, *_ = np.linalg.lstsq(A, points, rcond=None)
    return ctrl, u


# ------------------------------------------------------------------ contract

def propose(region, ms=(4, 5, 6)):
    pts, rad, st = geodesic_spine(region["V"], region["F"])
    if len(pts) < 6:
        return []
    # extend the end points to the caps: the first / last bin centroids sit half a bin inside
    out = []
    for m in ms:
        ctrl, u = _fit_ctrl(pts, m)
        A = np.stack([np.ones_like(u), u, u * u], 1)
        rc, *_ = np.linalg.lstsq(A, rad, rcond=None)
        out.append({"family": FAMILY, "kind": "horn", "ctrl": ctrl.tolist(), "radius": rc.tolist(),
                    "caps": [True, True], "init": st})
    return out


def _pack(p):
    return np.concatenate([np.asarray(p["ctrl"], float).ravel(), np.asarray(p["radius"], float)])


def _unpack(v, m, caps):
    return {"family": FAMILY, "kind": "horn", "ctrl": v[:3 * m].reshape(m, 3).tolist(), "radius": v[3 * m:].tolist(),
            "caps": caps}


def _bic(res, k):
    n = len(res)
    return n * math.log(max(float(np.mean(res ** 2)), 1e-18)) + k * math.log(n)


def fit(candidate, region, n_fit=1000, seed=0):
    rng = np.random.default_rng(seed)
    P = region["P"]
    Pw = P[rng.choice(len(P), min(n_fit, len(P)), replace=False)]
    scale = region["diag"]
    m = len(candidate["ctrl"])
    caps = candidate.get("caps", [True, True])

    # end extension: the geodesic bins stop inside; extend the clamped ends outward along the end tangent
    c = np.asarray(candidate["ctrl"], float)
    f = lambda v: sdf(Pw, _unpack(v, m, caps), ns=64) / scale  # noqa: E731
    r = least_squares(f, _pack({"ctrl": c, "radius": candidate["radius"]}), loss="soft_l1", f_scale=0.01,
                      max_nfev=80, method="trf", x_scale="jac")
    Pw2 = P[rng.choice(len(P), min(2 * n_fit, len(P)), replace=False)]
    f2 = lambda v: sdf(Pw2, _unpack(v, m, caps), ns=128) / scale  # noqa: E731
    r = least_squares(f2, r.x, loss="soft_l1", f_scale=0.01, max_nfev=40, method="trf", x_scale="jac")
    p = _unpack(r.x, m, caps)
    res = f2(r.x) * scale
    p["fit"] = {"m": m, "bic": _bic(res, len(r.x)), "rms_rel": float(np.sqrt(np.mean(res ** 2))) / scale}
    V, F = emit(p, 0)[0]
    loss = core.common_loss(region, V, F, n=8000)
    loss["accepted"] = accept(loss, p)
    return p, loss


ACCEPT = {"d_in": 0.004, "d_in_p95": 0.012, "d_out": 0.004, "sil": 0.95, "ndev": 10.0, "elong": 3.0}


def elongation(p):
    s = np.linspace(0, 1, 200)
    C = spine_eval(p["ctrl"], s)
    L = float(np.linalg.norm(np.diff(C, axis=0), axis=1).sum())
    return L / max(float(np.mean(np.abs(radius_eval(p["radius"], s)))), 1e-12)


def accept(loss, p):
    return bool(loss["d_in"] <= ACCEPT["d_in"] and loss["d_in_p95"] <= ACCEPT["d_in_p95"] and loss["d_out"] <= ACCEPT["d_out"]
                and loss["sil"] >= ACCEPT["sil"] and loss["ndev"] <= ACCEPT["ndev"] and elongation(p) >= ACCEPT["elong"])


def search(region, seed=0):
    """Every spine size m; the winner by the COMMON loss + 2e-4 per control point (an accepted fit beats a
    non-accepted one first). The per-candidate BIC is recorded in params['fit']."""
    best = None
    for c in propose(region):
        p, loss = fit(c, region, seed=seed)
        key = (not loss["accepted"], loss["loss"] + 2e-4 * p["fit"]["m"])
        if best is None or key < best[2]:
            best = (p, loss, key)
    if best is None:  # too few geodesic bins for a spine (a small or compact part): no horn here
        return {"family": FAMILY, "kind": "none"}, {"accepted": False, "loss": float("inf"), "reason": "no spine"}
    return best[:2]


# ------------------------------------------------------------------ emit

def _rmf(C, T):
    """Double-reflection rotation-minimising frames (Wang et al. 2008)."""
    n = len(C)
    a = np.array([1.0, 0, 0]) if abs(T[0][0]) < 0.9 else np.array([0, 1.0, 0])
    r = np.cross(T[0], a)
    r /= np.linalg.norm(r)
    R = [r]
    for i in range(n - 1):
        v1 = C[i + 1] - C[i]
        c1 = v1 @ v1
        if c1 < 1e-30:
            R.append(R[-1])
            continue
        rL = R[-1] - (2 / c1) * (v1 @ R[-1]) * v1
        tL = T[i] - (2 / c1) * (v1 @ T[i]) * v1
        v2 = T[i + 1] - tL
        c2 = v2 @ v2
        ri = rL - (2 / c2) * (v2 @ rL) * v2 if c2 > 1e-30 else rL
        ri -= (ri @ T[i + 1]) * T[i + 1]
        R.append(ri / np.linalg.norm(ri))
    R = np.asarray(R)
    return R, np.cross(T, R)


def _dense(p, n=600):
    s = np.linspace(0, 1, n)
    C = spine_eval(p["ctrl"], s)
    D1 = spine_eval(p["ctrl"], s, 1)
    D2 = spine_eval(p["ctrl"], s, 2)
    T = D1 / np.linalg.norm(D1, axis=1, keepdims=True)
    kap = np.linalg.norm(np.cross(D1, D2), axis=1) / np.maximum(np.linalg.norm(D1, axis=1) ** 3, 1e-30)
    r = np.maximum(radius_eval(p["radius"], s), 1e-6)
    return s, C, T, kap, r


def _stations(C, r, kap, tol):
    """Douglas-Peucker with the outer-fibre deviation (iterative, bounded by len(C))."""
    keep = {0, len(C) - 1}
    stack = [(0, len(C) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        idx = np.arange(a + 1, b)
        ab = C[b] - C[a]
        L2 = max(ab @ ab, 1e-30)
        t = np.clip(((C[idx] - C[a]) @ ab) / L2, 0, 1)
        dev = np.linalg.norm(C[idx] - (C[a] + t[:, None] * ab), axis=1) * (1 + r[idx] * kap[idx])
        dev += np.abs(r[idx] - (r[a] + t * (r[b] - r[a])))
        j = int(np.argmax(dev))
        if dev[j] > tol:
            k = int(idx[j])
            keep.add(k)
            stack += [(a, k), (k, b)]
    return sorted(keep)


def term_diag(p):
    s = np.linspace(0, 1, 100)
    C = spine_eval(p["ctrl"], s)
    rmax = float(np.max(np.abs(radius_eval(p["radius"], s))))
    return float(np.linalg.norm(C.max(0) - C.min(0) + 2 * rmax))


def topology(p, level, res=None):
    res = core.level_res(level, term_diag(p)) if res is None else res
    s, C, T, kap, r = _dense(p)
    st = _stations(C, r, kap, res)
    extra = []
    for i in range(len(st) - 1):
        ang = math.degrees(math.acos(float(np.clip(T[st[i]] @ T[st[i + 1]], -1, 1))))
        if ang > 30 and st[i + 1] - st[i] >= 2:
            extra.append((st[i] + st[i + 1]) // 2)
    st = sorted(set(st) | set(extra))
    rmax = float(r.max())
    tol_s = res / 2
    n = 4 if tol_s >= rmax else 4 * max(1, math.ceil(math.pi / math.acos(max(-1.0, 1 - tol_s / rmax)) / 4))
    return {"stations": st, "rings": len(st), "elbow_rings": len(extra), "sides": int(min(n, 128)), "res": res}


def emit(p, level, res=None):
    t = topology(p, level, res)
    s, C, T, kap, r = _dense(p)
    N1, N2 = _rmf(C, T)
    n = t["sides"]
    ph = np.arange(n) * 2 * math.pi / n + math.pi / n
    rings = []
    for i in t["stations"]:
        rings.append(C[i] + r[i] * (np.cos(ph)[:, None] * N1[i] + np.sin(ph)[:, None] * N2[i]))
    caps = p.get("caps", [True, True])
    V, F = core.ring_stack(rings, cap_start=caps[0], cap_end=caps[1])
    return (V, F), guides(p, t, rings, C)


def guides(p, t, rings, C):
    loops = [{"id": f"horn_ring{i}", "points": np.round(R, 6).tolist(), "keep": "soft", "extra_loops": 0, "source": "auto"}
             for i, R in enumerate(rings)]
    strokes = [{"id": "horn_spine", "kind": "flow", "points": np.round(C[::10], 6).tolist(), "closed": False,
                "weight": 1.0, "source": "auto"}]
    return {"version": 1, "meta": {"model": "fymesher FS3 term library (horn)", "term": describe(p)},
            "strokes": strokes, "loops": loops}


def describe(p):
    if p.get("kind") == "none":
        return "(no spine: too few geodesic level sets)"
    c = np.asarray(p["ctrl"])
    r0, r1, r2 = p["radius"]
    pts = "; ".join("(" + ", ".join(f"{x:.3g}" for x in q) + ")" for q in c)
    return (f"sweep(circle, spine = cubic B-spline [{pts}], r(s) = {r0:.4g} + {r1:.4g} s + {r2:.4g} s^2, "
            f"caps={p.get('caps', [True, True])})")


# ------------------------------------------------------------------ recovery scoring

def param_errors(fit_p, true_p, n=400):
    """Spine: max distance between the curves (both directions, either orientation) / spine length; radius: max
    |r_fit - r_true| at matched arc length / max radius."""
    s = np.linspace(0, 1, n)
    Cf, Ct = spine_eval(fit_p["ctrl"], s), spine_eval(true_p["ctrl"], s)
    rf, rt = radius_eval(fit_p["radius"], s), radius_eval(true_p["radius"], s)

    def arclen(C):
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
        return d / d[-1], d[-1]
    uf, Lf = arclen(Cf)
    ut, Lt = arclen(Ct)
    best = None
    for flip in (False, True):
        C2, r2, u2 = (Cf[::-1], rf[::-1], 1 - uf[::-1]) if flip else (Cf, rf, uf)
        Ci = np.stack([np.interp(ut, u2, C2[:, k]) for k in range(3)], 1)
        ri = np.interp(ut, u2, r2)
        e = (float(np.linalg.norm(Ci - Ct, axis=1).max()) / Lt, float(np.abs(ri - rt).max()) / float(np.abs(rt).max()))
        if best is None or sum(e) < sum(best):
            best = e
    return {"spine": best[0], "radius": best[1], "length": abs(Lf - Lt) / Lt}


def recovered(err, tol=0.02):
    return bool(err["spine"] <= tol and err["radius"] <= tol and err["length"] <= tol)
