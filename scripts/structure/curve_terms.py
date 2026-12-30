"""FYM-S1b: CURVE TERMS. Every feature curve / planar loop found by the S1 detectors is described by the simplest
parametric function within tolerance (MDL: fewest free parameters whose P95 residual <= tol), and the fitted curves
are exported as a guide file in OUR schema (docs/API.md section 3, version 1).

Models and free-parameter counts (3D):
  line segment 6 (two end points) | circular arc 7 (two end points + bulge) | circle 6 (centre 3, normal 2, radius 1)
  | ellipse 8 (centre 3, orientation 3, two semi-axes) | composite chain of k line / arc pieces: closed 3k + #arcs, open
  3(k+1) + #arcs (shared vertices counted once) | cubic B-spline with m control points 3m (fallback) | polyline 3n
tol = 1.5 h on the P95 point-to-model distance (h = median mesh edge = voxel; fixed before the first run).

usage: python scripts/spikes/structure/curve_terms.py <s1_result.json> [--prog program.json] [--gt gt.json]
         [--guides-out g.json] [--out curves.json]
The `from_term` link (loop -> program term whose profile / face outline it is) is written to the --out JSON (the guide
schema rejects unknown keys, so it cannot live in the guide file; the loop ids are shared).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import make_lsq_spline
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
from common import fit_plane, hausdorff, out_dir, plane_frame, poly_length, resample  # noqa: E402

TOL_VOX = 1.5
# region-boundary fragments shorter than this are not curves (closed 4-point slivers at region corners); set after the
# first look at box_boss r0 (disclosed in STRUCTURE_SPIKE_v02.md)
MIN_PTS, MIN_LEN_VOX = 6, 6.0


# ---------------------------------------------------------------- primitive fits (return model dict + residuals)

def fit_line(P):
    c = P.mean(0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    d = vt[0]
    t = (P - c) @ d
    res = np.linalg.norm((P - c) - np.outer(t, d), axis=1)
    return {"type": "line", "a": (c + t.min() * d).tolist(), "b": (c + t.max() * d).tolist()}, res


def _circle2(X):
    A = np.c_[2 * X, np.ones(len(X))]
    b = (X ** 2).sum(1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cen = sol[:2]
    r = float(np.sqrt(max(sol[2] + cen @ cen, 1e-18)))
    return cen, r


def fit_circle(P, arc=False):
    c, n, u, v = fit_plane(P)
    X = np.c_[(P - c) @ u, (P - c) @ v]
    cen2, r = _circle2(X)
    off = (P - c) @ n
    rho = np.linalg.norm(X - cen2, axis=1)
    res = np.sqrt((rho - r) ** 2 + off ** 2)
    cen = c + cen2[0] * u + cen2[1] * v
    m = {"type": "arc" if arc else "circle", "c": cen.tolist(), "n": n.tolist(), "r": r, "u": u.tolist(), "v": v.tolist()}
    if arc:
        ang = np.unwrap(np.arctan2(X[:, 1] - cen2[1], X[:, 0] - cen2[0]))
        m["t0"], m["t1"] = float(ang[0]), float(ang[-1])
        if abs(m["t1"] - m["t0"]) > 2 * np.pi - 1e-6 or r > 50 * np.ptp(X, 0).max():
            res = np.full(len(P), np.inf)  # degenerate arc (a line in disguise or a full turn)
    return m, res


def fit_ellipse(P):
    """Fitzgibbon direct least squares in the best plane; residual = distance to a dense sampling of the ellipse."""
    c, n, u, v = fit_plane(P)
    X = np.c_[(P - c) @ u, (P - c) @ v]
    s = np.abs(X).max()
    x, y = X[:, 0] / s, X[:, 1] / s
    D = np.c_[x * x, x * y, y * y, x, y, np.ones_like(x)]
    S = D.T @ D
    C = np.zeros((6, 6))
    C[0, 2] = C[2, 0] = 2
    C[1, 1] = -1
    try:
        w, vec = np.linalg.eig(np.linalg.solve(S + 1e-12 * np.eye(6), C))
    except np.linalg.LinAlgError:
        return None, np.full(len(P), np.inf)
    w, vec = np.real(w), np.real(vec)
    ok = [k for k in range(6) if 4 * vec[0, k] * vec[2, k] - vec[1, k] ** 2 > 0]
    if not ok:
        return None, np.full(len(P), np.inf)
    a, b, cc, d, e, f = vec[:, ok[0]]
    M = np.array([[a, b / 2], [b / 2, cc]])
    x0 = np.linalg.solve(2 * M, -np.array([d, e]))
    k = -(f + 0.5 * np.array([d, e]) @ x0)
    ev, evec = np.linalg.eigh(M)
    if k <= 0 or (ev <= 0).any():
        return None, np.full(len(P), np.inf)
    ax = np.sqrt(k / ev) * s
    x0 = x0 * s
    t = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    E = x0 + (np.cos(t)[:, None] * ax[0]) * evec[:, 0] + (np.sin(t)[:, None] * ax[1]) * evec[:, 1]
    d2, _ = cKDTree(E).query(X)
    res = np.sqrt(d2 ** 2 + ((P - c) @ n) ** 2)
    cen = c + x0[0] * u + x0[1] * v
    e1 = evec[0, 0] * u + evec[1, 0] * v
    e2 = evec[0, 1] * u + evec[1, 1] * v
    return {"type": "ellipse", "c": cen.tolist(), "e1": (ax[0] * e1).tolist(), "e2": (ax[1] * e2).tolist()}, res


def fit_spline(P, closed, m):
    """Least-squares cubic B-spline with m control points on chord-length parameter (periodic via wrap padding)."""
    k = 3
    Q = np.vstack([P, P[:1]]) if closed else P
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    s = s / s[-1]
    if closed:
        pad = 3
        ext = np.vstack([Q[-pad - 1:-1], Q, Q[1:pad + 1]])
        se = np.r_[s[-pad - 1:-1] - 1, s, s[1:pad + 1] + 1]
        inner = np.linspace(0, 1, m - k + 1)
        dt = inner[1] - inner[0]
        tk = np.r_[inner[0] - dt * np.arange(k, 0, -1), inner, inner[-1] + dt * np.arange(1, k + 1)]
        tk = np.r_[se[0] - 1e-9, tk[(tk > se[0]) & (tk < se[-1])], se[-1] + 1e-9]
        tk = np.r_[[tk[0]] * k, tk, [tk[-1]] * k]
        Qe, sq = ext, se
    else:
        inner = np.linspace(0, 1, max(2, m - k + 1))
        tk = np.r_[[0.0] * k, inner, [1.0] * k]
        Qe, sq = Q, s
    sq = sq + np.arange(len(sq)) * 1e-12  # strictly increasing
    try:
        spl = make_lsq_spline(sq, Qe, tk, k=k)
    except (ValueError, np.linalg.LinAlgError):
        return None, np.full(len(P), np.inf)
    dense = spl(np.linspace(0, 1, max(400, 8 * len(P))))
    d, _ = cKDTree(dense).query(P)
    return {"type": "spline", "m": m, "pts": dense[:: max(1, len(dense) // 200)].tolist()}, d


# ---------------------------------------------------------------- composite (piecewise line / arc) segmentation

def _piece(P, tol, arcs=True):
    m, r = fit_line(P)
    if np.percentile(r, 95) <= tol:
        return m, r
    if arcs and len(P) >= 6:
        m2, r2 = fit_circle(P, arc=True)
        if np.percentile(r2, 95) <= tol:
            return m2, r2
    return None, r


def _reach(Q, i, tol, arcs):
    """Largest j > i such that Q[i..j] is one line / arc piece within tol (binary search; assumes monotone fit)."""
    lo, hi = i + 1, len(Q) - 1
    best = (lo, _piece(Q[i:lo + 1], tol, arcs)[0] or fit_line(Q[i:lo + 1])[0])
    while lo <= hi:
        mid = (lo + hi) // 2
        m, _ = _piece(Q[i:mid + 1], tol, arcs)
        if m is not None:
            best = (mid, m)
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def composite(P, closed, tol, arcs=True, n_starts=16):
    """Fewest line (and, if arcs, circular-arc) pieces within tol: greedy furthest reach (optimal for a fixed start when
    the fit test is monotone), over n_starts start points for loops; ties broken by the residual."""
    n = len(P)
    starts = sorted(set(np.linspace(0, n, n_starts, endpoint=False).astype(int))) if closed else [0]
    best = None
    for s0 in starts:
        order = np.r_[np.arange(s0, n), np.arange(0, s0)]
        if closed:
            order = np.r_[order, order[:1]]
        Q = P[order]
        pieces, i = [], 0
        while i < len(Q) - 1:
            j, m = _reach(Q, i, tol, arcs)
            pieces.append((order[i:j + 1], m))
            i = j
        if closed and len(pieces) < 2:
            continue
        nl = sum(m["type"] == "line" for _, m in pieces)
        na = len(pieces) - nl
        prm = (3 * len(pieces) if closed else 3 * (len(pieces) + 1)) + na
        res = np.zeros(n)
        for idx, m in pieces:
            r = fit_line(P[idx])[1] if m["type"] == "line" else fit_circle(P[idx], arc=True)[1]
            res[idx] = np.maximum(res[idx], r)
        key = (prm, float(np.percentile(res, 95)))
        if best is None or key < best[0]:
            best = (key, pieces, nl, na, res)
    if best is None:
        return None, np.full(n, np.inf)
    _, pieces, nl, na, res = best
    return {"type": "composite", "n_lines": nl, "n_arcs": na, "pieces": [m for _, m in pieces],
            "vertices": [P[idx[0]].tolist() for idx, _ in pieces] + ([] if closed else [P[pieces[-1][0][-1]].tolist()])}, res


def nparams(m, closed):
    t = m["type"]
    if t == "line":
        return 6
    if t == "arc":
        return 7
    if t == "circle":
        return 6
    if t == "ellipse":
        return 8
    if t == "composite":
        k = m["n_lines"] + m["n_arcs"]
        return (3 * k if closed else 3 * (k + 1)) + m["n_arcs"]
    if t == "spline":
        return 3 * m["m"]
    if t == "polyline":
        return 3 * m["n"]
    raise ValueError(t)


def describe(m):
    t = m["type"]
    if t == "composite":
        if m["n_arcs"] == 0:
            return f"lines:{m['n_lines']}"
        if m["n_lines"] == 0 and m["n_arcs"] == 1:
            return "arc"
        return f"lines:{m['n_lines']}+arcs:{m['n_arcs']}"
    if t == "spline":
        return f"spline:{m['m']}"
    return t


def fit_curve(P, closed, h, tol_vox=TOL_VOX):
    """All candidate models with params + P95 residual; choose the MDL model (fewest params within tol)."""
    tol = tol_vox * h
    P = np.asarray(P, float)
    cands = []

    def add(m, r):
        if m is not None and np.isfinite(r).all():
            cands.append({"model": m, "params": nparams(m, closed), "p95_vox": float(np.percentile(r, 95) / h),
                          "max_vox": float(r.max() / h)})
    if closed:
        add(*fit_circle(P))
        add(*fit_ellipse(P))
    else:
        add(*fit_line(P))
        add(*fit_circle(P, arc=True))
    add(*composite(P, closed, tol))
    add(*composite(P, closed, tol, arcs=False))  # lines only: the greedy line+arc split can let an arc swallow a corner
    for m in range(4 if closed else 4, max(5, len(P) // 3) + 1):
        sm, sr = fit_spline(P, closed, m)
        if sm is not None and np.percentile(sr, 95) <= tol:
            add(sm, sr)
            break
    ok = [c for c in cands if c["p95_vox"] <= tol_vox]
    if ok:
        best = min(ok, key=lambda c: (c["params"], c["p95_vox"]))
    else:
        best = {"model": {"type": "polyline", "n": len(P), "pts": P.tolist()}, "params": 3 * len(P), "p95_vox": 0.0, "max_vox": 0.0}
    return best, cands


def sample_model(m, closed, step):
    t = m["type"]
    if t == "line":
        a, b = np.array(m["a"]), np.array(m["b"])
        k = max(2, int(np.linalg.norm(b - a) / step) + 1)
        return a + np.linspace(0, 1, k)[:, None] * (b - a)
    if t in ("circle", "arc"):
        c, u, v, r = (np.array(m[k]) for k in ("c", "u", "v", "r"))
        t0, t1 = (0.0, 2 * np.pi) if t == "circle" else (m["t0"], m["t1"])
        k = max(8 if t == "circle" else 3, int(abs(t1 - t0) * float(r) / step) + 1)
        th = np.linspace(t0, t1, k, endpoint=(t == "arc"))
        return c + float(r) * (np.cos(th)[:, None] * u + np.sin(th)[:, None] * v)
    if t == "ellipse":
        c, e1, e2 = (np.array(m[k]) for k in ("c", "e1", "e2"))
        L = 2 * np.pi * np.sqrt((e1 @ e1 + e2 @ e2) / 2)
        th = np.linspace(0, 2 * np.pi, max(8, int(L / step)), endpoint=False)
        return c + np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2
    if t == "composite":
        out = []
        for p in m["pieces"]:
            s = sample_model(p, False, step)
            out.append(s[:-1])
        if not closed:
            out.append(sample_model(m["pieces"][-1], False, step)[-1:])
        return np.concatenate(out)
    if t in ("spline", "polyline"):
        return np.array(m["pts"])
    raise ValueError(t)


def sharp_profile(P, h, tol_vox=TOL_VOX, n_out=200):
    """Curve term -> profile polygon for the volume terms: a pure line chain becomes the polygon of the intersections of
    consecutive fitted lines (sharp corners restored); circle / ellipse / mixed chains are sampled from the model.
    Returns (points (n,3), description) or (None, description) if the MDL choice is a spline / polyline."""
    best, _ = fit_curve(P, True, h, tol_vox)
    m = best["model"]
    desc = describe(m)
    if m["type"] in ("spline", "polyline"):
        return None, desc
    if m["type"] == "composite" and m["n_arcs"] == 0 and m["n_lines"] >= 3:
        c, n, u, v = fit_plane(np.asarray(P, float))
        lines = []
        for pc in m["pieces"]:
            a, b = np.array(pc["a"]), np.array(pc["b"])
            a2, b2 = np.array([(a - c) @ u, (a - c) @ v]), np.array([(b - c) @ u, (b - c) @ v])
            lines.append((a2, b2 - a2))
        verts = []
        k = len(lines)
        for i in range(k):
            (p1, d1), (p2, d2) = lines[i - 1], lines[i]
            M = np.array([d1, -d2]).T
            if abs(np.linalg.det(M)) < 1e-9 * np.linalg.norm(d1) * np.linalg.norm(d2) or \
                    abs(d1[0] * d2[1] - d1[1] * d2[0]) < np.sin(np.radians(10)) * np.linalg.norm(d1) * np.linalg.norm(d2):
                verts.append(0.5 * (p1 + d1 + p2))  # near-parallel neighbours: keep the break point
                continue
            st = np.linalg.solve(M, p2 - p1)
            verts.append(p1 + st[0] * d1)
        V2 = np.array(verts)
        Q = c + V2[:, :1] * u + V2[:, 1:] * v
        return resample(Q, n_out), desc
    S = sample_model(m, True, h / 2)
    return resample(S, n_out), desc


# ---------------------------------------------------------------- ground truth for curves

def gt_loop_expect(L):
    k = L["kind"]
    if k in ("rect", "trapezoid", "rim", "floor"):
        return "lines:4"
    if k in ("hex", "L"):
        return "lines:6"
    if k == "circle":
        return "circle"
    if k == "D":
        return "lines:1+arcs:1"
    return None


def gt_segments(gt, step):
    """Sharp GT crease segments (deduplicated): list of (kind, points)."""
    segs = []
    for L in gt["loops"]:
        if not L["sharp"]:
            continue
        P = np.array(L["pts"])
        if L["kind"] == "circle":
            segs.append(("circle", resample(P, max(16, int(poly_length(P) / step)))))
        elif L["kind"] == "D":
            # the arc part and the chord (last two points)
            segs.append(("arc", resample(P[:-2], max(8, int(poly_length(P[:-2], False) / step)), closed=False)))
            ch = P[-2:]
            segs.append(("line", ch[0] + np.linspace(0, 1, max(2, int(np.linalg.norm(ch[1] - ch[0]) / step)))[:, None] * (ch[1] - ch[0])))
        else:
            for i in range(len(P)):
                a, b = P[i], P[(i + 1) % len(P)]
                segs.append(("line", a + np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / step)))[:, None] * (b - a)))
    out = []
    for kind, S in segs:  # a crease is listed by both adjacent faces (reversed): dedupe by mean + end points
        key = (S.mean(0), {tuple(np.round(S[0], 6)), tuple(np.round(S[-1], 6))})
        if any(k == kind and np.linalg.norm(T.mean(0) - key[0]) < 1e-6 and
               {tuple(np.round(T[0], 6)), tuple(np.round(T[-1], 6))} == key[1] for k, T in out):
            continue
        out.append((kind, S))
    return out


def expect_curve(P, closed, segs, h):
    """Expected description of a detected curve: the GT segments it runs along (>= 15 % of its points within 4h)."""
    if not segs:
        return None
    allp = np.concatenate([S for _, S in segs])
    sid = np.concatenate([np.full(len(S), i) for i, (_, S) in enumerate(segs)])
    d, j = cKDTree(allp).query(P)
    near = d <= 4 * h
    if near.mean() < 0.8:
        return None
    ids, cnt = np.unique(sid[j[near]], return_counts=True)
    ids = ids[cnt >= max(3, 0.15 * len(P))]
    kinds = [segs[i][0] for i in ids]
    nl = kinds.count("line")
    nc = len(kinds) - nl
    if nl == 0 and nc == 1:
        return "circle" if closed and kinds[0] == "circle" else "arc"
    if nl == 1 and nc == 0:
        return "line" if not closed else "lines:1"
    return f"lines:{nl}" if nc == 0 else f"lines:{nl}+arcs:{nc}"


def norm_desc(desc, closed):
    if not closed and desc == "lines:1":
        return "line"
    return desc


def match_loop_to_gt(L, gt, h):
    best, bd = None, np.inf
    P = np.array(L["pts"])
    for G in gt["loops"]:
        Q = np.array(G["pts"])
        if abs(np.dot(L["n"], G["normal"])) < 0.97:
            continue
        dg = float(np.linalg.norm(Q.max(0) - Q.min(0)))
        d = hausdorff(resample(P, 160), resample(Q, 160), 80)
        if d <= max(0.06 * dg, 4 * h) and d < bd:
            best, bd = G, d
    return best


# ---------------------------------------------------------------- from_term: loop -> program term profile

def term_outlines(spec, n_pts=160):
    """Closed planar outlines of a term (its profile / face boundaries) with their plane normals."""
    t = spec["type"]
    out = []
    if t == "extrusion":
        o, u, v, w = (np.array(spec[k], float) for k in ("origin", "u", "v", "w"))
        poly = resample(np.array(spec["poly"]), n_pts)
        for z, nm in ((0.0, "cap0"), (spec["depth"], "cap1")):
            out.append((nm, o + poly[:, :1] * u + poly[:, 1:] * v + z * w, w))
    elif t == "box":
        c, R, b = np.array(spec["c"]), np.array(spec["R"]), np.array(spec["half"])
        for k in range(3):
            o1, o2 = (k + 1) % 3, (k + 2) % 3
            sq = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float)
            for s in (-1, 1):
                P = c + s * b[k] * R[:, k] + (sq[:, :1] * b[o1]) * R[:, o1] + (sq[:, 1:] * b[o2]) * R[:, o2]
                out.append((f"face{k}{'+' if s > 0 else '-'}", resample(P, n_pts), R[:, k]))
    elif t in ("cyl", "cone"):
        a = np.array(spec["axis"], float)
        a /= np.linalg.norm(a)
        u, v = plane_frame(a)
        c = np.array(spec["c"])
        th = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
        for z, nm in ((spec["h0"], "cap0"), (spec["h1"], "cap1")):
            r = spec["r"] if t == "cyl" else spec["alpha"] * z + spec["beta"]
            out.append((nm, c + z * a + r * (np.cos(th)[:, None] * u + np.sin(th)[:, None] * v), a))
    return out


def assign_from_term(loops, terms, h):
    """from_term = index of the program term one of whose outlines the loop follows (parallel plane, H80 <= max(3h,
    0.06 diam)); None if no term explains it."""
    outl = [(k, nm, Q, n) for k, t in enumerate(terms) for nm, Q, n in term_outlines(t["spec"])]
    res = []
    for L in loops:
        P = resample(np.array(L["pts"]), 160)
        best = (None, None, np.inf)
        for k, nm, Q, n in outl:
            if abs(np.dot(L["n"], n)) < 0.97:
                continue
            d = hausdorff(P, Q, 80)
            if d <= max(3 * h, 0.06 * L["diam"]) and d < best[2]:
                best = (k, nm, d)
        res.append({"from_term": best[0], "outline": best[1], "h80_vox": None if best[0] is None else float(best[2] / h)})
    # weaker link: the loop lies on the term's exposed-or-not boundary surface (e.g. a prism's side-face loop)
    from program_search import surface_samples
    trees = [cKDTree(surface_samples(t["spec"], h)[0]) for t in terms]
    if not trees:
        for e in res:
            e["on_term"] = None
        return res
    for e, L in zip(res, loops):
        P = resample(np.array(L["pts"]), 160)
        d = [float(np.percentile(tr.query(P)[0], 80)) for tr in trees]
        k = int(np.argmin(d)) if d else None
        e["on_term"] = k if k is not None and d[k] <= 2.5 * h else None
    return res


# ---------------------------------------------------------------- driver

def analyse_curves(res, prog=None, gt=None, tol_vox=TOL_VOX):
    h = res["h"]
    segs = gt_segments(gt, h / 2) if gt else []
    curves, skipped = [], 0
    for k, c in enumerate(res["pair_curves"]):
        P = np.array(c["pts"])
        if len(P) < MIN_PTS or c["length"] < MIN_LEN_VOX * h:
            skipped += 1
            continue
        best, cands = fit_curve(P, c["closed"], h, tol_vox)
        e = {"id": f"c{k}", "closed": c["closed"], "n": len(P), "length": c["length"], "choice": describe(best["model"]),
             "params": best["params"], "p95_vox": best["p95_vox"],
             "cands": [{"desc": describe(x["model"]), "params": x["params"], "p95_vox": x["p95_vox"]} for x in cands], "model": best["model"]}
        if gt:
            ex = expect_curve(P, c["closed"], segs, h)
            e["expect"] = None if ex is None else norm_desc(ex, c["closed"])
        curves.append(e)
    loops = []
    for k, L in enumerate(res["planar_loops"]):
        P = np.array(L["pts"])
        best, cands = fit_curve(P, True, h, tol_vox)
        e = {"id": f"l{k}", "c": L["c"], "n": L["n"], "diam": L["diam"], "kind": L.get("kind"), "choice": describe(best["model"]),
             "params": best["params"], "p95_vox": best["p95_vox"],
             "cands": [{"desc": describe(x["model"]), "params": x["params"], "p95_vox": x["p95_vox"]} for x in cands], "model": best["model"]}
        if gt:
            G = match_loop_to_gt(L, gt, h)
            e["expect"] = None if G is None else gt_loop_expect(G)
            e["gt_kind"] = None if G is None else G["kind"]
        loops.append(e)
    if prog is not None:
        # only ACCEPTED terms (fidelity-passing) can own a loop; indices stay those of prog["program"]
        acc = prog.get("accepted_terms", list(range(len(prog["program"]))))
        links = assign_from_term(res["planar_loops"], [prog["program"][i] for i in acc], h)
        for l in links:
            for key in ("from_term", "on_term"):
                if l.get(key) is not None:
                    l[key] = acc[l[key]]
        for e, l in zip(loops, links):
            e.update(l)
    return {"h": h, "tol_vox": tol_vox, "curves": curves, "loops": loops, "skipped_short_curves": skipped}


def export_guides(cv, asset, step):
    strokes, loops = [], []
    for c in cv["curves"]:
        S = sample_model(c["model"], c["closed"], step)
        if len(S) < 2 or c["length"] < 3 * cv["h"]:
            continue
        strokes.append({"id": c["id"], "kind": "feature", "points": np.round(S, 6).tolist(), "closed": bool(c["closed"]),
                        "weight": 1.0, "source": "auto"})
    for L in cv["loops"]:
        S = sample_model(L["model"], True, step)
        if len(S) < 3:
            continue
        exact = (L.get("from_term") is not None or L.get("on_term") is not None) and L["model"]["type"] not in ("spline", "polyline")
        loops.append({"id": L["id"], "points": np.round(S, 6).tolist(), "keep": "exact" if exact else "soft", "extra_loops": 0,
                      "source": "auto"})
    return {"version": 1, "meta": {"asset": asset, "model": "fymesher structure spike S1b (curve terms)",
                                   "note": "auto: MDL-fitted curve terms; keep=exact iff the loop is a program term's profile (from_term in the structure JSON)"},
            "strokes": strokes, "loops": loops}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("res", help="S1 pipeline result JSON")
    ap.add_argument("--prog", help="program_search.py output (for from_term)")
    ap.add_argument("--gt")
    ap.add_argument("--tol-vox", type=float, default=TOL_VOX)
    ap.add_argument("--guides-out")
    ap.add_argument("--out")
    a = ap.parse_args()
    res = json.loads(Path(a.res).read_text())
    prog = json.loads(Path(a.prog).read_text()) if a.prog else None
    gt = json.loads(Path(a.gt).read_text()) if a.gt else None
    cv = analyse_curves(res, prog, gt, a.tol_vox)
    stem = Path(res["mesh"]).stem
    op = Path(a.out) if a.out else out_dir("curves") / f"{stem}_curves.json"
    op.write_text(json.dumps(cv))
    gp = Path(a.guides_out) if a.guides_out else out_dir("guides") / f"{stem}_guides.json"
    gp.write_text(json.dumps(export_guides(cv, stem, 2 * res["h"])))
    from collections import Counter
    print(json.dumps({"out": str(op), "guides": str(gp), "curves": dict(Counter(c["choice"] for c in cv["curves"])),
                      "loops": dict(Counter(L["choice"] for L in cv["loops"]))}))


if __name__ == "__main__":
    main()
