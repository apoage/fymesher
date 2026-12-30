"""FYM-FS3 family 1: DEFORMED PRIMITIVES.

Math. A base solid in a local frame (centre c, rotation R; local z = the deformation axis):
    rbox  : rounded box, half extents (a, b, h), bevel radius r          sdf = |max(q,0)| + min(max_i q_i, 0) - r,
                                                                            q = |p| - (half - r)       (exact distance)
    rcyl  : rounded cylinder, radius R, half height h, edge radius r     sdf on (sqrt(x^2+y^2) - (R-r), |z| - (h-r))
under Barr's global deformations (A. H. Barr, "Global and local deformations of solid primitives", SIGGRAPH 1984),
applied in the order taper -> twist -> bend:
    taper  x' = x (1 + tx z/h),  y' = y (1 + ty z/h)                     (rcyl: tx = ty: a cone frustum)
    twist  rotate (x, y) by theta(z) = tw * z / h                         (rbox only)
    bend   the z axis becomes a circular arc in the x-z plane, total angle be over the length 2h (curvature be / 2h)
The rounded box is defined as box(a, b, h) + bevel r (r = 0: sharp box).

Fit. Least squares on the signed-distance residual of the input samples (the inside-outside residual minimisation of
F. Solina and R. Bajcsy, "Recovery of parametric models from range images: the case for superquadrics with global
deformations", IEEE PAMI 1990, with Barr's inverse deformations; robust soft-L1 loss, scipy least_squares TRF).
Deformation parameters enter by nested model selection: plain -> +taper / +twist / +bend and pairs, picked by BIC on
the residual (a parameter is kept only if it pays for itself).

Emit per level (res = LEVEL_RES[level] * diag):
    bevel: r <= res -> the plain box / cylinder with the OUTER extents (the bevelled cube becomes a box); else k bevel
           segments with sagitta <= res (k = 1: a chamfer, then 2, 3 ... segments)
    rcyl sides: multiple of 4 with sagitta <= res (minimum 4)
    axial rings: bend: chord sagitta of the outer fibre <= res; twist: helix chord deviation <= res; taper: none needed
Guides: the 12 (rbox) / 2 (rcyl) feature edges, deformed, as guide strokes (`kind: feature`).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import least_squares

try:
    from . import _fs3_core as core
except ImportError:  # run as a script / from tests with scripts/structure/terms on sys.path
    import _fs3_core as core

FAMILY = "deformed"
KINDS = ("rbox", "rcyl")
DEFORMS = ("taper", "twist", "bend")
TMAX = 0.95


# ------------------------------------------------------------------ deformations (local frame)

def _bend_fwd(P, be, h):
    if abs(be) < 1e-7:
        return P
    k = be / (2 * h)
    s = np.sign(k)
    ka = abs(k)
    x = s * P[:, 0]
    rho = 1.0 / ka - x
    th = ka * P[:, 2]
    X = 1.0 / ka - rho * np.cos(th)
    Z = rho * np.sin(th)
    return np.stack([s * X, P[:, 1], Z], 1)


def _bend_inv(P, be, h):
    if abs(be) < 1e-7:
        return P, np.ones(len(P))
    k = be / (2 * h)
    s = np.sign(k)
    ka = abs(k)
    X = s * P[:, 0]
    dx = 1.0 / ka - X
    rho = np.sqrt(dx * dx + P[:, 2] ** 2)
    th = np.arctan2(P[:, 2], dx)
    return np.stack([s * (1.0 / ka - rho), P[:, 1], th / ka], 1), rho * ka


def _twist(P, tw, h, inv=False):
    if abs(tw) < 1e-9:
        return P
    th = tw * P[:, 2] / h * (-1 if inv else 1)
    c, s = np.cos(th), np.sin(th)
    return np.stack([P[:, 0] * c - P[:, 1] * s, P[:, 0] * s + P[:, 1] * c, P[:, 2]], 1)


def _taper_scale(z, tx, ty, h):
    return 1 + tx * z / h, 1 + ty * z / h


def deform_fwd(P, p):
    h = p["half"][2]
    sx, sy = _taper_scale(P[:, 2], p["taper"][0], p["taper"][1], h)
    Q = np.stack([P[:, 0] * sx, P[:, 1] * sy, P[:, 2]], 1)
    Q = _twist(Q, p["twist"], h)
    return _bend_fwd(Q, p["bend"], h)


def deform_inv(P, p):
    """World-local point -> base point, and a local metric factor (deformed length per base length, ~ for the sdf)."""
    h = p["half"][2]
    Q, fb = _bend_inv(P, p["bend"], h)
    Q = _twist(Q, p["twist"], h, inv=True)
    sx, sy = _taper_scale(Q[:, 2], p["taper"][0], p["taper"][1], h)
    sx = np.maximum(sx, 0.05)
    sy = np.maximum(sy, 0.05)
    return np.stack([Q[:, 0] / sx, Q[:, 1] / sy, Q[:, 2]], 1), np.minimum(sx, sy) * fb


# ------------------------------------------------------------------ base sdf

def base_sdf(Q, p):
    a, b, h = p["half"]
    r = p["r"]
    if p["kind"] == "rbox":
        q = np.abs(Q) - (np.array([a, b, h]) - r)
    else:
        q = np.stack([np.hypot(Q[:, 0], Q[:, 1]) - (a - r), np.abs(Q[:, 2]) - (h - r)], 1)
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - r


def sdf(Pw, p):
    R = core.rotvec_to_matrix(p["rot"])
    L = (Pw - np.asarray(p["c"])) @ R
    Q, scale = deform_inv(L, p)
    return base_sdf(Q, p) * scale


# ------------------------------------------------------------------ parameter vector

def _default(kind):
    return {"family": FAMILY, "kind": kind, "c": [0, 0, 0], "rot": [0, 0, 0], "half": [1, 1, 1], "r": 0.0,
            "taper": [0.0, 0.0], "twist": 0.0, "bend": 0.0}


def _pack(p, free):
    v = list(p["c"]) + list(p["rot"])
    if p["kind"] == "rbox":
        v += [math.log(x) for x in p["half"]]
    else:
        v += [math.log(p["half"][0]), math.log(p["half"][2])]
    m = min(p["half"]) if p["kind"] == "rbox" else min(p["half"][0], p["half"][2])
    v.append(math.sqrt(max(p["r"], 0.0) / m))
    if "taper" in free:  # bounded |taper| < TMAX (tanh): the section never passes through zero inside the term
        t = [math.atanh(float(np.clip(x / TMAX, -0.999, 0.999))) for x in p["taper"]]
        v += [t[0]] + ([t[1]] if p["kind"] == "rbox" else [])
    if "twist" in free:
        v.append(p["twist"])
    if "bend" in free:
        v.append(p["bend"])
    return np.asarray(v, float)


def _unpack(v, kind, free):
    p = _default(kind)
    p["c"] = list(v[0:3])
    p["rot"] = list(v[3:6])
    i = 6
    if kind == "rbox":
        p["half"] = [math.exp(float(np.clip(x, -30, 8))) for x in v[i:i + 3]]
        i += 3
    else:
        R, h = (math.exp(float(np.clip(x, -30, 8))) for x in v[i:i + 2])
        p["half"] = [R, R, h]
        i += 2
    m = min(p["half"]) if kind == "rbox" else min(p["half"][0], p["half"][2])
    p["r"] = min(v[i] ** 2, 0.98) * m
    i += 1
    if "taper" in free:
        if kind == "rbox":
            p["taper"] = [TMAX * math.tanh(float(v[i])), TMAX * math.tanh(float(v[i + 1]))]
            i += 2
        else:
            p["taper"] = [TMAX * math.tanh(float(v[i]))] * 2
            i += 1
    if "twist" in free:
        p["twist"] = float(v[i])
        i += 1
    if "bend" in free:
        p["bend"] = float(v[i])
        i += 1
    return p


# ------------------------------------------------------------------ contract: propose / fit / emit / describe

def propose(region):
    """PCA frames (each principal axis as the deformation axis) x {rbox, rcyl}."""
    P = region["P"]
    c, U = core.pca_frame(P)
    out = []
    for zi in range(3):
        xi, yi = [i for i in range(3) if i != zi]
        R = np.stack([U[:, xi], U[:, yi], U[:, zi]], 1)
        if np.linalg.det(R) < 0:
            R[:, 1] *= -1
        L = (P - c) @ R
        lo, hi = np.percentile(L, 0.5, axis=0), np.percentile(L, 99.5, axis=0)
        half = np.maximum((hi - lo) / 2, 1e-3 * region["diag"])
        cc = c + R @ ((hi + lo) / 2)
        for kind in KINDS:
            p = _default(kind)
            p["c"] = list(cc)
            p["rot"] = list(core.matrix_to_rotvec(R))
            if kind == "rbox":
                p["half"] = list(half)
                p["r"] = 0.05 * float(half.min())
            else:
                Rr = float(np.mean(half[:2]))
                p["half"] = [Rr, Rr, float(half[2])]
                p["r"] = 0.05 * min(Rr, float(half[2]))
            out.append(p)
    return out


def _residual_fn(Pw, kind, free, scale):
    def f(v):
        return sdf(Pw, _unpack(v, kind, free)) / scale
    return f


def _lsq(p0, free, Pw, scale, max_nfev=200):
    f = _residual_fn(Pw, p0["kind"], free, scale)
    v0 = _pack(p0, free)
    r = least_squares(f, v0, loss="soft_l1", f_scale=0.01, max_nfev=max_nfev, method="trf", x_scale="jac")
    p = _unpack(r.x, p0["kind"], free)
    res = f(r.x) * scale
    return p, res


def _bic(res, k):
    n = len(res)
    mse = max(float(np.mean(res ** 2)), 1e-18)
    return n * math.log(mse) + k * math.log(n)


DEFORM_SETS = ((), ("taper",), ("twist",), ("bend",), ("taper", "bend"), ("taper", "twist"), ("twist", "bend"))


def fit(candidate, region, n_fit=2500, deform_sets=DEFORM_SETS, seed=0):
    """Fit one candidate; returns (params, loss). params['fit'] records the model selection."""
    rng = np.random.default_rng(seed)
    P = region["P"]
    pick = rng.choice(len(P), min(n_fit, len(P)), replace=False)
    Pw, Nw = P[pick], region.get("Nref", region["N"])[pick]
    scale = region["diag"]
    p0 = dict(candidate)
    base, res0 = _lsq(p0, (), Pw, scale)
    best = (base, res0, ())
    best_bic = _bic(res0, len(_pack(base, ())))
    tried = {"": round(best_bic, 1)}
    kind = base["kind"]
    for ds in deform_sets:
        if not ds:
            continue
        if kind == "rcyl" and "twist" in ds:
            continue
        starts = [dict(base)]
        if "taper" in ds:
            for src in (base, p0):  # the plain fit's frame, and the candidate's (a plain cylinder tilts on a cone)
                q = dict(src)
                q["taper"] = _taper_init(src, Pw, Nw)
                if any(abs(t) > 0.02 for t in q["taper"]):
                    starts.append(q)
        if "twist" in ds:
            for tw in (0.5, -0.5):
                q = dict(base)
                q["twist"] = tw
                starts.append(q)
        if "bend" in ds:
            starts = []
            for be in (0.5, -0.5):
                q = dict(base)
                q["bend"] = be
                starts.append(q)
                # bend about the other cross axis: rotate the frame 90 deg about local z
                q2 = dict(base)
                R = core.rotvec_to_matrix(base["rot"]) @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
                q2["rot"] = list(core.matrix_to_rotvec(R))
                if kind == "rbox":
                    q2["half"] = [base["half"][1], base["half"][0], base["half"][2]]
                q2["bend"] = be
                starts.append(q2)
        for q in starts:
            p, res = _lsq(q, ds, Pw, scale)
            b = _bic(res, len(_pack(p, ds)))
            key = "+".join(ds)
            tried[key] = round(min(b, tried.get(key, b)), 1)
            if b < best_bic - 10:
                best, best_bic = (p, res, ds), b
    p, res, ds = best
    # final polish on more samples
    Pw2 = P[rng.choice(len(P), min(3 * n_fit, len(P)), replace=False)]
    p, res = _lsq(p, ds, Pw2, scale, max_nfev=100)
    p = _canonical(p)
    p["fit"] = {"deforms": list(ds), "bic": tried, "rms_rel": float(np.sqrt(np.mean(res ** 2))) / scale}
    V, F = emit(p, 0)[0]
    loss = core.common_loss(region, V, F, n=8000)
    loss["accepted"] = accept(loss)
    return p, loss


def _taper_init(p, Pw, Nw=None, nb=6):
    """Taper start from the data: the cross-section extent (95th percentile of |x|, |y| or the radius) per z bin of
    the SIDE samples (normal within 45 deg of perpendicular to the axis: caps excluded), fitted linearly in z
    (extent(z) = e0 (1 + t z / h))."""
    R = core.rotvec_to_matrix(p["rot"])
    L = (Pw - np.asarray(p["c"])) @ R
    if Nw is not None:
        side = np.abs(Nw @ R[:, 2]) < 0.7
        if side.sum() > 50:
            L = L[side]
    h = p["half"][2]
    z = L[:, 2] / h
    cols = [np.hypot(L[:, 0], L[:, 1])] if p["kind"] == "rcyl" else [np.abs(L[:, 0]), np.abs(L[:, 1])]
    out = []
    for e in cols:
        zs, es = [], []
        for b in range(nb):
            lo, hi = -0.8 + 1.6 * b / nb, -0.8 + 1.6 * (b + 1) / nb
            m = (z >= lo) & (z < hi)
            if m.sum() >= 8:
                zs.append((lo + hi) / 2)
                es.append(np.percentile(e[m], 95))
        if len(zs) < 3:
            out.append(0.0)
            continue
        k, e0 = np.polyfit(zs, es, 1)
        out.append(float(np.clip(k / max(e0, 1e-12), -0.95, 0.95)))
    return out * 2 if p["kind"] == "rcyl" else out


def _axis_variants(p):
    """The fitted box with each of its three axes as the deformation axis (z)."""
    if p["kind"] != "rbox":
        return [p]
    R = core.rotvec_to_matrix(p["rot"])
    out = []
    for zi in (2, 0, 1):  # identity first
        xi, yi = [i for i in range(3) if i != zi]
        Rn = np.stack([R[:, xi], R[:, yi], R[:, zi]], 1)
        if np.linalg.det(Rn) < 0:
            Rn[:, 1] *= -1
        q = dict(p)
        q["rot"] = list(core.matrix_to_rotvec(Rn))
        q["half"] = [p["half"][xi], p["half"][yi], p["half"][zi]]
        out.append(q)
    return out


def _canonical(p):
    """Drop numerically-zero deformations; keep bend sign + rotation consistent."""
    p = dict(p)
    p["taper"] = [0.0 if abs(t) < 1e-4 else float(t) for t in p["taper"]]
    p["twist"] = 0.0 if abs(p["twist"]) < 1e-4 else float(p["twist"])
    p["bend"] = 0.0 if abs(p["bend"]) < 1e-4 else float(p["bend"])
    p["c"] = [float(x) for x in p["c"]]
    p["rot"] = [float(x) for x in p["rot"]]
    p["half"] = [float(x) for x in p["half"]]
    p["r"] = float(p["r"])
    return p


ACCEPT = {"d_in": 0.004, "d_in_p95": 0.012, "d_out": 0.004, "sil": 0.95, "ndev": 10.0}


def accept(loss):
    """The acceptance gate (shared numbers; the negative controls set them, see README)."""
    return bool(loss["d_in"] <= ACCEPT["d_in"] and loss["d_in_p95"] <= ACCEPT["d_in_p95"]
                and loss["d_out"] <= ACCEPT["d_out"] and loss["sil"] >= ACCEPT["sil"] and loss["ndev"] <= ACCEPT["ndev"])


def search(region, seed=0):
    """propose -> fit every candidate (plain first, deformations only on the best two plain fits) -> best by loss."""
    cands = propose(region)
    plain = []
    for c in cands:
        p, loss = fit(c, region, deform_sets=((),), seed=seed)
        plain.append((loss["loss"], p, loss))
    plain.sort(key=lambda t: t[0])
    best = None
    # deform the best plain fit of EACH kind (a strongly bent cylinder's plain fit can lose to a plain box)
    # and, for the box, with each of its three axes as the deformation axis (a drafted box of similar extents)
    picks = [next(t for t in plain if t[1]["kind"] == k) for k in KINDS]
    for _, p, _l in picks:
        for vi, v in enumerate(_axis_variants(p)):
            q, loss = fit(v, region, seed=seed, deform_sets=DEFORM_SETS if vi == 0 or p["kind"] != "rbox" else
                          ((), ("taper",), ("bend",), ("twist",)))
            if best is None or loss["loss"] < best[1]["loss"]:
                best = (q, loss)
    return best


def term_diag(p):
    a, b, h = p["half"]
    return 2 * math.sqrt(a * a + b * b + h * h)


def topology(p, level, res=None):
    """What the term emits at a level: bevel segments, sides, axial segments."""
    res = core.level_res(level, term_diag(p)) if res is None else res
    a, b, h = p["half"]
    r = p["r"]
    k = 0 if r <= res else int(min(8, math.ceil((math.pi / 2) / (2 * math.acos(max(-1.0, 1 - res / r))))))
    sides = None
    if p["kind"] == "rcyl":
        R = a
        sides = 4 * max(1, math.ceil((math.pi / math.acos(max(-1.0, 1 - res / R))) / 4)) if res < R else 4
        sides = int(min(sides, 128))
    nax = 1
    if abs(p["bend"]) > 1e-6:
        kap = abs(p["bend"]) / (2 * h)
        rho = 1 / kap + (a if p["kind"] == "rcyl" else max(a, b))
        dth = 2 * math.acos(max(-1.0, 1 - res / rho))
        nax = max(nax, math.ceil(abs(p["bend"]) / dth))
    side = 1
    if abs(p["twist"]) > 1e-6:
        rho = math.hypot(a, b)
        dphi = math.sqrt(8 * res / rho)
        nax = max(nax, math.ceil(2 * abs(p["twist"]) / dphi))
        if p["kind"] == "rbox":
            # a twisted flat side is a ruled (hyperbolic-paraboloid) patch: a quad of width w between rings turned by
            # dphi leaves ~ w dphi / 4 at its diagonal, so split the sides until that is <= res
            dphi_seg = 2 * abs(p["twist"]) / min(nax, 256)
            side = int(min(32, max(1, math.ceil(2 * max(a, b) * dphi_seg / (4 * res)))))
    return {"bevel_segments": k, "sides": sides, "axial_segments": int(min(nax, 256)), "side_segments": side,
            "res": res}


def _ring(p, rho, rr, k, sides, side_seg=1):
    """Cross-section at bevel offset rho (0..rr), corner radius rr (0 = sharp); each straight side split into
    side_seg pieces (twisted boxes)."""
    a, b, _ = p["half"]
    if p["kind"] == "rbox":
        corners = []
        for ci, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
            cx, cy = sx * (a - rr), sy * (b - rr)
            if k == 0:
                corners.append([(cx + sx * rho, cy + sy * rho) if rr > 0 else (sx * a, sy * b)])
                continue
            corners.append([(cx + rho * math.cos((ci + j / k) * math.pi / 2), cy + rho * math.sin((ci + j / k) * math.pi / 2))
                            for j in range(k + 1)])
        pts = []
        for ci in range(4):
            pts += corners[ci]
            e0, e1 = np.asarray(corners[ci][-1]), np.asarray(corners[(ci + 1) % 4][0])
            for j in range(1, side_seg):
                pts.append(tuple(e0 + (e1 - e0) * j / side_seg))
        return np.asarray(pts)
    ph = np.arange(sides) * 2 * math.pi / sides + math.pi / sides
    rad = a - rr + rho
    return np.stack([rad * np.cos(ph), rad * np.sin(ph)], 1)


def emit(p, level, res=None):
    """(V, F) of the term at a level + its guides."""
    t = topology(p, level, res)
    k, sides, nax = t["bevel_segments"], t["sides"], t["axial_segments"]
    a, b, h = p["half"]
    rr = p["r"] if k > 0 else 0.0
    zs, rhos = [], []
    if k > 0:
        for j in range(k + 1):
            al = -math.pi / 2 + j * (math.pi / 2) / k
            zs.append(-(h - rr) + rr * math.sin(al))
            rhos.append(rr * math.cos(al))
    for j in range(1 if k > 0 else 0, nax + 1):
        zs.append(-(h - rr) + 2 * (h - rr) * j / nax)
        rhos.append(rr)
    if k > 0:
        for j in range(1, k + 1):
            al = j * (math.pi / 2) / k
            zs.append((h - rr) + rr * math.sin(al))
            rhos.append(rr * math.cos(al))
    rings = []
    for z, rho in zip(zs, rhos):
        xy = _ring(p, rho, rr, k, sides, t["side_segments"])
        rings.append(np.concatenate([xy, np.full((len(xy), 1), z)], 1))
    V, F = core.ring_stack(rings)
    R = core.rotvec_to_matrix(p["rot"])
    V = deform_fwd(V, p) @ R.T + np.asarray(p["c"])
    return (V, core.orient_outward(V, F)), guides(p, level, res)


def guides(p, level=0, res=None, n=24):
    """Feature edges of the term (the sharp-box edges / cylinder rims), deformed, in the guide-file stroke format."""
    a, b, h = p["half"]
    R = core.rotvec_to_matrix(p["rot"])
    polys = []
    t = np.linspace(-1, 1, n)
    if p["kind"] == "rbox":
        for sx in (-1, 1):
            for sy in (-1, 1):
                polys.append(np.stack([np.full(n, sx * a), np.full(n, sy * b), t * h], 1))
        for sz in (-1, 1):
            for s in (-1, 1):
                polys.append(np.stack([t * a, np.full(n, s * b), np.full(n, sz * h)], 1))
                polys.append(np.stack([np.full(n, s * a), t * b, np.full(n, sz * h)], 1))
    else:
        ph = np.linspace(0, 2 * math.pi, 4 * n + 1)
        for sz in (-1, 1):
            polys.append(np.stack([a * np.cos(ph), a * np.sin(ph), np.full(len(ph), sz * h)], 1))
    strokes = []
    for i, L in enumerate(polys):
        W = deform_fwd(L, p) @ R.T + np.asarray(p["c"])
        closed = p["kind"] == "rcyl"
        pts = W[:-1] if closed else W
        strokes.append({"id": f"{p['kind']}_edge{i}", "kind": "feature", "points": np.round(pts, 6).tolist(),
                        "closed": closed, "weight": 1.0, "source": "auto"})
    return {"version": 1, "meta": {"model": "fymesher FS3 term library (deformed)", "term": describe(p)},
            "strokes": strokes, "loops": []}


def describe(p):
    a, b, h = p["half"]
    if p["kind"] == "rbox":
        base = f"box(half={a:.4g} x {b:.4g} x {h:.4g}) + bevel r={p['r']:.4g}"
    else:
        base = f"cylinder(R={a:.4g}, half height={h:.4g}) + edge round r={p['r']:.4g}"
    ops = []
    if any(abs(t) > 0 for t in p["taper"]):
        ops.append(f"taper(tx={p['taper'][0]:.4g}, ty={p['taper'][1]:.4g})")
    if abs(p["twist"]) > 0:
        ops.append(f"twist({math.degrees(p['twist']):.4g} deg per half height)")
    if abs(p["bend"]) > 0:
        ops.append(f"bend({math.degrees(p['bend']):.4g} deg total)")
    frame = f"at c=({', '.join(f'{x:.4g}' for x in p['c'])}), rot=({', '.join(f'{x:.4g}' for x in p['rot'])})"
    return " o ".join(reversed(ops + [base])) + " " + frame


# ------------------------------------------------------------------ recovery scoring (ground truth comparison)

def param_errors(fit_p, true_p):
    """Relative errors of the comparable parameters (see README 'recovery'). Symmetric box axes are matched."""
    out = {}
    ft, tt = fit_p, true_p
    s = max(tt["half"])
    out["c"] = float(np.linalg.norm(np.subtract(ft["c"], tt["c"]))) / s
    Rf, Rt = core.rotvec_to_matrix(ft["rot"]), core.rotvec_to_matrix(tt["rot"])
    hf, ht = np.array(ft["half"]), np.array(tt["half"])
    plain = all(abs(x) < 1e-9 for x in (tt["bend"], tt["twist"], *tt["taper"]))
    if ft["kind"] == "rbox" and tt["kind"] == "rbox" and plain:
        # an undeformed box has no preferred axis: match each fitted axis to its most parallel true axis
        Cm = np.abs(Rf.T @ Rt)
        perm = Cm.argmax(1)
        out["axis_deg"] = float(math.degrees(math.acos(min(1.0, float(Cm.max(1).min())))))
        out["half"] = float(np.abs(hf - ht[perm]).max()) / s if len(set(perm)) == 3 else 1.0
    elif ft["kind"] == "rbox" and abs(tt["bend"]) < 1e-9 and abs(tt["twist"]) < 1e-9:
        out["axis_deg"] = float(math.degrees(math.acos(min(1.0, abs(float(Rf[:, 2] @ Rt[:, 2]))))))
        # cross axes may swap
        e1 = np.abs(hf[:2] - ht[:2]).max()
        e2 = np.abs(hf[:2][::-1] - ht[:2]).max()
        out["half"] = float(max(min(e1, e2), abs(hf[2] - ht[2]))) / s
    else:
        out["axis_deg"] = float(math.degrees(math.acos(min(1.0, abs(float(Rf[:, 2] @ Rt[:, 2]))))))
        out["half"] = float(np.abs(hf - ht).max()) / s
    out["r"] = abs(ft["r"] - tt["r"]) / s
    out["taper"] = float(max(abs(abs(ft["taper"][0]) - abs(tt["taper"][0])), abs(abs(ft["taper"][1]) - abs(tt["taper"][1]))))
    out["twist"] = abs(abs(ft["twist"]) - abs(tt["twist"])) / (math.pi / 2)
    out["bend"] = abs(abs(ft["bend"]) - abs(tt["bend"])) / (math.pi / 2)
    out["kind_ok"] = ft["kind"] == tt["kind"]
    return out


def recovered(err, tol=0.02):
    return bool(err["kind_ok"] and err["axis_deg"] <= math.degrees(tol) and all(err[k] <= tol for k in
                ("c", "half", "r", "taper", "twist", "bend")))
