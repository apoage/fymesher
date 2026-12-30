"""Ground-truth programs for the synthetic benchmark (FYM-L3): terms, their SDFs, exact tessellation of the clean
('artist') mesh, feature curves, analytic volumes and relation residuals.

A PROGRAM is an ordered list of TERMS evaluated left to right on occupancy (`add` = union, `sub` = subtract), the
format of the S1b structure spike's GT programs (`{"op", "solid"}`), extended with a frame and typed parameters:

    {"op": "add" | "sub", "type": <type>, "o": [3], "u": [3], "v": [3], "w": [3], "p": {...}, "role": "body"}

The frame (o, u, v, w) is orthonormal, local -> world is p = o + x u + y v + z w. Types and local parameters:

    box       half [a, b, c] (centred at o)              cylinder  r, z0, z1 (axis w)
    cone      r0 (at z0), r1 (at z1), z0, z1               sphere    r
    capsule   r, z0, z1 (segment on the axis)              torus     R (in the u-v plane), r
    revolve   profile: loop of segments in the (radius, z) half-plane, counter-clockwise
    extrude   loops [outer ccw, holes cw...] in (x, y), z0, z1, taper (top scale), pivot [x, y]
    rbox      half, rr (rounded box: OUT OF VOCABULARY control, like the spike's fillet_box)
    stone     r0, stretch [3], K [6x3], ph [6], amp [6]  (noise-displaced sphere: no structure)
    metaballs c [[3]...], r [...], k (polynomial smooth union of spheres)
    tube      R (bend radius, arc in the u-v plane from angle 0 to `angle`), r (tube radius); spherical ends
    blobs     c [[3]...], ax [[3x3]...] (rows: the ellipsoid's axes), r [[3]...] (semi-axes), k: smooth union of
              ellipsoids (FYM-L3r)
    sweep     segs [[ax, ay, az, bx, by, bz, ra, rb]...], k: smooth union of round cones (a tube whose radius goes
              from ra at a to rb at b): branching, tapered and coiled tubes (FYM-L3r)
    ntorus    R, r, stretch [3], K [n x 3], ph [n], amp [n]: torus with a noise-displaced tube radius (FYM-L3r)
    pebble    a stone (r0, stretch, K, ph, amp) cut flat at z = zf (stretched frame): keeps z >= zf (FYM-L3r)

A CONSTRUCTION says how the clean mesh realises the program as closed shells (no mesh booleans):
    {"shell": "term", "term": i}                  term i alone (organic types: surface nets projected onto the SDF)
    {"shell": "cut", "term": i, "cuts": [j...]}  extrude/box i with through holes / top pockets from sub terms j
                                                  (prisms whose axis is +w of i)
    {"shell": "cavity", "term": j}                sub term j fully inside one add term: an inward-facing shell
Union terms that overlap become interpenetrating shells (as artists build props); the overlap volume is declared.
"""
from __future__ import annotations

import copy

import numpy as np

from geom import (TAU, arc, arc_steps, circle_loop, edge_use_counts, line, loop_area, loop_revolve_volume, poly_loop, poly_sdf2,
                  sample_loop, seg_end, seg_start, signed_volume, surface_nets, triangulate)

ORGANIC = ("stone", "metaballs", "tube", "rbox", "blobs", "sweep", "ntorus", "pebble")
EPS = 1e-9


# ---------------------------------------------------------------- frames and terms

def frame_from_w(w, u_hint=(1.0, 0.0, 0.0)):
    w = np.asarray(w, float)
    w = w / np.linalg.norm(w)
    u = np.asarray(u_hint, float)
    u = u - np.dot(u, w) * w
    if np.linalg.norm(u) < 1e-6:
        u = np.array([0.0, 1.0, 0.0]) - w[1] * w
    u /= np.linalg.norm(u)
    return u, np.cross(w, u), w


def term(type_, op="add", o=(0, 0, 0), w=(0, 0, 1), u=(1, 0, 0), role="body", **p):
    uu, vv, ww = frame_from_w(w, u)
    return {"op": op, "type": type_, "o": [float(x) for x in o], "u": uu.tolist(), "v": vv.tolist(),
            "w": ww.tolist(), "p": p, "role": role}


def axes(t):
    return np.array(t["o"], float), np.array(t["u"], float), np.array(t["v"], float), np.array(t["w"], float)


def to_local(t, P):
    o, u, v, w = axes(t)
    D = P - o
    return D @ u, D @ v, D @ w


def to_world(t, X):
    o, u, v, w = axes(t)
    return o + X[:, :1] * u + X[:, 1:2] * v + X[:, 2:3] * w


def transform_term(t, R, tr):
    t = copy.deepcopy(t)
    t["o"] = (R @ np.array(t["o"]) + tr).tolist()
    for k in ("u", "v", "w"):
        t[k] = (R @ np.array(t[k])).tolist()
    return t


def rigid_about(t, Rm, pivot):
    """Rotate a term's frame by Rm about the world point pivot."""
    t = copy.deepcopy(t)
    pv = np.asarray(pivot, float)
    t["o"] = (pv + Rm @ (np.array(t["o"]) - pv)).tolist()
    for k in ("u", "v", "w"):
        t[k] = (Rm @ np.array(t[k])).tolist()
    return t


# ---------------------------------------------------------------- profiles of revolution

def revolve_profile(t):
    p = t["p"]
    ty = t["type"]
    if ty == "cylinder":
        return poly_loop([(0, p["z0"]), (p["r"], p["z0"]), (p["r"], p["z1"]), (0, p["z1"])])
    if ty == "cone":
        pts = [(0, p["z0"])]
        if p["r0"] > 0:
            pts.append((p["r0"], p["z0"]))
        if p["r1"] > 0:
            pts.append((p["r1"], p["z1"]))
        pts.append((0, p["z1"]))
        return poly_loop(pts)
    if ty == "sphere":
        r = p["r"]
        return [arc((0, 0), r, -np.pi / 2, np.pi / 2), line((0, r), (0, -r))]
    if ty == "capsule":
        r, z0, z1 = p["r"], p["z0"], p["z1"]
        return [arc((0, z0), r, -np.pi / 2, 0.0), line((r, z0), (r, z1)), arc((0, z1), r, 0.0, np.pi / 2),
                line((0, z1 + r), (0, z0 - r))]
    if ty == "torus":
        return circle_loop((p["R"], 0.0), p["r"])
    if ty == "revolve":
        return p["profile"]
    raise ValueError(ty)


REVOLVED = ("cylinder", "cone", "sphere", "capsule", "torus", "revolve")


def extrude_loops(t):
    p = t["p"]
    if t["type"] == "box":
        a, b, c = p["half"]
        return [poly_loop([(-a, -b), (a, -b), (a, b), (-a, b)])], -c, c, 1.0, (0.0, 0.0)
    return p["loops"], p["z0"], p["z1"], p.get("taper", 1.0), tuple(p.get("pivot", (0.0, 0.0)))


# ---------------------------------------------------------------- SDF (local coordinates)

_SDF_SEG = 128  # arc sampling for the SDF polygons


def _extrude_sd(d2, z, z0, z1):
    hz = 0.5 * (z1 - z0)
    wz = np.abs(z - 0.5 * (z0 + z1)) - hz
    return np.hypot(np.maximum(d2, 0), np.maximum(wz, 0)) + np.minimum(np.maximum(d2, wz), 0)


def _stone_m(t, Q):
    p = t["p"]
    rr = np.linalg.norm(Q, axis=-1)
    U = Q / np.maximum(rr, 1e-12)[..., None]
    m = np.ones(rr.shape)
    for a, k, ph in zip(p["amp"], p["K"], p["ph"]):
        m = m + a * np.cos(U @ np.asarray(k) + ph)
    return rr, m


def smin(a, b, k):
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * k * 0.25


def term_sdf(t, P):
    """Signed distance (negative inside) of one term at world points P (N,3). Exact for box, cylinder, cone, sphere,
    capsule, torus, revolve, extrude without taper (up to the polygonised arcs); a bound for taper, stone, metaballs."""
    x, y, z = to_local(t, P)
    p = t["p"]
    ty = t["type"]
    if ty == "box":
        q = np.abs(np.stack([x, y, z], -1)) - np.asarray(p["half"])
        return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0)
    if ty == "rbox":
        q = np.abs(np.stack([x, y, z], -1)) - (np.asarray(p["half"]) - p["rr"])
        return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0) - p["rr"]
    if ty == "sphere":
        return np.sqrt(x * x + y * y + z * z) - p["r"]
    if ty == "capsule":
        zc = np.clip(z, p["z0"], p["z1"])
        return np.sqrt(x * x + y * y + (z - zc) ** 2) - p["r"]
    if ty == "torus":
        return np.hypot(np.hypot(x, y) - p["R"], z) - p["r"]
    if ty in ("cylinder", "cone", "revolve"):
        P2, _, _ = sample_loop(revolve_profile(t), _SDF_SEG)
        skip = (np.abs(P2[:, 0]) < 1e-12) & (np.abs(np.roll(P2[:, 0], -1)) < 1e-12)
        # rho > 0 strictly: a point ON the axis must not sit on the (distance-skipped) axis edge of the sign test
        return poly_sdf2(np.maximum(np.hypot(x, y), 1e-200), z, [P2], skip=[skip])
    if ty in ("extrude",):
        loops, z0, z1, taper, pivot = extrude_loops(t)
        Ps = [sample_loop(L, _SDF_SEG)[0] for L in loops]
        if taper != 1.0:
            s = 1.0 + (taper - 1.0) * np.clip((z - z0) / (z1 - z0), 0.0, 1.0)
            d2 = poly_sdf2(pivot[0] + (x - pivot[0]) / s, pivot[1] + (y - pivot[1]) / s, Ps) * s
        else:
            d2 = poly_sdf2(x, y, Ps)
        return _extrude_sd(d2, z, z0, z1)
    if ty == "stone":
        st = np.asarray(p["stretch"])
        Q = np.stack([x, y, z], -1) / st
        rr, m = _stone_m(t, Q)
        return (rr - p["r0"] * m) * st.min()
    if ty == "metaballs":
        Q = np.stack([x, y, z], -1)
        f = None
        for c, r in zip(p["c"], p["r"]):
            d = np.linalg.norm(Q - np.asarray(c), axis=-1) - r
            f = d if f is None else smin(f, d, p["k"])
        return f
    if ty == "blobs":
        Q = np.stack([x, y, z], -1)
        f = None
        for c, ax, r in zip(p["c"], p["ax"], p["r"]):
            q = (Q - np.asarray(c)) @ np.asarray(ax).T / np.asarray(r)
            k0 = np.linalg.norm(q, axis=-1)
            k1 = np.linalg.norm(q / np.asarray(r), axis=-1)
            d = np.where(k1 > 1e-12, k0 * (k0 - 1.0) / np.maximum(k1, 1e-12), -min(r))
            f = d if f is None else (smin(f, d, p["k"]) if p["k"] > 0 else np.minimum(f, d))
        return f
    if ty == "sweep":
        Q = np.stack([x, y, z], -1)
        f = None
        for sg in p["segs"]:
            d = _round_cone(Q, np.asarray(sg[:3]), np.asarray(sg[3:6]), sg[6], sg[7])
            f = d if f is None else (smin(f, d, p["k"]) if p["k"] > 0 else np.minimum(f, d))
        return f
    if ty == "ntorus":
        st = np.asarray(p["stretch"])
        Q = np.stack([x, y, z], -1) / st
        U = Q / (p["R"] + p["r"])
        m = np.ones(len(Q))
        for a, k, ph in zip(p["amp"], p["K"], p["ph"]):
            m = m + a * np.cos(U @ np.asarray(k) + ph)
        return (np.hypot(np.hypot(Q[:, 0], Q[:, 1]) - p["R"], Q[:, 2]) - p["r"] * m) * st.min()
    if ty == "pebble":
        st = np.asarray(p["stretch"])
        Q = np.stack([x, y, z], -1) / st
        rr, m = _stone_m(t, Q)
        return np.maximum((rr - p["r0"] * m) * st.min(), (p["zf"] - Q[:, 2]) * st[2])
    if ty == "tube":
        R, r, ang = p["R"], p["r"], p["angle"]
        phi = np.mod(np.arctan2(y, x), TAU)
        on = phi <= ang
        d_arc = np.hypot(np.hypot(x, y) - R, z)
        e0 = np.sqrt((x - R) ** 2 + y * y + z * z)
        e1 = np.sqrt((x - R * np.cos(ang)) ** 2 + (y - R * np.sin(ang)) ** 2 + z * z)
        return np.where(on, d_arc, np.minimum(e0, e1)) - r
    raise ValueError(ty)


def _round_cone(P, a, b, r1, r2):
    """Signed distance to the round cone from sphere (a, r1) to sphere (b, r2) (exact; |r1 - r2| < |b - a|)."""
    ba = b - a
    l2 = float(ba @ ba)
    rr = r1 - r2
    a2 = l2 - rr * rr
    pa = P - a
    y = pa @ ba
    z = y - l2
    W = pa * l2 - y[:, None] * ba
    x2 = (W * W).sum(-1)
    y2 = y * y * l2
    z2 = z * z * l2
    k = np.sign(rr) * rr * rr * x2
    d3 = (np.sqrt(x2 * a2 / l2) + y * rr) / l2 - r1
    d1 = np.sqrt(x2 + z2) / l2 - r2
    d2 = np.sqrt(x2 + y2) / l2 - r1
    return np.where(np.sign(z) * a2 * z2 > k, d1, np.where(np.sign(y) * a2 * y2 < k, d2, d3))


def program_sdf(terms, P, fuse_k=0.0):
    """Ordered CSG: add = min (smooth min with radius fuse_k > 0), sub = max(f, -t)."""
    f = np.full(len(P), np.inf)
    for t in terms:
        d = term_sdf(t, P)
        if t["op"] == "add":
            f = np.minimum(f, d) if (fuse_k <= 0 or not np.isfinite(f).any()) else smin(f, d, fuse_k)
        else:
            f = np.maximum(f, -d)
    return f


# ---------------------------------------------------------------- bounds

def term_local_bbox(t):
    p = t["p"]
    ty = t["type"]
    if ty in ("box", "rbox"):
        h = np.asarray(p["half"])
        return -h, h
    if ty in REVOLVED:
        P2, _, _ = sample_loop(revolve_profile(t), 64)
        rm = P2[:, 0].max()
        if ty == "torus":
            rm = p["R"] + p["r"]
        zlo, zhi = P2[:, 1].min(), P2[:, 1].max()
        if ty in ("sphere",):
            zlo, zhi = -p["r"], p["r"]
        return np.array([-rm, -rm, zlo]), np.array([rm, rm, zhi])
    if ty == "extrude":
        loops, z0, z1, taper, _ = extrude_loops(t)
        P2 = sample_loop(loops[0], 64)[0]
        m = max(1.0, taper)
        lo, hi = P2.min(0) * m - 1e-9, P2.max(0) * m + 1e-9
        return np.array([lo[0], lo[1], z0]), np.array([hi[0], hi[1], z1])
    if ty == "stone":
        e = p["r0"] * (1 + sum(abs(a) for a in p["amp"])) * np.asarray(p["stretch"])
        return -e, e
    if ty == "metaballs":  # each smin bulges up to k/4 beyond its inputs (smin(a, b) >= min(a, b) - k/4): a chain of
        # n balls stays within (n - 1) k/4 of the balls (review REV-FYM-L3r S1; = k/4 for two balls)
        C = np.asarray(p["c"])
        r = np.asarray(p["r"])[:, None] + 0.25 * p["k"] * max(len(p["r"]) - 1, 1)
        return (C - r).min(0), (C + r).max(0)
    if ty == "tube":
        e = p["R"] + p["r"]
        return np.array([-e, -e, -p["r"]]), np.array([e, e, p["r"]])
    if ty == "blobs":
        C = np.asarray(p["c"])
        r = np.asarray([max(x) for x in p["r"]])[:, None]
        return (C - r).min(0) - p["k"], (C + r).max(0) + p["k"]
    if ty == "sweep":
        S = np.asarray(p["segs"])
        r = np.maximum(S[:, 6], S[:, 7])[:, None]
        E = np.concatenate([S[:, :3] - r, S[:, 3:6] - r, S[:, :3] + r, S[:, 3:6] + r])
        return E.min(0) - p["k"], E.max(0) + p["k"]
    if ty == "ntorus":
        e = (p["R"] + p["r"] * (1 + sum(abs(a) for a in p["amp"]))) * np.asarray(p["stretch"])
        ez = p["r"] * (1 + sum(abs(a) for a in p["amp"])) * p["stretch"][2]
        return np.array([-e[0], -e[1], -ez]), np.array([e[0], e[1], ez])
    if ty == "pebble":
        e = p["r0"] * (1 + sum(abs(a) for a in p["amp"])) * np.asarray(p["stretch"])
        return np.array([-e[0], -e[1], max(-e[2], p["zf"] * p["stretch"][2] - 1e-9)]), e
    raise ValueError(ty)


def term_world_bbox(t):
    lo, hi = term_local_bbox(t)
    C = np.array([[lo[0] if i & 1 == 0 else hi[0], lo[1] if i & 2 == 0 else hi[1], lo[2] if i & 4 == 0 else hi[2]]
                  for i in range(8)])
    W = to_world(t, C)
    return W.min(0), W.max(0)


def term_center(t):
    lo, hi = term_local_bbox(t)
    return to_world(t, (0.5 * (lo + hi))[None])[0]


# ---------------------------------------------------------------- analytic volumes

def term_volume(t):
    """(volume, method). method 'analytic' | 'quadrature' | None (no closed form: metaballs)."""
    p = t["p"]
    ty = t["type"]
    if ty == "box":
        a, b, c = p["half"]
        return 8 * a * b * c, "analytic"
    if ty == "rbox":
        r = p["rr"]
        A, B, C = (2 * (h - r) for h in p["half"])
        return A * B * C + 2 * (A * B + B * C + C * A) * r + np.pi * r * r * (A + B + C) + 4 / 3 * np.pi * r ** 3, \
            "analytic"
    if ty == "sphere":
        return 4 / 3 * np.pi * p["r"] ** 3, "analytic"
    if ty == "capsule":
        return np.pi * p["r"] ** 2 * (p["z1"] - p["z0"]) + 4 / 3 * np.pi * p["r"] ** 3, "analytic"
    if ty == "torus":
        return 2 * np.pi ** 2 * p["R"] * p["r"] ** 2, "analytic"
    if ty in ("cylinder", "cone", "revolve"):
        return abs(loop_revolve_volume(revolve_profile(t))), "analytic"
    if ty == "extrude":
        loops, z0, z1, taper, _ = extrude_loops(t)
        A = sum(loop_area(L) for L in loops)
        return A * (z1 - z0) * (1 + taper + taper * taper) / 3.0, "analytic"
    if ty == "tube":
        return np.pi * p["r"] ** 2 * p["R"] * p["angle"] + 4 / 3 * np.pi * p["r"] ** 3, "analytic"
    if ty == "stone":
        # star-shaped in the stretched frame: V = prod(stretch) * int_S2 (r0 m(u))^3 / 3 dOmega (Gauss-Legendre x
        # uniform phi; converged to < 1e-9 relative for these band-limited m)
        x, wgt = np.polynomial.legendre.leggauss(160)
        ph = TAU * (np.arange(320) + 0.5) / 320
        ct, phi = np.meshgrid(x, ph, indexing="ij")
        st = np.sqrt(1 - ct * ct)
        U = np.stack([st * np.cos(phi), st * np.sin(phi), ct], -1)
        _, m = _stone_m(t, U)
        integ = ((p["r0"] * m) ** 3 / 3.0).sum(1) * (TAU / 320)
        return float(np.prod(p["stretch"]) * (integ * wgt).sum()), "quadrature"
    if ty in ("metaballs", "blobs", "sweep", "ntorus", "pebble"):
        return None, None
    raise ValueError(ty)


# ---------------------------------------------------------------- exact tessellation

def revolve_mesh(t, seg):
    """Closed shell of a profile of revolution (poles where the profile touches the axis)."""
    P2, crease, _ = sample_loop(revolve_profile(t), seg)
    n = int(seg)
    ang = TAU * np.arange(n) / n
    cs, sn = np.cos(ang), np.sin(ang)
    X, idx = [], []
    for r, z in P2:
        if r < 1e-12:
            idx.append(("pole", len(X)))
            X.append([0.0, 0.0, z])
        else:
            idx.append(("ring", len(X)))
            X.extend(np.stack([r * cs, r * sn, np.full(n, z)], 1).tolist())
    F = []
    k = len(P2)
    for i in range(k):
        (ka, a), (kb, b) = idx[i], idx[(i + 1) % k]
        if ka == "pole" and kb == "pole":
            continue
        for j in range(n):
            j2 = (j + 1) % n
            if ka == "ring" and kb == "ring":
                F += [(a + j, a + j2, b + j2), (a + j, b + j2, b + j)]
            elif ka == "pole":
                F.append((a, b + j2, b + j))
            else:
                F.append((a + j, a + j2, b))
    V = to_world(t, np.array(X, float))
    F = np.array(F, np.int64)
    if signed_volume(V, F) < 0:
        F = F[:, ::-1]
    return V, F


def _cut_loops(base, cut):
    """A sub term (box, cylinder, extrude; axis +w of base) -> (loop in base (x, y), z_lo, z_hi) in base coords."""
    ob, ub, vb, wb = axes(base)
    oc, uc, vc, wc = axes(cut)
    if np.dot(wc, wb) < 1 - 1e-9:
        raise ValueError("cut: the sub term's axis must be +w of the base")
    # snapped to 1e-12: after a pose rotation, exact ties (holes on a grid) must stay exact for the triangulation
    c2 = np.round(np.array([np.dot(oc - ob, ub), np.dot(oc - ob, vb)]), 12)
    ang = float(np.round(np.arctan2(np.dot(uc, vb), np.dot(uc, ub)), 12))
    zc = float(np.round(np.dot(oc - ob, wb), 12))
    R2 = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])

    def tr(L):
        out = []
        for s in L:
            if s["type"] == "line":
                out.append(line(c2 + R2 @ np.array(s["a"]), c2 + R2 @ np.array(s["b"])))
            else:
                out.append(arc(c2 + R2 @ np.array(s["c"]), s["r"], s["a0"] + ang, s["a1"] + ang))
        return out
    p = cut["p"]
    if cut["type"] == "cylinder":
        return circle_loop(c2, p["r"]), zc + p["z0"], zc + p["z1"]
    if cut["type"] in ("box", "extrude"):
        loops, z0, z1, taper, _ = extrude_loops(cut)
        if taper != 1.0 or len(loops) != 1:
            raise ValueError("cut: only untapered single-loop prisms")
        return tr(loops[0]), zc + z0, zc + z1
    raise ValueError(f"cut: unsupported type {cut['type']}")


def _reverse_loop(L):
    out = []
    for s in reversed(L):
        if s["type"] == "line":
            out.append(line(s["b"], s["a"]))
        else:
            out.append(arc(s["c"], s["r"], s["a1"], s["a0"]))
    return out


def _orient(L, ccw):
    return L if (loop_area(L) > 0) == ccw else _reverse_loop(L)


def cut_plan(base, cuts):
    """-> (outer ccw, holes [cw], pockets [(loop cw, z_floor)], z0, z1, taper, pivot)."""
    loops, z0, z1, taper, pivot = extrude_loops(base)
    outer = _orient(loops[0], True)
    holes = [_orient(L, False) for L in loops[1:]]
    pockets = []
    tol = 1e-9 * max(1.0, z1 - z0)
    for c in cuts:
        L, lo, hi = _cut_loops(base, c)
        if hi < z1 - tol:
            raise ValueError("cut: does not reach the top face")
        if taper != 1.0:
            raise ValueError("cut: tapered base")
        if lo <= z0 + tol:
            holes.append(_orient(L, False))
        else:
            pockets.append((_orient(L, False), lo))
    return outer, holes, pockets, z0, z1, taper, pivot


def extrude_mesh(base, cuts, seg):
    outer, holes, pockets, z0, z1, taper, pivot = cut_plan(base, cuts)
    S_out = sample_loop(outer, seg)[0]
    S_h = [sample_loop(L, seg)[0] for L in holes]
    S_p = [sample_loop(L, seg)[0] for L, _ in pockets]
    X, F = [], []

    def ring(P2, z, scale=1.0):
        i0 = len(X)
        Q = np.asarray(pivot) + (P2 - np.asarray(pivot)) * scale
        X.extend(np.c_[Q, np.full(len(Q), z)].tolist())
        return i0

    def wall(lo, hi, k):  # loop orientation decides the facing (ccw outer -> outward; cw holes -> into the hole)
        for i in range(k):
            j = (i + 1) % k
            F.extend([(lo + i, lo + j, hi + j), (lo + i, hi + j, hi + i)])

    b_out, t_out = ring(S_out, z0), ring(S_out, z1, taper)
    wall(b_out, t_out, len(S_out))
    b_h, t_h = [], []
    for H in S_h:
        b_h.append(ring(H, z0))
        t_h.append(ring(H, z1))
        wall(b_h[-1], t_h[-1], len(H))
    t_p, f_p = [], []
    for Pk, (_, zf) in zip(S_p, pockets):
        f_p.append(ring(Pk, zf))
        t_p.append(ring(Pk, z1))
        wall(f_p[-1], t_p[-1], len(Pk))

    def cap(rings_pts, starts, up):
        _, T = triangulate(rings_pts[0], rings_pts[1:])
        offs = np.cumsum([0] + [len(r) for r in rings_pts])
        gmap = np.concatenate([np.arange(len(r)) + s for r, s in zip(rings_pts, starts)])
        assert len(gmap) == offs[-1]
        G = gmap[T]
        F.extend((G if up else G[:, ::-1]).tolist())
    cap([S_out] + S_h, [b_out] + b_h, False)
    cap([S_out] + S_h + S_p, [t_out] + t_h + t_p, True)
    for Pk, s in zip(S_p, f_p):
        _floor(F, Pk, s)
    V = to_world(base, np.array(X, float))
    return V, np.array(F, np.int64)


def _floor(F, Pk, start):
    """Pocket floor: the pocket loop is clockwise (seen from +w); triangulate it counter-clockwise, face +w."""
    k = len(Pk)
    rev = Pk[::-1]
    _, T = triangulate(rev)
    G = (k - 1 - T) + start
    F.extend(G.tolist())


def cut_volume(base, cuts):
    outer, holes, pockets, z0, z1, taper, _ = cut_plan(base, cuts)
    A = loop_area(outer) + sum(loop_area(L) for L in holes)
    V = A * (z1 - z0) * (1 + taper + taper * taper) / 3.0
    for L, zf in pockets:
        V += loop_area(L) * (z1 - zf)  # cw loop: negative area
    return V


_NETS_SHIFTS = [(0.0, 0.0, 0.0), (0.37, 0.21, 0.13), (0.61, 0.43, 0.29), (0.17, 0.71, 0.53), (0.83, 0.07, 0.67),
                (0.29, 0.89, 0.41), (0.53, 0.31, 0.83), (0.11, 0.59, 0.97)]


def _nets_once(sdf, lo, hi, h, newton):
    n = np.ceil((hi - lo) / h).astype(int) + 1
    axes_ = [lo[i] + h * np.arange(n[i]) for i in range(3)]
    if int(np.prod(n)) <= (1 << 22):
        G = np.stack(np.meshgrid(*axes_, indexing="ij"), -1).reshape(-1, 3)
        f = sdf(G).reshape(tuple(n))
    else:  # large grids: exact values only near the surface (coarse pass every 4th sample), same sign elsewhere
        step = 4
        cidx = [np.arange(0, n[i] + step - 1, step) for i in range(3)]
        Gc = np.stack(np.meshgrid(*[lo[i] + h * cidx[i] for i in range(3)], indexing="ij"), -1).reshape(-1, 3)
        fc = sdf(Gc).reshape(tuple(len(c) for c in cidx))
        thr = 2.0 * np.sqrt(3) * (step / 2.0 + 0.5) * h
        near_idx = [np.minimum((np.arange(n[i]) + step // 2) // step, len(cidx[i]) - 1) for i in range(3)]
        FC = fc[np.ix_(*near_idx)]
        f = np.where(FC < 0, -thr, thr)
        ii = np.nonzero(np.abs(FC) < thr)
        del FC
        P = np.stack([lo[i] + h * ii[i] for i in range(3)], 1)
        vals = np.empty(len(P))
        for s0 in range(0, len(P), 1 << 18):
            vals[s0:s0 + (1 << 18)] = sdf(P[s0:s0 + (1 << 18)])
        f[ii] = np.clip(vals, -thr, thr)
    V, F = surface_nets(f)
    V = lo + V * h
    e = 1e-4 * h
    for _ in range(newton):
        d = sdf(V)
        g = np.stack([(sdf(V + e * np.eye(3)[k]) - sdf(V - e * np.eye(3)[k])) / (2 * e) for k in range(3)], 1)
        V = V - (d / np.maximum((g * g).sum(1), 1e-12))[:, None] * g
    return V, F


def nets_mesh(sdf, lo, hi, h, newton=4):
    """Surface nets of an SDF over the box [lo, hi] at spacing h, vertices projected onto the zero set (Newton).
    Naive surface nets can leave edges with 4 faces where two sheets touch diagonally in a cell; the clean design must
    be a closed 2-manifold (FYM-L3r N5), so the grid origin is shifted by a fixed sequence of sub-voxel offsets until
    every edge has exactly two faces (the fewest non-manifold edges otherwise)."""
    best = None
    for sh in _NETS_SHIFTS:
        lo_ = np.asarray(lo) - 3 * h - np.asarray(sh) * h
        hi_ = np.asarray(hi) + 3 * h
        V, F = _nets_once(sdf, lo_, hi_, h, newton)
        bad = int((edge_use_counts(F) != 2).sum())
        if best is None or bad < best[0]:
            best = (bad, V, F)
        if bad == 0:
            break
    return best[1], best[2]


def feature_size(t):
    """Smallest feature of an organic term (the clean surface-nets spacing is at most a tenth of it)."""
    p = t["p"]
    if t["type"] == "tube":
        return p["r"]
    if t["type"] == "metaballs":
        return min(min(p["r"]), 2 * p["k"])
    if t["type"] == "stone":
        return p["r0"] * min(p["stretch"]) * 0.8
    if t["type"] == "rbox":
        return 2 * p["rr"]
    if t["type"] == "blobs":
        return min(min(r) for r in p["r"]) * 1.5
    if t["type"] == "sweep":
        return min(min(sg[6], sg[7]) for sg in p["segs"]) * 3.0
    if t["type"] == "ntorus":
        return p["r"] * min(p["stretch"])
    if t["type"] == "pebble":
        return p["r0"] * min(p["stretch"]) * 0.8
    return np.inf


def construction_mesh(terms, cons, seg, h_nets):
    """Clean mesh: list of (V, F, shell_index)."""
    out = []
    for si, c in enumerate(cons):
        t = terms[c["term"]]
        if c["shell"] == "cut":
            V, F = extrude_mesh(t, [terms[j] for j in c["cuts"]], seg)
        elif t["type"] in REVOLVED:
            V, F = revolve_mesh(t, seg)
        elif t["type"] in ("box", "extrude"):
            V, F = extrude_mesh(t, [], seg)
        elif t["type"] in ORGANIC:
            lo, hi = term_world_bbox(t)
            V, F = nets_mesh(lambda P, t=t: term_sdf(t, P), lo, hi, min(h_nets, 0.1 * feature_size(t)))
        else:
            raise ValueError(t["type"])
        if c["shell"] == "cavity":
            F = F[:, ::-1]
        out.append((V, F, si))
    return out


def shell_volume(terms, c):
    t = terms[c["term"]]
    if c["shell"] == "cut":
        return cut_volume(t, [terms[j] for j in c["cuts"]]), "analytic"
    v, m = term_volume(t)
    if c["shell"] == "cavity":
        v = -v
    return v, m


# ---------------------------------------------------------------- feature curves

def _curve_from_seg(s, pts3, frame_t, z, scale=1.0, pivot=(0.0, 0.0)):
    o, u, v, w = axes(frame_t)
    piv = np.asarray(pivot)

    def W(p2):
        q = piv + (np.asarray(p2) - piv) * scale
        return o + q[0] * u + q[1] * v + z * w
    if s["type"] == "line":
        return {"type": "line", "a": W(s["a"]).tolist(), "b": W(s["b"]).tolist(), "points": pts3}
    full = abs(abs(s["a1"] - s["a0"]) - TAU) < 1e-12
    c = {"type": "circle" if full else "arc", "center": W(s["c"]).tolist(), "normal": w.tolist(),
         "radius": s["r"] * scale, "points": pts3}
    if not full:
        c.update(start=W(seg_start(s)).tolist(), end=W(seg_end(s)).tolist(),
                 angle_deg=float(np.degrees(s["a1"] - s["a0"])))
    return c


def _loop_curves(L, seg, t, z, scale=1.0, pivot=(0.0, 0.0)):
    P2, _, sid = sample_loop(L, seg)
    out = []
    piv = np.asarray(pivot)
    o, u, v, w = axes(t)
    for i, s in enumerate(L):
        idx = np.nonzero(sid == i)[0]
        pts = list(P2[idx]) + [seg_end(s)]
        Q = piv + (np.array(pts) - piv) * scale
        pts3 = (o + Q[:, :1] * u + Q[:, 1:2] * v + z * w).tolist()
        out.append(_curve_from_seg(s, pts3, t, z, scale, pivot))
    return out


def _verticals(L, seg, t, zlo, zhi, scale_top=1.0, pivot=(0.0, 0.0)):
    P2, crease, _ = sample_loop(L, seg)
    out = []
    o, u, v, w = axes(t)
    piv = np.asarray(pivot)
    for p in P2[crease]:
        q = piv + (p - piv) * scale_top
        a = o + p[0] * u + p[1] * v + zlo * w
        b = o + q[0] * u + q[1] * v + zhi * w
        out.append({"type": "line", "a": a.tolist(), "b": b.tolist(), "points": [a.tolist(), b.tolist()]})
    return out


def shell_curves(terms, c, seg):
    """Sharp feature curves of one construction shell (before the on-surface filter)."""
    t = terms[c["term"]]
    out = []
    if c["shell"] == "cut" or t["type"] in ("box", "extrude"):
        cuts = [terms[j] for j in c.get("cuts", [])]
        outer, holes, pockets, z0, z1, taper, pivot = cut_plan(t, cuts)
        for L in [outer] + holes:
            out += _loop_curves(L, seg, t, z0)
            out += _loop_curves(L, seg, t, z1, taper if L is outer else 1.0, pivot)
            out += _verticals(L, seg, t, z0, z1, taper if L is outer else 1.0, pivot)
        for L, zf in pockets:
            out += _loop_curves(L, seg, t, z1) + _loop_curves(L, seg, t, zf) + _verticals(L, seg, t, zf, z1)
    elif t["type"] in REVOLVED:
        P2, crease, _ = sample_loop(revolve_profile(t), seg)
        o, u, v, w = axes(t)
        ang = TAU * np.arange(seg + 1) / seg
        for r, z in P2[crease]:
            if r < 1e-12:
                continue
            pts = o + z * w + r * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v)
            out.append({"type": "circle", "center": (o + z * w).tolist(), "normal": w.tolist(), "radius": float(r),
                        "points": pts.tolist()})
    for cv in out:
        cv["term"] = c["term"]
        cv["sharp"] = True
    return out


def circle_curve(center, normal, r, n=96, **kw):
    w = np.asarray(normal, float)
    u, v, w = frame_from_w(w)
    ang = TAU * np.arange(n + 1) / n
    pts = np.asarray(center) + r * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v)
    return dict({"type": "circle", "center": list(map(float, center)), "normal": w.tolist(), "radius": float(r),
                 "points": pts.tolist(), "sharp": True}, **kw)


# ---------------------------------------------------------------- relations

def tdir(t, key):
    return np.array(t[key], float)


def _angle_deg(a, b):
    c = abs(float(np.dot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return float(np.degrees(np.arccos(min(1.0, c))))


def _pget(t, path):
    x = t["p"]
    for k in path.split("."):
        x = x[int(k)] if isinstance(x, list) else x[k]
    return float(x)


def _reflect(p, plane):
    q, n = np.asarray(plane["p"], float), np.asarray(plane["n"], float)
    n = n / np.linalg.norm(n)
    return p - 2 * np.dot(p - q, n) * n


def _rot_about(p, axis, ang):
    q, d = np.asarray(axis["p"], float), np.asarray(axis["d"], float)
    d = d / np.linalg.norm(d)
    v = p - q
    return q + v * np.cos(ang) + np.cross(d, v) * np.sin(ang) + d * np.dot(d, v) * (1 - np.cos(ang))


def relation_residual(rel, terms, diag):
    """Measured residual of a declared relation on (world) terms: angles in degrees, lengths / diag, sizes relative.
    0 (to rounding) on the clean design."""
    ty = rel["type"]
    T = [terms[i] for i in rel.get("terms", [])]
    if ty in ("parallel", "orthogonal"):
        a = _angle_deg(tdir(T[0], rel["dirs"][0]), tdir(T[1], rel["dirs"][1]))
        return {"angle_deg": a if ty == "parallel" else abs(90.0 - a)}
    if ty == "coaxial":
        d0 = tdir(T[0], "w")
        ang, off = 0.0, 0.0
        for t in T[1:]:
            ang = max(ang, _angle_deg(d0, tdir(t, "w")))
            off = max(off, float(np.linalg.norm(np.cross(np.array(t["o"]) - np.array(T[0]["o"]), d0))) / diag)
        return {"angle_deg": ang, "offset_rel": off}
    if ty == "equal":
        vals = np.array([_pget(t, rel["param"]) for t in T])
        return {"size_rel": float((vals.max() - vals.min()) / max(abs(vals).max(), 1e-300))}
    if ty == "symmetric":
        off, ang = 0.0, 0.0
        n = np.asarray(rel["plane"]["n"], float)
        for i, j in rel["pairs"]:
            a, b = terms[i], terms[j]
            off = max(off, float(np.linalg.norm(_reflect(term_center(a), rel["plane"]) - term_center(b))) / diag)
            wa = tdir(a, "w") - 2 * np.dot(tdir(a, "w"), n) * n / np.dot(n, n)
            ang = max(ang, _angle_deg(wa, tdir(b, "w")))
        return {"offset_rel": off, "angle_deg": ang}
    if ty == "pattern_linear":
        st = np.asarray(rel["step"], float)
        C = [term_center(t) for t in T]
        off = max(float(np.linalg.norm(C[k + 1] - C[k] - st)) for k in range(len(C) - 1)) / diag
        ang = max(_angle_deg(tdir(T[0], "w"), tdir(t, "w")) for t in T)
        return {"offset_rel": off, "angle_deg": ang}
    if ty == "pattern_circular":
        ang = np.radians(rel["angle_deg"])
        C = [term_center(t) for t in T]
        off = max(float(np.linalg.norm(_rot_about(C[k], rel["axis"], ang) - C[k + 1])) for k in range(len(C) - 1))
        return {"offset_rel": off / diag}
    if ty in ("profile_rotational", "profile_mirror"):
        t = terms[rel["term"]]
        loops, *_ = extrude_loops(t) if t["type"] in ("box", "extrude") else ([revolve_profile(t)],)
        P2 = sample_loop(loops[0], 256)[0]
        if ty == "profile_rotational":
            a = TAU / rel["order"]
            c = np.asarray(rel["center"], float)
            Rm = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            Q = c + (P2 - c) @ Rm.T
        else:
            q, d = np.asarray(rel["line"]["p"], float), np.asarray(rel["line"]["d"], float)
            d = d / np.linalg.norm(d)
            D = P2 - q
            Q = q + 2 * (D @ d)[:, None] * d - D
        dist = np.sqrt(((Q[:, None, :] - P2[None, :, :]) ** 2).sum(-1)).min(1).max()
        return {"offset_rel": float(dist) / diag}
    raise ValueError(ty)


def residual_max(res):
    return max(res.values())


def transform_relation(rel, R, tr):
    rel = copy.deepcopy(rel)
    if "plane" in rel:
        rel["plane"] = {"p": (R @ np.array(rel["plane"]["p"]) + tr).tolist(), "n": (R @ np.array(rel["plane"]["n"])).tolist()}
    if "axis" in rel:
        rel["axis"] = {"p": (R @ np.array(rel["axis"]["p"]) + tr).tolist(), "d": (R @ np.array(rel["axis"]["d"])).tolist()}
    if "step" in rel:
        rel["step"] = (R @ np.array(rel["step"])).tolist()
    return rel


def transform_curve(cv, R, tr):
    cv = copy.deepcopy(cv)
    for k in ("a", "b", "center", "start", "end"):
        if k in cv:
            cv[k] = (R @ np.array(cv[k]) + tr).tolist()
    if "normal" in cv:
        cv["normal"] = (R @ np.array(cv["normal"])).tolist()
    cv["points"] = (np.array(cv["points"]) @ R.T + tr).tolist()
    return cv
