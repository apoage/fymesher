"""Visible-surface shares of a clean design by surface type (FYM-L3s, review REV-FYM-L3r M1).

The class labels of the synthetic set are derived from WHAT A MODULE WOULD SEE: the share of the design's visible
surface area per surface type, not from which terms the program happens to use.

Measurement (`surface_shares`):
  1. area-uniform samples (N_SAMPLES, seeded by the DESIGN KEY, so the poses / extras variants of one design draw
     the same samples in the design's own frame) on the clean construction shells of the design; hidden
     extras (inner copy, debris) are not part of the design and are never sampled;
  2. hidden area carries no weight: a sample strictly inside the solid (|program SDF| > VIS_TOL x diag, i.e. the
     internal portion of an interpenetrating shell, a sunk leg end) and every sample of an ENCLOSED cavity (a
     cavity shell whose surface lies strictly inside the solid without it: the union's boundary never reaches it)
     are dropped;
  3. every kept sample is attributed to its term (the shell's term; on a cut shell, the nearest of the base and its
     cuts by |SDF|) and typed by the term's local geometry. The types are geometric predicates (a sample can have
     several):
       planar    the surface is flat there (box faces, extrusion caps and line walls, flat annuli of a revolve
                 profile, pocket floors, rounded-box face regions)
       revolved  the surface is a surface of revolution there: every face of a revolved term INCLUDING its flat
                 caps, revolved holes (drilled cylinders, their floors), cylindrical walls (arc walls of an extrusion:
                 slot ends, rounded corners, gear arcs), the caps of an extruded set of concentric circles (= a
                 cylinder / tube) and the rounded-box fillets (quarter cylinders, sphere corners)
       prism     the surface belongs to a RIGHT PRISM (walls and caps): box, untapered extrusion (holes and pockets
                 cut into it included), cylinder, a cone with r0 == r1, a revolve of an axis-parallel rectangle
                 profile (a cylinder or tube however the program builds it)
       free      out-of-vocabulary free-form (stone, metaballs, blobs, sweeps, tube, noisy torus, pebble)
  4. share[type] = kept samples of that type / kept samples. `visible` = kept / all samples.

The same solid gets the same shares however its program builds it (a box and a 4-gon prism, a cylinder and an
extruded circle) up to the sampling (N_SAMPLES = 20000: standard error <= 0.0035 of a share).
"""
from __future__ import annotations

import numpy as np

from geom import face_areas, rng_of
from program import REVOLVED, extrude_loops, program_sdf, revolve_profile, term_sdf, to_local

N_SAMPLES = 20000
VIS_TOL = 2e-3  # x diag: samples further inside the solid than this are hidden (internal overlap)
FREEFORM = ("stone", "metaballs", "tube", "blobs", "sweep", "ntorus", "pebble")
TYPES = ("planar", "revolved", "prism", "free")


# ---------------------------------------------------------------- per-term geometry


def _seg_dist(px, py, s):
    """Distance from 2-D points to one profile segment (line or arc)."""
    if s["type"] == "line":
        (ax, ay), (bx, by) = s["a"], s["b"]
        ex, ey = bx - ax, by - ay
        t = np.clip(((px - ax) * ex + (py - ay) * ey) / max(ex * ex + ey * ey, 1e-300), 0.0, 1.0)
        return np.hypot(px - ax - t * ex, py - ay - t * ey)
    cx, cy = s["c"]
    a0, a1 = min(s["a0"], s["a1"]), max(s["a0"], s["a1"])
    ang = np.arctan2(py - cy, px - cx)
    # angle inside the arc's span (mod 2 pi) -> radial distance, else the nearer end point
    rel = np.mod(ang - a0, 2 * np.pi)
    inside = rel <= (a1 - a0) + 1e-12
    d_rad = np.abs(np.hypot(px - cx, py - cy) - s["r"])
    e0 = (cx + s["r"] * np.cos(a0), cy + s["r"] * np.sin(a0))
    e1 = (cx + s["r"] * np.cos(a1), cy + s["r"] * np.sin(a1))
    d_end = np.minimum(np.hypot(px - e0[0], py - e0[1]), np.hypot(px - e1[0], py - e1[1]))
    return np.where(inside, d_rad, d_end)


def _nearest_seg(px, py, loops, skip_axis=False):
    """-> (index into the flattened segment list, distance)."""
    segs = [s for L in loops for s in L]
    D = []
    for s in segs:
        d = _seg_dist(px, py, s)
        if skip_axis and s["type"] == "line" and abs(s["a"][0]) < 1e-12 and abs(s["b"][0]) < 1e-12:
            d = np.full_like(d, np.inf)  # an on-axis profile edge carries no surface
        D.append(d)
    D = np.stack(D)
    j = D.argmin(0)
    return segs, j, D[j, np.arange(len(px))]


def _is_full_circle(s):
    return s["type"] == "arc" and abs(abs(s["a1"] - s["a0"]) - 2 * np.pi) < 1e-9


def concentric_circles(loops):
    """All loops single full circles about one centre (an extruded disc / tube)."""
    if not all(len(L) == 1 and _is_full_circle(L[0]) for L in loops):
        return False
    c0 = np.asarray(loops[0][0]["c"], float)
    return all(np.allclose(L[0]["c"], c0, atol=1e-12) for L in loops)


def is_rectangle(loop):
    """One loop of 4 line segments with right angles (any orientation)."""
    if len(loop) != 4 or any(s["type"] != "line" for s in loop):
        return False
    d = [np.asarray(s["b"], float) - np.asarray(s["a"], float) for s in loop]
    n = [np.linalg.norm(x) for x in d]
    if min(n) < 1e-12:
        return False
    return all(abs(np.dot(d[i], d[(i + 1) % 4])) <= 1e-9 * n[i] * n[(i + 1) % 4] for i in range(4))


def revolve_is_prism(t):
    """A revolved term whose profile is an axis-parallel rectangle (a cylinder or a tube): a right prism."""
    if t["type"] == "cylinder":
        return True
    if t["type"] == "cone":
        return abs(t["p"]["r0"] - t["p"]["r1"]) < 1e-12
    if t["type"] != "revolve":
        return False
    prof = [s for s in t["p"]["profile"]]
    if any(s["type"] != "line" for s in prof):
        return False
    zs = set()
    for s in prof:
        (r0, z0), (r1, z1) = s["a"], s["b"]
        if abs(r0) < 1e-12 and abs(r1) < 1e-12:
            continue  # on the axis
        if abs(z0 - z1) < 1e-12:
            zs.add(round(z0, 12))
        elif abs(r0 - r1) > 1e-12:
            return False  # a sloped segment: a cone, not a prism
    return len(zs) == 2


def term_is_prism(t):
    if t["type"] == "box":
        return True
    if t["type"] == "extrude":
        return t["p"].get("taper", 1.0) == 1.0
    if t["type"] in REVOLVED:
        return revolve_is_prism(t)
    return False


def classify(t, P, diag, prism_override=None):
    """Surface-type flags (dict of bool arrays) of points P lying on term t's surface."""
    n = len(P)
    z = np.zeros(n, bool)
    out = {"planar": z.copy(), "revolved": z.copy(), "prism": z.copy(), "free": z.copy()}
    ty = t["type"]
    prism = term_is_prism(t) if prism_override is None else prism_override
    out["prism"][:] = prism
    if ty in FREEFORM:
        out["free"][:] = True
        return out
    x, y, zz = to_local(t, P)
    p = t["p"]
    if ty == "box":
        out["planar"][:] = True
        return out
    if ty == "rbox":
        q = np.abs(np.stack([x, y, zz], 1)) - (np.asarray(p["half"]) - p["rr"])
        k = (q > 1e-9 * diag).sum(1)
        out["planar"] = k <= 1
        out["revolved"] = k >= 2  # edge fillets (quarter cylinders) and sphere corners
        return out
    if ty in REVOLVED:
        out["revolved"][:] = True
        rho = np.hypot(x, y)
        segs, j, _ = _nearest_seg(rho, zz, [revolve_profile(t)], skip_axis=True)
        flat = np.array([s["type"] == "line" and abs(s["a"][1] - s["b"][1]) < 1e-12 for s in segs])
        out["planar"] = flat[j]
        return out
    if ty == "extrude":
        loops, z0, z1, taper, pivot = extrude_loops(t)
        sc = 1.0 + (taper - 1.0) * np.clip((zz - z0) / (z1 - z0), 0.0, 1.0)
        lx = pivot[0] + (x - pivot[0]) / sc
        ly = pivot[1] + (y - pivot[1]) / sc
        segs, j, d2 = _nearest_seg(lx, ly, loops)
        d2 = d2 * sc
        dz = np.minimum(np.abs(zz - z0), np.abs(zz - z1))
        cap = dz < d2
        piv = np.asarray(pivot, float)
        arc_rev = np.array([s["type"] == "arc" and (taper == 1.0 or np.allclose(s["c"], piv, atol=1e-12))
                            for s in segs])
        is_line = np.array([s["type"] == "line" for s in segs])
        cap_rev = concentric_circles(loops) and (taper == 1.0 or np.allclose(loops[0][0]["c"], piv, atol=1e-12))
        out["planar"] = cap | is_line[j]
        out["revolved"] = np.where(cap, cap_rev, arc_rev[j])
        return out
    raise ValueError(ty)


# ---------------------------------------------------------------- the measurement


def _area_samples(V, F, n, rng):
    A = face_areas(V, F)
    fi = rng.choice(len(F), n, p=A / A.sum())
    u = rng.random((n, 2))
    s = u.sum(1) > 1
    u[s] = 1 - u[s]
    T = V[F[fi]]
    return T[:, 0] + u[:, :1] * (T[:, 1] - T[:, 0]) + u[:, 1:] * (T[:, 2] - T[:, 0])


def enclosed_cavity(terms, ti, V, diag):
    """A cavity shell (sub term ti) is enclosed when its surface lies strictly inside the solid without it."""
    others = [t for j, t in enumerate(terms) if j != ti]
    return bool((program_sdf(others, V) < -VIS_TOL * diag).all())


def surface_shares(key, terms, cons, shells, diag, n=N_SAMPLES):
    """key: the seed (the design key); terms: posed program terms; cons: the construction; shells: [(V, F, shell index)] of the DESIGN (no extras).
    -> {"planar", "revolved", "prism", "free": share of the visible area, "visible": kept fraction, "n": samples,
        "doc": ...}"""
    rng = rng_of("surface_shares", key)
    A = np.array([face_areas(V, F).sum() for V, F, _ in shells])
    k = rng.multinomial(n, A / A.sum())
    flags = {ty: [] for ty in TYPES}
    kept = 0
    for (V, F, si), m in zip(shells, k):
        if m == 0:
            continue
        c = cons[si]
        t = terms[c["term"]]
        if c["shell"] == "cavity":
            if enclosed_cavity(terms, c["term"], V, diag):
                continue
        P = _area_samples(V, F, int(m), rng)
        vis = np.abs(program_sdf(terms, P)) <= VIS_TOL * diag
        P = P[vis]
        if len(P) == 0:
            continue
        kept += len(P)
        if c["shell"] == "cut":
            cand = [c["term"]] + list(c["cuts"])
            D = np.stack([np.abs(term_sdf(terms[i], P)) for i in cand])
            j = D.argmin(0)
            base_prism = term_is_prism(t)
            parts = {ty: np.zeros(len(P), bool) for ty in TYPES}
            for a, i in enumerate(cand):
                mk = j == a
                if mk.any():
                    f = classify(terms[i], P[mk], diag, prism_override=base_prism)
                    for ty in TYPES:
                        parts[ty][mk] = f[ty]
            f = parts
        else:
            f = classify(t, P, diag)
        for ty in TYPES:
            flags[ty].append(f[ty])
    out = {}
    for ty in TYPES:
        out[ty] = float(np.concatenate(flags[ty]).mean()) if kept else 0.0
    out["visible"] = kept / n
    out["n"] = n
    return out
