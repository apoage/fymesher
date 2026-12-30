"""SUBTRACTIVE term family `cut` (FYM-FS7): a host term minus negative primitives (holes, pockets, slots, counterbores,
dimples, chamfer cuts / V-grooves), on the ONE term interface of terms/__init__.py. No engine change: a cut is one
term whose emission is the host with the cuts applied, so "this term removes volume from its parent" is expressed
inside the term (the parent is part of the term's own parameters).

METHOD (published methods, named):
- Host: the cheap host families already on the interface (box / cylinder / extrusion of terms/primitives.py and
  terms/sweeps.py) are fitted to the region; a box host's extents come from the dominant face planes (the FS1b mode
  box), a cylinder host's radius from the OUTWARD-facing side samples only (the bore of a tube does not pull it in).
- Concave regions: input faces farther than OFF_HOST_H x h from the host surface, split into connected components
  (each component is a cut candidate: a hole, a counterbore, a pocket, ...).
- Primitive detection per component: the shape-detection scoring of Schnabel, Wahl & Klein 2007, "Efficient RANSAC
  for point-cloud shape detection" (Computer Graphics Forum 26(2)): every candidate primitive is fitted (least squares:
  Kasa circle / sphere fits, plane fits, a rectangle from the 4-fold normal orientation) and scored by its INLIERS =
  points within a distance tolerance whose normal deviates by less than a fixed angle from the primitive's normal;
  the primitive with the largest inlier share wins (ties: fewer parameters). The deterministic variant is used (the
  candidate shapes come from the component itself, not from random minimal sets: a component is one feature).
- Boolean sign from the normal orientation (as in the classical B-rep / CSG reconstruction route, e.g. the sign rule
  used by Du et al. 2018 "InverseCSG" for its primitive candidates): the input surface of a CUT is the inside of the
  negative primitive, so its normals point INTO the primitive's solid (a hole's wall normals point at the axis; a
  boss's point away). `_sign_ok` is that one test; a component whose normals point out of its primitive is not a cut.
  A wedge (chamfer cut / V-groove) is a convex set of half-spaces: two planes must form a CONCAVE dihedral (each
  plane's normal points toward the other plane), one plane (a chamfer) must face away from the host's centre.
- Exact difference for the emission: manifold3d (Apache-2.0, optional) when installed; else the cut walls + rim loops
  are STITCHED into the host's planar face (`_stitch`: prism hosts with all cuts along the prism axis, or box hosts
  with only wedge cuts along one box axis): closed by construction. Without manifold3d and outside those cases the
  cut is dropped from the emission (reported in `dropped`), never drawn open.

LEVEL RULE (terms/__init__.py): a cut whose removal moves the surface by less than CHORD_FRAC x resolution is
DROPPED at that level (a 2 mm hole falls into the texture of a low-poly level); circular cuts take side counts that
are multiples of 4 (min 4: a square hole at the coarsest kept level). Rim loops of the kept cuts are exact guide loops.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

import terms as T
from terms import (CHORD_FRAC, Candidate, Emission, Fit, Level, Region, TermFamily, register,
                   segments_for_chord, point_mesh_distance, winding_number)

HOST_FAMILIES = ("box", "cylinder", "extrusion")
HOST_TOP = 2              # cut candidates are built on the 2 best hosts (by the common loss of the host alone)
OFF_HOST_H = 2.0          # an input face is off the host when its centroid is farther than this (h) from the host
MIN_CLUSTER_FACES = 6
MIN_CLUSTER_AREA_H2 = 8.0  # a concave component must cover at least this many h^2
INLIER_H = 1.5            # Schnabel inlier distance: max(INLIER_H h, INLIER_REL x feature size)
INLIER_REL = 0.04
NRM_COS = math.cos(math.radians(30.0))   # Schnabel inlier normal deviation
INLIER_MIN = 0.75         # a component is explained by its primitive when >= this share of its area are inliers
SIGN_MIN = 0.8            # ... and >= this share of the inliers' area has normals pointing INTO the primitive
SNAP_COS = math.cos(math.radians(8.0))   # a cut axis / in-plane frame within 8 deg of a host axis snaps to it
WALL_COS = 0.35
FLOOR_COS = 0.9
OPEN_H = OFF_HOST_H + 3.0  # a wall reaching within this (h) of the host surface is OPEN there
EXT_H = 2.0               # an open end of a cut solid reaches this far (h) beyond the host surface (clean boolean)
MAX_CUTS = 64
USE_MANIFOLD = True       # False: always stitch (tests of the fallback with manifold3d installed)


# ---------------------------------------------------------------- small geometry helpers

def _frame2(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    return u, np.cross(a, u)


def _n4(r: float, tol: float) -> int:
    """Side count of a circular cut: chord error <= tol, a multiple of 4, at least 4."""
    n = segments_for_chord(r, 2 * math.pi, tol, k_min=4, k_max=256)
    return int(4 * math.ceil(n / 4))


def _circle_fit(X: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, float]:
    sw = np.sqrt(np.maximum(w, 0))[:, None]
    A = np.column_stack([2 * X, np.ones(len(X))]) * sw
    sol, *_ = np.linalg.lstsq(A, (X * X).sum(1) * sw[:, 0], rcond=None)
    c = sol[:2]
    return c, float(math.sqrt(max(sol[2] + c @ c, 1e-24)))


def _concentric_fit(X: np.ndarray, w: np.ndarray, g: np.ndarray, k: int) -> tuple[np.ndarray, list[float]]:
    """Circles with one centre and one radius per group (Kasa, linear least squares)."""
    sw = np.sqrt(np.maximum(w, 0))[:, None]
    A = np.column_stack([2 * X] + [(g == j).astype(float) for j in range(k)]) * sw
    sol, *_ = np.linalg.lstsq(A, (X * X).sum(1) * sw[:, 0], rcond=None)
    c = sol[:2]
    return c, [float(math.sqrt(max(sol[2 + j] + c @ c, 1e-24))) for j in range(k)]


def _sphere_fit(P: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, float]:
    sw = np.sqrt(np.maximum(w, 0))[:, None]
    A = np.column_stack([2 * P, np.ones(len(P))]) * sw
    sol, *_ = np.linalg.lstsq(A, (P * P).sum(1) * sw[:, 0], rcond=None)
    c = sol[:3]
    return c, float(math.sqrt(max(sol[3] + c @ c, 1e-24)))


def _wmedian(x: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(x, kind="stable")
    cw = np.cumsum(w[o])
    return float(x[o][min(len(x) - 1, int(np.searchsorted(cw, 0.5 * cw[-1])))])


def _sign_ok(n_in: np.ndarray, into: np.ndarray) -> np.ndarray:
    """THE boolean sign test: the input normal points INTO the negative primitive's solid (`into` = a direction into
    the primitive at that point). True for the inside surface of a cut; False for a boss / additive feature."""
    return np.einsum("ij,ij->i", n_in, into) > 0.0


def _line_host(Vh: np.ndarray, Fh: np.ndarray, p: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Sorted parameters t where the line p + t a crosses the host triangles (Moller-Trumbore, all triangles)."""
    v0, v1, v2 = Vh[Fh[:, 0]], Vh[Fh[:, 1]], Vh[Fh[:, 2]]
    e1, e2 = v1 - v0, v2 - v0
    pv = np.cross(a, e2)
    det = np.einsum("ij,ij->i", e1, pv)
    ok = np.abs(det) > 1e-14
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    tv = p - v0
    uu = np.einsum("ij,ij->i", tv, pv) * inv
    qv = np.cross(tv, e1)
    vv = (qv @ a) * inv
    tt = np.einsum("ij,ij->i", e2, qv) * inv
    hit = ok & (uu >= -1e-9) & (vv >= -1e-9) & (uu + vv <= 1 + 1e-9)
    ts = np.sort(tt[hit])
    if len(ts) == 0:
        return ts
    keep = np.concatenate([[True], np.diff(ts) > 1e-9])   # an edge / vertex hit is counted once
    return ts[keep]


def _host_interval(Vh, Fh, p, a, t_mid: float) -> tuple[float, float] | None:
    ts = _line_host(Vh, Fh, p, a)
    if len(ts) < 2:
        return None
    best = None
    for i in range(len(ts) - 1):
        lo, hi = ts[i], ts[i + 1]
        mid = p + 0.5 * (lo + hi) * a
        if winding_number(Vh, Fh, mid[None])[0] < 0.5:
            continue
        d = 0.0 if lo <= t_mid <= hi else min(abs(t_mid - lo), abs(t_mid - hi))
        if best is None or d < best[0]:
            best = (d, float(lo), float(hi))
    return None if best is None else (best[1], best[2])


# ---------------------------------------------------------------- hosts

def _mode_1d(x: np.ndarray, w: np.ndarray, bw: float) -> float:
    nb = int(min(4096, max(4, math.ceil((x.max() - x.min()) / bw) + 1)))
    hist, edges = np.histogram(x, bins=nb, range=(float(x.min()) - bw, float(x.max()) + bw), weights=w)
    k = int(np.argmax(hist))
    sel = (x >= edges[max(0, k - 1)]) & (x <= edges[min(nb, k + 2)])
    return float(np.average(x[sel], weights=np.maximum(w[sel], 1e-12)))


def _refine_host(ft: Fit, region: Region) -> dict[str, Any] | None:
    """Host parameters that the cuts do not pull: box extents from the dominant face plane per side (mode box),
    cylinder radius / ends from outward side samples and the dominant cap planes."""
    from terms.primitives import _mode_box
    P, N, w = region.samples()
    p = dict(ft.params)
    if ft.family == "box":
        R = np.asarray(p["R"], float)
        mb = _mode_box(P, N, w, R, region.h)
        if mb is not None:
            p["c"], p["half"] = [float(x) for x in mb[0]], [float(x) for x in mb[1]]
            if p.get("bevel", 0.0) > min(p["half"]):
                p["bevel"] = 0.0
    elif ft.family == "cylinder":
        a, c = np.asarray(p["axis"], float), np.asarray(p["c"], float)
        t = P @ a
        radial = (P - c) - np.outer((P - c) @ a, a)
        rho = np.linalg.norm(radial, axis=1)
        side_out = (np.abs(N @ a) < WALL_COS) & (np.einsum("ij,ij->i", N, radial) > 0.5 * rho)
        if w[side_out].sum() > 0 and side_out.sum() >= 8:
            r = _mode_1d(rho[side_out], w[side_out], region.h)
            p["r0"] = p["r1"] = float(r)
        for key, sgn in (("h1", 1), ("h0", -1)):
            m = (N @ a) * sgn > FLOOR_COS
            if m.sum() >= 8:
                tt = t[m]
                # the outermost dominant cap plane (an inner step / floor faces the same way but lies inside)
                ext = float(tt.max() if sgn > 0 else tt.min())
                near = np.abs(tt - ext) < max(3 * region.h, 0.02 * region.diag)
                p[key] = float(_mode_1d(tt[near], w[m][near], region.h)) if near.sum() >= 4 else p[key]
    return p


def _hosts(region: Region) -> list[tuple[str, dict[str, Any], float]]:
    if "cut_hosts" in region._cache:
        return region._cache["cut_hosts"]
    fam = T.families()
    fits = []
    for name in HOST_FAMILIES:
        f = fam.get(name)
        if f is None:
            continue
        for cand in f.propose(region):
            ft = f.fit(cand, region)
            if math.isfinite(ft.loss) and ft.params:
                fits.append(ft)
    fits.sort(key=lambda t: (t.loss, t.family))
    out, seen = [], set()
    for ft in fits:
        if ft.family in seen:
            continue
        seen.add(ft.family)
        hp = _refine_host(ft, region)
        if hp is not None:
            out.append((ft.family, hp, ft.loss))
        if len(out) >= HOST_TOP:
            break
    region._cache["cut_hosts"] = out
    return out


def _host_axes(family: str, hp: dict[str, Any]) -> list[np.ndarray]:
    if family == "box":
        R = np.asarray(hp["R"], float)
        return [R[:, i] for i in range(3)]
    if family == "cylinder":
        return [np.asarray(hp["axis"], float)]
    if family == "extrusion":
        return [np.asarray(hp[k], float) for k in ("w", "u", "v")]
    return []


def _snap(a: np.ndarray, axes: list[np.ndarray]) -> np.ndarray:
    a = a / np.linalg.norm(a)
    for b in axes:
        if abs(a @ b) > SNAP_COS:
            return b * (1.0 if a @ b > 0 else -1.0)
    return a


# ---------------------------------------------------------------- per-component primitive detection

def _axis_models(P, N, w, a, tol0, host_mesh, axes):
    """Hole / counterbore / pocket models along axis a. Returns candidate models (dicts with inlier / sign shares)."""
    W = float(w.sum())
    ca = N @ a
    wall = np.abs(ca) < WALL_COS
    if w[wall].sum() < 0.25 * W or wall.sum() < 6:
        return []
    u, v = _frame2(a)
    X = np.column_stack([P @ u, P @ v])
    n2 = np.column_stack([N @ u, N @ v])
    n2 /= np.maximum(np.linalg.norm(n2, axis=1), 1e-12)[:, None]
    t = P @ a
    out = []
    # --- circles: one radius (hole) or two concentric radii (counterbore)
    c, r = _circle_fit(X[wall], w[wall])
    secs_list = [[("circle", c, r)]]
    rho = np.linalg.norm(X - c, axis=1)
    rw = np.sort(rho[wall])
    if len(rw) > 12:
        gaps = np.diff(rw)
        k = int(np.argmax(gaps))
        if gaps[k] > max(3 * tol0, 0.1 * rw[-1]):
            g = (rho[wall] > 0.5 * (rw[k] + rw[k + 1])).astype(int)
            if min(w[wall][g == 0].sum(), w[wall][g == 1].sum()) > 0.1 * w[wall].sum():
                cc, rr = _concentric_fit(X[wall], w[wall], g, 2)
                secs_list.append([("circle", cc, rr[0]), ("circle", cc, rr[1])])
    # --- rectangle: in-plane frame from the 4-fold symmetric normal angle
    ang = np.arctan2(n2[wall, 1], n2[wall, 0])
    z4 = (w[wall] * np.exp(4j * ang)).sum()
    if abs(z4) > 0.5 * w[wall].sum():
        phi = float(np.angle(z4)) / 4
        e1 = np.array([math.cos(phi), math.sin(phi)])
        e1_3 = _snap(e1[0] * u + e1[1] * v, [b for b in axes if abs(b @ a) < 0.1])
        e1 = np.array([e1_3 @ u, e1_3 @ v])
        e1 /= np.linalg.norm(e1)
        e2 = np.array([-e1[1], e1[0]])
        xs, ys = X @ e1, X @ e2
        sides = []
        for e, coord in ((e1, xs), (e2, ys)):
            m = wall & (np.abs(n2 @ e) > NRM_COS)
            if m.sum() < 4:
                break
            mid = 0.5 * (float(coord[m].min()) + float(coord[m].max()))
            hi, lo = m & (coord > mid), m & (coord <= mid)
            if hi.sum() < 2 or lo.sum() < 2:
                break
            sides.append((_wmedian(coord[lo], w[lo]), _wmedian(coord[hi], w[hi])))
        if len(sides) == 2 and all(b - a_ > 2 * tol0 for a_, b in sides):
            cx, cy = 0.5 * sum(sides[0]), 0.5 * sum(sides[1])
            hx, hy = 0.5 * (sides[0][1] - sides[0][0]), 0.5 * (sides[1][1] - sides[1][0])
            secs_list.append([("rect", cx * e1 + cy * e2, (e1, hx, hy))])
    ext = float(np.linalg.norm(P.max(0) - P.min(0)))
    for secs in secs_list:
        if any(s[0] == "circle" and s[2] > ext for s in secs):
            continue                      # a circle larger than the component itself: a flat strip, not a hole
        m = _score_axis(X, n2, t, ca, w, wall, secs, tol0)
        if m is not None:
            m.update(a=a, u=u, v=v)
            out.append(m)
    return out


def _sec_dist(X, n2, sec):
    """Distance of 2-D points to a section's outline, the outline's inward normal at the nearest point, and the
    outline's normal agreement |n2 . normal|."""
    kind, c, g = sec
    if kind == "circle":
        d = X - c
        rho = np.maximum(np.linalg.norm(d, axis=1), 1e-12)
        inward = -d / rho[:, None]
        return np.abs(rho - g), inward, np.abs(np.einsum("ij,ij->i", n2, inward))
    e1, hx, hy = g
    e2 = np.array([-e1[1], e1[0]])
    x, y = (X - c) @ e1, (X - c) @ e2
    dx, dy = hx - np.abs(x), hy - np.abs(y)
    on_x = np.abs(dx) <= np.abs(dy)
    dist = np.where(on_x, np.abs(dx), np.abs(dy))
    inward = np.where(on_x[:, None], -np.sign(x)[:, None] * e1, -np.sign(y)[:, None] * e2)
    return dist, inward, np.abs(np.einsum("ij,ij->i", n2, inward))


def _sec_inside(X, sec, tol):
    kind, c, g = sec
    if kind == "circle":
        return np.linalg.norm(X - c, axis=1) < g + tol
    e1, hx, hy = g
    e2 = np.array([-e1[1], e1[0]])
    return (np.abs((X - c) @ e1) < hx + tol) & (np.abs((X - c) @ e2) < hy + tol)


def _sec_size(sec) -> float:
    return float(sec[2]) if sec[0] == "circle" else float(min(sec[2][1], sec[2][2]))


def _score_axis(X, n2, t, ca, w, wall, secs, tol0):
    W = float(w.sum())
    size = min(_sec_size(s) for s in secs)
    if size <= tol0:
        return None
    tol = max(tol0, INLIER_REL * size)
    best_d = np.full(len(X), np.inf)
    inward = np.zeros_like(X)
    agree = np.zeros(len(X))
    sec_of = np.full(len(X), -1)
    for k, s in enumerate(secs):
        d, inn, ag = _sec_dist(X, n2, s)
        b = d < best_d
        best_d[b], inward[b], agree[b], sec_of[b] = d[b], inn[b], ag[b], k
    wall_inl = wall & (best_d < tol) & (agree > NRM_COS)
    if w[wall_inl].sum() <= 0:
        return None
    sign = float(w[wall_inl & _sign_ok(n2, inward)].sum() / w[wall_inl].sum())
    # floors: faces facing along +-a at a common level, inside the footprint
    floors = []
    fl = np.abs(ca) > FLOOR_COS
    floor_inl = np.zeros(len(X), bool)
    if fl.any():
        foot = np.zeros(len(X), bool)
        for s in secs:
            foot |= _sec_inside(X, s, tol)
        cand = fl & foot
        if cand.any():
            ts = t[cand]
            o = np.argsort(ts, kind="stable")
            grp = np.concatenate([[0], np.cumsum(np.diff(ts[o]) > 3 * tol)])
            idx = np.nonzero(cand)[0][o]
            for gi in range(int(grp.max()) + 1):
                sel = idx[grp == gi]
                if w[sel].sum() < 0.02 * W:
                    continue
                s_ = 1.0 if (w[sel] * np.sign(ca[sel])).sum() > 0 else -1.0
                tf = _wmedian(t[sel], w[sel])
                ok = sel[(np.sign(ca[sel]) == s_) & (np.abs(t[sel] - tf) < tol)]
                floor_inl[ok] = True
                floors.append({"t": tf, "s": s_, "w": float(w[ok].sum()),
                               "rho_mid": float(np.median(np.linalg.norm(X[ok] - secs[0][1], axis=1)))
                               if secs[0][0] == "circle" else 0.0})
    inl = float((w[wall_inl].sum() + w[floor_inl].sum()) / W)
    ranges = []
    for k in range(len(secs)):
        m = wall_inl & (sec_of == k)
        if m.sum() < 3:
            return None
        ranges.append((float(np.quantile(t[m], 0.01)), float(np.quantile(t[m], 0.99))))
    npar = sum(3 if s[0] == "circle" else 5 for s in secs)
    return {"secs": secs, "inlier": inl, "sign": sign, "floors": floors, "ranges": ranges, "tol": tol, "npar": npar,
            "kind": "axis"}


def _sphere_model(P, N, w, tol0):
    if len(P) < 10:
        return None
    c, r = _sphere_fit(P, w)
    if r > float(np.linalg.norm(P.max(0) - P.min(0))):
        return None                       # flatter than its own extent: a plane, not a dimple
    d = P - c
    rho = np.maximum(np.linalg.norm(d, axis=1), 1e-12)
    inward = -d / rho[:, None]
    tol = max(tol0, INLIER_REL * r)
    geo = (np.abs(rho - r) < tol) & (np.abs(np.einsum("ij,ij->i", N, inward)) > NRM_COS)
    if w[geo].sum() <= 0:
        return None
    return {"kind": "sphere", "c": c, "r": r, "inlier": float(w[geo].sum() / w.sum()),
            "sign": float(w[geo & _sign_ok(N, inward)].sum() / w[geo].sum()), "npar": 4, "tol": tol}


def _plane_model(P, N, w, tol0, axes, host_c):
    W = float(w.sum())
    idx = np.linspace(0, len(N) - 1, min(256, len(N))).astype(int)
    D = N[idx]
    cosc = math.cos(math.radians(15.0))
    planes = []
    rest = np.ones(len(N), bool)
    for _ in range(2):
        if w[rest].sum() < 0.15 * W:
            break
        score = ((N[rest] @ D.T) > cosc).T @ w[rest]
        d1 = D[int(np.argmax(score))]
        g = rest & (N @ d1 > cosc)
        if g.sum() < 3:
            break
        n = (w[g, None] * N[g]).sum(0)
        n /= np.linalg.norm(n)
        if any(abs(n @ b) > SNAP_COS for b in axes):
            return None            # an axis-aligned plane off the host is a step / floor, not a chamfer
        off = _wmedian(P[g] @ n, w[g])
        geo = g & (np.abs(P @ n - off) < tol0)
        planes.append({"n": n, "d": off, "m": (w[geo, None] * P[geo]).sum(0) / max(w[geo].sum(), 1e-30),
                       "w": float(w[geo].sum())})
        rest &= ~g
    if not planes:
        return None
    inl = sum(p["w"] for p in planes) / W
    if len(planes) == 2:
        p1, p2 = planes
        # the sign of a wedge: a CONCAVE dihedral (each plane's normal points toward the other: into the groove)
        into = np.array([p2["m"] - p1["m"], p1["m"] - p2["m"]])
        sign = float(_sign_ok(np.array([p1["n"], p2["n"]]), into).mean())
    else:
        p1 = planes[0]
        # one plane (a chamfer): the removed corner lies on the normal side, away from the host's centre
        sign = float(_sign_ok(p1["n"][None], (p1["m"] - host_c)[None])[0])
    return {"kind": "wedge", "planes": planes, "inlier": float(inl), "sign": sign, "npar": 3 * len(planes),
            "tol": tol0}


# ---------------------------------------------------------------- cut construction from a model

def _cut_from_axis(m, host_mesh, h, diag) -> dict[str, Any] | None:
    Vh, Fh = host_mesh
    a, u, v = m["a"], m["u"], m["v"]
    secs = m["secs"]
    c2 = secs[0][1]
    p0 = c2[0] * u + c2[1] * v
    t_mid = float(np.mean([0.5 * (lo + hi) for lo, hi in m["ranges"]]))
    iv = _host_interval(Vh, Fh, p0 + 0.0 * a, a, t_mid)
    if iv is None:
        return None
    ta, tb = iv
    ext = EXT_H * h + 0.005 * diag
    near = OPEN_H * h + m["tol"]
    order = sorted(range(len(secs)), key=lambda k: -_sec_size(secs[k]))   # biggest section first
    spans = [None] * len(secs)
    for k in order:
        lo, hi = m["ranges"][k]
        top_open, bot_open = hi >= tb - near, lo <= ta + near
        fl_hi = [f for f in m["floors"] if f["s"] < 0 and abs(f["t"] - hi) < 3 * near]   # faces down: closes the top
        fl_lo = [f for f in m["floors"] if f["s"] > 0 and abs(f["t"] - lo) < 3 * near]   # faces up: closes the bottom
        if fl_hi:
            top_open = False
        if fl_lo:
            bot_open = False
        t_hi = tb + ext if top_open else (max(fl_hi, key=lambda f: f["w"])["t"] if fl_hi else hi)
        t_lo = ta - ext if bot_open else (max(fl_lo, key=lambda f: f["w"])["t"] if fl_lo else lo)
        # a smaller section ending inside a bigger one (counterbore) continues through it to the bigger one's end
        for j in order:
            if spans[j] is None or j == k:
                continue
            jl, jh = spans[j]
            if not top_open and not fl_hi and jl - near <= t_hi <= jh + near:
                t_hi, top_open = jh, spans[j][1] > tb
            if not bot_open and not fl_lo and jl - near <= t_lo <= jh + near:
                t_lo, bot_open = jl, spans[j][0] < ta
        if t_hi - t_lo <= 2 * h:
            return None
        if not (top_open or bot_open or any(spans)):
            return None              # an internal void is not a visible cut
        spans[k] = (float(t_lo), float(t_hi))
    any_open = [s[1] > tb or s[0] < ta for s in spans]
    if not any(any_open):
        return None
    out_secs = []
    for k in order:
        kind, c, g = secs[k]
        sec = {"shape": kind, "t0": spans[k][0], "t1": spans[k][1]}
        if kind == "circle":
            sec["r"] = float(g)
        else:
            e1, hx, hy = g
            e1_3 = e1[0] * u + e1[1] * v
            sec.update(e1=[float(x) for x in e1_3], hx=float(hx), hy=float(hy),
                       c_off=[float(x) for x in ((c - c2) @ np.column_stack([e1, [-e1[1], e1[0]]]))])
        out_secs.append(sec)
    through = spans[order[0]][1] > tb and min(s[0] for s in spans) < ta
    if secs[0][0] == "rect":
        kind = "pocket"
    elif len(secs) == 2:
        kind = "counterbore"
    else:
        kind = "hole"
    return {"kind": kind, "p0": [float(x) for x in p0], "axis": [float(x) for x in a], "sections": out_secs,
            "host_t": [float(ta), float(tb)], "through": bool(through),
            "inlier": round(m["inlier"], 4), "sign": round(m["sign"], 4)}


def _cut_from_sphere(m, host_mesh, axes, Pm, h) -> dict[str, Any] | None:
    Vh, Fh = host_mesh
    c, r = m["c"], m["r"]
    dvec = c - Pm
    if np.linalg.norm(dvec) < 1e-12:
        return None
    a = max(axes, key=lambda b: abs(b @ dvec))
    a = a * (1.0 if a @ dvec > 0 else -1.0)            # a points out of the host, from the dimple to its centre
    iv = _host_interval(Vh, Fh, c, a, float((Pm - c) @ a))
    if iv is None:
        return None
    ts = iv[1]                                          # host surface on the line, the side facing the centre
    depth = r + ts                                      # ts <= 0: the centre lies -ts above the surface
    if depth <= 0 or depth > 2 * r:
        return None
    return {"kind": "dimple", "c": [float(x) for x in c], "r": float(r), "axis": [float(x) for x in a],
            "t_surface": float(ts), "depth": float(depth), "through": False,
            "inlier": round(m["inlier"], 4), "sign": round(m["sign"], 4)}


def _cut_from_planes(m, host_mesh, axes, host_c) -> dict[str, Any] | None:
    Vh, _ = host_mesh
    pl = m["planes"]
    if len(pl) == 2:
        ax = np.cross(pl[0]["n"], pl[1]["n"])
        if np.linalg.norm(ax) < 1e-6:
            return None
        ax = _snap(ax, axes)
    else:
        ax = min(axes, key=lambda b: abs(b @ pl[0]["n"]))
    removed = np.ones(len(Vh), bool)
    for p in pl:
        removed &= Vh @ p["n"] > p["d"]
    depth = 0.0
    if len(pl) == 1:
        depth = float(max(0.0, (Vh @ pl[0]["n"] - pl[0]["d"]).max()))
    else:
        # V-groove depth: the apex line below the host surface along the opening direction (n1 + n2)
        o = pl[0]["n"] + pl[1]["n"]
        o /= max(np.linalg.norm(o), 1e-12)
        A = np.array([pl[0]["n"], pl[1]["n"], ax])
        apex = np.linalg.solve(A, [pl[0]["d"], pl[1]["d"], float(host_c @ ax)])
        depth = float(max(0.0, (Vh @ o).max() - apex @ o))
    if depth <= 0:
        return None
    return {"kind": "wedge", "planes": [{"n": [float(x) for x in p["n"]], "d": float(p["d"])} for p in pl],
            "axis": [float(x) for x in ax], "depth": depth, "through": False,
            "inlier": round(m["inlier"], 4), "sign": round(m["sign"], 4)}


def _smoothed_face_normals(V, F, area, fn):
    """1-ring filtered face normals (the area-weighted vertex normals of the face's corners, averaged): the inlier
    normal test of the primitive scoring runs on these, so noise of the vertex positions does not reject a feature."""
    vn = np.zeros((len(V), 3))
    for k in range(3):
        np.add.at(vn, F[:, k], fn * area[:, None])
    s = vn[F[:, 0]] + vn[F[:, 1]] + vn[F[:, 2]]
    nrm = np.linalg.norm(s, axis=1)
    return np.where(nrm[:, None] > 1e-30, s / np.maximum(nrm, 1e-30)[:, None], fn)


def detect_cuts(region: Region, host_family: str, hp: dict[str, Any]) -> list[dict[str, Any]]:
    """Cuts of the region relative to the host: concave components -> primitive (Schnabel scoring) -> sign test."""
    fam = T.families()[host_family]
    em = fam.emit(hp, T.fit_level(region))
    Vh, Fh = np.asarray(em.V, float), np.asarray(em.F, np.int64)
    if len(Fh) == 0:
        return []
    h = region.h
    area, fn = region.face_area_normal()
    cen = region.V[region.F].mean(1)
    me = max(2.0 * h, region.diag / T.LOSS_EDGE_DIV)
    d = point_mesh_distance(cen, Vh, Fh, me, k=T.LOSS_K)
    off = d > OFF_HOST_H * h
    if off.sum() < MIN_CLUSTER_FACES:
        return []
    from terms.sweeps import _face_components
    lab = _face_components(region.F, off)
    fn = _smoothed_face_normals(region.V, region.F, area, fn)
    wv = area * (1.0 if region.vis is None else np.asarray(region.vis, float))
    axes = _host_axes(host_family, hp)
    host_c = Vh.mean(0) if host_family != "box" else np.asarray(hp["c"], float)
    cuts = []
    ncomp = int(lab.max()) + 1 if (lab >= 0).any() else 0
    comp_area = np.bincount(lab[off], weights=area[off], minlength=ncomp)
    for ci in np.argsort(-comp_area, kind="stable"):
        if len(cuts) >= MAX_CUTS:
            break
        sel = lab == ci
        if sel.sum() < MIN_CLUSTER_FACES or comp_area[ci] < MIN_CLUSTER_AREA_H2 * h * h:
            continue
        P, N, w = cen[sel], fn[sel], wv[sel]
        if w.sum() <= 0:
            continue
        tol0 = INLIER_H * h
        models = []
        # candidate axes: the host's axes and the component's own (smallest eigenvector of the normal scatter)
        cand_axes = list(axes)
        M = (w[:, None] * N).T @ N
        _, vec = np.linalg.eigh(M)
        cand_axes.append(_snap(vec[:, 0], axes))
        seen = []
        for a in cand_axes:
            a = a / np.linalg.norm(a)
            if any(abs(a @ s) > 0.999 for s in seen):
                continue
            seen.append(a)
            models += _axis_models(P, N, w, a, tol0, (Vh, Fh), axes)
        sm = _sphere_model(P, N, w, tol0)
        if sm is not None:
            models.append(sm)
        pm = _plane_model(P, N, w, tol0, axes, host_c)
        if pm is not None:
            models.append(pm)
        models = [m for m in models if m["inlier"] >= INLIER_MIN]
        if not models:
            continue
        best = max(models, key=lambda m: (round(m["inlier"], 2), -m["npar"]))
        if best["sign"] < SIGN_MIN:
            continue
        if best["kind"] == "axis":
            cut = _cut_from_axis(best, (Vh, Fh), h, region.diag)
        elif best["kind"] == "sphere":
            cut = _cut_from_sphere(best, (Vh, Fh), axes, (w[:, None] * P).sum(0) / w.sum(), h)
        else:
            cut = _cut_from_planes(best, (Vh, Fh), axes, host_c)
        if cut is not None:
            cuts.append(cut)
    return cuts


# ---------------------------------------------------------------- cut solids per level

def cut_feature_size(cut: dict[str, Any]) -> float:
    """How far the surface moves when the cut is removed (the level rule compares this with CHORD_FRAC x res)."""
    if cut["kind"] in ("hole", "counterbore"):
        return max(s["r"] for s in cut["sections"])
    if cut["kind"] == "pocket":
        s = cut["sections"][0]
        depth = s["t1"] - s["t0"]
        return min(s["hx"], s["hy"], depth)
    if cut["kind"] == "dimple":
        return float(cut["depth"])
    return float(cut["depth"])


def _kept_cuts(cuts, level: Level) -> tuple[list[dict[str, Any]], list[str]]:
    tol = CHORD_FRAC * level.resolution
    kept, dropped = [], []
    for k, c in enumerate(cuts):
        if cut_feature_size(c) < tol:
            dropped.append(f"cut {k} ({c['kind']}, size {cut_feature_size(c):.4g}) < level tolerance {tol:.4g}: "
                           f"dropped (low-poly: falls into the texture)")
            continue
        if c["kind"] == "counterbore":
            s = sorted(c["sections"], key=lambda x: -x["r"])
            if s[0]["r"] - s[1]["r"] < tol:
                # the step falls away: keep the plain hole that moves the least wall (the bore's own depth against
                # the rest of the small hole's depth)
                ta, tb = c["host_t"]
                bore = min(s[0]["t1"], tb) - max(s[0]["t0"], ta)
                rest = min(s[1]["t1"], tb) - max(s[1]["t0"], ta) - bore
                keep = s[1] if bore <= rest else {**s[0], "t0": min(x["t0"] for x in s), "t1": max(x["t1"] for x in s)}
                dropped.append(f"cut {k} counterbore step {s[0]['r'] - s[1]['r']:.4g} < {tol:.4g}: plain hole "
                               f"d {2 * keep['r']:.4g}")
                c = {**c, "kind": "hole", "sections": [keep]}
            elif s[1]["r"] < tol:
                c = {**c, "sections": [s[0]]}
        kept.append(c)
    return kept, dropped


def _cyl_solid(p0, a, r, t0, t1, n):
    u, v = _frame2(a)
    ph = np.arange(n) * 2 * math.pi / n + math.pi / n   # a square (n = 4) sits with its sides along u / v
    ring = np.outer(np.cos(ph), u) + np.outer(np.sin(ph), v)
    rr = r                                              # vertices on the circle (the chord rule of every term)
    V = np.vstack([p0 + t0 * a + rr * ring, p0 + t1 * a + rr * ring, p0 + t0 * a, p0 + t1 * a])
    F = []
    for i in range(n):
        j = (i + 1) % n
        F += [[i, n + j, j], [i, n + i, n + j], [2 * n, i, j], [2 * n + 1, n + j, n + i]]
    return V, np.asarray(F, np.int64)


def _box_solid(p0, a, e1, hx, hy, t0, t1):
    e2 = np.cross(a, e1)
    V = []
    for t in (t0, t1):
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            V.append(p0 + t * a + sx * hx * e1 + sy * hy * e2)
    V = np.asarray(V)
    F = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                  [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]], np.int64)
    return V, F


def _sphere_solid(c, r, n):
    em = T.ExampleSphere().emit({"c": list(c), "r": r}, Level("s", None, 1.0))
    m = max(2, n // 2)
    th = np.linspace(0, math.pi, m + 1)[1:-1]
    ph = np.arange(n) * 2 * math.pi / n
    ring = np.array([[math.sin(t) * math.cos(p), math.sin(t) * math.sin(p), math.cos(t)] for t in th for p in ph])
    V = np.vstack([[0, 0, 1], ring, [0, 0, -1]]) * r + np.asarray(c)
    F = []
    for i in range(n):
        F.append([0, 1 + i, 1 + (i + 1) % n])
    for k in range(len(th) - 1):
        for i in range(n):
            p0, p1 = 1 + k * n + i, 1 + k * n + (i + 1) % n
            F += [[p0, p0 + n, p1], [p1, p0 + n, p1 + n]]
    last = 1 + (len(th) - 1) * n
    for i in range(n):
        F.append([last + i, len(V) - 1, last + (i + 1) % n])
    del em
    return V, np.asarray(F, np.int64)


def _wedge_solid(planes, lo, hi):
    from scipy.optimize import linprog
    from scipy.spatial import ConvexHull, HalfspaceIntersection
    hs = [np.concatenate([-np.asarray(p["n"]), [p["d"]]]) for p in planes]      # -n.x + d <= 0  <=>  n.x >= d
    for i in range(3):
        e = np.zeros(3)
        e[i] = 1
        hs.append(np.concatenate([e, [-hi[i]]]))
        hs.append(np.concatenate([-e, [lo[i]]]))
    H = np.asarray(hs)
    A, b = H[:, :3], -H[:, 3]
    nrm = np.linalg.norm(A, axis=1)
    res = linprog(np.r_[np.zeros(3), -1.0], A_ub=np.column_stack([A, nrm]), b_ub=b,
                  bounds=[(None, None)] * 3 + [(0, None)], method="highs")
    if not res.success or res.x[3] <= 1e-9:
        return None
    pts = HalfspaceIntersection(H, res.x[:3]).intersections
    hull = ConvexHull(pts)
    F = hull.simplices.astype(np.int64)
    cen = pts.mean(0)
    nn = np.cross(pts[F[:, 1]] - pts[F[:, 0]], pts[F[:, 2]] - pts[F[:, 0]])
    flip = np.einsum("ij,ij->i", nn, pts[F].mean(1) - cen) < 0
    F[flip] = F[flip][:, [0, 2, 1]]
    return pts, F


def _outward(V, F):
    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return (V, F[:, [0, 2, 1]]) if float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) < 0 else (V, F)


def cut_solid(cut, level: Level, host_lo, host_hi):
    """Closed, outward-wound solids of the cut at the level (one per section)."""
    return [_outward(V, F) for V, F in _cut_solid(cut, level, host_lo, host_hi)]


def _cut_solid(cut, level: Level, host_lo, host_hi):
    tol = CHORD_FRAC * level.resolution
    if cut["kind"] in ("hole", "counterbore", "pocket"):
        a, p0 = np.asarray(cut["axis"], float), np.asarray(cut["p0"], float)
        parts = []
        for s in cut["sections"]:
            if s["shape"] == "circle":
                parts.append(_cyl_solid(p0, a, s["r"], s["t0"], s["t1"], _n4(s["r"], tol)))
            else:
                e1 = np.asarray(s["e1"], float)
                e2 = np.cross(a, e1)
                pc = p0 + s["c_off"][0] * e1 + s["c_off"][1] * e2
                parts.append(_box_solid(pc, a, e1, s["hx"], s["hy"], s["t0"], s["t1"]))
        return parts
    if cut["kind"] == "dimple":
        return [_sphere_solid(cut["c"], cut["r"], _n4(cut["r"], tol))]
    pad = 0.05 * float(np.linalg.norm(host_hi - host_lo))
    s = _wedge_solid(cut["planes"], host_lo - pad, host_hi + pad)
    return [] if s is None else [s]


def _m3d_difference(Vh, Fh, solids):
    try:
        import manifold3d as m3d
    except ImportError:
        return None
    try:
        def mk(V, F):
            m = m3d.Manifold(m3d.Mesh(vert_properties=np.asarray(V, np.float32), tri_verts=np.asarray(F, np.uint32)))
            if m.status() != m3d.Error.NoError or m.is_empty():
                raise ValueError("not a manifold solid")
            return m
        acc = mk(Vh, Fh)
        for V, F in solids:
            acc = acc - mk(V, F)
        mm = acc.to_mesh()
        V = np.asarray(mm.vert_properties, float)[:, :3]
        F = np.asarray(mm.tri_verts, np.int64)
        return (V, F) if len(F) else None
    except Exception:
        return None


# ---------------------------------------------------------------- the stitch fallback (no manifold3d)

def _orient_consistent(V: np.ndarray, F: np.ndarray) -> np.ndarray | None:
    """Consistent winding over edge-adjacent faces (BFS), then outward by the signed volume. None: not 2-manifold."""
    F = np.asarray(F, np.int64).copy()
    E = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    fid = np.tile(np.arange(len(F)), 3)
    key = np.sort(E, axis=1)
    o = np.lexsort((key[:, 1], key[:, 0]))
    ks = key[o]
    same = np.all(ks[1:] == ks[:-1], axis=1)
    adj: dict[int, list[int]] = {}
    i = 0
    n = len(ks)
    while i < n:
        j = i + 1
        while j < n and same[j - 1]:
            j += 1
        if j - i != 2:
            return None
        f1, f2 = int(fid[o[i]]), int(fid[o[i + 1]])
        adj.setdefault(f1, []).append(f2)
        adj.setdefault(f2, []).append(f1)
        i = j
    seen = np.zeros(len(F), bool)

    def directed(f):
        return {(int(F[f, k]), int(F[f, (k + 1) % 3])) for k in range(3)}
    for s in range(len(F)):
        if seen[s]:
            continue
        seen[s] = True
        stack = [s]
        while stack:
            f = stack.pop()
            df = directed(f)
            for g in adj.get(f, []):
                if seen[g]:
                    continue
                if directed(g) & df:          # same direction on the shared edge: flip g
                    F[g] = F[g][[0, 2, 1]]
                seen[g] = True
                stack.append(g)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    if float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) < 0:
        F = F[:, [0, 2, 1]]
    return F


def _seg_cross(p, q, a, b) -> bool:
    def orient(x, y, z):
        return (y[0] - x[0]) * (z[1] - x[1]) - (y[1] - x[1]) * (z[0] - x[0])
    d1, d2, d3, d4 = orient(a, b, p), orient(a, b, q), orient(p, q, a), orient(p, q, b)
    return (d1 * d2 < 0) and (d3 * d4 < 0)


def triangulate_with_holes(outer: np.ndarray, holes: list[np.ndarray]) -> np.ndarray:
    """Triangles of a polygon with holes (indices into vstack([outer] + holes)): holes are bridged into the outer
    polygon (keyhole: Eberly, "Triangulation by ear clipping", 2002), then ear clipping of the weakly simple polygon
    (a point that coincides with an ear's corner does not block the ear)."""
    from terms.sweeps import _signed_area
    pts = np.vstack([outer] + list(holes)) if holes else np.asarray(outer, float)
    n0 = len(outer)
    poly = list(range(n0))
    if _signed_area(outer) < 0:
        poly.reverse()
    hole_idx = []
    off = n0
    for hl in holes:
        idx = list(range(off, off + len(hl)))
        if _signed_area(hl) > 0:
            idx.reverse()           # holes clockwise
        hole_idx.append(idx)
        off += len(hl)
    hole_idx.sort(key=lambda ix: -pts[ix, 0].max())
    for k, hidx in enumerate(hole_idx):
        mi = max(range(len(hidx)), key=lambda i: (pts[hidx[i], 0], -pts[hidx[i], 1]))
        M = pts[hidx[mi]]
        edges = [(poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly))]
        for other in hole_idx[k:]:
            edges += [(other[i], other[(i + 1) % len(other)]) for i in range(len(other))]
        order = sorted(range(len(poly)), key=lambda i: (float(np.linalg.norm(pts[poly[i]] - M)), i))
        qi = None
        for i in order:
            Q = pts[poly[i]]
            if not _in_cone(pts[poly[i - 1]], Q, pts[poly[(i + 1) % len(poly)]], M - Q):
                continue            # this occurrence of Q does not see M from inside (weakly simple polygon)
            if any(_seg_cross(M, Q, pts[e0], pts[e1]) for e0, e1 in edges
                   if not (np.allclose(pts[e0], Q) or np.allclose(pts[e1], Q) or np.allclose(pts[e0], M)
                           or np.allclose(pts[e1], M))):
                continue
            qi = i
            break
        if qi is None:
            raise ValueError("no bridge for a hole")
        rot = hidx[mi:] + hidx[:mi]
        poly = poly[:qi + 1] + rot + [rot[0], poly[qi]] + poly[qi + 1:]
    return _ear_clip_weak(pts, poly)


def _in_cone(p, q, n, d) -> bool:
    """Direction d from vertex q lies strictly inside the polygon's interior angle at q (CCW: interior on the left)."""
    cr = lambda x, y: x[0] * y[1] - x[1] * y[0]  # noqa: E731
    a, b = p - q, n - q
    if cr(b, a) > 0:                 # convex corner
        return cr(b, d) > 0 and cr(d, a) > 0
    return not (cr(a, d) >= 0 and cr(d, b) >= 0)


def _ear_clip_weak(pts: np.ndarray, poly: list[int]) -> np.ndarray:
    idx = list(poly)
    tris = []
    guard = 0
    P = pts
    while len(idx) > 3 and guard < 4 * len(poly) ** 2:
        guard += 1
        m = len(idx)
        cut = False
        Q = P[idx]
        for k in range(m):
            i0, i1, i2 = idx[(k - 1) % m], idx[k], idx[(k + 1) % m]
            a, b, c = P[i0], P[i1], P[i2]
            cr = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if cr <= 1e-15:
                continue
            d1 = (b[0] - a[0]) * (Q[:, 1] - a[1]) - (b[1] - a[1]) * (Q[:, 0] - a[0])
            d2 = (c[0] - b[0]) * (Q[:, 1] - b[1]) - (c[1] - b[1]) * (Q[:, 0] - b[0])
            d3 = (a[0] - c[0]) * (Q[:, 1] - c[1]) - (a[1] - c[1]) * (Q[:, 0] - c[0])
            eps = 1e-12 * max(1.0, float(np.abs(Q).max()))
            # blocked by a vertex strictly inside the ear or ON its new diagonal c-a (a vertex on the polygon's own
            # edges a-b / b-c, e.g. a collinear bridge, does not block it)
            inside = (d1 > eps) & (d2 > eps) & (d3 > eps)
            ca = c - a
            tpar = ((Q - a) @ ca) / max(float(ca @ ca), 1e-300)
            on_diag = (np.abs(d3) <= eps) & (tpar > 1e-9) & (tpar < 1 - 1e-9)
            corner = (np.all(np.abs(Q - a) < 1e-12, axis=1) | np.all(np.abs(Q - b) < 1e-12, axis=1)
                      | np.all(np.abs(Q - c) < 1e-12, axis=1))
            if np.any((inside | on_diag) & ~corner):
                continue
            tris.append([i0, i1, i2])
            idx.pop(k)
            cut = True
            break
        if not cut:
            raise ValueError("ear clipping stalled")
    if len(idx) == 3:
        tris.append(idx)
    return np.asarray(tris, np.int64).reshape(-1, 3)


def _prism_of(host_family, hp, level, axis):
    """Host as a prism along `axis`: (outline CCW (k, 2), u, v, d, z0, z1) or None."""
    from terms.sweeps import _signed_area, sample_profile
    tol = CHORD_FRAC * level.resolution
    if host_family == "box":
        R, c, half = (np.asarray(hp[k], float) for k in ("R", "c", "half"))
        k = int(np.argmax(np.abs(R.T @ axis)))
        if abs(R[:, k] @ axis) < 0.999:
            return None
        i, j = [x for x in range(3) if x != k]
        u, v, d = R[:, i], R[:, j], np.cross(R[:, i], R[:, j])
        cx, cy, cz = c @ u, c @ v, c @ d
        hx, hy, hz = half[i], half[j], half[k]
        O = np.array([[cx - hx, cy - hy], [cx + hx, cy - hy], [cx + hx, cy + hy], [cx - hx, cy + hy]])
        return O, u, v, d, cz - hz, cz + hz
    if host_family == "cylinder":
        a = np.asarray(hp["axis"], float)
        if abs(a @ axis) < 0.999 or abs(hp["r0"] - hp["r1"]) > 1e-9:
            return None
        u = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
        u /= np.linalg.norm(u)
        v = np.cross(a, u)
        c = np.asarray(hp["c"], float)
        r = float(hp["r0"])
        n = segments_for_chord(r, 2 * math.pi, tol, k_min=6)
        ph = np.arange(n) * 2 * math.pi / n
        O = np.column_stack([c @ u + r * np.cos(ph), c @ v + r * np.sin(ph)])
        return O, u, v, a, float(hp["h0"]) + c @ a, float(hp["h1"]) + c @ a
    if host_family == "extrusion":
        u, v, d = (np.asarray(hp[k], float) for k in ("u", "v", "w"))
        if abs(d @ axis) < 0.999:
            return None
        O = sample_profile(hp["profile"], tol, closed=True)
        if _signed_area(O) < 0:
            O = O[::-1]
        return np.asarray(O, float), u, v, d, float(hp["z0"]), float(hp["z1"])
    return None


def _point_in_poly(X, poly):
    from terms.sweeps import _point_in_poly as pip
    return pip(np.atleast_2d(X), poly)


def _stitch(host_family, hp, cuts, level) -> tuple[np.ndarray, np.ndarray] | None:
    """Closed host-with-cuts mesh WITHOUT a boolean library: the cut walls are built ring by ring and their rim loops
    are stitched into the host's planar cap(s) as holes of the cap polygon. None: not a supported configuration."""
    if not cuts:
        return None
    if all(c["kind"] == "wedge" for c in cuts):
        return _stitch_wedges(host_family, hp, cuts, level)
    if any(c["kind"] == "wedge" for c in cuts):
        return None
    tol = CHORD_FRAC * level.resolution
    axis = np.asarray(cuts[0]["axis"], float)
    pr = _prism_of(host_family, hp, level, axis)
    if pr is None:
        return None
    O, u, v, d, z0, z1 = pr
    V: list[np.ndarray] = []
    F: list[list[int]] = []

    def add(P3):
        base = sum(len(x) for x in V)
        V.append(np.atleast_2d(P3))
        return list(range(base, base + len(np.atleast_2d(P3))))
    to3 = lambda X, z: X[:, :1] * u + X[:, 1:2] * v + z * d  # noqa: E731
    top_holes, bot_holes = [], []          # (2-D loop, vertex ids)
    foot = []                              # (2-D centre, radius) of every cut's footprint
    eps = 1e-9 * max(1.0, float(np.abs(O).max()))
    for c in cuts:
        a = np.asarray(c["axis"], float)
        if abs(a @ d) < 0.999:
            return None
        sg = 1.0 if a @ d > 0 else -1.0
        if c["kind"] == "dimple":
            cc = np.asarray(c["c"], float)
            c2 = np.array([cc @ u, cc @ v])
            zc = cc @ d
            r = float(c["r"])
            n = _n4(r, tol)
            # the dimple opens on the cap its axis points to
            zs = z1 if sg > 0 else z0
            dz = (zs - zc) * sg            # <= 0: the centre lies -dz above the surface... (sg: outward)
            if not (-r < dz < r):
                return None
            arim = math.acos(max(-1.0, min(1.0, -dz / r)))        # polar angle (from the inward pole) of the rim
            m = max(1, segments_for_chord(r, arim, tol, k_min=1, k_max=64))
            ph = np.arange(n) * 2 * math.pi / n
            rings = []
            for kk in range(m):
                al = arim * (1 - kk / m)
                rr = r * math.sin(al)
                zz = zc - sg * r * math.cos(al)
                rings.append((zz, c2 + rr * np.column_stack([np.cos(ph), np.sin(ph)])))
            rings[0] = (zs, rings[0][1])
            ids = [add(to3(X, z)) for z, X in rings]
            apex = add(to3(c2[None], zc - sg * r))[0]
            for r0, r1 in zip(ids[:-1], ids[1:]):
                for i in range(n):
                    j = (i + 1) % n
                    F += [[r0[i], r0[j], r1[j]], [r0[i], r1[j], r1[i]]]
            for i in range(n):
                F.append([ids[-1][i], ids[-1][(i + 1) % n], apex])
            (top_holes if sg > 0 else bot_holes).append((rings[0][1], ids[0]))
            foot.append((c2, r * math.sin(arim)))
            continue
        p0 = np.asarray(c["p0"], float)
        secs = sorted(c["sections"], key=lambda s: -(s.get("r") or min(s.get("hx", 0), s.get("hy", 0))))
        # rings of each section in z (prism frame), clipped to the host [z0, z1]
        loops = []
        n_c = max((_n4(s["r"], tol) for s in secs if s["shape"] == "circle"), default=4)
        for s in secs:
            if s["shape"] == "circle":
                ph = np.arange(n_c) * 2 * math.pi / n_c + math.pi / n_c
                rr = s["r"]
                c2 = np.array([p0 @ u, p0 @ v])
                X = c2 + rr * np.column_stack([np.cos(ph), np.sin(ph)])
                foot.append((c2, rr))
            else:
                if len(secs) > 1:
                    return None
                e1 = np.asarray(s["e1"], float)
                e2 = np.cross(a, e1)
                pc = p0 + s["c_off"][0] * e1 + s["c_off"][1] * e2
                X3 = [pc + sx * s["hx"] * e1 + sy * s["hy"] * e2 for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                X = np.array([[q @ u, q @ v] for q in X3])
                foot.append((np.array([pc @ u, pc @ v]), math.hypot(s["hx"], s["hy"])))
            za, zb = sorted([p0 @ d + s["t0"] * (a @ d), p0 @ d + s["t1"] * (a @ d)])
            loops.append((X, max(za, z0), min(zb, z1), za <= z0 + eps, zb >= z1 - eps))
        if len(loops) == 2:
            (Xb, zba, zbb, ba_open, bb_open), (Xs, zsa, zsb, sa_open, sb_open) = loops
            # counterbore: the bore opens on one cap, the small section continues to the other cap or a floor
            if bb_open and not ba_open:
                chain = [(z1, Xb), (zba, Xb), (zba, Xs), (zsa, Xs)]
                top_end, bot_end = "open", ("open" if sa_open else "floor")
            elif ba_open and not bb_open:
                chain = [(zsb, Xs), (zbb, Xs), (zbb, Xb), (z0, Xb)]
                top_end, bot_end = ("open" if sb_open else "floor"), "open"
            else:
                return None
        else:
            X, za, zb, a_open, b_open = loops[0]
            chain = [(zb, X), (za, X)]
            top_end = "open" if b_open else "floor"
            bot_end = "open" if a_open else "floor"
            if top_end == "floor" and bot_end == "floor":
                return None
        ids = [add(to3(X, z)) for z, X in chain]
        nn = len(chain[0][1])
        for r0, r1 in zip(ids[:-1], ids[1:]):
            for i in range(nn):
                j = (i + 1) % nn
                F += [[r0[i], r0[j], r1[j]], [r0[i], r1[j], r1[i]]]
        for end, rid, X in ((top_end, ids[0], chain[0][1]), (bot_end, ids[-1], chain[-1][1])):
            if end == "floor":
                for i in range(1, nn - 1):
                    F.append([rid[0], rid[i], rid[i + 1]])
        if top_end == "open":
            top_holes.append((chain[0][1], ids[0]))
        if bot_end == "open":
            bot_holes.append((chain[-1][1], ids[-1]))
    # footprints: inside the outline and disjoint
    for k, (c2, r) in enumerate(foot):
        ring = c2 + r * np.column_stack([np.cos(np.linspace(0, 2 * math.pi, 17)), np.sin(np.linspace(0, 2 * math.pi, 17))])
        if not _point_in_poly(ring, O).all():
            return None
    seen_c = []
    for c2, r in foot:
        for c3, r3 in seen_c:
            if np.linalg.norm(c2 - c3) < 1e-9:
                continue                    # coaxial sections of one counterbore
            if np.linalg.norm(c2 - c3) <= r + r3:
                return None
        seen_c.append((c2, r))
    k = len(O)
    top = add(to3(O, z1))
    bot = add(to3(O, z0))
    for i in range(k):
        j = (i + 1) % k
        F += [[bot[i], bot[j], top[j]], [bot[i], top[j], top[i]]]
    for ring_ids, holes in ((top, top_holes), (bot, bot_holes)):
        try:
            tri = triangulate_with_holes(O, [X for X, _ in holes])
        except ValueError:
            return None
        P2 = np.vstack([O] + [X for X, _ in holes])
        ar = 0.5 * ((P2[tri[:, 1], 0] - P2[tri[:, 0], 0]) * (P2[tri[:, 2], 1] - P2[tri[:, 0], 1])
                    - (P2[tri[:, 1], 1] - P2[tri[:, 0], 1]) * (P2[tri[:, 2], 0] - P2[tri[:, 0], 0]))
        want = abs(_sa(O)) - sum(abs(_sa(X)) for X, _ in holes)
        if abs(float(ar.sum()) - want) > 1e-7 * max(abs(_sa(O)), 1e-30):
            return None                    # the cap triangulation does not tile the cap exactly
        gmap = list(ring_ids) + [i for _, ids_ in holes for i in ids_]
        F += [[gmap[a_], gmap[b_], gmap[c_]] for a_, b_, c_ in tri]
    Vs = np.vstack(V)
    Fo = _orient_consistent(Vs, np.asarray(F, np.int64))
    return None if Fo is None else (Vs, Fo)


def _sa(P):
    from terms.sweeps import _signed_area
    return _signed_area(np.asarray(P, float))


def _poly_minus_convex(P: np.ndarray, planes2: list[tuple[np.ndarray, float]]) -> np.ndarray | None:
    """2-D polygon P (CCW) minus the convex set {x : n_i . x >= d_i}: one 'bite' from the boundary (a chamfer or a
    V-notch). None when the set does not bite exactly once."""
    def ins(q):
        return all(n @ q > dd + 1e-12 for n, dd in planes2)
    seq = []                       # (point, inside)
    m = len(P)
    for i in range(m):
        a, b = P[i], P[(i + 1) % m]
        seq.append((a, ins(a)))
        ts = []
        for n, dd in planes2:
            sa, sb = n @ a - dd, n @ b - dd
            if (sa > 0) != (sb > 0) and abs(sa - sb) > 1e-15:
                ts.append(sa / (sa - sb))
        for t in sorted(ts):
            q = a + t * (b - a)
            on = all(n @ q >= dd - 1e-9 for n, dd in planes2)
            if on:
                seq.append((q, None))      # a boundary crossing of the convex set
    out = []
    bites = 0
    apex = []
    if len(planes2) == 2:
        A = np.array([planes2[0][0], planes2[1][0]])
        try:
            x = np.linalg.solve(A, [planes2[0][1], planes2[1][1]])
            from terms.sweeps import _point_in_poly as pip
            if pip(x[None], P)[0]:
                apex = [x]
        except np.linalg.LinAlgError:
            return None
    inside_run = False
    for q, flag in seq:
        if flag is True:
            continue
        if flag is None:
            out.append(q)
            if not inside_run:
                inside_run = True
                bites += 1
                out += apex
            else:
                inside_run = False
            continue
        out.append(q)
    if bites != 1:
        return None
    O = np.asarray(out)
    keep = np.ones(len(O), bool)
    for i in range(len(O)):
        if np.linalg.norm(O[i] - O[(i + 1) % len(O)]) < 1e-12:
            keep[i] = False
    return O[keep]


def _stitch_wedges(host_family, hp, cuts, level):
    from terms.sweeps import _signed_area, ear_clip
    if host_family != "box":
        return None
    axis = np.asarray(cuts[0]["axis"], float)
    pr = _prism_of(host_family, hp, level, axis)
    if pr is None:
        return None
    O, u, v, d, z0, z1 = pr
    for c in cuts:
        if abs(np.asarray(c["axis"], float) @ d) < 0.999:
            return None
        pl2 = []
        for p in c["planes"]:
            n = np.asarray(p["n"], float)
            if abs(n @ d) > 1e-3:
                return None
            n2 = np.array([n @ u, n @ v])
            s = np.linalg.norm(n2)
            pl2.append((n2 / s, p["d"] / s))
        O = _poly_minus_convex(O, pl2)
        if O is None:
            return None
    if _signed_area(O) < 0:
        O = O[::-1]
    n = len(O)
    cap = ear_clip(O)
    to3 = lambda X, z: X[:, :1] * u + X[:, 1:2] * v + z * d  # noqa: E731
    V = np.vstack([to3(O, z0), to3(O, z1)])
    F = [cap[:, [0, 2, 1]], cap + n]
    side = []
    for i in range(n):
        j = (i + 1) % n
        side += [[i, j, n + j], [i, n + j, n + i]]
    Fo = _orient_consistent(V, np.vstack(F + [np.asarray(side, np.int64)]))
    return None if Fo is None else (V, Fo)


# ---------------------------------------------------------------- the family

class CutTerm(TermFamily):
    """cut(host, cuts): a host term minus negative primitives (holes, counterbores, pockets / slots, dimples,
    chamfer cuts / V-grooves)."""
    name = "cut"

    def propose(self, region: Region) -> list[Candidate]:
        if len(region.F) < 50:
            return []
        out = []
        for fam_name, hp, _ in _hosts(region):
            cuts = detect_cuts(region, fam_name, hp)
            if cuts:
                out.append(Candidate(self.name, {"host": {"family": fam_name, "params": hp}, "cuts": cuts}))
        return out

    def fit(self, cand: Candidate, region: Region) -> Fit:
        # the parameters come from the per-component least-squares fits (private objective); the reported loss is
        # the COMMON loss of host-minus-cuts on the visible surface
        return self.scored(cand.params, region)

    def emit(self, params: dict[str, Any], level: Level) -> Emission:
        fam = T.families()
        hf, hp = params["host"]["family"], params["host"]["params"]
        hem = fam[hf].emit(hp, level)
        kept, dropped = _kept_cuts(params["cuts"], level)
        dropped = list(hem.dropped) + dropped
        if not kept:
            return Emission(hem.V, hem.F, hem.strokes, hem.loops, dropped)
        Vh, Fh = np.asarray(hem.V, float), np.asarray(hem.F, np.int64)
        lo, hi = Vh.min(0), Vh.max(0)
        res = None
        how = None
        if USE_MANIFOLD:
            solids = [s for c in kept for s in cut_solid(c, level, lo, hi)]
            res = _m3d_difference(Vh, Fh, solids)
            how = "exact difference (manifold3d)"
        if res is None:
            res = _stitch(hf, hp, kept, level)
            how = "rim loops stitched into the host cap"
            if res is not None and hf == "box" and hp.get("bevel", 0.0) > 0 and not any("bevel" in d for d in dropped):
                dropped.append(f"host bevel r={hp['bevel']:.4g}: not drawn by the stitch (plain box)")
        if res is None:
            dropped.append(f"{len(kept)} cut(s) not drawable without manifold3d in this configuration: host only")
            return Emission(hem.V, hem.F, hem.strokes, hem.loops, dropped)
        V, F = res
        loops = list(hem.loops) + self._rims(kept, level)
        strokes = list(hem.strokes)
        dropped.append(f"cuts joined: {how}")
        return Emission(V, F, strokes, loops, dropped)

    def _rims(self, cuts, level):
        tol = CHORD_FRAC * level.resolution
        loops = []
        for k, c in enumerate(cuts):
            if c["kind"] in ("hole", "counterbore", "pocket"):
                a, p0 = np.asarray(c["axis"], float), np.asarray(c["p0"], float)
                ta, tb = c["host_t"]
                for s in c["sections"]:
                    for end, tt in (("1", tb), ("0", ta)):
                        if not (s["t0"] < tt < s["t1"] or (end == "1" and s["t1"] > tb) or (end == "0" and s["t0"] < ta)):
                            continue
                        if s["shape"] == "circle":
                            n = _n4(s["r"], tol)
                            u, v = _frame2(a)
                            ph = np.arange(n) * 2 * math.pi / n + math.pi / n
                            rr = s["r"]
                            pts = p0 + tt * a + rr * (np.outer(np.cos(ph), u) + np.outer(np.sin(ph), v))
                        else:
                            e1 = np.asarray(s["e1"], float)
                            e2 = np.cross(a, e1)
                            pc = p0 + s["c_off"][0] * e1 + s["c_off"][1] * e2 + tt * a
                            pts = np.array([pc + sx * s["hx"] * e1 + sy * s["hy"] * e2
                                            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
                        loops.append({"id": f"cut{k}_rim{end}", "points": np.round(pts, 6).tolist(), "keep": "exact",
                                      "extra_loops": 0, "source": "auto"})
                        break
            elif c["kind"] == "dimple":
                a, cc, r = np.asarray(c["axis"], float), np.asarray(c["c"], float), float(c["r"])
                ts = float(c["t_surface"])
                rr = math.sqrt(max(r * r - ts * ts, 0.0))
                n = _n4(rr, tol)
                u, v = _frame2(a)
                ph = np.arange(n) * 2 * math.pi / n
                pts = cc + ts * a + rr * (np.outer(np.cos(ph), u) + np.outer(np.sin(ph), v))
                loops.append({"id": f"cut{k}_rim", "points": np.round(pts, 6).tolist(), "keep": "exact",
                              "extra_loops": 0, "source": "auto"})
        return loops

    def describe(self, params: dict[str, Any]) -> str:
        fam = T.families()
        hf, hp = params["host"]["family"], params["host"]["params"]
        if hf == "box":
            hh = [2 * x for x in hp["half"]]
            host = f"box {hh[0]:.4g} x {hh[1]:.4g} x {hh[2]:.4g}"
        else:
            host = fam[hf].describe(hp)
        parts = []
        for c in params["cuts"]:
            if c["kind"] in ("hole", "counterbore"):
                p0, a = np.asarray(c["p0"]), np.asarray(c["axis"])
                rim = p0 + c["host_t"][1] * a
                at = f"at ({rim[0]:.4g}, {rim[1]:.4g}, {rim[2]:.4g})"
                rs = sorted(s["r"] for s in c["sections"])
                if c["kind"] == "counterbore":
                    big = max(c["sections"], key=lambda s: s["r"])
                    parts.append(f"counterbored {'through-' if c['through'] else ''}hole d {2 * rs[0]:.4g} "
                                 f"(bore d {2 * rs[1]:.4g} x {big['t1'] - big['t0']:.4g}) {at}")
                else:
                    s = c["sections"][0]
                    depth = "" if c["through"] else f" depth {min(s['t1'], c['host_t'][1]) - max(s['t0'], c['host_t'][0]):.4g}"
                    parts.append(f"{'through-' if c['through'] else 'blind '}hole d {2 * rs[0]:.4g}{depth} {at}")
            elif c["kind"] == "pocket":
                s = c["sections"][0]
                w_, l_ = sorted([2 * s["hx"], 2 * s["hy"]])
                name = "slot" if l_ >= 3 * w_ else "pocket"
                depth = "through" if c["through"] else f"depth {min(s['t1'], c['host_t'][1]) - max(s['t0'], c['host_t'][0]):.4g}"
                parts.append(f"{name} {l_:.4g} x {w_:.4g} {depth}")
            elif c["kind"] == "dimple":
                cc = c["c"]
                parts.append(f"spherical dimple r {c['r']:.4g} depth {c['depth']:.4g} centre ({cc[0]:.4g}, {cc[1]:.4g}, {cc[2]:.4g})")
            else:
                parts.append(f"{'V-groove' if len(c['planes']) == 2 else 'chamfer cut'} depth {c['depth']:.4g}")
        return host + "".join(f" minus {p}" for p in parts)

    def complexity(self, params: dict[str, Any]) -> int:
        """Free parameters: the host's + per cut its shape and position. Identical cuts (same kind and shape within
        PATTERN_REL) are ONE feature in a pattern, as a CAD model states them (a linear / rectangular or circular
        pattern feature): the shape is counted once; positions on a regular grid or an evenly spaced ring cost
        PATTERN_PARAMS for the whole group (origin / centre, pitch / radius + phase), else 2 per cut."""
        fam = T.families()
        hf, hp = params["host"]["family"], params["host"]["params"]
        n = fam[hf].complexity(hp)
        axes = _host_axes(hf, hp)
        groups: dict[tuple, list[dict[str, Any]]] = {}
        for c in params["cuts"]:
            groups.setdefault(_shape_key(c), []).append(c)
        for key, cs in sorted(groups.items(), key=lambda kv: str(kv[0])):
            c = cs[0]
            snapped = any(abs(np.asarray(c.get("axis", [0, 0, 0])) @ b) > 0.9999 for b in axes)
            if c["kind"] in ("hole", "counterbore", "pocket"):
                shape = sum(1 if s["shape"] == "circle" else 3 for s in c["sections"])
                shape += (0 if c["through"] else 1) + len(c["sections"]) - 1 + (0 if snapped else 2)
            elif c["kind"] == "dimple":
                shape = 2                                         # r, depth
            else:
                shape = 2 * len(c["planes"])
            n += shape
            if c["kind"] == "wedge":
                continue                                          # a wedge's planes fix its place
            n += PATTERN_PARAMS if (len(cs) >= 3 and _regular_pattern(cs)) else 2 * len(cs)
        return n


PATTERN_REL = 0.03
PATTERN_PARAMS = 4


def _cut_centre(c: dict[str, Any]) -> np.ndarray:
    if c["kind"] == "dimple":
        return np.asarray(c["c"], float)
    if c["kind"] == "wedge":
        return np.zeros(3)
    return np.asarray(c["p0"], float) + c["host_t"][1] * np.asarray(c["axis"], float)


def _shape_key(c: dict[str, Any]) -> tuple:
    q = lambda x: round(math.log(max(abs(x), 1e-9)) / math.log1p(PATTERN_REL))  # noqa: E731  (3 % bins)
    ax = tuple(int(round(abs(x))) for x in np.asarray(c.get("axis", [0, 0, 0]), float))
    if c["kind"] in ("hole", "counterbore", "pocket"):
        sec = tuple((s["shape"], q(s.get("r", 0) or s.get("hx", 0)), q(s.get("hy", 1)), q(s["t1"] - s["t0"]))
                    for s in sorted(c["sections"], key=lambda s: -(s.get("r") or s.get("hx", 0))))
        return (c["kind"], ax, c["through"], sec)
    if c["kind"] == "dimple":
        return ("dimple", ax, q(c["r"]), q(c["depth"]))
    return ("wedge", id(c))


def _regular_pattern(cs: list[dict[str, Any]]) -> bool:
    """Centres on a regular rectangular grid (rows x cols = count, even pitch) or an evenly spaced ring."""
    P = np.array([_cut_centre(c) for c in cs])
    a = np.asarray(cs[0].get("axis", [0, 0, 1]), float)
    u, v = _frame2(a)
    X = np.column_stack([P @ u, P @ v])
    span = float(np.ptp(X, axis=0).max())
    if span <= 0:
        return False
    tol = 0.01 * span + 1e-9

    def levels(x):
        xs = np.sort(x)
        g = np.concatenate([[0], np.cumsum(np.diff(xs) > tol)])
        return np.array([xs[g == k].mean() for k in range(int(g.max()) + 1)])
    # grid: try the in-plane frame of the centres' principal directions
    C = np.cov((X - X.mean(0)).T)
    _, vec = np.linalg.eigh(C)
    for R in (np.eye(2), vec):
        Y = X @ R
        lx, ly = levels(Y[:, 0]), levels(Y[:, 1])
        if len(lx) * len(ly) == len(cs):
            even = all(len(lv) < 3 or np.ptp(np.diff(lv)) < tol for lv in (lx, ly))
            if even:
                return True
    # ring: equal radius about the centroid, equal angular steps
    c0 = X.mean(0)
    rr = np.linalg.norm(X - c0, axis=1)
    if rr.min() <= tol or np.ptp(rr) > tol:
        return False
    ang = np.sort(np.arctan2(X[:, 1] - c0[1], X[:, 0] - c0[0]))
    steps = np.diff(np.concatenate([ang, [ang[0] + 2 * math.pi]]))
    return bool(np.ptp(steps) < tol / rr.mean())


register(CutTerm())
