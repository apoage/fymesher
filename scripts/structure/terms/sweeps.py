"""Sweep term families on the term interface (FYM-FS1b): revolve, extrusion, planar proxy.

Ported from the S1b / S2 spike's `revolve` / `extrusion` / `planar_proxy` specs (scripts/structure/widened.py
detect_revolve / _try_fit_component_extrusion / detect_planar_proxies) onto `terms.TermFamily`; emission is plain numpy
(no manifold3d), so the families run in the repo venv.

profile: a 2-D curve fitted with the spike's MDL curve fit (`curve_terms.composite`: fewest line / circular-arc pieces
whose P95 residual is within 1.5 h; lines-only and line+arc chains compete, fewest parameters wins). Stored as
JSON pieces in the profile plane: {"type": "line", "a", "b"} or {"type": "arc", "c", "u", "v", "r", "t0", "t1"}.

LEVEL RULE (every family here): lines stay one segment; an arc gets the fewest segments whose chord error is
<= CHORD_FRAC x resolution; then the sampled profile is Douglas-Peucker simplified with the same tolerance, so profile
detail under the level's resolution is dropped (a barrel's bulge becomes a straight side: the revolve becomes a
cylinder / cone at a coarse level); radial segment counts come from the same chord rule rounded UP to a multiple of 4
(at least 4: the coarsest revolve is a 4-sided prism / pyramid).

- revolve(axis point p0, axis a, profile r(z)): a closed solid of revolution (caps where the profile ends off-axis).
  Axis: the normal lines of a surface of revolution meet its axis (Pottmann & Wallner, line-geometry fit: smallest
  eigenvector of the reduced 6x6 line-complex moment), plus the PCA axes as candidates.
- extrusion(origin, u, v, w, profile, depth): a closed prism of a 2-D profile; the profile is the largest boundary loop
  of the cap faces, offset so the side samples sit on it on average.
- planar(origin, u, v, n, profile): an OPEN one-sided planar patch, proposed only for regions with boundary edges (a
  sheet); a closed thin slab is an extrusion.
"""
from __future__ import annotations

import math
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from terms import (CHORD_FRAC, Candidate, Emission, Fit, Level, Region, TermFamily, register,
                   segments_for_chord)

_HERE = Path(__file__).resolve().parents[1]
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

PROFILE_TOL_H = 1.5       # MDL curve fit tolerance (the spike's TOL_VOX, in h)
MAX_PROFILE_PTS = 160     # input polyline cap for the curve fit (resampled by arc length; FYM-FS1b speed)
CAP_COS = 0.7             # a face is a cap face when |n . w| > this (rounded creases still count)
SIDE_COS = 0.5            # a sample is a side sample when |n . w| < this
CAP_FLAT_H = 1.0          # extrusion caps: robust spread (1.4826 MAD) of the cap samples along the axis <= this (h) ...
CAP_FLAT_DIAG = 0.01      # ... or this x diagonal (measured: flat CAD caps 0.15-0.6 h, a pipe side seen as a cap 1.5 h)


# ---------------------------------------------------------------- profile helpers (2-D, pieces as JSON)

def _frame(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = a / np.linalg.norm(a)
    t = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(a, t)
    u /= np.linalg.norm(u)
    return u, np.cross(a, u)


def _resample_open(P: np.ndarray, n: int) -> np.ndarray:
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] <= 0:
        return P[:1].repeat(2, 0)
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, P[:, k]) for k in range(P.shape[1])], 1)


def fit_profile(P2: np.ndarray, closed: bool, h: float) -> list[dict[str, Any]]:
    """MDL line / arc chain through the 2-D polyline P2 (curve_terms.composite, lines-only vs line+arc: fewer params)."""
    import curve_terms as CT
    P2 = np.asarray(P2, float)
    Q = np.vstack([P2, P2[:1]]) if closed else P2
    perim = float(np.linalg.norm(np.diff(Q, axis=0), axis=1).sum())
    # dense enough that a corner is more than the P95 slack of a piece (>= 2 points per h)
    n = int(min(MAX_PROFILE_PTS, max(32, perim / max(h, 1e-12))))
    R = _resample_open(Q, n + 1)[:-1] if closed else _resample_open(Q, n)
    X = np.column_stack([R, np.zeros(len(R))])
    tol = PROFILE_TOL_H * h
    best = None
    for arcs in (True, False):
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            m, res = CT.composite(X, closed, tol, arcs=arcs)
        if m is None:
            continue
        key = (CT.nparams(m, closed), float(np.percentile(res, 95)))
        if best is None or key < best[0]:
            best = (key, m)
    if best is None:  # no chain within tolerance: the polyline itself (densely sampled; DP per level)
        pts = R if not closed else np.vstack([R, R[:1]])
        return [{"type": "line", "a": pts[i].tolist(), "b": pts[i + 1].tolist()} for i in range(len(pts) - 1)]
    out = []
    for p in best[1]["pieces"]:
        if p["type"] == "line":
            out.append({"type": "line", "a": [float(x) for x in p["a"][:2]], "b": [float(x) for x in p["b"][:2]]})
        else:
            out.append({"type": "arc", "c": [float(x) for x in p["c"][:2]], "u": [float(x) for x in p["u"][:2]],
                        "v": [float(x) for x in p["v"][:2]], "r": float(p["r"]), "t0": float(p["t0"]),
                        "t1": float(p["t1"])})
    return _chain(out, R, closed)


def _chain(pieces: list[dict[str, Any]], R: np.ndarray, closed: bool) -> list[dict[str, Any]]:
    """Make consecutive pieces share end points (line fits return their own extents): each joint = the mean of the two
    piece ends; for line-line joints the intersection of the two lines when it is near (sharp corners restored)."""
    ends = [list(_piece_ends(p)) for p in pieces]
    k = len(pieces)
    joints = range(k) if closed else range(1, k)
    for j in joints:
        i = (j - 1) % k
        a_end, b_start = ends[i][1], ends[j][0]
        jp = 0.5 * (a_end + b_start)
        if pieces[i]["type"] == "line" and pieces[j]["type"] == "line":
            x = _line_x(np.array(pieces[i]["a"]), np.array(pieces[i]["b"]), np.array(pieces[j]["a"]),
                        np.array(pieces[j]["b"]))
            if x is not None and np.linalg.norm(x - jp) < 0.25 * max(_plen(pieces[i]), _plen(pieces[j]), 1e-12):
                jp = x
        ends[i][1] = jp
        ends[j][0] = jp
    out = []
    for p, (a, b) in zip(pieces, ends):
        if p["type"] == "line":
            out.append({"type": "line", "a": a.tolist(), "b": b.tolist()})
        else:
            out.append(dict(p, a=a.tolist(), b=b.tolist()))
    return out


def _plen(p: dict[str, Any]) -> float:
    a, b = _piece_ends(p)
    return float(np.linalg.norm(b - a))


def _line_x(a0, a1, b0, b1):
    d1, d2 = a1 - a0, b1 - b0
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-12 * max(np.linalg.norm(d1) * np.linalg.norm(d2), 1e-30):
        return None
    t = ((b0[0] - a0[0]) * d2[1] - (b0[1] - a0[1]) * d2[0]) / den
    return a0 + t * d1


def _piece_ends(p: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    if "a" in p and "b" in p:
        return np.asarray(p["a"], float), np.asarray(p["b"], float)
    c, u, v, r = np.asarray(p["c"]), np.asarray(p["u"]), np.asarray(p["v"]), p["r"]
    return (c + r * (math.cos(p["t0"]) * u + math.sin(p["t0"]) * v),
            c + r * (math.cos(p["t1"]) * u + math.sin(p["t1"]) * v))


def sample_profile(pieces: list[dict[str, Any]], tol: float, closed: bool) -> np.ndarray:
    """Profile polyline at chord tolerance `tol`: lines = their end points, arcs = fewest chords within tol, then
    Douglas-Peucker with the same tol (detail under the level's resolution is dropped)."""
    def _build(k_min: int) -> list[np.ndarray]:
        pts = []
        for p in pieces:
            a, _ = _piece_ends(p)
            if p["type"] == "line":
                pts.append(a)
                continue
            c, u, v, r = np.asarray(p["c"]), np.asarray(p["u"]), np.asarray(p["v"]), float(p["r"])
            k = segments_for_chord(r, abs(p["t1"] - p["t0"]), tol, k_min=k_min, k_max=128)
            for t in np.linspace(p["t0"], p["t1"], k + 1)[:-1]:
                pts.append(c + r * (math.cos(t) * u + math.sin(t) * v))
            pts[-k] = a  # chained end point (exact joint)
        return pts

    pts = _build(1)
    if closed and len(pts) < 3 and any(p["type"] == "arc" for p in pieces):
        pts = _build(4)
    if not closed:
        pts.append(_piece_ends(pieces[-1])[1])
    P = np.asarray(pts, float)
    if closed:
        return _dp_closed(P, tol)
    return _dp_open(P, tol)


def _dp_open(P: np.ndarray, tol: float) -> np.ndarray:
    if len(P) <= 2:
        return P
    a, b = P[0], P[-1]
    ab = b - a
    l2 = float(ab @ ab)
    if l2 < 1e-24:
        d = np.linalg.norm(P - a, axis=1)
    else:
        t = np.clip(((P - a) @ ab) / l2, 0, 1)
        d = np.linalg.norm(P - (a + t[:, None] * ab), axis=1)
    k = int(np.argmax(d))
    if d[k] <= tol:
        return np.vstack([a, b])
    return np.vstack([_dp_open(P[: k + 1], tol)[:-1], _dp_open(P[k:], tol)])


def _dp_closed(P: np.ndarray, tol: float) -> np.ndarray:
    if len(P) <= 3:
        return P
    i0 = 0
    i1 = int(np.argmax(np.linalg.norm(P - P[0], axis=1)))
    A = _dp_open(P[i0:i1 + 1], tol)
    B = _dp_open(np.vstack([P[i1:], P[:1]]), tol)
    Q = np.vstack([A[:-1], B[:-1]])
    if len(Q) >= 4:
        return Q
    # coarsest outline = 4 points (a quad, like the 4-sided coarsest revolve): the two farthest points and, on each
    # side of their chord, the point farthest from it
    def far(S: np.ndarray) -> np.ndarray:
        ab = P[i1] - P[0]
        d = np.abs(ab[0] * (S[:, 1] - P[0, 1]) - ab[1] * (S[:, 0] - P[0, 0]))
        return S[int(np.argmax(d))]
    return np.vstack([P[0], far(P[1:i1]) if i1 > 1 else P[0], P[i1], far(P[i1 + 1:]) if i1 + 1 < len(P) else P[i1]])


def profile_nparams(pieces: list[dict[str, Any]], closed: bool) -> int:
    k = len(pieces)
    na = sum(p["type"] == "arc" for p in pieces)
    return (2 * k if closed else 2 * (k + 1)) + na


def profile_describe(pieces: list[dict[str, Any]]) -> str:
    nl = sum(p["type"] == "line" for p in pieces)
    na = len(pieces) - nl
    return f"{nl} line(s)" + (f" + {na} arc(s)" if na else "")


# ---------------------------------------------------------------- triangulation helpers

def _signed_area(P: np.ndarray) -> float:
    x, y = P[:, 0], P[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def ear_clip(P: np.ndarray) -> np.ndarray:
    """Triangles (CCW) of a simple 2-D polygon by ear clipping (O(n^2); profiles here have < a few hundred points)."""
    n = len(P)
    idx = list(range(n))
    if _signed_area(P) < 0:
        idx.reverse()
    tris = []
    guard = 0
    while len(idx) > 3 and guard < 10 * n * n:
        guard += 1
        m = len(idx)
        cut = False
        for k in range(m):
            i0, i1, i2 = idx[(k - 1) % m], idx[k], idx[(k + 1) % m]
            a, b, c = P[i0], P[i1], P[i2]
            cr = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if cr <= 1e-18:
                continue
            ok = True
            for j in idx:
                if j in (i0, i1, i2):
                    continue
                p = P[j]
                d1 = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
                d2 = (c[0] - b[0]) * (p[1] - b[1]) - (c[1] - b[1]) * (p[0] - b[0])
                d3 = (a[0] - c[0]) * (p[1] - c[1]) - (a[1] - c[1]) * (p[0] - c[0])
                if d1 >= 0 and d2 >= 0 and d3 >= 0:
                    ok = False
                    break
            if ok:
                tris.append([i0, i1, i2])
                idx.pop(k)
                cut = True
                break
        if not cut:  # degenerate (collinear / self-touching): fan the rest
            for k in range(1, len(idx) - 1):
                tris.append([idx[0], idx[k], idx[k + 1]])
            idx = idx[:3] if len(idx) >= 3 else idx
            break
    if len(idx) == 3:
        tris.append(idx[:3])
    return np.asarray(tris, np.int64).reshape(-1, 3)


def _orient_closed(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Flip all faces when the closed mesh's signed volume is negative (outward winding)."""
    if len(F) == 0:
        return F
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    vol = float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0
    return F[:, [0, 2, 1]] if vol < 0 else F


def ring_count(rmax: float, resolution: float) -> int:
    n = segments_for_chord(rmax, 2 * math.pi, CHORD_FRAC * resolution, k_min=4, k_max=256)
    return int(4 * math.ceil(n / 4))


# ---------------------------------------------------------------- revolve

def _revolve_axis_pottmann(P: np.ndarray, N: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Axis of the linear line complex best containing the normal lines (P, N): normal lines of a surface of revolution
    meet its axis: N . abar + (P x N) . a = 0 (Pottmann & Wallner, 'Computational Line Geometry'). Returns (p0, a)."""
    c = (P * w[:, None]).sum(0) / max(float(w.sum()), 1e-12)
    Q = P - c
    L = np.column_stack([np.cross(Q, N), N]) * np.sqrt(w)[:, None]
    M = L.T @ L
    A, B, C = M[:3, :3], M[:3, 3:], M[3:, 3:]
    try:
        Ci = np.linalg.inv(C + 1e-12 * np.eye(3))
    except np.linalg.LinAlgError:
        return None
    S = A - B @ Ci @ B.T
    _, vec = np.linalg.eigh(0.5 * (S + S.T))
    a = vec[:, 0]
    abar = -Ci @ B.T @ a
    p0 = np.cross(a, abar)  # closest axis point to the centroid (Pluecker: abar = p0 x a, |a| = 1)
    return c + p0, a / np.linalg.norm(a)


def _axis_point(P: np.ndarray, N: np.ndarray, w: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Axis point for a fixed direction: least squares of ((P - p0) x N) . a = 0 over side samples (spike's rule)."""
    c = (P * w[:, None]).sum(0) / max(float(w.sum()), 1e-12)
    lat = np.abs(N @ a) < 0.92
    if lat.sum() < 12:
        return c
    u, v = _frame(a)
    Xl, Nl, wl = P[lat] - c, N[lat], np.sqrt(w[lat])
    nxa = np.cross(Nl, a[None, :])
    rhs = np.einsum("ij,j->i", np.cross(Xl, Nl), a)
    sol, *_ = np.linalg.lstsq(np.column_stack([nxa @ u, nxa @ v]) * wl[:, None], rhs * wl, rcond=None)
    return c + sol[0] * u + sol[1] * v


class RevolveTerm(TermFamily):
    """revolve(p0, a, profile r(z)): solid of revolution."""
    name = "revolve"

    def propose(self, region: Region) -> list[Candidate]:
        P, N, w = region.samples()
        axes = []
        pw = _revolve_axis_pottmann(P, N, w)
        if pw is not None:
            axes.append(pw[1])
        C = np.cov((P - P.mean(0)).T)
        _, vec = np.linalg.eigh(C)
        axes += [vec[:, i] for i in (2, 1, 0)]
        out, seen = [], []
        for a in axes:
            a = a / np.linalg.norm(a)
            a = a if a[int(np.argmax(np.abs(a)))] >= 0 else -a
            if any(abs(a @ s) > 0.995 for s in seen):
                continue
            seen.append(a)
            out.append(Candidate(self.name, {"axis": [float(x) for x in a]}))
        return out

    def fit(self, cand: Candidate, region: Region) -> Fit:
        P, N, w = region.samples()
        h = region.h
        a = np.asarray(cand.params["axis"], float)
        a /= np.linalg.norm(a)
        p0 = _axis_point(P, N, w, a)
        D = P - p0
        z = D @ a
        r = np.linalg.norm(D - np.outer(z, a), axis=1)
        # angular coverage: a surface of revolution covers (almost) every sector around its axis
        u, v = _frame(a)
        th = np.arctan2(D @ v, D @ u)
        far = r > 0.05 * max(region.diag, 1e-12)
        sec = np.unique((np.floor((th[far] + math.pi) / (2 * math.pi) * 16).astype(int)) % 16)
        if len(sec) < 12:
            return Fit(self.name, {}, float("inf"), {})
        z0, z1 = float(np.quantile(z, 0.001)), float(np.quantile(z, 0.999))
        Lz = z1 - z0
        if Lz <= 4 * h:
            return Fit(self.name, {}, float("inf"), {})
        side = np.abs(N @ a) < 0.9
        nb = int(min(96, max(8, round(Lz / max(1.5 * h, Lz / 96)))))
        edges = np.linspace(z0, z1, nb + 1)
        bi = np.clip(np.searchsorted(edges, z[side], side="right") - 1, 0, nb - 1)
        prof = []
        for b in range(nb):
            m = bi == b
            if m.sum() >= 3:
                prof.append([float(np.median(r[side][m])), 0.5 * (edges[b] + edges[b + 1])])
        if len(prof) < 3:
            return Fit(self.name, {}, float("inf"), {})
        prof = np.asarray(prof)
        # the side reaches the caps: extend the first / last bins to z0 / z1 at their radius
        prof = np.vstack([[prof[0, 0], z0], prof, [prof[-1, 0], z1]])
        pieces = fit_profile(prof, closed=False, h=h)
        if len(pieces) == 1 and pieces[0]["type"] == "line":
            # a straight profile IS a frustum: report it as the cylinder / cone family (fewer parameters, same shape)
            from terms import families
            (ra, za), (rb, zb) = pieces[0]["a"], pieces[0]["b"]
            if za > zb:
                (ra, za), (rb, zb) = (rb, zb), (ra, za)
            name = "cylinder" if abs(ra - rb) <= PROFILE_TOL_H * h else "cone"
            if name == "cylinder":
                ra = rb = 0.5 * (ra + rb)
            fp = {"c": [float(x) for x in p0], "axis": [float(x) for x in a], "h0": float(za), "h1": float(zb),
                  "r0": float(max(ra, 0.0)), "r1": float(max(rb, 0.0))}
            return families()[name].scored(fp, region)
        params = {"p0": [float(x) for x in p0], "axis": [float(x) for x in a], "z0": z0, "z1": z1,
                  "profile": pieces, "rmax": float(prof[:, 0].max())}
        return self.scored(params, region)

    def emit(self, params: dict[str, Any], level: Level) -> Emission:
        p0, a = np.asarray(params["p0"], float), np.asarray(params["axis"], float)
        z0, z1 = float(params["z0"]), float(params["z1"])
        tol = CHORD_FRAC * level.resolution
        prof = sample_profile(params["profile"], tol, closed=False)  # (r, z) rows, z0 -> z1
        prof[:, 0] = np.maximum(prof[:, 0], 0.0)
        dropped = []
        n_full = len(sample_profile(params["profile"], 1e-9, closed=False))
        if len(prof) < n_full:
            dropped.append(f"profile {n_full} -> {len(prof)} points (detail under {tol:.4g} dropped)")
        n = ring_count(float(params.get("rmax", prof[:, 0].max())), level.resolution)
        u, v = _frame(a)
        ph = np.arange(n) * 2 * math.pi / n
        ring = np.outer(np.cos(ph), u) + np.outer(np.sin(ph), v)
        eps = 1e-9 * max(1.0, float(prof[:, 0].max()))
        Vs, rows = [], []
        for rr, zz in prof:
            if rr <= eps:
                rows.append(("pole", len(Vs)))
                Vs.append(p0 + zz * a)
            else:
                rows.append(("ring", len(Vs)))
                Vs.extend(p0 + zz * a + rr * ring)
        F = []
        for (k0, i0), (k1, i1) in zip(rows[:-1], rows[1:]):
            for i in range(n):
                j = (i + 1) % n
                if k0 == "ring" and k1 == "ring":
                    F += [[i0 + i, i0 + j, i1 + j], [i0 + i, i1 + j, i1 + i]]
                elif k0 == "pole" and k1 == "ring":
                    F.append([i0, i1 + j, i1 + i])
                elif k0 == "ring" and k1 == "pole":
                    F.append([i0 + i, i0 + j, i1])
        # caps where the profile ends off the axis
        for end, (k, i0), zz in ((0, rows[0], prof[0, 1]), (1, rows[-1], prof[-1, 1])):
            if k != "ring":
                continue
            ci = len(Vs)
            Vs.append(p0 + zz * a)
            for i in range(n):
                j = (i + 1) % n
                F.append([ci, i0 + j, i0 + i] if end == 0 else [ci, i0 + i, i0 + j])
        V = np.asarray(Vs, float)
        F = _orient_closed(V, np.asarray(F, np.int64))
        loops = []
        for k, (kind, i0) in enumerate(rows):
            if kind == "ring":
                loops.append({"id": f"ring{k}", "points": np.round(V[i0:i0 + n], 6).tolist(), "keep": "exact",
                              "extra_loops": 0, "source": "auto"})
        strokes = [{"id": "axis", "kind": "flow", "points": np.round(np.vstack([p0 + z0 * a, p0 + z1 * a]), 6).tolist(),
                    "closed": False, "weight": 1.0, "source": "auto"}]
        return Emission(V, F, strokes, loops, dropped)

    def describe(self, params: dict[str, Any]) -> str:
        a = params["axis"]
        return (f"revolve(axis=({a[0]:.3g}, {a[1]:.3g}, {a[2]:.3g}), z in [{params['z0']:.4g}, {params['z1']:.4g}], "
                f"profile r(z): {profile_describe(params['profile'])})")

    def complexity(self, params: dict[str, Any]) -> int:
        return 6 + profile_nparams(params["profile"], closed=False)


# ---------------------------------------------------------------- extrusion + planar

def _mad(x: np.ndarray) -> float:
    return 1.4826 * float(np.median(np.abs(x - np.median(x)))) if len(x) else 0.0


def _has_unpaired_directed_edge(F: np.ndarray) -> bool:
    """Fast O(F log F) vectorized check for any directed edge (a -> b) without a reverse twin (b -> a)."""
    if len(F) == 0:
        return False
    F = np.asarray(F, np.int64)
    a = np.concatenate([F[:, 0], F[:, 1], F[:, 2]])
    b = np.concatenate([F[:, 1], F[:, 2], F[:, 0]])
    nv = int(max(a.max(), b.max())) + 1
    fwd = np.sort(a * nv + b)
    rev = b * nv + a
    idx = np.searchsorted(fwd, rev)
    matched = (idx < len(fwd)) & (fwd[np.minimum(idx, len(fwd) - 1)] == rev)
    return not bool(matched.all())


def _boundary_loops(F: np.ndarray) -> list[list[int]]:
    """Closed boundary loops (vertex index cycles) of the face set F (directed edges without a reverse twin).

    Every boundary edge is used once: at a pinch vertex (two boundary passes, common on a remeshed cap whose rim faces
    fall under the cap normal test) the walk takes the next unused outgoing edge and closes when it returns to its
    start vertex, so the outer outline survives as one cycle (FYM-FS1b: the first-edge-only walk lost it).
    Vectorized directed-edge filter keeps O(F log F) C/NumPy time on 2 M-triangle meshes (0 Python tuples on closed meshes)."""
    if len(F) == 0:
        return []
    F = np.asarray(F, np.int64)
    E = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    a_arr, b_arr = E[:, 0], E[:, 1]
    nv = int(E.max()) + 1
    fwd_sorted = np.sort(a_arr * nv + b_arr)
    rev = b_arr * nv + a_arr
    idx = np.searchsorted(fwd_sorted, rev)
    has_twin = (idx < len(fwd_sorted)) & (fwd_sorted[np.minimum(idx, len(fwd_sorted) - 1)] == rev)
    bnd = E[~has_twin]
    if len(bnd) == 0:
        return []
    out: dict[int, list[int]] = {}
    for a, b in bnd:
        out.setdefault(int(a), []).append(int(b))
    for a in out:
        out[a].sort(reverse=True)
    loops = []
    for s in sorted(out):
        while out.get(s):
            cyc, x = [s], out[s].pop()
            while x != s and out.get(x):
                cyc.append(x)
                x = out[x].pop()
            if x == s and len(cyc) >= 3:
                loops.append(cyc)
    return loops


def _face_components(F: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Vertex-connected components of F[mask] in O(|F[mask]|) time and memory (avoids O(deg^2) face-matrix A @ A.T)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    idx = np.nonzero(mask)[0]
    lab = np.full(len(F), -1)
    if len(idx) == 0:
        return lab
    Fm = np.asarray(F[idx], np.int64)
    used, inv = np.unique(Fm, return_inverse=True)
    Fc = inv.reshape(Fm.shape)
    e0 = np.concatenate([Fc[:, 0], Fc[:, 1], Fc[:, 2]])
    e1 = np.concatenate([Fc[:, 1], Fc[:, 2], Fc[:, 0]])
    A = coo_matrix((np.ones(len(e0), dtype=np.int8), (e0, e1)), shape=(len(used), len(used)))
    _, vlab = connected_components(A, directed=False)
    flab = vlab[Fc[:, 0]]
    _, compact = np.unique(flab, return_inverse=True)
    lab[idx] = compact
    return lab


def _offset_profile(pieces: list[dict[str, Any]], d: float, h: float) -> list[dict[str, Any]]:
    """Offset a closed CCW profile outward by d (sampled, moved along the outward normal, re-fitted)."""
    P = sample_profile(pieces, 0.1 * h, closed=True)
    if abs(d) < 1e-12 or len(P) < 3:
        return pieces
    nx = []
    n = len(P)
    for i in range(n):
        t = P[(i + 1) % n] - P[(i - 1) % n]
        nrm = np.array([t[1], -t[0]])
        nx.append(nrm / max(np.linalg.norm(nrm), 1e-30))
    Q = P + d * np.asarray(nx)
    return fit_profile(Q, closed=True, h=h)


class ExtrusionTerm(TermFamily):
    """extrusion(origin, u, v, w, profile, depth): prism of a closed 2-D profile along w."""
    name = "extrusion"
    planar = False

    def propose(self, region: Region) -> list[Candidate]:
        from terms.primitives import _normal_frame, _pca_frame
        P, N, w = region.samples()
        dirs = []
        nf = _normal_frame(N, w)
        if nf is not None:
            dirs += [nf[:, i] for i in range(3)]
        pf = _pca_frame(P)
        dirs += [pf[:, 2], pf[:, 1], pf[:, 0]]
        out, seen = [], []
        for d in dirs:
            d = d / np.linalg.norm(d)
            d = d if d[int(np.argmax(np.abs(d)))] >= 0 else -d
            if any(abs(d @ s) > 0.995 for s in seen):
                continue
            seen.append(d)
            cos = np.abs(N @ d)
            cap = float(w[cos > CAP_COS].sum()) / max(float(w.sum()), 1e-12)
            side = float(w[cos < SIDE_COS].sum()) / max(float(w.sum()), 1e-12)
            if self.planar:
                if cap < 0.8:
                    continue
            elif cap < 0.05 or side < 0.05 or cap + side < 0.8:
                continue
            out.append(Candidate(self.name, {"w": [float(x) for x in d]}))
        return out

    def _cap_loop(self, region: Region, d: np.ndarray, z_end: float, top: bool) -> np.ndarray | None:
        area, fn = region.face_area_normal()
        cen = region.V[region.F].mean(1)
        sgn = 1.0 if top else -1.0
        tol = max(3 * region.h, 0.02 * region.diag)
        cap = (fn @ d * sgn > CAP_COS) & (np.abs(cen @ d - z_end) < tol)
        if self.planar:
            cap = np.abs(fn @ d) > CAP_COS
        if cap.sum() < 2:
            return None
        lab = _face_components(region.F, cap)
        best = np.argmax(np.bincount(lab[cap], weights=area[cap]))
        loops = _boundary_loops(region.F[lab == best])
        if not loops:
            return None
        u, v = _frame(d)
        rings = []
        for cyc in loops:
            Q = region.V[cyc]
            p2 = np.column_stack([Q @ u, Q @ v])
            rings.append((abs(_signed_area(p2)), p2))
        rings.sort(key=lambda x: -x[0])
        p2 = rings[0][1]
        return p2 if _signed_area(p2) > 0 else p2[::-1]

    def fit(self, cand: Candidate, region: Region) -> Fit:
        P, N, w = region.samples()
        h = region.h
        d = np.asarray(cand.params["w"], float)
        d /= np.linalg.norm(d)
        if self.planar and float((w[:, None] * N).sum(0) @ d) < 0:
            d = -d
        if not self.planar:
            # refine the axis on the caps (FYM-FS1b): a proposal from the normal / PCA frame can be a few degrees off,
            # which tilts a long extrusion by many h; the weighted mean of the cap normals (top minus bottom) is the axis
            for _ in range(2):
                c = N @ d
                top, bot = c > CAP_COS, c < -CAP_COS
                if top.sum() < 8 or bot.sum() < 8 or w[top].sum() <= 1e-12 or w[bot].sum() <= 1e-12:
                    break
                m = (w[top, None] * N[top]).sum(0) / w[top].sum() - (w[bot, None] * N[bot]).sum(0) / w[bot].sum()
                if np.linalg.norm(m) < 1e-9:
                    break
                d = m / np.linalg.norm(m)
        z = P @ d
        cosn = N @ d
        top_s, bot_s = cosn > CAP_COS, cosn < -CAP_COS
        if self.planar:
            z0 = z1 = float(np.median(z))
        else:
            if top_s.sum() < 8 or bot_s.sum() < 8:
                return Fit(self.name, {}, float("inf"), {})
            z1 = float(np.median(z[top_s]))
            z0 = float(np.median(z[bot_s]))
            # an extrusion has FLAT caps: cap samples spread along the axis are a curved surface seen from the side
            # (a T-pipe's sides), not a cap (FYM-FS1b)
            if max(_mad(z[top_s]), _mad(z[bot_s])) > max(CAP_FLAT_H * h, CAP_FLAT_DIAG * region.diag):
                return Fit(self.name, {}, float("inf"), {})
            if z1 - z0 <= 2 * h:
                return Fit(self.name, {}, float("inf"), {})
        loop = self._cap_loop(region, d, z1, True) if not self.planar else self._cap_loop(region, d, z1, True)
        if loop is None or len(loop) < 3:
            return Fit(self.name, {}, float("inf"), {})
        pieces = fit_profile(loop, closed=True, h=h)
        u, v = _frame(d)
        if not self.planar:
            # offset the profile so the side samples sit on it (a cap loop on a rounded crease is inset)
            side = np.abs(cosn) < SIDE_COS
            if side.sum() >= 8:
                prof = sample_profile(pieces, 0.25 * h, closed=True)
                X = np.column_stack([P[side] @ u, P[side] @ v])
                inside = _point_in_poly(X, prof)
                dd = _dist_to_poly(X, prof)
                sd = np.where(inside, -dd, dd)
                off = float(np.median(sd))
                if abs(off) > 0.25 * h:
                    pieces = _offset_profile(pieces, off, h)
        params = {"u": u.tolist(), "v": v.tolist(), "w": d.tolist(), "z0": z0, "z1": z1, "profile": pieces}
        return self.scored(params, region)

    def emit(self, params: dict[str, Any], level: Level) -> Emission:
        u, v, d = (np.asarray(params[k], float) for k in ("u", "v", "w"))
        z0, z1 = float(params["z0"]), float(params["z1"])
        tol = CHORD_FRAC * level.resolution
        prof = sample_profile(params["profile"], tol, closed=True)
        dropped = []
        n_full = len(sample_profile(params["profile"], 1e-9, closed=True))
        if len(prof) < n_full:
            dropped.append(f"profile {n_full} -> {len(prof)} points (detail under {tol:.4g} dropped)")
        if _signed_area(prof) < 0:
            prof = prof[::-1]
        n = len(prof)
        cap = ear_clip(prof)
        to3 = lambda Q, zz: Q[:, :1] * u + Q[:, 1:2] * v + zz * d  # noqa: E731
        if self.planar:
            V = to3(prof, z1)
            F = cap
        else:
            V = np.vstack([to3(prof, z0), to3(prof, z1)])
            F = [cap[:, [0, 2, 1]], cap + n]
            side = []
            for i in range(n):
                j = (i + 1) % n
                side += [[i, j, n + j], [i, n + j, n + i]]
            F = _orient_closed(V, np.vstack(F + [np.asarray(side, np.int64)]))
        loops = [{"id": f"cap{k}", "points": np.round(to3(prof, zz), 6).tolist(), "keep": "exact", "extra_loops": 0,
                  "source": "auto"} for k, zz in ((1, z1),) + (() if self.planar else ((0, z0),))]
        strokes = [] if self.planar else [
            {"id": f"edge{i}", "kind": "feature", "points": np.round(np.vstack([to3(prof[i:i + 1], z0),
                                                                                to3(prof[i:i + 1], z1)]), 6).tolist(),
             "closed": False, "weight": 1.0, "source": "auto"} for i in range(n)]
        return Emission(V, np.asarray(F, np.int64), strokes, loops, dropped)

    def describe(self, params: dict[str, Any]) -> str:
        wv = params["w"]
        if self.planar:
            return f"planar(n=({wv[0]:.3g}, {wv[1]:.3g}, {wv[2]:.3g}), outline: {profile_describe(params['profile'])})"
        return (f"extrusion(w=({wv[0]:.3g}, {wv[1]:.3g}, {wv[2]:.3g}), depth={params['z1'] - params['z0']:.4g}, "
                f"profile: {profile_describe(params['profile'])})")

    def complexity(self, params: dict[str, Any]) -> int:
        return (4 if self.planar else 5) + profile_nparams(params["profile"], closed=True)


class PlanarTerm(ExtrusionTerm):
    """planar(n, outline): an open one-sided planar patch (only for regions that are open sheets)."""
    name = "planar"
    planar = True

    def propose(self, region: Region) -> list[Candidate]:
        if "has_boundary" not in region._cache:
            region._cache["has_boundary"] = _has_unpaired_directed_edge(region.F)
        if not region._cache["has_boundary"]:
            return []
        return super().propose(region)


def _point_in_poly(X: np.ndarray, poly: np.ndarray) -> np.ndarray:
    inside = np.zeros(len(X), bool)
    x0, y0 = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    px, py = X[:, 0], X[:, 1]
    for a, b, c, dd in zip(x0, y0, x1, y1):
        cond = (b > py) != (dd > py)
        with np.errstate(divide="ignore", invalid="ignore"):
            xi = a + (py - b) * (c - a) / (dd - b)
        inside ^= cond & (px < xi)
    return inside


def _dist_to_poly(X: np.ndarray, poly: np.ndarray) -> np.ndarray:
    A = poly
    B = np.roll(poly, -1, axis=0)
    best = np.full(len(X), np.inf)
    for a, b in zip(A, B):
        ab = b - a
        t = np.clip(((X - a) @ ab) / max(float(ab @ ab), 1e-30), 0, 1)
        best = np.minimum(best, np.linalg.norm(X - (a + t[:, None] * ab), axis=1))
    return best


register(RevolveTerm())
register(ExtrusionTerm())
register(PlanarTerm())
