"""Primitive term families on the term interface (FYM-FS1): box with bevel(r), cylinder, cone (frustum).

Ported from the S1b / S2 spike's analytic specs (box: c, R, half; cyl / cone: c, axis, h0, h1, r / alpha, beta): the
same parameters, now proposed / fitted / emitted per level through `terms.TermFamily`. The sphere is the example
family in terms/__init__.py.

box + bevel: a bevelled cube IS a box with a bevel radius r (rounded-box signed distance, Minkowski sum of the inner box
and a ball of radius r). The fit recovers r by a 1-D search on the rounded-box distance; at a level whose resolution is
above r the term emits the plain box (12 triangles: the bevel falls into shading), at a finer level it emits the bevel
with as many segments per quarter arc as the chord error needs.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.spatial import ConvexHull

from terms import (CHORD_FRAC, Candidate, Emission, Fit, Level, Region, TermFamily, register,
                   segments_for_chord)

COS_CLUSTER = math.cos(math.radians(10.0))
ROBUST_Q = 0.002
HIDDEN_REACH_H = 3.0  # an unsupported (hidden) side / cap of a term on an open sub-region reaches this far (h) inward  # extents from the 0.2 / 99.8 percentiles (a few stray samples must not grow the box)


def _orthonormal(R: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        R[:, 2] *= -1
    return R


def _normal_frame(N: np.ndarray, w: np.ndarray) -> np.ndarray | None:
    """Frame from the dominant normal clusters (|n.d| within 10 deg): d1 = most area, d2 = most area orthogonal to d1."""
    if len(N) < 8:
        return None
    idx = np.linspace(0, len(N) - 1, min(256, len(N))).astype(int)
    D = N[idx]
    score = (np.abs(N @ D.T) > COS_CLUSTER).T @ w
    d1 = D[int(np.argmax(score))]
    orth = np.abs(D @ d1) < math.sin(math.radians(10.0))
    if not orth.any():
        return None
    s2 = np.where(orth, score, -1.0)
    d2 = D[int(np.argmax(s2))]
    d2 = d2 - (d2 @ d1) * d1
    d2 /= max(np.linalg.norm(d2), 1e-12)
    return _orthonormal(np.column_stack([d1, d2, np.cross(d1, d2)]))


def _pca_frame(P: np.ndarray) -> np.ndarray:
    C = np.cov((P - P.mean(0)).T)
    _, vec = np.linalg.eigh(C)
    return _orthonormal(vec[:, ::-1])


def _canon_frame(R: np.ndarray) -> np.ndarray:
    """Deterministic sign / order of a box frame: columns sorted by their dominant world axis, positive there."""
    cols = [R[:, i] * (1 if R[int(np.argmax(np.abs(R[:, i]))), i] >= 0 else -1) for i in range(3)]
    cols.sort(key=lambda c: int(np.argmax(np.abs(c))))
    return _orthonormal(np.column_stack(cols))


def _robust_box(P: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    L = P @ R
    lo, hi = np.quantile(L, ROBUST_Q, axis=0), np.quantile(L, 1 - ROBUST_Q, axis=0)
    return R @ (0.5 * (lo + hi)), 0.5 * (hi - lo)


def _mode_box(P: np.ndarray, N: np.ndarray, w: np.ndarray, R: np.ndarray, h: float) -> tuple[np.ndarray, np.ndarray] | None:
    """Box extents from the DOMINANT face plane per side (FYM-FS1b): the area-weighted mode of p . R_i over samples whose
    normal is within ~25 deg of +-R_i. A boss / step on a face moves the quantile extents but not the mode plane, so a
    fused 'box + boss' first fits the box and leaves the boss to the next term. Sides without samples: quantile."""
    L = P @ R
    C = N @ R
    lo, hi = np.quantile(L, ROBUST_Q, axis=0), np.quantile(L, 1 - ROBUST_Q, axis=0)
    out_lo, out_hi = lo.copy(), hi.copy()
    bw = max(h, 1e-12)
    for i in range(3):
        for sgn, dest in ((1, out_hi), (-1, out_lo)):
            m = C[:, i] * sgn > 0.9
            if w[m].sum() <= 0 or m.sum() < 8:
                continue
            x = L[m, i]
            nb = int(min(4096, max(4, math.ceil((x.max() - x.min()) / bw) + 1)))
            hist, edges = np.histogram(x, bins=nb, range=(float(x.min()) - bw, float(x.max()) + bw), weights=w[m])
            k = int(np.argmax(hist))
            sel = m.copy()
            sel[m] = (x >= edges[max(0, k - 1)]) & (x <= edges[min(nb, k + 2)])
            dest[i] = float(np.average(L[sel, i], weights=np.maximum(w[sel], 1e-12)))
    if np.any(out_hi - out_lo <= 2 * bw):
        return None
    return R @ (0.5 * (out_lo + out_hi)), 0.5 * (out_hi - out_lo)


def rounded_box_sdf(Pl: np.ndarray, half: np.ndarray, r: float) -> np.ndarray:
    q = np.abs(Pl) - (half - r)
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - r


SE_TRIM = 0.75    # superellipse section: residual trimmed to its best 75 % (dent / hidden junction = outliers)
SE_SLICES = 8     # axial slices for the centre-line (bend) estimate
FS8_DEBUG = False
STRIP_MARGIN_DEG = 20.0
ROBUST_MAX_SAMPLES = 4000      # FYM-FS8: the robust section fit's sample cap / evaluation budget / tolerance (scene time)
ROBUST_NFEV_PER_PARAM = 100
ROBUST_TOL = 1e-9
SUPERELLIPSE_BOXLIKE_N = 4.0  # FYM-FS8 (scene only, superellipse path): n >= this is a rounded box, not a cylinder
FS8_BEVEL_STRIPS = True     # FYM-FS8 step 5 (scene mode only): bevel radius from the strip samples
FS8_ROBUST_SECTION = True   # FYM-FS8 (scene mode only): robust joint section + bent-axis fit (_fit_section_robust)
BEND_GAIN = 0.9             # ... the bend is kept when it lowers the robust cost to < 90 %
BEND_MIN_DEG = 2.0          # ... and bends by >= 2 degrees
DENT_K = 2.5                # ... an outlier region: inward residuals < -2.5 robust sigma ...
DENT_GROW_H = 4.0           # ... grown by 4 h, left out of the second round
CAP_MIN_SAMPLES = 20        # ... an end with >= 20 cap samples gives the height by their median axial position


def _extended(region: Region) -> bool:
    """FYM-FS6: the extended parameters (superelliptic cylinder section, per-edge-class box bevel) are proposed only
    when the caller asks for them (region hint "extended"; scene mode). The default search is unchanged."""
    return bool(region.hints and region.hints.get("extended"))


def _golden(f, a: float, b: float, iters: int = 40) -> float:
    g = (math.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    return 0.5 * (a + b)


def _orient_outward(V: np.ndarray, F: np.ndarray, center: np.ndarray) -> np.ndarray:
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    flip = np.einsum("ij,ij->i", n, V[F].mean(1) - center) < 0
    F = F.copy()
    F[flip] = F[flip][:, [0, 2, 1]]
    return F


class BoxTerm(TermFamily):
    """box(c, R, half) with bevel(r) >= 0 (rounded box)."""
    name = "box"

    def propose(self, region: Region) -> list[Candidate]:
        P, N, w = region.samples()
        out, seen = [], []
        for R in (_normal_frame(N, w), _pca_frame(P), np.eye(3)):
            if R is None:
                continue
            R = _canon_frame(R)
            if any(np.allclose(np.abs(R.T @ S), np.eye(3), atol=1e-3) for S in seen):
                continue
            seen.append(R)
            c, half = _robust_box(P, R)
            out.append(Candidate(self.name, {"c": c.tolist(), "R": R.tolist(), "half": half.tolist(), "bevel": 0.0}))
            mb = _mode_box(P, N, w, R, region.h)
            if mb is not None and np.max(np.abs(mb[1] - half)) > 2 * region.h:
                out.append(Candidate(self.name, {"c": mb[0].tolist(), "R": R.tolist(), "half": mb[1].tolist(),
                                                 "bevel": 0.0, "extent": "mode"}))
        return out

    def fit(self, cand: Candidate, region: Region) -> Fit:
        P, _, w = region.samples()
        R = np.asarray(cand.params["R"], float)
        if cand.params.get("extent") == "mode":
            c, half = np.asarray(cand.params["c"], float), np.asarray(cand.params["half"], float).copy()
        else:
            c, half = _robust_box(P, R)
        Pl = (P - c) @ R
        ws = max(float(w.sum()), 1e-12)
        rmax = float(max(half.min(), 0.0))
        obj = lambda r: float((np.abs(rounded_box_sdf(Pl, half, r)) * w).sum() / ws)  # noqa: E731
        r = _golden(obj, 0.0, rmax) if rmax > 0 else 0.0
        for _ in range(2):  # coordinate descent: each half extent, then r again (noise biases the quantile extents)
            for i in range(3):
                def oh(x, i=i):
                    hh = half.copy()
                    hh[i] = x
                    return float((np.abs(rounded_box_sdf(Pl, hh, min(r, hh.min()))) * w).sum() / ws)
                half[i] = _golden(oh, 0.95 * half[i], 1.05 * half[i], 30)
            rmax = float(half.min())
            r = _golden(obj, 0.0, rmax, 30) if rmax > 0 else 0.0
        if obj(0.0) <= obj(r):
            r = 0.0
        edge_class = None
        if _extended(region):
            # FYM-FS6 per-edge-class bevel: only the 4 edges parallel to one axis rounded (radius rv), the 8 others
            # sharp; kept when it beats the all-edges bevel on the same residual
            best = (obj(r), None, 0.0)
            for ax in range(3):
                o = [i for i in range(3) if i != ax]
                rm = float(min(half[o]))
                if rm <= 0:
                    continue
                fv = lambda x, ax=ax: float((np.abs(edge_class_box_sdf(Pl, half, ax, x)) * w).sum() / ws)  # noqa: E731
                rv = _golden(fv, 0.0, rm, 30)
                if fv(rv) < best[0] * 0.98:
                    best = (fv(rv), ax, rv)
            if best[1] is not None:
                edge_class, r = (best[1], best[2]), 0.0
                if FS8_BEVEL_STRIPS:
                    rs = _bevel_radius_on_strips(Pl, region.samples()[1] @ R, w, half, best[1], best[2], region.h)
                    if rs is not None:
                        edge_class = (best[1], rs)
        # a side no sample supports (an open region: the junction with another term) is hidden: reach HIDDEN_REACH_H
        # into the neighbour, so the union has no floating face there (hidden extents are not identifiable; S1b)
        C = region.samples()[1] @ R
        for i in range(3):
            for sgn in (1, -1):
                if not np.any(C[:, i] * sgn > 0.9):
                    half[i] += 0.5 * HIDDEN_REACH_H * region.h
                    c = c + sgn * 0.5 * HIDDEN_REACH_H * region.h * R[:, i]
        p = {"c": [float(x) for x in c], "R": R.tolist(), "half": [float(x) for x in half], "bevel": float(r)}
        if edge_class is not None:
            p.update(bevel_axis=int(edge_class[0]), bevel_v=float(edge_class[1]))
        return self.scored(p, region)

    def emit(self, params: dict[str, Any], level: Level) -> Emission:
        c, R, half = (np.asarray(params[k], float) for k in ("c", "R", "half"))
        r = float(params.get("bevel", 0.0))
        dropped = []
        rv = float(params.get("bevel_v", 0.0))
        if rv > 0:
            em = _emit_edge_class_box(c, R, half, int(params["bevel_axis"]), rv, level)
            if em is not None:
                return em
            dropped.append(f"bevel_v r={rv:.4g} (edges along axis {params['bevel_axis']}): under the level tolerance: plain box")
        r_max = float(np.min(half))
        if r > 0 and r_max <= 1e-12:
            dropped.append(f"bevel r={r:.4g}: degenerate half-extent {r_max:.4g}: plain box")
            r = 0.0
        elif r > r_max:
            r = r_max
        # dropping a bevel of radius r moves the surface by its sagitta r (1 - 1/sqrt 2): drop it when that is under the
        # level's chord tolerance (the same tolerance that sets every curved term's segment count)
        if 0 < r and r * (1 - 1 / math.sqrt(2)) < CHORD_FRAC * level.resolution:
            dropped.append(f"bevel r={r:.4g}: sagitta {r * (1 - 1 / math.sqrt(2)):.4g} < level tolerance "
                           f"{CHORD_FRAC * level.resolution:.4g}: plain box")
            r = 0.0
        signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
        Fl = None
        if r > 0:
            k = segments_for_chord(r, math.pi / 2, CHORD_FRAC * level.resolution, k_min=1, k_max=32)
            oct_dirs = []
            for i in range(k + 1):
                for j in range(k + 1 - i):
                    d = np.array([i, j, k - i - j], float)
                    oct_dirs.append(d / np.linalg.norm(d))
            oct_dirs = np.array(oct_dirs)
            inner = half - r
            Vl = np.vstack([s * inner + r * (oct_dirs * s) for s in signs])
            Vl = np.unique(np.round(Vl, 12), axis=0)
            if len(Vl) >= 4:
                try:
                    Fl = ConvexHull(Vl).simplices.astype(np.int64)
                    Fl = _orient_outward(Vl, Fl, np.zeros(3))
                except Exception:  # GLM-R12-8: degenerate / coplanar rounded-box points fall back to plain box
                    Fl = None
            if Fl is None:
                dropped.append(f"bevel r={r:.4g}: degenerate ConvexHull: plain box")
                r = 0.0
        if r <= 0 or Fl is None:
            Vl = signs * half
            Fl = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                           [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]], np.int64)
        V = Vl @ R.T + c
        # guides: the 12 box edges (feature at the plain level; flow along the bevel's centre line when bevelled)
        strokes = []
        e_half = half - (r if r > 0 else 0)
        for ax in range(3):
            o1, o2 = [a for a in range(3) if a != ax]
            for s1 in (-1, 1):
                for s2 in (-1, 1):
                    p0, p1 = np.zeros(3), np.zeros(3)
                    p0[ax], p1[ax] = -e_half[ax], e_half[ax]
                    for p in (p0, p1):
                        p[o1] = s1 * (half[o1] - r + r / math.sqrt(2) if r > 0 else half[o1])
                        p[o2] = s2 * (half[o2] - r + r / math.sqrt(2) if r > 0 else half[o2])
                    strokes.append({"id": f"edge{ax}{'p' if s1 > 0 else 'm'}{'p' if s2 > 0 else 'm'}",
                                    "kind": "flow" if r > 0 else "feature",
                                    "points": np.round(np.vstack([p0, p1]) @ R.T + c, 6).tolist(), "closed": False,
                                    "weight": 1.0, "source": "auto"})
        return Emission(V, Fl, strokes, [], dropped)

    def describe(self, params: dict[str, Any]) -> str:
        c, half = params["c"], params["half"]
        b = params.get("bevel", 0.0)
        bv = params.get("bevel_v", 0.0)
        return (f"box(c=({c[0]:.4g}, {c[1]:.4g}, {c[2]:.4g}), half=({half[0]:.4g}, {half[1]:.4g}, {half[2]:.4g}), R)"
                + (f" with bevel(r={b:.4g})" if b > 0 else "")
                + (f" with bevel(r={bv:.4g}) on the 4 edges along axis {params.get('bevel_axis')}" if bv > 0 else ""))

    def complexity(self, params: dict[str, Any]) -> int:
        return 9 + (1 if params.get("bevel", 0.0) > 0 else 0) + (2 if params.get("bevel_v", 0.0) > 0 else 0)


def _bevel_radius_on_strips(Pl: np.ndarray, Nl: np.ndarray, w: np.ndarray, half: np.ndarray, ax: int, rv0: float,
                            h: float) -> float | None:
    """FYM-FS8 step 5 (scene mode only): the bevel radius fitted on the bevel strips ONLY. A sample is on a strip when
    its normal lies between the two face normals of a corner with a STRIP_MARGIN_DEG margin to both (a flat face's
    noisy normal stays out), its axial component is small, and it sits in that corner's quadrant beyond the inset
    half - rv0 - h. Model per corner: the quarter circle tangent to the two faces AS MEASURED NEXT TO THAT CORNER
    (median offset of each face's own samples within 3 rv0 of the corner: the box's global half extents, biased by
    a junction, do not enter), centre (d - r), residual |x - centre| - r; scipy least_squares on r with the soft-l1
    loss at scale h (the noise allowance: points within ~h count fully, farther ones grow only linearly); r = the
    median over corners. A corner with < 30 strip samples (buried in the union) does not count. None when no
    corner qualifies (the caller keeps the all-sample fit)."""
    from scipy.optimize import least_squares
    o = [i for i in range(3) if i != ax]
    hh = np.asarray(half, float)[o]
    sm = math.sin(math.radians(STRIP_MARGIN_DEG))
    cos_face = math.cos(math.radians(STRIP_MARGIN_DEG))
    radii = []
    for s0 in (-1.0, 1.0):
        for s1 in (-1.0, 1.0):
            sg = np.array([s0, s1])
            Y = Pl[:, o] * sg                                    # corner in the +,+ quadrant
            near = (Y[:, 0] > hh[0] - 3.0 * rv0 - 2.0 * h) & (Y[:, 1] > hh[1] - 3.0 * rv0 - 2.0 * h) & (np.abs(Nl[:, ax]) < 0.3)
            M = Nl[:, o] * sg
            d = []
            for i in range(2):                                   # the two faces' local offsets next to this corner
                f = near & (M[:, i] > cos_face) & (Y[:, 1 - i] < hh[1 - i] - rv0 - h)
                d.append(float(np.median(Y[f, i])) if f.sum() >= 10 else float(hh[i]))
            d = np.asarray(d)
            m = near & (M[:, 0] > sm) & (M[:, 1] > sm) & (Y[:, 0] > d[0] - rv0 - h) & (Y[:, 1] > d[1] - rv0 - h)
            if m.sum() < 30:
                continue
            X = Y[m]

            def res(r, X=X, d=d):
                return np.linalg.norm(X - (d - r[0]), axis=1) - r[0]
            try:
                rr = least_squares(res, [rv0], loss="soft_l1", f_scale=max(h, 1e-9), bounds=([0.0], [float(d.min())]))
            except Exception:
                continue
            if FS8_DEBUG:
                print("FS8 bevel corner", s0, s1, "d", d.round(4), "hh", hh.round(4), "n", int(m.sum()), "r", float(rr.x[0]))
            if rr.x[0] > 0.0:
                radii.append(float(rr.x[0]))
    if not radii:
        return None
    return float(np.median(radii))


def edge_class_box_sdf(Pl: np.ndarray, half: np.ndarray, ax: int, rv: float) -> np.ndarray:
    """Exact SDF of a box whose 4 edges parallel to axis `ax` are rounded with radius rv (an extruded rounded
    rectangle); the other 8 edges are sharp."""
    o = [i for i in range(3) if i != ax]
    rv = float(min(rv, half[o].min()))
    q = np.abs(Pl[:, o]) - (half[o] - rv)
    d2 = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - rv
    dz = np.abs(Pl[:, ax]) - half[ax]
    wv = np.column_stack([d2, dz])
    return np.linalg.norm(np.maximum(wv, 0), axis=1) + np.minimum(wv.max(1), 0)


def _emit_edge_class_box(c, R, half, ax: int, rv: float, level: Level) -> Emission | None:
    """Extruded rounded rectangle; None when the bevel is under the level's tolerance (then: the plain box)."""
    o = [i for i in range(3) if i != ax]
    rv = float(min(rv, half[o].min()))
    if rv <= 0 or rv * (1 - 1 / math.sqrt(2)) < CHORD_FRAC * level.resolution:
        return None
    k = segments_for_chord(rv, math.pi / 2, CHORD_FRAC * level.resolution, k_min=1, k_max=32)
    ring = []
    for s1, s2, a0 in ((1, 1, 0.0), (-1, 1, 0.5 * math.pi), (-1, -1, math.pi), (1, -1, 1.5 * math.pi)):
        cc = np.array([s1 * (half[o[0]] - rv), s2 * (half[o[1]] - rv)])
        for j in range(k + 1):
            t = a0 + j * (0.5 * math.pi) / k
            ring.append(cc + rv * np.array([math.cos(t), math.sin(t)]))
    ring = np.asarray(ring)
    m = len(ring)
    Vl = np.zeros((2 * m + 2, 3))
    for zi, zs in enumerate((-1.0, 1.0)):
        Vl[zi * m:(zi + 1) * m, o[0]] = ring[:, 0]
        Vl[zi * m:(zi + 1) * m, o[1]] = ring[:, 1]
        Vl[zi * m:(zi + 1) * m, ax] = zs * half[ax]
    Vl[2 * m, ax], Vl[2 * m + 1, ax] = -half[ax], half[ax]
    F = []
    for i in range(m):
        j = (i + 1) % m
        F += [[i, j, m + j], [i, m + j, m + i], [2 * m, j, i], [2 * m + 1, m + i, m + j]]
    F = _orient_outward(Vl, np.asarray(F, np.int64), np.zeros(3))
    V = Vl @ R.T + c
    return Emission(V, F, [], [])


class FrustumTerm(TermFamily):
    """cylinder (r0 == r1) or cone / frustum (r0 != r1) along an axis: c + t a, t in [h0, h1], radius linear in t."""

    def __init__(self, name: str, taper: bool):
        self.name = name
        self.taper = taper

    def propose(self, region: Region) -> list[Candidate]:
        P, N, w = region.samples()
        axes = [_pca_frame(P)[:, i] for i in range(3)]
        nf = _normal_frame(N, w)
        if nf is not None:
            axes.append(nf[:, 0])
        out, seen = [], []
        for a in axes:
            a = a / np.linalg.norm(a)
            a = a if a[int(np.argmax(np.abs(a)))] >= 0 else -a
            if any(abs(a @ s) > 0.999 for s in seen):
                continue
            seen.append(a)
            out.append(Candidate(self.name, {"axis": a.tolist()}))
            if not self.taper and _extended(region):
                out.append(Candidate(self.name, {"axis": a.tolist(), "section": "superellipse"}))
        return out

    def fit(self, cand: Candidate, region: Region) -> Fit:
        P, N, w = region.samples()
        a = np.asarray(cand.params["axis"], float)
        for _ in range(3):  # refine the axis: side normals have constant n.a (0 cylinder, sin(half angle) cone)
            side = np.abs(N @ a) < 0.5
            if side.sum() < 10:
                break
            Ns = N[side] - (N[side] * w[side, None]).sum(0) / max(float(w[side].sum()), 1e-12)
            _, vec = np.linalg.eigh((Ns * w[side, None]).T @ Ns)
            a2 = vec[:, 0] * (1 if vec[:, 0] @ a >= 0 else -1)
            if a2 @ a < 0.9:
                break
            a = a2
        u = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
        u /= np.linalg.norm(u)
        v = np.cross(a, u)
        t = P @ a
        side = np.abs(N @ a) < 0.5
        if side.sum() < 10:
            return Fit(self.name, {}, float("inf"), {})
        X = np.column_stack([P[side] @ u, P[side] @ v])
        if cand.params.get("section") == "superellipse":
            ft = self._fit_superellipse(a, u, v, X, P, N, t, region)
            if (SUPERELLIPSE_BOXLIKE_N > 0 and ft.params
                    and float(ft.params.get("exponent", 2.0)) >= SUPERELLIPSE_BOXLIKE_N):
                # FYM-FS8: a section at the square end of the exponent range is a box with rounded vertical edges:
                # the box family (edge-class bevel, k strips) says that; the cylinder does not claim it (v2's
                # bevelled cube was taken as n = 6 once the section fit got robust)
                return Fit(self.name, {}, float("inf"), {"boxlike_superellipse_n": float(ft.params["exponent"])})
            return ft
        # algebraic circle fit of the side samples projected on the plane normal to the axis
        A = np.column_stack([2 * X, np.ones(len(X))])
        sol, *_ = np.linalg.lstsq(A, (X * X).sum(1), rcond=None)
        c2 = sol[:2]
        rho = np.linalg.norm(X - c2, axis=1)
        ts = t[side]
        if self.taper:
            Ab = np.column_stack([ts, np.ones(len(ts))])
            (al, be), *_ = np.linalg.lstsq(Ab, rho, rcond=None)
        else:
            al, be = 0.0, float(np.median(rho))
        h0, h1 = float(np.quantile(t, ROBUST_Q)), float(np.quantile(t, 1 - ROBUST_Q))
        apex_lo = apex_hi = False
        if self.taper and abs(al) > 1e-9:
            t_apex = -be / al
            vt = region.V @ a
            # Near a pointed cone apex, surface area scales as (t_apex - t)^2, so the 99.8 % area quantile cuts ~4-5 %
            # off the tip while no flat cap exists there: extrapolate to t_apex instead of treating the apex as an open
            # junction and overshooting into r < 0 via HIDDEN_REACH_H.
            if al < 0 and not np.any(N @ a > 0.9) and h1 - region.h <= t_apex <= float(vt.max()) + 3.0 * region.h:
                h1, apex_hi = float(t_apex), True
            elif al > 0 and not np.any(N @ a < -0.9) and float(vt.min()) - 3.0 * region.h <= t_apex <= h0 + region.h:
                h0, apex_lo = float(t_apex), True
        # an end without cap samples is hidden (junction with another term): reach into it (see BoxTerm.fit)
        if not apex_lo and not np.any(N @ a < -0.9):
            h0 -= HIDDEN_REACH_H * region.h
        if not apex_hi and not np.any(N @ a > 0.9):
            h1 += HIDDEN_REACH_H * region.h
        r0, r1 = al * h0 + be, al * h1 + be
        if max(r0, r1) <= 1e-9 or min(r0, r1) < -2.0 * region.h or h1 - h0 <= 0:
            return Fit(self.name, {}, float("inf"), {})
        c = c2[0] * u + c2[1] * v
        params = {"c": [float(x) for x in c], "axis": [float(x) for x in a], "h0": h0, "h1": h1,
                  "r0": float(max(r0, 0.0)), "r1": float(max(r1, 0.0))}
        return self.scored(params, region)

    def _fit_superellipse(self, a, u, v, X, P, N, t, region: Region) -> Fit:
        """FYM-FS6: elliptic / superelliptic section |x/A|^n + |y/B|^n = 1 (Barr 1981 superquadric cross-section; a
        squashed cylinder is n = 2, A != B). Orientation from the PCA of the side samples, centre and semi-axes from an
        axis-aligned algebraic conic fit in that frame, then n, A, B by golden-section coordinate descent on the mean
        radial residual. A dent or a light bend stays in the noise allowance."""
        ctr = X.mean(0)
        _, vec = np.linalg.eigh(np.cov((X - ctr).T))
        e1 = vec[:, 1]
        e2 = np.array([-e1[1], e1[0]])
        Y = np.column_stack([(X - ctr) @ e1, (X - ctr) @ e2])
        M = np.column_stack([Y[:, 0] ** 2, Y[:, 1] ** 2, Y[:, 0], Y[:, 1]])
        try:
            (qa, qb, qc, qd), *_ = np.linalg.lstsq(M, np.ones(len(Y)), rcond=None)
        except np.linalg.LinAlgError:
            return Fit(self.name, {}, float("inf"), {})
        if qa <= 0 or qb <= 0:
            return Fit(self.name, {}, float("inf"), {})
        x0, y0 = -qc / (2 * qa), -qd / (2 * qb)
        k = 1 + qc * qc / (4 * qa) + qd * qd / (4 * qb)
        if k <= 0:
            return Fit(self.name, {}, float("inf"), {})
        A, B = math.sqrt(k / qa), math.sqrt(k / qb)
        Z = Y - [x0, y0]

        ts = t - float(np.median(t))
        tside = ts[np.abs(N @ a) < 0.5] if len(ts) == len(N) else ts
        tside = tside[:len(Z)]

        def rad(Zc, A_, B_, n_):
            return (np.abs(Zc[:, 0] / A_) ** n_ + np.abs(Zc[:, 1] / B_) ** n_) ** (1.0 / n_)

        def resid(A_, B_, n_, Zc=None):
            # trimmed mean (best SE_TRIM of the samples): a dent / a hidden junction is an outlier, not the section
            g = np.abs(rad(Z if Zc is None else Zc, A_, B_, n_) - 1.0)
            k = max(8, int(SE_TRIM * len(g)))
            return float(np.mean(np.partition(g, k - 1)[:k])) * 0.5 * (A_ + B_)

        if FS8_ROBUST_SECTION:
            return self._fit_section_robust(a, u, v, e1, e2, ctr, x0, y0, A, B, Y, tside, P, N, t, region)
        n = 2.0
        for _ in range(3):
            n = _golden(lambda x: resid(A, B, x), 1.5, 6.0, 30)
            A = _golden(lambda x: resid(x, B, n), 0.85 * A, 1.15 * A, 30)
            B = _golden(lambda x: resid(A, x, n), 0.85 * B, 1.15 * B, 30)
        if abs(n - 2.0) < 0.15:
            n = 2.0
        # bend (small-angle form of Barr's 1984 bend): the section centre drifts quadratically along the axis; per
        # axial slice the centre offset is fitted (coordinate descent, same trimmed residual), then o(t) = q1 t + q2 t^2
        bend = None
        if len(tside) == len(Z) and len(Z) >= 200:
            edges = np.quantile(tside, np.linspace(0, 1, SE_SLICES + 1))
            tc, off = [], []
            for k in range(SE_SLICES):
                m = (tside >= edges[k]) & (tside <= edges[k + 1])
                if m.sum() < 30:
                    continue
                Zk = Z[m]
                dx = dy = 0.0
                for _ in range(2):
                    dx = _golden(lambda x: resid(A, B, n, Zk - [x, dy]), -0.2 * A, 0.2 * A, 25)
                    dy = _golden(lambda y: resid(A, B, n, Zk - [dx, y]), -0.2 * B, 0.2 * B, 25)
                tc.append(float(np.mean(tside[m])))
                off.append((dx, dy))
            if len(tc) >= 4:
                tc, off = np.asarray(tc), np.asarray(off)
                M = np.column_stack([np.ones(len(tc)), tc, tc * tc])
                q, *_ = np.linalg.lstsq(M, off, rcond=None)
                Zb = Z - (q[0] + np.outer(tside, q[1]) + np.outer(tside * tside, q[2]))
                if resid(A, B, n, Zb) < 0.9 * resid(A, B, n):
                    bend = q
                    Z = Zb
                    A = _golden(lambda x: resid(x, B, n), 0.9 * A, 1.1 * A, 30)
                    B = _golden(lambda x: resid(A, x, n), 0.9 * B, 1.1 * B, 30)
        c2 = ctr + x0 * e1 + y0 * e2
        h0, h1 = float(np.quantile(t, ROBUST_Q)), float(np.quantile(t, 1 - ROBUST_Q))
        if not np.any(N @ a < -0.9):
            h0 -= HIDDEN_REACH_H * region.h
        if not np.any(N @ a > 0.9):
            h1 += HIDDEN_REACH_H * region.h
        c = c2[0] * u + c2[1] * v
        e1w = e1[0] * u + e1[1] * v
        params = {"c": [float(x) for x in c], "axis": [float(x) for x in a], "h0": h0, "h1": h1,
                  "r0": float(0.5 * (A + B)), "r1": float(0.5 * (A + B)), "section": "superellipse",
                  "semi_axes": [float(A), float(B)], "section_u": [float(x) for x in e1w], "exponent": float(n)}
        if bend is not None:
            tm = float(np.median(t))
            # centre-line offset (section frame e1, e2) = q0 + q1 (t - tm) + q2 (t - tm)^2
            params["centreline"] = {"t_mid": tm, "q": [[float(x) for x in row] for row in bend]}
            L = h1 - h0
            kap = 2.0 * float(np.linalg.norm(bend[2]))
            params["bend_deg"] = float(np.degrees(kap * L))
        return self.scored(params, region)

    def _fit_section_robust(self, a, u, v, e1, e2, ctr, x0, y0, A, B, Y, tside, P, N, t, region: Region) -> Fit:
        """FYM-FS8 (scene mode only, like every superellipse fit): ONE robust joint fit of the section and the bent
        axis on the visible side wall. Model: a sample at axial position t lies on the superellipse
        |x/A|^n + |y/B|^n = 1 (Barr 1981) in a frame rotated by theta and centred on the centre line
        o(t) = o0 + q1 t + q2 t^2 (the small-angle form of Barr's 1984 bend: a circular arc of curvature 2 |q2|);
        residual = radial deviation x mean semi-axis; solved by scipy.optimize.least_squares with the Cauchy loss
        (scale = h): a dent and a junction band are outlier REGIONS, they get weight ~ 1 / r^2 instead of biasing the
        section (FS6's trimmed descent fitted n, A, B one at a time and the bend per slice: biased by both). The
        caps give the height: the median axial position of each end's cap samples (a bent cap tilts, its extreme
        samples overshoot the axis length). The bend is kept when it lowers the robust cost by BEND_GAIN and is over
        BEND_MIN_DEG; else the straight fit."""
        from scipy.optimize import least_squares
        h = max(float(region.h), 1e-9)
        sel = np.arange(len(Y))
        if len(Y) > ROBUST_MAX_SAMPLES:   # deterministic even subsample: the fit's cost is linear in the samples
            sel = np.linspace(0, len(Y) - 1, ROBUST_MAX_SAMPLES).astype(np.int64)
            Y, tside = Y[sel], tside[sel]
        ts = tside - float(np.median(tside))
        tm = float(np.median(tside))
        Lh = max(float(np.ptp(ts)), 1e-9)

        def _res(p, bend, Y, ts):
            x0_, y0_, th, la, lb, n_ = p[:6]
            q = p[6:10] if bend else np.zeros(4)
            tn = ts / Lh
            oc = np.column_stack([x0_ + q[0] * tn + q[2] * tn * tn, y0_ + q[1] * tn + q[3] * tn * tn])
            Zc = Y - oc
            cth, sth = math.cos(th), math.sin(th)
            zx = cth * Zc[:, 0] + sth * Zc[:, 1]
            zy = -sth * Zc[:, 0] + cth * Zc[:, 1]
            A_, B_ = math.exp(la), math.exp(lb)
            r = (np.abs(zx / A_) ** n_ + np.abs(zy / B_) ** n_ + 1e-30) ** (1.0 / n_)
            return (r - 1.0) * 0.5 * (A_ + B_)

        p0 = np.array([x0, y0, 0.0, math.log(A), math.log(B), 2.0, 0, 0, 0, 0], float)
        lo = [-np.inf, -np.inf, -0.6, -np.inf, -np.inf, 1.5, -np.inf, -np.inf, -np.inf, -np.inf]
        hi = [np.inf, np.inf, 0.6, np.inf, np.inf, 6.0, np.inf, np.inf, np.inf, np.inf]
        fits = {}
        keep = np.ones(len(Y), bool)
        Ps = P[np.abs(N @ a) < 0.5][sel]
        n_out = 0
        for rnd in range(2):          # round 2: the outlier REGION (a dent: inward residuals, spatially coherent) out
            Yk, tk = Y[keep], ts[keep]

            def res_k(p, bend, Yk=Yk, tk=tk):
                return _res(p, bend, Yk, tk)
            fits = {}
            for bend in (False, True):
                k = 10 if bend else 6
                try:
                    r = least_squares(lambda p: res_k(p, bend), p0[:k], bounds=(lo[:k], hi[:k]), loss="cauchy",
                                      f_scale=h, max_nfev=ROBUST_NFEV_PER_PARAM * k, x_scale="jac", ftol=ROBUST_TOL, xtol=ROBUST_TOL,
                                      gtol=ROBUST_TOL)
                except Exception:
                    continue
                fits[bend] = r
                if not bend and rnd == 0:
                    p0[:6] = r.x
            if rnd == 1 or not fits:
                break
            best_b = True if True in fits else False
            rr0 = _res(fits[best_b].x, best_b, Y, ts)
            sig = max(1.4826 * float(np.median(np.abs(rr0 - np.median(rr0)))), 0.25 * h)
            seed = rr0 < -DENT_K * sig
            if seed.sum() < 10:
                break
            from scipy.spatial import cKDTree
            grown = np.zeros(len(Y), bool)
            for i in cKDTree(Ps).query_ball_point(Ps[seed], DENT_GROW_H * h):
                grown[i] = True
            keep = ~(grown | seed)
            n_out = int((~keep).sum())
            if keep.sum() < 0.5 * len(Y):
                keep = np.ones(len(Y), bool)
                n_out = 0
                break
            p0[:len(fits[best_b].x)] = fits[best_b].x
        if False not in fits:
            return Fit(self.name, {}, float("inf"), {})
        use_bend = False
        if True in fits:
            qb = fits[True].x[6:10] / np.array([Lh, Lh, Lh * Lh, Lh * Lh])
            kap = 2.0 * float(np.hypot(qb[2], qb[3]))
            bend_deg = math.degrees(kap * Lh)
            use_bend = fits[True].cost < BEND_GAIN * fits[False].cost and bend_deg >= BEND_MIN_DEG
            if FS8_DEBUG:
                print("FS8 section fit: cost straight", fits[False].cost, "bent", fits[True].cost, "bend_deg", bend_deg,
                      "q", qb, "status", fits[True].status, fits[True].nfev)
        rr = fits[use_bend]
        x0_, y0_, th, la, lb, n_ = rr.x[:6]
        A_, B_ = math.exp(la), math.exp(lb)
        if abs(n_ - 2.0) < 0.15:
            n_ = 2.0
        cth, sth = math.cos(th), math.sin(th)
        f1 = cth * e1 + sth * e2                        # section axes in the (u, v) plane coordinates
        f2 = -sth * e1 + cth * e2
        c2 = ctr + x0_ * e1 + y0_ * e2
        cap_lo, cap_hi = N @ a < -0.9, N @ a > 0.9
        h0 = float(np.median(t[cap_lo])) if cap_lo.sum() >= CAP_MIN_SAMPLES else float(np.quantile(t, ROBUST_Q))
        h1 = float(np.median(t[cap_hi])) if cap_hi.sum() >= CAP_MIN_SAMPLES else float(np.quantile(t, 1 - ROBUST_Q))
        if cap_lo.sum() < CAP_MIN_SAMPLES and not np.any(cap_lo):
            h0 -= HIDDEN_REACH_H * region.h
        if cap_hi.sum() < CAP_MIN_SAMPLES and not np.any(cap_hi):
            h1 += HIDDEN_REACH_H * region.h
        c = c2[0] * u + c2[1] * v
        e1w = f1[0] * u + f1[1] * v
        params = {"c": [float(x) for x in c], "axis": [float(x) for x in a], "h0": h0, "h1": h1,
                  "r0": float(0.5 * (A_ + B_)), "r1": float(0.5 * (A_ + B_)), "section": "superellipse",
                  "semi_axes": [float(A_), float(B_)], "section_u": [float(x) for x in e1w], "exponent": float(n_),
                  "fit": "robust joint (Cauchy) section + bent axis (FYM-FS8)", "outlier_region_samples": n_out}
        if use_bend:
            qb = rr.x[6:10] / np.array([Lh, Lh, Lh * Lh, Lh * Lh])
            # offsets in the (e1, e2) frame -> the section frame (f1, f2); t measured from tm
            R2 = np.array([[cth, sth], [-sth, cth]])
            q1 = R2 @ qb[[0, 1]]
            q2 = R2 @ qb[[2, 3]]
            params["centreline"] = {"t_mid": tm, "q": [[0.0, 0.0], [float(q1[0]), float(q1[1])],
                                                       [float(q2[0]), float(q2[1])]]}
            params["bend_deg"] = float(math.degrees(2.0 * float(np.hypot(*q2)) * (h1 - h0)))
        return self.scored(params, region)

    def emit(self, params: dict[str, Any], level: Level) -> Emission:
        c, a = np.asarray(params["c"], float), np.asarray(params["axis"], float)
        h0, h1, r0, r1 = (float(params[k]) for k in ("h0", "h1", "r0", "r1"))
        if params.get("section") == "superellipse":
            return self._emit_superellipse(params, level)
        u = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
        u /= np.linalg.norm(u)
        v = np.cross(a, u)
        n = segments_for_chord(max(r0, r1), 2 * math.pi, CHORD_FRAC * level.resolution, k_min=6)
        ph = np.arange(n) * 2 * math.pi / n
        ring = np.outer(np.cos(ph), u) + np.outer(np.sin(ph), v)
        eps = 1e-9 * max(r0, r1, 1.0)
        if r0 <= eps and r1 > eps:
            rim1 = c + h1 * a + r1 * ring
            V = np.vstack([rim1, c + h0 * a, c + h1 * a])
            ap0, b1 = n, n + 1
            F = []
            for i in range(n):
                j = (i + 1) % n
                F += [[ap0, j, i], [b1, i, j]]
            F = _orient_outward(V, np.asarray(F, np.int64), c + (0.25 * h0 + 0.75 * h1) * a)
            loops = [{"id": "rim1", "points": np.round(rim1, 6).tolist(), "keep": "exact", "extra_loops": 0,
                      "source": "auto"}]
            strokes = [{"id": "axis_flow", "kind": "flow",
                        "points": np.round(np.vstack([c + h0 * a, rim1[0]]), 6).tolist(),
                        "closed": False, "weight": 1.0, "source": "auto"}]
            return Emission(V, F, strokes, loops)
        if r1 <= eps and r0 > eps:
            rim0 = c + h0 * a + r0 * ring
            V = np.vstack([rim0, c + h0 * a, c + h1 * a])
            b0, ap1 = n, n + 1
            F = []
            for i in range(n):
                j = (i + 1) % n
                F += [[i, j, ap1], [b0, j, i]]
            F = _orient_outward(V, np.asarray(F, np.int64), c + (0.75 * h0 + 0.25 * h1) * a)
            loops = [{"id": "rim0", "points": np.round(rim0, 6).tolist(), "keep": "exact", "extra_loops": 0,
                      "source": "auto"}]
            strokes = [{"id": "axis_flow", "kind": "flow",
                        "points": np.round(np.vstack([rim0[0], c + h1 * a]), 6).tolist(),
                        "closed": False, "weight": 1.0, "source": "auto"}]
            return Emission(V, F, strokes, loops)
        rims = []
        for hh, rr in ((h0, r0), (h1, r1)):
            rims.append(c + hh * a + rr * ring)
        V = np.vstack([rims[0], rims[1], c + h0 * a, c + h1 * a])
        b0, b1 = 2 * n, 2 * n + 1
        F = []
        for i in range(n):
            j = (i + 1) % n
            F += [[i, j, n + j], [i, n + j, n + i], [b0, j, i], [b1, n + i, n + j]]
        F = _orient_outward(V, np.asarray(F, np.int64), c + 0.5 * (h0 + h1) * a)
        loops = [{"id": f"rim{k}", "points": np.round(rims[k], 6).tolist(), "keep": "exact", "extra_loops": 0,
                  "source": "auto"} for k in (0, 1)]
        strokes = [{"id": "axis_flow", "kind": "flow", "points": np.round(np.vstack([rims[0][0], rims[1][0]]), 6).tolist(),
                    "closed": False, "weight": 1.0, "source": "auto"}]
        return Emission(V, F, strokes, loops)

    def _emit_superellipse(self, params: dict[str, Any], level: Level) -> Emission:
        c, a = np.asarray(params["c"], float), np.asarray(params["axis"], float)
        h0, h1 = float(params["h0"]), float(params["h1"])
        A, B = (float(x) for x in params["semi_axes"])
        n_exp = float(params.get("exponent", 2.0))
        u = np.asarray(params["section_u"], float)
        u = u - (u @ a) * a
        u /= np.linalg.norm(u)
        v = np.cross(a, u)
        # sides: chord rule on the larger semi-axis, a multiple of 4 (so the section has its 4 extremal points)
        n = segments_for_chord(max(A, B), 2 * math.pi, CHORD_FRAC * level.resolution, k_min=4)
        n = int(4 * math.ceil(n / 4))
        ph = np.arange(n) * 2 * math.pi / n
        cs, sn = np.cos(ph), np.sin(ph)
        x = A * np.sign(cs) * np.abs(cs) ** (2.0 / n_exp)
        y = B * np.sign(sn) * np.abs(sn) ** (2.0 / n_exp)
        ring = np.outer(x, u) + np.outer(y, v)
        cl = params.get("centreline")
        if cl:
            # e1 / e2 of the fit = u / v here (section_u is e1 in world)
            q = np.asarray(cl["q"], float)
            tm = float(cl["t_mid"])
            kap = 2.0 * float(np.linalg.norm(q[2]))
            tol = CHORD_FRAC * level.resolution
            n_ax = max(1, int(math.ceil((h1 - h0) * math.sqrt(max(kap, 1e-12) / (8.0 * tol))))) if kap > 0 else 1
            n_ax = min(n_ax, 64)
            ts = np.linspace(h0, h1, n_ax + 1)

            def ctr(tt):
                d = tt - tm
                o = q[0] + q[1] * d + q[2] * d * d
                return c + tt * a + o[0] * u + o[1] * v
        else:
            ts = np.array([h0, h1])

            def ctr(tt):
                return c + tt * a
        rings = [ctr(tt) + ring for tt in ts]
        k = len(rings)
        V = np.vstack(rings + [ctr(h0)[None], ctr(h1)[None]])
        b0, b1 = k * n, k * n + 1
        F = []
        for r in range(k - 1):
            for i in range(n):
                j = (i + 1) % n
                F += [[r * n + i, r * n + j, (r + 1) * n + j], [r * n + i, (r + 1) * n + j, (r + 1) * n + i]]
        for i in range(n):
            j = (i + 1) % n
            F += [[b0, j, i], [b1, (k - 1) * n + i, (k - 1) * n + j]]
        F = np.asarray(F, np.int64)
        # winding: outward = away from the local centre line
        nrm = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        side = F[:, 0] < b0
        cen_ref = np.where(side[:, None], 0.0, 0.0)
        tri_c = V[F].mean(1)
        tproj = (tri_c - c) @ a
        ref = np.array([ctr(float(np.clip(tt, h0, h1))) for tt in tproj])
        out_dir = tri_c - ref
        caps = ~side
        out_dir[caps] = (tri_c[caps] - (c + 0.5 * (h0 + h1) * a)) @ a[:, None] * a[None, :]
        flip = np.einsum("ij,ij->i", nrm, out_dir) < 0
        F[flip] = F[flip][:, [0, 2, 1]]
        del cen_ref
        rims = [rings[0], rings[-1]]
        loops = [{"id": f"rim{k}", "points": np.round(rims[k], 6).tolist(), "keep": "exact", "extra_loops": 0,
                  "source": "auto"} for k in (0, 1)]
        strokes = [{"id": "axis_flow", "kind": "flow", "points": np.round(np.vstack([rims[0][0], rims[1][0]]), 6).tolist(),
                    "closed": False, "weight": 1.0, "source": "auto"}]
        return Emission(V, F, strokes, loops)

    def describe(self, params: dict[str, Any]) -> str:
        a = params["axis"]
        base = (f"axis=({a[0]:.3g}, {a[1]:.3g}, {a[2]:.3g}), t in [{params['h0']:.4g}, {params['h1']:.4g}]")
        if params.get("section") == "superellipse":
            A, B = params["semi_axes"]
            return f"cylinder({base}, section |x/{A:.4g}|^n + |y/{B:.4g}|^n = 1, n={params.get('exponent', 2.0):.3g})"
        if self.taper:
            return f"cone({base}, r {params['r0']:.4g} -> {params['r1']:.4g})"
        return f"cylinder({base}, r={params['r0']:.4g})"

    def complexity(self, params: dict[str, Any]) -> int:
        if params.get("section") == "superellipse":
            return 11
        return 9 if self.taper else 8


register(BoxTerm())
register(FrustumTerm("cylinder", taper=False))
register(FrustumTerm("cone", taper=True))
