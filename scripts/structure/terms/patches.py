"""FYM-FS10: the shape as analytic surface PATCHES bounded by FEATURE CURVES (a boundary representation), and its mesh
at every level drawn from that description (edge loops follow the curves at every level).

Methods (published, named; what is simplified is said):
1. Feature edges: dihedral angle with hysteresis linking (Canny 1986 edge linking, used on meshes by Hubeli & Gross
   2001 'Multiresolution feature extraction for unstructured meshes'): edges above HI_DEG are strong; weaker edges above
   LO_DEG are added only where they CONTINUE a feature chain (turn < LINK_TURN_DEG), so a fading crease stays one OPEN
   curve ending on a face, and the facet edges of a coarse cylinder are not linked.
2. Patches: faces connected across non-feature edges; each region fitted by the simplest analytic surface that passes
   the tolerance (plane, sphere, cylinder, cone, torus: least-squares fits as in Lukacs, Martin & Marshall 1998
   'Faithful least-squares fitting of spheres, cylinders, cones and tori'); a region no single surface fits is split by
   primitive extraction with Schnabel, Wahl & Klein 2007 'Efficient RANSAC' acceptance (distance eps + normal alpha +
   connectivity, largest score first); SIMPLIFIED: candidates come from local fits at farthest-point seeds, not from
   random minimal sets. What is left is a FREE-FORM patch (its own residual; B-spline / ruled surfaces NOT built).
   Mutual constraints, the simple ones of GlobFit (Li et al. 2011): near-parallel planes and axes snapped to a common
   direction, coaxial cylinders / cones / tori share one axis line, near-equal radii made equal.
3. Curves: the chains of input edges between two patches (and sharp chains inside one patch = open creases) split at
   corners (>= 3 patches, chain ends, sharp turns); each fitted as line, circular arc / circle, else cubic B-spline
   (scipy splprep, Dierckx 1993 smoothing spline). Corners where >= 3 planes meet: their exact intersection point.
4. Emission at a level (target edge s from the triangle budget): curves sampled first (line by length, arc with a side
   count that is a multiple of 4 over the full circle, spline by length and turn) and SHARED by both patches (one vertex
   id), so the mesh is welded and watertight by construction. Each analytic patch is meshed in its CONFORMAL coordinates
   (plane: the plane; surfaces of revolution: (theta, psi) Mercator-type coordinates, periodic in theta): a square grid
   of step s (cylinders / cones: strips along the axis, side count = the rims' count) plus the shared boundary samples,
   Delaunay (scipy / Qhull), boundary recovery by splitting the missing curve segment on the curve (conforming
   Delaunay, Ruppert 1995 style, both neighbours see the split), inside by orientation of the boundary; then triangles
   paired to quads (greedy matching on quad quality, best first; NOT Blossom-Quad's minimum-cost perfect matching,
   Remacle et al. 2012, docs/research/FS10_BREP_PATCHES_v01.md step 5). Free-form
   patches: Tutte / Floater 1997 harmonic map to a disc, interior = Poisson-disc subset of the input vertices, the same
   triangulation and pairing. Triangles only where a patch degenerates.

Public entry points: `describe_mesh(V, F)` -> JSON description; `emit_level(desc, budget)` -> mesh + guides + stats;
the term family `brep_patches` (contract of terms/__init__.py) wraps both. Pure numpy + scipy.
"""
from __future__ import annotations

import math
import os
from typing import Any

import numpy as np
from scipy import sparse
from scipy.interpolate import splev, splprep
from scipy.optimize import least_squares
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from scipy.spatial import Delaunay, cKDTree

from . import Candidate, Emission, Fit, Level, Region, TermFamily, common_loss, fit_level, register

HI_DEG = 35.0           # strong feature edge
LO_DEG = 15.0           # weak edge, kept only when it continues a feature chain
LINK_TURN_DEG = 35.0    # a weak edge continues a chain when it turns by less than this
TURN_SPLIT_DEG = 40.0   # a sharp chain is split at a vertex turning by more than this
FIT_TOL_REL = 0.0025    # fit tolerance: max(FIT_TOL_REL x diag, FIT_TOL_H x median edge)
FIT_TOL_H = 0.25
FIT_NRM_DEG = 12.0      # p90 normal deviation allowed for a fit
SNAP_DEG = 2.0          # GlobFit-style snapping of directions
SNAP_R_REL = 0.01       # equal radii within 1 %
MIN_PATCH_FACES = 6
MAX_FITS = 4000         # deterministic work budget of one description (surface fits); beyond it regions are not split
DROP_R_FRAC = 0.5       # level rule: a hole / boss of radius below this x the level's edge length is dropped
CREASE_EXCESS_HI = 8.0  # residual crease inside a patch: dihedral above the fitted surface's own by this (deg) ...
CREASE_EXCESS_LO = 3.0  # ... and linked through edges above this
WRAP_GAP = math.radians(90)   # a surface of revolution whose largest angular gap is below this is meshed periodically
PREFER_SPLIT_MAX = 3    # a region explained by <= this many primitives (rest < 5 %) is split, not read as one extrusion
FREEFORM_DECLINE = 0.5  # the family declines a shape when the free-form share of the area is above this
_DEBUG: set = set()      # patch ids whose triangulation votes are printed (debugging only)
TYPES = ("plane", "sphere", "cylinder", "cone", "torus", "extrusion")
NPARAM = {"plane": 3, "sphere": 4, "cylinder": 5, "cone": 6, "torus": 7, "extrusion": 12, "free": 0}
EXTR_PROFILE_N = 256    # extrusion: the profile curve is stored as this many points (arc-length uniform)
CURVE_NPARAM = {"line": 0, "arc": 3, "circle": 6, "spline": 0}


# ======================================================================== mesh topology

def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-30)


class Topo:
    def __init__(self, V: np.ndarray, F: np.ndarray):
        self.V = np.asarray(V, float)
        self.F = np.asarray(F, np.int64)
        c = np.cross(self.V[self.F[:, 1]] - self.V[self.F[:, 0]], self.V[self.F[:, 2]] - self.V[self.F[:, 0]])
        self.area = 0.5 * np.linalg.norm(c, axis=1)
        self.fn = _unit(c)
        he = np.concatenate([self.F[:, [0, 1]], self.F[:, [1, 2]], self.F[:, [2, 0]]])
        hf = np.tile(np.arange(len(self.F)), 3)
        key = np.sort(he, 1)
        self.E, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.ravel()
        self.ef = -np.ones((len(self.E), 2), np.int64)
        order = np.argsort(inv, kind="stable")
        cnt = np.zeros(len(self.E), np.int64)
        for k in order:
            e = inv[k]
            if cnt[e] < 2:
                self.ef[e, cnt[e]] = hf[k]
            cnt[e] += 1
        self.ecount = cnt
        self.he_dir = {}   # (u, v) directed half-edge -> face
        for k in range(len(he)):
            self.he_dir[(int(he[k, 0]), int(he[k, 1]))] = int(hf[k])
        two = self.ef[:, 1] >= 0
        self.dihedral = np.zeros(len(self.E))
        d = np.einsum("ij,ij->i", self.fn[self.ef[two, 0]], self.fn[self.ef[two, 1]])
        self.dihedral[two] = np.degrees(np.arccos(np.clip(d, -1, 1)))
        self.dihedral[~two] = 180.0
        el = np.linalg.norm(self.V[self.E[:, 0]] - self.V[self.E[:, 1]], axis=1)
        self.h = float(np.median(el)) if len(el) else 1.0
        self.diag = float(np.linalg.norm(self.V.max(0) - self.V.min(0)))
        self.vedges: list[list[int]] = [[] for _ in range(len(self.V))]
        for i, (a, b) in enumerate(self.E):
            self.vedges[a].append(i)
            self.vedges[b].append(i)


# ======================================================================== 1. feature edges

def _hysteresis(T: Topo, strong: np.ndarray, weak: np.ndarray, max_pass: int = 64) -> np.ndarray:
    """Hysteresis linking: weak edges join where they CONTINUE a chain of kept edges (turn < LINK_TURN_DEG)."""
    feat = strong.copy()
    weak = weak & ~strong
    cos_turn = math.cos(math.radians(LINK_TURN_DEG))
    for _ in range(max_pass):
        added = []
        for e in np.flatnonzero(weak & ~feat):
            a, b = T.E[e]
            d = _unit(T.V[b] - T.V[a])
            ok = False
            for v, sgn in ((a, -1.0), (b, 1.0)):
                for f in T.vedges[v]:
                    if f == e or not feat[f]:
                        continue
                    o = T.E[f, 1] if T.E[f, 0] == v else T.E[f, 0]
                    df = _unit(T.V[o] - T.V[v]) * sgn       # continuation direction
                    if float(np.dot(d, -df)) > cos_turn:
                        ok = True
                        break
                if ok:
                    break
            if ok:
                added.append(e)
        if not added:
            break
        feat[np.asarray(added)] = True
    return feat


def detect_feature_edges(T: Topo, hi: float = HI_DEG, lo: float = LO_DEG) -> np.ndarray:
    """Dihedral + hysteresis linking: strong edges, plus weak edges that continue a chain (bounded passes)."""
    return _hysteresis(T, T.dihedral > hi, T.dihedral > lo)


def _residual_creases(T: Topo, patches: list[dict], labels: np.ndarray, min_edges: int = 4) -> np.ndarray:
    """Creases INSIDE a fitted patch (a fading crease): edges whose dihedral exceeds what the patch's own analytic
    surface predicts (angle of its normals at the two face centroids) by CREASE_EXCESS_HI deg (seeds) / _LO deg
    (linked by hysteresis); chains of >= min_edges edges. Coarse CAD facets are explained by their surface and stay."""
    two = T.ef[:, 1] >= 0
    same = two & (labels[T.ef[:, 0]] == labels[np.maximum(T.ef[:, 1], 0)])
    excess = np.zeros(len(T.E))
    cen = T.V[T.F].mean(1)
    for p in patches:
        if p["type"] == "free":
            continue
        e = np.flatnonzero(same & (labels[T.ef[:, 0]] == p["id"]))
        if len(e) == 0:
            continue
        _, n0 = surf_eval(p["type"], p["params"], cen[T.ef[e, 0]])
        _, n1 = surf_eval(p["type"], p["params"], cen[T.ef[e, 1]])
        exp = np.degrees(np.arccos(np.clip(np.abs((n0 * n1).sum(1)), 0, 1)))
        excess[e] = T.dihedral[e] - exp
    cre = _hysteresis(T, excess > CREASE_EXCESS_HI, excess > CREASE_EXCESS_LO)
    # keep chains (edge-connected through shared vertices) with >= min_edges edges
    ids = np.flatnonzero(cre)
    if len(ids) == 0:
        return cre
    vmap = {}
    rows, cols = [], []
    for k, e in enumerate(ids):
        for v in T.E[e]:
            if int(v) in vmap:
                rows.append(k)
                cols.append(vmap[int(v)])
            else:
                vmap[int(v)] = k
    g = sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(ids), len(ids)))
    _, lab = connected_components(g, directed=False)
    cnt = np.bincount(lab)
    out = np.zeros(len(T.E), bool)
    out[ids[cnt[lab] >= min_edges]] = True
    return out


def _face_components(T: Topo, cut: np.ndarray, faces: np.ndarray | None = None) -> np.ndarray:
    """Face labels of components connected across non-cut edges (restricted to `faces` when given; -1 elsewhere)."""
    nF = len(T.F)
    keep = np.ones(nF, bool) if faces is None else np.zeros(nF, bool)
    if faces is not None:
        keep[faces] = True
    m = (T.ef[:, 1] >= 0) & ~cut
    a, b = T.ef[m, 0], T.ef[m, 1]
    s = keep[a] & keep[b]
    g = sparse.coo_matrix((np.ones(int(s.sum())), (a[s], b[s])), shape=(nF, nF))
    _, lab = connected_components(g, directed=False)
    out = -np.ones(nF, np.int64)
    idx = np.flatnonzero(keep)
    _, out[idx] = np.unique(lab[idx], return_inverse=True)
    return out


# ======================================================================== 2. surface fits

def _frame(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = _unit(np.asarray(a, float))
    t = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = _unit(np.cross(a, t))
    return e1, np.cross(a, e1)


def _kasa_circle(xy: np.ndarray) -> tuple[np.ndarray, float]:
    A = np.c_[2 * xy, np.ones(len(xy))]
    b = (xy ** 2).sum(1)
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = sol[:2]
    return c, float(math.sqrt(max(sol[2] + c @ c, 1e-30)))


def surf_eval(typ: str, p: dict, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unsigned distance of P to the surface and the surface's unit normal at the foot point (sign arbitrary)."""
    P = np.asarray(P, float)
    if typ == "plane":
        n = np.asarray(p["n"])
        return np.abs(P @ n - p["d"]), np.tile(n, (len(P), 1))
    if typ == "sphere":
        c = np.asarray(p["c"])
        v = P - c
        r = np.linalg.norm(v, axis=1)
        return np.abs(r - p["r"]), _unit(v)
    if typ == "extrusion":
        d, e1, e2, o = (np.asarray(p[k]) for k in ("a", "e1", "e2", "c"))
        xy = np.c_[(P - o) @ e1, (P - o) @ e2]
        prof = np.asarray(p["profile"])
        dist, j = cKDTree(prof).query(xy)
        # refine on the two neighbouring segments
        best = dist.copy()
        nrm2 = np.zeros((len(P), 2))
        for off in (-1, 0):
            j0 = np.clip(j + off, 0, len(prof) - 2)
            A, B = prof[j0], prof[j0 + 1]
            ab = B - A
            tt = np.clip(((xy - A) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-30), 0, 1)
            q = A + tt[:, None] * ab
            dd = np.linalg.norm(xy - q, axis=1)
            m = dd <= best
            best[m] = dd[m]
            tn = _unit(ab)
            nrm2[m] = np.c_[-tn[m, 1], tn[m, 0]]
        n3 = nrm2[:, :1] * e1[None] + nrm2[:, 1:] * e2[None]
        return best, _unit(n3)
    a = np.asarray(p["a"])
    c = np.asarray(p["c"])
    v = P - c
    t = v @ a
    radial = v - t[:, None] * a
    rho = np.linalg.norm(radial, axis=1)
    er = radial / np.maximum(rho, 1e-30)[:, None]
    if typ == "cylinder":
        return np.abs(rho - p["r"]), er
    if typ == "cone":   # c = apex, a = axis (opening direction), half angle al
        al = p["al"]
        d = rho * math.cos(al) - t * math.sin(al)
        n = _unit(er * math.cos(al) - a[None] * math.sin(al))
        return np.abs(d), n
    if typ == "torus":
        R, r = p["R"], p["r"]
        q = np.c_[rho - R, t]
        dq = np.linalg.norm(q, axis=1)
        qn = q / np.maximum(dq, 1e-30)[:, None]
        n = _unit(er * qn[:, :1] + a[None] * qn[:, 1:2])
        return np.abs(dq - r), n
    raise ValueError(typ)


def _fit_plane(P, N, w):
    c = (P * w[:, None]).sum(0) / w.sum()
    X = (P - c) * np.sqrt(w)[:, None]
    n = np.linalg.svd(X, full_matrices=False)[2][2]
    if (N @ n * w).sum() < 0:
        n = -n
    return {"n": n.tolist(), "d": float(c @ n)}


def _fit_sphere(P, N, w):
    A = np.c_[2 * P, np.ones(len(P))]
    sol, *_ = np.linalg.lstsq(A * np.sqrt(w)[:, None], (P ** 2).sum(1) * np.sqrt(w), rcond=None)
    c = sol[:3]
    r = math.sqrt(max(sol[3] + c @ c, 1e-30))
    return {"c": c.tolist(), "r": r}


def _axis_from_normals(N, w):
    M = (N * w[:, None]).T @ N
    return np.linalg.eigh(M)[1][:, 0]


def _fit_cylinder(P, N, w):
    a = _axis_from_normals(N, w)
    e1, e2 = _frame(a)
    xy = np.c_[P @ e1, P @ e2]
    c2, r = _kasa_circle(xy)
    c = c2[0] * e1 + c2[1] * e2
    x0 = np.r_[a, c, r]

    def res(x):
        aa = _unit(x[:3])
        v = P - x[3:6]
        rho = np.linalg.norm(v - (v @ aa)[:, None] * aa, axis=1)
        return (rho - x[6]) * np.sqrt(w)
    s = least_squares(res, x0, method="lm", max_nfev=200) if len(P) > 8 else None
    x = s.x if s is not None else x0
    a = _unit(x[:3])
    c = x[3:6] - (x[3:6] @ a) * a
    return {"a": a.tolist(), "c": c.tolist(), "r": float(abs(x[6]))}


def _fit_cone(P, N, w):
    # apex: all tangent planes pass through it; axis: normals keep a constant angle with it
    A = N * np.sqrt(w)[:, None]
    b = np.einsum("ij,ij->i", N, P) * np.sqrt(w)
    apex, *_ = np.linalg.lstsq(A, b, rcond=None)
    Nc = N - (N * w[:, None]).sum(0) / w.sum()
    a = np.linalg.eigh((Nc * w[:, None]).T @ Nc)[1][:, 0]
    if ((P - apex) @ a * w).sum() < 0:
        a = -a
    v = P - apex
    t = v @ a
    rho = np.linalg.norm(v - t[:, None] * a, axis=1)
    al = float(np.arctan2((rho * w).sum(), (t * w).sum()))
    x0 = np.r_[apex, a, al]

    def res(x):
        aa = _unit(x[3:6])
        vv = P - x[:3]
        tt = vv @ aa
        rr = np.linalg.norm(vv - tt[:, None] * aa, axis=1)
        return (rr * math.cos(x[6]) - tt * math.sin(x[6])) * np.sqrt(w)
    s = least_squares(res, x0, method="lm", max_nfev=300) if len(P) > 10 else None
    x = s.x if s is not None else x0
    return {"c": x[:3].tolist(), "a": _unit(x[3:6]).tolist(), "al": float(x[6])}


def _fit_torus(P, N, w, diag):
    best = None
    for sgn in (1.0, -1.0):
        for r in np.geomspace(0.004 * diag, 0.5 * diag, 40):
            Q = P - sgn * r * N
            c0 = (Q * w[:, None]).sum(0) / w.sum()
            X = (Q - c0) * np.sqrt(w)[:, None]
            a = np.linalg.svd(X, full_matrices=False)[2][2]
            e1, e2 = _frame(a)
            xy = np.c_[(Q - c0) @ e1, (Q - c0) @ e2]
            c2, R = _kasa_circle(xy)
            c = c0 + c2[0] * e1 + c2[1] * e2
            if R <= r * 1.02:
                continue
            p = {"c": c.tolist(), "a": a.tolist(), "R": float(R), "r": float(r)}
            d, _ = surf_eval("torus", p, P)
            e = float((d ** 2 * w).sum() / w.sum())
            if best is None or e < best[0]:
                best = (e, p)
    if best is None:
        return None
    p = best[1]
    x0 = np.r_[p["c"], p["a"], p["R"], p["r"]]

    def res(x):
        return surf_eval("torus", {"c": x[:3], "a": _unit(x[3:6]), "R": x[6], "r": x[7]}, P)[0] * np.sqrt(w)
    s = least_squares(res, x0, method="trf", max_nfev=60)
    x = s.x
    if x[6] <= abs(x[7]) * 1.02:
        return None
    return {"c": x[:3].tolist(), "a": _unit(x[3:6]).tolist(), "R": float(x[6]), "r": float(abs(x[7]))}


def _order_curve_2d(xy: np.ndarray) -> np.ndarray:
    """Order a 2D point cloud along the curve it samples: the longest path of its Euclidean minimum spanning tree."""
    from scipy.sparse.csgraph import minimum_spanning_tree, shortest_path
    n = len(xy)
    k = min(10, n - 1)
    d, j = cKDTree(xy).query(xy, k=k + 1)
    rows = np.repeat(np.arange(n), k)
    G = sparse.coo_matrix((d[:, 1:].ravel() + 1e-12, (rows, j[:, 1:].ravel())), shape=(n, n)).tocsr()
    G = G.maximum(G.T)
    mst = minimum_spanning_tree(G)
    mst = mst.maximum(mst.T)
    d0 = shortest_path(mst, indices=0, directed=False)
    a = int(np.argmax(np.where(np.isfinite(d0), d0, -1)))
    da, pred = shortest_path(mst, indices=a, directed=False, return_predecessors=True)
    b = int(np.argmax(np.where(np.isfinite(da), da, -1)))
    path = [b]
    for _ in range(n):
        if path[-1] == a or pred[path[-1]] < 0:
            break
        path.append(int(pred[path[-1]]))
    return np.asarray(path[::-1])


def _fit_extrusion(P, N, w, tol):
    """General cylinder (a profile curve swept along a direction: a developable ruled surface): direction = the
    normals' null direction; profile = smoothing spline through the ordered projection (Dierckx)."""
    a = _axis_from_normals(N, w)
    M = (N * w[:, None]).T @ N
    ev = np.linalg.eigvalsh(M)
    if ev[0] > 0.02 * ev.sum():
        return None
    e1, e2 = _frame(a)
    o = P.mean(0)
    xy = np.c_[(P - o) @ e1, (P - o) @ e2]
    sub = xy[np.unique(np.round(xy / max(tol, 1e-12)).astype(np.int64), axis=0, return_index=True)[1]]
    if len(sub) < 8:
        return None
    if len(sub) > 600:
        sub = sub[np.linspace(0, len(sub) - 1, 600).astype(int)]
    order = _order_curve_2d(sub)
    Q = sub[order]
    if len(Q) < 6:
        return None
    try:
        tck, _ = splprep(Q.T, s=len(Q) * (0.5 * tol) ** 2, k=3, quiet=2)
    except Exception:  # noqa: BLE001
        return None
    uu = np.linspace(0, 1, 4 * EXTR_PROFILE_N)
    prof = np.asarray(splev(uu, tck)).T
    seg = np.linalg.norm(np.diff(prof, axis=0), axis=1)
    cum = np.r_[0, np.cumsum(seg)]
    L = float(cum[-1])
    if L <= 0:
        return None
    su = np.interp(np.linspace(0, L, EXTR_PROFILE_N), cum, uu)
    prof = np.asarray(splev(su, tck)).T
    # extend both ends a little (the patch boundary may sit just past the sampled ends)
    ext = 3 * tol
    t0 = _unit(prof[1] - prof[0])
    t1 = _unit(prof[-1] - prof[-2])
    prof = np.r_[prof[:1] - ext * t0, prof, prof[-1:] + ext * t1]
    return {"a": a.tolist(), "e1": e1.tolist(), "e2": e2.tolist(), "c": o.tolist(), "profile": prof.tolist(),
            "length": L + 2 * ext, "profile_ncoef": int(len(tck[1][0]))}


def _region_points(T: Topo, faces: np.ndarray):
    """Fit samples of a face set: its vertices (on the surface for CAD tessellations) + face centroids; normals = face
    normals (area-averaged at vertices); weights = area."""
    F = T.F[faces]
    vids = np.unique(F)
    vn = np.zeros((len(T.V), 3))
    va = np.zeros(len(T.V))
    for k in range(3):
        np.add.at(vn, F[:, k], T.fn[faces] * T.area[faces, None])
        np.add.at(va, F[:, k], T.area[faces] / 3)
    Pv, Nv, wv = T.V[vids], _unit(vn[vids]), va[vids]
    Pc = T.V[F].mean(1)
    return np.r_[Pv, Pc], np.r_[Nv, T.fn[faces]], np.r_[wv, T.area[faces] / 3] + 1e-30, Pc, T.fn[faces]


_FITS = [0]   # surface fits done by the current describe_mesh (the deterministic work budget)


def fit_surface(typ: str, P, N, w, diag, tol=None):
    _FITS[0] += 1
    try:
        if typ == "extrusion":
            return _fit_extrusion(P, N, w, tol if tol is not None else 0.0025 * diag)
        if typ == "plane":
            return _fit_plane(P, N, w)
        if typ == "sphere":
            return _fit_sphere(P, N, w)
        if typ == "cylinder":
            return _fit_cylinder(P, N, w)
        if typ == "cone":
            return _fit_cone(P, N, w)
        if typ == "torus":
            return _fit_torus(P, N, w, diag)
    except (np.linalg.LinAlgError, ValueError):
        return None
    return None


def _passes(typ, p, Pc, Nc, P, tol, diag) -> tuple[bool, float, float]:
    if p is None:
        return False, float("inf"), 180.0
    d, _ = surf_eval(typ, p, P)
    _, n = surf_eval(typ, p, Pc)
    ang = np.degrees(np.arccos(np.clip(np.abs(np.einsum("ij,ij->i", n, Nc)), 0, 1)))
    d90, a90 = float(np.percentile(d, 90)), float(np.percentile(ang, 90))
    sane = True
    if typ in ("sphere", "cylinder", "torus"):
        sane = p["r"] < 2.0 * diag
    if typ == "cone":
        sane = 0.03 < abs(p["al"]) < (math.pi / 2 - 0.03)
    return bool(sane and d90 <= tol and a90 <= FIT_NRM_DEG), d90, a90


def best_fit(T: Topo, faces: np.ndarray, tol: float, types=TYPES):
    P, N, w, Pc, Nc = _region_points(T, faces)
    for typ in types:
        p = fit_surface(typ, P, N, w, T.diag, tol)
        ok, d90, a90 = _passes(typ, p, Pc, Nc, P, tol, T.diag)
        if ok:
            return typ, p, d90, a90
    return None


def _inliers(T: Topo, typ, p, faces, tol):
    Pc = T.V[T.F[faces]].mean(1)
    d, n = surf_eval(typ, p, Pc)
    dv = np.max(np.stack([surf_eval(typ, p, T.V[T.F[faces][:, k]])[0] for k in range(3)]), axis=0)
    ang = np.degrees(np.arccos(np.clip(np.abs(np.einsum("ij,ij->i", n, T.fn[faces])), 0, 1)))
    return (np.maximum(d, dv) <= tol) & (ang <= FIT_NRM_DEG * 1.5)


def _face_adj(T: Topo, cut: np.ndarray) -> sparse.csr_matrix:
    nF = len(T.F)
    m = (T.ef[:, 1] >= 0) & ~cut
    a, b = T.ef[m, 0], T.ef[m, 1]
    return sparse.coo_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), shape=(nF, nF)).tocsr()


def _split_region(T: Topo, faces: np.ndarray, adj, tol, max_prims: int = 12, types=TYPES):
    """Schnabel-style extraction inside one region: candidates from local fits at seeds, score = area of the
    connected inlier set containing the seed; best first; repeat on the rest."""
    out = []
    rest = np.asarray(faces)
    cent = T.V[T.F].mean(1)
    for _ in range(max_prims):
        if len(rest) < MIN_PATCH_FACES:
            break
        # farthest-point seeds (deterministic)
        rc = cent[rest]
        seeds = [int(np.argmin(np.linalg.norm(rc - rc.mean(0), axis=1)))]
        dmin = np.linalg.norm(rc - rc[seeds[0]], axis=1)
        for _k in range(min(23, len(rest) - 1)):
            j = int(np.argmax(dmin))
            if dmin[j] <= 0:
                break
            seeds.append(j)
            dmin = np.minimum(dmin, np.linalg.norm(rc - rc[j], axis=1))
        inrest = np.zeros(len(T.F), bool)
        inrest[rest] = True
        sub = adj[rest][:, rest]
        best = None
        nmin = max(24, int(0.02 * len(rest)))
        for sj in seeds:
            if best is not None and sj in best[4]:
                continue       # inside the best grown region already: the same primitive again
            # local neighbourhood: BFS rings until >= nmin faces
            ring = {sj}
            frontier = {sj}
            for _r in range(64):
                nxt = set()
                for f in frontier:
                    nxt.update(sub.indices[sub.indptr[f]:sub.indptr[f + 1]].tolist())
                nxt -= ring
                ring |= nxt
                frontier = nxt
                if len(ring) >= nmin or not nxt:
                    break
            loc = rest[np.fromiter(sorted(ring), np.int64)]
            Pl, Nl, wl, Pcl, Ncl = _region_points(T, loc)
            for typ in types:      # every type grows from the seed; the largest explained area wins (Schnabel score)
                p = fit_surface(typ, Pl, Nl, wl, T.diag, tol)
                if p is None or not _passes(typ, p, Pcl, Ncl, Pl, tol, T.diag)[0]:
                    continue
                comp = np.zeros(0, np.int64)
                for _it in range(3):
                    inl = _inliers(T, typ, p, rest, tol)
                    g = sub[inl][:, inl]
                    _, lab = connected_components(g, directed=False)
                    idx = np.flatnonzero(inl)
                    where = np.flatnonzero(idx == sj)
                    if len(where) == 0:
                        comp = np.zeros(0, np.int64)
                        break
                    comp = idx[lab == lab[where[0]]]
                    P, N, w, Pc, Nc = _region_points(T, rest[comp])
                    p2 = fit_surface(typ, P, N, w, T.diag, tol)
                    if p2 is None or not _passes(typ, p2, Pc, Nc, P, tol, T.diag)[0]:
                        break
                    p = p2
                if len(comp) < MIN_PATCH_FACES:
                    continue
                score = float(T.area[rest[comp]].sum()) * (1.0 - 0.02 * NPARAM[typ])
                if best is None or score > best[0] * (1 + 1e-9):
                    best = (score, typ, p, rest[comp], set(comp.tolist()))
        if best is None:
            break
        out.append((best[1], best[2], best[3]))
        keep = np.ones(len(rest), bool)
        keep[np.searchsorted(rest, np.sort(best[3]))] = False
        rest = rest[keep]
    return out, rest


# ======================================================================== GlobFit-style snapping

def _snap(patches: list[dict], tol: float) -> dict[str, int]:
    cs = math.cos(math.radians(SNAP_DEG))
    stats = {"parallel_dirs": 0, "coaxial": 0, "equal_radius": 0}
    dirs = []   # (patch index, key)
    for i, p in enumerate(patches):
        if p["type"] == "plane":
            dirs.append((i, "n"))
        elif p["type"] in ("cylinder", "cone", "torus"):
            dirs.append((i, "a"))
    used = set()
    for k, (i, key) in enumerate(dirs):
        if k in used:
            continue
        d0 = np.asarray(patches[i]["params"][key])
        grp = [(i, key, 1.0)]
        for k2 in range(k + 1, len(dirs)):
            j, key2 = dirs[k2]
            d1 = np.asarray(patches[j]["params"][key2])
            c = float(d0 @ d1)
            if abs(c) >= cs:
                grp.append((j, key2, 1.0 if c > 0 else -1.0))
                used.add(k2)
        if len(grp) > 1:
            m = _unit(sum(s * np.asarray(patches[j]["params"][kk]) for j, kk, s in grp))
            for j, kk, s in grp:
                old = np.asarray(patches[j]["params"][kk])
                patches[j]["params"][kk] = (s * m).tolist()
                if patches[j]["type"] == "plane":
                    pts = np.asarray(patches[j]["_pts"])
                    patches[j]["params"]["d"] = float(np.mean(pts @ (s * m)))
                del old
            stats["parallel_dirs"] += len(grp) - 1
    # coaxial: same direction (after snapping) and axis lines within tol
    ax = [i for i, p in enumerate(patches) if p["type"] in ("cylinder", "cone", "torus")]
    for x, i in enumerate(ax):
        ai, ci = np.asarray(patches[i]["params"]["a"]), np.asarray(patches[i]["params"]["c"])
        for j in ax[x + 1:]:
            aj, cj = np.asarray(patches[j]["params"]["a"]), np.asarray(patches[j]["params"]["c"])
            if abs(ai @ aj) < cs:
                continue
            dv = cj - ci
            off = np.linalg.norm(dv - (dv @ ai) * ai)
            if 0 < off <= tol:
                cj_new = ci + (dv @ ai) * ai
                patches[j]["params"]["c"] = cj_new.tolist()
                stats["coaxial"] += 1
            elif off == 0:
                stats["coaxial"] += 1
    rad = [i for i, p in enumerate(patches) if p["type"] in ("cylinder", "sphere")]
    for x, i in enumerate(rad):
        for j in rad[x + 1:]:
            ri, rj = patches[i]["params"]["r"], patches[j]["params"]["r"]
            if ri != rj and abs(ri - rj) <= SNAP_R_REL * max(ri, rj):
                m = 0.5 * (ri + rj)
                patches[i]["params"]["r"] = patches[j]["params"]["r"] = m
                stats["equal_radius"] += 1
    return stats


# ======================================================================== 3. curves

def _chains(T: Topo, edge_ids: np.ndarray, labels: np.ndarray, sharp: np.ndarray):
    """Split the curve edges into chains between corners. Returns (chains as vertex lists, closed flags, corner set)."""
    ce = set(int(e) for e in edge_ids)
    vdeg: dict[int, list[int]] = {}
    for e in ce:
        a, b = T.E[e]
        vdeg.setdefault(int(a), []).append(e)
        vdeg.setdefault(int(b), []).append(e)
    corners = set()
    for v, es in vdeg.items():
        if len(es) != 2:
            corners.add(v)
            continue
        labs = set()
        for e in es:
            for f in T.ef[e]:
                if f >= 0:
                    labs.add(int(labels[f]))
        pairs = {tuple(sorted({int(labels[f]) for f in T.ef[e] if f >= 0})) for e in es}
        if len(labs) >= 3 or len(pairs) > 1:
            corners.add(v)
            continue
        if all(sharp[e] for e in es):
            o = [T.E[e, 1] if T.E[e, 0] == v else T.E[e, 0] for e in es]
            d0, d1 = _unit(T.V[v] - T.V[o[0]]), _unit(T.V[o[1]] - T.V[v])
            if float(d0 @ d1) < math.cos(math.radians(TURN_SPLIT_DEG)):
                corners.add(v)
    seen = set()
    chains, closed = [], []

    def walk(v0, e0):
        path = [v0]
        e, v = e0, v0
        while True:
            seen.add(e)
            a, b = T.E[e]
            v = int(b) if a == v else int(a)
            path.append(v)
            if v in corners:
                return path, False
            nxt = [x for x in vdeg[v] if x != e and x not in seen]
            if not nxt:
                return path, path[0] == path[-1]
            e = nxt[0]
    for v in sorted(corners):
        for e in sorted(vdeg[v]):
            if e not in seen:
                p, c = walk(v, e)
                chains.append(p)
                closed.append(c)
    for e in sorted(ce):
        if e not in seen:
            v0 = int(T.E[e, 0])
            p, c = walk(v0, e)
            if p[0] != p[-1]:
                p.append(p[0])
            chains.append(p[:-1])
            closed.append(True)
    return chains, closed, corners


def fit_curve(P: np.ndarray, closed: bool, tol: float) -> dict[str, Any]:
    """line / arc / circle / spline within tol (max deviation)."""
    P = np.asarray(P, float)
    if not closed and len(P) >= 2:
        a, b = P[0], P[-1]
        d = b - a
        L = np.linalg.norm(d)
        if L > 0:
            u = d / L
            v = P - a
            dev = np.linalg.norm(v - np.outer(v @ u, u), axis=1).max()
            if dev <= tol:
                return {"type": "line"}
    if len(P) >= 4 or (closed and len(P) >= 3):
        c0 = P.mean(0)
        n = np.linalg.svd(P - c0, full_matrices=False)[2][2]
        if np.abs((P - c0) @ n).max() <= tol:
            e1, e2 = _frame(n)
            xy = np.c_[(P - c0) @ e1, (P - c0) @ e2]
            c2, r = _kasa_circle(xy)
            dev = np.abs(np.linalg.norm(xy - c2, axis=1) - r).max()
            ext = float(np.linalg.norm(P.max(0) - P.min(0)))
            if dev <= tol and r < 50.0 * max(ext, tol):
                ang = np.unwrap(np.arctan2(xy[:, 1] - c2[1], xy[:, 0] - c2[0]))
                c = c0 + c2[0] * e1 + c2[1] * e2
                if closed:
                    s = 1.0 if ang[-1] - ang[0] > 0 else -1.0
                    return {"type": "circle", "c": c.tolist(), "e1": e1.tolist(), "e2": e2.tolist(), "r": float(r),
                            "t0": float(ang[0]), "span": float(s * 2 * math.pi)}
                return {"type": "arc", "c": c.tolist(), "e1": e1.tolist(), "e2": e2.tolist(), "r": float(r),
                        "t0": float(ang[0]), "span": float(ang[-1] - ang[0])}
    Q = np.r_[P, P[:1]] if closed else P
    k = int(min(3, len(Q) - 1))
    if k < 1:
        return {"type": "line"}
    keep = np.r_[True, np.linalg.norm(np.diff(Q, axis=0), axis=1) > 1e-12]
    Q = Q[keep]
    k = int(min(3, len(Q) - 1))
    try:
        tck, _ = splprep(Q.T, s=len(Q) * (0.25 * tol) ** 2, k=k, per=1 if closed and len(Q) > 3 else 0, quiet=2)
    except Exception:   # noqa: BLE001  (dierckx refuses a degenerate chain: polyline spline of degree 1)
        tck, _ = splprep(Q.T, s=0, k=1, quiet=2)
    return {"type": "spline", "t": np.asarray(tck[0]).tolist(), "cc": [np.asarray(x).tolist() for x in tck[1]],
            "k": int(tck[2])}


def curve_point(c: dict, t: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Points of curve c at parameters t in [0, 1] (endpoints exactly at its corners: the residual is blended)."""
    t = np.asarray(t, float)
    g = c["geom"]
    if g["type"] in ("arc", "circle"):
        ang = g["t0"] + t * g["span"]
        X = np.asarray(g["c"]) + g["r"] * (np.outer(np.cos(ang), g["e1"]) + np.outer(np.sin(ang), g["e2"]))
    elif g["type"] == "spline":
        X = np.asarray(splev(t, (np.asarray(g["t"]), [np.asarray(x) for x in g["cc"]], g["k"]))).T
    else:
        X = None
    if c["closed"]:
        if X is None:
            raise ValueError("closed line")
        return X
    A, B = corners[c["a"]], corners[c["b"]]
    if X is None:
        return A[None] + t[:, None] * (B - A)[None]
    X0 = curve_point({**c, "closed": True}, np.array([0.0, 1.0]), corners)
    return X + (1 - t)[:, None] * (A - X0[0])[None] + t[:, None] * (B - X0[1])[None]


def _chord_sides(r: float, tol: float) -> float:
    """Sides of a full circle of radius r whose chord error is <= tol (0 when any side count passes)."""
    if r <= 0 or tol >= r:
        return 0.0
    ang = math.acos(max(-1.0, min(1.0, 1 - tol / r)))
    return min(4096.0, math.pi / ang) if ang > 1e-9 else 4096.0


def curve_samples(c: dict, s: float, chord_tol: float) -> np.ndarray:
    """Parameter values of the curve's samples at target edge s (closed: without the end point)."""
    g = c["geom"]
    if g["type"] in ("arc", "circle"):
        r = g["r"]
        nf = 2 * math.pi * r / max(s, 1e-30)
        nf = max(nf, _chord_sides(r, chord_tol))
        nfull = max(4, 4 * int(math.ceil(nf / 4 - 1e-9)))
        n = nfull if c["closed"] else max(1, int(round(nfull * abs(g["span"]) / (2 * math.pi))))
    elif g["type"] == "spline":
        n = max(1, int(round(c["length"] / max(s, 1e-30))), int(math.ceil(c.get("turn", 0.0) / math.radians(30))))
        if c["closed"]:
            n = max(n, 3)
    else:
        n = max(1, int(round(c["length"] / max(s, 1e-30))))
    if c["closed"]:
        return np.arange(n) / n
    if c.get("a") is not None and c["a"] == c["b"]:
        n = max(n, 3)       # a curve that starts and ends at one corner: at least a triangle
    return np.linspace(0.0, 1.0, n + 1)


# ======================================================================== the description

def describe_mesh(V: np.ndarray, F: np.ndarray, hi: float = HI_DEG, lo: float = LO_DEG,
                  force_type: str | None = None, tol_mul: float = 1.0, min_area: float = 0.0) -> dict[str, Any]:
    """The boundary representation of a triangle mesh: patches + curves + corners (JSON-serialisable).
    `force_type` (tests only): every region is fitted by that one type (mutant 'patch type forced').
    FYM-FS11 coarse rungs: `tol_mul` scales the fit tolerance, regions (between feature edges) smaller than
    `min_area` are not patches of their own: their faces join the neighbour they share most edges with (a fillet, a
    chamfer, a small step or pin is absorbed; the neighbour's surface is drawn across it)."""
    T = Topo(V, F)
    _FITS[0] = 0
    budget_hit: list[int] = []
    tol = max(FIT_TOL_REL * T.diag, FIT_TOL_H * T.h)
    ctol_mul = float(tol_mul)
    feat = detect_feature_edges(T, hi, lo)
    comp = _face_components(T, feat)
    adj = _face_adj(T, feat)
    labels = -np.ones(len(T.F), np.int64)
    patches: list[dict] = []
    types = TYPES if force_type is None else (force_type,)

    def add(typ, p, faces, d90=None):
        pid = len(patches)
        labels[faces] = pid
        Pc = T.V[T.F[faces]].mean(1)
        patches.append({"id": pid, "type": typ, "params": p, "n_faces": int(len(faces)),
                        "area": float(T.area[faces].sum()), "_faces": faces,
                        "_pts": np.unique(T.V[T.F[faces]].reshape(-1, 3), axis=0).tolist() if typ == "plane" else None,
                        "_pc": Pc})
    ncomp = int(comp.max()) + 1 if len(comp) else 0
    small = []
    for k in range(ncomp):
        faces = np.flatnonzero(comp == k)
        if len(faces) < MIN_PATCH_FACES:
            # a coarse CAD tessellation draws a planar face with 1-2 triangles: a planar small region is a plane
            # patch (its sharp edges bound it); anything else is merged into a neighbour below
            inside = np.zeros(len(T.F), bool)
            inside[faces] = True
            bnd = (T.ef[:, 1] >= 0) & (inside[T.ef[:, 0]] ^ inside[np.maximum(T.ef[:, 1], 0)])
            strong_share = float((T.dihedral[bnd] > hi).mean()) if bnd.any() else 0.0
            bfs = best_fit(T, faces, tol, ("plane",)) if "plane" in types and strong_share >= 0.75 else None
            if bfs is not None and T.area[faces].sum() > 1e-6 * T.area.sum():
                add("plane", bfs[1], faces)
            else:
                small.append(faces)
            continue
        prim = tuple(t for t in types if t != "extrusion")
        bf = best_fit(T, faces, tol, prim) if prim else None
        if bf is not None:
            add(bf[0], bf[1], faces)
            continue
        if force_type is not None and force_type != "extrusion":
            add("free", {}, faces)
            continue
        if _FITS[0] > MAX_FITS:      # work budget spent: the region stays free-form (stated in the summary)
            add("free", {}, faces)
            budget_hit.append(int(len(faces)))
            continue
        parts, rest = _split_region(T, faces, adj, tol, types=prim) if prim else ([], faces)
        # CAD reading first: a few primitives that explain the region beat one general extrusion; many small
        # primitives (a faceted sweep) lose to the extrusion when it fits
        a_rest = float(T.area[rest].sum()) if len(rest) else 0.0
        if not (len(parts) <= PREFER_SPLIT_MAX and a_rest <= 0.05 * float(T.area[faces].sum())):
            ex = best_fit(T, faces, tol, ("extrusion",)) if "extrusion" in types else None
            if ex is not None:
                add(ex[0], ex[1], faces)
                continue
        for typ, p, f in parts:
            add(typ, p, np.sort(f))
        if len(rest):
            sub = _face_components(T, feat, rest)
            for j in range(int(sub.max()) + 1):
                fj = np.flatnonzero(sub == j)
                if len(fj) >= MIN_PATCH_FACES:
                    add("free", {}, fj)
                else:
                    small.append(fj)
    # small pieces: merged into the neighbouring patch they share most edges with (bounded passes)
    for _ in range(16):
        left = np.flatnonzero(labels < 0)
        if len(left) == 0:
            break
        changed = False
        for f in left:
            nb = []
            for e in np.flatnonzero((T.ef[:, 0] == f) | (T.ef[:, 1] == f)):
                o = T.ef[e, 1] if T.ef[e, 0] == f else T.ef[e, 0]
                if o >= 0 and labels[o] >= 0:
                    nb.append(int(labels[o]))
            if nb:
                labels[f] = max(set(nb), key=nb.count)
                changed = True
        if not changed:
            break
    if (labels < 0).any():
        add("free", {}, np.flatnonzero(labels < 0))
    _absorb_free(T, patches, labels, feat, tol)
    coarse_ops: list[str] = []
    if min_area > 0:
        coarse_ops = _coarsen_labels(T, patches, labels, tol * ctol_mul, min_area, min(10.0, SNAP_DEG * 2 * ctol_mul))
    for p in patches:
        p["_faces"] = np.flatnonzero(labels == p["id"])
        p["n_faces"] = int(len(p["_faces"]))
        p["area"] = float(T.area[p["_faces"]].sum())
    patches = [p for p in patches if p["n_faces"] > 0]
    remap = {p["id"]: i for i, p in enumerate(patches)}
    for i, p in enumerate(patches):
        p["id"] = i
    labels = np.array([remap.get(int(x), -1) for x in labels])
    snap = _snap(patches, tol)

    # residual creases inside fitted patches (a fading crease ends on a face: an OPEN curve)
    if min_area > 0:       # FYM-FS11 coarse rung: no open creases (a crease inside a patch is detail below it)
        feat = np.zeros_like(feat)
    else:
        crease_in = _residual_creases(T, patches, labels)
        feat = feat | crease_in
    # curve edges: between two patches, or sharp inside one patch (open creases)
    two = T.ef[:, 1] >= 0
    lab0 = np.where(two, labels[T.ef[:, 0]], -1)
    lab1 = np.where(two, labels[np.maximum(T.ef[:, 1], 0)], -1)
    is_curve = two & ((lab0 != lab1) | feat)
    is_curve |= ~two      # open input: its boundary is a curve
    chains, closed, cset = _chains(T, np.flatnonzero(is_curve), labels, feat)
    # drop short dangling sharp chains inside one patch (noise)
    eid = {(int(a), int(b)): i for i, (a, b) in enumerate(T.E)}

    def chain_edges(ch, cl):
        vs = ch + ([ch[0]] if cl else [])
        return [eid[(min(u, v), max(u, v))] for u, v in zip(vs[:-1], vs[1:])]
    corner_ids: dict[int, int] = {}
    curves = []
    ctol_sharp = max(tol, 0.5 * T.h)
    ctol_smooth = max(tol, 1.0 * T.h)
    for ch, cl in zip(chains, closed):
        es = chain_edges(ch, cl)
        pl = sorted({int(labels[f]) for e in es for f in T.ef[e] if f >= 0})
        inside = len(pl) == 1 and two[es].all()
        if inside and len(es) < 3:
            continue
        sharp_share = float(feat[es].mean())
        P = T.V[ch]
        g = fit_curve(P, cl, ctol_sharp if sharp_share > 0.5 else ctol_smooth)
        sides: dict[str, int] = {}
        for p in pl:
            vote = 0
            for (u, v) in zip((ch + ([ch[0]] if cl else []))[:-1], (ch + ([ch[0]] if cl else []))[1:]):
                f = T.he_dir.get((u, v))
                if f is not None and labels[f] == p:
                    vote += 1
                f = T.he_dir.get((v, u))
                if f is not None and labels[f] == p:
                    vote -= 1
            sides[str(p)] = int(np.sign(vote))
        c = {"id": len(curves), "geom": g, "closed": bool(cl), "sharp": bool(sharp_share > 0.5),
             "patches": pl, "sides": sides, "length": float(np.linalg.norm(np.diff(
                 np.r_[P, P[:1]] if cl else P, axis=0), axis=1).sum()), "n_input_edges": len(es),
             "open_crease": bool(inside), "_poly": P}
        d = np.diff(np.r_[P, P[:1]] if cl else P, axis=0)
        d = _unit(d)
        c["turn"] = float(np.arccos(np.clip(np.einsum("ij,ij->i", d[:-1], d[1:]), -1, 1)).sum()) if len(d) > 1 else 0.0
        if not cl:
            for end, v in (("a", ch[0]), ("b", ch[-1])):
                if v not in corner_ids:
                    corner_ids[v] = len(corner_ids)
                c[end] = corner_ids[v]
        else:
            c["a"] = c["b"] = None
        curves.append(c)
    corners = np.zeros((len(corner_ids), 3))
    corner_valence = {}
    for v, i in corner_ids.items():
        corners[i] = T.V[v]
        vl = sorted({int(labels[f]) for e in T.vedges[v] for f in T.ef[e] if f >= 0})
        corner_valence[i] = vl
        planes = [patches[p] for p in vl if patches[p]["type"] == "plane"]
        if len(planes) >= 3:     # exact corner of >= 3 planes (least squares, only when well conditioned)
            A = np.array([p["params"]["n"] for p in planes])
            b = np.array([p["params"]["d"] for p in planes])
            if np.linalg.svd(A, compute_uv=False)[-1] > 0.2:
                x, *_ = np.linalg.lstsq(A, b, rcond=None)
                if np.linalg.norm(x - T.V[v]) <= 3 * tol:
                    corners[i] = x
    corners, curves, merge_stats = _merge_corners_and_curves(corners, curves, 0.1 * T.h)
    if not os.environ.get("FYMESHER_PATCHES_MUTANT_KEEP_SLIVER"):   # test mutant: keep the collapsed sliver patch
        patches, labels = _drop_collapsed(T, patches, curves, labels, set(merge_stats["collapsed_patches"]))
    if ctol_mul > 1.0:     # FYM-FS11 coarse rung: chains split only where >= 3 patches meet
        curves = _join_curves(curves, ctol_sharp * ctol_mul)
    corner_valence = {k: sorted({p for c in curves if not c["closed"] and k in (c["a"], c["b"]) for p in c["patches"]})
                      for k in range(len(corners))}
    # line curves between snapped corners are exact; arcs keep their fit (endpoints blended to the corners)
    # orientation of each analytic map vs the outward normal, and per-patch curve lists
    for p in patches:
        p["curves"] = [c["id"] for c in curves if p["id"] in c["patches"]]
        faces = p["_faces"]
        if p["type"] == "free":
            p["params"] = _freeform_params(T, faces)
        else:
            p["params"]["frame"] = _patch_frame(p, T, faces, curves, corners)
        pc = T.V[T.F[faces]].mean(1)
        p["sample"] = pc[np.linspace(0, len(pc) - 1, min(len(pc), 256)).astype(int)].tolist()
        p["sigma"] = _map_sign(p, T, faces)
        p["param_count"] = NPARAM[p["type"]]
    total = float(T.area.sum())
    an = float(sum(p["area"] for p in patches if p["type"] != "free"))
    desc = {
        "version": 1,
        "input": {"vertices": int(len(T.V)), "faces": int(len(T.F)), "diag": T.diag, "h": T.h, "area": total,
                  "closed": bool((T.ecount == 2).all()), "boundary_edges": int((T.ecount == 1).sum()),
                  "nonmanifold_edges": int((T.ecount > 2).sum())},
        "tolerances": {"fit": tol, "curve_sharp": ctol_sharp, "curve_smooth": ctol_smooth, "hi_deg": hi, "lo_deg": lo},
        "corners": corners.tolist(),
        "corner_patches": {str(k): v for k, v in corner_valence.items()},
        "curves": [{k: v for k, v in c.items() if not k.startswith("_")} for c in curves],
        "patches": [{k: (v if not isinstance(v, np.ndarray) else v.tolist()) for k, v in p.items()
                     if not k.startswith("_")} for p in patches],
        "snap": snap,
        "merged": merge_stats,
        **({"coarsened": coarse_ops} if min_area > 0 else {}),
        "summary": {
            "patches_by_type": {t: sum(1 for p in patches if p["type"] == t) for t in TYPES + ("free",)},
            "curves_by_type": {t: sum(1 for c in curves if c["geom"]["type"] == t)
                               for t in ("line", "arc", "circle", "spline")},
            "corners": int(len(corners)),
            "open_creases": sum(1 for c in curves if c["open_crease"]),
            "analytic_share": an / max(total, 1e-30),
            "free_share": 1.0 - an / max(total, 1e-30),
            "surface_fits": int(_FITS[0]),
            "regions_left_free_by_work_budget": len(budget_hit),
        },
        "face_patch": labels.tolist(),
    }
    return desc


def _absorb_free(T: Topo, patches: list[dict], labels: np.ndarray, feat: np.ndarray, tol: float) -> None:
    """Free-form leftovers of the extraction are absorbed by a neighbouring analytic patch whose surface fits them
    (p90 distance <= 2 tol, normals within 1.5 x the fit angle), smallest first; free neighbours across a smooth edge
    are then merged into one free patch. Edits `labels` in place (bounded passes)."""
    two = T.ef[:, 1] >= 0
    for _ in range(8):
        changed = False
        order = sorted((p for p in patches if p["type"] == "free"), key=lambda p: (labels == p["id"]).sum())
        for p in order:
            faces = np.flatnonzero(labels == p["id"])
            if len(faces) == 0:
                continue
            inp = labels == p["id"]
            m = two & ~feat & (inp[T.ef[:, 0]] ^ inp[np.maximum(T.ef[:, 1], 0)])
            nb = np.unique(np.r_[labels[T.ef[m, 0]], labels[T.ef[m, 1]]])
            nb = [int(x) for x in nb if x != p["id"] and x >= 0]
            best = None
            for q in nb:
                if patches[q]["type"] == "free":
                    continue
                Pc = T.V[T.F[faces]].mean(1)
                d, n = surf_eval(patches[q]["type"], patches[q]["params"], np.r_[Pc, T.V[np.unique(T.F[faces])]])
                ang = np.degrees(np.arccos(np.clip(np.abs(np.einsum("ij,ij->i", n[:len(Pc)], T.fn[faces])), 0, 1)))
                d90, a90 = float(np.percentile(d, 90)), float(np.percentile(ang, 90))
                if d90 <= 2 * tol and a90 <= 1.5 * FIT_NRM_DEG and (best is None or d90 < best[0]):
                    best = (d90, q)
            if best is not None:
                labels[faces] = best[1]
                changed = True
                continue
            for q in nb:
                if patches[q]["type"] == "free" and (labels == q).any():
                    labels[faces] = q
                    changed = True
                    break
        if not changed:
            break


def _merge_corners_and_curves(corners: np.ndarray, curves: list[dict], tol: float):
    """Corners closer than tol are one corner (a tessellation sliver splits a CAD vertex); open curves that collapse
    to a point are dropped; coincident curves (same end corners, same type, within tol) become one curve shared by
    all their patches (a non-manifold input edge stays non-manifold, it is not duplicated)."""
    n = len(corners)
    par = list(range(n))

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    if n > 1:
        for i, j in sorted(cKDTree(corners).query_pairs(tol)):
            a, b = find(i), find(j)
            if a != b:
                par[max(a, b)] = min(a, b)
    roots = sorted({find(i) for i in range(n)})
    rid = {r: k for k, r in enumerate(roots)}
    newc = np.zeros((len(roots), 3))
    cnt = np.zeros(len(roots))
    for i in range(n):
        k = rid[find(i)]
        newc[k] += corners[i]
        cnt[k] += 1
    newc /= np.maximum(cnt, 1)[:, None]
    dropped = merged = 0
    collapsed: set[int] = set()
    out = []
    for c in curves:
        if not c["closed"]:
            c["a"], c["b"] = rid[find(c["a"])], rid[find(c["b"])]
            if c["a"] == c["b"] and (c["geom"]["type"] == "line" or c["length"] <= 4 * tol):
                dropped += 1
                continue
        twin = None
        if not c["closed"]:
            for o in out:
                if o["closed"] or o["geom"]["type"] != c["geom"]["type"] or {o["a"], o["b"]} != {c["a"], c["b"]}:
                    continue
                if abs(o["length"] - c["length"]) > 4 * tol:
                    continue
                Pa, Pb = np.asarray(o["_poly"]), np.asarray(c["_poly"])
                # FYM-FS11: distance to the other chain's SEGMENTS (a long CAD edge has 2 vertices: the vertex-only
                # test missed coincident chains and left zero-area sliver patches on t10k-cord-spool)
                if max(_poly_dist(Pb, Pa).max(), _poly_dist(Pa, Pb).max()) <= 2 * tol + 1e-12:
                    if not (set(o["patches"]) & set(c["patches"])) and not os.environ.get(
                            "FYMESHER_PATCHES_MUTANT_MERGE_DISJOINT"):
                        # FYM-FS11: two coincident chains with NO common patch are two touching walls of a manifold
                        # input (t10k-cord-spool's slot): one merged curve would carry 4 patches (a non-manifold
                        # edge the input does not have). They stay two curves.
                        continue
                    twin = o
                    break
        if twin is not None:
            flip = twin["a"] != c["a"]
            # FYM-FS11 (t10k-cord-spool): a patch on BOTH coincident curves is a sliver narrower than tol (a 0.03 step
            # face between two near-coplanar planes): it collapses to the curve. Kept, it left a curve shared by 3
            # patches and a patch bounded by one open curve -> boundary + non-manifold edges in every emission.
            both = set(twin["patches"]) & set(c["patches"])
            if both == set(twin["patches"]) | set(c["patches"]):
                both = set()          # the same patches on both chains: a duplicate, nothing collapses
            for p, sd in c["sides"].items():
                if p not in twin["sides"]:
                    twin["sides"][p] = -sd if flip else sd
            twin["patches"] = sorted((set(twin["patches"]) | set(c["patches"])) - both)
            for p in both:
                twin["sides"].pop(str(p), None)
                collapsed.add(int(p))
            merged += 1
            continue
        out.append(c)
    for i, c in enumerate(out):
        c["id"] = i
    return newc, out, {"corners_merged": int(n - len(roots)), "point_curves_dropped": dropped,
                       "coincident_curves_merged": merged, "collapsed_patches": sorted(collapsed)}


def _coarsen_labels(T: "Topo", patches: list[dict], labels: np.ndarray, tol: float, min_area: float,
                    max_deg: float = 8.0, max_ops: int = 4096) -> list[str]:
    """FYM-FS11 coarse rung, on the patch labels (curves are then rebuilt from the labels, so the rung stays a
    complete, closed description). Repeated, cheapest first (bounded):
      (1) two adjacent planes within max_deg of each other whose union fits one plane within tol (p90) are merged
          (coplanar faces of a step, a shallow chamfer);
      (2) a patch smaller than min_area whose faces lie within tol (p90) of its adjacent analytic surfaces is
          dissolved: each of its faces joins the ADJACENT analytic patch whose surface is nearest to it (a fillet split along its middle into its two planes = replaced by its chord
          edge; a small pin / hole wall joins the face it stands on).
    Edits labels / patch params in place; returns the operations done."""
    ops: list[str] = []
    two = T.ef[:, 1] >= 0
    E0, E1 = T.ef[two, 0], T.ef[two, 1]
    cache: dict[tuple, tuple] = {}
    for _ in range(max_ops):
        la, lb = labels[E0], labels[E1]
        m = (la != lb) & (la >= 0) & (lb >= 0)
        pairs = {}
        for a, b in zip(la[m], lb[m]):
            k = (int(min(a, b)), int(max(a, b)))
            pairs[k] = pairs.get(k, 0) + 1
        area = np.bincount(labels[labels >= 0], weights=T.area[labels >= 0], minlength=len(patches))
        best = None
        for (a, b) in sorted(pairs):
            if patches[a]["type"] != "plane" or patches[b]["type"] != "plane":
                continue
            na, nb_ = np.asarray(patches[a]["params"]["n"]), np.asarray(patches[b]["params"]["n"])
            if abs(float(na @ nb_)) < math.cos(math.radians(max_deg)):
                continue
            lim = tol
            key = (a, b, round(float(area[a]), 9), round(float(area[b]), 9))
            if key not in cache:
                fa = np.flatnonzero((labels == a) | (labels == b))
                P, N, w, _, _ = _region_points(T, fa)
                pl = _fit_plane(P, N, w)
                cache[key] = (float(np.percentile(np.abs(P @ np.asarray(pl["n"]) - pl["d"]), 90)), pl)
            d90, pl = cache[key]
            if d90 <= lim and (best is None or d90 / lim < best[0]):
                best = (d90 / lim, a, b, pl)
        if best is not None:
            _, a, b, pl = best
            keep, gone = (a, b) if area[a] >= area[b] else (b, a)
            labels[labels == gone] = keep
            patches[keep]["params"] = {k: v for k, v in pl.items()}
            ops.append(f"merge planes {gone}->{keep}")
            continue
        small = [int(p) for p in np.argsort(area, kind="stable") if 0 < area[p] < min_area]
        done = False
        for p in small:
            nbs = sorted({b if a == p else a for (a, b) in pairs if p in (a, b)})
            nbs = [q for q in nbs if patches[q]["type"] != "free" and area[q] > area[p]]
            if not nbs:
                continue
            faces = np.flatnonzero(labels == p)
            Pc = T.V[T.F[faces]].mean(1)
            D = np.stack([surf_eval(patches[q]["type"], patches[q]["params"], Pc)[0] for q in nbs], 1)
            if float(np.percentile(D.min(1), 90)) > tol:   # the neighbours do not draw it within the rung
                continue
            tgt = np.asarray(nbs)[np.argmin(D, axis=1)]
            used = sorted({int(x) for x in tgt})
            pl = [np.asarray(patches[q]["params"]["n"]) for q in used if patches[q]["type"] == "plane"]
            if any(abs(float(a @ b)) > math.cos(math.radians(20.0)) for i, a in enumerate(pl) for b in pl[i + 1:]):
                continue      # two near-parallel planes would have to meet where it was (a plate's side): not a detail
            labels[faces] = tgt
            ops.append(f"dissolve {patches[p]['type']} {p} (area {area[p]:.4g}) into {nbs}")
            done = True
            break
        if not done:
            break
    return ops


def _join_curves(curves: list[dict], ctol: float) -> list[dict]:
    """FYM-FS11 coarse rungs: two open curves that meet at a corner used by nothing else and bound the same patches
    are one curve (absorbed regions leave label boundaries that turn often; a coarse description has no corner there).
    Refitted (line / arc / circle / spline) within ctol; bounded passes."""
    curves = list(curves)
    for _ in range(len(curves) + 1):
        ends: dict[int, list[int]] = {}
        for i, c in enumerate(curves):
            if not c["closed"]:
                ends.setdefault(c["a"], []).append(i)
                if c["b"] != c["a"]:
                    ends.setdefault(c["b"], []).append(i)
        hit = False
        for k in sorted(ends):
            ii = ends[k]
            if len(ii) != 2 or ii[0] == ii[1]:
                continue
            c1, c2 = curves[ii[0]], curves[ii[1]]
            if set(c1["patches"]) != set(c2["patches"]) or c1["open_crease"] != c2["open_crease"]:
                continue
            f1 = c1["b"] != k                     # c1 reversed so that it ends at k
            f2 = c2["a"] != k                     # c2 reversed so that it starts at k
            P1 = np.asarray(c1["_poly"])[::-1] if f1 else np.asarray(c1["_poly"])
            P2 = np.asarray(c2["_poly"])[::-1] if f2 else np.asarray(c2["_poly"])
            a = c1["b"] if f1 else c1["a"]
            b = c2["a"] if f2 else c2["b"]
            P = np.r_[P1, P2[1:]]
            closed = a == b
            if closed:
                P = P[:-1]
            if len(P) < 2:
                continue
            g = fit_curve(P, closed, ctol)
            sides = {q: (-v if f1 else v) for q, v in c1["sides"].items()}
            d = np.diff(np.r_[P, P[:1]] if closed else P, axis=0)
            du = _unit(d)
            nc = {"id": c1["id"], "geom": g, "closed": bool(closed), "sharp": bool(c1["sharp"] or c2["sharp"]),
                  "patches": list(c1["patches"]), "sides": sides,
                  "length": float(np.linalg.norm(d, axis=1).sum()),
                  "n_input_edges": int(c1["n_input_edges"] + c2["n_input_edges"]), "open_crease": c1["open_crease"],
                  "_poly": P, "a": None if closed else a, "b": None if closed else b,
                  "turn": float(np.arccos(np.clip(np.einsum("ij,ij->i", du[:-1], du[1:]), -1, 1)).sum())
                  if len(du) > 1 else 0.0}
            curves = [x for j, x in enumerate(curves) if j not in ii] + [nc]
            hit = True
            break
        if not hit:
            break
    curves.sort(key=lambda c: c["id"])
    for i, c in enumerate(curves):
        c["id"] = i
    return curves


def _poly_dist(Q: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Distance of points Q to the open polyline P (exact point-segment distance)."""
    Q = np.asarray(Q, float)
    P = np.asarray(P, float)
    if len(P) == 1:
        return np.linalg.norm(Q - P[0], axis=1)
    A, B = P[:-1], P[1:]
    AB = B - A
    L2 = np.maximum((AB * AB).sum(1), 1e-300)
    t = np.clip(np.einsum("qsk,sk->qs", Q[:, None, :] - A[None], AB) / L2, 0, 1)
    X = A[None] + t[..., None] * AB[None]
    return np.linalg.norm(Q[:, None, :] - X, axis=2).min(1)


def _drop_collapsed(T: "Topo", patches: list[dict], curves: list[dict], labels: np.ndarray,
                    drop: set[int]) -> tuple[list[dict], np.ndarray]:
    """FYM-FS11: remove patches that collapsed to a curve (see _merge_corners_and_curves): their faces go to the
    neighbouring patch they share most edges with, ids are renumbered in patches, curves (patches, sides) and labels."""
    drop = {d for d in drop if sum(d in c["patches"] for c in curves) <= 1}   # nothing left to bound it
    if not drop:
        return patches, labels
    labels = labels.copy()
    two = T.ef[:, 1] >= 0
    for d in sorted(drop):
        m = labels == d
        e = two & (m[T.ef[:, 0]] ^ m[np.maximum(T.ef[:, 1], 0)])
        nb = np.r_[labels[T.ef[e, 0]], labels[T.ef[e, 1]]]
        nb = nb[(nb != d) & (nb >= 0) & ~np.isin(nb, list(drop))]
        labels[m] = int(np.bincount(nb).argmax()) if len(nb) else -1
    keep = [p for p in patches if p["id"] not in drop]
    remap = {p["id"]: i for i, p in enumerate(keep)}
    for i, p in enumerate(keep):
        p["id"] = i
    for c in curves:
        c["patches"] = sorted(remap[q] for q in c["patches"] if q in remap)
        c["sides"] = {str(remap[int(q)]): v for q, v in c["sides"].items() if int(q) in remap}
    labels = np.array([remap.get(int(x), -1) for x in labels])
    for p in keep:
        p["_faces"] = np.flatnonzero(labels == p["id"])
        p["n_faces"] = int(len(p["_faces"]))
        p["area"] = float(T.area[p["_faces"]].sum())
    return keep, labels


def _patch_frame(p, T, faces, curves, corners) -> dict:
    """Map frame: plane = origin + u direction (the longest line curve on its boundary); revolution = axis + e1."""
    typ, prm = p["type"], p["params"]
    if typ == "plane":
        n = np.asarray(prm["n"])
        best = None
        for c in curves:
            if p["id"] in c["patches"] and c["geom"]["type"] == "line" and not c["closed"]:
                d = corners[c["b"]] - corners[c["a"]]
                d = d - (d @ n) * n
                if best is None or np.linalg.norm(d) > best[0]:
                    best = (float(np.linalg.norm(d)), d, corners[c["a"]])
        if best is None or best[0] <= 0:
            e1 = _frame(n)[0]
            o = T.V[T.F[faces]].mean((0, 1))
        else:
            e1, o = _unit(best[1]), best[2]
        o = o - (o @ n - prm["d"]) * n
        return {"o": o.tolist(), "e1": e1.tolist(), "e2": np.cross(n, e1).tolist()}
    if typ == "extrusion":
        return {"wrap": False}
    c = np.asarray(prm["c"])
    if typ == "sphere":
        m = _unit((T.V[T.F[faces]].mean(1) - c).mean(0))
        a = _frame(m)[0]                     # axis perpendicular to the patch's mean direction: the patch sits at the equator
    else:
        a = np.asarray(prm["a"])
    e1, e2 = _frame(a)
    v = T.V[np.unique(T.F[faces])] - c
    th = np.arctan2(v @ e2, v @ e1)
    ts = np.sort(th)
    gaps = np.diff(np.r_[ts, ts[0] + 2 * math.pi])
    k = int(np.argmax(gaps))
    if gaps[k] < WRAP_GAP:
        return {"a": a.tolist(), "e1": e1.tolist(), "wrap": True}
    # rotate the frame so that the middle of the largest empty angular gap sits at theta = +-pi
    g = ts[k] + gaps[k] / 2
    ang = g - math.pi
    e1n = math.cos(ang) * e1 + math.sin(ang) * e2
    return {"a": a.tolist(), "e1": _unit(e1n).tolist(), "wrap": False}


# ---------------------------------------------------------------- conformal coordinates per patch type

def _torus_psi(phi, R, r):
    k = math.sqrt(max(R * R - r * r, 1e-30))
    return 2 * r / k * np.arctan(math.sqrt((R - r) / (R + r)) * np.tan(phi / 2))


def _torus_phi(psi, R, r):
    k = math.sqrt(max(R * R - r * r, 1e-30))
    return 2 * np.arctan(np.tan(psi * k / (2 * r)) / math.sqrt((R - r) / (R + r)))


def to_uv(p: dict, X: np.ndarray) -> np.ndarray:
    typ, prm = p["type"], p["params"]
    X = np.asarray(X, float)
    if typ == "plane":
        fr = prm["frame"]
        v = X - np.asarray(fr["o"])
        return np.c_[v @ fr["e1"], v @ fr["e2"]]
    if typ == "free":
        return _free_to_uv(prm, X)
    if typ == "extrusion":
        a, e1, e2, o = (np.asarray(prm[k]) for k in ("a", "e1", "e2", "c"))
        xy = np.c_[(X - o) @ e1, (X - o) @ e2]
        prof = np.asarray(prm["profile"])
        cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))]
        _, j = cKDTree(prof).query(xy)
        best = np.full(len(X), np.inf)
        u = np.zeros(len(X))
        for off in (-1, 0):
            j0 = np.clip(j + off, 0, len(prof) - 2)
            A, B = prof[j0], prof[j0 + 1]
            ab = B - A
            tt = np.clip(((xy - A) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-30), 0, 1)
            dd = np.linalg.norm(xy - (A + tt[:, None] * ab), axis=1)
            m = dd <= best
            best[m] = dd[m]
            u[m] = cum[j0[m]] + tt[m] * np.linalg.norm(ab[m], axis=1)
        return np.c_[u, (X - o) @ a]
    fr = prm["frame"]
    a, e1 = np.asarray(fr["a"]), np.asarray(fr["e1"])
    e2 = np.cross(a, e1)
    c = np.asarray(prm["c"])
    v = X - c
    t = v @ a
    th = np.arctan2(v @ e2, v @ e1)
    rho = np.linalg.norm(v - np.outer(t, a), axis=1)
    if typ == "cylinder":
        return np.c_[th, t / prm["r"]]
    if typ == "cone":
        al = prm["al"]
        S = np.maximum(np.hypot(rho, t), 1e-12)
        return np.c_[th, np.log(S) / math.sin(al)]
    if typ == "sphere":
        phi = np.arccos(np.clip(t / np.maximum(np.linalg.norm(v, axis=1), 1e-30), -1, 1))
        return np.c_[th, -np.log(np.tan(np.clip(phi, 1e-6, math.pi - 1e-6) / 2))]
    if typ == "torus":
        phi = np.arctan2(t, rho - prm["R"])
        return np.c_[th, _torus_psi(np.clip(phi, -math.pi + 1e-6, math.pi - 1e-6), prm["R"], prm["r"])]
    raise ValueError(typ)


def from_uv(p: dict, UV: np.ndarray) -> np.ndarray:
    typ, prm = p["type"], p["params"]
    UV = np.asarray(UV, float)
    if typ == "plane":
        fr = prm["frame"]
        return np.asarray(fr["o"]) + np.outer(UV[:, 0], fr["e1"]) + np.outer(UV[:, 1], fr["e2"])
    if typ == "extrusion":
        a, e1, e2, o = (np.asarray(prm[k]) for k in ("a", "e1", "e2", "c"))
        prof = np.asarray(prm["profile"])
        cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))]
        x = np.interp(UV[:, 0], cum, prof[:, 0])
        y = np.interp(UV[:, 0], cum, prof[:, 1])
        return o + np.outer(x, e1) + np.outer(y, e2) + np.outer(UV[:, 1], a)
    fr = prm["frame"]
    a, e1 = np.asarray(fr["a"]), np.asarray(fr["e1"])
    e2 = np.cross(a, e1)
    c = np.asarray(prm["c"])
    th = UV[:, 0]
    er = np.outer(np.cos(th), e1) + np.outer(np.sin(th), e2)
    if typ == "cylinder":
        return c + prm["r"] * er + np.outer(UV[:, 1] * prm["r"], a)
    if typ == "cone":
        al = prm["al"]
        S = np.exp(UV[:, 1] * math.sin(al))
        return c + (S * math.sin(al))[:, None] * er + np.outer(S * math.cos(al), a)
    if typ == "sphere":
        phi = 2 * np.arctan(np.exp(-UV[:, 1]))
        return c + prm["r"] * (np.sin(phi)[:, None] * er + np.outer(np.cos(phi), a))
    if typ == "torus":
        phi = _torus_phi(UV[:, 1], prm["R"], prm["r"])
        return c + (prm["R"] + prm["r"] * np.cos(phi))[:, None] * er + np.outer(prm["r"] * np.sin(phi), a)
    raise ValueError(typ)


def uv_scale(p: dict, UV: np.ndarray) -> np.ndarray:
    """3D length per unit of uv (the conformal factor)."""
    typ, prm = p["type"], p["params"]
    if typ in ("plane", "extrusion"):
        return np.ones(len(UV))
    if typ == "cylinder":
        return np.full(len(UV), prm["r"])
    if typ == "cone":
        al = prm["al"]
        return np.exp(UV[:, 1] * math.sin(al)) * math.sin(al)
    if typ == "sphere":
        phi = 2 * np.arctan(np.exp(-UV[:, 1]))
        return prm["r"] * np.sin(phi)
    if typ == "torus":
        phi = _torus_phi(UV[:, 1], prm["R"], prm["r"])
        return prm["R"] + prm["r"] * np.cos(phi)
    return np.ones(len(UV))


# ---------------------------------------------------------------- free-form patches: harmonic disc map

def _freeform_params(T: Topo, faces: np.ndarray) -> dict:
    F = T.F[faces]
    vids, Fl = np.unique(F, return_inverse=True)
    Fl = Fl.reshape(-1, 3)
    V = T.V[vids]
    nV = len(V)
    he = np.concatenate([Fl[:, [0, 1]], Fl[:, [1, 2]], Fl[:, [2, 0]]])
    key = np.sort(he, 1)
    u, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    bset = set(map(tuple, he[cnt[inv.ravel()] == 1].tolist()))
    nxt = {a: b for a, b in bset}
    loops = []
    seen = set()
    for a in sorted(nxt):
        if a in seen:
            continue
        lp = [a]
        seen.add(a)
        b = nxt[a]
        for _ in range(len(nxt) + 1):
            if b == a or b in seen or b not in nxt:
                break
            lp.append(b)
            seen.add(b)
            b = nxt[b]
        loops.append(lp)
    ok = len(loops) >= 1 and (nV - len(u) + len(Fl)) == 2 - len(loops)   # a disc with holes
    if not ok:
        return {"ok": False, "V": V.tolist(), "F": Fl.tolist()}
    L = [float(np.linalg.norm(np.diff(V[lp + lp[:1]], axis=0), axis=1).sum()) for lp in loops]
    outer = loops[int(np.argmax(L))]
    Ff = [Fl]
    Vx = [V]
    nx = nV
    for lp in loops:     # holes closed with one virtual vertex each (a disc for the Tutte map)
        if lp is outer:
            continue
        Vx.append(V[lp].mean(0, keepdims=True))
        Ff.append(np.array([[lp[(i + 1) % len(lp)], lp[i], nx] for i in range(len(lp))]))
        nx += 1
    Vall = np.concatenate(Vx)
    Fall = np.concatenate(Ff)
    seg = np.linalg.norm(np.diff(Vall[outer + outer[:1]], axis=0), axis=1)
    s = np.r_[0, np.cumsum(seg)[:-1]] / seg.sum()
    UV = np.zeros((nx, 2))
    fixed = np.zeros(nx, bool)
    UV[outer] = np.c_[np.cos(2 * math.pi * s), np.sin(2 * math.pi * s)]
    fixed[outer] = True
    E = np.unique(np.sort(np.concatenate([Fall[:, [0, 1]], Fall[:, [1, 2]], Fall[:, [2, 0]]]), 1), axis=0)
    W = sparse.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(nx, nx)).tocsr()
    deg = np.asarray(W.sum(1)).ravel()
    Lap = (sparse.diags(deg) - W).tocsr()
    free = np.flatnonzero(~fixed)
    if len(free):
        A = Lap[free][:, free]
        B = -Lap[free][:, np.flatnonzero(fixed)] @ UV[fixed]
        UV[free] = np.c_[spsolve(A.tocsc(), B[:, 0]), spsolve(A.tocsc(), B[:, 1])]
    return {"ok": True, "V": V.tolist(), "F": Fl.tolist(), "uv": UV[:nV].tolist()}


def _free_to_uv(prm: dict, X: np.ndarray) -> np.ndarray:
    """uv of points near the free-form patch: closest input triangle (k nearest by centroid) + barycentric uv."""
    from . import _closest_on_tri
    V, F, UV = np.asarray(prm["V"]), np.asarray(prm["F"], np.int64), np.asarray(prm["uv"])
    X = np.asarray(X, float)
    k = min(8, len(F))
    _, J = cKDTree(V[F].mean(1)).query(X, k=k)
    J = np.asarray(J).reshape(len(X), -1)
    best_d = np.full(len(X), np.inf)
    best_q = np.zeros((len(X), 3))
    best_j = np.zeros(len(X), np.int64)
    for col in range(J.shape[1]):
        j = J[:, col]
        q = _closest_on_tri(X, V[F[j, 0]], V[F[j, 1]], V[F[j, 2]])
        d = np.linalg.norm(q - X, axis=1)
        m = d < best_d
        best_d[m], best_q[m], best_j[m] = d[m], q[m], j[m]
    a, b, c = V[F[best_j, 0]], V[F[best_j, 1]], V[F[best_j, 2]]
    v0, v1, v2 = b - a, c - a, best_q - a
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = np.maximum(d00 * d11 - d01 * d01, 1e-30)
    l1 = (d11 * d20 - d01 * d21) / den
    l2 = (d00 * d21 - d01 * d20) / den
    bc = np.c_[1 - l1 - l2, l1, l2]
    return np.einsum("ij,ijk->ik", bc, UV[F[best_j]])


def _map_sign(p: dict, T: Topo, faces: np.ndarray) -> int:
    """+1 when uv triangles that are counter-clockwise in uv face along the outward normal (input winding)."""
    F = T.F[faces[: min(len(faces), 200)]]
    if p["type"] == "free":
        if not p["params"].get("ok"):
            return 1
    votes = 0.0
    for f, n in zip(F, T.fn[faces[: len(F)]]):
        X = T.V[f]
        uv = to_uv(p, X)
        if p["type"] not in ("plane", "free"):
            du = uv[1:, 0] - uv[0, 0]
            uv[1:, 0] = uv[0, 0] + (du + math.pi) % (2 * math.pi) - math.pi
        a2 = (uv[1, 0] - uv[0, 0]) * (uv[2, 1] - uv[0, 1]) - (uv[1, 1] - uv[0, 1]) * (uv[2, 0] - uv[0, 0])
        votes += math.copysign(1.0, a2) if abs(a2) > 0 else 0.0
    return 1 if votes >= 0 else -1


# ======================================================================== 3b. emission at a level

def _periodic(p: dict) -> bool:
    return p["type"] in ("cylinder", "cone", "sphere", "torus") and bool(p["params"]["frame"].get("wrap"))


def _sample_curves(desc: dict, s: float, chord_tol: float, extra: dict[int, list[float]]):
    corners = np.asarray(desc["corners"], float).reshape(-1, 3)
    verts = [corners]
    nv = len(corners)
    cs = []
    ends: dict[tuple[int, int], int] = {}
    for c in desc["curves"]:
        if not c["closed"]:
            k = (min(c["a"], c["b"]), max(c["a"], c["b"]))
            ends[k] = ends.get(k, 0) + 1
    for c in desc["curves"]:
        t = curve_samples(c, s, chord_tol)
        if (not c["closed"] and len(t) <= 2 and ends[(min(c["a"], c["b"]), max(c["a"], c["b"]))] > 1
                and not os.environ.get("FYMESHER_PATCHES_MUTANT_MERGE_DISJOINT")):
            # FYM-FS11: two curves between the same two corners (touching walls) must not share their only edge
            t = np.array([0.0, 0.5, 1.0])
        if extra.get(c["id"]):
            t = np.unique(np.r_[t, extra[c["id"]]])
        X = curve_point(c, t, corners)
        if c["closed"]:
            ids = np.arange(nv, nv + len(t))
            verts.append(X)
            nv += len(t)
            seg = np.c_[ids, np.roll(ids, -1)]
        else:
            mid = X[1:-1]
            ids = np.r_[c["a"], np.arange(nv, nv + len(mid)), c["b"]]
            verts.append(mid)
            nv += len(mid)
            seg = np.c_[ids[:-1], ids[1:]]
        cs.append({"t": t, "ids": ids, "seg": seg})
    return np.concatenate(verts), cs


def _grid_points(p: dict, uvb: np.ndarray, uv_in: np.ndarray, s: float, chord_tol: float, period: bool):
    """Square grid in the patch's conformal coordinates over the patch's uv box."""
    allp = np.r_[uvb, uv_in]
    lo, hi = allp.min(0), allp.max(0)
    if p["type"] in ("plane", "free", "extrusion"):
        if p["type"] == "free":
            return np.zeros((0, 2))
        d = s
        nu = int(math.ceil((hi[0] - lo[0]) / d)) + 1
        nv = int(math.ceil((hi[1] - lo[1]) / d)) + 1
        if nu * nv > 400000:
            return np.zeros((0, 2))
        u0 = math.floor(lo[0] / d) * d
        v0 = math.floor(lo[1] / d) * d
        U, W = np.meshgrid(u0 + d * np.arange(nu + 1), v0 + d * np.arange(nv + 1), indexing="ij")
        return np.c_[U.ravel(), W.ravel()]
    lam = float(np.median(uv_scale(p, uv_in))) if len(uv_in) else 1.0
    nf = 2 * math.pi * lam / max(s, 1e-30)
    nf = max(nf, _chord_sides(lam, chord_tol))
    n = max(4, 4 * int(math.ceil(nf / 4 - 1e-9)))
    du = 2 * math.pi / n
    vlo, vhi = lo[1], hi[1]
    if len(uvb):
        vlo, vhi = uvb[:, 1].min(), uvb[:, 1].max()
    if p["type"] == "sphere" and len(uv_in) and not os.environ.get("FYMESHER_PATCHES_MUTANT_NO_POLE"):
        # FYM-FS11: a sphere patch may reach beyond its boundary's latitude range up to a pole (a ball cut by one
        # plane, t10k-cord-spool's knob): the rows follow the patch's own samples, up to the latitude where a ring
        # has ~4 edges of length s; the ring left around the pole is closed by _cap_poles
        r = float(p["params"]["r"])
        phi_min = math.asin(min(1.0, 2.0 * s / (math.pi * max(r, 1e-30))))
        pmax = -math.log(math.tan(max(phi_min, 1e-6) / 2))
        vlo = max(min(vlo, float(uv_in[:, 1].min())), -pmax) if vlo > -pmax else vlo
        vhi = min(max(vhi, float(uv_in[:, 1].max())), pmax) if vhi < pmax else vhi
    m = max(1, int(round((vhi - vlo) / max(du, s / max(lam, 1e-30)))))   # square cells, never finer than s
    dv = (vhi - vlo) / m
    u0 = uvb[0, 0] if len(uvb) else 0.0
    if period:
        us = u0 + du * np.arange(n)
    else:
        k0 = math.floor((lo[0] - u0) / du)
        k1 = math.ceil((hi[0] - u0) / du)
        us = u0 + du * np.arange(k0, k1 + 1)
    vs = vlo + dv * np.arange(-1, m + 2)
    U, W = np.meshgrid(us, vs, indexing="ij")
    return np.c_[U.ravel(), W.ravel()]


def _mesh_patch(p: dict, Vg: np.ndarray, segs: np.ndarray, s: float, chord_tol: float):
    """Triangulate one patch. Returns (tris over global ids [interior ids are negative: -1-k], interior 3D points,
    missing segments as (a, b) global ids)."""
    if p["type"] == "free" and not p["params"].get("ok"):
        return None          # not a disc with holes: no harmonic map (the patch is reported failed, the level open)
    bids = np.unique(segs.ravel())
    loc = {int(g): i for i, g in enumerate(bids)}
    uvb = to_uv(p, Vg[bids])
    period = _periodic(p)
    if p["type"] == "free":
        prm = p["params"]
        if not prm.get("ok"):
            return None
        Vin = np.asarray(prm["V"])
        UVin = np.asarray(prm["uv"])
        # Poisson-disc subset of the input vertices at spacing s, away from the boundary
        tb = cKDTree(Vg[bids]) if len(bids) else None
        bfar = np.ones(len(Vin), bool)
        if tb is not None:
            # boundary distance against the densified boundary polyline
            Dp = []
            for a, b in segs:
                k = max(1, int(np.linalg.norm(Vg[b] - Vg[a]) / (0.2 * s)))
                Dp.append(Vg[a] + np.outer(np.arange(k + 1) / k, Vg[b] - Vg[a]))
            tb = cKDTree(np.concatenate(Dp))
            bfar = tb.query(Vin)[0] > 0.6 * s
        chosen = np.flatnonzero(bfar)
        if len(chosen):     # greedy Poisson-disc thinning at spacing s (deterministic order)
            keep = []
            grid: dict[tuple, list[int]] = {}
            for i in chosen:
                key = tuple(np.floor(Vin[i] / s).astype(int))
                ok = all(np.linalg.norm(Vin[j] - Vin[i]) >= s
                         for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
                         for j in grid.get((key[0] + dx, key[1] + dy, key[2] + dz), ()))
                if ok:
                    grid.setdefault(key, []).append(i)
                    keep.append(i)
            chosen = np.asarray(keep, np.int64)
        uvi = UVin[chosen] if len(chosen) else np.zeros((0, 2))
        Xi = Vin[chosen] if len(chosen) else np.zeros((0, 3))
        return _triangulate(p, bids, loc, uvb, segs, uvi, Xi, False, s)
    faces_uv = to_uv(p, np.asarray(p["sample"])) if p.get("sample") else np.zeros((0, 2))
    grid = _grid_points(p, uvb, faces_uv, s, chord_tol, period)
    if period:
        grid[:, 0] = (grid[:, 0] + math.pi) % (2 * math.pi) - math.pi
    Xi = from_uv(p, grid) if len(grid) else np.zeros((0, 3))
    return _triangulate(p, bids, loc, uvb, segs, grid, Xi, period, s)


def _triangulate(p, bids, loc, uvb, segs, uvi, Xi, period, s):
    nb = len(bids)
    sl = np.array([[loc[int(a)], loc[int(b)]] for a, b in segs], np.int64)
    # drop interior points near the boundary segments (in uv, with periodic images); the local scale is per segment
    if len(uvi):
        dens, rad = [], []
        for a, b in sl:
            pa, pb = uvb[a], uvb[b].copy()
            if period:
                pb[0] = pa[0] + (pb[0] - pa[0] + math.pi) % (2 * math.pi) - math.pi
            L = np.linalg.norm(pb - pa)
            k = 8
            pts = pa + np.outer(np.arange(k + 1) / k, pb - pa)
            dens.append(pts)
            rad.append(np.full(len(pts), max(0.55 * L, 1e-12)))
        D = np.concatenate(dens)
        Rr = np.concatenate(rad)
        if period:
            D = np.r_[D, D + [2 * math.pi, 0], D - [2 * math.pi, 0]]
            Rr = np.r_[Rr, Rr, Rr]
        # grid step in uv (minimum point spacing) also bounds the removal radius from below
        tr = cKDTree(D)
        gstep = _uv_step(uvi)
        rmax = max(float(Rr.max()), 0.55 * gstep)
        cand = tr.query_ball_point(uvi, r=rmax)
        keep = np.ones(len(uvi), bool)
        for i, js in enumerate(cand):
            for j in js:
                if np.linalg.norm(uvi[i] - D[j]) < max(Rr[j], 0.55 * gstep):
                    keep[i] = False
                    break
        uvi, Xi = uvi[keep], Xi[keep]
    pts = np.r_[uvb, uvi]
    n = len(pts)
    if n < 3:
        return [], np.zeros((0, 3)), [tuple(x) for x in segs]
    if period:
        U = np.r_[pts, pts + [2 * math.pi, 0], pts - [2 * math.pi, 0]]
    else:
        U = pts
    try:
        tri = Delaunay(U, qhull_options="QJ Pp" if len(U) < 5 else "Qbb Qc Qz Q12").simplices
    except Exception:   # noqa: BLE001  (qhull: degenerate input)
        return [], Xi, [tuple(x) for x in segs]
    if period:
        cu = U[tri][:, :, 0].mean(1)
        tri = tri[(cu >= -math.pi) & (cu < math.pi)] % n
    # drop degenerate (repeated id) triangles
    tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])]
    ekey = lambda a, b: (a, b) if a < b else (b, a)   # noqa: E731
    have = {}
    for t, (a, b, c) in enumerate(tri):
        for x, y in ((a, b), (b, c), (c, a)):
            have.setdefault(ekey(int(x), int(y)), []).append(t)
    missing = [tuple(segs[k]) for k, (a, b) in enumerate(sl) if ekey(int(a), int(b)) not in have]
    if missing:
        return [], Xi, missing
    cons = {ekey(int(a), int(b)) for a, b in sl}
    # flood fill across non-constraint edges
    nT = len(tri)
    rows, cols = [], []
    for e, ts in have.items():
        if e in cons or len(ts) != 2:
            continue
        rows.append(ts[0])
        cols.append(ts[1])
    g = sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(nT, nT))
    _, lab = connected_components(g, directed=False)
    # signed uv area of each triangle (periodic: unwrapped)
    P3 = pts[tri]
    if period:
        du = P3[:, 1:, 0] - P3[:, :1, 0]
        P3 = P3.copy()
        P3[:, 1:, 0] = P3[:, :1, 0] + (du + math.pi) % (2 * math.pi) - math.pi
    area2 = (P3[:, 1, 0] - P3[:, 0, 0]) * (P3[:, 2, 1] - P3[:, 0, 1]) - (P3[:, 1, 1] - P3[:, 0, 1]) * (P3[:, 2, 0] - P3[:, 0, 0])
    ccw = area2 > 0
    sides = p["_sides"]   # per segment: +1 patch on the left of a->b (3D outward winding), -1 right, 0 unknown
    votes = np.zeros(lab.max() + 1)
    for k, (a, b) in enumerate(sl):
        sd = sides[k]
        if sd == 0:
            continue
        for t in have[ekey(int(a), int(b))]:
            tr_ = [int(x) for x in tri[t]]
            i = tr_.index(int(a))
            follows = tr_[(i + 1) % 3] == int(b)     # the triangle walks a->b
            # walking a->b in a ccw-in-uv triangle means the triangle lies on the uv-left of a->b
            left_uv = follows == bool(ccw[t])
            # 3D: patch on the left (sd=+1) <=> in uv on the left when sigma=+1
            want_left = (sd > 0) == (p["sigma"] > 0)
            votes[lab[t]] += 1 if left_uv == want_left else -1
    inside = votes[lab] > 0
    if p.get("id") in _DEBUG:
        print("patch", p["id"], "components", lab.max() + 1, "votes", votes.tolist(),
              "sizes", np.bincount(lab).tolist())
    if not (votes != 0).any():
        inside = np.ones(nT, bool)
    tri = tri[inside]
    ccw = ccw[inside]
    # orient: triangles ccw in uv are outward when sigma = +1
    flip = ccw != (p["sigma"] > 0)
    tri = np.where(flip[:, None], tri[:, [0, 2, 1]], tri)
    gid = np.r_[bids, -1 - np.arange(len(uvi))]
    return gid[tri], Xi, []


def _uv_step(uv: np.ndarray) -> float:
    if len(uv) < 2:
        return 0.0
    d, _ = cKDTree(uv).query(uv, k=2)
    return float(np.median(d[:, 1]))


def pair_quads(V: np.ndarray, T3: np.ndarray, patch_of: np.ndarray, locked: set) -> tuple[list, np.ndarray]:
    """Greedy triangle pairing (not Blossom-Quad's minimum-cost perfect matching): pairs across non-locked edges inside one patch, best quad
    first (max corner-angle deviation from 90 deg < 60 deg, planar-ish)."""
    E = {}
    for t, f in enumerate(T3):
        for k in range(3):
            a, b = int(f[k]), int(f[(k + 1) % 3])
            E.setdefault((min(a, b), max(a, b)), []).append((t, k))
    cand = []
    for (a, b), lst in E.items():
        if len(lst) != 2 or (a, b) in locked:
            continue
        (t0, k0), (t1, k1) = lst
        if patch_of[t0] != patch_of[t1]:
            continue
        f0, f1 = T3[t0], T3[t1]
        x = int(f0[(k0 + 2) % 3])
        y = int(f1[(k1 + 2) % 3])
        q = [int(f0[k0]), y, int(f0[(k0 + 1) % 3]), x]   # around: a, y, b, x (keeps f0's winding)
        Q = V[q]
        dev = 0.0
        for i in range(4):
            u = _unit(Q[(i + 1) % 4] - Q[i])
            w = _unit(Q[(i - 1) % 4] - Q[i])
            dev = max(dev, abs(90.0 - math.degrees(math.acos(max(-1.0, min(1.0, float(u @ w)))))))
        n0 = np.cross(V[f0[1]] - V[f0[0]], V[f0[2]] - V[f0[0]])
        n1 = np.cross(V[f1[1]] - V[f1[0]], V[f1[2]] - V[f1[0]])
        cosn = float(_unit(n0) @ _unit(n1))
        if dev < 60.0 and cosn > 0.8:
            cand.append((dev, t0, t1, q))
    cand.sort(key=lambda z: (z[0], z[1], z[2]))
    used = np.zeros(len(T3), bool)
    quads, qsrc = [], []
    for dev, t0, t1, q in cand:
        if used[t0] or used[t1]:
            continue
        used[t0] = used[t1] = True
        quads.append(q)
        qsrc.append(t0)
    pair_quads.last_src = qsrc
    return quads, np.flatnonzero(~used)


def coarsen(desc: dict, s: float) -> tuple[dict, list[str]]:
    """LEVEL RULE for features below the level: a cylinder / cone patch bounded only by closed circles of radius
    < DROP_R_FRAC x s (a small hole or boss) is dropped with its circles; the patch across each circle fills the hole;
    a patch left without any curve (a hole bottom, a boss top) goes too. Repeated until stable (bounded)."""
    curves = {c["id"]: c for c in desc["curves"]}
    alive = {p["id"]: list(p["curves"]) for p in desc["patches"]}
    dropped = []
    for _ in range(len(desc["patches"]) + 1):
        hit = False
        for p in desc["patches"]:
            pid = p["id"]
            if pid not in alive or p["type"] not in ("cylinder", "cone"):
                continue
            cs = [curves[c] for c in alive[pid]]
            if not cs or not all(c["closed"] and c["geom"]["type"] == "circle" for c in cs):
                continue
            if max(c["geom"]["r"] for c in cs) >= DROP_R_FRAC * s:
                continue
            # a detail ON a host: some patch across a rim keeps other curves (a whole pin is not a detail)
            hosts = [q for c in cs for q in c["patches"] if q != pid and q in alive
                     and any(x != c["id"] for x in alive[q])]
            if not hosts:
                continue
            for c in cs:
                for q in c["patches"]:
                    if q in alive and q != pid:
                        alive[q] = [x for x in alive[q] if x != c["id"]]
            del alive[pid]
            dropped.append(f"{p['type']} r={max(c['geom']['r'] for c in cs):.4g} ({len(cs)} rims)")
            hit = True
        for q in [q for q, cl in alive.items() if not cl]:
            del alive[q]
            dropped.append(f"cap patch {q}")
            hit = True
        if not hit:
            break
    if not dropped:
        return desc, []
    used = {c for cl in alive.values() for c in cl}
    out = dict(desc)
    out["patches"] = [dict(p, curves=alive[p["id"]]) for p in desc["patches"] if p["id"] in alive]
    out["curves"] = [c for c in desc["curves"] if c["id"] in used]
    return out, dropped


def emit_at_spacing(desc: dict, s: float, chord_tol: float | None = None, max_rounds: int = 12,
                    share_curves: bool = True, level_rule: bool = True) -> dict[str, Any]:
    """The mesh of the description at target edge s. `share_curves=False` is a TEST MUTANT (each patch samples
    its own copy of the curves: cracks)."""
    chord_tol = 0.5 * s if chord_tol is None else chord_tol
    desc, dropped = coarsen(desc, s) if level_rule else (desc, [])
    extra: dict[int, list[float]] = {}
    patches = desc["patches"]
    curves = desc["curves"]
    cidx = {c["id"]: k for k, c in enumerate(curves)}
    for _round in range(max_rounds):
        Vg, cs = _sample_curves(desc, s, chord_tol, extra)
        all_tris, all_X, tri_patch = [], [], []
        nvert = len(Vg)
        missing_all = []
        failed = []
        for p in patches:
            segs, sides = [], []
            for cid in p["curves"]:
                c = curves[cidx[cid]]
                sd = int(c["sides"].get(str(p["id"]), 0))
                if c["open_crease"]:
                    sd = 0
                segs.append(cs[cidx[cid]]["seg"])
                sides.append(np.full(len(cs[cidx[cid]]["seg"]), sd))
            if not segs:
                failed.append(p["id"])
                continue
            segs = np.concatenate(segs)
            if level_rule and _zero_area_loop(segs):
                # FYM-FS11 level rule: at this spacing the patch's boundary samples cancel pairwise (an arc whose
                # chord is its other boundary line: a circular segment narrower than the level): it has no area here;
                # its neighbours meet across the shared samples (t10k-cord-spool's two half-disc faces)
                if _round == 0:
                    dropped.append(f"patch {p['id']} ({p['type']}): zero area at this level")
                continue
            pp = dict(p)
            pp["_sides"] = np.concatenate(sides)
            r = _mesh_patch(pp, Vg, segs, s, chord_tol)
            if r is None:
                failed.append(p["id"])
                continue
            tris, Xi, missing = r
            if missing:
                missing_all.extend((p["id"], m) for m in missing)
                continue
            tris = np.asarray(tris, np.int64).reshape(-1, 3)
            if p["type"] == "sphere" and level_rule and not os.environ.get("FYMESHER_PATCHES_MUTANT_NO_POLE"):
                tris, Xi = _cap_poles(p, tris, Xi, s)
            off = nvert + sum(len(x) for x in all_X)
            tris = np.where(tris < 0, off + (-1 - tris), tris)
            all_tris.append(tris)
            all_X.append(Xi)
            tri_patch.append(np.full(len(tris), p["id"]))
        if missing_all:
            # conforming recovery: split each missing segment at its parameter midpoint (shared by both neighbours)
            seg_owner = {}
            for c in curves:
                cc = cs[cidx[c["id"]]]
                ids = cc["ids"]
                t = cc["t"]
                for k in range(len(cc["seg"])):
                    a, b = cc["seg"][k]
                    t0 = t[k]
                    t1 = t[k + 1] if k + 1 < len(t) else 1.0
                    seg_owner[(int(a), int(b))] = (c["id"], 0.5 * (t0 + t1))
                    seg_owner[(int(b), int(a))] = (c["id"], 0.5 * (t0 + t1))
                del ids
            for _pid, (a, b) in missing_all:
                cid, tm = seg_owner[(int(a), int(b))]
                extra.setdefault(cid, []).append(float(tm))
            continue
        break
    else:
        return {"ok": False, "reason": f"boundary recovery did not converge ({len(missing_all)} segments)",
                "missing": len(missing_all)}
    V = np.r_[Vg, np.concatenate(all_X)] if all_X else Vg
    T3 = np.concatenate(all_tris) if all_tris else np.zeros((0, 3), np.int64)
    tp = np.concatenate(tri_patch) if tri_patch else np.zeros(0, np.int64)
    T3, tp, n_fix = _seam_cleanup(T3, tp)
    T3, tp, n_fix["slivers"] = _split_slivers(V, T3, tp)
    if not share_curves:
        # MUTANT: duplicate curve vertices per patch (no welding between neighbours)
        Vlist = [V]
        T3 = T3.copy()
        for pid in np.unique(tp):
            m = tp == pid
            used = np.unique(T3[m])
            used = used[used < len(Vg)]
            new = len(np.concatenate(Vlist))
            Vlist.append(V[used] + 1e-6 * desc["input"]["diag"])
            mp = {int(u): new + i for i, u in enumerate(used)}
            T3[m] = np.vectorize(lambda x: mp.get(int(x), int(x)))(T3[m])
        V = np.concatenate(Vlist)
    locked = set()
    for c in cs:
        for a, b in c["seg"]:
            locked.add((min(int(a), int(b)), max(int(a), int(b))))
    quads, tri_left = pair_quads(V, T3, tp, locked)
    faces = [list(q) for q in quads] + [list(map(int, T3[t])) for t in tri_left]
    face_patch = [int(tp[t]) for t in pair_quads.last_src] + [int(tp[t]) for t in tri_left]
    # drop unused vertices
    used = np.unique(np.concatenate([np.asarray(f) for f in faces])) if faces else np.zeros(0, np.int64)
    remap = -np.ones(len(V), np.int64)
    remap[used] = np.arange(len(used))
    faces = [[int(remap[i]) for i in f] for f in faces]
    V = V[used]
    curve_polys = []
    for c, cc in zip(curves, cs):
        ids = [int(remap[i]) for i in (list(cc["ids"]) + ([cc["ids"][0]] if c["closed"] else [])) if remap[i] >= 0]
        curve_polys.append(ids)
    return {"ok": True, "V": V, "faces": faces, "face_patch": face_patch, "n_quads": len(quads), "n_tris": int(len(tri_left)),
            "triangles": int(len(T3)), "curve_vertex_ids": curve_polys, "failed_patches": failed,
            "rounds": _round + 1, "extra": extra, "seam_repair": n_fix, "dropped": dropped,
            "curve_ids": [c["id"] for c in desc["curves"]]}


def _cap_poles(p: dict, tris: np.ndarray, Xi: np.ndarray, s: float) -> tuple[np.ndarray, np.ndarray]:
    """FYM-FS11: a sphere patch that contains a pole of its (Mercator) chart leaves a ring of grid points around the
    pole open (the chart sends the pole to infinity). Rings of edges used once whose vertices are all interior grid
    points (no curve sample) and that lie within 2 s of a pole are closed by a fan to the pole point."""
    if len(tris) == 0:
        return tris, Xi
    cnt: dict[tuple[int, int], int] = {}
    for a, b, c in tris:
        for x, y in ((a, b), (b, c), (c, a)):
            k = (min(x, y), max(x, y))
            cnt[k] = cnt.get(k, 0) + 1
    open_dir = [(int(x), int(y)) for a, b, c in tris for x, y in ((a, b), (b, c), (c, a))
                if x < 0 and y < 0 and cnt[(min(x, y), max(x, y))] == 1]
    if not open_dir:
        return tris, Xi
    prm = p["params"]
    c0, r = np.asarray(prm["c"], float), float(prm["r"])
    ax = np.asarray(prm["frame"]["a"], float)
    poles = [c0 + r * ax, c0 - r * ax]
    Xi = np.asarray(Xi, float)
    nxt = {a: b for a, b in open_dir}
    seen: set[int] = set()
    add_t, add_x = [], []
    for a0, _ in open_dir:
        if a0 in seen:
            continue
        loop, a = [], a0
        for _ in range(len(open_dir) + 1):
            if a in seen or a not in nxt:
                break
            seen.add(a)
            loop.append(a)
            a = nxt[a]
        if a != a0 or len(loop) < 3:
            continue
        P = Xi[[-1 - v for v in loop]]
        cen = P.mean(0)
        pole = min(poles, key=lambda q: float(np.linalg.norm(q - cen)))
        if np.linalg.norm(P - pole, axis=1).max() > 2.0 * s:
            continue
        pid = -1 - (len(Xi) + len(add_x))
        add_x.append(pole)
        for x in loop:
            add_t.append([nxt[x], x, pid])
    if not add_x:
        return tris, Xi
    return np.r_[tris, np.asarray(add_t, np.int64)], np.r_[Xi, np.asarray(add_x)]


def _zero_area_loop(segs: np.ndarray) -> bool:
    """True when every boundary segment of a patch occurs an even number of times (undirected): the loop encloses
    nothing at this sampling."""
    if len(segs) == 0:
        return False
    k = np.sort(np.asarray(segs, np.int64), axis=1)
    _, cnt = np.unique(k, axis=0, return_counts=True)
    return bool((cnt % 2 == 0).all())


def _seam_cleanup(T3: np.ndarray, tp: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Assembly repair along shared curves (combinatorial, no geometry moves): (1) a sliver drawn by BOTH neighbours
    (the same three curve samples, opposite winding: a zero-volume pocket where a curve is nearly straight) is removed
    from both; (2) a 3-edge hole left where NEITHER neighbour drew it is closed by one triangle."""
    if len(T3) == 0:
        return T3, tp, {"pockets": 0, "holes": 0}
    key = np.sort(T3, 1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    keep = cnt[inv] == 1
    pockets = int((~keep).sum() // 2)
    T3, tp = T3[keep], tp[keep]
    he: dict[tuple, int] = {}
    for t, f in enumerate(T3):
        for k in range(3):
            he[(int(f[k]), int(f[(k + 1) % 3]))] = t
    border = [(a, b) for (a, b) in he if (b, a) not in he]
    nxt: dict[int, list[int]] = {}
    for a, b in border:
        nxt.setdefault(b, []).append(a)      # the hole runs opposite to the faces' half-edges
    add, addp = [], []
    done = set()
    for a, b in border:
        if (a, b) in done:
            continue
        # hole cycle b -> a -> c -> b (as reversed half-edges)
        for c in nxt.get(a, []):
            if (c, b) not in he and (b, c) not in he and b in nxt.get(c, []) and len({a, b, c}) == 3:
                add.append([b, a, c])
                addp.append(int(tp[he[(a, b)]]))
                done.update({(a, b), (c, a), (b, c)})
                break
    if add:
        T3 = np.r_[T3, np.asarray(add, np.int64)]
        tp = np.r_[tp, np.asarray(addp, np.int64)]
    return T3, tp, {"pockets": pockets, "holes": len(add)}


def _split_slivers(V: np.ndarray, T3: np.ndarray, tp: np.ndarray, rel: float = 1e-5, max_iter: int = 200):
    """A flat triangle (a, b, c) with b on the segment a-c (three nearly collinear curve samples) is removed and the
    neighbour across a-c is split at b (T-junction removal; topology stays closed)."""
    T3 = [list(map(int, f)) for f in T3]
    tp = [int(x) for x in tp]
    n = 0
    for _ in range(max_iter):
        he = {}
        for t, f in enumerate(T3):
            if f is None:
                continue
            for k in range(3):
                he[(f[k], f[(k + 1) % 3])] = t
        hit = False
        for t, f in enumerate(T3):
            if f is None:
                continue
            P = V[f]
            L = [np.linalg.norm(P[(k + 1) % 3] - P[k]) for k in range(3)]
            k = int(np.argmax(L))
            if L[k] <= 0:
                continue
            area = 0.5 * np.linalg.norm(np.cross(P[1] - P[0], P[2] - P[0]))
            if area > rel * L[k] ** 2:
                continue
            a, c, b = f[k], f[(k + 1) % 3], f[(k + 2) % 3]
            u = he.get((c, a))
            if u is None or u == t:
                continue
            g = T3[u]
            x = [v for v in g if v not in (a, c)]
            if len(x) != 1 or x[0] == b:
                continue
            x = x[0]
            T3[t] = None
            T3[u] = None
            # neighbour (c, a, x) split at b: (c, b, x) + (b, a, x)
            T3.append([c, b, x])
            tp.append(tp[u])
            T3.append([b, a, x])
            tp.append(tp[u])
            n += 1
            hit = True
            break
        if not hit:
            break
    keep = [i for i, f in enumerate(T3) if f is not None]
    return np.asarray([T3[i] for i in keep], np.int64).reshape(-1, 3), np.asarray([tp[i] for i in keep], np.int64), n


def watertight(V: np.ndarray, faces: list[list[int]]) -> dict[str, int]:
    ec: dict[tuple, int] = {}
    he: dict[tuple, int] = {}
    for f in faces:
        for k in range(len(f)):
            a, b = f[k], f[(k + 1) % len(f)]
            ec[(min(a, b), max(a, b))] = ec.get((min(a, b), max(a, b)), 0) + 1
            he[(a, b)] = he.get((a, b), 0) + 1
    bnd = sum(1 for v in ec.values() if v == 1)
    nm = sum(1 for v in ec.values() if v > 2)
    bad_orient = sum(1 for v in he.values() if v > 1)
    return {"boundary_edges": bnd, "nonmanifold_edges": nm, "misoriented": bad_orient,
            "closed": int(bnd == 0 and nm == 0 and bad_orient == 0)}


def spacing_for_budget(desc: dict, budget: int) -> float:
    A = desc["input"]["area"]
    return math.sqrt(4.0 * A / (math.sqrt(3.0) * max(1, budget)))


def emit_level(desc: dict, budget: int | None, max_iter: int = 10, ignore_level: bool = False) -> dict[str, Any]:
    """The mesh at a triangle budget (quads count 2): the largest mesh with triangles <= budget found by scaling the
    spacing (bounded iterations). budget None = the coarsest level. `ignore_level` is a TEST MUTANT."""
    if budget is None:
        r = emit_at_spacing(desc, desc["input"]["diag"])
        r["spacing"] = desc["input"]["diag"]
        r["budget"] = None
        return r
    s = spacing_for_budget(desc, budget)
    if ignore_level:
        s = spacing_for_budget(desc, 1500)
    best = None
    lo_s, hi_s = None, None
    for _ in range(max_iter):
        r = emit_at_spacing(desc, s)
        if not r["ok"]:
            s *= 1.1
            continue
        n = r["triangles"]
        if n == 0:
            s *= 0.5
            continue
        if n <= budget and (best is None or n > best["triangles"]):
            best = {**r, "spacing": s}
        if ignore_level:
            best = {**r, "spacing": s}
            break
        if n > budget:
            lo_s = s
        else:
            hi_s = s
            if n >= 0.93 * budget:
                break
        if lo_s is not None and hi_s is not None:
            s = math.sqrt(lo_s * hi_s)
        else:
            s *= math.sqrt(n / (0.96 * budget)) * (1.02 if n > budget else 1.0)
    if best is None:
        return {"ok": False, "reason": "budget not reachable", "budget": budget}
    best["budget"] = budget
    best["budget_hit"] = bool(best["triangles"] <= budget) if not ignore_level else bool(best["triangles"] <= budget)
    return best


def guides_from(desc: dict, em: dict, asset: str = "") -> dict[str, Any]:
    """guides.json version 1: closed curves as exact loops, open curves as strokes, at the emitted level."""
    V = em["V"]
    strokes, loops = [], []
    cmap = {c["id"]: c for c in desc["curves"]}
    for cid, ids in zip(em.get("curve_ids", [c["id"] for c in desc["curves"]]), em["curve_vertex_ids"]):
        c = cmap[cid]
        pts = V[ids].tolist()
        tag = ("crease" if c["open_crease"] else "sharp" if c["sharp"] else "smooth") + "_" + c["geom"]["type"]
        if c["closed"]:
            loops.append({"id": f"curve{c['id']}_{tag}", "points": pts[:-1], "keep": "exact", "source": "auto"})
        else:
            strokes.append({"id": f"curve{c['id']}_{tag}", "kind": "feature", "points": pts, "closed": False,
                            "source": "auto"})
    return {"version": 1, "meta": {"asset": asset, "model": "fymesher function search: brep_patches (FYM-FS10)",
                                   "note": "curves = feature curves of the patch description at the emitted level"},
            "strokes": strokes, "loops": loops}


def write_obj(path, V: np.ndarray, faces: list[list[int]]) -> None:
    with open(path, "w") as fh:
        for v in V:
            fh.write(f"v {v[0]:.9g} {v[1]:.9g} {v[2]:.9g}\n")
        for f in faces:
            fh.write("f " + " ".join(str(i + 1) for i in f) + "\n")


def triangulate_faces(faces: list[list[int]]) -> np.ndarray:
    out = []
    for f in faces:
        for k in range(1, len(f) - 1):
            out.append([f[0], f[k], f[k + 1]])
    return np.asarray(out, np.int64).reshape(-1, 3)


def complexity_of(desc: dict) -> int:
    """FS10's count (surface parameters + arc / circle parameters): kept for its tests and the FS10 tables."""
    return int(sum(NPARAM[p["type"]] for p in desc["patches"]) + sum(CURVE_NPARAM[c["geom"]["type"]]
                                                                    for c in desc["curves"]))


def description_params(desc: dict) -> int:
    """FYM-FS11 honest free-parameter count of a description (the MDL price base): surface parameters + extrusion
    profile spline coefficients (2 per coefficient) + curve parameters (arc 3, circle 6, spline 3 per coefficient; a
    line is its two corners) + 3 per corner. Free-form patches have no parameters: they are priced as residual."""
    k = sum(NPARAM[p["type"]] + (2 * int(p["params"].get("profile_ncoef", EXTR_PROFILE_N // 8))
                                 if p["type"] == "extrusion" else 0) for p in desc["patches"])
    for c in desc["curves"]:
        g = c["geom"]
        k += 3 * len(g["cc"][0]) if g["type"] == "spline" else CURVE_NPARAM[g["type"]]
    used = {c[e] for c in desc["curves"] if not c["closed"] for e in ("a", "b")}
    return int(k + 3 * len(used))


# FYM-FS11 description ladder: rung k (1..LADDER_RUNGS) has spacing s_k = sqrt(area x 4^k / LADDER_AREA_DIV) and
# tolerance max(tol, s_k / 4) and coarsens the labels by that (_coarsen_labels); a rung is kept only when it has fewer patches than the previous one and emits closed at
# its spacing sqrt(min_area).
LADDER_RUNGS = 5
LADDER_AREA_DIV = 4096.0


def slim(desc: dict) -> dict:
    """The description without per-input-face data (what the program stores and emits from)."""
    return {k: v for k, v in desc.items() if k not in ("face_patch", "ladder")}


def description_ladder(V: np.ndarray, F: np.ndarray, base: dict | None = None,
                       rungs: int = LADDER_RUNGS) -> list[dict]:
    """[finest, ..., coarsest] descriptions of one mesh (coarsen the DESCRIPTION, not the mesh): each rung absorbs
    the regions below its area into their neighbours and fits with a looser tolerance; every rung is a complete
    description (shared curves: each emits closed)."""
    d0 = base if base is not None else describe_mesh(V, F)
    out = [d0]
    A = float(d0["input"]["area"])
    for k in range(1, rungs + 1):
        ma = A * 4.0 ** k / LADDER_AREA_DIV
        tm = max(1.0, 0.25 * math.sqrt(ma) / float(d0["tolerances"]["fit"]))   # rung tolerance = s_k / 4
        d = describe_mesh(V, F, tol_mul=tm, min_area=ma)
        if len(d["patches"]) >= len(out[-1]["patches"]):
            continue
        chk = emit_at_spacing(d, math.sqrt(A * 4.0 ** k / LADDER_AREA_DIV))
        if not (chk.get("ok") and chk["faces"] and watertight(chk["V"], chk["faces"])["closed"]):
            continue          # a rung must emit closed at its own spacing, else it is not a description
        d["rung"] = {"k": k, "tol_mul": tm, "min_area": ma}
        out.append(d)
        if len(d["patches"]) <= 2:
            break
    return out


def emit_ladder(desc: dict, budget: int | None, need_closed: bool = True) -> dict[str, Any]:
    """The finest rung of desc['ladder'] (desc itself first) that reaches the budget closed."""
    rungs = [desc] + list(desc.get("ladder") or [])
    last = None
    for i, r in enumerate(rungs):
        em = emit_level(r, budget)
        if not em.get("ok"):
            last = last or em
            continue
        em["rung"] = i
        em["rung_patches"] = len(r["patches"])
        em["rung_curves"] = len(r["curves"])
        em["closed"] = bool(em["faces"]) and bool(watertight(em["V"], em["faces"])["closed"])
        if em["closed"] or not need_closed:
            return em
        last = em if (last is None or not last.get("ok")) else last
    return last or {"ok": False, "reason": "no rung"}


def describe_text(desc: dict) -> str:
    s = desc["summary"]
    pt = ", ".join(f"{v} {k}" for k, v in s["patches_by_type"].items() if v)
    ct = ", ".join(f"{v} {k}" for k, v in s["curves_by_type"].items() if v)
    return (f"brep: patches [{pt}] bounded by curves [{ct}], {s['corners']} corners, "
            f"{s['open_creases']} open creases, analytic share {s['analytic_share']:.3f}")


# ======================================================================== the term family (contract of terms/__init__.py)

class BrepPatches(TermFamily):
    """A whole boundary representation as ONE term: patches + curves + corners (FYM-FS10), a WHOLE-SHAPE family
    (FYM-FS11): it competes with the finished greedy program by description length (terms.search). Opt-in: proposes
    only when region.hints['patches'] is true (run.py --families +brep_patches) or FYMESHER_PATCHES=1.
    The fit carries the description ladder (params['ladder']); a level emits the finest rung that reaches it closed."""
    name = "brep_patches"
    whole_shape = True

    def propose(self, region: Region) -> list[Candidate]:
        hints = region.hints or {}
        on = (os.environ.get("FYMESHER_PATCHES") == "1" or bool(hints.get("patches"))
              or self.name in (hints.get("opt_in") or ()))
        if not on or len(region.F) < 12:
            return []
        desc = describe_mesh(region.V, region.F)
        if (desc["summary"]["free_share"] > FREEFORM_DECLINE or len(desc["curves"]) < 3
                or desc["input"]["nonmanifold_edges"]):
            return []
        # the description ladder is opt-in (hint patches_ladder): measured on t10k-cord-spool its coarse rungs cut
        # patches (64 -> 15) but not curves (189 -> 110) and do not emit (FYM-FS11 hand-back, step 4)
        lad = description_ladder(region.V, region.F, desc) if hints.get("patches_ladder", False) else [desc]
        params = slim(desc)
        params["ladder"] = [slim(d) for d in lad[1:]]
        return [Candidate(self.name, params)]

    def fit(self, cand: Candidate, region: Region) -> Fit:
        return self.scored(cand.params, region)

    _memo: dict = {}

    def emit(self, params: dict[str, Any], level: Level) -> Emission:
        """Memoised per (description object, budget, resolution): the search, the description-length pricing and
        the level emission draw the same description several times."""
        key = (id(params), level.budget, round(float(level.resolution), 12))
        hit = self._memo.get(key)
        if hit is not None and hit[0] is params:
            return hit[1]
        em = self._emit(params, level)
        if len(self._memo) > 64:
            self._memo.clear()
        self._memo[key] = (params, em)
        return em

    def _emit(self, params: dict[str, Any], level: Level) -> Emission:
        if level.budget is not None:
            em = emit_ladder(params, level.budget)
            src = ([params] + list(params.get("ladder") or []))[em.get("rung", 0)] if em.get("ok") else params
        elif level.resolution >= 0.5 * params["input"]["diag"]:      # 'min': the coarsest rung at its coarsest
            src = ([params] + list(params.get("ladder") or []))[-1]
            em = emit_at_spacing(src, src["input"]["diag"])
        else:
            # fit level (h / 2): curves keep the fine chord tolerance, the patch interiors a 4x coarser grid (exact
            # surfaces: the interior spacing does not change the distance to the input, only the cost)
            src = params
            em = emit_at_spacing(params, max(4.0 * level.resolution, 1e-9), chord_tol=0.5 * max(level.resolution, 1e-9))
        if not em.get("ok"):
            return Emission(np.zeros((0, 3)), np.zeros((0, 3), np.int64), dropped=[em.get("reason", "failed")])
        g = guides_from(src, em)
        free = {p["id"] for p in src["patches"] if p["type"] == "free"}
        res = np.concatenate([np.full(max(0, len(f) - 2), fp in free, bool)
                              for f, fp in zip(em["faces"], em["face_patch"])]) if em["faces"] else np.zeros(0, bool)
        dropped = list(em.get("dropped") or [])
        if em.get("rung"):
            dropped.append(f"description rung {em['rung']}: {em['rung_patches']} patches / {em['rung_curves']} curves")
        return Emission(np.asarray(em["V"]), triangulate_faces(em["faces"]), strokes=g["strokes"], loops=g["loops"],
                        dropped=dropped, residual_faces=res)

    def describe(self, params: dict[str, Any]) -> str:
        return describe_text(params)

    def complexity(self, params: dict[str, Any]) -> int:
        return description_params(params)

    def units(self, params: dict[str, Any]) -> int:
        """Description units (patches + curves), reported next to the parameter count."""
        return len(params["patches"]) + len(params["curves"])


register(BrepPatches())


# ======================================================================== FYM-FS11: separable parts

def _loops_of(curve_ids: list[int], cmap: dict[int, dict]) -> list[list[int]]:
    """Group a patch's boundary curves into loops (closed curves alone; open curves joined through their corners)."""
    par = {c: c for c in curve_ids}

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    at: dict[int, list[int]] = {}
    for c in curve_ids:
        g = cmap[c]
        if not g["closed"]:
            for k in (g["a"], g["b"]):
                at.setdefault(k, []).append(c)
    for cs in at.values():
        for x in cs[1:]:
            a, b = find(cs[0]), find(x)
            if a != b:
                par[max(a, b)] = min(a, b)
    groups: dict[int, list[int]] = {}
    for c in curve_ids:
        groups.setdefault(find(c), []).append(c)
    return [sorted(v) for _, v in sorted(groups.items())]


def separable_parts(desc: dict, V: np.ndarray, F: np.ndarray, max_parts: int = 8) -> list[dict]:
    """Closed sub-shells that touch the rest only along ONE loop of curves lying on a plane patch (a lid, a cap, a
    knob, a boss standing on a face): [{"host": plane patch id, "loop": curve ids, "patches": the part's patch ids}].
    Needs the full description (face_patch) and its input mesh (the host's outward side). Pockets (the loop's other
    side lies inside the solid) are not parts.
    The list is in SPLIT ORDER (split_description one after the other on the rest): a nested part comes before the
    part it stands on, each patch belongs to at most one part, and a sub-shell whose host already left with an
    earlier part is not listed.
    At most max_parts parts are listed (none if max_parts <= 0): the first ones of that order; the others stay in the
    rest."""
    cmap = {c["id"]: c for c in desc["curves"]}
    pmap = {p["id"]: p for p in desc["patches"]}
    fp = np.asarray(desc["face_patch"])
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    nb: dict[int, set[int]] = {p: set() for p in pmap}
    for c in desc["curves"]:
        for a in c["patches"]:
            nb[a] |= set(c["patches"]) - {a}
    out, seen = [], set()
    for h in sorted(pmap):
        H = pmap[h]
        if H["type"] != "plane":
            continue
        loops = _loops_of(H["curves"], cmap)
        if len(loops) < 2:
            continue
        n_out = fn[fp == h].sum(0)
        n = np.asarray(H["params"]["n"], float)
        if n @ n_out < 0:
            n = -n
        d = float(np.asarray(H["params"]["frame"]["o"]) @ n)
        for L in loops:
            seeds = {q for c in L for q in cmap[c]["patches"] if q != h}
            if not seeds:
                continue
            comp, stack = set(), list(seeds)
            touched = False
            for _ in range(len(pmap) + 1):
                if not stack:
                    break
                q = stack.pop()
                if q in comp:
                    continue
                comp.add(q)
                for c in pmap[q]["curves"]:
                    if c in L:
                        continue
                    for r in cmap[c]["patches"]:
                        if r == h:
                            touched = True
                        elif r not in comp:
                            stack.append(r)
            if touched or not comp or len(comp) >= len(pmap) - 1 or frozenset(comp) in seen:
                continue
            S = np.concatenate([np.asarray(pmap[q]["sample"], float) for q in comp])
            if float(np.median(S @ n - d)) <= 0:        # a pocket: the loop's other side is inside the solid
                continue
            seen.add(frozenset(comp))
            out.append({"host": int(h), "loop": [int(c) for c in L], "patches": sorted(int(q) for q in comp)})
    parts, owned = [], set()
    while out and len(parts) < max_parts:
        # innermost first (no other pending sub-shell lies strictly inside it), else discovery order
        pt = next(c for c in out if not any(set(d["patches"]) < set(c["patches"]) for d in out))
        out.remove(pt)
        if pt["host"] in owned:
            continue
        own = sorted(set(pt["patches"]) - owned)
        owned.update(own)
        parts.append({**pt, "patches": own})
    return parts


def split_description(desc: dict, part: dict) -> tuple[dict, dict]:
    """(part description, rest description): each closed by construction. The part gets a CAP patch on the host's
    plane bounded by the loop (same curve samples: the part sits on the rest exactly); the rest's host patch loses the
    loop, so its plane runs across the footprint."""
    h, L, comp = part["host"], set(part["loop"]), set(part["patches"])
    H = next(p for p in desc["patches"] if p["id"] == h)
    cap_id = 1 + max(p["id"] for p in desc["patches"])
    cap = {**H, "id": cap_id, "curves": sorted(L), "sigma": -int(H["sigma"]), "n_faces": 0,
           "sample": [], "area": 0.0}
    pcurves, rcurves = [], []
    for c in desc["curves"]:
        if c["id"] in L:
            sd = int(c["sides"].get(str(h), 0))
            pcurves.append({**c, "patches": sorted([q for q in c["patches"] if q != h] + [cap_id]),
                            "sides": {**{k: v for k, v in c["sides"].items() if k != str(h)}, str(cap_id): sd}})
        elif set(c["patches"]) <= comp:
            pcurves.append(c)
        elif not (set(c["patches"]) & comp):
            rcurves.append(c)
    pdesc = {**slim(desc), "patches": [p for p in desc["patches"] if p["id"] in comp] + [cap], "curves": pcurves}
    rdesc = {**slim(desc), "patches": [dict(p, curves=[c for c in p["curves"] if c not in L]) if p["id"] == h else p
                                       for p in desc["patches"] if p["id"] not in comp], "curves": rcurves}
    for dd in (pdesc, rdesc):
        dd["input"] = dict(desc["input"], area=float(sum(p["area"] for p in dd["patches"])) or desc["input"]["area"])
    return pdesc, rdesc
