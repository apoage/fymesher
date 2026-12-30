"""The function-search TERM INTERFACE (FYM-FS1): an open library of mathematical descriptions of shape.

A *term family* is any mathematical description that can be matched to a piece of surface by ONE common loss and
that knows how to draw itself at every level of detail: primitives (box, cylinder, cone, sphere), sweeps (extrusion,
revolution, horn), a base term under a deformer (taper / bend / twist), curve and edge terms, repetition, ... The
search does not know any family by name: it asks every registered family for candidates, fits them, and keeps the set
of terms that minimises  total loss + PRICE x complexity  (minimum description length, the S1b spike's MDL idea).

CONTRACT (what a family module provides; see `TermFamily`; `terms/primitives.py` is the reference implementation and
`ExampleSphere` below is the smallest complete family):

1. ``propose(region) -> list[Candidate]``  cheap guesses (initial parameters) from the region's samples. May be empty.
2. ``fit(candidate, region) -> Fit``  refine the parameters with any private objective, then report the COMMON loss
   (`common_loss`, defined once in this file) of the term drawn at `FIT_LEVEL`; never a private loss. `Fit.params`
   is a JSON-serialisable dict, everything needed by `emit` and `describe`.
3. ``emit(params, level) -> Emission``  the term's mesh (V, F, triangles, outward winding) at `level`, plus GUIDES
   (feature strokes, exact / soft loops in the `guides.json` version 1 format of docs/API.md section 3). LEVEL RULE:
   detail of the term below `level.resolution` is DROPPED by the term (a bevel of radius r < resolution emits the plain
   edge: it falls into shading / texture), never approximated by more triangles. Rule used by every ported family:
   a detail is dropped when the surface moves by less than CHORD_FRAC x resolution without it (the same tolerance
   that sets the segment count of curved surfaces). The same params emit the whole ladder
   (nested topology where the family allows it).
4. ``describe(params) -> str``  the readable math (one line, e.g. ``box(c, R, half=(..), bevel r=0.02)``).
5. ``complexity(params) -> int``  number of free parameters (the MDL price is PRICE x this).

Plugging in a new family: write a module under scripts/structure/terms/, subclass `TermFamily`, call `register(...)`
at import, and list the module in `FAMILY_MODULES` (or import it before calling `search`). Nothing in `search` changes.

Region: the piece of input surface being explained (welded triangles + per-face visibility weights + resolution h).
Level: a level of detail = a triangle budget and its resolution (edge length at uniform density on the region's area).
"""
from __future__ import annotations

import importlib
import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

SEED = 1234
N_SAMPLES = 6000          # input surface samples (fits use all of them)
LOSS_SAMPLES = 2500       # FYM-FS1b speed: fixed sample budget of the common loss per candidate (a deterministic prefix
                          # of the region's samples; SEED + 1 for the candidate side)
LOSS_K = 6                # nearest-centroid triangles checked per sample (exact point-triangle distance)
LOSS_EDGE_DIV = 32.0      # candidate triangles are split to <= max(2 h, diag / LOSS_EDGE_DIV) for the k-nearest search
TOP_UNION = 4             # search rounds >= 2: only the TOP_UNION candidates by their own loss get the union loss
DIST_CAP_H = 10.0         # per-sample distance cap in units of h (one far outlier must not dominate)
SIL_RES = 64              # silhouette raster per view
W_SIL = 4.0               # loss weights (fixed a priori; the loss is in units of h)
W_NRM = 2.0
PRICE = 0.05              # MDL price per free parameter, in loss units (h)
ACCEPT_LOSS = 2.5         # a term set is accepted for a region only when its loss is <= this (in h): else the region is cooked
CHORD_FRAC = 0.5          # curved surfaces: chord error <= CHORD_FRAC x level resolution
FIT_LEVEL_RES_H = 0.5     # terms are drawn for the loss at a resolution of h / 2 (finest interpretation)
FAMILY_MODULES = ("terms.primitives", "terms.sweeps", "terms.csg_program", "terms.fs3_families", "terms.subtractive", "terms.patches")
EXPENSIVE_IF_ABOVE = 1.0  # expensive families (FS3's deformed / horn: a least-squares fit on the SDF, 15-40 s a region) are
                          # fitted only in the first round, and only when no cheap family already reached this loss (h)


# ---------------------------------------------------------------- data

@dataclass
class Region:
    """A piece of welded input surface. `vis` = per-face visibility weight in [0, 1] (None = all visible)."""
    V: np.ndarray
    F: np.ndarray
    vis: np.ndarray | None = None
    h: float = 0.0
    hints: dict[str, Any] = field(default_factory=dict)   # optional: other detectors' output (e.g. spike specs)
    _cache: dict[str, Any] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.V = np.asarray(self.V, dtype=np.float64)
        self.F = np.asarray(self.F, dtype=np.int64)
        e = self.V[self.F[:, [1, 2, 0]]] - self.V[self.F]
        if self.h <= 0:
            self.h = float(np.median(np.linalg.norm(e, axis=2))) if len(self.F) else 1.0

    @property
    def diag(self) -> float:
        return float(np.linalg.norm(self.V.max(0) - self.V.min(0))) if len(self.V) else 0.0

    def face_area_normal(self) -> tuple[np.ndarray, np.ndarray]:
        if "fa" not in self._cache:
            c = np.cross(self.V[self.F[:, 1]] - self.V[self.F[:, 0]], self.V[self.F[:, 2]] - self.V[self.F[:, 0]])
            a = np.linalg.norm(c, axis=1)
            self._cache["fa"] = (0.5 * a, c / np.maximum(a, 1e-30)[:, None])
        return self._cache["fa"]

    def samples(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(points, normals, weights): area-uniform samples; weight = the face's visibility (1 without)."""
        if "s" not in self._cache:
            area, nrm = self.face_area_normal()
            P, fi = sample_faces(self.V, self.F, area, N_SAMPLES, SEED)
            w = np.ones(len(P)) if self.vis is None else np.asarray(self.vis, dtype=np.float64)[fi]
            self._cache["s"] = (P, nrm[fi], w)
        return self._cache["s"]

    def dist_to(self, Q: np.ndarray, max_edge: float) -> np.ndarray:
        """Distance of points Q to this region's triangles (subdivided mesh + centroid tree cached per max_edge)."""
        key = ("dist", round(max_edge, 12))
        if key not in self._cache:
            V, F = subdivide_long(self.V, self.F, max_edge)
            self._cache[key] = (V, F, cKDTree(V[F].mean(1)))
        V, F, t = self._cache[key]
        return point_mesh_distance(Q, V, F, k=LOSS_K, tree=t)

    def tree(self) -> cKDTree:
        if "t" not in self._cache:
            self._cache["t"] = cKDTree(self.samples()[0])
        return self._cache["t"]

    @property
    def area(self) -> float:
        return float(self.face_area_normal()[0].sum())

    def visible_area(self) -> float:
        a = self.face_area_normal()[0]
        return float(a.sum() if self.vis is None else (a * self.vis).sum())


@dataclass(frozen=True)
class Level:
    """Level of detail: `budget` triangles; `resolution` = detail size below which a term drops detail."""
    name: str
    budget: int | None
    resolution: float

    @staticmethod
    def for_budget(budget: int | None, area: float, diag: float, name: str | None = None) -> "Level":
        """Resolution = mean edge of `budget` uniform triangles on `area`; budget None = 'min' = the coarsest level
        (resolution = diag: every detail is dropped, curved terms take their minimum segment counts)."""
        if budget is None:
            return Level(name or "min", None, diag)
        return Level(name or str(budget), int(budget), math.sqrt(4.0 * area / (math.sqrt(3.0) * max(1, budget))))


@dataclass
class Candidate:
    family: str
    params: dict[str, Any]


@dataclass
class Fit:
    family: str
    params: dict[str, Any]
    loss: float                       # common loss (units of h)
    parts: dict[str, float]           # its components (dist_in, dist_out, sil, nrm)


@dataclass
class Emission:
    V: np.ndarray
    F: np.ndarray
    strokes: list[dict[str, Any]] = field(default_factory=list)   # guides.json strokes (points as lists)
    loops: list[dict[str, Any]] = field(default_factory=list)     # guides.json loops
    dropped: list[str] = field(default_factory=list)              # detail dropped at this level (e.g. 'bevel r=..')
    residual_faces: np.ndarray | None = None                      # FYM-FS11: faces that copy the input (free-form)


class TermFamily:
    """Base class of a term family (see the module docstring for the contract)."""
    name = "abstract"
    expensive = False         # True: fitted only when the cheap families leave the region badly explained (see search)
    whole_shape = False       # True (FYM-FS11): one fit describes the WHOLE region (e.g. a boundary representation);
                              # it is not part of the greedy set search but competes with its finished program by
                              # description length (`description_bits`), see `search`

    def propose(self, region: Region) -> list[Candidate]:
        raise NotImplementedError

    def fit(self, cand: Candidate, region: Region) -> Fit:
        raise NotImplementedError

    def emit(self, params: dict[str, Any], level: Level) -> Emission:
        raise NotImplementedError

    def describe(self, params: dict[str, Any]) -> str:
        raise NotImplementedError

    def complexity(self, params: dict[str, Any]) -> int:
        raise NotImplementedError

    # helper every family may use: the common loss of params drawn at the fit level
    def scored(self, params: dict[str, Any], region: Region) -> Fit:
        em = self.emit(params, fit_level(region))
        loss, parts = common_loss(region, em.V, em.F)
        return Fit(self.name, params, loss, parts)


_REGISTRY: dict[str, TermFamily] = {}


def register(fam: TermFamily) -> TermFamily:
    if fam.name in _REGISTRY and type(_REGISTRY[fam.name]) is not type(fam):
        raise ValueError(f"term family name clash: {fam.name}")
    _REGISTRY[fam.name] = fam
    return fam


def families() -> dict[str, TermFamily]:
    for m in FAMILY_MODULES:
        importlib.import_module(m)
    return dict(sorted(_REGISTRY.items()))


def fit_level(region: Region) -> Level:
    return Level("fit", None, FIT_LEVEL_RES_H * region.h)


# ---------------------------------------------------------------- geometry helpers

def sample_faces(V: np.ndarray, F: np.ndarray, area: np.ndarray, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic area-weighted surface samples (points, face index)."""
    rng = np.random.default_rng(seed)
    tot = float(area.sum())
    if tot <= 0 or len(F) == 0:
        return np.zeros((0, 3)), np.zeros(0, dtype=np.int64)
    fi = rng.choice(len(F), size=n, p=area / tot)
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    b0, b1, b2 = 1 - s, s * (1 - r2), s * r2
    P = b0[:, None] * V[F[fi, 0]] + b1[:, None] * V[F[fi, 1]] + b2[:, None] * V[F[fi, 2]]
    return P, fi


def _silhouettes(P: np.ndarray, lo: np.ndarray, span: float) -> list[np.ndarray]:
    out = []
    for ax in range(3):
        a, b = [i for i in range(3) if i != ax]
        ij = np.floor((P[:, [a, b]] - lo[[a, b]]) / span * SIL_RES).astype(int).clip(0, SIL_RES - 1)
        img = np.zeros((SIL_RES, SIL_RES), bool)
        img[ij[:, 0], ij[:, 1]] = True
        img = ndimage.binary_fill_holes(ndimage.binary_closing(img, iterations=2))
        out.append(img)
    return out


def subdivide_long(V: np.ndarray, F: np.ndarray, max_edge: float, max_faces: int = 400000) -> tuple[np.ndarray, np.ndarray]:
    """1-to-4 midpoint split of the triangles with an edge longer than max_edge (geometry only; for distance queries)."""
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    for _ in range(12):
        L = np.linalg.norm(V[F[:, [1, 2, 0]]] - V[F], axis=2).max(1)
        big = L > max_edge
        if not big.any() or len(F) + 3 * int(big.sum()) > max_faces:
            break
        B = F[big]
        m01, m12, m20 = [(V[B[:, i]] + V[B[:, j]]) / 2 for i, j in ((0, 1), (1, 2), (2, 0))]
        n0 = len(V)
        k = len(B)
        V = np.vstack([V, m01, m12, m20])
        a, b, c = n0 + np.arange(k), n0 + k + np.arange(k), n0 + 2 * k + np.arange(k)
        F = np.vstack([F[~big], np.column_stack([B[:, 0], a, c]), np.column_stack([a, B[:, 1], b]),
                       np.column_stack([c, b, B[:, 2]]), np.column_stack([a, b, c])])
    return V, F


def point_mesh_distance(Q: np.ndarray, V: np.ndarray, F: np.ndarray, max_edge: float = np.inf, k: int = 8,
                        tree: cKDTree | None = None) -> np.ndarray:
    """Distance of points Q to the triangles F: exact point-triangle distance (Ericson's closest point) over the k
    triangles with the nearest centroids, after splitting triangles longer than max_edge (so the containing triangle is
    among the k nearest centroids)."""
    if len(F) == 0:
        return np.full(len(Q), np.inf)
    if tree is None:
        V, F = subdivide_long(V, F, max_edge)
        tree = cKDTree(V[F].mean(1))
    k = int(min(k, len(F)))
    if len(Q) > 100_000:  # chunk large queries (e.g. 2M-triangle explained_mask) so peak RAM stays < 50 MB
        out = np.empty(len(Q), dtype=np.float64)
        for s in range(0, len(Q), 100_000):
            out[s:s + 100_000] = point_mesh_distance(Q[s:s + 100_000], V, F, max_edge, k=k, tree=tree)
        return out
    _, J = tree.query(Q, k=k)
    J = J.reshape(len(Q), k)
    best = np.full(len(Q), np.inf)
    for col in range(k):
        T = V[F[J[:, col]]]
        a, b, c = T[:, 0], T[:, 1], T[:, 2]
        best = np.minimum(best, np.linalg.norm(Q - _closest_on_tri(Q, a, b, c), axis=1))
    return best


def _closest_on_tri(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    dot = lambda x, y: np.einsum("ij,ij->i", x, y)  # noqa: E731
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = dot(ab, ap), dot(ac, ap)
    bp = p - b
    d3, d4 = dot(ab, bp), dot(ac, bp)
    cp = p - c
    d5, d6 = dot(ab, cp), dot(ac, cp)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    den = np.where(np.abs(va + vb + vc) > 1e-300, va + vb + vc, 1e-300)
    v = vb / den
    w = vc / den
    res = a + ab * v[:, None] + ac * w[:, None]
    # edge / vertex regions (later assignments take precedence in Ericson's order, so apply in reverse)
    with np.errstate(divide="ignore", invalid="ignore"):
        m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
        t = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        res = np.where(m[:, None], b + (c - b) * t[:, None], res)
        m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
        t = d2 / (d2 - d6)
        res = np.where(m[:, None], a + ac * t[:, None], res)
        m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
        t = d1 / (d1 - d3)
        res = np.where(m[:, None], a + ab * t[:, None], res)
    res = np.where(((d6 >= 0) & (d5 <= d6))[:, None], c, res)
    res = np.where(((d3 >= 0) & (d4 <= d3))[:, None], b, res)
    res = np.where(((d1 <= 0) & (d2 <= 0))[:, None], a, res)
    return res


def winding_number(V: np.ndarray, F: np.ndarray, Q: np.ndarray, chunk: int = 256) -> np.ndarray:
    """Generalised winding number of points Q w.r.t. the triangle mesh (Jacobson et al. 2013, solid-angle sum):
    ~1 inside a closed outward mesh, ~0 outside, ~0.5 on its surface."""
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    out = np.zeros(len(Q))
    step = max(1, int(chunk * 2000 / max(len(F), 1)))
    for s in range(0, len(Q), step):
        q = Q[s:s + step, None, :]
        a, b, c = A[None] - q, B[None] - q, C[None] - q
        la, lb, lc = (np.linalg.norm(x, axis=2) for x in (a, b, c))
        num = np.einsum("mfi,mfi->mf", a, np.cross(b, c))
        den = (la * lb * lc + np.einsum("mfi,mfi->mf", a, b) * lc + np.einsum("mfi,mfi->mf", b, c) * la
               + np.einsum("mfi,mfi->mf", c, a) * lb)
        out[s:s + step] = (2 * np.arctan2(num, den)).sum(1) / (4 * np.pi)
    return out


class SolidSkin:
    """FYM-FS6: the whole closed input skin as an inside / outside oracle for the CSG-aware loss (region hint "skin").

    query(Q) -> (unsigned distance to the skin, sign): the sign is that of (q - closest point) . n of the closest
    triangle (the pseudo-normal test of Baerentzen & Aanaes 2005, face normal only: exact away from edges, and only
    points deeper than `buried_tol` are ever treated as inside, so the edge / vertex cases do not matter)."""

    def __init__(self, V: np.ndarray, F: np.ndarray, buried_tol: float, max_edge: float):
        V, F = subdivide_long(np.asarray(V, float), np.asarray(F, np.int64), max_edge)
        self.V, self.F = V, F
        c = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        self.n = c / np.maximum(np.linalg.norm(c, axis=1), 1e-30)[:, None]
        self.tree = cKDTree(V[F].mean(1))
        self.buried_tol = float(buried_tol)
        # angle-weighted vertex pseudo-normals and edge normals (sum of the two faces): the sign is exact when the
        # closest point lies on an edge or a vertex too (thin fins, sharp creases)
        vn = np.zeros_like(V)
        for k in range(3):
            e1 = V[F[:, (k + 1) % 3]] - V[F[:, k]]
            e2 = V[F[:, (k + 2) % 3]] - V[F[:, k]]
            cosang = np.einsum("ij,ij->i", e1, e2) / np.maximum(np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1), 1e-30)
            np.add.at(vn, F[:, k], self.n * np.arccos(np.clip(cosang, -1, 1))[:, None])
        self.vn = vn
        Ek = np.sort(np.stack([F[:, [1, 2]], F[:, [2, 0]], F[:, [0, 1]]], 1), axis=2).reshape(-1, 2)  # edge opposite vertex k
        _, inv = np.unique(Ek, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        en = np.zeros((int(inv.max()) + 1, 3))
        np.add.at(en, inv, np.repeat(self.n, 3, axis=0))
        self.en = en
        self.edge_of = inv.reshape(-1, 3)

    def enable_gwn(self, V: np.ndarray, F: np.ndarray, cells: int = 28, cluster_div: float = 60.0) -> None:
        """Robust far-field sign (FYM-FS6): the generalised winding number (Jacobson, Kavan & Sorkine-Hornung 2013) of
        a vertex-clustered copy of the skin, sampled on a coarse grid; used for points farther than 1.5 grid cells
        from the skin, where a nearest-feature sign can be fooled by non-manifold fins or flipped scraps."""
        V = np.asarray(V, float)
        F = np.asarray(F, np.int64)
        lo, hi = V.min(0), V.max(0)
        diag = float(np.linalg.norm(hi - lo))
        q = np.floor((V - lo) / (diag / cluster_div)).astype(np.int64)
        _, rep, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
        inv = inv.reshape(-1)
        Fc = inv[F]
        Fc = Fc[(Fc[:, 0] != Fc[:, 1]) & (Fc[:, 1] != Fc[:, 2]) & (Fc[:, 2] != Fc[:, 0])]
        Vc = np.zeros((len(rep), 3))
        np.add.at(Vc, inv, V)
        Vc /= np.bincount(inv, minlength=len(rep))[:, None]
        cell = float((hi - lo).max()) / cells
        lo_g = lo - 2 * cell
        shape = np.ceil((hi + 2 * cell - lo_g) / cell).astype(int) + 1
        axes = [lo_g[i] + cell * np.arange(shape[i]) for i in range(3)]
        X = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        self.gwn = (lo_g, cell, winding_number(Vc, Fc, X).reshape(shape))

    def _gwn_at(self, Q: np.ndarray) -> np.ndarray:
        lo, cell, G = self.gwn
        x = (Q - lo) / cell
        i0 = np.clip(np.floor(x).astype(int), 0, np.array(G.shape) - 2)
        t = np.clip(x - i0, 0.0, 1.0)
        out = np.zeros(len(Q))
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    w = ((t[:, 0] if dx else 1 - t[:, 0]) * (t[:, 1] if dy else 1 - t[:, 1])
                         * (t[:, 2] if dz else 1 - t[:, 2]))
                    out += w * G[i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz]
        outside_box = np.any((x < 0) | (x > np.array(G.shape) - 1), axis=1)
        out[outside_box] = 0.0
        return out

    def query(self, Q: np.ndarray, k: int = LOSS_K) -> tuple[np.ndarray, np.ndarray]:
        best, sgn = self._query(Q, k)
        if getattr(self, "gwn", None) is not None and len(Q):
            far = best > 1.5 * self.gwn[1]
            if far.any():
                sgn = sgn.copy()
                sgn[far] = np.where(self._gwn_at(np.asarray(Q, float)[far]) > 0.5, -1.0, 1.0)
        return best, sgn

    def _query(self, Q: np.ndarray, k: int = LOSS_K) -> tuple[np.ndarray, np.ndarray]:
        Q = np.asarray(Q, float)
        if len(Q) == 0:
            return np.zeros(0), np.zeros(0)
        if len(Q) > 100_000:  # bounded memory on residual grids
            parts = [self._query(Q[s:s + 100_000], k) for s in range(0, len(Q), 100_000)]
            return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
        k = int(min(k, len(self.F)))
        _, J = self.tree.query(Q, k=k)
        J = J.reshape(len(Q), k)
        best = np.full(len(Q), np.inf)
        bj = np.zeros(len(Q), np.int64)
        bc = np.zeros_like(Q)
        for col in range(k):
            T = self.V[self.F[J[:, col]]]
            cp = _closest_on_tri(Q, T[:, 0], T[:, 1], T[:, 2])
            d = np.linalg.norm(Q - cp, axis=1)
            better = d < best
            best = np.where(better, d, best)
            bj = np.where(better, J[:, col], bj)
            bc = np.where(better[:, None], cp, bc)
        # feature of the closest point: barycentric weights in the closest triangle
        Tb = self.V[self.F[bj]]
        a0, a1, a2 = Tb[:, 0], Tb[:, 1], Tb[:, 2]
        v0, v1, v2 = a1 - a0, a2 - a0, bc - a0
        d00, d01, d11 = (np.einsum("ij,ij->i", x, y) for x, y in ((v0, v0), (v0, v1), (v1, v1)))
        d20, d21 = np.einsum("ij,ij->i", v2, v0), np.einsum("ij,ij->i", v2, v1)
        den = np.where(np.abs(d00 * d11 - d01 * d01) > 1e-300, d00 * d11 - d01 * d01, 1e-300)
        bv = (d11 * d20 - d01 * d21) / den
        bw = (d00 * d21 - d01 * d20) / den
        bary = np.column_stack([1 - bv - bw, bv, bw])
        eps = 1e-6
        small = bary < eps
        nrm = self.n[bj].copy()
        on_edge = small.sum(1) == 1
        if on_edge.any():
            k = np.argmax(small[on_edge], axis=1)          # the vertex opposite the edge
            nrm[on_edge] = self.en[self.edge_of[bj[on_edge], k]]
        on_vert = small.sum(1) >= 2
        if on_vert.any():
            k = np.argmax(bary[on_vert], axis=1)
            nrm[on_vert] = self.vn[self.F[bj[on_vert], k]]
        sgn = np.sign(np.einsum("ij,ij->i", Q - bc, nrm))
        return best, sgn


# ---------------------------------------------------------------- THE common loss (defined once)

def common_loss(region: Region, Vp: np.ndarray, Fp: np.ndarray, owner: np.ndarray | None = None,
                solids: list[tuple[np.ndarray, np.ndarray]] | None = None) -> tuple[float, dict[str, float]]:
    """Loss of a candidate surface (Vp, Fp) against the region, in units of h (lower is better).

    UNION of several terms (FYM-FS1b): `owner` = the term index of every candidate face and `solids` = each term's
    closed mesh (any level): a candidate sample that lies inside or on ANOTHER term (generalised winding number > 0.4)
    is interior to the union and is left out of dist_out, the normal term and the silhouette (two boxes of an L, a boss
    sunk into a plate: the buried faces are not invented surface).

    loss = dist_in + dist_out + W_SIL * (1 - silhouette IoU) + W_NRM * normal deviation
      dist_in : visibility-weighted mean exact distance input samples -> candidate triangles (capped at DIST_CAP_H)
      dist_out: mean exact distance candidate samples -> input triangles (capped): the candidate must not invent surface
      sil     : mean IoU of the three axis-aligned orthographic silhouettes (sample rasters, SIL_RES^2)
      nrm     : visibility-weighted mean (1 - n_in . n_cand) of the nearest candidate sample (signed: inside-out costs)
    """
    P, N, w = (x[:LOSS_SAMPLES] for x in region.samples())
    h = max(region.h, float(region.hints.get("loss_unit", 0.0)) if region.hints else 0.0, 1e-12)
    if len(Fp) == 0 or len(P) == 0:
        return float("inf"), {"dist_in": DIST_CAP_H, "dist_out": DIST_CAP_H, "sil": 0.0, "nrm": 2.0}
    Vp = np.asarray(Vp, np.float64)
    Fp = np.asarray(Fp, np.int64)
    c = np.cross(Vp[Fp[:, 1]] - Vp[Fp[:, 0]], Vp[Fp[:, 2]] - Vp[Fp[:, 0]])
    ap = 0.5 * np.linalg.norm(c, axis=1)
    np_ = c / np.maximum(2 * ap, 1e-30)[:, None]
    Q, qi = sample_faces(Vp, Fp, ap, LOSS_SAMPLES, SEED + 1)
    if len(Q) == 0:
        return float("inf"), {"dist_in": DIST_CAP_H, "dist_out": DIST_CAP_H, "sil": 0.0, "nrm": 2.0}
    skin = region.hints.get("skin") if region.hints else None
    d_skin = None
    if skin is not None:
        # FYM-FS6 CSG-aware loss: a candidate sample buried inside the input SOLID (deeper than the skin's noise
        # allowance) is interior to the union of the scene's parts (a cube face under a ball, a box side inside its
        # neighbour): it is left out of dist_out, the normal term and the silhouette; the rest is measured against
        # the WHOLE visible skin (not only this region), so surface shared with a neighbour is not invented surface.
        d_skin, sgn = skin.query(Q)
        keep = ~((sgn < 0) & (d_skin > skin.buried_tol))
        if keep.sum() >= 16:
            Q, qi, d_skin = Q[keep], qi[keep], d_skin[keep]
        else:
            Q, qi, d_skin = Q[:0], qi[:0], d_skin[:0]
        if len(Q) == 0:
            return float("inf"), {"dist_in": DIST_CAP_H, "dist_out": DIST_CAP_H, "sil": 0.0, "nrm": 2.0}
    if owner is not None and solids is not None and len(solids) > 1:
        oq = np.asarray(owner)[qi]
        hidden = np.zeros(len(Q), bool)
        for t, (Vs, Fs) in enumerate(solids):
            m = oq != t
            if m.any() and len(Fs):
                hidden[m] |= winding_number(np.asarray(Vs, float), np.asarray(Fs, np.int64), Q[m]) > 0.4
        if (~hidden).sum() >= 16:
            Q, qi = Q[~hidden], qi[~hidden]
            if d_skin is not None:
                d_skin = d_skin[~hidden]
    tq = cKDTree(Q)
    _, j = tq.query(P)
    me = max(2.0 * h, region.diag / LOSS_EDGE_DIV)
    d_in = point_mesh_distance(P, Vp, Fp, me, k=LOSS_K)
    ws = max(float(w.sum()), 1e-12)
    dist_in = float((np.minimum(d_in / h, DIST_CAP_H) * w).sum() / ws)
    d_out = region.dist_to(Q, me) if d_skin is None else np.minimum(d_skin, region.dist_to(Q, me))
    dist_out = float(np.minimum(d_out / h, DIST_CAP_H).mean())
    nrm = float(((1.0 - np.einsum("ij,ij->i", N, np_[qi[j]])) * w).sum() / ws)
    lo = np.minimum(P.min(0), Q.min(0))
    span = float(max((np.maximum(P.max(0), Q.max(0)) - lo).max(), 1e-12)) * (1 + 1e-9)
    ious = []
    for a, b in zip(_silhouettes(P, lo, span), _silhouettes(Q, lo, span)):
        u = np.logical_or(a, b).sum()
        ious.append(float(np.logical_and(a, b).sum() / u) if u else 1.0)
    sil = float(np.mean(ious))
    loss = dist_in + dist_out + W_SIL * (1.0 - sil) + W_NRM * nrm
    return loss, {"dist_in": dist_in, "dist_out": dist_out, "sil": sil, "nrm": nrm}


def explained_mask(region: Region, Vp: np.ndarray, Fp: np.ndarray, tol_h: float = 3.0) -> np.ndarray:
    """Per input face: its centroid lies within tol_h x h of the candidate triangles (exact point-triangle distance)."""
    if len(Fp) == 0:
        return np.zeros(len(region.F), bool)
    d = point_mesh_distance(region.V[region.F].mean(1), np.asarray(Vp, np.float64), np.asarray(Fp, np.int64),
                            max(2.0 * region.h, region.diag / LOSS_EDGE_DIV), k=LOSS_K)
    return d <= tol_h * region.h


# ---------------------------------------------------------------- the search (family-agnostic)

@dataclass
class Program:
    terms: list[Fit]
    loss: float                 # common loss of the union of the accepted terms against the region
    explained: np.ndarray       # per input face
    accepted: bool
    mdl: dict[str, Any] | None = None   # FYM-FS11: the description-length comparison with a whole-shape term (if any)
    alternative: "Program | None" = None  # FYM-FS11: the losing program of that comparison (re-priced per level)


# ---------------------------------------------------------------- FYM-FS11: description length (one currency)
#
# Two-part minimum description length (Rissanen 1978, 'Modeling by shortest data description', Automatica 14(5)
# 465-471; the asymptotic parameter cost (k/2) log n is the same penalty as Schwarz 1978, 'Estimating the dimension of a
# model', Ann. Statist. 6(2) 461-464):  L(model) + L(data | model), in bits, for ANY program (no per-family constant):
#   L(model)        = k/2 * log2(n)          k = free parameters of the program, n = MDL_SAMPLES input samples
#   L(data | model) = sum over the n input samples AND n candidate samples of
#                       covered   (distance d <= MDL_COVER_H h, on a non-residual part): 1 + 2 log2(1 + d / delta) bits
#                                 (Elias gamma code of the distance quantised at delta, plus a sign bit)
#                       uncovered (farther, or on a residual / free-form part): 3 log2(diag / delta) bits = the point
#                                 sent verbatim at resolution delta ("uncovered area x error")
#   delta = the quantisation step: h for the search, max(h, CHORD_FRAC x level resolution) at a level.
# Candidate samples count too (a program that invents surface pays for it), buried ones (inside another term of the
# union) are left out as in common_loss.
MDL_SAMPLES = 2500
MDL_COVER_H = 3.0          # the explained_mask tolerance: a sample farther than 3 h is not explained by the program


def _code_bits(d: np.ndarray, residual: np.ndarray, delta: float, diag: float) -> np.ndarray:
    verbatim = 3.0 * math.log2(max(diag / max(delta, 1e-30), 2.0))
    cov = (d <= MDL_COVER_H * delta) & ~residual
    return np.where(cov, 1.0 + 2.0 * np.log2(1.0 + d / max(delta, 1e-30)), verbatim)


def description_bits(region: Region, parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]], k: int,
                     delta: float | None = None) -> dict[str, float]:
    """Description length (bits) of a program drawn as `parts` = [(V, F, residual_face_mask), ...] (one per term;
    residual_face_mask marks faces that only copy the input: free-form / cooked) with k free parameters.
    parts == [] is the NULL program (the whole region cooked: every sample sent verbatim)."""
    P, _, w = (x[:MDL_SAMPLES] for x in region.samples())
    n = len(P)
    delta = float(delta if delta is not None else region.h)
    diag = max(region.diag, 1e-12)
    ws = w / max(float(w.mean()), 1e-12)
    l_model = 0.5 * k * math.log2(max(n, 2))
    if not parts:
        bits_in = float((_code_bits(np.full(n, np.inf), np.ones(n, bool), delta, diag) * ws).sum())
        return {"bits": bits_in, "model_bits": 0.0, "data_in_bits": bits_in, "data_out_bits": 0.0, "k": 0,
                "covered_share": 0.0, "delta": delta}
    Vs, Fs, Rs, own, off = [], [], [], [], 0
    for t, (V, F, R) in enumerate(parts):
        Vs.append(np.asarray(V, float))
        Fs.append(np.asarray(F, np.int64) + off)
        Rs.append(np.asarray(R, bool) if R is not None else np.zeros(len(F), bool))
        own.append(np.full(len(F), t))
        off += len(V)
    Vp, Fp, Rp, Op = np.vstack(Vs), np.vstack(Fs), np.concatenate(Rs), np.concatenate(own)
    if len(Fp) == 0:
        return description_bits(region, [], 0, delta)
    me = max(2.0 * region.h, region.diag / LOSS_EDGE_DIV)
    Vd, Fd = subdivide_long(Vp, Fp, me)
    # face of origin of the subdivided triangles: subdivide_long keeps no map, so classify by nearest original face
    tree = cKDTree(Vp[Fp].mean(1))
    d_in = point_mesh_distance(P, Vd, Fd, k=LOSS_K, tree=cKDTree(Vd[Fd].mean(1)))
    _, near = tree.query(P)
    bits_in = float((_code_bits(d_in, Rp[near], delta, diag) * ws).sum())
    c = np.cross(Vp[Fp[:, 1]] - Vp[Fp[:, 0]], Vp[Fp[:, 2]] - Vp[Fp[:, 0]])
    Q, qi = sample_faces(Vp, Fp, 0.5 * np.linalg.norm(c, axis=1), n, SEED + 1)
    hidden = np.zeros(len(Q), bool)
    if len(parts) > 1:
        for t, (V, F, _) in enumerate(parts):
            m = Op[qi] != t
            if m.any() and len(F):
                hidden[m] |= winding_number(np.asarray(V, float), np.asarray(F, np.int64), Q[m]) > 0.4
    Q, qi = Q[~hidden], qi[~hidden]
    d_out = region.dist_to(Q, me)
    bits_out = float(_code_bits(d_out, Rp[qi], delta, diag).sum()) * (n / max(len(Q), 1))
    cov = float(((d_in <= MDL_COVER_H * delta) & ~Rp[near]).mean())
    return {"bits": l_model + bits_in + bits_out, "model_bits": l_model, "data_in_bits": bits_in,
            "data_out_bits": bits_out, "k": int(k), "covered_share": cov, "delta": delta}


def program_bits(region: Region, fits: list[Fit], level: Level | None = None, delta: float | None = None) -> dict[str, float]:
    """description_bits of a program (its terms drawn at `level`, default the fit level)."""
    fam = families()
    lvl = level or fit_level(region)
    parts = []
    k = 0
    for f in fits:
        em = fam[f.family].emit(f.params, lvl)
        res = getattr(em, "residual_faces", None)
        parts.append((em.V, em.F, res if res is not None else np.zeros(len(em.F), bool)))
        k += int(fam[f.family].complexity(f.params))
    return description_bits(region, parts, k, delta)


def _union_emission(fits: list[Fit], level: Level) -> Emission:
    fam = families()
    Vs, Fs, strokes, loops, dropped = [], [], [], [], []
    off = 0
    for k, f in enumerate(fits):
        em = fam[f.family].emit(f.params, level)
        Vs.append(em.V)
        Fs.append(np.asarray(em.F) + off)
        off += len(em.V)
        for s in em.strokes:
            strokes.append({**s, "id": f"t{k}_{s['id']}"})
        for lp in em.loops:
            loops.append({**lp, "id": f"t{k}_{lp['id']}"})
        dropped += [f"t{k}: {d}" for d in em.dropped]
    if not Vs:
        return Emission(np.zeros((0, 3)), np.zeros((0, 3), np.int64))
    return Emission(np.vstack(Vs), np.vstack(Fs), strokes, loops, dropped)


def _union_xy(fits: list[Fit], level: Level) -> tuple[np.ndarray, np.ndarray]:
    em = _union_emission(fits, level)
    return em.V, em.F


SOLID_LEVEL_RES_H = 4.0   # terms are drawn this coarse (resolution 4 h) for the union inside test only


def union_loss(region: Region, fits: list[Fit], level: Level) -> tuple[float, dict[str, float]]:
    """Common loss of a SET of terms: their union surface (faces buried in another term do not count)."""
    fam = families()
    Vs, Fs, own, solids = [], [], [], []
    off = 0
    coarse = Level("solid", None, max(SOLID_LEVEL_RES_H * region.h, level.resolution))
    for k, f in enumerate(fits):
        em = fam[f.family].emit(f.params, level)
        Vs.append(em.V)
        Fs.append(np.asarray(em.F) + off)
        own.append(np.full(len(em.F), k))
        off += len(em.V)
        if len(fits) > 1:
            ec = fam[f.family].emit(f.params, coarse)
            solids.append((ec.V, ec.F))
    if not Vs:
        return float("inf"), {}
    return common_loss(region, np.vstack(Vs), np.vstack(Fs), np.concatenate(own), solids or None)


def search(region: Region, max_terms: int = 3, only: tuple[str, ...] | None = None,
           on_fit: Callable[[Fit], None] | None = None, expensive: bool = True) -> Program:
    """Greedy MDL set search: repeatedly add the candidate term that lowers loss + PRICE * complexity the most.

    Each round proposes on the still-unexplained part of the region (all families, `only` filters by name); the set's
    loss is the common loss of the union of its terms against the WHOLE region. Stops when no term lowers the
    objective or at `max_terms`. Accepted when the final loss <= ACCEPT_LOSS. Expensive families (`expensive=True` on
    the family) are fitted only in the first round on the whole region, only when `expensive` is set and no cheap
    family reached EXPENSIVE_IF_ABOVE; their fits enter the same comparison under the same loss."""
    fam = {k: v for k, v in families().items() if only is None or k in only}
    whole = {k: v for k, v in fam.items() if v.whole_shape}
    fam = {k: v for k, v in fam.items() if not v.whole_shape}
    chosen: list[Fit] = []
    best_obj = float("inf")
    best_loss = float("inf")
    explained = np.zeros(len(region.F), bool)
    lvl = fit_level(region)
    pool: list[Fit] = []
    for _ in range(max_terms):
        sub = region if not explained.any() else _subregion(region, _grow(region, ~explained, GROW_H))
        if sub is None:
            break
        best_round = None
        fits = []
        cheap = [n for n in sorted(fam) if not fam[n].expensive]
        dear = [n for n in sorted(fam) if fam[n].expensive]
        for name in cheap + dear:
            f = fam[name]
            if f.expensive and (chosen or sub is not region or not expensive
                                or min((t.loss for t in fits), default=math.inf) <= EXPENSIVE_IF_ABOVE):
                continue
            for cand in f.propose(sub):
                ft = f.fit(cand, sub)
                if on_fit:
                    on_fit(ft)
                if math.isfinite(ft.loss):
                    fits.append(ft)
        if chosen or sub is not region:
            # speed (FYM-FS1b): the union loss only for the TOP_UNION best by their own MDL objective on the sub-region
            fits = sorted(fits, key=lambda t: t.loss + PRICE * fam[t.family].complexity(t.params))[:TOP_UNION]
        sub_fits = _proposal_fits(region, explained, fam, on_fit)
        pool += fits + sub_fits
        for ft in fits + sub_fits:
            trial = chosen + [ft]
            if chosen or sub is not region or ft in sub_fits:
                loss = union_loss(region, trial, lvl)[0]
            else:
                loss = ft.loss
            obj = loss + PRICE * sum(fam[t.family].complexity(t.params) for t in trial)
            if best_round is None or obj < best_round[0] - 1e-12:
                best_round = (obj, loss, ft)
        if best_round is None or best_round[0] >= best_obj - 1e-9:
            break
        best_obj, best_loss, ft = best_round
        chosen.append(ft)
        em = _union_emission(chosen, lvl)
        explained = explained_mask(region, em.V, em.F)
        if explained.all():
            break
    if region.hints and region.hints.get("proposal_masks") and chosen:
        chosen, best_obj, best_loss = _exchange(region, chosen, pool, fam, lvl, best_obj, best_loss)
        explained = explained_mask(region, *_union_xy(chosen, lvl))
    prog = Program(chosen, best_loss, explained, bool(chosen) and best_loss <= ACCEPT_LOSS)
    return _whole_shape(region, prog, whole, on_fit) if whole else prog


def _whole_shape(region: Region, prog: Program, whole: dict[str, TermFamily],
                 on_fit: Callable[[Fit], None] | None) -> Program:
    """FYM-FS11: whole-shape candidates compete with the finished greedy program in ONE currency, the description
    length (`description_bits`). The greedy program is priced as accepted, else as the NULL program (the region
    cooked). A whole-shape fit must pass the same ACCEPT_LOSS as any program. No family proposing = `prog` returned
    unchanged (the same object: existing selections cannot move)."""
    cands = []
    for name, f in sorted(whole.items()):
        for cand in f.propose(region):
            ft = f.fit(cand, region)
            if on_fit:
                on_fit(ft)
            if math.isfinite(ft.loss):
                cands.append(ft)
    if not cands:
        return prog
    base = program_bits(region, prog.terms) if prog.accepted else description_bits(region, [], 0)
    rows = [{"program": "greedy" if prog.accepted else "null (cooked)",
             "families": [t.family for t in prog.terms] if prog.accepted else [], **base}]
    best = (base["bits"], None)
    for ft in cands:
        b = program_bits(region, [ft])
        rows.append({"program": ft.family, "families": [ft.family], "loss_h": ft.loss,
                     "accepted_loss": bool(ft.loss <= ACCEPT_LOSS), **b})
        if ft.loss <= ACCEPT_LOSS and b["bits"] < best[0] - 1e-9:
            best = (b["bits"], ft)
    mdl = {"rule": "min description bits (Rissanen 1978 two-part MDL; k/2 log2 n = Schwarz 1978)", "candidates": rows,
           "winner": "greedy" if best[1] is None and prog.accepted else ("null" if best[1] is None else best[1].family)}
    if best[1] is None:
        prog.mdl = mdl
        return prog
    ft = best[1]
    # the whole-shape term draws the WHOLE region closed (its free-form parts are the residual drawn inside it and
    # are already priced as uncovered): explained = what its emission covers
    em = families()[ft.family].emit(ft.params, fit_level(region))
    expl = explained_mask(region, em.V, em.F)
    alt = prog if prog.accepted else None
    return Program([ft], ft.loss, expl, True, mdl, alt)


EXCHANGE_POOL = 10    # FYM-FS6 exchange step: the best fits by their own loss that may replace a chosen term
EXCHANGE_PASSES = 2


def _exchange(region: Region, chosen: list[Fit], pool: list[Fit], fam: dict[str, TermFamily], lvl: Level,
              best_obj: float, best_loss: float) -> tuple[list[Fit], float, float]:
    """Exchange step after the greedy (FYM-FS6): each chosen term may be replaced by a pooled fit, or dropped, when
    that lowers the SAME objective (union loss + MDL price). Greedy forward selection keeps a term that was best
    alone (one box over two fused boxes) even when a pair of better parts exists; one exchange pass fixes that
    (the swap move of greedy subset selection with exchange; bounded: EXCHANGE_PASSES x |chosen| x EXCHANGE_POOL)."""
    seen, uniq = set(), []
    for f in sorted(pool, key=lambda t: t.loss):
        key = (f.family, round(float(f.loss), 9))
        if key not in seen:
            seen.add(key)
            uniq.append(f)
    cand = uniq[:EXCHANGE_POOL]

    def objective(ts: list[Fit]) -> tuple[float, float]:
        loss = union_loss(region, ts, lvl)[0] if len(ts) > 1 else common_loss(region, *_union_xy(ts, lvl))[0]
        return loss + PRICE * sum(fam[t.family].complexity(t.params) for t in ts), loss

    cur = list(chosen)
    for _ in range(EXCHANGE_PASSES):
        improved = False
        for i in range(len(cur)):
            options = [cur[:i] + [c] + cur[i + 1:] for c in cand if c is not cur[i]]
            if len(cur) > 1:
                options.append(cur[:i] + cur[i + 1:])
            for opt in options:
                o, lo = objective(opt)
                if o < best_obj - 1e-9:
                    cur, best_obj, best_loss, improved = opt, o, lo, True
                    break
            if improved:
                break
        if not improved:
            break
    return cur, best_obj, best_loss


PROPOSAL_MIN_FACES = 40   # FYM-FS6 facet proposals: a facet neighbourhood with fewer faces is not proposed on
PROPOSAL_TOP = 2          # ... and only the best PROPOSAL_TOP fits per neighbourhood (own loss) get the union loss


def _proposal_fits(region: Region, explained: np.ndarray, fam: dict[str, TermFamily],
                   on_fit: Callable[[Fit], None] | None) -> list[Fit]:
    """FYM-FS6: candidates proposed and fitted on facet neighbourhoods (region hint "proposal_masks": face masks, e.g.
    a facet between creases + its adjacent facets, scene_split.facet_neighbourhoods) that are still mostly
    unexplained. A box fused with its neighbour on a shared floor plane is then proposed from its own top + sides
    (the hypothesise-from-a-subset step of RANSAC shape detection, Schnabel, Wahl & Klein 2007), and every such
    fit is scored by the same union loss against the WHOLE region (cheap families only)."""
    masks = region.hints.get("proposal_masks") if region.hints else None
    if not masks:
        return []
    out: list[Fit] = []
    for m in masks[:16]:
        m = np.asarray(m, bool)
        if len(m) != len(region.F):
            continue
        free = m & ~explained
        if free.sum() < PROPOSAL_MIN_FACES or free.sum() < 0.5 * m.sum():
            continue
        sub = _subregion(region, m)
        if sub is None:
            continue
        local: list[Fit] = []
        for name in sorted(fam):
            f = fam[name]
            if f.expensive:
                continue
            for cand in f.propose(sub):
                ft = f.fit(cand, sub)
                if on_fit:
                    on_fit(ft)
                if math.isfinite(ft.loss):
                    local.append(ft)
        local.sort(key=lambda t: t.loss + PRICE * fam[t.family].complexity(t.params))
        out += local[:PROPOSAL_TOP]
    return out


GROW_H = 4.0   # the unexplained part is grown back by this band (h) before proposing: the explained test cut a 3 h band


def _grow(region: Region, mask: np.ndarray, band_h: float) -> np.ndarray:
    """Faces within band_h x h of a masked face (centroid distance): a term proposed on the unexplained part sees its
    junction with the terms already found (so its hidden side reaches into them instead of floating 3 h short)."""
    if not mask.any() or mask.all():
        return mask
    cen = region.V[region.F].mean(1)
    d, _ = cKDTree(cen[mask]).query(cen, distance_upper_bound=band_h * region.h)
    return mask | np.isfinite(d)


def _subregion(region: Region, mask: np.ndarray) -> Region | None:
    if mask.sum() < 4:
        return None
    F = region.F[mask]
    used, inv = np.unique(F, return_inverse=True)
    return Region(region.V[used], inv.reshape(F.shape), None if region.vis is None else region.vis[mask], region.h,
                  region.hints)


def emit_program(prog: Program, level: Level) -> Emission:
    """The program's terms drawn at `level` (concatenated; overlapping solids are the caller's to union)."""
    return _union_emission(prog.terms, level)


def guides_doc(em: Emission, asset: str) -> dict[str, Any]:
    """A guides.json (version 1, docs/API.md section 3) of the found program's curves / edges / loops."""
    return {"version": 1,
            "meta": {"asset": asset, "model": "fymesher function search (scripts/structure/terms)",
                     "note": "auto: strokes = term feature edges / axes, loops = term rims (exact) at the emitted level"},
            "strokes": em.strokes, "loops": em.loops}


def program_doc(prog: Program) -> list[dict[str, Any]]:
    fam = families()
    return [{"family": t.family, "math": fam[t.family].describe(t.params), "params": t.params,
             "complexity": fam[t.family].complexity(t.params), "loss": t.loss, "loss_parts": t.parts} for t in prog.terms]


# ---------------------------------------------------------------- the smallest complete family (an example to copy)

class ExampleSphere(TermFamily):
    """sphere(c, r): the smallest complete term family; copy this to start a new one."""
    name = "sphere"

    def propose(self, region: Region) -> list[Candidate]:
        P = region.samples()[0]
        c = P.mean(0)
        return [Candidate(self.name, {"c": c.tolist(), "r": float(np.linalg.norm(P - c, axis=1).mean())})]

    def fit(self, cand: Candidate, region: Region) -> Fit:
        P = region.samples()[0]
        # algebraic sphere fit |p|^2 = 2 c.p + (r^2 - |c|^2): linear least squares
        A = np.column_stack([2 * P, np.ones(len(P))])
        sol, *_ = np.linalg.lstsq(A, (P * P).sum(1), rcond=None)
        c = sol[:3]
        r = float(math.sqrt(max(sol[3] + c @ c, 1e-24)))
        return self.scored({"c": [float(x) for x in c], "r": r}, region)

    def emit(self, params: dict[str, Any], level: Level) -> Emission:
        c, r = np.asarray(params["c"], float), float(params["r"])
        # latitude / longitude rings: chord error <= resolution (at least an octahedron-like 4 x 3)
        n = segments_for_chord(r, 2 * math.pi, CHORD_FRAC * level.resolution, k_min=4)
        m = max(2, n // 2)
        th = np.linspace(0, math.pi, m + 1)[1:-1]
        ph = np.arange(n) * 2 * math.pi / n
        ring = np.array([[math.sin(t) * math.cos(p), math.sin(t) * math.sin(p), math.cos(t)] for t in th for p in ph])
        V = np.vstack([[0, 0, 1], ring, [0, 0, -1]]) * r + c
        F = []
        for i in range(n):
            F.append([0, 1 + i, 1 + (i + 1) % n])
        for a in range(len(th) - 1):
            for i in range(n):
                p0, p1 = 1 + a * n + i, 1 + a * n + (i + 1) % n
                F += [[p0, p0 + n, p1], [p1, p0 + n, p1 + n]]
        last = 1 + (len(th) - 1) * n
        for i in range(n):
            F.append([last + i, len(V) - 1, last + (i + 1) % n])
        eq = [V[1 + (len(th) // 2) * n + i].tolist() for i in range(n)] if len(th) % 2 == 1 else []
        loops = [{"id": "equator", "points": eq, "keep": "soft", "extra_loops": 0, "source": "auto"}] if eq else []
        return Emission(V, np.asarray(F, np.int64), [], loops)

    def describe(self, params: dict[str, Any]) -> str:
        c = params["c"]
        return f"sphere(c=({c[0]:.4g}, {c[1]:.4g}, {c[2]:.4g}), r={params['r']:.4g})"

    def complexity(self, params: dict[str, Any]) -> int:
        return 4


def segments_for_chord(r: float, angle: float, tol: float, k_min: int = 1, k_max: int = 256) -> int:
    """Fewest segments for an arc of radius r over `angle` with chord error (sagitta) <= tol."""
    if r <= 0 or tol <= 0:
        return k_max
    if tol >= r:
        return k_min
    k = math.ceil(angle / (2.0 * math.acos(max(-1.0, 1.0 - tol / r))))
    return int(min(k_max, max(k_min, k)))


register(ExampleSphere())
