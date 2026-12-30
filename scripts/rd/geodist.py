"""FYM-RD2 geometric distance of every candidate mesh to the source, in numpy, INCLUDING the displaced geometry of the
height-map arm (RD1 scored arm e on renders only; its bench-score distance ran on the undisplaced base).

- `point_triangle_distance`: exact closest-point distance of points to triangles (Ericson, "Real-Time Collision
  Detection", 2005, sec. 5.1.5, vectorised);
- `MeshDistance`: the candidate triangles of each point = the triangles of its nearest dense surface samples and
  its nearest triangle centroids; exact point-triangle distance to those (an upper bound at most one sample spacing
  above the true distance; `exact_share` = the points proven exact by the centroid test);
- `two_sided`: area-weighted samples on each surface (fixed seed), distance to the other surface's triangles, both
  directions; mean / rms / p95 / max, relative to the SOURCE bounding-box diagonal. Not visibility-weighted (unlike
  `fymesher bench-score`): inner surfaces count;
- `displace`: arm e as Blender renders it (scripts/rd/_blender_rd_render.py `apply_height`): positions welded (merge
  by distance), midpoint subdivision (1 -> 4) to the triangle count closest to Blender's Simple subdivision at the
  rendered level and at most CAP_TRIS (the 400k python cap of the brief), vertex normals of the subdivided welded mesh
  (corner-angle weighted, as Blender), displacement (value - 0.5) x strength along the normal, value = the decoded
  8-bit height map sampled bilinearly at the vertex UV (glTF UV: row = v x H of the PNG, as `run_rd.sample_basecolor`).

    python scripts/rd/run_rd.py --model <id> --step geod --work DIR    (writes DIR/<id>/geod.json)
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

CAP_TRIS = 400_000
N_SAMPLES = 100_000
K_NEAR = 16
SEED = 20261216


# ------------------------------------------------------------------------------------------------ point-triangle
def point_triangle_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Distance of points p (..., 3) to triangles (a, b, c) (..., 3), broadcast. Ericson 5.1.5 region tests."""
    ab, ac, ap = b - a, c - a, p - a
    d1 = (ab * ap).sum(-1)
    d2 = (ac * ap).sum(-1)
    bp = p - b
    d3 = (ab * bp).sum(-1)
    d4 = (ac * bp).sum(-1)
    cp = p - c
    d5 = (ab * cp).sum(-1)
    d6 = (ac * cp).sum(-1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    eps = 1e-300
    # default: interior (barycentric)
    denom = va + vb + vc
    denom = np.where(np.abs(denom) < eps, eps, denom)
    v = vb / denom
    w = vc / denom
    q = a + ab * v[..., None] + ac * w[..., None]

    def put(mask, val):
        nonlocal q
        q = np.where(mask[..., None], val, q)

    # edge BC
    m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    t = (d4 - d3) / np.where(np.abs((d4 - d3) + (d5 - d6)) < eps, eps, (d4 - d3) + (d5 - d6))
    put(m, b + (c - b) * t[..., None])
    # edge AC
    m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    t = d2 / np.where(np.abs(d2 - d6) < eps, eps, d2 - d6)
    put(m, a + ac * t[..., None])
    # Ericson's early-out order is A, B, AB, C, AC, BC, interior: applied here in reverse so the earlier test wins
    put((d6 >= 0) & (d5 <= d6), c)
    # edge AB
    m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    t = d1 / np.where(np.abs(d1 - d3) < eps, eps, d1 - d3)
    put(m, a + ab * t[..., None])
    put((d3 >= 0) & (d4 <= d3), b)
    put((d1 <= 0) & (d2 <= 0), a)
    return np.linalg.norm(p - q, axis=-1)


class MeshDistance:
    """Distance queries against one triangle mesh: exact point-triangle distance to a candidate set = the triangles of
    the K_NEAR nearest dense surface samples (>= 4 per triangle, >= DENSE samples in all) and of the 8 nearest
    triangle centroids. The result is an upper bound of the true distance that is at most the sample spacing above it
    (the nearest surface point has a sample within the covering radius, and the triangle holding that sample is a
    candidate); it is EXACT where the 8th centroid is farther than (distance + the largest triangle radius)."""

    DENSE = 400_000

    def __init__(self, P: np.ndarray, F: np.ndarray):
        from scipy.spatial import cKDTree

        self.P = np.asarray(P, np.float64)
        self.F = np.asarray(F, np.int64)
        tri = self.P[self.F]
        self.cen = tri.mean(1)
        self.rad = float(np.linalg.norm(tri - self.cen[:, None, :], axis=2).max()) if len(F) else 0.0
        self.tree = cKDTree(self.cen)
        n = max(self.DENSE, 4 * len(self.F))
        X, fi = sample_surface(self.P, self.F, n, SEED + 7, return_faces=True)
        self.sfi = fi
        self.stree = cKDTree(X)

    def query(self, X: np.ndarray, k: int = K_NEAR, chunk: int = 10000) -> tuple[np.ndarray, np.ndarray]:
        n = len(self.F)
        out = np.empty(len(X))
        exact = np.zeros(len(X), bool)
        kc = min(8, n)
        for s in range(0, len(X), chunk):
            x = X[s:s + chunk]
            dc, idc = self.tree.query(x, k=kc)
            if kc == 1:
                dc, idc = dc[:, None], idc[:, None]
            _, ids = self.stree.query(x, k=k)
            cand = np.concatenate([idc, self.sfi[ids]], 1)
            tri = self.P[self.F[cand]]
            d = point_triangle_distance(x[:, None, :], tri[:, :, 0], tri[:, :, 1], tri[:, :, 2]).min(1)
            out[s:s + chunk] = d
            exact[s:s + chunk] = (kc == n) | (dc[:, -1] > d + self.rad)
        return out, exact

    def _brute(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Every triangle (tests and small meshes only)."""
        tri = self.P[self.F]
        out = np.full(len(X), np.inf)
        for s in range(0, len(tri), 64):
            t = tri[s:s + 64]
            d = point_triangle_distance(X[:, None, :], t[None, :, 0], t[None, :, 1], t[None, :, 2]).min(1)
            out = np.minimum(out, d)
        return out, np.ones(len(X), bool)


def sample_surface(P: np.ndarray, F: np.ndarray, n: int, seed: int = SEED, return_faces: bool = False):
    """n area-weighted uniform points on the triangles (fixed seed: deterministic). With return_faces, at least one
    point per triangle of non-zero area comes first (so every triangle is reachable), then n area-weighted ones."""
    rng = np.random.default_rng(seed)
    tri = P[F]
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    if area.sum() <= 0:
        return (tri[:, 0][:n], np.arange(min(n, len(F)))) if return_faces else tri[:, 0][:n]
    fi = rng.choice(len(F), size=n, p=area / area.sum())
    if return_faces:
        fi = np.concatenate([np.arange(len(F)), fi])
        n = len(fi)
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    u, v = 1 - s, s * (1 - r2)
    w = s * r2
    t = tri[fi]
    X = t[:, 0] * u[:, None] + t[:, 1] * v[:, None] + t[:, 2] * w[:, None]
    return (X, fi) if return_faces else X


def _stats(d: np.ndarray, diag: float) -> dict[str, float]:
    return {"mean": float(d.mean() / diag), "rms": float(np.sqrt((d ** 2).mean()) / diag),
            "p95": float(np.percentile(d, 95) / diag), "max": float(d.max() / diag)}


def two_sided(src: tuple[np.ndarray, np.ndarray], cand: tuple[np.ndarray, np.ndarray], diag: float,
              n: int = N_SAMPLES, src_md: MeshDistance | None = None, src_samples: np.ndarray | None = None) -> dict:
    """Two-sided surface distance (relative to `diag`): candidate samples -> source triangles and source samples ->
    candidate triangles. `mean` = the average of the two one-sided means (symmetric)."""
    Ps, Fs = src
    Pc, Fc = cand
    src_md = src_md or MeshDistance(Ps, Fs)
    xs = src_samples if src_samples is not None else sample_surface(Ps, Fs, n, SEED)
    xc = sample_surface(Pc, Fc, n, SEED + 1)
    d_cs, e1 = src_md.query(xc)
    d_sc, e2 = MeshDistance(Pc, Fc).query(xs)
    a, b = _stats(d_cs, diag), _stats(d_sc, diag)
    return {"cand_to_src": a, "src_to_cand": b, "mean": 0.5 * (a["mean"] + b["mean"]),
            "rms": float(np.sqrt(0.5 * (a["rms"] ** 2 + b["rms"] ** 2))), "max": max(a["max"], b["max"]),
            "p95": max(a["p95"], b["p95"]), "exact_share": float(np.concatenate([e1, e2]).mean()),
            "n": int(n), "tris": int(len(Fc))}


# ------------------------------------------------------------------------------------------------ displacement
def weld(P: np.ndarray, F: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """Merge vertices closer than tol (grid quantisation, as Blender's merge by distance for exact duplicates):
    returns (welded positions, map old vertex -> welded index)."""
    q = np.round(P / max(tol, 1e-30)).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    return P[first], inv.ravel()


def vertex_normals(P: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Corner-angle weighted face-normal average (Blender's vertex normal rule)."""
    tri = P[F]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-30)
    N = np.zeros_like(P)
    for k in range(3):
        e1 = tri[:, (k + 1) % 3] - tri[:, k]
        e2 = tri[:, (k + 2) % 3] - tri[:, k]
        cosang = (e1 * e2).sum(1) / np.maximum(np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1), 1e-30)
        ang = np.arccos(np.clip(cosang, -1, 1))
        np.add.at(N, F[:, k], fn * ang[:, None])
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-30)


def subdivide_midpoint(P: np.ndarray, F: np.ndarray, UV: np.ndarray, Fuv: np.ndarray):
    """One 1 -> 4 midpoint subdivision; positions on a welded vertex set (F), UVs per corner (Fuv into UV)."""

    def split(V, FF):
        e = np.concatenate([FF[:, [0, 1]], FF[:, [1, 2]], FF[:, [2, 0]]])
        key = np.sort(e, axis=1)
        uk, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.ravel()
        mids = 0.5 * (V[uk[:, 0]] + V[uk[:, 1]])
        base = len(V)
        m = inv.reshape(3, -1).T + base  # m01, m12, m20 per face
        V2 = np.concatenate([V, mids])
        a, b, c = FF[:, 0], FF[:, 1], FF[:, 2]
        m01, m12, m20 = m[:, 0], m[:, 1], m[:, 2]
        F2 = np.concatenate([np.stack([a, m01, m20], 1), np.stack([m01, b, m12], 1), np.stack([m20, m12, c], 1),
                             np.stack([m01, m12, m20], 1)])
        return V2, F2

    P2, F2 = split(P, F)
    UV2, Fuv2 = split(UV, Fuv)
    return P2, F2, UV2, Fuv2


def sample_height(img: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Bilinear sample of an (H, W) uint8 height image at glTF UVs (row = v x H), EXTEND at the border; -> [0, 1]."""
    h, w = img.shape[:2]
    im = img.astype(np.float64) / 255.0
    x = np.clip(uv[:, 0], 0.0, 1.0) * w - 0.5
    y = np.clip(uv[:, 1], 0.0, 1.0) * h - 0.5
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0

    def px(xx, yy):
        return im[np.clip(yy, 0, h - 1), np.clip(xx, 0, w - 1)]

    return (px(x0, y0) * (1 - fx) * (1 - fy) + px(x0 + 1, y0) * fx * (1 - fy) + px(x0, y0 + 1) * (1 - fx) * fy
            + px(x0 + 1, y0 + 1) * fx * fy)


def midpoint_levels_for(blender_tris: int, faces: int, cap: int = CAP_TRIS) -> int:
    """Midpoint levels L (faces x 4^L triangles) closest to Blender's rendered count, at most `cap` triangles."""
    best, bestv = 0, abs(math.log(max(faces, 1) / max(blender_tris, 1)))
    for L in range(1, 12):
        t = faces * 4 ** L
        if t > cap:
            break
        v = abs(math.log(t / max(blender_tris, 1)))
        if v < bestv:
            best, bestv = L, v
    return best


def displace(mesh: dict, height: np.ndarray, strength: float, levels: int, tol_rel: float = 1e-6) -> dict:
    """The displaced surface of arm e: welded base, `levels` midpoint subdivisions, vertex normals of the subdivided
    welded mesh, offset (value - 0.5) x strength. mesh = rate.read_mesh dict (P, F, UV per vertex)."""
    P, F, UV = mesh["P"].astype(np.float64), mesh["F"].astype(np.int64), mesh["UV"]
    diag = float(np.linalg.norm(np.ptp(P, 0)))
    Pw, inv = weld(P, F, tol_rel * diag)
    Fw = inv[F]
    UVc, Fuv = UV.astype(np.float64), F.copy()  # UVs stay per original (split) vertex = per corner
    for _ in range(levels):
        Pw, Fw, UVc, Fuv = subdivide_midpoint(Pw, Fw, UVc, Fuv)
    N = vertex_normals(Pw, Fw)
    # one height per welded vertex: the mean over its corners' UV samples (split UV seams: gutters make them agree)
    hv = sample_height(height, UVc)
    acc = np.zeros(len(Pw))
    cnt = np.zeros(len(Pw))
    np.add.at(acc, Fw.ravel(), hv[Fuv.ravel()])
    np.add.at(cnt, Fw.ravel(), 1.0)
    val = acc / np.maximum(cnt, 1)
    Pd = Pw + N * ((val - 0.5) * strength)[:, None]
    return {"P": Pd, "F": Fw, "tris": int(len(Fw)), "levels": int(levels)}


# ------------------------------------------------------------------------------------------------ per model
def run_model(model: str, wd: Path) -> dict:
    import rate
    import run_rd
    from PIL import Image

    out = run_rd.jload(wd / "geod.json", {}) or {}
    cs = run_rd.jload(wd / "cands.json", []) or []
    src = rate.read_mesh(wd / "src.glb")
    Ps, Fs = src["P"], src["F"]
    diag = float(np.linalg.norm(np.ptp(Ps, 0)))
    md = MeshDistance(Ps, Fs)
    xs = sample_surface(Ps, Fs, N_SAMPLES, SEED)
    if "_floor" not in out:  # the estimator's floor: the source against itself
        out["_floor"] = two_sided((Ps, Fs), (Ps, Fs), diag, src_md=md, src_samples=xs)
        run_rd.jdump(wd / "geod.json", out)
    for c in cs:
        if c["S"] and c["S"] not in run_rd.S_GRID:
            continue
        key = c["name"] if c["arm"] == "e" else f"{c['arm']}_{c['faces_target']}"
        if key in out:
            continue
        m = rate.read_mesh(c["path"])
        rec: dict[str, Any] = {}
        if c["arm"] == "e":
            h = np.asarray(Image.open(c["height"]["png"]).convert("L"))
            fb = len(m["F"])
            blender_tris = 6 * fb * 4 ** (int(c["height"]["levels"]) - 1) if c["height"]["levels"] else fb
            L = midpoint_levels_for(blender_tris, fb)
            dm = displace(m, h, float(c["height"]["strength"]), L)
            rec = two_sided((Ps, Fs), (dm["P"], dm["F"]), diag, src_md=md, src_samples=xs)
            rec.update(blender_tris=int(blender_tris), levels=L, displaced=True)
            base_key = f"e_base_{c['faces_target']}"
            if base_key not in out:
                out[base_key] = two_sided((Ps, Fs), (m["P"], m["F"]), diag, src_md=md, src_samples=xs)
        else:
            rec = two_sided((Ps, Fs), (m["P"], m["F"]), diag, src_md=md, src_samples=xs)
        out[key] = rec
        run_rd.jdump(wd / "geod.json", out)
    return out
