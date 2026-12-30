#!/usr/bin/env python3
"""Degrader calibration (ROUTER_v02 5.6, L14): measure the artefact statistics of REAL generated meshes and write
`degrader_calibration.json` (quantiles and counts only: no file names, no ids). Deterministic, single-threaded.

Input: the untracked `models.local.json` next to this file (see `models.example.json`). Only entries with
provenance `generated` are measured. Meshes are read, never written. All lengths are fractions of the bbox
diagonal d. A mesh that cannot support a statistic is skipped for it and counted; nothing is padded.

The five statistics of the design and how they are measured here:
  plane-normal spread     near-planar proxies (region growing on 3-ring averaged normals, 10 deg / 0.5 % d, outside
                          the cylinders; curved ones rejected by a quadratic fit): area-weighted RMS normal angle per proxy; RMS plane residual per proxy
  hoop axis / radius      near-cylinders (seeded fit and growth, >= 120 deg of arc): RMS radius residual, and the RMS
                          distance of per-slab circle centres from a straight line
  straight-edge wobble    chains of >= 35 deg feature edges that are straight within 2 % of their length: RMS of the
                          perpendicular residual in wavelength bands (>= 0.2 d, 0.05-0.2 d, < 0.05 d)
  rounding radius         between two planar proxies at 45-135 deg: radius of the circular fillet that explains the
                          distance from their intersection line to the surface, per bin; median and variation
  double-wall offset      rays along -normal to the next surface within 3 % d, counted only on meshes where at least
                          30 % of the samples have such a partner
`jitter_p95_rel_d` (the delta_inj of real generated items, 5.4) = median over meshes of the P95 of the absolute
plane residual. Every acceptance threshold truncates large residuals, so the delta errs low (a tighter guard).

usage: python3 scripts/bench/gen/calibrate.py [--models FILE] [--out FILE] [--report FILE]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from geom import read_mesh  # noqa: E402

SCHEMA = "fymesher.degrader_calibration/1"
MODELS_SCHEMA = "fymesher.degrader_models/1"
OUT_PATH = HERE / "degrader_calibration.json"
MODELS_PATH = HERE / "models.local.json"
QUANTILES = {"p05": 0.05, "p25": 0.25, "p50": 0.5, "p75": 0.75, "p95": 0.95}
STATISTICS = (
    "plane_normal_spread_deg", "plane_offset_rel_d",
    "hoop_axis_residual_rel_d", "hoop_radius_residual_rel_d", "hoop_radius_residual_rel_r",
    "edge_wobble_long_rel_d", "edge_wobble_mid_rel_d", "edge_wobble_short_rel_d",
    "rounding_radius_rel_d", "rounding_radius_cv",
    "double_wall_offset_rel_d",
)
# the design's five statistics: a calibration needs at least one measured entry of each
FAMILIES = {
    "plane-normal spread": ("plane_normal_spread_deg", "plane_offset_rel_d"),
    "hoop axis / radius": ("hoop_axis_residual_rel_d", "hoop_radius_residual_rel_d", "hoop_radius_residual_rel_r"),
    "straight-edge wobble": ("edge_wobble_long_rel_d", "edge_wobble_mid_rel_d", "edge_wobble_short_rel_d"),
    "rounding radius": ("rounding_radius_rel_d", "rounding_radius_cv"),
    "double-wall offset": ("double_wall_offset_rel_d",),
}
KEYS = frozenset(("schema", "jitter_p95_rel_d", "n_meshes", "statistics", "quantiles", "n_samples",
                  "n_meshes_skipped") + STATISTICS + tuple(QUANTILES))

PLANE_ANGLE_DEG = 10.0
PLANE_DIST = 0.005      # x d
PLANE_MIN_FACES = 30
PLANE_MIN_AREA = 0.002  # x total area
PLANE_MIN_PROXIES = 5
CURVED_RATIO = 0.85     # a quadratic fit that leaves less than this share of the plane residual = a curved patch
FEATURE_DEG = 35.0
DOUBLE_SAMPLES = 4000
DOUBLE_SHARE = 0.3
DOUBLE_MAX = 0.03       # x d


# ---------------------------------------------------------------- loading

def load(path):
    """(V, F) welded at 1e-7 d, degenerate faces dropped, translated to the bbox centre."""
    path = str(path)
    if path.lower().endswith(".obj"):
        V, F = read_mesh(path)
    else:
        import trimesh  # multi-primitive GLB with node transforms

        m = trimesh.load(path, force="mesh", process=False)
        V, F = np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)
    if len(F) == 0 or not np.isfinite(V).all():
        raise ValueError("empty or non-finite mesh")
    lo, hi = V.min(0), V.max(0)
    d = float(np.linalg.norm(hi - lo))
    V = V - 0.5 * (lo + hi)
    key = np.round(V / (1e-7 * d)).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    V, F = V[first], inv.reshape(-1)[F]
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    return V, F, d


class Mesh:
    def __init__(self, V, F, d):
        C = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        L = np.linalg.norm(C, axis=1)
        keep = L > 1e-14 * d * d
        self.V, self.F, self.d = V, F[keep], d
        self.N = C[keep] / L[keep, None]
        self.A = 0.5 * L[keep]
        self.c = V[self.F].mean(1)
        nf = len(self.F)
        # adjacency over shared edges (an edge with k > 2 faces links them in a row)
        E = np.sort(self.F[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        fid = np.repeat(np.arange(nf), 3)
        order = np.lexsort((fid, E[:, 1], E[:, 0]))
        E, fid = E[order], fid[order]
        same = (E[1:] == E[:-1]).all(1)
        self.pairs = np.stack([fid[:-1][same], fid[1:][same]], 1)
        self.pair_edges = E[:-1][same]
        both = np.vstack([self.pairs, self.pairs[:, ::-1]])
        # normals averaged over three rings: growth and fits follow the surface, not the per-face noise
        S = csr_matrix((np.ones(len(both)), (both[:, 0], both[:, 1])), shape=(nf, nf))
        Ns = self.N
        for _ in range(3):
            Ns = Ns * self.A[:, None] + S @ (Ns * self.A[:, None])
            Ns = Ns / np.maximum(np.linalg.norm(Ns, axis=1), 1e-300)[:, None]
        self.Ns = Ns
        both = both[np.argsort(both[:, 0], kind="stable")]
        self.start = np.searchsorted(both[:, 0], np.arange(nf + 1)).tolist()
        self.adj = both[:, 1].tolist()


# ---------------------------------------------------------------- planar proxies

def _plane_fit(P):
    c = P.mean(0)
    Q = P - c
    _, vec = np.linalg.eigh(Q.T @ Q)
    return c, vec[:, 2], vec[:, 1], vec[:, 0]  # centre, u, v, normal


def planar_proxies(m, taken=()):
    nf = len(m.F)
    nx, ny, nz = (m.Ns[:, i].tolist() for i in range(3))
    cx, cy, cz = (m.c[:, i].tolist() for i in range(3))
    area = m.A.tolist()
    start, adj = m.start, m.adj
    cos_t = math.cos(math.radians(PLANE_ANGLE_DEG))
    tol = PLANE_DIST * m.d
    total = float(m.A.sum())
    used = bytearray(nf)
    for f in taken:
        used[f] = 1
    out = []
    for seed in np.argsort(-m.A, kind="stable").tolist():
        if used[seed]:
            continue
        used[seed] = 1
        a = area[seed]
        sx, sy, sz = nx[seed] * a, ny[seed] * a, nz[seed] * a
        px, py, pz = cx[seed] * a, cy[seed] * a, cz[seed] * a
        sa = a
        region, stack = [seed], [seed]
        while stack:
            f = stack.pop()
            for g in adj[start[f]:start[f + 1]]:
                if used[g]:
                    continue
                ln = math.sqrt(sx * sx + sy * sy + sz * sz)
                if nx[g] * sx + ny[g] * sy + nz[g] * sz < cos_t * ln:
                    continue
                if abs((cx[g] - px / sa) * sx + (cy[g] - py / sa) * sy + (cz[g] - pz / sa) * sz) > tol * ln:
                    continue
                used[g] = 1
                a = area[g]
                sx, sy, sz = sx + nx[g] * a, sy + ny[g] * a, sz + nz[g] * a
                px, py, pz = px + cx[g] * a, py + cy[g] * a, pz + cz[g] * a
                sa += a
                region.append(g)
                stack.append(g)
        if len(region) < PLANE_MIN_FACES or sa < PLANE_MIN_AREA * total:
            continue
        idx = np.array(sorted(region))
        vid = np.unique(m.F[idx])
        # interior vertices only: a vertex on the proxy's boundary sits on a crease or a transition
        inner = np.setdiff1d(vid, _boundary_vertices(m, idx))
        if len(inner) < 30:
            continue
        P = m.V[inner]
        c, u, v, n = _plane_fit(P)
        if n @ np.array([sx, sy, sz]) < 0:
            n = -n
        h = (P - c) @ n
        x, y = (P - c) @ u, (P - c) @ v
        X = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], 1)
        coef = np.linalg.lstsq(X, h, rcond=None)[0]
        rms = float(np.sqrt((h * h).mean()))
        rms_q = float(np.sqrt(((h - X @ coef) ** 2).mean()))
        if rms > 2e-4 * m.d and rms_q < CURVED_RATIO * rms:
            continue
        cosang = np.clip(m.N[idx] @ n, -1.0, 1.0)
        spread = math.degrees(math.sqrt(float((m.A[idx] * np.arccos(cosang) ** 2).sum() / m.A[idx].sum())))
        flat_c, flat_n = c, n  # the flat core alone (no rounded rim): the plane the rounding radius is measured from
        for _ in range(4):
            off = np.abs((P - flat_c) @ flat_n)
            core = P[off <= max(2.0 * float(np.median(off)), 1e-4 * m.d)]
            if len(core) < 12:
                break
            flat_c, _, _, flat_n = _plane_fit(core)
            if flat_n @ n < 0:
                flat_n = -flat_n
        out.append({"faces": idx, "vertices": vid, "c": c, "n": n, "flat_c": flat_c, "flat_n": flat_n, "area": sa, "rms": rms / m.d,
                    "abs": np.abs(h) / m.d, "spread": spread})
    return out


def _boundary_vertices(m, idx):
    """Vertices of the region's boundary edges (edges used once by the region's faces)."""
    F = m.F[idx]
    E = np.sort(F[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    U, n = np.unique(E, axis=0, return_counts=True)
    return np.unique(U[n == 1])


# ---------------------------------------------------------------- cylinders

def _circle_fit(xy):
    X = np.stack([2 * xy[:, 0], 2 * xy[:, 1], np.ones(len(xy))], 1)
    sol = np.linalg.lstsq(X, (xy * xy).sum(1), rcond=None)[0]
    c = sol[:2]
    return c, math.sqrt(max(sol[2] + c @ c, 0.0))


def _axis_of(N, A):
    val, vec = np.linalg.eigh((N * A[:, None]).T @ N)
    return val / val.sum(), vec


def cylinders(m):
    nf = len(m.F)
    free = np.ones(nf, bool)
    total = float(m.A.sum())
    order = np.flatnonzero(free)
    if len(order) < 60:
        return []
    # deterministic spread of seeds: sort faces by centroid, take every k-th
    order = order[np.lexsort(m.c[order].T)]
    seeds = order[::max(1, len(order) // 400)].tolist()
    start, adj = m.start, m.adj
    tried = np.zeros(nf, bool)
    used = np.zeros(nf, bool)
    out = []

    def bfs(seed, accept, limit):
        seen = {seed}
        queue = [seed]
        i = 0
        while i < len(queue) and len(queue) < limit:
            f = queue[i]
            i += 1
            nb = [g for g in adj[start[f]:start[f + 1]] if g not in seen and free[g] and not used[g]]
            if not nb:
                continue
            for g in np.asarray(nb)[accept(np.asarray(nb))].tolist():
                seen.add(g)
                queue.append(g)
        return np.array(sorted(queue))

    for seed in seeds:
        if tried[seed] or used[seed]:
            continue
        n0 = m.Ns[seed]
        patch = bfs(seed, lambda g: m.Ns[g] @ n0 > 0.3, max(400, nf // 100))
        tried[patch] = True
        if len(patch) < 60:
            continue
        val, vec = _axis_of(m.Ns[patch], m.A[patch])
        if not (val[1] > 0.02 and val[1] > 8 * val[0]):
            continue
        axis, u, v = vec[:, 0], vec[:, 1], vec[:, 2]
        xy = np.stack([m.c[patch] @ u, m.c[patch] @ v], 1)
        centre, r = _circle_fit(xy)
        region = patch
        for _ in range(2):
            if not 0.01 * m.d < r < 0.5 * m.d:
                break

            def fits(g, axis=axis, u=u, v=v, centre=centre, r=r):
                p = np.stack([m.c[g] @ u, m.c[g] @ v], 1) - centre
                rad = np.linalg.norm(p, axis=1)
                radial = (p[:, :1] * u + p[:, 1:] * v) / np.maximum(rad, 1e-300)[:, None]
                return ((np.abs(m.Ns[g] @ axis) < 0.26) & (np.abs(rad - r) < 0.08 * r)
                        & (np.abs((m.Ns[g] * radial).sum(1)) > 0.9))

            region = bfs(seed, fits, nf)
            if len(region) < 60:
                break
            val, vec = _axis_of(m.Ns[region], m.A[region])
            axis, u, v = vec[:, 0], vec[:, 1], vec[:, 2]
            P = m.V[np.unique(m.F[region])]
            centre, r = _circle_fit(np.stack([P @ u, P @ v], 1))
        tried[region] = True
        if len(region) < 60 or not 0.01 * m.d < r < 0.5 * m.d or m.A[region].sum() < 0.005 * total:
            continue
        P = m.V[np.setdiff1d(np.unique(m.F[region]), _boundary_vertices(m, region))]
        if len(P) < 40:
            continue
        xy = np.stack([P @ u, P @ v], 1)
        centre, r = _circle_fit(xy)
        z = P @ axis
        length = float(z.max() - z.min())
        rel = xy - centre
        res = np.linalg.norm(rel, axis=1) - r
        rms = float(np.sqrt((res * res).mean()))
        bins = np.unique(np.floor((np.arctan2(rel[:, 1], rel[:, 0]) + math.pi) / (2 * math.pi) * 36).astype(int) % 36)
        if len(bins) < 12 or length < 0.8 * r or rms > 0.05 * r:
            continue
        zz = z - 0.5 * (z.max() + z.min())
        quad = np.polyfit(zz, res, 2)[0]
        if abs(quad) * length * length / 4 > 2 * rms + 1e-4 * r:
            continue  # the radius bends along the axis: a sphere or torus band, not a cylinder
        centres, zs = [], []
        edges = np.linspace(z.min(), z.max(), 7)
        for k in range(6):
            s = (z >= edges[k]) & (z <= edges[k + 1])
            if s.sum() >= 20:
                a = np.arctan2(rel[s, 1], rel[s, 0])
                if len(np.unique(np.floor(a / (2 * math.pi) * 12).astype(int))) >= 4:
                    centres.append(_circle_fit(xy[s])[0])
                    zs.append(z[s].mean())
        axis_res = None
        if len(centres) >= 3:
            X = np.stack([np.ones(len(zs)), zs], 1)
            cc = np.array(centres)
            off = cc - X @ np.linalg.lstsq(X, cc, rcond=None)[0]
            axis_res = float(np.sqrt((off * off).sum(1).mean())) / m.d
        used[region] = True
        out.append({"faces": region, "r_res_d": rms / m.d, "r_res_r": rms / r, "axis_res": axis_res})
    return out


# ---------------------------------------------------------------- straight edges

def straight_edges(m):
    """[{"long": rms|None, "mid": ..., "short": ...}] for every straight feature-edge chain (length >= 0.05 d)."""
    if not len(m.pairs):
        return []
    cosang = (m.N[m.pairs[:, 0]] * m.N[m.pairs[:, 1]]).sum(1)
    E = np.unique(m.pair_edges[(cosang < math.cos(math.radians(FEATURE_DEG))) & (cosang > -0.9)], axis=0)
    nb: dict[int, list[int]] = {}
    for a, b in E.tolist():
        nb.setdefault(a, []).append(b)
        nb.setdefault(b, []).append(a)
    V = m.V
    used = set()

    def extend(chain):
        while True:
            p, q = chain[-2], chain[-1]
            t = V[q] - V[p]
            t = t / max(np.linalg.norm(t), 1e-300)
            best, score = None, math.cos(math.radians(45.0))
            for r in nb[q]:
                if (min(q, r), max(q, r)) in used:
                    continue
                e = V[r] - V[q]
                c = float(t @ e) / max(float(np.linalg.norm(e)), 1e-300)
                if c > score:
                    best, score = r, c
            if best is None:
                return chain
            used.add((min(q, best), max(q, best)))
            chain.append(best)

    out = []
    for a, b in E.tolist():
        if (a, b) in used:
            continue
        used.add((a, b))
        chain = extend([a, b])
        chain = extend(chain[::-1])
        if len(chain) < 8:
            continue
        P = V[chain]
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        c = P.mean(0)
        _, vec = np.linalg.eigh((P - c).T @ (P - c))
        t, u, w = vec[:, 2], vec[:, 1], vec[:, 0]
        along = (P - c) @ t
        length = float(along.max() - along.min())
        perp = np.stack([(P - c) @ u, (P - c) @ w], 1)
        if length < 0.05 * m.d or np.abs(perp).max() > 0.02 * length:
            continue
        n = min(256, max(16, len(chain)))
        si = (np.arange(n) + 0.5) * s[-1] / n
        R = np.stack([np.interp(si, s, perp[:, 0]), np.interp(si, s, perp[:, 1])], 1)
        power = 2 * (np.abs(np.fft.rfft(R, axis=0)) ** 2).sum(1) / n ** 2
        k = np.arange(1, len(power))
        if n % 2 == 0:
            power[-1] *= 0.5
        lam = s[-1] / k / m.d
        rec = {}
        for band, lo, hi in (("long", 0.2, np.inf), ("mid", 0.05, 0.2), ("short", 0.0, 0.05)):
            sel = (lam >= lo) & (lam < hi)
            rec[band] = float(math.sqrt(power[1:][sel].sum())) / m.d if sel.any() else None
        out.append(rec)
    return out


# ---------------------------------------------------------------- rounding radius

def rounding(m, proxies):
    """Per pair of adjacent planar proxies at 45..135 deg: (median fillet radius / d, variation or None)."""
    P = sorted(proxies, key=lambda p: -p["area"])[:200]
    if len(P) < 2:
        return []
    tree = cKDTree(m.V)
    boxes = [(m.V[p["vertices"]].min(0), m.V[p["vertices"]].max(0)) for p in P]
    near, width = 0.08 * m.d, 0.02 * m.d
    out = []
    for i in range(len(P)):
        for j in range(i + 1, len(P)):
            if ((boxes[i][0] - near > boxes[j][1]) | (boxes[j][0] - near > boxes[i][1])).any():
                continue
            n1, n2 = P[i]["flat_n"], P[j]["flat_n"]
            cos = float(n1 @ n2)
            if not -0.707 < cos < 0.707:
                continue
            t = np.cross(n1, n2)
            t /= np.linalg.norm(t)
            h1, h2 = float(n1 @ P[i]["flat_c"]), float(n2 @ P[j]["flat_c"])
            p0 = ((h1 - cos * h2) * n1 + (h2 - cos * h1) * n2) / (1 - cos * cos)
            spans = []
            for q in (P[i], P[j]):
                X = m.V[q["vertices"]] - p0
                z = X @ t
                dist = np.linalg.norm(X - z[:, None] * t, axis=1)
                if not (dist < near).any():
                    break
                spans.append((float(z[dist < near].min()), float(z[dist < near].max())))
            if len(spans) < 2:
                continue
            lo, hi = max(spans[0][0], spans[1][0]), min(spans[0][1], spans[1][1])
            lo, hi = lo + 0.08 * (hi - lo), hi - 0.08 * (hi - lo)  # ends: the third face of a corner
            if hi - lo < 5 * width:
                continue
            half = math.acos(cos) / 2.0
            k = 1.0 / math.cos(half) - 1.0
            radii = []
            for z0 in np.arange(lo + width / 2, hi, width):
                c = p0 + z0 * t
                ids = tree.query_ball_point(c, 0.06 * m.d)
                if not ids:
                    continue
                X = m.V[sorted(ids)] - c
                z = X @ t
                s = np.abs(z) <= width / 2
                if s.any():
                    dist = float(np.linalg.norm(X[s] - z[s, None] * t, axis=1).min())
                    if dist <= 0.05 * m.d:
                        radii.append(dist / k / m.d)
            if len(radii) < 5:
                continue
            med = float(np.median(radii))
            cv = float(np.std(radii) / np.mean(radii)) if med >= 0.002 else None
            out.append({"r": med, "cv": cv})
    return out


# ---------------------------------------------------------------- double wall

def double_wall(m):
    """Offsets / d to the next surface behind sampled faces; [] unless >= 30 % of the samples have one."""
    cdf = np.cumsum(m.A)
    s = np.searchsorted(cdf, (np.arange(DOUBLE_SAMPLES) + 0.5) / DOUBLE_SAMPLES * cdf[-1])
    s = np.minimum(s, len(m.F) - 1)
    tree = cKDTree(m.c)
    k = min(8, len(m.F))
    steps = np.array([0.0005, 0.002, 0.004, 0.007, 0.01, 0.014, 0.019, 0.025, DOUBLE_MAX]) * m.d
    probes = m.c[s][:, None, :] - steps[None, :, None] * m.N[s][:, None, :]
    cand = tree.query(probes.reshape(-1, 3), k=k)[1].reshape(len(s), -1)
    o, ray = m.c[s][:, None, :], -m.N[s][:, None, :]
    tri = m.V[m.F[cand]]
    e1, e2 = tri[:, :, 1] - tri[:, :, 0], tri[:, :, 2] - tri[:, :, 0]
    p = np.cross(np.broadcast_to(ray, e2.shape), e2)
    det = (e1 * p).sum(2)
    ok = np.abs(det) > 1e-14 * m.d * m.d
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    tv = o - tri[:, :, 0]
    u = (tv * p).sum(2) * inv
    q = np.cross(tv, e1)
    v = (ray * q).sum(2) * inv
    t = (e2 * q).sum(2) * inv
    ok &= (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
    ok &= (t > 0.0005 * m.d) & (t <= DOUBLE_MAX * m.d) & (cand != s[:, None])
    ok &= np.abs((m.N[cand] * m.N[s][:, None, :]).sum(2)) >= 0.9
    best = np.where(ok, t, np.inf).min(1)
    hit = best[np.isfinite(best)]
    return (hit / m.d).tolist() if len(hit) >= DOUBLE_SHARE * len(s) else []


# ---------------------------------------------------------------- aggregation

def measure(path):
    """{statistic: [samples of this mesh]} plus "_abs_p95" (P95 of |plane residual| / d, or absent)."""
    m = Mesh(*load(path))
    out = {k: [] for k in STATISTICS}
    cyl = cylinders(m)
    proxies = planar_proxies(m, np.concatenate([x["faces"] for x in cyl]).tolist() if cyl else ())
    if len(proxies) >= PLANE_MIN_PROXIES:
        out["plane_normal_spread_deg"] = [p["spread"] for p in proxies]
        out["plane_offset_rel_d"] = [p["rms"] for p in proxies]
        out["_abs_p95"] = float(np.quantile(np.concatenate([p["abs"] for p in proxies]), 0.95))
    for c in cyl:
        out["hoop_radius_residual_rel_d"].append(c["r_res_d"])
        out["hoop_radius_residual_rel_r"].append(c["r_res_r"])
        if c["axis_res"] is not None:
            out["hoop_axis_residual_rel_d"].append(c["axis_res"])
    for e in straight_edges(m):
        for band in ("long", "mid", "short"):
            if e[band] is not None:
                out[f"edge_wobble_{band}_rel_d"].append(e[band])
    for r in rounding(m, proxies):
        out["rounding_radius_rel_d"].append(r["r"])
        if r["cv"] is not None:
            out["rounding_radius_cv"].append(r["cv"])
    out["double_wall_offset_rel_d"] = double_wall(m)
    return out


def _r6(x):
    return float(f"{float(x):.6g}")


def aggregate(per_mesh):
    """The calibration document: quantiles with every supporting mesh weighted equally."""
    stats = {}
    for name in STATISTICS:
        have = [np.asarray(p[name], float) for p in per_mesh if len(p[name])]
        q = None
        if have:
            x = np.concatenate(have)
            w = np.concatenate([np.full(len(a), 1.0 / len(a)) for a in have])
            order = np.argsort(x, kind="stable")
            x, w = x[order], w[order]
            pos = (np.cumsum(w) - 0.5 * w) / w.sum()
            q = {k: _r6(np.interp(v, pos, x)) for k, v in QUANTILES.items()}
        stats[name] = {"quantiles": q, "n_samples": int(sum(len(a) for a in have)), "n_meshes": len(have),
                       "n_meshes_skipped": len(per_mesh) - len(have)}
    p95 = [p["_abs_p95"] for p in per_mesh if "_abs_p95" in p]
    doc = {"schema": SCHEMA, "n_meshes": len(per_mesh), "statistics": stats}
    if p95:
        doc["jitter_p95_rel_d"] = _r6(np.median(p95))
    return doc


def bench_dir():
    return Path(os.environ.get("FYMESHER_BENCH_DIR") or Path.home() / ".cache" / "fymesher-bench")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", type=Path, default=MODELS_PATH, help="untracked list of generated meshes")
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    ap.add_argument("--report", type=Path, default=None, help="per-mesh sample counts (PRIVATE: holds ids)")
    a = ap.parse_args(argv)
    try:
        doc = json.loads(a.models.read_text(encoding="utf-8"))
        if doc.get("schema") != MODELS_SCHEMA:
            raise ValueError(f"schema must be {MODELS_SCHEMA}")
        models = sorted((x for x in doc["models"] if x.get("provenance") == "generated"), key=lambda x: str(x["id"]))
        if not models:
            raise ValueError("no model with provenance 'generated'")
        per_mesh, report = [], []
        for x in models:
            p = Path(x["path"]).expanduser()
            per_mesh.append(measure(p if p.is_absolute() else bench_dir() / p))
            row = {"id": x["id"], **{k: len(per_mesh[-1][k]) for k in STATISTICS},
                   "abs_p95": per_mesh[-1].get("_abs_p95")}
            report.append(row)
            print(f"calibrate: {len(per_mesh)}/{len(models)} done", file=sys.stderr, flush=True)
    except (OSError, ValueError, KeyError, TypeError) as e:
        print("calibrate: " + " ".join(str(e).split()), file=sys.stderr)
        return 2
    out = aggregate(per_mesh)
    a.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if a.report:
        a.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    empty = [k for k, v in out["statistics"].items() if v["quantiles"] is None]
    if empty:
        print(f"calibrate: no mesh supports {', '.join(empty)}", file=sys.stderr)
    for name, keys in FAMILIES.items():
        if all(k in empty for k in keys):
            print(f"calibrate: nothing measures the {name}: the degrader stays uncalibrated", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
