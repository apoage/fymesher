"""FYM-U4: area-correcting relaxation of one flattened chart.

A conformal unroll (LSCM / SLIM) keeps angles but lets the area scale vary a lot over a big organic chart, so some
regions are starved of texels (boombox / lincoln mask / fox / face: area-weighted density p5 0.35-0.55 of the mean at
p95 1.5-2.0). A few damped Gauss-Newton sweeps on E = sum_f A3_f * log(a2_f / (s * A3_f))^2 pull every face to the
chart's mean density. A sweep is accepted only if it keeps EVERY face positively oriented (no flips, no collapse) and
the mean angle distortion stays under `angle_cap`; the last accepted state wins. Deterministic (no randomness,
fixed iteration order), vectorised numpy.
"""
from __future__ import annotations

import numpy as np

from unwrap_charts import _normalize_chart_uv_scale, triangle_uv_distortion
from uv_overlap import _EPS, _interiors_intersect


def _signed_area(P: np.ndarray, F: np.ndarray) -> np.ndarray:
    p0, p1, p2 = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    return 0.5 * ((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0]))


def _has_self_overlap(uv: np.ndarray) -> bool:
    """Exact 2D triangle-interior self-overlap check across all pairs (adjacent and non-adjacent)."""
    n = len(uv)
    if n < 2:
        return False
    mn = uv.min(axis=1)
    mx = uv.max(axis=1)
    gmin = mn.min(axis=0)
    span = np.maximum(mx.max(axis=0) - gmin, 1e-18)
    med = np.maximum(np.median(mx - mn, axis=0), span / 256.0)
    G = np.clip(np.round(span / (2.0 * med)).astype(np.int64), 4, 256)
    cx0 = np.clip(np.floor((mn[:, 0] - gmin[0]) / span[0] * G[0]).astype(np.int64), 0, G[0] - 1)
    cx1 = np.clip(np.floor((mx[:, 0] - gmin[0]) / span[0] * G[0]).astype(np.int64), 0, G[0] - 1)
    cy0 = np.clip(np.floor((mn[:, 1] - gmin[1]) / span[1] * G[1]).astype(np.int64), 0, G[1] - 1)
    cy1 = np.clip(np.floor((mx[:, 1] - gmin[1]) / span[1] * G[1]).astype(np.int64), 0, G[1] - 1)
    ncells = (cx1 - cx0 + 1) * (cy1 - cy0 + 1)
    big = np.nonzero(ncells > 16)[0]
    if len(big):
        for i in big:
            hit = np.nonzero(
                (mx[:, 0] >= mn[i, 0]) & (mn[:, 0] <= mx[i, 0])
                & (mx[:, 1] >= mn[i, 1]) & (mn[:, 1] <= mx[i, 1])
            )[0]
            hit = hit[hit != i]
            if len(hit) and _interiors_intersect(np.repeat(uv[i : i + 1], len(hit), axis=0), uv[hit], _EPS).any():
                return True
    small = np.nonzero(ncells <= 16)[0]
    if len(small) < 2:
        return False
    dx = cx1[small] - cx0[small] + 1
    dy = cy1[small] - cy0[small] + 1
    cnt = dx * dy
    rep_f = np.repeat(small, cnt)
    starts = np.cumsum(cnt) - cnt
    idx = np.arange(len(rep_f)) - np.repeat(starts, cnt)
    rep_dx = np.repeat(dx, cnt)
    cell_x = np.repeat(cx0[small], cnt) + (idx % rep_dx)
    cell_y = np.repeat(cy0[small], cnt) + (idx // rep_dx)
    cell_id = cell_y * int(G[0]) + cell_x
    order = np.argsort(cell_id, kind="mergesort")
    cid_s = cell_id[order]
    fid_s = rep_f[order]
    splits = np.nonzero(np.diff(cid_s))[0] + 1
    starts_c = np.concatenate([[0], splits])
    ends_c = np.concatenate([splits, [len(cid_s)]])
    multi = np.nonzero((ends_c - starts_c) >= 2)[0]
    if len(multi) == 0:
        return False
    aa, bb = [], []
    for k in multi:
        fs = fid_s[starts_c[k] : ends_c[k]]
        ii, jj = np.triu_indices(len(fs), k=1)
        fa, fb = fs[ii], fs[jj]
        ov = (mx[fa, 0] >= mn[fb, 0]) & (mn[fa, 0] <= mx[fb, 0]) & (mx[fa, 1] >= mn[fb, 1]) & (mn[fa, 1] <= mx[fb, 1])
        if ov.any():
            aa.append(fa[ov])
            bb.append(fb[ov])
    if not aa:
        return False
    a_all = np.concatenate(aa)
    b_all = np.concatenate(bb)
    lo = np.minimum(a_all, b_all)
    hi = np.maximum(a_all, b_all)
    _, u_idx = np.unique(lo * np.int64(n) + hi, return_index=True)
    return bool(_interiors_intersect(uv[lo[u_idx]], uv[hi[u_idx]], _EPS).any())


def relax_area(V: np.ndarray, F: np.ndarray, uv_corners: np.ndarray, iters: int = 30, angle_cap: float = 1.35,
               eta: float = 0.6) -> np.ndarray:
    """Return the relaxed per-corner UVs (nF, 3, 2) of the chart (V, F); input unchanged if nothing improves."""
    nF = len(F)
    if nF < 8 or iters <= 0:
        return uv_corners
    uv0 = _normalize_chart_uv_scale(V, F, uv_corners)
    if not np.isfinite(uv0).all():
        return uv_corners
    nV = int(F.max()) + 1
    P = np.zeros((nV, 2))
    P[F.ravel()] = uv0.reshape(-1, 2)
    p0, p1, p2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    A3 = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    if (A3 <= 1e-18).any():
        return uv_corners
    if not np.array_equal(P[F], uv0):
        return uv_corners  # corners of one vertex disagree (a chart with internal UV seams): not a welded disk
    a0 = _signed_area(P, F)
    if (a0 <= 0).any():
        return uv_corners  # input already has a flip: not ours to repair here

    def energy(Pc: np.ndarray):
        a = _signed_area(Pc, F)
        if (a <= 1e-9 * a0.max()).any():
            return None, a
        s = a.sum() / A3.sum()
        r = np.log(a / (s * A3))
        return float(np.sum(A3 * r * r)), a

    E, a = energy(P)
    if E is None:
        return uv_corners
    traj: list[tuple[np.ndarray, float]] = [(P.copy(), E)]
    for _ in range(iters):
        s = a.sum() / A3.sum()
        r = np.log(a / (s * A3))
        # d a / d p_k for the three corners (cyclic), a = signed area
        q = [P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]]
        da = [0.5 * np.stack([q[1][:, 1] - q[2][:, 1], q[2][:, 0] - q[1][:, 0]], 1),
              0.5 * np.stack([q[2][:, 1] - q[0][:, 1], q[0][:, 0] - q[2][:, 0]], 1),
              0.5 * np.stack([q[0][:, 1] - q[1][:, 1], q[1][:, 0] - q[0][:, 0]], 1)]
        g = np.zeros((nV, 2))
        h = np.zeros(nV)
        for k in range(3):
            gl = da[k] / a[:, None]  # grad of log a
            np.add.at(g, F[:, k], (2.0 * A3 * r)[:, None] * gl)
            np.add.at(h, F[:, k], 2.0 * A3 * (gl * gl).sum(1))
        step = -g / np.maximum(h, 1e-18)[:, None]
        t = eta
        ok = False
        for _bt in range(8):
            Pn = P + t * step
            En, an = energy(Pn)
            if En is not None and En < E:
                ok = True
                break
            t *= 0.5
        if not ok:
            break
        d = triangle_uv_distortion(V, F, Pn[F])
        if d["angle_dist_mean"] > angle_cap:
            break
        P, E, a = Pn, En, an
        traj.append((P.copy(), E))

    best = traj[-1][0]
    if len(traj) > 1 and _has_self_overlap(best[F]):
        if _has_self_overlap(traj[0][0][F]):
            return uv_corners  # input chart already self-overlaps: leave untouched
        lo, hi = 0, len(traj) - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if _has_self_overlap(traj[mid][0][F]):
                hi = mid
            else:
                lo = mid
        p_lo, e_lo = traj[lo]
        p_hi, _ = traj[hi]
        # Refine up to 4 halvings between the last clean state and the first overlapping one
        for _ in range(4):
            pm = 0.5 * (p_lo + p_hi)
            em, _ = energy(pm)
            if (
                em is not None
                and em < e_lo
                and triangle_uv_distortion(V, F, pm[F])["angle_dist_mean"] <= angle_cap
                and not _has_self_overlap(pm[F])
            ):
                p_lo, e_lo = pm, em
            else:
                p_hi = pm
        best = p_lo
    return _normalize_chart_uv_scale(V, F, best[F])
