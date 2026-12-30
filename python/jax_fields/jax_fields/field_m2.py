"""M2 cross-check of the Rust cross-field (`fymesher.cross_field`): the same energy, built and solved independently.

Everything here is written from the papers and docs/DESIGN.md, not from the Rust source's numbers: numpy builds the
frames, the dual edges, the constraints (feature chords, clusters, curvature, strokes); JAX defines the energy and
solves it. Only the feature edges come from Rust (feature detection is not the cross-checked stage).

- Energy (Knoppel et al. 2013 §4-§6; Ray et al. 2008 complex N-RoSy representation):
      E(z) = sum_e w_e |z_f - exp(4i (t_f - t_g)) z_g|^2 + sum_f alpha_f |z_f - q_f|^2 + eps sum_f M_f |z_f|^2
  with hard faces fixed (z_f = target). w_e = 3 l_e^2 / (2 (A_f + A_g)), M_f = A_f / mean area.
- Solve: E is quadratic in the free z, so the minimiser solves H x = -grad E(0); H v comes from jax.jvp of jax.grad
  (forward-over-reverse, no matrix is assembled) and the system is solved by preconditioned conjugate gradients
  (Jacobi), i.e. a different algorithm from the Rust side's sparse Cholesky.
- Curvature (Rusinkiewicz 2004 §3): per-face second fundamental form by least squares from vertex-normal differences,
  smoothed as 3D tensors over interior edges (area weights), principal angle 0.5 atan2(2b, a - c).
Not covered here: prescribed poles and components without any constraint (the eigenvector case).
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

DEGENERATE_AREA_REL = 1e-12  # = field::DEGENERATE_AREA_REL (Rust)
MASS_FLOOR = 1e-6  # = field::MASS_FLOOR (Rust)


def _safe_unit(x):
    nrm = np.linalg.norm(x, axis=1, keepdims=True)
    return np.where(nrm > 0, x / np.where(nrm > 0, nrm, 1.0), 0.0)


def _solve3(A, b):
    """Batched 3x3 Cramer solve with Rust's field::solve3 guard (det <= 1e-14 x scale^3 -> zeros)."""
    def det(M):
        return (M[:, 0, 0] * (M[:, 1, 1] * M[:, 2, 2] - M[:, 1, 2] * M[:, 2, 1]) - M[:, 0, 1] * (M[:, 1, 0] * M[:, 2, 2] - M[:, 1, 2] * M[:, 2, 0])
                + M[:, 0, 2] * (M[:, 1, 0] * M[:, 2, 1] - M[:, 1, 1] * M[:, 2, 0]))
    d = det(A)
    sc = np.abs(A).reshape(len(A), -1).max(1)
    good = (np.abs(d) > 1e-14 * sc ** 3) & (sc != 0)
    x = np.zeros_like(b)
    for i in range(3):
        M = A.copy()
        M[:, :, i] = b
        x[:, i] = np.where(good, det(M) / np.where(good, d, 1.0), 0.0)
    return x


DEFAULTS = dict(hard_features=True, tangent_hops=2, conflict_min=0.5, cluster_hops=2, w_cluster=10.0, w_curv=0.1,
                curv_smooth=4, curv_r0_rel=1.0, w_stroke=1.0, stroke_hard_weight=10.0, eps=1e-8)


@dataclass
class Geo:
    e1: np.ndarray
    e2: np.ndarray
    n: np.ndarray
    area: np.ndarray
    f: np.ndarray  # dual edges: face f
    g: np.ndarray  # face g
    tf: np.ndarray
    tg: np.ndarray
    w: np.ndarray
    edge_faces: dict  # sorted vertex pair -> list of faces
    degenerate: np.ndarray = None  # rework-2: zero-frame faces (see geometry)


def geometry(V, F) -> Geo:
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    p0, p1, p2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    nr = np.cross(p1 - p0, p2 - p0)
    area = 0.5 * np.linalg.norm(nr, axis=1)
    # rework-2 (V-FYMESHER-M2.2 MUST (M1)), same rule as Rust's field::frames: a face with area <= DEGENERATE_AREA_REL x
    # the mean area (or a zero first edge) is degenerate: zero frame, no dual edge, floored mass in solve()
    l1 = np.linalg.norm(p1 - p0, axis=1)
    degen = ~(area > DEGENERATE_AREA_REL * (area.sum() / max(len(area), 1))) | (l1 == 0)
    ok = ~degen
    n = np.zeros_like(nr)
    n[ok] = nr[ok] / np.linalg.norm(nr[ok], axis=1, keepdims=True)
    e1 = np.zeros_like(nr)
    e1[ok] = (p1 - p0)[ok] / l1[ok, None]
    e2 = np.cross(n, e1)
    directed = {}
    edge_faces = {}
    for fi, t in enumerate(F.tolist()):
        for k in range(3):
            a, b = t[k], t[(k + 1) % 3]
            directed[(a, b)] = fi
            edge_faces.setdefault((min(a, b), max(a, b)), []).append(fi)
    fs, gs, tfs, tgs, ws = [], [], [], [], []
    for (a, b), fl in edge_faces.items():
        if len(fl) != 2:
            continue
        # f runs a -> b, g runs b -> a (consistent orientation)
        f_ab, f_ba = directed.get((a, b)), directed.get((b, a))
        if f_ab is None or f_ba is None or f_ab == f_ba:
            continue
        if degen[f_ab] or degen[f_ba]:
            continue
        d = V[b] - V[a]
        fs.append(f_ab)
        gs.append(f_ba)
        tfs.append(np.arctan2(d @ e2[f_ab], d @ e1[f_ab]))
        tgs.append(np.arctan2(d @ e2[f_ba], d @ e1[f_ba]))
        ws.append(3.0 * (d @ d) / (2.0 * (area[f_ab] + area[f_ba])))
    return Geo(e1, e2, n, area, np.array(fs, np.int64), np.array(gs, np.int64), np.array(tfs), np.array(tgs), np.array(ws), edge_faces,
               degen)


def _adjacency(E):
    nb = {}
    for a, b in E:
        nb.setdefault(a, []).append(b)
        nb.setdefault(b, []).append(a)
    return nb


def split_clusters(E, hops):
    """Chain edges / cluster edges: a junction (degree >= 3) with another junction within `hops` feature edges is dense;
    edges touching a dense junction are cluster edges."""
    E = [tuple(sorted(map(int, e))) for e in E]
    if hops == 0:
        return E, set()
    nb = _adjacency(E)
    junction = {v for v, l in nb.items() if len(l) >= 3}
    dense = set()
    for v in junction:
        seen, frontier = {v}, [v]
        for _ in range(hops):
            nx = []
            for u in frontier:
                for w in nb[u]:
                    if w not in seen:
                        seen.add(w)
                        nx.append(w)
            if any(w in junction for w in nx):
                dense.add(v)
                break
            frontier = nx
    chain = [e for e in E if e[0] not in dense and e[1] not in dense]
    cl = {e for e in E if e[0] in dense or e[1] in dense}
    return chain, cl


def chord_tangents(V, E, hops):
    nb = _adjacency(E)

    def walk(frm, start):
        prev, cur = frm, start
        for _ in range(hops):
            l = nb[cur]
            if len(l) != 2:
                break
            nx = l[1] if l[0] == prev else l[0]
            prev, cur = cur, nx
        return cur

    out = {}
    for a, b in E:
        pa, pb = walk(b, a), walk(a, b)
        t = V[pb] - V[pa]
        if np.linalg.norm(t) == 0:
            t = V[b] - V[a]
        out[(a, b)] = t / np.linalg.norm(t)
    return out


def curvature(V, F, geo: Geo, smooth, kappa0):
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    nr = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], nr)
    vn = _safe_unit(vn)
    u, v = geo.e1, geo.e2
    ata = np.zeros((len(F), 3, 3))
    atb = np.zeros((len(F), 3))
    for k in range(3):
        i, j = F[:, (k + 1) % 3], F[:, (k + 2) % 3]
        e = V[j] - V[i]
        dn = vn[j] - vn[i]
        eu, ev = (e * u).sum(1), (e * v).sum(1)
        z = np.zeros_like(eu)
        for r, rhs in ((np.stack([eu, ev, z], 1), (dn * u).sum(1)), (np.stack([z, eu, ev], 1), (dn * v).sum(1))):
            ata += r[:, :, None] * r[:, None, :]
            atb += r * rhs[:, None]
    x = _solve3(ata, atb)
    a, b, c = x[:, 0], x[:, 1], x[:, 2]
    S = (a[:, None, None] * u[:, :, None] * u[:, None, :] + b[:, None, None] * (u[:, :, None] * v[:, None, :] + v[:, :, None] * u[:, None, :])
         + c[:, None, None] * v[:, :, None] * v[:, None, :])
    A = geo.area
    for _ in range(smooth):
        acc = S * A[:, None, None]
        ws = A.copy()
        np.add.at(acc, geo.f, S[geo.g] * A[geo.g][:, None, None])
        np.add.at(acc, geo.g, S[geo.f] * A[geo.f][:, None, None])
        np.add.at(ws, geo.f, A[geo.g])
        np.add.at(ws, geo.g, A[geo.f])
        S = np.where(ws[:, None, None] > 0, acc / np.where(ws > 0, ws, 1.0)[:, None, None], S)
    q = lambda x, y: np.einsum("fi,fij,fj->f", x, S, y)  # noqa: E731
    a, b, c = q(u, u), 0.5 * (q(u, v) + q(v, u)), q(v, v)
    phi = 0.5 * np.arctan2(2 * b, a - c)
    mean = 0.5 * (a + c)
    rad = np.sqrt(0.25 * (a - c) ** 2 + b * b)
    k1, k2 = mean + rad, mean - rad
    return phi, np.abs(k1 - k2) / (np.abs(k1) + np.abs(k2) + kappa0)


def _closest_face(V, F, p):
    """Brute force: index of the triangle closest to point p (Ericson's closest-point-on-triangle, vectorised)."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    den = np.where(va + vb + vc == 0, 1.0, va + vb + vc)
    v_ = vb / den
    w_ = vc / den
    q = a + ab * v_[:, None] + ac * w_[:, None]
    # regions
    q = np.where(((d1 <= 0) & (d2 <= 0))[:, None], a, q)
    q = np.where(((d3 >= 0) & (d4 <= d3))[:, None], b, q)
    q = np.where(((d6 >= 0) & (d5 <= d6))[:, None], c, q)
    t = d1 / np.where(d1 - d3 == 0, 1, d1 - d3)
    q = np.where(((vc <= 0) & (d1 >= 0) & (d3 <= 0))[:, None], a + ab * t[:, None], q)
    t = d2 / np.where(d2 - d6 == 0, 1, d2 - d6)
    q = np.where(((vb <= 0) & (d2 >= 0) & (d6 <= 0))[:, None], a + ac * t[:, None], q)
    t = (d4 - d3) / np.where((d4 - d3) + (d5 - d6) == 0, 1, (d4 - d3) + (d5 - d6))
    q = np.where(((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0))[:, None], b + (c - b) * t[:, None], q)
    return int(np.argmin(((q - p) ** 2).sum(1)))


def constraints(V, F, geo: Geo, feature_edges, params=None, guides=None):
    """hard (F,) complex with nan for free faces; alpha (F,); q (F,) complex."""
    p = dict(DEFAULTS, **(params or {}))
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    nf = len(F)
    total_area = geo.area.sum()  # rework-1: A_f / total area (was / mean area: an O(N) weight)
    hard = np.full(nf, np.nan + 1j * np.nan)
    alpha = np.zeros(nf)
    q = np.zeros(nf, complex)
    E = [tuple(sorted(map(int, e))) for e in np.asarray(feature_edges).reshape(-1, 2)]
    chain, cl = split_clusters(E, p["cluster_hops"] if p["w_cluster"] > 0 else 0)
    diag = np.linalg.norm(V.max(0) - V.min(0))
    phi, an = curvature(V, F, geo, p["curv_smooth"], 1.0 / (p["curv_r0_rel"] * diag))
    if p["w_curv"] > 0:
        al = p["w_curv"] * geo.area / total_area * an
        on = al > 0
        alpha[on] = al[on]
        q[on] = np.exp(4j * phi[on])
    if p["hard_features"] and E:
        tang = chord_tangents(V, chain, p["tangent_hops"])
        s = np.zeros(nf, complex)
        wsum = np.zeros(nf)
        in_cl = np.zeros(nf, bool)
        for e in cl:
            for fi in geo.edge_faces.get(e, []):
                in_cl[fi] = True
        for e, t in tang.items():
            w = np.linalg.norm(V[e[1]] - V[e[0]])
            for fi in geo.edge_faces.get(e, []):
                th = np.arctan2(t @ geo.e2[fi], t @ geo.e1[fi])
                s[fi] += w * np.exp(4j * th)
                wsum[fi] += w
        for fi in range(nf):
            if wsum[fi] > 0 and abs(s[fi]) >= p["conflict_min"] * wsum[fi]:
                hard[fi] = s[fi] / abs(s[fi])
                continue
            if in_cl[fi]:
                a_cl = p["w_cluster"] * geo.area[fi] / total_area * an[fi]  # gated by anisotropy
                if a_cl > 0:
                    alpha[fi] = a_cl
                    q[fi] = np.exp(4j * phi[fi])
    if guides:
        g = json.loads(guides) if isinstance(guides, str) else guides
        lines = [(s["points"], s.get("closed", False), s.get("weight", 1.0), s.get("weight", 1.0) >= p["stroke_hard_weight"])
                 for s in g.get("strokes", []) if s["kind"] == "flow"]
        lines += [(lp["points"], True, 1.0, lp.get("keep", "soft") == "exact") for lp in g.get("loops", [])]
        if lines:
            ue = {tuple(sorted(e)) for t in F.tolist() for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}
            h = np.mean([np.linalg.norm(V[a] - V[b]) for a, b in ue])
            acc = np.zeros(nf, complex)
            wacc = np.zeros(nf)
            hard_s = np.zeros(nf, bool)
            for pts, closed, w, hs in lines:
                pts = [np.array(x, float) for x in pts]
                if closed and len(pts) > 1:
                    pts.append(pts[0])
                for a, b in zip(pts[:-1], pts[1:]):
                    d = (b - a) / np.linalg.norm(b - a)
                    n = max(1, int(np.ceil(np.linalg.norm(b - a) / h)))
                    for k in range(n):
                        x = a + (b - a) * (k + 0.5) / n
                        fi = _closest_face(V, F, x)
                        th = np.arctan2(d @ geo.e2[fi], d @ geo.e1[fi])
                        acc[fi] += w * np.exp(4j * th)
                        wacc[fi] += w
                        hard_s[fi] |= hs
            for fi in np.nonzero(wacc > 0)[0]:
                if abs(acc[fi]) < 1e-12 or not np.isnan(hard[fi]):
                    continue
                if hard_s[fi]:
                    hard[fi] = acc[fi] / abs(acc[fi])
                else:
                    alpha[fi] = p["w_stroke"] * wacc[fi]
                    q[fi] = acc[fi] / abs(acc[fi])
    return hard, alpha, q


def solve(geo: Geo, hard, alpha, q, eps=1e-8, tol=1e-13, maxiter=200000):
    """Minimise E over the free faces with JAX (CG on the Hessian-vector product). Returns z (F,) complex, info."""
    nf = len(geo.area)
    free = np.isnan(hard.real)
    idx = np.cumsum(free) - 1
    mass = np.maximum(geo.area / max(geo.area.mean(), 1e-300), MASS_FLOOR)  # rework-2: floored (Rust's MASS_FLOOR)
    zfix = jnp.asarray(np.where(free, 0, np.nan_to_num(hard)))
    rot = jnp.asarray(np.exp(4j * (geo.tf - geo.tg)))
    fsel, gsel, w = jnp.asarray(geo.f), jnp.asarray(geo.g), jnp.asarray(geo.w)
    freej = jnp.asarray(free)
    idxj = jnp.asarray(np.where(free, idx, 0))
    al, qj, mj = jnp.asarray(alpha), jnp.asarray(q), jnp.asarray(mass)

    def full(x):
        zc = x[0::2] + 1j * x[1::2]
        return jnp.where(freej, zc[idxj], zfix)

    def sq(c):  # |c|^2 without abs(): d|c|/dc is undefined (NaN) at c = 0, the CG start point
        return c.real ** 2 + c.imag ** 2

    def energy(x):
        z = full(x)
        e = jnp.sum(w * sq(z[fsel] - rot * z[gsel]))
        e = e + jnp.sum(jnp.where(freej, al * sq(z - qj) + eps * mj * sq(z), 0.0))
        return e

    grad = jax.jit(jax.grad(energy))
    nfree = int(free.sum())
    x0 = jnp.zeros(2 * nfree)
    b = -grad(x0)

    @jax.jit
    def hvp(v):
        return jax.jvp(grad, (x0,), (v,))[1]

    # Jacobi preconditioner: the Hessian's diagonal is 2 x (sum of incident w + alpha + eps M) for both re and im
    dg = np.zeros(nf)
    np.add.at(dg, geo.f, geo.w)
    np.add.at(dg, geo.g, geo.w)
    dg += alpha + eps * mass
    dfree = 2.0 * dg[free]
    pinv = jnp.asarray(np.repeat(1.0 / dfree, 2))
    x, info = jax.scipy.sparse.linalg.cg(hvp, b, M=lambda r: pinv * r, tol=tol, maxiter=maxiter)
    res = float(jnp.linalg.norm(hvp(x) - b) / jnp.linalg.norm(b))
    return np.asarray(full(x)), {"rel_residual": res, "free": nfree}


def directions(z, geo: Geo):
    th = np.angle(z) / 4.0
    return np.cos(th)[:, None] * geo.e1 + np.sin(th)[:, None] * geo.e2


def angle_diff_deg(d1, d2, geo: Geo):
    """Per-face difference of two cross fields given as world directions, modulo 90 degrees."""
    a1 = np.arctan2((d1 * geo.e2).sum(1), (d1 * geo.e1).sum(1))
    a2 = np.arctan2((d2 * geo.e2).sum(1), (d2 * geo.e1).sum(1))
    d = (a1 - a2 + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return np.degrees(np.abs(d))


def field(V, F, feature_edges, params=None, guides=None):
    geo = geometry(V, F)
    hard, alpha, q = constraints(V, F, geo, feature_edges, params, guides)
    z, info = solve(geo, hard, alpha, q, eps=dict(DEFAULTS, **(params or {}))["eps"])
    return directions(z, geo), geo, (hard, alpha, q), info
