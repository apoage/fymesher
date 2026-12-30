"""FYM-FS2: which program term each triangle lies on, and the exact unwrap of every term (UV in model units).

Per term type (canonical frame, see terms.canonicalise; one table also in README.md):
  box       one chart: the unfolded cross (+z centre, +-x left / right, +-y above / below, -z below +y), faces adjacent in
            UV where they are adjacent in 3D; 7 cut edges; isometric.
  cylinder  side = one rectangle (2 pi r x height, polygon-exact) cut by ONE seam on the least visible side
            (fymesher visibility scores); top / bottom cap = discs; side isometric (rigid unfolding of the facets).
  cone      side = one fan sector (exact development of the frustum), one seam on the least visible side; caps = discs.
  sphere    two hemispherical discs (Lambert azimuthal equal-area): area-true (uniform texel density), angle distortion
            grows to 1.41 at the rim; a lat-long strip was rejected: it has two poles of unbounded stretch.
  extrude   per profile loop one strip (perimeter x height), one seam per loop on the least visible side (chosen for the
            whole instance group so stacked copies agree); top / bottom cap = the profile polygon.
  revolve   the profile split into runs of band-like (steeper than 1:2) and disc-like segments: a band = one strip
            (u = mean radius x angle, v = profile arc length), a disc run = a polar disc; not isometric in general
            (distortion reported).
  planar    the polygon.
Developable sides (cylinder, cone, extrude) are refined by rigid unfolding of the actual mesh facets, fitted (rotation +
translation) onto the analytic chart, so primitive faces have distortion exactly 1.0.
"""
from __future__ import annotations

import math
from collections import defaultdict, deque
from typing import Any

import numpy as np

from structure_uv import terms as TM

# ---------------------------------------------------------------- mesh helpers


def face_normals(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    a = np.linalg.norm(n, axis=1)
    return n / np.maximum(a, 1e-300)[:, None], 0.5 * a


def edge_map(F: np.ndarray) -> dict[tuple[int, int], list[tuple[int, int]]]:
    """undirected edge (a < b) -> [(face, local corner index of the edge start)]."""
    em: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    for f, (a, b, c) in enumerate(F.tolist()):
        for k, (x, y) in enumerate(((a, b), (b, c), (c, a))):
            em[(x, y) if x < y else (y, x)].append((f, k))
    return em


def _seg_dist(P: np.ndarray, L: np.ndarray, closed: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Distance of 2D points P (n,2) to polyline L (k,2). Returns (dist, segment index, t in [0,1], arc length s)."""
    A = L
    B = np.roll(L, -1, axis=0) if closed else L[1:]
    A = A if closed else L[:-1]
    D = B - A
    seglen = np.linalg.norm(D, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seglen)])[:-1]
    best = np.full(len(P), np.inf)
    bi = np.zeros(len(P), int)
    bt = np.zeros(len(P))
    # chunk over segments to bound memory
    for s0 in range(0, len(A), 512):
        a, d = A[s0:s0 + 512], D[s0:s0 + 512]
        dd = np.maximum((d * d).sum(1), 1e-300)
        X = P[:, None, :] - a[None]
        t = np.clip((X * d[None]).sum(2) / dd[None], 0.0, 1.0)
        Q = a[None] + t[..., None] * d[None]
        dist = np.linalg.norm(P[:, None, :] - Q, axis=2)
        j = dist.argmin(1)
        dj = dist[np.arange(len(P)), j]
        upd = dj < best
        best[upd] = dj[upd]
        bi[upd] = j[upd] + s0
        bt[upd] = t[np.arange(len(P)), j][upd]
    s = cum[bi] + bt * seglen[bi]
    return best, bi, bt, s


def _point_in_poly(P: np.ndarray, L: np.ndarray) -> np.ndarray:
    x, y = P[:, 0][:, None], P[:, 1][:, None]
    x1, y1 = L[:, 0][None], L[:, 1][None]
    x2, y2 = np.roll(L[:, 0], -1)[None], np.roll(L[:, 1], -1)[None]
    cond = (y1 > y) != (y2 > y)
    xin = x1 + (y - y1) * (x2 - x1) / np.where(np.abs(y2 - y1) < 1e-300, 1e-300, (y2 - y1))
    return (np.sum(cond & (x < xin), axis=1) % 2) == 1


# ---------------------------------------------------------------- canonical coordinates

def canon_local(t: dict[str, Any], P: np.ndarray) -> np.ndarray:
    c = t["canon"]
    return (np.asarray(P, float) - c["o"]) @ c["R"]


def canon_dir(t: dict[str, Any], N: np.ndarray) -> np.ndarray:
    return np.asarray(N, float) @ t["canon"]["R"]


def revolve_runs(profile: np.ndarray, tol: float) -> list[dict[str, Any]]:
    """Profile (closed ccw (r, z)) -> runs of consecutive surface segments of one kind ('band' | 'disc'), split at
    creases (turn > 20 deg); segments lying on the axis (r ~ 0 at both ends) are not surface. A band run of ONE straight
    segment is a frustum and is developed exactly (fan / strip)."""
    P = np.asarray(profile, float)
    n = len(P)
    segs = []
    for i in range(n):
        a, b = P[i], P[(i + 1) % n]
        if a[0] <= tol and b[0] <= tol:
            segs.append(None)
            continue
        dr, dz = abs(b[0] - a[0]), abs(b[1] - a[1])
        segs.append("disc" if dr > 2.0 * dz else "band")
    # rotate so we start right after an axis segment (or at 0)
    start = next((i + 1 for i in range(n) if segs[i] is None), 0) % n
    runs: list[dict[str, Any]] = []
    for k in range(n):
        i = (start + k) % n
        kind = segs[i]
        if kind is None:
            continue
        prev = (i - 1) % n
        crease = False
        if segs[prev] is not None:
            d0 = P[i] - P[prev]
            d1 = P[(i + 1) % n] - P[i]
            c = float(d0 @ d1) / max(float(np.linalg.norm(d0) * np.linalg.norm(d1)), 1e-300)
            crease = c < math.cos(math.radians(20.0))
        if runs and runs[-1]["kind"] == kind and runs[-1]["segs"][-1] == prev and not crease:
            runs[-1]["segs"].append(i)
        else:
            runs.append({"kind": kind, "segs": [i]})
    return runs


# ---------------------------------------------------------------- classification

def classify(V: np.ndarray, F: np.ndarray, terms: list[dict[str, Any]], diag: float) -> tuple[np.ndarray, list[Any]]:
    """Per face: term id (-1 = residual) and patch key. A face belongs to a term patch when its three vertices lie on the
    patch's surface (flat: within 8e-3 diag; curved: between the inscribed polygon and the surface) and its normal agrees
    with the patch's outward normal (flat 8 deg, curved 40 deg; subtracted terms: inward). Ties: lowest term id."""
    Fn, _ = face_normals(V, F)
    m = len(F)
    best = np.full(m, np.inf)
    owner = np.full(m, -1, int)
    patch: list[Any] = [None] * m
    tol = 8e-3 * diag  # the arm emits half + mirror: surfaces sit up to ~0.4 % of the diagonal off the terms
    cos_flat, cos_curve = math.cos(math.radians(8)), math.cos(math.radians(40))
    fits: list[tuple[int, np.ndarray, list[Any]]] = []
    for t in terms:
        sgn = 1.0 if t["op"] == "add" else -1.0
        Q = canon_local(t, V[F].reshape(-1, 3)).reshape(m, 3, 3)
        Nl = canon_dir(t, Fn) * sgn
        C = Q.mean(1)
        p = t["canon"]["p"]
        ty = t["type"]
        cands: list[tuple[Any, np.ndarray, np.ndarray]] = []  # (patch key, ok mask, score)
        if ty == "box":
            half = np.asarray(p["half"], float)
            for ax in range(3):
                for s in (1.0, -1.0):
                    d = np.abs(Q[:, :, ax] - s * half[ax]).max(1)
                    other = [j for j in range(3) if j != ax]
                    inside = np.all(np.abs(Q[:, :, other]) <= half[other][None, None] + tol, axis=(1, 2))
                    ok = (d <= tol) & inside & (Nl[:, ax] * s >= cos_flat)
                    cands.append(((("+" if s > 0 else "-") + "xyz"[ax]), ok, d))
        elif ty in ("cylinder", "cone"):
            z0, z1 = float(p["z0"]), float(p["z1"])
            r0 = float(p["r"]) if ty == "cylinder" else float(p["r0"])
            r1 = float(p["r"]) if ty == "cylinder" else float(p["r1"])
            L = max(z1 - z0, 1e-12)
            rz = r0 + (r1 - r0) * (Q[:, :, 2] - z0) / L
            rho = np.linalg.norm(Q[:, :, :2], axis=2)
            inz = np.all((Q[:, :, 2] >= z0 - tol) & (Q[:, :, 2] <= z1 + tol), axis=1)
            dside = np.where(rho > rz + tol, np.inf, np.where(rho < rz * math.cos(math.radians(36)) - tol, np.inf, np.abs(rho - rz))).max(1)
            ph = np.arctan2(C[:, 1], C[:, 0])
            k = (r1 - r0) / L
            na = np.stack([np.cos(ph), np.sin(ph), -k * np.ones(m)], 1) / math.sqrt(1 + k * k)
            ok = inz & np.isfinite(dside) & ((Nl * na).sum(1) >= cos_curve)
            cands.append(("side", ok, dside / max(r0, r1, 1e-12) * tol))
            for key, zc, rc, s in (("top", z1, r1, 1.0), ("bottom", z0, r0, -1.0)):
                if rc <= tol:
                    continue
                d = np.abs(Q[:, :, 2] - zc).max(1)
                ok = (d <= tol) & np.all(rho <= rc + tol, axis=1) & (Nl[:, 2] * s >= cos_flat)
                cands.append((key, ok, d))
        elif ty == "sphere":
            r = float(p["r"])
            rad = np.linalg.norm(Q, axis=2)
            d = np.abs(rad - r)
            dmax = np.where(rad > r + tol, np.inf, np.where(rad < r * math.cos(math.radians(30)) - tol, np.inf, d)).max(1)
            cdir = C / np.maximum(np.linalg.norm(C, axis=1), 1e-300)[:, None]
            ok = np.isfinite(dmax) & ((Nl * cdir).sum(1) >= cos_curve)
            north = C[:, 2] >= 0
            cands.append(("north", ok & north, dmax / r * tol))
            cands.append(("south", ok & ~north, dmax / r * tol))
        elif ty == "extrude":
            z0, z1 = float(p["z0"]), float(p["z1"])
            L = max(z1 - z0, 1e-12)
            tp = np.asarray(p.get("taper", [1.0, 1.0]), float)
            frac = (Q[:, :, 2] - z0) / L
            sx = 1.0 + (tp[0] - 1.0) * frac
            sy = 1.0 + (tp[1] - 1.0) * frac
            XYu = np.stack([Q[:, :, 0] / np.maximum(sx, 1e-9), Q[:, :, 1] / np.maximum(sy, 1e-9)], 2)
            loops = [np.asarray(Lp, float) for Lp in p["loops"]]
            size = TM._size(t)
            tol_side = max(tol, 0.02 * size)
            inz = np.all((Q[:, :, 2] >= z0 - tol) & (Q[:, :, 2] <= z1 + tol), axis=1)
            for li, Lp in enumerate(loops):
                dist, si, _, _ = _seg_dist(XYu.reshape(-1, 2), Lp)
                dist = dist.reshape(m, 3).max(1)
                dc, sc, _, _ = _seg_dist(C[:, :2] / np.stack([sx.mean(1), sy.mean(1)], 1), Lp)
                D = np.roll(Lp, -1, axis=0) - Lp
                nrm = np.stack([D[:, 1], -D[:, 0]], 1)
                nrm /= np.maximum(np.linalg.norm(nrm, axis=1), 1e-300)[:, None]
                nxy = Nl[:, :2] / np.maximum(np.linalg.norm(Nl[:, :2], axis=1), 1e-300)[:, None]
                agree = (nxy * nrm[sc]).sum(1)
                tilt_ok = np.abs(Nl[:, 2]) <= (0.5 if np.any(np.abs(tp - 1) > 1e-6) else 0.2)
                ok = inz & (dist <= tol_side) & (agree >= cos_curve) & tilt_ok
                cands.append((f"side{li}", ok, dist / tol_side * tol))
            outer = loops[0]
            for key, zc, s, sc_ in (("top", z1, 1.0, tp), ("bottom", z0, -1.0, np.ones(2))):
                d = np.abs(Q[:, :, 2] - zc).max(1)
                Cxy = C[:, :2] / sc_[None]
                inside = _point_in_poly(Cxy, outer)
                for Lh in loops[1:]:
                    inside &= ~_point_in_poly(Cxy, Lh)
                ok = (d <= tol) & inside & (Nl[:, 2] * s >= cos_flat)
                cands.append((key, ok, d))
        elif ty == "revolve":
            prof = np.asarray(p["profile"], float)
            size = TM._size(t)
            tol_side = max(tol, 0.02 * size)
            rho = np.linalg.norm(Q[:, :, :2], axis=2)
            RZ = np.stack([rho, Q[:, :, 2]], 2).reshape(-1, 2)
            dist, _, _, _ = _seg_dist(RZ, prof)
            dist = dist.reshape(m, 3).max(1)
            rc = np.linalg.norm(C[:, :2], axis=1)
            _, sc, _, _ = _seg_dist(np.stack([rc, C[:, 2]], 1), prof)
            D = np.roll(prof, -1, axis=0) - prof
            nrz = np.stack([D[:, 1], -D[:, 0]], 1)
            nrz /= np.maximum(np.linalg.norm(nrz, axis=1), 1e-300)[:, None]
            ph = np.arctan2(C[:, 1], C[:, 0])
            na = np.stack([nrz[sc, 0] * np.cos(ph), nrz[sc, 0] * np.sin(ph), nrz[sc, 1]], 1)
            ok = (dist <= tol_side) & ((Nl * na).sum(1) >= cos_curve)
            runs = revolve_runs(prof, tol)
            seg_run = np.full(len(prof), -1)
            for ri, rr in enumerate(runs):
                seg_run[rr["segs"]] = ri
            for ri in range(len(runs)):
                cands.append((f"run{ri}", ok & (seg_run[sc] == ri), dist / tol_side * tol))
        elif ty == "planar":
            d = np.abs(Q[:, :, 2]).max(1)
            loops = [np.asarray(Lp, float) for Lp in p["loops"]]
            inside = _point_in_poly(C[:, :2], loops[0])
            for Lh in loops[1:]:
                inside &= ~_point_in_poly(C[:, :2], Lh)
            ok = (d <= tol) & inside & (np.abs(Nl[:, 2]) >= cos_flat)
            cands.append(("face", ok, d))
        tbest = np.full(m, np.inf)
        tpatch: list[Any] = [None] * m
        for key, ok, score in cands:
            upd = ok & (score < tbest - 1e-15)
            idx = np.nonzero(upd)[0]
            tbest[idx] = score[idx]
            for i in idx:
                tpatch[i] = key
        fits.append((t["id"], tbest, tpatch))
        upd = tbest < best - 1e-15
        idx = np.nonzero(upd)[0]
        best[idx] = tbest[idx]
        owner[idx] = t["id"]
        for i in idx:
            patch[i] = tpatch[i]
    # a face that fits several terms (coplanar / coincident surfaces, e.g. interpenetrating union shells) goes to the
    # term owning most of its connected shell; ties keep the best score / lowest term id
    multi = np.zeros(m, int)
    for _, tb, _ in fits:
        multi += np.isfinite(tb)
    if np.any(multi > 1):
        comp = _components(F)
        own_count: dict[tuple[int, int], int] = defaultdict(int)
        for f in np.nonzero(owner >= 0)[0]:
            own_count[(int(comp[f]), int(owner[f]))] += 1
        for f in np.nonzero(multi > 1)[0]:
            cands_f = [(own_count.get((int(comp[f]), tid), 0), -tid, tid, tp[f]) for tid, tb, tp in fits if np.isfinite(tb[f])]
            cands_f.sort(reverse=True)
            owner[f] = cands_f[0][2]
            patch[f] = cands_f[0][3]
    return owner, patch


def _components(F: np.ndarray) -> np.ndarray:
    """Connected components of faces over shared edges."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    m = len(F)
    em = edge_map(F)
    rows, cols = [], []
    for lst in em.values():
        for i in range(1, len(lst)):
            rows.append(lst[0][0])
            cols.append(lst[i][0])
    A = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(m, m))
    return connected_components(A, directed=False)[1]


# ---------------------------------------------------------------- analytic maps (canonical local coords -> metric UV)

def _wrap_corners(u: np.ndarray, uc: np.ndarray, period: float) -> np.ndarray:
    """Per-corner periodic coordinate made continuous with the triangle's centroid value (branch fix)."""
    return uc[:, None] + (u - uc[:, None] + 0.5 * period) % period - 0.5 * period


def _clamp_to_patch(ty: str, key: str, p: dict[str, Any], Q: np.ndarray) -> np.ndarray:
    """Clamp corners into the patch's extent (emitted meshes poke a little past a term: half + mirror emission, Boolean
    contact offsets), so a face never maps onto a neighbouring patch's area in the chart."""
    Q = Q.copy()
    if ty == "box":
        half = np.asarray(p["half"], float)
        for ax in range(3):
            Q[..., ax] = np.clip(Q[..., ax], -half[ax], half[ax])
    elif ty in ("cylinder", "cone", "extrude"):
        z0, z1 = float(p["z0"]), float(p["z1"])
        Q[..., 2] = np.clip(Q[..., 2], z0, z1)
        if ty != "extrude" and key in ("top", "bottom"):
            r = float(p["r"]) if ty == "cylinder" else float(p["r1"] if key == "top" else p["r0"])
            rho = np.linalg.norm(Q[..., :2], axis=-1)
            sc = np.where(rho > r, r / np.maximum(rho, 1e-300), 1.0)
            Q[..., 0] *= sc
            Q[..., 1] *= sc
    return Q


def analytic_uv(t: dict[str, Any], key: str, Q: np.ndarray, seam: float) -> np.ndarray:
    """Q (k,3,3) canonical local corner coords of faces on patch `key` -> (k,3,2) metric UV (before orientation fix and
    block placement). `seam`: the patch's seam parameter (angle for rotational types, arc length for extrude loops)."""
    p = t["canon"]["p"]
    ty = t["type"]
    Q = _clamp_to_patch(ty, key, p, Q)
    C = Q.mean(1)
    if ty == "box":
        a, b, c = (float(x) for x in p["half"])
        x, y, z = Q[..., 0], Q[..., 1], Q[..., 2]
        if key == "+z":
            return np.stack([x, y], -1)
        if key == "+y":
            return np.stack([x, b + (c - z)], -1)
        if key == "-y":
            return np.stack([x, -b - (c - z)], -1)
        if key == "+x":
            return np.stack([a + (c - z), y], -1)
        if key == "-x":
            return np.stack([-a - (c - z), y], -1)
        if key == "-z":
            return np.stack([x, b + 2 * c + (b - y)], -1)
    if ty in ("cylinder", "cone", "revolve", "sphere"):
        phi = np.arctan2(Q[..., 1], Q[..., 0]) - seam
        phic = np.arctan2(C[:, 1], C[:, 0]) - seam
        phic = phic % (2 * math.pi)
        phi = _wrap_corners(phi, phic, 2 * math.pi)
        rho = np.linalg.norm(Q[..., :2], axis=-1)
    if ty in ("cylinder", "cone"):
        z0, z1 = float(p["z0"]), float(p["z1"])
        r0 = float(p["r"]) if ty == "cylinder" else float(p["r0"])
        r1 = float(p["r"]) if ty == "cylinder" else float(p["r1"])
        if key in ("top", "bottom"):
            ca, sa = np.cos(phi), np.sin(phi)
            if key == "top":
                return np.stack([-rho * sa, rho * ca], -1)
            return np.stack([-rho * sa, -rho * ca], -1)
        L = z1 - z0
        if abs(r1 - r0) <= 1e-6 * max(L, 1e-12):
            return np.stack([r0 * phi, Q[..., 2] - z0], -1)
        za = z0 - r0 * L / (r1 - r0)  # apex height
        slant = math.sqrt((r1 - r0) ** 2 + L * L)
        sinb = abs(r1 - r0) / slant
        s = np.sqrt((Q[..., 2] - za) ** 2 + rho ** 2)
        psi = (phi - math.pi) * sinb
        sgn = -1.0 if za > z1 else 1.0
        return np.stack([s * np.sin(psi), sgn * s * np.cos(psi)], -1)
    if ty == "sphere":
        r = float(p["r"])
        d = Q / np.maximum(np.linalg.norm(Q, axis=-1), 1e-300)[..., None]
        if key == "north":
            th = np.arccos(np.clip(d[..., 2], -1, 1))
            R = 2 * r * np.sin(th / 2)
            return np.stack([R * np.cos(phi), R * np.sin(phi)], -1)
        th = np.arccos(np.clip(-d[..., 2], -1, 1))
        R = 2 * r * np.sin(th / 2)
        return np.stack([R * np.cos(phi), -R * np.sin(phi)], -1)
    if ty == "extrude":
        z0, z1 = float(p["z0"]), float(p["z1"])
        if key in ("top", "bottom"):
            return np.stack([Q[..., 0], Q[..., 1] if key == "top" else -Q[..., 1]], -1)
        li, pk = _side_key(key)
        Lp = np.asarray(p["loops"][li], float)
        per = float(np.linalg.norm(np.roll(Lp, -1, axis=0) - Lp, axis=1).sum())
        if pk is not None:
            seam = extrude_pieces(p, li)[pk][0]
        tp = np.asarray(p.get("taper", [1.0, 1.0]), float)
        Lz = max(z1 - z0, 1e-12)
        frac = (Q[..., 2] - z0) / Lz
        XY = np.stack([Q[..., 0] / (1 + (tp[0] - 1) * frac), Q[..., 1] / (1 + (tp[1] - 1) * frac)], -1)
        _, _, _, s = _seg_dist(XY.reshape(-1, 2), Lp)
        s = s.reshape(Q.shape[0], 3) - seam
        fc = (C[:, 2] - z0) / Lz
        XYc = np.stack([C[:, 0] / (1 + (tp[0] - 1) * fc), C[:, 1] / (1 + (tp[1] - 1) * fc)], -1)
        _, _, _, scen = _seg_dist(XYc, Lp)
        scen = (scen - seam) % per
        s = _wrap_corners(s, scen, per)
        return np.stack([s, Q[..., 2] - z0], -1)
    if ty == "revolve":
        prof = np.asarray(p["profile"], float)
        runs = revolve_runs(prof, 1e-9 * TM._size(t))
        run = runs[int(key[3:])]
        if run["kind"] == "disc":
            return np.stack([rho * np.cos(phi), rho * np.sin(phi)], -1)
        pts = [prof[run["segs"][0]]] + [prof[(i + 1) % len(prof)] for i in run["segs"]]
        PL = np.asarray(pts, float)
        if len(run["segs"]) == 1:
            fr = _frustum(PL)
            return analytic_uv({"type": "cone", "canon": {"p": fr}}, "side", Q, seam)
        rmean = float(np.mean(PL[:, 0]))
        _, _, _, s = _seg_dist(np.stack([rho, Q[..., 2]], -1).reshape(-1, 2), PL, closed=False)
        return np.stack([rmean * phi, -s.reshape(Q.shape[0], 3)], -1)
    if ty == "planar":
        return Q[..., :2].copy()
    raise ValueError(f"no map for {ty}:{key}")


def patch_domain(t: dict[str, Any], key: str) -> list[np.ndarray]:
    """Full analytic domain polygons of a patch in its metric UV (before orientation fix): the readable layer keeps the
    whole function's chart, so a box always reads as a cross."""
    p = t["canon"]["p"]
    ty = t["type"]

    def rect(u0, v0, u1, v1):
        return np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]], float)

    def disc(r, n=64, flip=False):
        a = np.linspace(0, 2 * math.pi, n, endpoint=False)
        return np.stack([r * np.cos(a), r * np.sin(a)], 1)
    if ty == "box":
        a, b, c = (float(x) for x in p["half"])
        return {"+z": [rect(-a, -b, a, b)], "+y": [rect(-a, b, a, b + 2 * c)], "-y": [rect(-a, -b - 2 * c, a, -b)],
                "+x": [rect(a, -b, a + 2 * c, b)], "-x": [rect(-a - 2 * c, -b, -a, b)], "-z": [rect(-a, b + 2 * c, a, 3 * b + 2 * c)]}[key]
    if ty in ("cylinder", "cone"):
        z0, z1 = float(p["z0"]), float(p["z1"])
        r0 = float(p["r"]) if ty == "cylinder" else float(p["r0"])
        r1 = float(p["r"]) if ty == "cylinder" else float(p["r1"])
        if key == "top":
            return [disc(r1)]
        if key == "bottom":
            return [disc(r0)]
        L = z1 - z0
        if abs(r1 - r0) <= 1e-6 * max(L, 1e-12):
            return [rect(0, 0, 2 * math.pi * r0, L)]
        za = z0 - r0 * L / (r1 - r0)
        slant = math.sqrt((r1 - r0) ** 2 + L * L)
        sinb = abs(r1 - r0) / slant
        s0, s1 = math.hypot(z0 - za, r0), math.hypot(z1 - za, r1)
        psi = (np.linspace(0, 2 * math.pi, 65) - math.pi) * sinb
        sgn = -1.0 if za > z1 else 1.0
        outer = np.stack([max(s0, s1) * np.sin(psi), sgn * max(s0, s1) * np.cos(psi)], 1)
        inner = np.stack([min(s0, s1) * np.sin(psi[::-1]), sgn * min(s0, s1) * np.cos(psi[::-1])], 1)
        return [np.vstack([outer, inner])]
    if ty == "sphere":
        return [disc(float(p["r"]) * math.sqrt(2.0))]
    if ty == "extrude":
        if key in ("top", "bottom"):
            Lp = np.asarray(p["loops"][0], float)
            tp = np.asarray(p.get("taper", [1.0, 1.0]), float) if key == "top" else np.ones(2)
            Lp = Lp * tp
            return [Lp if key == "top" else Lp * np.array([1.0, -1.0])]
        li, pk = _side_key(key)
        Lp = np.asarray(p["loops"][li], float)
        per = float(np.linalg.norm(np.roll(Lp, -1, axis=0) - Lp, axis=1).sum())
        if pk is not None:
            per = extrude_pieces(p, li)[pk][1]
        return [rect(0, 0, per, float(p["z1"]) - float(p["z0"]))]
    if ty == "revolve":
        prof = np.asarray(p["profile"], float)
        runs = revolve_runs(prof, 1e-9 * TM._size(t))
        run = runs[int(key[3:])]
        pts = np.asarray([prof[run["segs"][0]]] + [prof[(i + 1) % len(prof)] for i in run["segs"]], float)
        if run["kind"] == "disc":
            return [disc(float(pts[:, 0].max()))]
        if len(run["segs"]) == 1:
            return patch_domain({"type": "cone", "canon": {"p": _frustum(pts)}}, "side")
        rmean = float(np.mean(pts[:, 0]))
        ln = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        return [rect(0, -ln, 2 * math.pi * rmean, 0)]
    if ty == "planar":
        return [np.asarray(p["loops"][0], float)]
    raise ValueError(ty)


def _frustum(PL: np.ndarray) -> dict[str, float]:
    """One straight (r, z) profile segment -> cone parameters (z ascending)."""
    (ra, za), (rb, zb) = PL[0], PL[-1]
    if za > zb:
        (ra, za), (rb, zb) = (rb, zb), (ra, za)
    return {"r0": float(ra), "r1": float(rb), "z0": float(za), "z1": float(zb)}


def revolve_frustum_run(t: dict[str, Any], key: str) -> bool:
    if t["type"] != "revolve" or not key.startswith("run"):
        return False
    prof = np.asarray(t["canon"]["p"]["profile"], float)
    runs = revolve_runs(prof, 1e-9 * TM._size(t))
    run = runs[int(key[3:])]
    return run["kind"] == "band" and len(run["segs"]) == 1


def _side_key(key: str) -> tuple[int, int | None]:
    """'side3' -> (3, None); 'side3p1' -> (3, 1)."""
    body = key[4:]
    if "p" in body:
        a, b = body.split("p")
        return int(a), int(b)
    return int(body), None


SPLIT_ASPECT = 6.0      # an extrusion strip longer than 6 x its height ...
SPLIT_CREASE_DEG = 30.0  # ... is cut at the profile's creases (hard edges) into straight pieces


def extrude_pieces(p: dict[str, Any], li: int) -> list[tuple[float, float]] | None:
    """Long thin extrusion strips (perimeter > 6 x height) are cut at the profile's creases (turn > 30 deg), so one
    long strip does not set the atlas size (a plank's side strip is twice its length). Returns [(s_start, length)] in
    profile arc length (first piece starts at the first crease), or None (one strip with one seam)."""
    Lp = np.asarray(p["loops"][li], float)
    h = float(p["z1"]) - float(p["z0"])
    D = np.roll(Lp, -1, axis=0) - Lp
    seg = np.linalg.norm(D, axis=1)
    per = float(seg.sum())
    if per <= SPLIT_ASPECT * max(h, 1e-12):
        return None
    cum = np.concatenate([[0.0], np.cumsum(seg)])[:-1]
    Dn = D / np.maximum(seg, 1e-300)[:, None]
    turn = (Dn * np.roll(Dn, 1, axis=0)).sum(1)
    cr = [float(cum[i]) for i in range(len(Lp)) if turn[i] < math.cos(math.radians(SPLIT_CREASE_DEG))]
    if len(cr) < 2:
        return None
    return [(cr[k], (cr[(k + 1) % len(cr)] - cr[k]) % per or per) for k in range(len(cr))]


def patch_slot(ty: str, key: str) -> str:
    if ty == "box":
        return "main"
    if ty == "extrude" and key.startswith("side") and "p" in key:
        return "main" if key == "side0p0" else "stack"
    if key in ("side", "side0", "north", "face"):
        return "main"
    if key == "top":
        return "above"
    if key == "bottom":
        return "below"
    if ty == "revolve":
        return "stack"
    return "right"


def periodic(ty: str, key: str) -> bool:
    return (ty in ("cylinder", "cone") and key == "side") or (ty == "extrude" and key.startswith("side") and "p" not in key) or \
        (ty == "revolve") or (ty == "sphere")


def developable(ty: str, key: str) -> bool:
    return (ty in ("cylinder", "cone") and key == "side") or (ty == "extrude" and key.startswith("side"))


# ---------------------------------------------------------------- seams from visibility

def seam_param(params: np.ndarray, weights: np.ndarray, corner_params: np.ndarray, period: float, nbins: int = 72) -> float:
    """Least visible seam position: bin the faces' centroid parameters, take the bin with the smallest visible area (ties:
    lowest bin), snap to the nearest mesh vertex parameter so the seam runs along mesh edges."""
    if len(params) == 0:
        return 0.0
    b = np.floor((params % period) / period * nbins).astype(int) % nbins
    w = np.bincount(b, weights=weights, minlength=nbins)
    # smooth over the neighbours so a seam is not put in a one-bin gap between two visible facets
    ws = w + 0.5 * (np.roll(w, 1) + np.roll(w, -1))
    k = int(np.argmin(ws))
    target = (k + 0.5) * period / nbins
    cp = np.asarray(corner_params, float) % period
    if len(cp):
        d = np.abs((cp - target + 0.5 * period) % period - 0.5 * period)
        target = float(cp[int(np.argmin(d))])
    return float(target)


# ---------------------------------------------------------------- rigid unfolding of a developable patch

def unfold_patch(V3: np.ndarray, Fp: np.ndarray, uv_ref: np.ndarray, conn_pairs: list[tuple[int, int, int, int]]) -> np.ndarray | None:
    """Rigid (isometric) unfolding of the faces Fp (k,3 vertex ids; V3 their canonical coords) along the connections
    `conn_pairs` (face i, face j, shared vertex a, shared vertex b), component by component, each component fitted by a
    proper rotation + translation onto the analytic UV `uv_ref` (k,3,2). Returns (k,3,2) or None when a component does
    not fit (residual > 1 % of its size: the surface was not developable)."""
    k = len(Fp)
    out = np.zeros((k, 3, 2))
    placed = np.zeros(k, bool)
    nbr: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
    for i, j, a, b in conn_pairs:
        nbr[i].append((j, a, b))
        nbr[j].append((i, a, b))
    sign_ref = np.sign(_signed(uv_ref))
    for seed in range(k):
        if placed[seed]:
            continue
        comp = [seed]
        # seed: place with the analytic orientation
        P = V3[Fp[seed]]
        e0 = P[1] - P[0]
        l0 = np.linalg.norm(e0)
        if l0 < 1e-300:
            out[seed] = uv_ref[seed]
            placed[seed] = True
            continue
        x2 = float((P[2] - P[0]) @ e0 / l0)
        y2 = float(np.sqrt(max(np.linalg.norm(P[2] - P[0]) ** 2 - x2 * x2, 0.0)))
        sg = sign_ref[seed] if sign_ref[seed] != 0 else 1.0
        out[seed] = np.array([[0, 0], [l0, 0], [x2, sg * y2]])
        placed[seed] = True
        q = deque([seed])
        while q:
            i = q.popleft()
            for j, a, b in nbr[i]:
                if placed[j]:
                    continue
                fi = list(Fp[i])
                fj = list(Fp[j])
                A2, B2 = out[i][fi.index(a)], out[i][fi.index(b)]
                c = [x for x in fj if x != a and x != b][0]
                la = np.linalg.norm(V3[c] - V3[a])
                lb = np.linalg.norm(V3[c] - V3[b])
                lab = np.linalg.norm(B2 - A2)
                if lab < 1e-300:
                    continue
                e = (B2 - A2) / lab
                nn = np.array([-e[1], e[0]])
                x = (la * la - lb * lb + lab * lab) / (2 * lab)
                y = math.sqrt(max(la * la - x * x, 0.0))
                cand = []
                for ys in (y, -y):
                    C2 = A2 + x * e + ys * nn
                    tri = np.zeros((3, 2))
                    tri[fj.index(a)], tri[fj.index(b)], tri[fj.index(c)] = A2, B2, C2
                    cand.append(tri)
                s0 = _signed(cand[0][None])[0]
                out[j] = cand[0] if np.sign(s0) == sg else cand[1]
                placed[j] = True
                comp.append(j)
                q.append(j)
        # fit component onto the analytic chart (rotation + translation)
        X = out[comp].reshape(-1, 2)
        Y = uv_ref[comp].reshape(-1, 2)
        mx, my = X.mean(0), Y.mean(0)
        H = (X - mx).T @ (Y - my)
        U, _, Wt = np.linalg.svd(H)
        R = (U @ Wt).T
        if np.linalg.det(R) < 0:
            return None
        Z = (X - mx) @ R.T + my
        size = max(float(np.ptp(Y, axis=0).max()), 1e-12)
        if float(np.sqrt(((Z - Y) ** 2).sum(1).mean())) > 0.01 * size + 1e-9:
            return None
        out[comp] = Z.reshape(-1, 3, 2)
    # make the chart continuous: a vertex's corners on the same side of the seam (same analytic UV) get one position
    # (slightly non-planar facets of an emitted mesh make the tree unfolding disagree by ~1e-4 on non-tree edges)
    scale = max(float(np.abs(uv_ref).max()), 1e-12)
    keys: dict[tuple, list[tuple[int, int]]] = defaultdict(list)
    for i in range(k):
        for c in range(3):
            q = np.round(uv_ref[i, c] / scale, 6)
            keys[(int(Fp[i, c]), float(q[0]), float(q[1]))].append((i, c))
    for lst in keys.values():
        if len(lst) > 1:
            mpos = np.mean([out[i, c] for i, c in lst], axis=0)
            for i, c in lst:
                out[i, c] = mpos
    return out


def _signed(T: np.ndarray) -> np.ndarray:
    d1 = T[:, 1] - T[:, 0]
    d2 = T[:, 2] - T[:, 0]
    return 0.5 * (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])


# ---------------------------------------------------------------- all term charts

def build_term_charts(V: np.ndarray, F: np.ndarray, terms: list[dict[str, Any]], groups: list[list[int]], owner: np.ndarray,
                      patch: list[Any], vis: np.ndarray) -> dict[str, Any]:
    """Metric UV per structured face (in its patch's local chart, orientation-fixed) plus seams and domains.

    Returns {"uv": (m,3,2) (nan for residual faces), "seams": {(term, patch): param}, "flip_u": {(group, patch): bool},
    "domains": {(group, patch): [polys]}, "unfolded": {(term, patch): bool}}."""
    m = len(F)
    _, A = face_normals(V, F)
    uv = np.full((m, 3, 2), np.nan)
    seams: dict[Any, float] = {}
    unfolded: dict[Any, bool] = {}
    by_tp: dict[tuple[int, str], np.ndarray] = {}
    owner = np.asarray(owner)
    # long extrusion strips: relabel their faces to crease-to-crease pieces (in place: the caller reports these keys)
    for t in terms:
        if t["type"] != "extrude":
            continue
        p = t["canon"]["p"]
        for li in range(len(p["loops"])):
            pcs = extrude_pieces(p, li)
            if pcs is None:
                continue
            fi = np.array([f for f in np.nonzero(owner == t["id"])[0] if patch[f] == f"side{li}"], int)
            if not len(fi):
                continue
            Q = canon_local(t, V[F[fi]].reshape(-1, 3)).reshape(len(fi), 3, 3)
            sc = analytic_uv(t, f"side{li}", Q, 0.0)[..., 0].mean(1)
            Lp = np.asarray(p["loops"][li], float)
            per = float(np.linalg.norm(np.roll(Lp, -1, axis=0) - Lp, axis=1).sum())
            for f, sv in zip(fi.tolist(), sc.tolist()):
                k = max(range(len(pcs)), key=lambda j: (((sv - pcs[j][0]) % per) < pcs[j][1], -((sv - pcs[j][0]) % per)))
                patch[f] = f"side{li}p{k}"
    keys = np.array([k if k is not None else "" for k in patch], dtype=object)
    for t in terms:
        fi = np.nonzero(owner == t["id"])[0]
        for key in sorted(set(keys[fi].tolist())):
            by_tp[(t["id"], key)] = fi[keys[fi] == key]
    gid_of = {}
    for gi, g in enumerate(groups):
        for tid in g:
            gid_of[tid] = gi
    em = edge_map(F)
    # seams: rotational types per instance, extrude loops per group (stacked copies must agree)
    for gi, g in enumerate(groups):
        t0 = terms[g[0]]
        ty = t0["type"]
        patch_keys = sorted({k for (tid, k) in by_tp if tid in g})
        for key in patch_keys:
            if not periodic(ty, key):
                continue
            if ty == "extrude":
                Lp = np.asarray(t0["canon"]["p"]["loops"][int(key[4:])], float)
                per = float(np.linalg.norm(np.roll(Lp, -1, axis=0) - Lp, axis=1).sum())
                prm, wts, cps = [], [], []
                for tid in g:
                    fi = by_tp.get((tid, key), np.zeros(0, int))
                    if len(fi) == 0:
                        continue
                    Q = canon_local(terms[tid], V[F[fi]].reshape(-1, 3)).reshape(len(fi), 3, 3)
                    s_raw = analytic_uv(terms[tid], key, Q, 0.0)[..., 0]
                    prm.append(s_raw.mean(1) % per)
                    wts.append(A[fi] * vis[fi])
                    cps.append(s_raw.ravel() % per)
                sv = seam_param(np.concatenate(prm), np.concatenate(wts), np.concatenate(cps), per) if prm else 0.0
                for tid in g:
                    seams[(tid, key)] = sv
            else:
                for tid in g:
                    fi = by_tp.get((tid, key), np.zeros(0, int))
                    if len(fi) == 0:
                        continue
                    if ty == "sphere" or (ty == "revolve"):
                        # one seam angle per instance, shared by all its patches (chosen on the whole term)
                        if (tid, "_rot") not in seams:
                            fa = np.nonzero(owner == tid)[0]
                            Qa = canon_local(terms[tid], V[F[fa]].reshape(-1, 3)).reshape(len(fa), 3, 3)
                            ph = np.arctan2(Qa[..., 1], Qa[..., 0]) % (2 * math.pi)
                            seams[(tid, "_rot")] = seam_param(ph.mean(1), A[fa] * vis[fa], ph.ravel(), 2 * math.pi)
                        seams[(tid, key)] = seams[(tid, "_rot")]
                        continue
                    Q = canon_local(terms[tid], V[F[fi]].reshape(-1, 3)).reshape(len(fi), 3, 3)
                    ph = np.arctan2(Q[..., 1], Q[..., 0]) % (2 * math.pi)
                    seams[(tid, key)] = seam_param(ph.mean(1), A[fi] * vis[fi], ph.ravel(), 2 * math.pi)
            # cylinder / cone caps share the side's seam angle so they rotate with it
        for tid in g:
            if ty in ("cylinder", "cone"):
                sv = seams.get((tid, "side"))
                if sv is None:
                    sv = 0.0
                    seams[(tid, "side")] = sv
                seams[(tid, "top")] = sv
                seams[(tid, "bottom")] = sv
    flip_u: dict[Any, bool] = {}
    domains: dict[Any, list[np.ndarray]] = {}
    for gi, g in enumerate(groups):
        t0 = terms[g[0]]
        ty = t0["type"]
        patch_keys = sorted({k for (tid, k) in by_tp if tid in g})
        if ty == "box":
            patch_keys = ["+z", "+y", "-y", "+x", "-x", "-z"]
        elif ty in ("cylinder", "cone"):
            pk = ["side"]
            p = t0["canon"]["p"]
            r0 = float(p.get("r", p.get("r0", 0)))
            r1 = float(p.get("r", p.get("r1", 0)))
            if r1 > 1e-12:
                pk.append("top")
            if r0 > 1e-12:
                pk.append("bottom")
            patch_keys = pk
        elif ty == "extrude":
            patch_keys = []
            for i in range(len(t0["canon"]["p"]["loops"])):
                pcs = extrude_pieces(t0["canon"]["p"], i)
                patch_keys += [f"side{i}"] if pcs is None else [f"side{i}p{k}" for k in range(len(pcs))]
            patch_keys += ["top", "bottom"]
        elif ty == "sphere":
            patch_keys = ["north", "south"]
        elif ty == "revolve":
            patch_keys = [f"run{i}" for i in range(len(revolve_runs(np.asarray(t0["canon"]["p"]["profile"], float), 1e-9 * TM._size(t0))))]
        elif ty == "planar":
            patch_keys = ["face"]
        # orientation per (group, patch): the outward-normal winding must give positive UV area on non-mirrored members
        signed_sum: dict[str, float] = defaultdict(float)
        raw: dict[tuple[int, str], np.ndarray] = {}
        for tid in g:
            for key in patch_keys:
                fi = by_tp.get((tid, key), np.zeros(0, int))
                if len(fi) == 0:
                    continue
                Q = canon_local(terms[tid], V[F[fi]].reshape(-1, 3)).reshape(len(fi), 3, 3)
                u = analytic_uv(terms[tid], key, Q, seams.get((tid, key), 0.0))
                raw[(tid, key)] = u
                if not terms[tid].get("mirrored"):
                    signed_sum[key] += float(_signed(u).sum())
        box_flip = None
        if ty == "box":
            box_flip = sum(signed_sum.values()) < 0
        for key in patch_keys:
            fl = box_flip if box_flip is not None else (signed_sum.get(key, 0.0) < 0 if key in signed_sum else (t0["op"] == "sub"))
            flip_u[(gi, key)] = bool(fl)
            dom = [d.copy() for d in patch_domain(t0, key)]
            if fl:
                for d in dom:
                    d[:, 0] *= -1
            domains[(gi, key)] = dom
        for (tid, key), u in raw.items():
            fi = by_tp[(tid, key)]
            if flip_u[(gi, key)]:
                u = u.copy()
                u[..., 0] *= -1
            if developable(ty, key) or revolve_frustum_run(terms[tid], key):
                # rigid unfolding along edges that are continuous in the analytic chart (not across the seam)
                loc = {f: i for i, f in enumerate(fi.tolist())}
                pairs = []
                for f in fi.tolist():
                    for kk in range(3):
                        a, b = int(F[f, kk]), int(F[f, (kk + 1) % 3])
                        e = (a, b) if a < b else (b, a)
                        for (g2, _) in em[e]:
                            if g2 > f and g2 in loc:
                                i, j = loc[f], loc[g2]
                                ia = list(F[f]).index(a)
                                ib = list(F[f]).index(b)
                                ja = list(F[g2]).index(a)
                                jb = list(F[g2]).index(b)
                                if np.allclose(u[i, ia], u[j, ja], atol=1e-6 * (1 + abs(u[i, ia]).max())) and \
                                        np.allclose(u[i, ib], u[j, jb], atol=1e-6 * (1 + abs(u[i, ib]).max())):
                                    pairs.append((i, j, a, b))
                Qc = canon_local(terms[tid], V)
                Fl = F[fi]
                uf = unfold_patch(Qc, Fl, u, pairs)
                unfolded[(tid, key)] = uf is not None
                if uf is not None:
                    u = uf
            uv[fi] = u
    return {"uv": uv, "seams": seams, "flip_u": flip_u, "domains": domains, "unfolded": unfolded, "gid_of": gid_of,
            "by_tp": by_tp}
