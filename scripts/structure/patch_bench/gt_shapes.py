"""FYM-FS10 ground-truth shapes, built WITHOUT the family code (numpy only): closed, consistently wound triangle
meshes with their exact patch list. Each builder returns (V, F, gt) with gt = {"patches": [{"type", ...params}],
"curves": {"line": n, "arc": n, "circle": n}}.

- box_fillet:   a box with one edge rounded (extruded profile: rectangle with one tangent arc corner)
- plate_boss:   a square plate with a cylindrical boss on top
- cone_on_cyl:  a cylinder with a truncated cone on top (revolved profile)
- l_arc:        an L-profile whose inner corner is a concave arc (extruded)
"""
from __future__ import annotations

import math

import numpy as np


def _ear_clip(P: np.ndarray) -> list[list[int]]:
    """Triangulate a simple CCW polygon (indices into P) by ear clipping (O(n^2), Eberly 2002)."""
    idx = list(range(len(P)))
    tris = []

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def inside(p, a, b, c):
        return cross(a, b, p) >= -1e-15 and cross(b, c, p) >= -1e-15 and cross(c, a, p) >= -1e-15
    guard = 0
    while len(idx) > 3 and guard < 100000:
        guard += 1
        n = len(idx)
        best = None
        for k in range(n):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % n]
            a, b, c = P[i0], P[i1], P[i2]
            cr = cross(a, b, c)
            if cr <= 1e-15:
                continue
            if any(inside(P[j], a, b, c) for j in idx if j not in (i0, i1, i2)):
                continue
            # prefer the fattest ear (better triangles)
            q = cr / max((np.linalg.norm(b - a) + np.linalg.norm(c - b) + np.linalg.norm(a - c)) ** 2, 1e-30)
            if best is None or q > best[0]:
                best = (q, k)
        if best is None:
            break
        k = best[1]
        tris.append([idx[k - 1], idx[k], idx[(k + 1) % len(idx)]])
        idx.pop(k)
    if len(idx) == 3:
        tris.append(idx[:])
    return tris


def _arc(c, r, a0, a1, n):
    t = np.linspace(a0, a1, n + 1)
    return np.c_[c[0] + r * np.cos(t), c[1] + r * np.sin(t)]


def _densify(poly: np.ndarray, step: float) -> np.ndarray:
    out = []
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        k = max(1, int(math.ceil(np.linalg.norm(b - a) / step)))
        out.extend(a + np.outer(np.arange(k) / k, b - a))
    return np.asarray(out)


def extrude(profile: np.ndarray, depth: float, rows: int):
    """Closed prism of a CCW profile along +z (z in [0, depth])."""
    n = len(profile)
    V = []
    for j in range(rows + 1):
        z = depth * j / rows
        V.extend(np.c_[profile, np.full(n, z)])
    V = np.asarray(V)
    F = []
    for j in range(rows):
        for i in range(n):
            a, b = j * n + i, j * n + (i + 1) % n
            c, d = a + n, b + n
            F += [[a, b, d], [a, d, c]]
    cap = _ear_clip(profile)
    top = rows * n
    F += [[top + t[0], top + t[1], top + t[2]] for t in cap]
    F += [[t[0], t[2], t[1]] for t in cap]
    return V, np.asarray(F, np.int64)


def box_fillet(W=2.0, H=1.0, D=1.5, r=0.4, step=0.05, arc_n=48):
    pts = [np.array([0.0, 0.0]), np.array([W, 0.0])]
    arc = _arc((W - r, H - r), r, 0.0, math.pi / 2, arc_n)
    poly = np.r_[[[0.0, 0.0]], [[W, 0.0]], arc, [[0.0, H]]]
    del pts
    # densify the straight sides (keep the arc as is)
    out = []
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        L = np.linalg.norm(b - a)
        k = max(1, int(math.ceil(L / step))) if L > 2 * step else 1
        out.extend(a + np.outer(np.arange(k) / k, b - a))
    prof = np.asarray(out)
    V, F = extrude(prof, D, max(2, int(D / step)))
    gt = {"patches": [
        {"type": "plane", "n": [0, 0, -1], "d": 0.0}, {"type": "plane", "n": [0, 0, 1], "d": D},
        {"type": "plane", "n": [0, -1, 0], "d": 0.0}, {"type": "plane", "n": [-1, 0, 0], "d": 0.0},
        {"type": "plane", "n": [1, 0, 0], "d": W}, {"type": "plane", "n": [0, 1, 0], "d": H},
        {"type": "cylinder", "a": [0, 0, 1], "r": r, "axis_point": [W - r, H - r, 0.0]}],
        "curves": {"arc": 2}}
    return V, F, gt


def l_arc(W=2.0, H=2.0, t=0.6, r=0.35, D=1.0, step=0.05, arc_n=40):
    # L: outer corner at origin; inner corner at (t, t) replaced by a concave arc of radius r centred at (t+r, t+r)
    arc = _arc((t + r, t + r), r, -math.pi / 2, -math.pi, arc_n)   # from (t+r, t) to (t, t+r), clockwise = concave
    corners = np.r_[[[0.0, 0.0]], [[W, 0.0]], [[W, t]], arc, [[t, H]], [[0.0, H]]]
    out = []
    for i in range(len(corners)):
        a, b = corners[i], corners[(i + 1) % len(corners)]
        L = np.linalg.norm(b - a)
        k = max(1, int(math.ceil(L / step))) if L > 2 * step else 1
        out.extend(a + np.outer(np.arange(k) / k, b - a))
    prof = np.asarray(out)
    V, F = extrude(prof, D, max(2, int(D / step)))
    gt = {"patches": [
        {"type": "plane", "n": [0, 0, -1], "d": 0.0}, {"type": "plane", "n": [0, 0, 1], "d": D},
        {"type": "plane", "n": [0, -1, 0], "d": 0.0}, {"type": "plane", "n": [-1, 0, 0], "d": 0.0},
        {"type": "plane", "n": [1, 0, 0], "d": W}, {"type": "plane", "n": [0, 1, 0], "d": H},
        {"type": "plane", "n": [0, 1, 0], "d": t}, {"type": "plane", "n": [1, 0, 0], "d": t},
        {"type": "cylinder", "a": [0, 0, 1], "r": r, "axis_point": [t + r, t + r, 0.0]}],
        "curves": {"arc": 2}}
    return V, F, gt


def revolve(profile_rz: np.ndarray, n: int):
    """Closed solid of revolution about z of an open profile [(r, z)] from the axis (r=0) back to the axis."""
    m = len(profile_rz)
    assert profile_rz[0, 0] == 0 and profile_rz[-1, 0] == 0
    V = [np.array([0.0, 0.0, profile_rz[0, 1]])]
    ring_id = []
    for j in range(1, m - 1):
        r, z = profile_rz[j]
        th = 2 * math.pi * np.arange(n) / n
        ring_id.append(len(V))
        V.extend(np.c_[r * np.cos(th), r * np.sin(th), np.full(n, z)])
    top = len(V)
    V.append(np.array([0.0, 0.0, profile_rz[-1, 1]]))
    F = []
    r0 = ring_id[0]
    for i in range(n):
        F.append([0, r0 + (i + 1) % n, r0 + i])
    for j in range(len(ring_id) - 1):
        a0, b0 = ring_id[j], ring_id[j + 1]
        for i in range(n):
            a, b = a0 + i, a0 + (i + 1) % n
            c, d = b0 + i, b0 + (i + 1) % n
            F += [[a, b, d], [a, d, c]]
    rl = ring_id[-1]
    for i in range(n):
        F.append([top, rl + i, rl + (i + 1) % n])
    return np.asarray(V, float), np.asarray(F, np.int64)


def cone_on_cyl(R=1.0, H=1.2, r_top=0.4, Hc=0.9, n=96, step=0.05):
    prof = [(0.0, 0.0)]
    prof += [(R * k / 12, 0.0) for k in range(1, 13)]                          # bottom disc rings
    kz = max(2, int(H / step))
    prof += [(R, H * k / kz) for k in range(1, kz + 1)]                          # cylinder wall
    L = math.hypot(R - r_top, Hc)
    kc = max(2, int(L / step))
    prof += [(R + (r_top - R) * k / kc, H + Hc * k / kc) for k in range(1, kc + 1)]   # cone
    prof += [(r_top * (1 - k / 6), H + Hc) for k in range(1, 6)]                # top disc rings
    prof += [(0.0, H + Hc)]
    V, F = revolve(np.asarray(prof), n)
    al = math.atan2(R - r_top, Hc)   # half angle of the cone (opening downward)
    gt = {"patches": [
        {"type": "plane", "n": [0, 0, -1], "d": 0.0}, {"type": "cylinder", "a": [0, 0, 1], "r": R,
                                                       "axis_point": [0, 0, 0]},
        {"type": "cone", "a": [0, 0, -1], "al": al, "apex": [0, 0, H + Hc * R / (R - r_top)]},
        {"type": "plane", "n": [0, 0, 1], "d": H + Hc}],
        "curves": {"circle": 3}}
    return V, F, gt


def plate_boss(W=2.0, T=0.3, r=0.4, h=0.5, n=64, rings=8, wall_rows=6, cap_rings=4):
    """Square plate [-W/2, W/2]^2 x [0, T] with a cylinder (radius r, height h) on top at the centre. n % 8 == 0."""
    assert n % 8 == 0
    th = 2 * math.pi * np.arange(n) / n
    dirs = np.c_[np.cos(th), np.sin(th)]
    Rs = (W / 2) / np.maximum(np.abs(dirs[:, 0]), np.abs(dirs[:, 1]))      # ray to the square boundary
    V, F = [], []

    def ring(radii, z):
        i0 = len(V)
        V.extend(np.c_[dirs * radii[:, None], np.full(n, z)])
        return i0

    def strip(i0, i1, flip=False):
        for i in range(n):
            a, b = i0 + i, i0 + (i + 1) % n
            c, d = i1 + i, i1 + (i + 1) % n
            F.extend([[a, d, b], [a, c, d]] if not flip else [[a, b, d], [a, d, c]])
    # top of plate: annulus from r to the square
    top_rings = [ring(r + (Rs - r) * j / rings, T) for j in range(rings + 1)]
    for j in range(rings):
        strip(top_rings[j], top_rings[j + 1], flip=True)
    # plate sides: from the square at z=T down to z=0
    side = [top_rings[-1]] + [ring(Rs, T * (1 - k / 3)) for k in range(1, 4)]
    for j in range(3):
        strip(side[j], side[j + 1], flip=True)
    # bottom: square down to the centre
    bot = [side[-1]] + [ring(Rs * (1 - k / rings), 0.0) for k in range(1, rings)]
    for j in range(rings - 1):
        strip(bot[j], bot[j + 1], flip=True)
    c0 = len(V)
    V.append(np.array([0.0, 0.0, 0.0]))
    last = bot[-1]
    for i in range(n):
        F.append([last + i, last + (i + 1) % n, c0])
    # boss wall from z=T up to T+h
    wall = [top_rings[0]] + [ring(np.full(n, r), T + h * k / wall_rows) for k in range(1, wall_rows + 1)]
    for j in range(wall_rows):
        strip(wall[j], wall[j + 1], flip=False)
    cap = [wall[-1]] + [ring(np.full(n, r * (1 - k / cap_rings)), T + h) for k in range(1, cap_rings)]
    for j in range(cap_rings - 1):
        strip(cap[j], cap[j + 1], flip=False)
    c1 = len(V)
    V.append(np.array([0.0, 0.0, T + h]))
    last = cap[-1]
    for i in range(n):
        F.append([last + (i + 1) % n, last + i, c1])
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    # make the winding outward (orientation check on the signed volume)
    vol = np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6
    if vol < 0:
        F = F[:, [0, 2, 1]]
    gt = {"patches": [
        {"type": "plane", "n": [0, 0, -1], "d": 0.0}, {"type": "plane", "n": [0, 0, 1], "d": T},
        {"type": "plane", "n": [1, 0, 0], "d": W / 2}, {"type": "plane", "n": [-1, 0, 0], "d": W / 2},
        {"type": "plane", "n": [0, 1, 0], "d": W / 2}, {"type": "plane", "n": [0, -1, 0], "d": W / 2},
        {"type": "cylinder", "a": [0, 0, 1], "r": r, "axis_point": [0, 0, 0]},
        {"type": "plane", "n": [0, 0, 1], "d": T + h}],
        "curves": {"circle": 2, "line": 12}}
    return V, F, gt


SHAPES = {"box_fillet": box_fillet, "plate_boss": plate_boss, "cone_on_cyl": cone_on_cyl, "l_arc": l_arc}
