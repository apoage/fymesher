"""Shared geometry for the synthetic benchmark generators (FYM-L3): mesh I/O, 2D profile segments (exact areas and
volumes of revolution), polygon-with-holes triangulation, surface nets, seeds.

numpy + scipy.ndimage only (scipy is pinned in requirements-dev.txt). Every function is deterministic for a given input.
Not imported by the product; `scripts/bench/gen/*.py` only.
"""
from __future__ import annotations

import hashlib
import json
import struct

import numpy as np

TAU = 2.0 * np.pi


# ---------------------------------------------------------------- seeds and canonical JSON

def seed_of(*parts) -> int:
    """A 63-bit seed from any printable parts (sha256; independent of PYTHONHASHSEED and of the platform)."""
    h = hashlib.sha256("\x1f".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:8], "little") >> 1


def rng_of(*parts) -> np.random.Generator:
    return np.random.default_rng(seed_of(*parts))


def jsonable(x):
    """numpy -> plain Python, floats kept exactly (repr round-trips)."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, float):
        return 0.0 if x == 0.0 else x  # no -0.0 in the files
    return x


def dumps(obj) -> str:
    return json.dumps(jsonable(obj), sort_keys=True, indent=1) + "\n"


def r6(x):
    """Round plan parameters to 6 decimals so the committed manifest is stable text."""
    if isinstance(x, (list, tuple, np.ndarray)):
        return [r6(v) for v in x]
    return float(round(float(x), 6))


# ---------------------------------------------------------------- mesh basics (V (n,3) float64, F (m,3) int64)

def signed_volume(V, F) -> float:
    return float(np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6.0)


def face_areas(V, F):
    return 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)


def vertex_normals(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], n)
    return vn / np.maximum(np.linalg.norm(vn, axis=1), 1e-300)[:, None]


def merge(meshes):
    Vs, Fs, off = [], [], 0
    for V, F in meshes:
        Vs.append(V)
        Fs.append(F + off)
        off += len(V)
    if not Vs:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    return np.concatenate(Vs), np.concatenate(Fs).astype(np.int64)


def edge_use_counts(F):
    """Undirected edges -> number of faces using each (closed 2-manifold: all 2)."""
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, cnt = np.unique(E, axis=0, return_counts=True)
    return cnt


def directed_edges_consistent(F) -> bool:
    """Every directed edge appears at most once (consistent orientation)."""
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    return len(np.unique(E, axis=0)) == len(E)


def subdivide(V, F, levels):
    """Midpoint subdivision (1 -> 4 per level). Geometry is unchanged exactly (new vertices lie on the old facets)."""
    for _ in range(levels):
        E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        Es = np.sort(E, axis=1)
        uniq, inv = np.unique(Es, axis=0, return_inverse=True)
        mid = 0.5 * (V[uniq[:, 0]] + V[uniq[:, 1]])
        m = len(F)
        a, b, c = F[:, 0], F[:, 1], F[:, 2]
        ab, bc, ca = (len(V) + inv[:m], len(V) + inv[m:2 * m], len(V) + inv[2 * m:])
        V = np.concatenate([V, mid])
        F = np.concatenate([np.stack([a, ab, ca], 1), np.stack([ab, b, bc], 1), np.stack([ca, bc, c], 1),
                            np.stack([ab, bc, ca], 1)])
    return V, F


# ---------------------------------------------------------------- mesh files

def glb_bytes(V, F) -> bytes:
    """Minimal glTF 2.0 binary: POSITION float32 + uint32 indices (the format of scripts/perf/double_shell_ico.py)."""
    V, F = np.ascontiguousarray(V, "<f4"), np.ascontiguousarray(F, "<u4")
    pb, ib = V.tobytes(), F.tobytes()
    binc = pb + ib
    js = {"asset": {"version": "2.0", "generator": "fymesher scripts/bench/gen"}, "scene": 0,
          "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
          "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
          "buffers": [{"byteLength": len(binc)}],
          "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(pb)},
                          {"buffer": 0, "byteOffset": len(pb), "byteLength": len(ib)}],
          "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(V), "type": "VEC3",
                         "min": [float(x) for x in V.min(0)], "max": [float(x) for x in V.max(0)]},
                        {"bufferView": 1, "componentType": 5125, "count": int(F.size), "type": "SCALAR"}]}
    j = json.dumps(js, separators=(",", ":")).encode()
    j += b" " * (-len(j) % 4)
    return (b"glTF" + struct.pack("<II", 2, 12 + 8 + len(j) + 8 + len(binc)) + struct.pack("<I", len(j)) + b"JSON" + j
            + struct.pack("<I", len(binc)) + b"BIN\0" + binc)


def obj_bytes(V, F) -> bytes:
    lines = [f"v {x:.9g} {y:.9g} {z:.9g}" for x, y, z in V.tolist()]
    lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in F.tolist()]
    return ("\n".join(lines) + "\n").encode()


def write_mesh(path, V, F) -> bytes:
    path = str(path)
    if path.lower().endswith(".glb"):
        data = glb_bytes(V, F)
    elif path.lower().endswith(".obj"):
        data = obj_bytes(V, F)
    else:
        raise ValueError(f"{path}: expected a .glb or .obj path")
    with open(path, "wb") as fh:
        fh.write(data)
    return data


def read_glb(path):
    """Reads back the GLB written by glb_bytes (one primitive, float32 positions, uint32 indices)."""
    b = open(path, "rb").read()
    jl = struct.unpack_from("<I", b, 12)[0]
    js = json.loads(b[20:20 + jl])
    bin_off = 20 + jl + 8
    acc = js["accessors"]
    bv = js["bufferViews"]
    nv, ni = acc[0]["count"], acc[1]["count"]
    V = np.frombuffer(b, "<f4", nv * 3, bin_off + bv[0]["byteOffset"]).reshape(-1, 3).astype(np.float64)
    F = np.frombuffer(b, "<u4", ni, bin_off + bv[1]["byteOffset"]).reshape(-1, 3).astype(np.int64)
    return V, F


def read_mesh(path):
    if str(path).lower().endswith(".glb"):
        return read_glb(path)
    V, F = [], []
    for line in open(path):
        if line.startswith("v "):
            V.append([float(t) for t in line.split()[1:4]])
        elif line.startswith("f "):
            F.append([int(t.split("/")[0]) - 1 for t in line.split()[1:4]])
    return np.array(V, float), np.array(F, np.int64)


# ---------------------------------------------------------------- 2D profile segments
# A loop is a list of segments, each {"type": "line", "a": [x, y], "b": [x, y]} or
# {"type": "arc", "c": [x, y], "r": r, "a0": rad, "a1": rad} (counter-clockwise when a1 > a0). Consecutive segments
# join (end of one = start of the next, to 1e-9); the last joins the first.

def line(a, b):
    return {"type": "line", "a": [float(a[0]), float(a[1])], "b": [float(b[0]), float(b[1])]}


def arc(c, r, a0, a1):
    return {"type": "arc", "c": [float(c[0]), float(c[1])], "r": float(r), "a0": float(a0), "a1": float(a1)}


def seg_start(s):
    if s["type"] == "line":
        return np.array(s["a"])
    return np.array(s["c"]) + s["r"] * np.array([np.cos(s["a0"]), np.sin(s["a0"])])


def seg_end(s):
    if s["type"] == "line":
        return np.array(s["b"])
    return np.array(s["c"]) + s["r"] * np.array([np.cos(s["a1"]), np.sin(s["a1"])])


def seg_tangent(s, at_end):
    if s["type"] == "line":
        d = np.array(s["b"]) - np.array(s["a"])
        return d / np.linalg.norm(d)
    t = s["a1"] if at_end else s["a0"]
    sg = 1.0 if s["a1"] > s["a0"] else -1.0
    return sg * np.array([-np.sin(t), np.cos(t)])


def poly_loop(pts):
    """Closed polygon (k,2) -> loop of line segments."""
    pts = np.asarray(pts, float)
    return [line(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]


def circle_loop(c, r):
    return [arc(c, r, 0.0, TAU)]


def arc_steps(s, seg_per_turn):
    return max(2, int(np.ceil(abs(s["a1"] - s["a0"]) / TAU * seg_per_turn)))


def sample_loop(loop, seg_per_turn=64):
    """-> P (k,2) points (each segment without its end point), crease (k,) bool (tangent break > 0.05 deg at a
    segment start), seg (k,) owning segment index."""
    P, crease, seg = [], [], []
    for i, s in enumerate(loop):
        prev = loop[i - 1]
        t0, t1 = seg_tangent(prev, True), seg_tangent(s, False)
        cr = float(np.dot(t0, t1)) < np.cos(np.radians(0.05))
        if s["type"] == "line":
            pts = [np.array(s["a"])]
        else:
            n = arc_steps(s, seg_per_turn)
            t = s["a0"] + (s["a1"] - s["a0"]) * np.arange(n) / n
            pts = list(np.array(s["c"]) + s["r"] * np.stack([np.cos(t), np.sin(t)], 1))
        for j, p in enumerate(pts):
            P.append(p)
            crease.append(cr if j == 0 else False)
            seg.append(i)
    return np.array(P), np.array(crease), np.array(seg)


def loop_area(loop) -> float:
    """Exact signed area (counter-clockwise positive), arcs included (Green: (x dy - y dx) / 2)."""
    A = 0.0
    for s in loop:
        if s["type"] == "line":
            (x0, y0), (x1, y1) = s["a"], s["b"]
            A += 0.5 * (x0 * y1 - x1 * y0)
        else:
            (cx, cy), r, a0, a1 = s["c"], s["r"], s["a0"], s["a1"]
            A += 0.5 * (r * (cx * (np.sin(a1) - np.sin(a0)) - cy * (np.cos(a1) - np.cos(a0))) + r * r * (a1 - a0))
    return float(A)


def loop_revolve_volume(loop) -> float:
    """Exact volume of revolution about the y (=z) axis of a loop in the (r, z) half-plane: pi * oint r^2 dz
    (counter-clockwise positive)."""
    I = 0.0
    for s in loop:
        if s["type"] == "line":
            (r0, z0), (r1, z1) = s["a"], s["b"]
            I += (z1 - z0) * (r0 * r0 + r0 * r1 + r1 * r1) / 3.0
        else:
            (cr, _), rho, a0, a1 = s["c"], s["r"], s["a0"], s["a1"]

            def F(t):
                st, ct = np.sin(t), np.cos(t)
                return rho * (cr * cr * st + cr * rho * (t + st * ct) + rho * rho * (st - st ** 3 / 3.0))
            I += F(a1) - F(a0)
    return float(np.pi * I)


def poly_signed_area(P) -> float:
    x, y = P[:, 0], P[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


# ---------------------------------------------------------------- 2D polygon SDF (edges, even-odd sign)

def poly_sdf2(px, py, loops, skip=None):
    """Signed distance (negative inside, even-odd over all loops) to polygon loops [(k,2), ...]. `skip`: optional
    list of (k,) bool masks per loop; edge i (from vertex i to i+1) is excluded from the DISTANCE (not from the sign),
    used for the axis edges of a profile of revolution."""
    d = np.full(px.shape, np.inf)
    inside = np.zeros(px.shape, bool)
    for li, P in enumerate(loops):
        Q = np.roll(P, -1, axis=0)
        for i in range(len(P)):
            ax, ay = P[i]
            bx, by = Q[i]
            ex, ey = bx - ax, by - ay
            wx, wy = px - ax, py - ay
            if skip is None or not skip[li][i]:
                t = np.clip((wx * ex + wy * ey) / (ex * ex + ey * ey), 0.0, 1.0)
                d = np.minimum(d, (wx - ex * t) ** 2 + (wy - ey * t) ** 2)
            c1 = py >= ay
            c2 = py < by
            c3 = ex * wy > ey * wx
            inside ^= (c1 & c2 & c3) | (~c1 & ~c2 & ~c3)
    return np.where(inside, -1.0, 1.0) * np.sqrt(d)


# ---------------------------------------------------------------- triangulation of a polygon with holes

def _cross2(o, a, b):
    return (a[..., 0] - o[..., 0]) * (b[..., 1] - o[..., 1]) - (a[..., 1] - o[..., 1]) * (b[..., 0] - o[..., 0])


def _bridge(P, ring, hole):
    """Merge hole (index list, clockwise) into ring (index list, counter-clockwise) (Eberly's bridge)."""
    hp = P[hole]
    k = int(np.argmax(hp[:, 0] + 1e-12 * hp[:, 1]))
    M = P[hole[k]]
    best, bi, bpt = np.inf, -1, None
    n = len(ring)
    for i in range(n):
        a, b = P[ring[i]], P[ring[(i + 1) % n]]
        # only upward edges (interior on their left, facing M): picks the right copy of a duplicated bridge vertex
        if not (a[1] <= M[1] <= b[1]) or a[1] == b[1]:
            continue
        t = (M[1] - a[1]) / (b[1] - a[1])
        if not (0.0 <= t <= 1.0):
            continue
        x = a[0] + t * (b[0] - a[0])
        if x >= M[0] and x - M[0] < best:
            best, bi, bpt = x - M[0], i, np.array([x, M[1]])
    if bi < 0:
        raise ValueError("hole bridge: no visible edge (hole outside the outer loop?)")
    ia, ib = ring[bi], ring[(bi + 1) % n]
    scale = 1e-12 * max(1.0, float(np.abs(P).max()))
    if np.linalg.norm(P[ia] - bpt) <= scale or np.linalg.norm(P[ib] - bpt) <= scale:
        # the ray hits a vertex exactly (holes on a grid): bridge to that vertex, it is visible by construction
        cand = bi if np.linalg.norm(P[ia] - bpt) <= scale else (bi + 1) % n
        hole_rot = hole[k:] + hole[:k]
        return ring[:cand + 1] + hole_rot + [hole_rot[0], ring[cand]] + ring[cand + 1:]
    cand = bi if P[ia][0] > P[ib][0] else (bi + 1) % n
    # reflex ring vertices inside triangle (M, I, P_cand) block the bridge: take the one with the smallest angle
    Pc = P[ring[cand]]
    tri = np.array([M, bpt, Pc])
    R = P[ring]
    area = _cross2(tri[0], tri[1], tri[2])
    if abs(area) > 1e-18:
        s = np.sign(area)
        inside = ((s * _cross2(tri[0][None], tri[1][None], R) > 0) & (s * _cross2(tri[1][None], tri[2][None], R) > 0)
                  & (s * _cross2(tri[2][None], tri[0][None], R) > 0))
        prev = np.roll(R, 1, axis=0)
        nxt = np.roll(R, -1, axis=0)
        reflex = _cross2(prev, R, nxt) <= 0
        idx = np.nonzero(inside & reflex)[0]
        if len(idx):
            d = R[idx] - M
            ang = np.abs(np.arctan2(d[:, 1], d[:, 0]))
            cand = int(idx[np.lexsort((np.hypot(d[:, 0], d[:, 1]), ang))[0]])
    hole_rot = hole[k:] + hole[:k]
    return ring[:cand + 1] + hole_rot + [hole_rot[0], ring[cand]] + ring[cand + 1:]


def triangulate(outer, holes=()):
    """Ear clipping of a simple polygon with holes. outer (k,2), holes [(m,2)], any orientation. Returns
    (P (n,2) = outer then holes stacked, T (t,3) indices into P), triangles counter-clockwise."""
    outer = np.asarray(outer, float)
    if poly_signed_area(outer) < 0:
        raise ValueError("triangulate: outer loop must be counter-clockwise")
    P = [outer]
    ring = list(range(len(outer)))
    off = len(outer)
    hl = []
    for H in holes:
        H = np.asarray(H, float)
        if poly_signed_area(H) > 0:
            raise ValueError("triangulate: hole loops must be clockwise")
        hl.append(list(range(off, off + len(H))))
        P.append(H)
        off += len(H)
    P = np.concatenate(P)
    for h in sorted(hl, key=lambda h: -P[h][:, 0].max()):
        ring = _bridge(P, ring, h)
    T = []
    idx = list(ring)
    guard = 0
    while len(idx) > 3:
        n = len(idx)
        A = P[idx]
        prev = np.roll(A, 1, axis=0)
        nxt = np.roll(A, -1, axis=0)
        cr = _cross2(prev, A, nxt)
        found = False
        order = np.nonzero(cr > 1e-14)[0]
        reflex_mask = cr <= 1e-14
        ids = np.array(idx)
        for i in order:
            a, b, c = prev[i], A[i], nxt[i]
            ia, ib, ic = idx[i - 1], idx[i], idx[(i + 1) % n]
            cand = reflex_mask.copy()
            cand[[i - 1, i, (i + 1) % n]] = False
            cand &= (ids != ia) & (ids != ib) & (ids != ic)
            Q = A[cand]
            if len(Q):
                inside = ((_cross2(a[None], b[None], Q) >= -1e-14) & (_cross2(b[None], c[None], Q) >= -1e-14)
                          & (_cross2(c[None], a[None], Q) >= -1e-14))
                if inside.any():
                    continue
            T.append((ia, ib, ic))
            del idx[i]
            found = True
            break
        if not found:  # numerically stuck (collinear run): clip the most convex vertex
            i = int(np.argmax(cr))
            T.append((idx[i - 1], idx[i], idx[(i + 1) % n]))
            del idx[i]
        guard += 1
        if guard > 100000:
            raise RuntimeError("triangulate: no progress")
    T.append(tuple(idx))
    T = np.array(T, np.int64)
    a = _cross2(P[T[:, 0]], P[T[:, 1]], P[T[:, 2]])
    T = T[a > 1e-15]  # drop the zero-area slivers of the hole bridges
    return P, T


# ---------------------------------------------------------------- surface nets (from the S1 spike's common.py)

_CORNERS = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1)]
_CEDGES = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]


def surface_nets(f, staircase=0.0):
    """Naive surface nets on a scalar grid f (<0 inside), in GRID index coordinates. Returns (V, F) oriented outward
    (V in index units). staircase in [0, 1): pull each vertex toward its cell centre (quantisation residue)."""
    n0, n1, n2 = f.shape

    def sub(a, di, dj, dk):
        return a[di:n0 - 1 + di, dj:n1 - 1 + dj, dk:n2 - 1 + dk]
    ins = f < 0
    code = np.zeros((n0 - 1, n1 - 1, n2 - 1), np.uint8)
    for b, (di, dj, dk) in enumerate(_CORNERS):
        code |= sub(ins, di, dj, dk).astype(np.uint8) << b
    active = (code != 0) & (code != 255)
    del code
    ii, jj, kk = np.nonzero(active)
    cid = np.full(active.shape, -1, np.int32 if len(ii) < 2 ** 31 - 1 else np.int64)
    cid[ii, jj, kk] = np.arange(len(ii))
    del active
    acc = np.zeros((len(ii), 3))
    cnt = np.zeros(len(ii))
    base = np.stack([ii, jj, kk], 1).astype(float)
    for a, b in _CEDGES:
        ca, cb = np.array(_CORNERS[a]), np.array(_CORNERS[b])
        fa = f[ii + ca[0], jj + ca[1], kk + ca[2]].astype(np.float64)
        fb = f[ii + cb[0], jj + cb[1], kk + cb[2]].astype(np.float64)
        cr = (fa < 0) != (fb < 0)
        t = np.where(cr, fa / np.where(cr, fa - fb, 1.0), 0.0)
        p = base + ca + t[:, None] * (cb - ca)
        acc += p * cr[:, None]
        cnt += cr
    V = acc / cnt[:, None]
    if staircase > 0:
        V = (1.0 - staircase) * V + staircase * (base + 0.5)
    quads = []
    for ax in range(3):
        o1, o2 = (ax + 1) % 3, (ax + 2) % 3
        sl = [slice(None)] * 3
        sl[ax] = slice(0, -1)
        s0 = ins[tuple(sl)]
        sl[ax] = slice(1, None)
        s1 = ins[tuple(sl)]
        g = np.stack(np.nonzero(s0 != s1), 1)
        keep = (g[:, o1] >= 1) & (g[:, o1] <= f.shape[o1] - 2) & (g[:, o2] >= 1) & (g[:, o2] <= f.shape[o2] - 2)
        g = g[keep]
        start_inside = s0[tuple(g.T)]
        cells = []
        for d1, d2 in [(-1, -1), (0, -1), (0, 0), (-1, 0)]:
            c = g.copy()
            c[:, o1] += d1
            c[:, o2] += d2
            cells.append(cid[c[:, 0], c[:, 1], c[:, 2]])
        q = np.stack(cells, 1)
        q[~start_inside] = q[~start_inside][:, ::-1]
        quads.append(q[(q >= 0).all(1)].astype(np.int64))
    Q = np.concatenate(quads)
    d02 = np.linalg.norm(V[Q[:, 0]] - V[Q[:, 2]], axis=1)
    d13 = np.linalg.norm(V[Q[:, 1]] - V[Q[:, 3]], axis=1)
    a = d02 <= d13
    F = np.concatenate([Q[a][:, [0, 1, 2]], Q[a][:, [0, 2, 3]], Q[~a][:, [0, 1, 3]], Q[~a][:, [1, 2, 3]]])
    used = np.unique(F)
    remap = np.full(len(V), -1, np.int64)
    remap[used] = np.arange(len(used))
    return V[used], remap[F]


def rotation_about(axis, angle):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def random_rotation(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def kabsch(A, B):
    """Best rotation R and translation t with B ~ A @ R.T + t; returns (R, t, rms)."""
    ca, cb = A.mean(0), B.mean(0)
    H = (A - ca).T @ (B - cb)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T
    t = cb - ca @ R.T
    rms = float(np.sqrt(((A @ R.T + t - B) ** 2).sum(1).mean()))
    return R, t, rms


def rotation_angle_deg(R) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def _edge_pairs(V, F, faces, a, b, inside=False):
    """Pair the faces around a non-manifold edge (a, b) into locally manifold sheets: sorted by angle about the edge,
    a face using the edge as a->b (its normal turns toward increasing angle) is paired with the next face, which uses
    it as b->a, so every pair bounds one OUTSIDE wedge (the touching solids stay joined through the edge); inside=True
    pairs across the INSIDE wedges (the touching solids separate). None when the faces do not alternate (odd count,
    inconsistent orientation)."""
    e = V[b] - V[a]
    e = e / max(np.linalg.norm(e), 1e-300)
    x = None
    ang, fwd = [], []
    for f in faces:
        tri = list(F[f])
        c = [w for w in tri if w != a and w != b][0]
        d = V[c] - V[a]
        d = d - np.dot(d, e) * e
        if x is None:
            x = d / max(np.linalg.norm(d), 1e-300)
            y = np.cross(e, x)
        ang.append(np.arctan2(np.dot(d, y), np.dot(d, x)))
        i = tri.index(a)
        fwd.append(tri[(i + 1) % 3] == b)
    order = np.argsort(ang)
    n = len(faces)
    if n % 2:
        return None
    for start in (0, 1):
        pairs = []
        for k in range(start, start + n, 2):
            i, j = order[k % n], order[(k + 1) % n]
            if not (fwd[i] != inside and fwd[j] == inside):
                break
            pairs.append((faces[i], faces[j]))
        else:
            return pairs
    return None


def split_nonmanifold(V, F, eps, rounds=4):
    """Repeat `_split_once` until no edge has more than 2 faces (at most `rounds`; the pairing alternates between the
    outside and the inside wedges, so an edge whose end points stayed one fan under one pairing gets the other).
    -> (V, F, vertices split)."""
    total = 0
    for r in range(rounds):
        V, F, n = _split_once(V, F, eps, inside=bool(r % 2))
        total += n
        if (edge_use_counts(F) > 2).sum() == 0:
            break
    return V, F, total


def _split_once(V, F, eps, inside=False):
    """Make every edge of a surface-nets mesh 2-manifold (FYM-L3s, review REV-FYM-L3r S3 knob 1): naive surface nets
    puts one vertex per cell, so two sheets that touch diagonally in a cell share it and their faces meet on edges
    with 4 faces. The faces around each such edge are paired into locally manifold sheets (`_edge_pairs`, the same
    pairing seen from both end points); every vertex on such an edge is split into one copy per fan (its incident
    faces linked through 2-face edges and through paired faces), each copy moved eps toward its fan's centroid so an
    exact-position weld keeps them apart. No boundary edge is created. Returns (V, F, number of vertices split)."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64).copy()
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    u, inv, cnt = np.unique(E, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    bad = np.nonzero(cnt > 2)[0]
    if len(bad) == 0:
        return V, F, 0
    fid = np.tile(np.arange(len(F)), 3)
    order = np.argsort(inv, kind="stable")
    starts = np.searchsorted(inv[order], bad, "left")
    ends = np.searchsorted(inv[order], bad, "right")
    partner = {}  # (face, edge key) -> paired face
    for k, s0, s1 in zip(bad, starts, ends):
        faces = [int(f) for f in fid[order[s0:s1]]]
        a, b = int(u[k, 0]), int(u[k, 1])
        pairs = _edge_pairs(V, F, faces, a, b, inside)
        if pairs is None:
            continue
        for f, g in pairs:
            partner[(f, a, b)] = g
            partner[(g, a, b)] = f
    verts = np.unique(u[bad])
    vorder = np.argsort(F.reshape(-1), kind="stable")
    fv = F.reshape(-1)[vorder]
    lo_i = np.searchsorted(fv, verts, "left")
    hi_i = np.searchsorted(fv, verts, "right")
    F0 = F.copy()
    newV = []
    nsplit = 0
    for v, s0, s1 in zip(verts, lo_i, hi_i):
        faces = [int(f) for f in np.unique(vorder[s0:s1] // 3)]
        idx = {f: i for i, f in enumerate(faces)}
        par = list(range(len(faces)))

        def find(x):
            while par[x] != x:
                par[x] = par[par[x]]
                x = par[x]
            return x

        def union(x, y):
            rx, ry = find(x), find(y)
            if rx != ry:
                par[ry] = rx
        by_w = {}
        for f in faces:
            for w in F0[f]:
                if w != v:
                    by_w.setdefault(int(w), []).append(f)
        for w, fl in by_w.items():
            if len(fl) == 2:
                union(idx[fl[0]], idx[fl[1]])
            elif len(fl) > 2:
                key = (min(int(v), w), max(int(v), w))
                for f in fl:
                    g = partner.get((f,) + key)
                    if g is None:  # unpaired: keep these faces together (the edge stays as it was)
                        union(idx[fl[0]], idx[f])
                    else:
                        union(idx[f], idx[g])
        groups = {}
        for f in faces:
            groups.setdefault(find(idx[f]), []).append(f)
        if len(groups) < 2:
            continue
        nsplit += 1
        for gi, fs in enumerate(sorted(groups.values())):
            if gi == 0:
                continue
            c = V[F0[fs]].reshape(-1, 3).mean(0)
            d = c - V[v]
            d = d / max(np.linalg.norm(d), 1e-300)
            j = len(V) + len(newV)
            newV.append(V[v] + eps * d)
            for f in fs:
                F[f][F0[f] == v] = j
    if newV:
        V = np.vstack([V, np.array(newV)])
    return V, F, nsplit


def polyhedron(center, r, rng, inward=False):
    """A tiny closed octahedron (8 faces), randomly rotated: a remesh crumb (outward) or an inverted bubble (inward)."""
    X = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
    F = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]], np.int64)
    R = random_rotation(rng)
    V = np.asarray(center, float) + r * (X * rng.uniform(0.6, 1.0, 3)) @ R.T
    return V, (F[:, ::-1] if inward else F)
