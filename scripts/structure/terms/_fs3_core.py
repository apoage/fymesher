"""FYM-FS3 shared core for the term library: the REGION, the COMMON LOSS, the LEVEL LADDER and a ring-stack mesher.

Term contract (as given to lanes FS1 and FS3; FS1 owns `scripts/structure/terms/__init__.py`, this file only serves the
FS3 family modules so they merge without touching FS1's files):

    propose(region) -> [candidate, ...]          cheap guesses (dicts with a "kind" key)
    fit(candidate, region) -> (params, loss)     params: a JSON-able dict; loss: the dict of `common_loss`
    emit(params, level) -> (mesh, guides)        mesh = (V, F) or None (guide-only terms); guides = guide JSON or None
    describe(params) -> str                      readable math

REGION: a dict with the input surface `V`, `F`, area samples `P`, `N` (unit normals), `diag` (bounding-box diagonal),
`lo`, `hi` (bounds). Make one with `make_region(V, F)`.

COMMON LOSS (`common_loss(region, V, F)`), every term family is scored by the same numbers:
    d_in   mean distance region samples -> candidate surface      (does the candidate cover the input?)
    d_out  mean distance candidate samples -> region surface      (does the candidate invent surface?)
    sil    min silhouette IoU over 7 orthographic views (3 axes + 4 cube diagonals), masks from dense samples
    ndev   mean angle (deg) between region reference normals (PCA of the samples within 1 % diag: the input's own
           noise is not a candidate's error) and the normal of the nearest candidate triangle
    loss = (d_in + d_out) / (2 diag) + 0.05 (1 - sil) + 0.0005 ndev
The two-sided distance is over the whole surface (not visibility-weighted); the visibility-weighted `mean_vis` of
`fymesher bench-score` is measured separately in the benchmark runner.

LEVELS: level 0 is full detail; level l has resolution res_l = LEVEL_RES[l] * diag (the largest geometric deviation an
emitted level may leave from the found function). Each family maps res_l to its topology (bevel segments, ring
stations, sides, recursion depth, surviving curves).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

LEVEL_RES = (0.0005, 0.002, 0.006, 0.02, 0.06)
N_LEVELS = len(LEVEL_RES)


def level_res(level: int, diag: float) -> float:
    return LEVEL_RES[int(np.clip(level, 0, N_LEVELS - 1))] * diag


# ------------------------------------------------------------------ mesh basics

def face_normals(V, F, unit=True):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    if unit:
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        n = n / np.where(ln > 0, ln, 1.0)
    return n


def face_areas(V, F):
    return 0.5 * np.linalg.norm(face_normals(V, F, unit=False), axis=1)


def sample_surface(V, F, n, seed=0):
    """Area-uniform samples + their face normals (deterministic)."""
    rng = np.random.default_rng(seed)
    a = face_areas(V, F)
    keep = a > 0
    Fi = np.nonzero(keep)[0]
    p = a[keep] / a[keep].sum()
    fi = Fi[rng.choice(len(Fi), size=n, p=p)]
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    w0, w1, w2 = 1 - s, s * (1 - r2), s * r2
    P = w0[:, None] * V[F[fi, 0]] + w1[:, None] * V[F[fi, 1]] + w2[:, None] * V[F[fi, 2]]
    return P, face_normals(V, F)[fi], fi


def merge_vertices(V, F, eps=1e-9):
    """Weld coincident vertices, drop degenerate and duplicate faces."""
    key = np.round(V / max(eps, 1e-15)).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    V2 = V[first]
    F2 = inv[F]
    ok = (F2[:, 0] != F2[:, 1]) & (F2[:, 1] != F2[:, 2]) & (F2[:, 0] != F2[:, 2])
    F2 = F2[ok]
    if len(F2):
        srt = np.sort(F2, axis=1)
        _, u = np.unique(srt, axis=0, return_index=True)
        F2 = F2[np.sort(u)]
    used = np.unique(F2)
    remap = -np.ones(len(V2), np.int64)
    remap[used] = np.arange(len(used))
    return V2[used], remap[F2]


def signed_volume(V, F):
    return float(np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6.0)


def orient_outward(V, F):
    return F[:, ::-1].copy() if signed_volume(V, F) < 0 else F


def concat(meshes):
    Vs, Fs, off = [], [], 0
    for V, F in meshes:
        Vs.append(V)
        Fs.append(F + off)
        off += len(V)
    if not Vs:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    return np.concatenate(Vs), np.concatenate(Fs)


def ring_stack(rings, cap_start=True, cap_end=True, closed_rings=True):
    """Quads between consecutive rings (each ring an (m, 3) array, same m, same winding); planar convex caps fanned
    from the ring's first vertex. Coincident vertices are welded afterwards, so a ring collapsed to fewer distinct
    points (a sharp corner) gives triangles, not slivers. Returns (V, F) oriented outward."""
    R = np.asarray(rings, float)
    nr, m = R.shape[0], R.shape[1]
    V = R.reshape(-1, 3)
    idx = np.arange(nr * m).reshape(nr, m)
    F = []
    mm = m if closed_rings else m - 1
    for i in range(nr - 1):
        a, b = idx[i], idx[i + 1]
        for j in range(mm):
            j1 = (j + 1) % m
            F.append([a[j], a[j1], b[j1]])
            F.append([a[j], b[j1], b[j]])
    for k, on in ((0, cap_start), (nr - 1, cap_end)):
        if on:
            r = idx[k]
            for j in range(1, m - 1):
                F.append([r[0], r[j + 1], r[j]] if k == 0 else [r[0], r[j], r[j + 1]])
    F = np.asarray(F, np.int64)
    scale = max(np.ptp(V, axis=0).max(), 1e-12)
    V2, F2 = merge_vertices(V, F, eps=1e-9 * scale)
    return V2, orient_outward(V2, F2)


# ------------------------------------------------------------------ distances

def _pt_tri_dist(Q, A, B, C):
    """Exact point-triangle distance, vectorised over matched rows (Ericson, Real-Time Collision Detection 5.1.5)."""
    ab, ac, ap = B - A, C - A, Q - A
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    bp = Q - B
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    cp = Q - C
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    den = va + vb + vc
    den = np.where(np.abs(den) < 1e-300, 1e-300, den)
    v = vb / den
    w = vc / den
    X = A + ab * v[..., None] + ac * w[..., None]
    # vertex / edge regions
    def edge(P0, P1):
        e = P1 - P0
        t = np.clip(((Q - P0) * e).sum(-1) / np.maximum((e * e).sum(-1), 1e-300), 0, 1)
        return P0 + e * t[..., None]
    m_a = (d1 <= 0) & (d2 <= 0)
    m_b = (d3 >= 0) & (d4 <= d3)
    m_c = (d6 >= 0) & (d5 <= d6)
    m_ab = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    m_ac = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    m_bc = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    X = np.where(m_bc[..., None], edge(B, C), X)
    X = np.where(m_ac[..., None], edge(A, C), X)
    X = np.where(m_ab[..., None], edge(A, B), X)
    X = np.where(m_c[..., None], C, X)
    X = np.where(m_b[..., None], B, X)
    X = np.where(m_a[..., None], A, X)
    return np.linalg.norm(Q - X, axis=-1)


def point_mesh_distance(Q, V, F, k=24, return_face=False):
    """Distance from points Q to the triangle mesh (V, F). Small meshes: exact brute force. Large meshes: exact
    distance to the k triangles whose centroid-and-radius bound is smallest (exact unless a triangle much larger than
    its neighbours is the closest; the bound keeps that rare)."""
    Q = np.asarray(Q, float)
    nf = len(F)
    if nf == 0 or len(Q) == 0:
        out = np.full(len(Q), np.inf)
        return (out, np.zeros(len(Q), np.int64)) if return_face else out
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    if nf <= 600:
        out = np.empty(len(Q))
        fid = np.empty(len(Q), np.int64)
        step = max(1, 400000 // nf)
        for s in range(0, len(Q), step):
            q = Q[s:s + step, None, :]
            d = _pt_tri_dist(q, A[None], B[None], C[None])
            fid[s:s + step] = d.argmin(1)
            out[s:s + step] = d.min(1)
        return (out, fid) if return_face else out
    cen = (A + B + C) / 3
    rad = np.maximum(np.linalg.norm(A - cen, axis=1), np.maximum(np.linalg.norm(B - cen, axis=1), np.linalg.norm(C - cen, axis=1)))
    tree = cKDTree(cen)
    kk = min(k, nf)
    rmax = rad.max()
    out = np.empty(len(Q))
    fid = np.empty(len(Q), np.int64)
    step = 20000
    for s in range(0, len(Q), step):
        q = Q[s:s + step]
        dc, ic = tree.query(q, kk)
        # also the triangles with big radius near the query (bound dc - rad)
        d = _pt_tri_dist(q[:, None, :], A[ic], B[ic], C[ic])
        j = d.argmin(1)
        out[s:s + step] = d[np.arange(len(q)), j]
        fid[s:s + step] = ic[np.arange(len(q)), j]
        if rmax > 4 * np.median(rad):
            big = np.nonzero(rad > 2 * np.median(rad))[0]
            if len(big) and len(big) < 4000:
                for b0 in range(0, len(big), 256):
                    bb = big[b0:b0 + 256]
                    db = _pt_tri_dist(q[:, None, :], A[bb][None], B[bb][None], C[bb][None])
                    jb = db.argmin(1)
                    better = db[np.arange(len(q)), jb] < out[s:s + step]
                    out[s:s + step][better] = db[np.arange(len(q)), jb][better]
                    fid[s:s + step][better] = bb[jb][better]
    return (out, fid) if return_face else out


# ------------------------------------------------------------------ silhouettes

def view_dirs():
    d = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [1, -1, 1], [-1, 1, 1], [1, 1, -1]]
    d = np.asarray(d, float)
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def _view_basis(d):
    a = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(d, a)
    u /= np.linalg.norm(u)
    return u, np.cross(d, u)


def masks_from_samples(P, center, half, res=160, dirs=None):
    dirs = view_dirs() if dirs is None else dirs
    out = []
    for d in dirs:
        u, v = _view_basis(d)
        x = ((P - center) @ u / half * 0.5 + 0.5) * res
        y = ((P - center) @ v / half * 0.5 + 0.5) * res
        ok = (x >= 0) & (x < res) & (y >= 0) & (y < res)
        m = np.zeros((res, res), bool)
        m[y[ok].astype(int), x[ok].astype(int)] = True
        m = ndimage.binary_closing(m, iterations=2, border_value=0)
        m = ndimage.binary_fill_holes(m)
        out.append(m)
    return out


def silhouette_iou(PA, PB, center, half, res=160):
    ma = masks_from_samples(PA, center, half, res)
    mb = masks_from_samples(PB, center, half, res)
    ious = [((a & b).sum() / max(1, (a | b).sum())) for a, b in zip(ma, mb)]
    return float(min(ious)), [float(x) for x in ious]


# ------------------------------------------------------------------ region + loss

def make_region(V, F, n=40000, seed=0, sil_samples=None):
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    P, N, _ = sample_surface(V, F, n, seed)
    lo, hi = V.min(0), V.max(0)
    diag = float(np.linalg.norm(hi - lo))
    reg = {"V": V, "F": F, "P": P, "N": N, "lo": lo, "hi": hi, "diag": diag, "center": (lo + hi) / 2,
           "area": float(face_areas(V, F).sum())}
    reg["Nref"] = smooth_normals(P, N, 0.01 * diag)
    reg["sil_half"] = 0.62 * diag
    ns = sil_samples or _sil_sample_count(reg["area"], reg["sil_half"])
    reg["Ps"] = sample_surface(V, F, ns, seed + 1)[0]
    return reg


def smooth_normals(P, N, radius, k=24):
    """Reference normals for the loss: PCA of the k nearest samples within `radius` (the input's own noise must not
    count as normal deviation of a candidate); oriented like the raw normals."""
    tree = cKDTree(P)
    d, j = tree.query(P, k)
    out = N.copy()
    step = 20000
    for a in range(0, len(P), step):
        jj, dd = j[a:a + step], d[a:a + step]
        X = P[jj]
        w = (dd <= radius).astype(float)
        w[:, :4] = 1.0
        c = (X * w[..., None]).sum(1) / w.sum(1)[:, None]
        Y = (X - c[:, None]) * np.sqrt(w)[..., None]
        C = np.einsum("nki,nkj->nij", Y, Y)
        _, U = np.linalg.eigh(C)
        n = U[:, :, 0]
        n *= np.sign((n * N[a:a + step]).sum(1))[:, None]
        out[a:a + step] = n
    return out


def _sil_sample_count(area, half, res=160):
    px = (2 * half / res) ** 2
    return int(np.clip(6 * area / px, 20000, 400000))


def common_loss(region, V, F, n=None, with_sil=True):
    """The shared loss of every term family (see module doc)."""
    if len(F) == 0 or len(region["F"]) == 0:
        return {"d_in": float("inf"), "d_out": float("inf"), "d_in_p95": float("inf"), "d_out_p95": float("inf"),
                "ndev": 180.0, "area_ratio": 0.0, "sil": 0.0, "loss": float("inf")}
    diag = region["diag"]
    P, N = region["P"], region.get("Nref", region["N"])
    if n is not None and n < len(P):
        P, N = P[:n], N[:n]
    d_in, fid = point_mesh_distance(P, V, F, return_face=True)
    Fn = face_normals(V, F)
    cosang = np.abs((Fn[fid] * N).sum(1)).clip(0, 1)
    ndev = float(np.degrees(np.arccos(cosang)).mean())
    area = float(face_areas(V, F).sum())
    Pc = sample_surface(V, F, min(len(P), 20000), 7)[0]
    d_out = point_mesh_distance(Pc, region["V"], region["F"])
    out = {"d_in": float(d_in.mean()) / diag, "d_out": float(d_out.mean()) / diag,
           "d_in_p95": float(np.percentile(d_in, 95)) / diag, "d_out_p95": float(np.percentile(d_out, 95)) / diag,
           "ndev": ndev, "area_ratio": area / max(region["area"], 1e-300)}
    if with_sil:
        Ps = sample_surface(V, F, _sil_sample_count(area, region["sil_half"]), 3)[0]
        out["sil"], out["sil_views"] = silhouette_iou(region["Ps"], Ps, region["center"], region["sil_half"])
    else:
        out["sil"] = 1.0
    out["loss"] = 0.5 * (out["d_in"] + out["d_out"]) + 0.05 * (1 - out["sil"]) + 0.0005 * ndev
    return out


# ------------------------------------------------------------------ frames

def rotvec_to_matrix(r):
    r = np.asarray(r, float)
    th = np.linalg.norm(r)
    if th < 1e-12:
        return np.eye(3)
    k = r / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def matrix_to_rotvec(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    th = np.arccos(c)
    if th < 1e-9:
        return np.zeros(3)
    if np.pi - th < 1e-6:
        w, U = np.linalg.eigh((R + np.eye(3)) / 2)
        k = U[:, np.argmax(w)]
        return k * th
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    return v * th


def pca_frame(P, w=None):
    c = np.average(P, axis=0, weights=w)
    X = P - c
    C = (X * (w[:, None] if w is not None else 1)).T @ X
    ev, U = np.linalg.eigh(C)
    U = U[:, ::-1]
    if np.linalg.det(U) < 0:
        U[:, 2] *= -1
    return c, U


# ------------------------------------------------------------------ IO + PNG (no PIL in the repo venv)

def save_obj(path, V, F):
    with open(path, "w") as f:
        f.write("".join(f"v {x:.7g} {y:.7g} {z:.7g}\n" for x, y, z in V))
        f.write("".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in F))


def load_mesh(path):
    path = str(path)
    if path.lower().endswith(".obj"):
        return _read_obj(path)
    import trimesh
    from trimesh.resolvers import FilePathResolver
    try:
        res = FilePathResolver(path, allow_anywhere=True)  # glTF buffers in a sibling folder
    except TypeError:  # older trimesh
        res = FilePathResolver(path)
    m = trimesh.load(path, force="mesh", process=False, skip_materials=True, resolver=res)
    return np.asarray(m.vertices, float), np.asarray(m.faces, np.int64)


def _read_obj(path):
    """Positions + faces of an OBJ (polygons fanned; texture / normal indices and materials ignored)."""
    V, F = [], []
    with open(path, errors="replace") as fh:
        for line in fh:
            if line.startswith("v "):
                V.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                idx = [int(t.split("/")[0]) for t in line.split()[1:]]
                idx = [i - 1 if i > 0 else len(V) + i for i in idx]
                for k in range(1, len(idx) - 1):
                    F.append([idx[0], idx[k], idx[k + 1]])
    return np.asarray(V, float), np.asarray(F, np.int64)


def write_png(path, img):
    """img: (h, w, 3) uint8."""
    import struct
    import zlib
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(png)


def render(V, F, res=320, view=(1.0, -1.4, 0.9), center=None, half=None, wire=False, color=(200, 200, 205),
           segments=None, seg_color=(220, 40, 40)):
    """Tiny software renderer: z-buffered flat shading, optional wireframe overlay and 3D polylines (guides)."""
    d = np.asarray(view, float)
    d /= np.linalg.norm(d)
    u, v = _view_basis(d)
    v = -v if v[2] < 0 else v
    u = np.cross(v, d)
    center = V.mean(0) if center is None else center
    half = 0.55 * np.ptp(V, axis=0).max() * 1.2 if half is None else half
    img = np.full((res, res, 3), 255, np.uint8)
    zb = np.full((res, res), np.inf)

    def proj(X):
        Y = X - center
        return np.stack([(Y @ u / half * 0.5 + 0.5) * res, (0.5 - Y @ v / half * 0.5) * res, -(Y @ d)], -1)
    if len(F):
        S = proj(V)
        Fn = face_normals(V, F)
        light = np.array([0.4, -0.5, 0.75])
        light /= np.linalg.norm(light)
        shade = 0.35 + 0.65 * np.abs(Fn @ light)
        T = S[F]
        small = (np.ptp(T[:, :, 0], axis=1) < 1.5) & (np.ptp(T[:, :, 1], axis=1) < 1.5)
        if small.any():
            ctr = T[small].mean(1)
            X, Y = ctr[:, 0].astype(int), ctr[:, 1].astype(int)
            ok = (X >= 0) & (X < res) & (Y >= 0) & (Y < res)
            X, Y, Z = X[ok], Y[ok], ctr[ok, 2]
            col = (np.asarray(color)[None] * shade[small][ok][:, None]).astype(np.uint8)
            o = np.argsort(-Z)  # far first, near last wins
            zb[Y[o], X[o]] = np.minimum(zb[Y[o], X[o]], Z[o])
            img[Y[o], X[o]] = col[o]
        for fi in np.nonzero(~small)[0]:
            a, b, c = F[fi]
            p = S[[a, b, c]]
            x0, x1 = int(max(0, np.floor(p[:, 0].min()))), int(min(res - 1, np.ceil(p[:, 0].max())))
            y0, y1 = int(max(0, np.floor(p[:, 1].min()))), int(min(res - 1, np.ceil(p[:, 1].max())))
            if x1 < x0 or y1 < y0:
                continue
            xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
            (ax, ay, az), (bx, by, bz), (cx, cy, cz) = p
            den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
            if abs(den) < 1e-12:
                continue
            l1 = ((by - cy) * (xs - cx) + (cx - bx) * (ys - cy)) / den
            l2 = ((cy - ay) * (xs - cx) + (ax - cx) * (ys - cy)) / den
            l3 = 1 - l1 - l2
            ins = (l1 >= -1e-6) & (l2 >= -1e-6) & (l3 >= -1e-6)
            if not ins.any():
                continue
            z = l1 * az + l2 * bz + l3 * cz
            yy, xx = np.nonzero(ins)
            zz = z[ins]
            Y, X = yy + y0, xx + x0
            closer = zz < zb[Y, X]
            Y, X, zz = Y[closer], X[closer], zz[closer]
            zb[Y, X] = zz
            img[Y, X] = (np.asarray(color) * shade[fi]).astype(np.uint8)
        if wire:
            E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
            E = np.unique(np.sort(E, 1), axis=0)
            _draw_lines(img, zb, S[E[:, 0]], S[E[:, 1]], (30, 30, 30), depth_test=True)
    if segments:
        for poly in segments:
            Pp = proj(np.asarray(poly, float))
            _draw_lines(img, zb, Pp[:-1], Pp[1:], seg_color, depth_test=False, thick=True)
    return img


def _draw_lines(img, zb, A, B, col, depth_test=True, thick=False):
    res = img.shape[0]
    for a, b in zip(A, B):
        n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1])) + 1)
        t = np.linspace(0, 1, n + 1)
        x = a[0] + (b[0] - a[0]) * t
        y = a[1] + (b[1] - a[1]) * t
        z = a[2] + (b[2] - a[2]) * t
        xi, yi = x.astype(int), y.astype(int)
        ok = (xi >= 0) & (xi < res) & (yi >= 0) & (yi < res)
        xi, yi, z = xi[ok], yi[ok], z[ok]
        if depth_test:
            vis = z <= zb[yi, xi] + 0.004 * res
            xi, yi = xi[vis], yi[vis]
        img[yi, xi] = col
        if thick:
            img[np.clip(yi + 1, 0, res - 1), xi] = col
            img[yi, np.clip(xi + 1, 0, res - 1)] = col
