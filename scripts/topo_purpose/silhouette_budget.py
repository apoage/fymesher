"""Low-poly 'interpret, do not represent' measures (FYM-TQ6, docs/research/TOPOLOGY_BY_PURPOSE_v01.md section 3).

Pure python + numpy (trimesh only to load glTF / OBJ). Three things:

* the owner's sphere example: four low-poly spheres (UV sphere 224 tris, subdivided cube 192, a hand-style
  'optimised' sphere 160, octahedral geosphere 128), all with vertices on the unit sphere, measured by
  orthographic silhouette IoU against a fine sphere from the 26 lattice directions (13 distinct silhouettes);
* M1 silhouette IoU per view against a reference mesh (any mesh pair);
* M2 'triangles that buy no silhouette': greedy half-edge collapses that change NO pixel of any view mask at
  resolution R (a screen-size dependent measure: R = the object's size on screen in pixels). The count of
  triangles removed this way is the share of the budget that is spent on relief inside the outline (relief a
  normal map / texture could carry) rather than on the outline.

Usage:
  python silhouette_budget.py spheres [--res 512] [--json out.json]
  python silhouette_budget.py mesh OUT.glb [--ref IN.glb] [--res 256] [--views 26|128] [--json out.json]
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- generators


def _normalise(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def uv_sphere(segments: int = 16, rings: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Classic UV sphere: `rings` latitude bands, triangle fans at the poles. 16 x 8 -> 224 triangles."""
    verts = [[0.0, 0.0, 1.0]]
    for i in range(1, rings):
        th = math.pi * i / rings
        for j in range(segments):
            ph = 2 * math.pi * j / segments
            verts.append([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)])
    verts.append([0.0, 0.0, -1.0])
    V = np.array(verts)
    F = []
    ring = lambda i, j: 1 + (i - 1) * segments + (j % segments)  # noqa: E731
    for j in range(segments):
        F.append([0, ring(1, j), ring(1, j + 1)])
    for i in range(1, rings - 1):
        for j in range(segments):
            a, b, c, d = ring(i, j), ring(i + 1, j), ring(i + 1, j + 1), ring(i, j + 1)
            F += [[a, b, c], [a, c, d]]
    s = len(V) - 1
    for j in range(segments):
        F.append([s, ring(rings - 1, j + 1), ring(rings - 1, j)])
    return V, np.array(F)


def cube_sphere(n: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Subdivided cube (n x n quads per face, 2 tris per quad) projected to the sphere. n=4 -> 192 triangles."""
    verts: dict[tuple, int] = {}
    V: list = []
    F: list = []

    def vid(p):
        k = tuple(np.round(p, 9))
        if k not in verts:
            verts[k] = len(V)
            V.append(p)
        return verts[k]

    g = np.linspace(-1, 1, n + 1)
    for axis in range(3):
        for sign in (-1.0, 1.0):
            u_ax, v_ax = [a for a in range(3) if a != axis]
            for i in range(n):
                for j in range(n):
                    quad = []
                    for (di, dj) in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        p = np.zeros(3)
                        p[axis] = sign
                        p[u_ax] = g[i + di]
                        p[v_ax] = g[j + dj]
                        quad.append(vid(p))
                    if sign < 0:
                        quad = quad[::-1]
                    a, b, c, d = quad
                    F += [[a, b, c], [a, c, d]]
    Vn = _normalise(np.array(V, dtype=float))
    Fa = np.array(F)
    return Vn, _orient_outward(Vn, Fa)


def octa_sphere(level: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Geosphere from the octahedron, each face split into 4**level. level 2 -> 128 triangles."""
    V = [np.array(p, float) for p in ([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1])]
    F = [[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]]
    for _ in range(level):
        cache: dict = {}

        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in cache:
                cache[k] = len(V)
                V.append((V[a] + V[b]) / 2)
            return cache[k]

        nf = []
        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
        F = nf
    Vn = _normalise(np.array(V))
    return Vn, _orient_outward(Vn, np.array(F))


def ico_sphere(level: int = 5) -> tuple[np.ndarray, np.ndarray]:
    t = (1 + 5 ** 0.5) / 2
    V = [np.array(p, float) for p in (
        [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
        [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1])]
    F = [[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2],
         [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11],
         [6, 2, 10], [8, 6, 7], [9, 8, 1]]
    for _ in range(level):
        cache: dict = {}

        def mid(a, b):
            k = (min(a, b), max(a, b))
            if k not in cache:
                cache[k] = len(V)
                V.append((V[a] + V[b]) / 2)
            return cache[k]

        nf = []
        for a, b, c in F:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
        F = nf
    Vn = _normalise(np.array(V))
    return Vn, _orient_outward(Vn, np.array(F))


def optimised_sphere() -> tuple[np.ndarray, np.ndarray]:
    """Hand-style sphere: 16 segments around the middle, 4-to-2 style reductions (16 -> 8) toward the poles,
    8-triangle fans at the poles. Latitudes +-15, +-45 (16 verts), +-67.5 (8 verts). 160 triangles:
    3 x 32 (16-16 bands) + 2 x 24 (16 -> 8 reduction strips) + 2 x 8 (pole fans). A reconstruction of the idea in
    the owner's picture, not a copy of that mesh."""
    lat16 = [math.radians(a) for a in (45.0, 15.0, -15.0, -45.0)]
    V = [[0.0, 0.0, 1.0]]
    rows = {}

    def add_row(lat, n, off=0.0):
        idx = []
        for j in range(n):
            ph = 2 * math.pi * (j + off) / n
            idx.append(len(V))
            V.append([math.cos(lat) * math.cos(ph), math.cos(lat) * math.sin(ph), math.sin(lat)])
        return idx

    rows["n8"] = add_row(math.radians(67.5), 8)
    for k, lat in enumerate(lat16):
        rows[k] = add_row(lat, 16)
    rows["s8"] = add_row(math.radians(-67.5), 8)
    V.append([0.0, 0.0, -1.0])
    s = len(V) - 1
    F = []
    n8, s8 = rows["n8"], rows["s8"]
    for j in range(8):
        F.append([0, n8[j], n8[(j + 1) % 8]])
        F.append([s, s8[(j + 1) % 8], s8[j]])

    def band(top, bot):
        n = len(top)
        for j in range(n):
            a, b, c, d = top[j], bot[j], bot[(j + 1) % n], top[(j + 1) % n]
            F.extend([[a, b, c], [a, c, d]])

    for k in range(3):
        band(rows[k], rows[k + 1])

    def reduce_strip(small, big, flip):
        # small ring of 8 vs big ring of 16 (big[2j] under small[j]): 3 tris per small segment = 24
        for j in range(8):
            a, b = small[j], small[(j + 1) % 8]
            p0, p1, p2 = big[2 * j], big[2 * j + 1], big[(2 * j + 2) % 16]
            tris = [[a, p0, p1], [a, p1, b], [b, p1, p2]]
            F.extend([t[::-1] for t in tris] if flip else tris)

    reduce_strip(n8, rows[0], False)
    reduce_strip(s8, rows[3], True)
    Vn = _normalise(np.array(V))
    return Vn, _orient_outward(Vn, np.array(F))


def _orient_outward(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """For star-shaped (sphere-like) meshes around the origin: flip faces whose normal points inward."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(b - a, c - a)
    inward = np.einsum("ij,ij->i", n, (a + b + c)) < 0
    F = F.copy()
    F[inward] = F[inward][:, ::-1]
    return F


# ---------------------------------------------------------------- views + raster


def lattice_dirs_26() -> np.ndarray:
    d = [np.array(p, float) for p in itertools.product((-1, 0, 1), repeat=3) if any(p)]
    return _normalise(np.array(d))


def fibonacci_dirs(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = math.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], axis=1)


def unique_silhouette_dirs(dirs: np.ndarray) -> np.ndarray:
    """Antipodal directions give the same orthographic mask: keep one of each pair."""
    keep = []
    for d in dirs:
        if not any(np.allclose(d, -k) or np.allclose(d, k) for k in keep):
            keep.append(d)
    return np.array(keep)


def view_frame(d: np.ndarray):
    up = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    t = np.cross(up, d)
    t /= np.linalg.norm(t)
    b = np.cross(d, t)
    return t, b


class Views:
    """Orthographic pixel frames shared by a reference and candidates (from the reference bounding sphere)."""

    def __init__(self, dirs: np.ndarray, center: np.ndarray, radius: float, res: int, margin: float = 1.05):
        self.dirs = dirs
        self.frames = [view_frame(d) for d in dirs]
        self.center = center
        self.half = radius * margin
        self.res = res

    def project(self, V: np.ndarray, k: int) -> np.ndarray:
        t, b = self.frames[k]
        P = V - self.center
        u = (P @ t + self.half) / (2 * self.half) * self.res
        v = (P @ b + self.half) / (2 * self.half) * self.res
        return np.stack([u, v], axis=1)


def raster_tri(a, b, c, res: int):
    """Pixels whose centre lies in triangle abc (edges included). Returns (i0, j0, local bool mask) or None."""
    area2 = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    if area2 == 0 or not np.isfinite(area2):
        return None
    s = 1.0 if area2 > 0 else -1.0
    xl, xh = min(a[0], b[0], c[0]), max(a[0], b[0], c[0])
    yl, yh = min(a[1], b[1], c[1]), max(a[1], b[1], c[1])
    i0, i1 = max(int(math.ceil(xl - 0.5)), 0), min(int(math.floor(xh - 0.5)), res - 1)
    j0, j1 = max(int(math.ceil(yl - 0.5)), 0), min(int(math.floor(yh - 0.5)), res - 1)
    if i0 > i1 or j0 > j1:
        return None
    xs = np.arange(i0, i1 + 1) + 0.5
    ys = np.arange(j0, j1 + 1) + 0.5
    X, Y = np.meshgrid(xs, ys)

    def cr(o, p):
        return (p[0] - o[0]) * (Y - o[1]) - (p[1] - o[1]) * (X - o[0])

    m = (s * cr(a, b) >= 0) & (s * cr(b, c) >= 0) & (s * cr(c, a) >= 0)
    return j0, i0, m


def coverage(V: np.ndarray, F: np.ndarray, views: Views, k: int) -> np.ndarray:
    P = views.project(V, k)
    C = np.zeros((views.res, views.res), dtype=np.int32)
    for f in F:
        r = raster_tri(P[f[0]], P[f[1]], P[f[2]], views.res)
        if r is None:
            continue
        j0, i0, m = r
        C[j0:j0 + m.shape[0], i0:i0 + m.shape[1]] += m
    return C


def masks(V, F, views: Views) -> list:
    return [coverage(V, F, views, k) > 0 for k in range(len(views.dirs))]


def silhouette_ious(V, F, Vr, Fr, views: Views, ref_masks: list | None = None) -> np.ndarray:
    ref_masks = ref_masks if ref_masks is not None else masks(Vr, Fr, views)
    out = []
    for k in range(len(views.dirs)):
        a = coverage(V, F, views, k) > 0
        b = ref_masks[k]
        u = np.logical_or(a, b).sum()
        out.append(np.logical_and(a, b).sum() / u if u else 1.0)
    return np.array(out)


# ---------------------------------------------------------------- M2: silhouette-free collapses


def _faces_of(F: np.ndarray, alive: np.ndarray):
    vf: dict[int, set] = {}
    for fi in np.nonzero(alive)[0]:
        for v in F[fi]:
            vf.setdefault(int(v), set()).add(int(fi))
    return vf


def silhouette_free_collapses(V: np.ndarray, F: np.ndarray, views: Views, max_passes: int = 20,
                              tol_px: int = 0, require_no_flip: bool = True) -> dict:
    """Greedy half-edge collapses v -> u that change at most `tol_px` pixels of every view mask.

    Collapse validity: link condition (the edge's endpoints share exactly the 2 opposite vertices of its two
    faces, or 1 on a boundary edge), no face normal flip (when `require_no_flip`), no face of zero area.
    Returns the number of triangles removed and the final mesh. Deterministic (vertex index order)."""
    F = F.copy()
    alive = np.ones(len(F), bool)
    nviews = len(views.dirs)
    covs = [coverage(V, F, views, k) for k in range(nviews)]
    projs = [views.project(V, k) for k in range(nviews)]
    removed = 0
    passes = 0
    for passes in range(1, max_passes + 1):
        changed_any = False
        vf = _faces_of(F, alive)
        for v in sorted(vf.keys()):
            star = [fi for fi in vf.get(v, ()) if alive[fi]]
            if not star:
                continue
            nbrs = sorted({int(x) for fi in star for x in F[fi]} - {v})
            done = False
            for u in nbrs:
                shared = [fi for fi in star if u in F[fi]]
                if len(shared) not in (1, 2):
                    continue
                # link condition
                lv = {int(x) for fi in star for x in F[fi]} - {v}
                lu = {int(x) for fi in vf.get(u, ()) if alive[fi] for x in F[fi]} - {u}
                opp = {int(x) for fi in shared for x in F[fi]} - {u, v}
                if (lv & lu) != opp:
                    continue
                newf = []
                ok = True
                for fi in star:
                    if fi in shared:
                        continue
                    nf = np.where(F[fi] == v, u, F[fi])
                    a, b, c = V[nf[0]], V[nf[1]], V[nf[2]]
                    n_new = np.cross(b - a, c - a)
                    if np.linalg.norm(n_new) < 1e-14:
                        ok = False
                        break
                    if require_no_flip:
                        oa, ob, oc = V[F[fi][0]], V[F[fi][1]], V[F[fi][2]]
                        if np.dot(n_new, np.cross(ob - oa, oc - oa)) <= 0:
                            ok = False
                            break
                    newf.append((fi, nf))
                if not ok:
                    continue
                # silhouette check in every view (local window)
                deltas = []
                for k in range(nviews):
                    P = projs[k]
                    pts = P[[int(x) for fi in star for x in F[fi]]]
                    i0 = max(int(math.floor(pts[:, 0].min() - 1)), 0)
                    j0 = max(int(math.floor(pts[:, 1].min() - 1)), 0)
                    i1 = min(int(math.ceil(pts[:, 0].max() + 1)), views.res - 1)
                    j1 = min(int(math.ceil(pts[:, 1].max() + 1)), views.res - 1)
                    if i0 > i1 or j0 > j1:
                        deltas.append(None)
                        continue
                    D = np.zeros((j1 - j0 + 1, i1 - i0 + 1), np.int32)
                    for fi in star:
                        r = raster_tri(P[F[fi][0]], P[F[fi][1]], P[F[fi][2]], views.res)
                        if r is not None:
                            jj, ii, m = r
                            D[jj - j0:jj - j0 + m.shape[0], ii - i0:ii - i0 + m.shape[1]] -= m
                    for _, nf in newf:
                        r = raster_tri(P[nf[0]], P[nf[1]], P[nf[2]], views.res)
                        if r is not None:
                            jj, ii, m = r
                            D[jj - j0:jj - j0 + m.shape[0], ii - i0:ii - i0 + m.shape[1]] += m
                    C = covs[k][j0:j1 + 1, i0:i1 + 1]
                    if int(((C > 0) != ((C + D) > 0)).sum()) > tol_px:
                        ok = False
                        break
                    deltas.append((j0, i0, D))
                if not ok:
                    continue
                for k, dl in enumerate(deltas):
                    if dl is not None:
                        j0, i0, D = dl
                        covs[k][j0:j0 + D.shape[0], i0:i0 + D.shape[1]] += D
                for fi in shared:
                    alive[fi] = False
                    removed += 1
                for fi, nf in newf:
                    F[fi] = nf
                # refresh adjacency locally
                for fi in shared:
                    for x in F[fi]:
                        vf.get(int(x), set()).discard(fi)
                for fi, _ in newf:
                    vf.setdefault(u, set()).add(fi)
                vf[v] = set()
                changed_any = True
                done = True
                break
            if done:
                continue
        if not changed_any:
            break
    return {"tris_in": int(len(F)), "tris_removed": int(removed), "tris_out": int(alive.sum()),
            "share_removed": removed / max(len(F), 1), "passes": passes, "faces_out": F[alive]}


# ---------------------------------------------------------------- IO + CLI


def load_mesh(path: str) -> tuple[np.ndarray, np.ndarray]:
    import trimesh

    m = trimesh.load(path, force="mesh", process=False)
    m.merge_vertices(merge_tex=True, merge_norm=True)  # weld UV / normal seams: positions only matter here
    m.remove_unreferenced_vertices()
    return np.asarray(m.vertices, float), np.asarray(m.faces, np.int64)


def bounding_sphere(V: np.ndarray) -> tuple[np.ndarray, float]:
    c = (V.min(0) + V.max(0)) / 2
    return c, float(np.linalg.norm(V - c, axis=1).max())


def sphere_report(res: int = 512) -> dict:
    Vr, Fr = ico_sphere(4)
    dirs = lattice_dirs_26()
    views = Views(unique_silhouette_dirs(dirs), np.zeros(3), 1.0, res)
    ref = masks(Vr, Fr, views)
    rows = []
    for name, (V, F) in (("uv_sphere", uv_sphere()), ("subdivided_cube", cube_sphere()),
                         ("optimised_sphere", optimised_sphere()), ("geosphere_octa", octa_sphere())):
        iou = silhouette_ious(V, F, Vr, Fr, views, ref)
        # 'interpret': the modeller may push vertices off the true surface; best uniform scale (grid 1.00..1.08)
        best = max(((float(silhouette_ious(V * sc, F, Vr, Fr, views, ref).mean()), float(sc))
                    for sc in np.linspace(1.0, 1.08, 17)))
        rows.append({"name": name, "tris": int(len(F)), "verts": int(len(V)),
                     "iou_mean": float(iou.mean()), "iou_min": float(iou.min()),
                     "loss_mean": float(1 - iou.mean()), "loss_x_tris": float((1 - iou.mean()) * len(F)),
                     "iou_mean_best_scale": best[0], "best_scale": best[1]})
    return {"res": res, "views": "26 lattice directions (13 distinct silhouettes)", "reference": "icosphere L4 (5120 tris)",
            "rows": rows}


def save_obj(path: str, V: np.ndarray, F: np.ndarray) -> None:
    used = np.unique(F)
    remap = -np.ones(len(V), np.int64)
    remap[used] = np.arange(len(used))
    with open(path, "w") as fh:
        fh.writelines(f"v {x:.9g} {y:.9g} {z:.9g}\n" for x, y, z in V[used])
        fh.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in remap[F])


def mesh_report(path: str, ref: str | None, res: int, nviews: int, max_passes: int,
                write_reduced: str | None = None) -> dict:
    V, F = load_mesh(path)
    c, r = bounding_sphere(V)
    dirs = lattice_dirs_26() if nviews == 26 else fibonacci_dirs(nviews)
    views = Views(unique_silhouette_dirs(dirs), c, r, res)
    out = {"mesh": Path(path).name, "tris": int(len(F)), "res": res, "views_distinct": int(len(views.dirs))}
    if ref:
        Vr, Fr = load_mesh(ref)
        iou = silhouette_ious(V, F, Vr, Fr, views)
        out.update({"iou_mean_vs_ref": float(iou.mean()), "iou_min_vs_ref": float(iou.min())})
    m2 = silhouette_free_collapses(V, F, views, max_passes=max_passes)
    Fo = m2.pop("faces_out")
    if write_reduced:
        save_obj(write_reduced, V, Fo)
    out.update(m2)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("spheres")
    s.add_argument("--res", type=int, default=512)
    s.add_argument("--json")
    s.add_argument("--free", action="store_true", help="also run M2 on each sphere (26 and 64 views)")
    m = sub.add_parser("mesh")
    m.add_argument("mesh")
    m.add_argument("--ref")
    m.add_argument("--res", type=int, default=256)
    m.add_argument("--views", type=int, default=26, help="26 = lattice (13 distinct masks); else N Fibonacci directions on the sphere")
    m.add_argument("--max-passes", type=int, default=20)
    m.add_argument("--json")
    m.add_argument("--write-reduced", help="write the mesh after the silhouette-free collapses (OBJ)")
    a = ap.parse_args(argv)
    if a.cmd == "spheres":
        rep = sphere_report(a.res)
        if a.free:
            for row, (V, F) in zip(rep["rows"], (uv_sphere(), cube_sphere(), optimised_sphere(), octa_sphere())):
                for nv in (26, 128):
                    dirs = lattice_dirs_26() if nv == 26 else fibonacci_dirs(nv)
                    views = Views(unique_silhouette_dirs(dirs), np.zeros(3), 1.0, 256)
                    r = silhouette_free_collapses(V, F, views)
                    row[f"free_tris_{nv}v_r256"] = r["tris_removed"]
    else:
        rep = mesh_report(a.mesh, a.ref, a.res, a.views, a.max_passes, a.write_reduced)
    txt = json.dumps(rep, indent=1)
    if a.json:
        Path(a.json).write_text(txt)
    print(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
