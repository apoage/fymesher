"""FYM-FS2: the ONE UV-quality metric implementation (used for every arm: ours UV0, ours UV1, Blender Smart UV / cube /
cylinder projection). Inputs: the mesh (V, F), per-corner UVs (m,3,2) and optional declared stacking.

Definitions (all per mesh unless noted):
  islands          connected components of faces joined across mesh edges whose two corners agree in UV.
  seam_len         3D length of mesh edges cut in UV (the two faces disagree on a shared corner); `seam_len_rel` =
                   seam_len / sqrt(surface area) (scale free).
  stretch          per face the singular values s1 >= s2 of the 3D -> UV map, normalised by the global density
                   g = sqrt(sum A3 / sum A_uv): L2 = sqrt(sum A3 (s1^2 + s2^2) / 2 / sum A3) (Sander et al. 2001),
                   Linf = max over faces of max(s1, 1/s2) (1.0 = isometric up to the one global scale).
  distortion       the same per island with the island's OWN density (shape distortion only): `island_L2` per island;
                   1.0 = the island is an exact isometry (what Pillar 6 asks for on primitive faces).
  density_cv       coefficient of variation of the per-island densities (0 = uniform texel density).
  flips            faces whose UV winding is opposite to their island's majority, plus zero-area UV faces (faces with
                   ~zero 3D area, < 1e-9 of the surface, are excluded and counted as `degenerate_3d`).
  mirrored_islands islands whose majority winding is negative (the texture reads mirrored on them).
  overlap_share    share of covered texels (1024^2 raster of [0,1]^2) covered twice WITHOUT being declared stacking:
                   two faces of one stack copy, or faces of different stack groups. Declared stacking = faces with the
                   same stack key and different copy index (instances stacked on one chart).
  packing          share of [0,1]^2 covered by UV (union, 1024^2 raster).
  straight_share   share of island boundary length (in UV) on straight runs (consecutive boundary edges turning
                   <= 2 deg) that are each >= 3 % of their island's perimeter: rectangles and crosses ~1, discs ~0.
  out_of_unit      share of corners outside [0,1]^2.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np

from structure_uv.charts import _signed, edge_map, face_normals
from structure_uv.layout import islands as _islands
from structure_uv.layout import raster_tris


def jacobian_sv(V: np.ndarray, F: np.ndarray, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Singular values (s1 >= s2) of the linear map 3D triangle -> UV triangle, per face."""
    P = V[F]
    e1 = P[:, 1] - P[:, 0]
    e2 = P[:, 2] - P[:, 0]
    l1 = np.linalg.norm(e1, axis=1)
    x = e1 / np.maximum(l1, 1e-300)[:, None]
    n = np.cross(e1, e2)
    y = np.cross(n / np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None], x)
    # 3D local 2D coords
    p1 = np.stack([l1, np.zeros(len(F))], 1)
    p2 = np.stack([(e2 * x).sum(1), (e2 * y).sum(1)], 1)
    q1 = uv[:, 1] - uv[:, 0]
    q2 = uv[:, 2] - uv[:, 0]
    Pm = np.stack([p1, p2], 2)  # (m,2,2) columns
    Qm = np.stack([q1, q2], 2)
    det = Pm[:, 0, 0] * Pm[:, 1, 1] - Pm[:, 0, 1] * Pm[:, 1, 0]
    ok = np.abs(det) > 1e-300
    Pinv = np.zeros_like(Pm)
    Pinv[ok, 0, 0] = Pm[ok, 1, 1] / det[ok]
    Pinv[ok, 1, 1] = Pm[ok, 0, 0] / det[ok]
    Pinv[ok, 0, 1] = -Pm[ok, 0, 1] / det[ok]
    Pinv[ok, 1, 0] = -Pm[ok, 1, 0] / det[ok]
    J = Qm @ Pinv
    s = np.linalg.svd(J, compute_uv=False)
    return s[:, 0], s[:, 1]


def boundary_straight_share(F: np.ndarray, uv: np.ndarray, isl: np.ndarray) -> float:
    em = edge_map(F)
    tot = 0.0
    straight = 0.0
    by_island: dict[int, list[tuple[np.ndarray, np.ndarray]]] = defaultdict(list)
    for e, lst in em.items():
        cut = len(lst) == 1
        if len(lst) == 2:
            (f, _), (g, _) = lst
            a, b = e
            cut = isl[f] != isl[g] or not (np.allclose(uv[f, list(F[f]).index(a)], uv[g, list(F[g]).index(a)], atol=1e-7)
                                           and np.allclose(uv[f, list(F[f]).index(b)], uv[g, list(F[g]).index(b)], atol=1e-7))
        if not cut:
            continue
        for f, k in lst:
            by_island[int(isl[f])].append((uv[f, k], uv[f, (k + 1) % 3]))
    for _, edges in by_island.items():
        # chain directed boundary edges into loops
        def key(p):
            return (round(float(p[0]), 9), round(float(p[1]), 9))
        nxt: dict[Any, list[int]] = defaultdict(list)
        for i, (a, _) in enumerate(edges):
            nxt[key(a)].append(i)
        used = np.zeros(len(edges), bool)
        lens = np.array([np.linalg.norm(b - a) for a, b in edges])
        per = float(lens.sum())
        if per <= 0:
            continue
        tot += per
        for s0 in range(len(edges)):
            if used[s0]:
                continue
            loop = []
            i = s0
            while i is not None and not used[i]:
                used[i] = True
                loop.append(i)
                cand = [j for j in nxt.get(key(edges[i][1]), []) if not used[j]]
                i = cand[0] if cand else None
            # runs of collinear edges
            dirs = [(edges[j][1] - edges[j][0]) / max(lens[j], 1e-300) for j in loop]
            n = len(loop)
            if n == 0:
                continue
            cos_t = math.cos(math.radians(2.0))
            # start a run at an edge whose predecessor turns
            starts = [k for k in range(n) if float(dirs[k] @ dirs[k - 1]) < cos_t] or [0]
            k0 = starts[0]
            run = 0.0
            for kk in range(n + 1):
                k = (k0 + kk) % n
                if kk > 0 and (kk == n or float(dirs[k] @ dirs[k - 1]) < cos_t):
                    if run >= 0.03 * per:
                        straight += run
                    run = 0.0
                    if kk == n:
                        break
                run += lens[loop[k]]
    return straight / tot if tot > 0 else 0.0


def overlap_and_packing(uv: np.ndarray, stack_key: np.ndarray, copy_idx: np.ndarray, G: int = 1024) -> tuple[float, float, int]:
    """(undeclared overlap share of covered texels, packing = covered share of [0,1]^2, overlapping texels)."""
    T = uv * G
    cover_keys = np.zeros((G, G), np.int32)  # number of distinct stack keys covering
    union = np.zeros((G, G), bool)
    over_self = np.zeros((G, G), bool)
    for k in np.unique(stack_key):
        kmask = np.zeros((G, G), bool)
        fk = np.nonzero(stack_key == k)[0]
        for c in np.unique(copy_idx[fk]):
            fc = fk[copy_idx[fk] == c]
            cnt = raster_tris(T[fc], G, counts=np.zeros((G, G), np.int16))
            over_self |= cnt >= 2
            kmask |= cnt >= 1
        cover_keys += kmask
        union |= kmask
    over = over_self | (cover_keys >= 2)
    cov = int(union.sum())
    return (float(over.sum()) / cov if cov else 0.0), cov / float(G * G), int(over.sum())


def uv_metrics(V: np.ndarray, F: np.ndarray, uv: np.ndarray, stack_key: np.ndarray | None = None,
               copy_idx: np.ndarray | None = None, island_key: np.ndarray | None = None, raster: int = 1024) -> dict[str, Any]:
    m = len(F)
    stack_key = np.arange(m) * 0 if stack_key is None else np.asarray(stack_key)
    copy_idx = np.zeros(m, int) if copy_idx is None else np.asarray(copy_idx)
    ikey = np.zeros(m, int) if island_key is None else np.asarray(island_key)
    _, A3 = face_normals(V, F)
    Au = _signed(uv)
    isl = _islands(F, uv, ikey)
    n_isl = int(isl.max() + 1) if m else 0
    # seams
    em = edge_map(F)
    seam = 0.0
    for (a, b), lst in em.items():
        if len(lst) != 2:
            continue
        (f, _), (g, _) = lst
        same = np.allclose(uv[f, list(F[f]).index(a)], uv[g, list(F[g]).index(a)], atol=1e-7) and \
            np.allclose(uv[f, list(F[f]).index(b)], uv[g, list(F[g]).index(b)], atol=1e-7)
        if not same:
            seam += float(np.linalg.norm(V[a] - V[b]))
    area = float(A3.sum())
    # stretch
    s1, s2 = jacobian_sv(V, F, uv)
    g = math.sqrt(area / max(float(np.abs(Au).sum()), 1e-300))
    S1, S2 = s1 * g, s2 * g
    degen = A3 <= 1e-9 * max(area, 1e-300)  # faces with (near) zero 3D area: excluded from stretch / flips, counted
    valid = (~degen) & (S2 > 1e-12)
    L2 = math.sqrt(float((A3[valid] * (S1[valid] ** 2 + S2[valid] ** 2) / 2).sum() / max(A3[valid].sum(), 1e-300)))
    Linf = float(np.max(np.maximum(S1[valid], 1 / S2[valid]))) if valid.any() else float("inf")
    # per island distortion and density
    isl_L2 = np.zeros(n_isl)
    dens = np.zeros(n_isl)
    isl_area = np.zeros(n_isl)
    sign_major = np.zeros(n_isl)
    for i in range(n_isl):
        fi = np.nonzero(isl == i)[0]
        a3 = float(A3[fi].sum())
        au = float(np.abs(Au[fi]).sum())
        isl_area[i] = a3
        sign_major[i] = 1.0 if float(Au[fi].sum()) >= 0 else -1.0
        if au <= 1e-300 or a3 <= 1e-300:
            isl_L2[i] = float("inf")
            continue
        gi = math.sqrt(a3 / au)
        dens[i] = 1.0 / gi
        t1, t2 = s1[fi] * gi, s2[fi] * gi
        isl_L2[i] = math.sqrt(float((A3[fi] * (t1 ** 2 + t2 ** 2) / 2).sum() / a3))
    flips = int((((np.sign(Au) != sign_major[isl]) | (np.abs(Au) <= 1e-18)) & ~degen).sum())
    mirrored = int((sign_major < 0).sum())
    dv = dens[dens > 0]
    wv = isl_area[dens > 0]
    dmean = float((dv * wv).sum() / max(wv.sum(), 1e-300)) if len(dv) else 0.0
    dcv = float(math.sqrt(float((wv * (dv - dmean) ** 2).sum() / max(wv.sum(), 1e-300))) / dmean) if dmean > 0 else 0.0
    over, pack, nover = overlap_and_packing(uv, stack_key, copy_idx, raster)
    out_unit = float(np.mean((uv < -1e-9) | (uv > 1 + 1e-9)))
    return {
        "faces": m, "islands": n_isl, "seam_len": seam, "seam_len_rel": seam / math.sqrt(max(area, 1e-300)),
        "stretch_L2": L2, "stretch_Linf": Linf, "density_cv": dcv, "flips": flips, "mirrored_islands": mirrored, "degenerate_3d": int(degen.sum()),
        "overlap_share": over, "overlap_texels": nover, "packing": pack,
        "straight_share": boundary_straight_share(F, uv, isl), "out_of_unit": out_unit,
        "island_L2": isl_L2.tolist(), "island_area": isl_area.tolist(), "island_of_face": isl,
    }
