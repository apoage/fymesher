"""Global UV measurements that do NOT trust the layout's own bookkeeping (FYM-U2).

Everything here works from `(F, uv_corners)` only, so it is identical for Ours, Smart UV and xatlas:

* `rasterize_face_hits`   : pixel-CENTRE sampling of every triangle at a stated resolution -> (texel, face) hits.
* `uv_adjacent_pairs`     : faces that share a mesh vertex AND the same UV position there (UV-continuous neighbours).
* `uv_exempt_pairs`       : the adjacent pairs whose UV triangle interiors are disjoint (exact test): the only exempt pairs.
* `measure_uv_overlap`    : texels covered by more than one face where the faces are not UV-adjacent
                            (= real overlap), the real measured texel reuse, and the intended-stack split.
* `strict_flipped_faces`  : faces whose signed UV area is opposite to the majority of their region (A12 strict rule).
* `min_chart_gap_px`      : smallest distance (in texels) between covered texels of two different charts (A5).

Stated conventions: a texel is covered by a face iff the texel CENTRE `(i + 0.5, j + 0.5)` lies inside the
triangle (closed, tolerance 1e-12); UVs outside [0, 1] are clipped to the atlas and counted by `out_of_range_faces`.
"""
from __future__ import annotations

from typing import Any

import numpy as np

DEFAULT_RES = 1024
_EPS = 1e-12


# ---------------------------------------------------------------- rasterisation (pixel-centre sampling)

def _bary_hits(
    t: np.ndarray, x0: np.ndarray, y0: np.ndarray, K: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For triangles `t` (n,3,2) with candidate window (x0..x0+K-1, y0..y0+K-1): return (face_idx, px, py) inside."""
    n = len(t)
    ii = np.arange(K, dtype=np.float64)
    gx = (x0[:, None, None] + ii[None, None, :] + 0.5) * np.ones((n, K, K))
    gy = (y0[:, None, None] + ii[None, :, None] + 0.5) * np.ones((n, K, K))
    ax, ay = t[:, 0, 0][:, None, None], t[:, 0, 1][:, None, None]
    bx, by = t[:, 1, 0][:, None, None], t[:, 1, 1][:, None, None]
    cx, cy = t[:, 2, 0][:, None, None], t[:, 2, 1][:, None, None]
    den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
    ok = np.abs(den) > 1e-18
    den_s = np.where(ok, den, 1.0)
    l1 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) / den_s
    l2 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) / den_s
    l3 = 1.0 - l1 - l2
    inside = ok & (l1 >= -_EPS) & (l2 >= -_EPS) & (l3 >= -_EPS)
    fi, jy, ix = np.nonzero(inside)
    return fi, (x0[fi] + ix).astype(np.int64), (y0[fi] + jy).astype(np.int64)


def rasterize_face_hits(uv_corners: np.ndarray, res: int = DEFAULT_RES) -> tuple[np.ndarray, np.ndarray]:
    """Return `(texel, face)` int64 arrays: every texel whose centre is inside a face (UV in [0,1] -> texels [0,res))."""
    M = len(uv_corners)
    if M == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    p = np.asarray(uv_corners, dtype=np.float64) * float(res)
    finite = np.all(np.isfinite(p.reshape(M, -1)), axis=1)
    xmin = np.floor(np.where(finite, p[:, :, 0].min(axis=1), 0.0) - 0.5).astype(np.int64)
    xmax = np.ceil(np.where(finite, p[:, :, 0].max(axis=1), 0.0) - 0.5).astype(np.int64)
    ymin = np.floor(np.where(finite, p[:, :, 1].min(axis=1), 0.0) - 0.5).astype(np.int64)
    ymax = np.ceil(np.where(finite, p[:, :, 1].max(axis=1), 0.0) - 0.5).astype(np.int64)
    xmin = np.maximum(xmin, 0)
    ymin = np.maximum(ymin, 0)
    xmax = np.minimum(xmax, res - 1)
    ymax = np.minimum(ymax, res - 1)
    span = np.maximum(xmax - xmin, ymax - ymin) + 1
    valid = finite & (xmax >= xmin) & (ymax >= ymin)

    out_t: list[np.ndarray] = []
    out_f: list[np.ndarray] = []
    lo = 0
    for K in (2, 4, 8, 16, 32, 64):
        sel = np.nonzero(valid & (span > lo) & (span <= K))[0]
        lo = K
        if len(sel) == 0:
            continue
        chunk = max(1, int(3_000_000 // (K * K)))
        for s in range(0, len(sel), chunk):
            ids = sel[s : s + chunk]
            fi, px, py = _bary_hits(p[ids], xmin[ids].astype(np.float64), ymin[ids].astype(np.float64), K)
            keep = (px < res) & (py < res)
            out_t.append(py[keep] * res + px[keep])
            out_f.append(ids[fi[keep]].astype(np.int64))
    for f in np.nonzero(valid & (span > 64))[0]:
        K = int(span[f])
        fi, px, py = _bary_hits(p[f : f + 1], xmin[f : f + 1].astype(np.float64), ymin[f : f + 1].astype(np.float64), K)
        keep = (px < res) & (py < res)
        out_t.append(py[keep] * res + px[keep])
        out_f.append(np.full(int(keep.sum()), f, dtype=np.int64))
    if not out_t:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(out_t), np.concatenate(out_f)


# ---------------------------------------------------------------- UV adjacency

def uv_adjacent_pairs(F: np.ndarray, uv_corners: np.ndarray, tol: float = 1e-4) -> np.ndarray:
    """Sorted unique codes `a*M + b` (a < b) of faces that share a mesh vertex with the same UV position there.

    Two quantisation grids (offset by half a cell) make the tolerance test robust against cell borders.
    """
    M = len(F)
    if M == 0:
        return np.zeros(0, np.int64)
    corner_face = np.repeat(np.arange(M, dtype=np.int64), 3)
    corner_vert = np.asarray(F, dtype=np.int64).reshape(-1)
    uv = np.asarray(uv_corners, dtype=np.float64).reshape(-1, 2)
    codes: list[np.ndarray] = []
    for off in (0.0, 0.5):
        q = np.floor(uv / tol + off).astype(np.int64)
        key = np.stack([corner_vert, q[:, 0], q[:, 1]], axis=1)
        _, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        order = np.argsort(inv, kind="stable")
        sinv = inv[order]
        sf = corner_face[order]
        starts = np.nonzero(np.r_[True, sinv[1:] != sinv[:-1]])[0]
        ends = np.r_[starts[1:], len(sinv)]
        for a, b in zip(starts, ends):
            if b - a < 2:
                continue
            fs = np.unique(sf[a:b])
            if len(fs) < 2:
                continue
            i, j = np.triu_indices(len(fs), 1)
            codes.append(fs[i] * M + fs[j])
    if not codes:
        return np.zeros(0, np.int64)
    return np.unique(np.concatenate(codes))


def _interiors_intersect(tp: np.ndarray, tq: np.ndarray, eps: float) -> np.ndarray:
    """Exact 2D test, vectorised over pairs: do the INTERIORS of triangles `tp[i]`, `tq[i]` (n,3,2) intersect?

    Separating-axis test over the 6 edge lines: the pair is disjoint iff all three vertices of one triangle lie on
    the outer closed side (signed distance <= eps) of some edge of the other. Triangles that only touch along a
    shared edge or at a shared vertex are disjoint; a nested, partly covered or folded-over pair is not.
    Degenerate (zero-area) triangles have an empty interior. `eps` is a distance in UV units.
    """
    n = len(tp)
    if n == 0:
        return np.zeros(0, dtype=bool)

    def ccw(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d1 = t[:, 1] - t[:, 0]
        d2 = t[:, 2] - t[:, 0]
        a2 = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
        t = np.where((a2 < 0)[:, None, None], t[:, ::-1], t)
        return t, np.abs(a2)

    tp, ap = ccw(np.asarray(tp, dtype=np.float64))
    tq, aq = ccw(np.asarray(tq, dtype=np.float64))
    separated = np.zeros(n, dtype=bool)
    for a, b in ((tp, tq), (tq, tp)):
        for i in range(3):
            p0, p1 = a[:, i], a[:, (i + 1) % 3]
            e = p1 - p0
            ln = np.maximum(np.hypot(e[:, 0], e[:, 1]), 1e-300)
            d = (e[:, None, 0] * (b[:, :, 1] - p0[:, None, 1]) - e[:, None, 1] * (b[:, :, 0] - p0[:, None, 0])) / ln[:, None]
            separated |= np.all(d <= eps, axis=1)
    return (~separated) & (ap > 0.0) & (aq > 0.0)


def uv_exempt_pairs(F: np.ndarray, uv_corners: np.ndarray, tol: float = 1e-4) -> np.ndarray:
    """Sorted codes `a*M + b` of UV-adjacent face pairs whose UV triangles have DISJOINT INTERIORS.

    These are the only pairs allowed to share texels (those on the shared edge / at the shared vertex). An adjacent
    pair whose interiors intersect (fold-over across the shared edge, nested face at a shared vertex, or shallow
    sliver overlap) is a real overlap and is NOT exempt (FYM-U3 F1); the interior test uses floating-point `_EPS`
    (1e-12), not the coarser vertex-matching `tol` (1e-4).
    """
    adj = uv_adjacent_pairs(F, uv_corners, tol)
    if len(adj) == 0:
        return adj
    M = len(F)
    uv = np.asarray(uv_corners, dtype=np.float64)
    hit = _interiors_intersect(uv[adj // M], uv[adj % M], _EPS)
    return adj[~hit]


def uv_islands(F: np.ndarray, uv_corners: np.ndarray, uv_tol: float = 1e-4) -> tuple[np.ndarray, int]:
    """UV islands: faces connected through a shared mesh vertex that has the same UV position on both faces.

    (Pieces that only touch at one such vertex are one island: they cannot be separated by padding.)
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    M = len(F)
    adj = uv_adjacent_pairs(F, uv_corners, uv_tol)
    if len(adj) == 0:
        return np.arange(M, dtype=np.int64), M
    n, lab = connected_components(
        coo_matrix((np.ones(len(adj), dtype=np.int8), (adj // M, adj % M)), shape=(M, M)), directed=False,
    )
    return lab.astype(np.int64), int(n)


# ---------------------------------------------------------------- overlap measurement

def measure_uv_overlap(
    F: np.ndarray,
    uv_corners: np.ndarray,
    res: int = DEFAULT_RES,
    chart_lab: np.ndarray | None = None,
    face_group: np.ndarray | None = None,
    uv_tol: float = 1e-4,
) -> dict[str, Any]:
    """Global overlap + reuse measurement by rasterising every face at `res` x `res` (pixel-centre sampling).

    * overlap texel   = covered by >= 2 faces unless the pair is UV-adjacent (shares a vertex at the same UV position)
                       AND has disjoint triangle interiors (`uv_exempt_pairs`): only the texels lying on a shared
                       edge / vertex are exempt, a fold-over or nested face between neighbours is real overlap;
    * intended        = both faces are in the same fold group but in different charts (a deliberate stack);
    * unintended      = every other overlap pair (same chart, or different groups);
    * reuse_measured  = (sum over faces of covered texels) / (unique covered texels): 1.0 = no texel shared.
    """
    M = len(F)
    texel, face = rasterize_face_hits(uv_corners, res)
    order = np.argsort(texel, kind="stable")
    texel = texel[order]
    face = face[order]
    n_hits = int(len(texel))
    if n_hits == 0:
        return {
            "res": int(res), "occupied_texels": 0, "hits": 0, "reuse_measured": 1.0,
            "unintended_texels": 0, "unintended_pct": 0.0, "intended_texels": 0,
            "unintended_same_chart_texels": 0, "unintended_cross_chart_texels": 0,
            "faces_unintended": np.zeros(M, dtype=bool), "out_of_range_faces": 0,
        }
    starts = np.nonzero(np.r_[True, texel[1:] != texel[:-1]])[0]
    counts = np.diff(np.r_[starts, n_hits])
    occupied = int(len(starts))

    adj = uv_exempt_pairs(F, uv_corners, uv_tol)
    faces_bad = np.zeros(M, dtype=bool)
    unintended_t = 0
    intended_t = 0
    same_chart_t = 0
    cross_chart_t = 0

    multi = np.nonzero(counts > 1)[0]
    if len(multi) > 0:
        c_multi = counts[multi]
        # Fast vectorised path for texels hit by exactly 2 faces (handles >99% of multi-hit texels identically)
        m2 = multi[c_multi == 2]
        if len(m2) > 0:
            s2 = starts[m2]
            fa2 = face[s2]
            fb2 = face[s2 + 1]
            diff = fa2 != fb2
            fa2, fb2 = fa2[diff], fb2[diff]
            if len(fa2) > 0:
                lo = np.minimum(fa2, fb2)
                hi = np.maximum(fa2, fb2)
                code = lo * M + hi
                if len(adj) > 0:
                    pos = np.searchsorted(adj, code)
                    is_adj = (pos < len(adj)) & (adj[np.minimum(pos, len(adj) - 1)] == code)
                else:
                    is_adj = np.zeros(len(code), dtype=bool)
                fa2, fb2 = fa2[~is_adj], fb2[~is_adj]
                if len(fa2) > 0:
                    if face_group is not None and chart_lab is not None:
                        intended_m = (face_group[fa2] == face_group[fb2]) & (chart_lab[fa2] != chart_lab[fb2])
                    else:
                        intended_m = np.zeros(len(fa2), dtype=bool)
                    intended_t += int(intended_m.sum())
                    bad_m = ~intended_m
                    nbad = int(bad_m.sum())
                    if nbad > 0:
                        unintended_t += nbad
                        bfa, bfb = fa2[bad_m], fb2[bad_m]
                        faces_bad[bfa] = True
                        faces_bad[bfb] = True
                        if chart_lab is None:
                            same_chart_t += nbad
                        else:
                            sc = int((chart_lab[bfa] == chart_lab[bfb]).sum())
                            same_chart_t += sc
                            cross_chart_t += nbad - sc

        # General path for texels hit by >= 3 faces
        for k in multi[c_multi > 2]:
            fs = face[starts[k] : starts[k] + counts[k]]
            bad_pair = False
            good_pair = False
            same_chart = False
            for ia in range(len(fs)):
                for ib in range(ia + 1, len(fs)):
                    a, b = int(fs[ia]), int(fs[ib])
                    if a == b:
                        continue
                    lo, hi = (a, b) if a < b else (b, a)
                    code = lo * M + hi
                    pos = np.searchsorted(adj, code)
                    if pos < len(adj) and adj[pos] == code:
                        continue
                    intended = (
                        face_group is not None and chart_lab is not None
                        and face_group[a] == face_group[b] and chart_lab[a] != chart_lab[b]
                    )
                    if intended:
                        good_pair = True
                    else:
                        bad_pair = True
                        faces_bad[a] = True
                        faces_bad[b] = True
                        if chart_lab is not None and chart_lab[a] == chart_lab[b]:
                            same_chart = True
            if bad_pair:
                unintended_t += 1
                if same_chart or chart_lab is None:
                    same_chart_t += 1
                else:
                    cross_chart_t += 1
            elif good_pair:
                intended_t += 1

    uvf = np.asarray(uv_corners, dtype=np.float64).reshape(M, -1)
    oor = int(np.sum(np.any((uvf < 0.0) | (uvf > 1.0), axis=1))) if M else 0
    return {
        "res": int(res),
        "occupied_texels": occupied,
        "hits": n_hits,
        "reuse_measured": float(n_hits) / float(occupied),
        "unintended_texels": int(unintended_t),
        "unintended_pct": 100.0 * unintended_t / float(max(occupied, 1)),
        "intended_texels": int(intended_t),
        "unintended_same_chart_texels": int(same_chart_t),
        "unintended_cross_chart_texels": int(cross_chart_t),
        "faces_unintended": faces_bad,
        "out_of_range_faces": oor,
    }


# ---------------------------------------------------------------- strict flips (A12)

def _signed_area2(uv_corners: np.ndarray) -> np.ndarray:
    d1 = uv_corners[:, 1] - uv_corners[:, 0]
    d2 = uv_corners[:, 2] - uv_corners[:, 0]
    return d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]


def strict_flipped_faces(
    uv_corners: np.ndarray,
    region: np.ndarray,
    min_rel_area: float = 0.0,
) -> np.ndarray:
    """Boolean mask of faces whose signed UV area is opposite to the area-weighted majority of their `region`.

    `region` = one integer label per face for a set of faces that must be consistently oriented (a UV-continuous
    chart). A whole region mirrored as a block is NOT flipped. Zero-area faces are not counted.
    """
    a2 = _signed_area2(np.asarray(uv_corners, dtype=np.float64))
    flipped = np.zeros(len(a2), dtype=bool)
    if len(a2) == 0:
        return flipped
    n = int(region.max()) + 1
    pos = np.bincount(region, weights=np.where(a2 > 0, a2, 0.0), minlength=n)
    neg = np.bincount(region, weights=np.where(a2 < 0, -a2, 0.0), minlength=n)
    maj_pos = pos >= neg
    sign = np.where(maj_pos[region], 1.0, -1.0)
    scale = np.maximum(np.abs(a2).max(), 1e-300)
    flipped = (a2 * sign < 0.0) & (np.abs(a2) > min_rel_area * scale)
    return flipped


# ---------------------------------------------------------------- inter-chart gap (A5)

def min_chart_gap_px(
    uv_corners: np.ndarray,
    chart_lab: np.ndarray,
    res: int = DEFAULT_RES,
    max_gap: int = 8,
    face_group: np.ndarray | None = None,
) -> dict[str, Any]:
    """Smallest Euclidean distance (texels) between covered texels of two different charts, capped at `max_gap`.

    Charts of the same fold group are one stack (no gap required between them). Returns the minimum found
    (`max_gap` if no pair is closer) and the number of charts that have a neighbour closer than 4 texels.
    """

    texel, face = rasterize_face_hits(uv_corners, res)
    lab = chart_lab if face_group is None else face_group
    owner = np.full(res * res, -1, dtype=np.int64)
    # first writer wins; texels shared by several owners are overlaps, reported by measure_uv_overlap
    owner[texel[::-1]] = lab[face[::-1]]
    img = owner.reshape(res, res)
    from scipy.ndimage import distance_transform_edt, find_objects

    r = int(max_gap)
    n_close4 = 0
    best = float(max_gap)
    # remap owner ids to 1..K so find_objects gives every label's bounding box in one pass
    present, inv = np.unique(img[img >= 0], return_inverse=True)
    dense = np.zeros_like(img)
    dense[img >= 0] = inv + 1
    boxes = find_objects(dense)
    for k, box in enumerate(boxes, start=1):
        if box is None:
            continue
        y0, y1 = max(box[0].start - r, 0), min(box[0].stop + r, res)
        x0, x1 = max(box[1].start - r, 0), min(box[1].stop + r, res)
        crop = dense[y0:y1, x0:x1]
        mine = crop == k
        others = (crop > 0) & (~mine)
        if not others.any():
            continue
        d = distance_transform_edt(~mine)
        dmin = float(d[others].min())
        best = min(best, dmin)
        if dmin < 4.0:
            n_close4 += 1
    return {"min_gap_px": best, "n_charts_closer_than_4px": int(n_close4)}
