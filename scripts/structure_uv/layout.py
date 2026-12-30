"""FYM-FS2: the two UV layers.

UV0 (readable): one BLOCK per instance group: the prototype's full chart set (a box is always the whole cross, a cylinder
the strip with its caps above / below), instances stacked on it; blocks shelf-packed in term order, rows top to bottom;
residual (non-structured) islands in their own band under a gap. One uniform texel density for every chart.

UV1 (machine-efficient): every island unique (no stacking), same seams, packed tightly by a deterministic raster
bottom-left packer (4 rotations, a fixed margin in texels), the scale grown until everything fits.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from structure_uv.charts import _signed, edge_map, face_normals, patch_slot


# ---------------------------------------------------------------- rasterisation (shared with metrics)

def raster_tris(T: np.ndarray, G: int, mask: np.ndarray | None = None, counts: np.ndarray | None = None) -> np.ndarray:
    """Rasterise triangles T (k,3,2) given in grid units into a (G,G) bool mask (pixel centres strictly inside), or add
    1 per covering triangle into `counts` (int array) when given."""
    out = mask if mask is not None else np.zeros((G, G), bool)
    for tri in T:
        x0 = max(int(math.floor(tri[:, 0].min() - 0.5)), 0)
        x1 = min(int(math.ceil(tri[:, 0].max() - 0.5)), G - 1)
        y0 = max(int(math.floor(tri[:, 1].min() - 0.5)), 0)
        y1 = min(int(math.ceil(tri[:, 1].max() - 0.5)), G - 1)
        if x1 < x0 or y1 < y0:
            continue
        xs = np.arange(x0, x1 + 1) + 0.5
        ys = np.arange(y0, y1 + 1) + 0.5
        X, Y = np.meshgrid(xs, ys)
        (ax, ay), (bx, by), (cx, cy) = tri
        d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(d) < 1e-300:
            continue
        l1 = ((by - cy) * (X - cx) + (cx - bx) * (Y - cy)) / d
        l2 = ((cy - ay) * (X - cx) + (ax - cx) * (Y - cy)) / d
        l3 = 1 - l1 - l2
        eps = 1e-9
        ins = (l1 > eps) & (l2 > eps) & (l3 > eps)
        if counts is not None:
            counts[y0:y1 + 1, x0:x1 + 1] += ins
        else:
            out[y0:y1 + 1, x0:x1 + 1] |= ins
    return counts if counts is not None else out


def raster_polys(polys: list[np.ndarray], G: int) -> np.ndarray:
    """Even-odd fill of polygons (grid units) into a (G,G) bool mask."""
    m = np.zeros((G, G), bool)
    ys = np.arange(G) + 0.5
    xs = np.arange(G) + 0.5
    X, Y = np.meshgrid(xs, ys)
    for P in polys:
        inside = np.zeros((G, G), bool)
        x1, y1 = P[:, 0], P[:, 1]
        x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
        for a, b, c, d in zip(x1, y1, x2, y2):
            if b == d:
                continue
            cond = (b > Y) != (d > Y)
            xin = a + (Y - b) * (c - a) / (d - b)
            inside ^= cond & (X < xin)
        m |= inside
    return m


# ---------------------------------------------------------------- islands

def islands(F: np.ndarray, uv: np.ndarray, key: np.ndarray, tol: float = 1e-7) -> np.ndarray:
    """Connected components of faces: two faces join when they share a mesh edge, have the same `key` (term instance /
    residual) and agree on both shared corners' UV. Returns an island id per face (ordered by lowest face id)."""
    m = len(F)
    parent = np.arange(m)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    em = edge_map(F)
    scale = tol * (1.0 + float(np.nanmax(np.abs(uv))) if np.isfinite(uv).any() else 1.0)
    for e, lst in em.items():
        if len(lst) != 2:
            continue
        (f, kf), (g, kg) = lst
        if key[f] != key[g]:
            continue
        a, b = e
        fa = list(F[f]).index(a)
        fb = list(F[f]).index(b)
        ga = list(F[g]).index(a)
        gb = list(F[g]).index(b)
        if np.all(np.abs(uv[f, fa] - uv[g, ga]) <= scale) and np.all(np.abs(uv[f, fb] - uv[g, gb]) <= scale):
            rf, rg = find(f), find(g)
            if rf != rg:
                parent[max(rf, rg)] = min(rf, rg)
    roots = np.array([find(i) for i in range(m)])
    _, inv = np.unique(roots, return_inverse=True)
    return inv


def weld_corners(F: np.ndarray, uv: np.ndarray, key: np.ndarray, rel_tol: float = 1e-5) -> np.ndarray:
    """Make UV continuity exact: inside one island (same `key` >= 0, joined across shared edges with corners closer
    than rel_tol x (1 + max |uv|)), all corners of one mesh vertex that lie within that tolerance get their mean UV.
    Unfolding / per-patch fitting leaves float mismatches of ~1e-6 model units at shared corners; without the weld the
    UV1 packer would cut there and pack the pieces apart. Corners of one vertex further apart (a seam inside an
    island, e.g. both ends of a cylinder strip) stay separate. Faces with key < 0 are untouched."""
    uv = uv.copy()
    m = len(F)
    fin = np.isfinite(uv.reshape(m, -1)).all(1)
    kk = np.where((key >= 0) & fin, key, -1 - np.arange(m))
    if not (kk >= 0).any():
        return uv
    scale = rel_tol * (1.0 + float(np.abs(uv[fin]).max()))
    isl = islands(F, np.where(fin[:, None, None], uv, 0.0), kk, tol=rel_tol)
    clusters: dict[tuple[int, int], list[list]] = {}
    for f in np.nonzero(kk >= 0)[0]:
        for c in range(3):
            p = uv[f, c]
            cl = clusters.setdefault((int(isl[f]), int(F[f, c])), [])
            for e in cl:
                if np.all(np.abs(e[0] - p) <= scale):
                    e[1].append((f, c))
                    break
            else:
                cl.append([p.copy(), [(f, c)]])
    for cl in clusters.values():
        for rep, mem in cl:
            if len(mem) > 1:
                fs, cs = np.array(mem).T
                uv[fs, cs] = uv[fs, cs].mean(0)
    return uv


# ---------------------------------------------------------------- UV0 readable

def _bbox(polys: list[np.ndarray]) -> np.ndarray:
    P = np.vstack(polys)
    return np.array([P[:, 0].min(), P[:, 1].min(), P[:, 0].max(), P[:, 1].max()])


def block_layout(ty: str, keys: list[str], domains: dict[str, list[np.ndarray]], margin: float) -> dict[str, np.ndarray]:
    """Offsets (metric) per patch inside its group's block: main at the origin, `above` / `below` centred over / under
    it, `right` patches left to right after it, `stack` (revolve bands / discs) one under the other."""
    off: dict[str, np.ndarray] = {}
    mains = [k for k in keys if patch_slot(ty, k) == "main"]
    if not mains:
        mains = keys[:1]
    for k in mains:
        off[k] = np.zeros(2)
    mb = _bbox([d for k in mains for d in domains[k]])
    cx = 0.5 * (mb[0] + mb[2])
    right_x = mb[2] + margin
    below_y = mb[1] - margin
    order = {"right": 0, "stack": 1, "above": 2, "below": 3}
    for k in sorted(keys, key=lambda k: (order.get(patch_slot(ty, k), 4), keys.index(k))):
        if k in off:
            continue
        s = patch_slot(ty, k)
        bb = _bbox(domains[k])
        w = bb[2] - bb[0]
        h = bb[3] - bb[1]
        if s == "above":
            off[k] = np.array([cx - 0.5 * (bb[0] + bb[2]), mb[3] + margin - bb[1]])
        elif s == "below":
            off[k] = np.array([cx - 0.5 * (bb[0] + bb[2]), below_y - bb[3]])
            below_y -= h + margin
        elif s == "stack":
            off[k] = np.array([mb[0] - bb[0], below_y - bb[3]])
            below_y -= h + margin
        else:
            off[k] = np.array([right_x - bb[0], mb[1] - bb[1]])
            right_x += w + margin
    return off


def _shelf(sizes: list[tuple[float, float]], width: float, gap: float) -> tuple[list[tuple[float, float]], float]:
    """Shelf packing, items in the given order, rows top-down. Returns lower-left positions (y measured downwards from
    the top = 0, so y of an item = -(row top) - h) and the total height."""
    pos = []
    x = 0.0
    row_top = 0.0
    row_h = 0.0
    for w, h in sizes:
        if x > 0 and x + w > width + 1e-12:
            row_top += row_h + gap
            x, row_h = 0.0, 0.0
        pos.append((x, row_top + h))
        x += w + gap
        row_h = max(row_h, h)
    return pos, row_top + row_h


def layout_uv0(blocks: list[dict[str, Any]], residual: list[dict[str, Any]], margin_px: float, tex: int,
               side: float | None = None) -> dict[str, Any]:
    """blocks / residual items: {"polys": [metric polygons], "faces": ids, "uv": (k,3,2) metric}. Shelf-pack blocks (in
    the given order) then, under a gap of 4 margins, the residual islands (largest first). The atlas side S (metric) is
    the smallest (2 % steps) that fits, or `side` when given (texel density forced; may overflow).
    Returns {"S", "overflow", "offsets_blocks", "offsets_residual", "residual_top"}."""
    bb = [_bbox(b["polys"]) for b in blocks]
    rb = [_bbox(r["polys"]) for r in residual]
    sizes_b = [(b[2] - b[0], b[3] - b[1]) for b in bb]
    sizes_r = [(b[2] - b[0], b[3] - b[1]) for b in rb]
    area = sum(w * h for w, h in sizes_b + sizes_r)
    maxdim = max([max(w, h) for w, h in sizes_b + sizes_r] + [1e-9])

    def attempt(S):
        g = margin_px / tex * S
        pb, hb = _shelf([(w, h) for w, h in sizes_b], S - g, g)
        pr, hr = _shelf([(w, h) for w, h in sizes_r], S - g, g)
        gap = 4 * g if (sizes_b and sizes_r) else 0.0
        total = g + hb + gap + hr + g
        return total <= S + 1e-12 and max([x + w for (x, _), (w, _h) in zip(pb + pr, sizes_b + sizes_r)] + [0]) <= S - g + 1e-9, (pb, hb, pr, gap, g)
    if side is not None:
        S = side
        ok, res = attempt(S)
    else:
        S = max(math.sqrt(area), maxdim * (1 + 2 * margin_px / tex))
        ok, res = attempt(S)
        for _ in range(400):
            if ok:
                break
            S *= 1.02
            ok, res = attempt(S)
    pb, hb, pr, gap, g = res
    off_b = []
    for (x, ydown), b in zip(pb, bb):
        # lower-left of the item at (g + x, S - g - ydown)
        off_b.append(np.array([g + x - b[0], S - g - ydown - b[1]]))
    off_r = []
    top_r = S - g - hb - gap
    for (x, ydown), b in zip(pr, rb):
        off_r.append(np.array([g + x - b[0], top_r - ydown - b[1]]))
    return {"S": S, "overflow": not ok, "offsets_blocks": off_b, "offsets_residual": off_r,
            "residual_top": (top_r + 2 * g) / S if residual else None}


# ---------------------------------------------------------------- UV1 packed

def _rot(P: np.ndarray, k: int) -> np.ndarray:
    for _ in range(k % 4):
        P = np.stack([-P[..., 1], P[..., 0]], -1)
    return P


def pack_uv1(items: list[np.ndarray], margin_px: int = 2, G: int = 512, max_iter: int = 60) -> tuple[list[np.ndarray], float]:
    """Raster bottom-left packing of islands (each (k,3,2) metric triangles) into the unit square. The islands' common
    scale starts at 0.8 of the area bound and shrinks 4 % per failed attempt. Each island: largest area first, the
    rotation (0/90/180/270) whose bottom-left position is lowest (then leftmost). Returns per island its triangles in
    [0,1] UV and the scale (UV per model unit)."""
    from scipy.signal import fftconvolve
    areas = [float(np.abs(_signed(T)).sum()) for T in items]
    tot = max(sum(areas), 1e-300)
    order = sorted(range(len(items)), key=lambda i: (-areas[i], i))
    s = math.sqrt(0.80 / tot)
    for _ in range(max_iter):
        occ = np.zeros((G, G), bool)
        placed: list[np.ndarray | None] = [None] * len(items)
        ok = True
        for i in order:
            T = items[i]
            best = None
            for k in range(4):
                R = _rot(T, k) * s * G
                mn = R.reshape(-1, 2).min(0)
                R = R - mn + margin_px
                w = int(math.ceil(R[..., 0].max())) + margin_px
                h = int(math.ceil(R[..., 1].max())) + margin_px
                if w > G or h > G:
                    continue
                msk = raster_tris(R, max(w, h))[:h, :w]
                # conservative: dilate the island mask by the margin
                if margin_px > 0:
                    from scipy.ndimage import binary_dilation
                    msk = binary_dilation(msk, iterations=margin_px)
                    # tiny islands (no pixel centre inside) still occupy their bbox pixel
                if not msk.any():
                    msk[int(R[..., 1].min()):int(R[..., 1].max()) + 1, int(R[..., 0].min()):int(R[..., 0].max()) + 1] = True
                # positions where the mask fits without overlap: correlate occupancy with the mask
                conv = fftconvolve(occ.astype(np.float32), msk[::-1, ::-1].astype(np.float32), mode="valid")
                free = conv < 0.5
                if not free.any():
                    continue
                ys, xs = np.nonzero(free)
                j = np.lexsort((xs, ys))[0]
                cand = (int(ys[j]), int(xs[j]), k, R, msk)
                if best is None or (cand[0], cand[1]) < (best[0], best[1]):
                    best = cand
            if best is None:
                ok = False
                break
            y, x, k, R, msk = best
            occ[y:y + msk.shape[0], x:x + msk.shape[1]] |= msk
            placed[i] = (R + np.array([x, y])) / G
        if ok:
            return placed, s  # type: ignore[return-value]
        s *= 0.96
    raise RuntimeError("UV1 packing did not converge")


# ---------------------------------------------------------------- texel density for residual islands

def normalise_density(V: np.ndarray, F: np.ndarray, fids: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Scale an island so its UV area equals its 3D area (unit texel density in metric UV)."""
    _, A = face_normals(V, F[fids])
    a2 = float(np.abs(_signed(uv)).sum())
    a3 = float(A.sum())
    if a2 <= 1e-300:
        return uv
    return (uv - uv.reshape(-1, 2).mean(0)) * math.sqrt(a3 / a2)
