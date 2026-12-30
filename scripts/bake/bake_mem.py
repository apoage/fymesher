"""Memory-bounded helpers for scripts/bake (numpy only, no bpy): tiling plan, strip dilation, quantiser, band
rasteriser, peak-RSS predictor. Imported by `_blender_bake.py` (inside Blender) and by `bake.py` / the tests.

Why this exists (FYM-B2m measurement, Blender 5.3 Cycles CPU): ONE `bpy.ops.object.bake` call on a SxS image takes
about 225 bytes per texel on top of the scene (1024 px: +0.25 GB, 2048: +1.0 GB, 4096: +3.9 GB, so 8192 would need
about 15 GB and 16384 about 60 GB). Everything else was a small fraction of that. So the bake is
cut into square UV tiles of at most `tile` px (every Cycles call only ever sees a tile) and the maps are held as
uint8 arrays that are dilated in row strips: peak RSS = scene + 225 B x tile^2 + a few bytes x size^2.
"""
from __future__ import annotations

import math

import numpy as np

DEFAULT_TILE = 2048
MIN_TILE = 256
MAX_TILE = 4096
STRIP_ROWS = 512

# Predictor constants (MB / bytes), fitted to the FYM-B2m measurements (peak RSS of the whole Blender process):
#   bake stage  A = base + high mesh + Cycles(tile^2) + the three full-size arrays alive during the bake (uint8 rgb map,
#                   hit mask, UV mask = 5 B / texel)
#   save stage  B = base + 16.5 B / texel (arrays + the 8-bit Blender image loaded from the TGA + PNG encode buffers)
# peak = SAFETY * max(A, B). Measured vs predicted is in scripts/bake/README.md (predicted >= measured on every row).
BASE_MB = 350.0
MB_PER_HIGH_KFACE = 1.15   # high mesh after import + triangulate, per 1000 triangles
CYCLES_BYTES_PER_TEXEL = 260.0
BAKE_ARRAY_BYTES_PER_TEXEL = 5.0
SAVE_BYTES_PER_TEXEL = 16.5
SAFETY = 1.10
HEAVY_GB = 8.0


def tile_grid(size: int, tile: int) -> list[tuple[int, int, int, int]]:
    """Tiles (x0, y0, w, h) covering [0, size)^2 in row-major order; tile edge = min(tile, size)."""
    t = min(tile, size)
    out = []
    for y0 in range(0, size, t):
        for x0 in range(0, size, t):
            out.append((x0, y0, min(t, size - x0), min(t, size - y0)))
    return out


def predict_peak_gb(size: int, high_faces: int, tile: int = DEFAULT_TILE) -> float:
    t = min(tile, size)
    bake = (BASE_MB + MB_PER_HIGH_KFACE * high_faces / 1000.0 + CYCLES_BYTES_PER_TEXEL * t * t / 1e6
            + BAKE_ARRAY_BYTES_PER_TEXEL * size * size / 1e6)
    save = BASE_MB + SAVE_BYTES_PER_TEXEL * size * size / 1e6
    return SAFETY * max(bake, save) / 1000.0


def heavy_message(size: int, high_faces: int, tile: int = DEFAULT_TILE) -> str | None:
    gb = predict_peak_gb(size, high_faces, tile)
    if gb > HEAVY_GB:
        return f"heavy: expect about {gb:.0f} GB peak memory (size {size}, tile {min(tile, size)})"
    return None


def quantize_unit(x) -> np.ndarray:
    """float in [0, 1] -> uint8 exactly as an 8-bit Blender image stores it (round to nearest, clamp)."""
    a = np.asarray(x, dtype=np.float32)
    return np.clip(np.floor(a * np.float32(255.0) + np.float32(0.5)), 0, 255).astype(np.uint8)


_OFFS = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]


def dilate_inplace(img: np.ndarray, filled: np.ndarray, iters: int) -> np.ndarray:
    """Deterministic gutter: `iters` rounds of 8-neighbour propagation in a fixed priority order, in place on `img`
    (H, W, C). Within a round reads come only from the round's start-`filled`, writes only to not-yet-filled texels.
    Returns the final fill mask (a new array); `filled` is not modified."""
    filled = filled.copy()
    h, w = filled.shape
    for _ in range(iters):
        new_fill = filled.copy()
        any_new = False
        for dy, dx in _OFFS:
            ys0, ys1 = max(0, dy), h + min(0, dy)
            xs0, xs1 = max(0, dx), w + min(0, dx)
            yd0, yd1 = ys0 - dy, ys1 - dy
            xd0, xd1 = xs0 - dx, xs1 - dx
            take = (~new_fill[yd0:yd1, xd0:xd1]) & filled[ys0:ys1, xs0:xs1]
            if take.any():
                any_new = True
                dst = img[yd0:yd1, xd0:xd1]
                dst[take] = img[ys0:ys1, xs0:xs1][take]
                new_fill[yd0:yd1, xd0:xd1] |= take
        if not any_new:
            break
        filled = new_fill
    return filled


def dilate_strips(img: np.ndarray, hit: np.ndarray, iters: int, strip_rows: int = STRIP_ROWS) -> int:
    """Same result as `dilate_inplace(img, hit, iters)` (bit for bit) but working on row strips with an overlap of
    `iters` rows, so the temporaries are O(strip x width) instead of O(height x width). Writes `img` in place and
    returns the number of texels the gutter added (final fill count - hit count). `hit` is not modified.

    A texel's final value depends only on texels within `iters` rows / columns of it (one ring per round), so a strip
    extended by `iters` rows on each side reproduces it exactly; the rows we overwrite are kept aside first, because
    the next strip's overlap must still see the ORIGINAL values."""
    h = hit.shape[0]
    if iters <= 0 or h == 0:
        return 0
    strip_rows = max(int(strip_rows), 1)
    added = 0
    carry_img = carry_hit = None  # the last `iters` ORIGINAL rows before the current strip (rolling, across strips)
    a = 0
    while a < h:
        b = min(a + strip_rows, h)
        lo, hi = max(0, a - iters), min(h, b + iters)
        sub_img = np.empty((hi - lo,) + img.shape[1:], dtype=img.dtype)
        sub_hit = np.empty((hi - lo,) + hit.shape[1:], dtype=bool)
        nc = a - lo
        if nc:
            sub_img[:nc] = carry_img[-nc:]
            sub_hit[:nc] = carry_hit[-nc:]
        sub_img[nc:] = img[a:hi]
        sub_hit[nc:] = hit[a:hi]
        orig_img = sub_img[nc:nc + (b - a)].copy()
        orig_hit = sub_hit[nc:nc + (b - a)].copy()
        carry_img = orig_img[-iters:] if carry_img is None else np.concatenate([carry_img, orig_img])[-iters:]
        carry_hit = orig_hit[-iters:] if carry_hit is None else np.concatenate([carry_hit, orig_hit])[-iters:]
        filled = dilate_inplace(sub_img, sub_hit, iters)
        img[a:b] = sub_img[nc:nc + (b - a)]
        added += int(filled[nc:nc + (b - a)].sum()) - int(hit[a:b].sum())
        a = b
    return added


def fill_misses(img: np.ndarray, hit: np.ndarray, value, strip_rows: int = STRIP_ROWS) -> None:
    """img[~hit] = value, strip by strip (no full-size index temporaries)."""
    v = np.asarray(value, dtype=img.dtype)
    for a in range(0, hit.shape[0], strip_rows):
        b = min(a + strip_rows, hit.shape[0])
        blk = img[a:b]
        blk[~hit[a:b]] = v


def mean_of_hits(img: np.ndarray, hit: np.ndarray, strip_rows: int = STRIP_ROWS):
    """Mean colour of the hit texels as float32 in [0, 1], or None when there are none.

    Deliberately the same arithmetic as the whole-image path had (`rgb[hit].mean(0)` on float32 k / 255 values: a
    SEQUENTIAL float32 sum over the hits in row-major order, then / N), done strip by strip so the byte output of the
    fill colour does not change; a float64 mean differs in the last place and flips a texel value now and then."""
    acc = np.zeros((1, img.shape[2]), dtype=np.float32)
    n = 0
    for a in range(0, hit.shape[0], strip_rows):
        b = min(a + strip_rows, hit.shape[0])
        m = hit[a:b]
        k = int(m.sum())
        if k:
            vals = img[a:b][m].astype(np.float32) / np.float32(255.0)
            acc = np.add.reduce(np.concatenate([acc, vals]), axis=0, dtype=np.float32, keepdims=True)
            n += k
    return None if n == 0 else (acc[0] / n)


def raster_triangles(mask: np.ndarray, tris_px: np.ndarray, band: int = 256) -> None:
    """OR into `mask` (H, W) the texels whose centre lies in any triangle of `tris_px` (T, 3, 2, texel units, y up).
    Big triangles are rasterised in row bands so the temporaries stay O(band x width)."""
    size_y, size_x = mask.shape
    for t in tris_px:
        x0 = max(0, int(math.floor(t[:, 0].min() - 0.5)))
        x1 = min(size_x - 1, int(math.ceil(t[:, 0].max() - 0.5)))
        y0 = max(0, int(math.floor(t[:, 1].min() - 0.5)))
        y1 = min(size_y - 1, int(math.ceil(t[:, 1].max() - 0.5)))
        if x1 < x0 or y1 < y0:
            continue
        (ax, ay), (bx, by), (cx, cy) = t
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-12:
            continue
        for ya in range(y0, y1 + 1, band):
            yb = min(ya + band - 1, y1)
            gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(ya, yb + 1) + 0.5)
            l1 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) / den
            l2 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) / den
            l3 = 1.0 - l1 - l2
            m = (l1 >= -1e-9) & (l2 >= -1e-9) & (l3 >= -1e-9)
            mask[ya:yb + 1, x0:x1 + 1] |= m


def raster_triangles_flags(flags: np.ndarray, tris_px: np.ndarray, band: int = 256) -> None:
    """Rasterise `tris_px` into a uint8 `(H, W)` bitmask (same 1 B/texel memory as bool):
      bit 0 (1): texel centre covered (identical to `raster_triangles`, tolerance -1e-9)
      bit 1 (2): texel centre strictly inside at least one triangle (barycentric > 1e-5; excludes shared edges)
      bit 2 (4): texel centre strictly inside >= 2 triangles (UV overlap)."""
    size_y, size_x = flags.shape
    for t in tris_px:
        x0 = max(0, int(math.floor(t[:, 0].min() - 0.5)))
        x1 = min(size_x - 1, int(math.ceil(t[:, 0].max() - 0.5)))
        y0 = max(0, int(math.floor(t[:, 1].min() - 0.5)))
        y1 = min(size_y - 1, int(math.ceil(t[:, 1].max() - 0.5)))
        if x1 < x0 or y1 < y0:
            continue
        (ax, ay), (bx, by), (cx, cy) = t
        den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(den) < 1e-12:
            continue
        for ya in range(y0, y1 + 1, band):
            yb = min(ya + band - 1, y1)
            gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(ya, yb + 1) + 0.5)
            l1 = ((by - cy) * (gx - cx) + (cx - bx) * (gy - cy)) / den
            l2 = ((cy - ay) * (gx - cx) + (ax - cx) * (gy - cy)) / den
            l3 = 1.0 - l1 - l2
            m = (l1 >= -1e-9) & (l2 >= -1e-9) & (l3 >= -1e-9)
            if not m.any():
                continue
            sub = flags[ya:yb + 1, x0:x1 + 1]
            strict = (l1 > 1e-5) & (l2 > 1e-5) & (l3 > 1e-5)
            if strict.any():
                ov = strict & ((sub & 2) != 0)
                if ov.any():
                    sub[ov] |= 4
                sub[strict] |= 2
            sub[m] |= 1


def tile_active_tris(tri_boxes: np.ndarray, x0: int, y0: int, w: int, h: int) -> bool:
    """Return True if any UV triangle AABB `[min_x, max_x, min_y, max_y]` (texel units) intersects
    the tile `[x0, x0 + w] x [y0, y0 + h]` expanded by a 1-texel halo."""
    if len(tri_boxes) == 0:
        return False
    return bool(
        ((tri_boxes[:, 1] >= x0 - 1.0) & (tri_boxes[:, 0] <= x0 + w + 1.0)
         & (tri_boxes[:, 3] >= y0 - 1.0) & (tri_boxes[:, 2] <= y0 + h + 1.0)).any()
    )


def write_tga_rgb(path: str, rgb: np.ndarray, strip_rows: int = STRIP_ROWS) -> None:
    """Uncompressed 24-bit TGA (32-bit with straight alpha when `rgb` has 4 channels), bottom-left origin (row 0 of
    `rgb` = bottom row, the bpy convention), streamed."""
    h, w, c = rgb.shape
    assert c in (3, 4) and w < 65536 and h < 65536
    hdr = bytearray(18)
    hdr[2] = 2
    hdr[12:14] = w.to_bytes(2, "little")
    hdr[14:16] = h.to_bytes(2, "little")
    hdr[16] = 8 * c
    hdr[17] = 8 if c == 4 else 0  # alpha bits
    order = [2, 1, 0, 3][:c]  # BGR(A)
    with open(path, "wb") as f:
        f.write(hdr)
        for a in range(0, h, strip_rows):
            f.write(np.ascontiguousarray(rgb[a:a + strip_rows][:, :, order]).tobytes())


def channel_range(img: np.ndarray, hit: np.ndarray, strip_rows: int = STRIP_ROWS):
    """Per-channel (min, max) uint8 over the hit texels (strip by strip), or None when nothing was hit."""
    lo = hi = None
    for a in range(0, hit.shape[0], strip_rows):
        b = min(a + strip_rows, hit.shape[0])
        m = hit[a:b]
        if not m.any():
            continue
        v = img[a:b][m]
        vlo, vhi = v.min(axis=0).astype(np.int32), v.max(axis=0).astype(np.int32)
        lo = vlo if lo is None else np.minimum(lo, vlo)
        hi = vhi if hi is None else np.maximum(hi, vhi)
    return None if lo is None else (lo, hi)


def srgb_to_linear(c: float) -> float:
    c = float(c)
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


# FYM-BK4: alphaMode of the ONE baked material when a high material is BLEND, chosen from the baked alpha itself
# (before: any BLEND material made the whole atlas BLEND). 8-bit levels over the ray-hit texels only.
ALPHA_OPAQUE_U8 = 255         # alpha >= 0.999 in 8 bit (ceil(0.999 * 255) = 255)
ALPHA_LEVEL_TOL = 2           # +- LSB around a level (bake anti-aliasing / 8-bit rounding)
ALPHA_TWO_LEVEL_SHARE = 0.995 # share of hit texels the two levels must hold; the rest = material-boundary texels
ALPHA_MIN_OPAQUE_SHARE = 0.005  # exact 0.5 % opaque floor (avoids IEEE-754 1.0 - 0.995 = 0.0050000000000000044)
ALPHA_MASK_CUTOFF = 0.5
ALPHA_MASK_MIN_LOW_U8 = 128   # ceil(ALPHA_MASK_CUTOFF * 255): translucent low levels in (TOL, 127] vanish under MASK 0.5


def alpha_histogram(alpha: np.ndarray, hit: np.ndarray, strip_rows: int = STRIP_ROWS) -> np.ndarray:
    """256-bin histogram (int64) of the uint8 alpha (size, size) over the hit texels, strip by strip."""
    h = np.zeros(256, dtype=np.int64)
    for a in range(0, hit.shape[0], strip_rows):
        b = min(a + strip_rows, hit.shape[0])
        m = hit[a:b]
        if m.any():
            h += np.bincount(alpha[a:b][m].ravel(), minlength=256)
    return h


def alpha_mode_from_histogram(hist) -> dict:
    """OPAQUE if every hit texel is >= 0.999; MASK (cutoff 0.5) if the hit texels hold two levels, one of them opaque
    and the other either cut-out (<= ALPHA_LEVEL_TOL) or >= 0.5 (>= ALPHA_TWO_LEVEL_SHARE of the texels within
    +- ALPHA_LEVEL_TOL LSB of the two levels); BLEND otherwise (graded alpha, two-valued with a translucent level
    0 < alpha < 0.5 that would vanish under MASK 0.5, or one translucent level everywhere).
    Returns {"mode", "cutoff", "reason", "levels" (8-bit), "share", "hit_texels"}."""
    h = np.asarray(hist, dtype=np.int64)
    n = int(h.sum())
    if n == 0:
        return {"mode": "OPAQUE", "cutoff": None, "reason": "no hit texels", "levels": [], "share": 1.0,
                "hit_texels": 0}
    nz = np.nonzero(h)[0]
    if int(nz.min()) >= ALPHA_OPAQUE_U8:
        return {"mode": "OPAQUE", "cutoff": None, "reason": "every hit texel has alpha >= 0.999",
                "levels": [ALPHA_OPAQUE_U8], "share": 1.0, "hit_texels": n}
    t = ALPHA_LEVEL_TOL
    win = lambda p: (max(0, p - t), min(255, p + t) + 1)  # noqa: E731
    # level 1 = the opaque level (its window ends at 255), level 2 = the most populous window outside it
    o0, o1 = win(ALPHA_OPAQUE_U8)
    rest = h.copy()
    rest[o0:o1] = 0
    p2 = int(np.argmax(rest))
    a0, a1 = win(p2)
    held = int(h[o0:o1].sum()) + int(rest[a0:a1].sum())
    share = held / n
    opaque_share = int(h[o0:o1].sum()) / n
    levels = [ALPHA_OPAQUE_U8, p2]
    if opaque_share >= ALPHA_MIN_OPAQUE_SHARE and share >= ALPHA_TWO_LEVEL_SHARE:
        if ALPHA_LEVEL_TOL < p2 < ALPHA_MASK_MIN_LOW_U8:
            return {"mode": "BLEND", "cutoff": None,
                    "reason": f"two-valued with translucent alpha {p2 / 255:.3f} < 0.5 (would vanish under MASK 0.5)",
                    "levels": levels, "share": round(share, 5), "hit_texels": n}
        return {"mode": "MASK", "cutoff": ALPHA_MASK_CUTOFF,
                "reason": f"two-valued: alpha {p2 / 255:.3f} and 1.0 hold {100 * share:.2f}% of the hit texels",
                "levels": levels, "share": round(share, 5), "hit_texels": n}
    why = ("one translucent level (almost no opaque texels)" if share >= ALPHA_TWO_LEVEL_SHARE
           else f"graded: the two main levels hold {100 * share:.2f}% of the hit texels")
    return {"mode": "BLEND", "cutoff": None, "reason": why, "levels": levels, "share": round(share, 5),
            "hit_texels": n}
