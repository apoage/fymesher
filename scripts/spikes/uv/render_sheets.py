"""Contact sheet generator for FYM-U1 UV spike (JPEG < 600 KB under out/uv_v01/).

For each model, composes a single crisp contact sheet containing:
  - Row 1: 3D mesh with seams drawn (Ours colour-coded | Blender Smart UV | xatlas [+ Colour Landmarks for textured])
  - Row 2: The three UV layouts (checker overlay + islands coloured by fold group) + metrics bar
  - Row 3 (textured models): Original render | Re-baked Ours (PSNR) | Re-baked Smart UV (PSNR) | Re-baked xatlas (PSNR)
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont


# Distinct high-contrast palette for multi-island fold groups (colorblind-friendly saturated hues)
_FOLD_PALETTE = [
    (230, 75, 53),    # coral red
    (0, 160, 135),    # teal
    (60, 130, 230),   # cobalt
    (243, 155, 40),   # amber
    (165, 85, 220),   # violet
    (75, 195, 95),    # emerald
    (235, 90, 165),   # magenta
    (45, 195, 215),   # cyan
    (210, 185, 45),   # gold
    (245, 115, 105),  # salmon
    (120, 175, 240),  # sky
    (175, 215, 70),   # lime
]


def _get_font(size: int):
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def render_uv_layout_image(
    uv_corners: np.ndarray,
    face_fold_group: np.ndarray | None = None,
    chart_lab: np.ndarray | None = None,
    res: int = 440,
    checker_freq: int = 24,
    folded_group_ids: set[int] | None = None,
) -> Image.Image:
    """Render a crisp 2D UV atlas image with checker pattern, fold-group colouring, and island borders.

    - Folded/stacked groups (groups listed in `folded_group_ids`, i.e. genuinely stacked reuse groups)
      get vibrant saturated hues so reuse pops instantly!
    - Unique (unfolded) islands get muted cool slate-blue/grey tones with subtle checker modulation.
    """
    M = len(uv_corners)
    bg = np.full((res, res, 3), 26, dtype=np.uint8)
    # Subtle grid lines in background
    for k in range(0, res, max(1, res // 8)):
        bg[k, :] = 38
        bg[:, k] = 38

    if M == 0:
        return Image.fromarray(bg, mode="RGB")

    grp = face_fold_group if face_fold_group is not None else (
        chart_lab if chart_lab is not None else np.zeros(M, dtype=np.int64)
    )
    clab = chart_lab if chart_lab is not None else grp

    if folded_group_ids is not None:
        multi_groups = sorted(int(g) for g in folded_group_ids)
    else:
        multi_groups = []
    multi_color_idx = {g: i for i, g in enumerate(multi_groups)}

    # Precompute checker grid in [0, 1]^2
    yy, xx = np.mgrid[0:res, 0:res]
    chk = (((xx * checker_freq // res) + (yy * checker_freq // res)) % 2 == 0)
    chk_mod = np.where(chk, 1.08, 0.84)

    # Pixel coords (u -> x, v -> res-1-y)
    uv_px = np.empty_like(uv_corners, dtype=np.float64)
    uv_px[:, :, 0] = np.clip(uv_corners[:, :, 0], 0.0, 1.0) * (res - 1)
    uv_px[:, :, 1] = (1.0 - np.clip(uv_corners[:, :, 1], 0.0, 1.0)) * (res - 1)

    canvas = bg.astype(np.float64)
    hit = np.zeros((res, res), dtype=np.int16)

    # Per-face base colour
    face_col = np.zeros((M, 3), dtype=np.float64)
    for fi in range(M):
        g = int(grp[fi])
        if g in multi_color_idx:
            face_col[fi] = _FOLD_PALETTE[multi_color_idx[g] % len(_FOLD_PALETTE)]
        else:
            # Soft cool blue-slate varying subtly by chart id
            cid = int(clab[fi])
            shade = (cid * 37) % 35
            face_col[fi] = (108 + shade, 128 + shade * 0.7, 152 + shade * 0.5)

    # Paint triangles (unique first, then folded groups on top so stacked groups stand out crisply)
    is_multi = np.array([int(g) in multi_color_idx for g in grp], dtype=bool)
    order = np.concatenate([np.nonzero(~is_multi)[0], np.nonzero(is_multi)[0]])

    for fi in order:
        t = uv_px[fi]
        x0 = max(0, int(math.floor(t[:, 0].min())))
        x1 = min(res - 1, int(math.ceil(t[:, 0].max())))
        y0 = max(0, int(math.floor(t[:, 1].min())))
        y1 = min(res - 1, int(math.ceil(t[:, 1].max())))
        if x1 < x0 or y1 < y0:
            continue
        v0x, v0y = t[0, 0], t[0, 1]
        v1x, v1y = t[1, 0], t[1, 1]
        v2x, v2y = t[2, 0], t[2, 1]
        den = (v1y - v2y) * (v0x - v2x) + (v2x - v1x) * (v0y - v2y)
        if abs(den) < 1e-8:
            continue
        xs = np.arange(x0, x1 + 1, dtype=np.float64)
        ys = np.arange(y0, y1 + 1, dtype=np.float64)
        gx, gy = np.meshgrid(xs, ys)
        l1 = ((v1y - v2y) * (gx - v2x) + (v2x - v1x) * (gy - v2y)) / den
        l2 = ((v2y - v0y) * (gx - v2x) + (v0x - v2x) * (gy - v2y)) / den
        l3 = 1.0 - l1 - l2
        inside = (l1 >= -1e-2) & (l2 >= -1e-2) & (l3 >= -1e-2)
        if not np.any(inside):
            continue
        ry, rx = np.nonzero(inside)
        py = y0 + ry
        px = x0 + rx
        col = face_col[fi]
        cm = chk_mod[py, px, None]
        canvas[py, px] = np.clip(col[None, :] * cm, 0.0, 255.0)
        hit[py, px] += 1

    # Crisp dark island outlines where occupancy transitions (makes islands & stacks super clear!)
    occ = hit > 0
    edge_px = occ & (
        (~np.roll(occ, 1, axis=0)) | (~np.roll(occ, -1, axis=0))
        | (~np.roll(occ, 1, axis=1)) | (~np.roll(occ, -1, axis=1))
    )
    canvas[edge_px] = np.array([245.0, 245.0, 250.0])

    im = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(im)
    # Draw crisp UV border frame
    draw.rectangle([0, 0, res - 1, res - 1], outline=(110, 115, 130), width=2)
    return im


def _fit_tile(img: Image.Image, size: int, bg=(26, 28, 32)) -> Image.Image:
    if img.mode == "RGBA":
        base = Image.new("RGB", img.size, bg)
        base.paste(img, mask=img.split()[3])
        img = base
    elif img.mode != "RGB":
        img = img.convert("RGB")
    if img.size != (size, size):
        img = img.resize((size, size), Image.Resampling.LANCZOS)
    return img


def compose_model_sheet(
    out_jpg: Path,
    model_name: str,
    header_lines: list[str],
    row1_tiles: list[tuple[str, str, Image.Image]],  # (title, subtitle, img)
    row2_tiles: list[tuple[str, str, Image.Image]],
    row3_tiles: list[tuple[str, str, Image.Image]] | None = None,
    legend_text: str = "",
    tile_sz: int = 380,
) -> Path:
    """Compose a compact, high-clarity JPEG contact sheet (< 600 KB) for one model."""
    rows = [row1_tiles, row2_tiles]
    if row3_tiles:
        rows.append(row3_tiles)

    max_cols = max(len(r) for r in rows)
    pad = 14
    cap_h = 44
    hdr_h = 26 + 22 * len(header_lines)
    ftr_h = 28 if legend_text else 8

    W = pad + max_cols * (tile_sz + pad)
    H = hdr_h + len(rows) * (tile_sz + cap_h + pad) + ftr_h + pad

    sheet = Image.new("RGB", (W, H), (20, 22, 26))
    draw = ImageDraw.Draw(sheet)
    f_hdr = _get_font(17)
    f_sub = _get_font(13)
    f_cap = _get_font(13)
    f_sml = _get_font(11)

    # Header band
    draw.rectangle([0, 0, W, hdr_h - 4], fill=(30, 34, 42))
    y = 8
    for i, line in enumerate(header_lines):
        draw.text((pad, y), line, fill=(242, 245, 250) if i == 0 else (188, 198, 214), font=f_hdr if i == 0 else f_sub)
        y += 22

    # Rows
    cur_y = hdr_h + 4
    for r_tiles in rows:
        # Center row if fewer columns than max_cols
        row_w = len(r_tiles) * tile_sz + (len(r_tiles) - 1) * pad
        x0 = (W - row_w) // 2
        for ci, (title, sub, im) in enumerate(r_tiles):
            tx = x0 + ci * (tile_sz + pad)
            # Caption box above tile
            draw.rectangle([tx, cur_y, tx + tile_sz, cur_y + cap_h - 2], fill=(32, 36, 44))
            draw.text((tx + 6, cur_y + 4), title, fill=(240, 244, 248), font=f_cap)
            draw.text((tx + 6, cur_y + 23), sub, fill=(175, 190, 210), font=f_sml)
            tile_im = _fit_tile(im, tile_sz)
            sheet.paste(tile_im, (tx, cur_y + cap_h))
            draw.rectangle([tx, cur_y + cap_h, tx + tile_sz - 1, cur_y + cap_h + tile_sz - 1], outline=(70, 76, 90), width=1)
        cur_y += tile_sz + cap_h + pad

    if legend_text:
        draw.text((pad, H - ftr_h + 4), legend_text, fill=(175, 185, 200), font=f_sml)

    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    # Save strictly < 600 KB
    for q in (86, 80, 74, 66):
        sheet.save(out_jpg, format="JPEG", quality=q, optimize=True, subsampling="4:2:0")
        if out_jpg.stat().st_size < 590_000:
            break
    return out_jpg
