"""Compose 1600 px wide gallery contact sheets, close-up sheets, and cut-away sheets (<= 600 KB JPEG).

Uses Pillow (PIL) only. All output writes go through `_safety.safe_file` / `fresh`.
"""
from __future__ import annotations

import os
import textwrap
from pathlib import Path
from typing import Any, Mapping, Sequence

from PIL import Image, ImageDraw, ImageFont

from _safety import fresh

SHEET_WIDTH = 1600
MAX_JPEG_BYTES = 590_000  # strict margin under 600 KB

BG_CANVAS = (242, 244, 248)
BG_HEADER = (26, 30, 38)
BG_COLHDR = (42, 48, 60)
BG_ROWHDR = (224, 228, 236)
BG_FOOTER = (250, 251, 253)
BG_ERROR = (48, 34, 38)
BG_NA = (232, 234, 238)
BORDER = (196, 202, 212)
TEXT_DARK = (20, 24, 30)
TEXT_MUTED = (76, 84, 96)
TEXT_LIGHT = (242, 245, 250)
TEXT_SUB = (188, 198, 214)
TEXT_ERR_HDR = (255, 130, 130)
TEXT_ERR_BODY = (238, 212, 216)
BADGE_OK = (32, 118, 66)
BADGE_WARN = (176, 102, 16)
BADGE_BAD = (184, 44, 48)


def _font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf")
        if bold
        else ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf")
    )
    for p in candidates:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _fmt_num(v: Any, fmt: str = ".4f", scale: float = 1.0, suffix: str = "") -> str:
    if v is None or v == "":
        return "-"
    try:
        f = float(v)
    except (ValueError, TypeError):
        return "-"
    if f != f:  # NaN
        return "-"
    return f"{f * scale:{fmt}}{suffix}"


def _fmt_int(v: Any) -> str:
    if v is None or v == "":
        return "-"
    try:
        return f"{int(float(v)):,}"
    except (ValueError, TypeError):
        return "-"


def _save_under_limit(canvas: Image.Image, out_jpg: Path, max_bytes: int = MAX_JPEG_BYTES) -> tuple[int, int]:
    """Save RGB JPEG strictly under `max_bytes`, returning `(bytes, quality)`."""
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    target = fresh(out_jpg)
    tmp = fresh(out_jpg.with_suffix(".jpg.part"))
    try:
        for q in (88, 84, 80, 76, 72, 68, 64, 58, 52, 46, 40):
            canvas.save(tmp, "JPEG", quality=q, optimize=True, subsampling=1)
            sz = tmp.stat().st_size
            if sz <= max_bytes:
                os.replace(tmp, target)
                return sz, q
        # Fallback: subsampling=2 and lower quality, keeping 1600 px width
        for q in (50, 42, 35, 28):
            canvas.save(tmp, "JPEG", quality=q, optimize=True, subsampling=2)
            sz = tmp.stat().st_size
            if sz <= max_bytes:
                os.replace(tmp, target)
                return sz, q
        # Last resort: gentle downscale
        w, h = canvas.size
        sz = tmp.stat().st_size
        sc = (max_bytes * 0.92 / max(sz, 1)) ** 0.5
        resized = canvas.resize((max(800, int(w * sc)), max(400, int(h * sc))), Image.Resampling.LANCZOS)
        resized.save(tmp, "JPEG", quality=62, optimize=True, subsampling=2)
        sz = tmp.stat().st_size
        os.replace(tmp, target)
        return sz, 62
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _fit_tile(img_path: Path | None, w: int, h: int) -> Image.Image | None:
    if img_path is None or not img_path.is_file():
        return None
    im = Image.open(img_path).convert("RGB")
    if im.size != (w, h):
        im = im.resize((w, h), Image.Resampling.LANCZOS)
    return im


def _draw_error_card(
    dr: ImageDraw.ImageDraw,
    x: int,
    y: int,
    w: int,
    h: int,
    status: str,
    reason: str,
    *,
    is_na: bool = False,
) -> None:
    bg = BG_NA if is_na else BG_ERROR
    dr.rectangle([x, y, x + w - 1, y + h - 1], fill=bg, outline=BORDER)
    f_hdr = _font(16, bold=True)
    f_body = _font(12)
    hdr_col = TEXT_MUTED if is_na else TEXT_ERR_HDR
    body_col = TEXT_MUTED if is_na else TEXT_ERR_BODY
    dr.text((x + 14, y + 18), status.upper(), fill=hdr_col, font=f_hdr)
    wrapped = textwrap.wrap(reason or "(no detail)", width=46)[:10]
    ty = y + 48
    for ln in wrapped:
        dr.text((x + 14, ty), ln, fill=body_col, font=f_body)
        ty += 17


def _topo_badge(row: Mapping[str, Any]) -> tuple[str, tuple[int, int, int]]:
    wt = str(row.get("watertight", "")).lower() == "true" or str(row.get("closed_manifold_info", "")).lower() == "true"
    mf = str(row.get("manifold", "")).lower() == "true"
    nm = row.get("nonmanifold_edges_info")
    try:
        nm_i = int(nm) if nm not in (None, "") else 0
    except ValueError:
        nm_i = 0
    if wt and mf and nm_i == 0:
        return "WT", BADGE_OK
    if mf and nm_i == 0:
        return "OPEN", BADGE_WARN
    return "NM", BADGE_BAD


def compose_contact_sheet(
    model_info: Mapping[str, Any],
    input_png: Path | None,
    arm_order: Sequence[tuple[str, str]],
    budget_cols: Sequence[tuple[str, int]],
    rows_by_key: Mapping[tuple[str, str], Mapping[str, Any]],
    png_by_key: Mapping[tuple[str, str], Path],
    out_jpg: Path,
) -> tuple[int, int]:
    """Build one 1600 px contact sheet: rows = arms, columns = Input + 3 budgets."""
    ncols = 1 + len(budget_cols)
    cell_w = SHEET_WIDTH // ncols  # 400 px
    img_h = 300
    foot_h = 40
    row_hdr_h = 24
    row_h = row_hdr_h + img_h + foot_h
    hdr_h = 62
    col_hdr_h = 28

    total_h = hdr_h + col_hdr_h + len(arm_order) * row_h
    canvas = Image.new("RGB", (SHEET_WIDTH, total_h), BG_CANVAS)
    dr = ImageDraw.Draw(canvas)

    f_title = _font(19, bold=True)
    f_sub = _font(12)
    f_col = _font(13, bold=True)
    f_row = _font(13, bold=True)
    f_cell_b = _font(12, bold=True)
    f_cell = _font(11)

    # Top title banner
    dr.rectangle([0, 0, SHEET_WIDTH, hdr_h], fill=BG_HEADER)
    title = f"{model_info['id']}   [{model_info['category']}]   —   Input: {int(model_info['input_tris']):,} tris"
    dr.text((14, 10), title, fill=TEXT_LIGHT, font=f_title)
    sub = (
        f"File: {model_info['rel_path']}  |  "
        f"comp={model_info.get('components', '?')}  bnd={model_info.get('boundary_edges', '?')}  "
        f"nm={model_info.get('nonmanifold_edges', '?')}  "
        f"hidden={_fmt_num(model_info.get('hidden_area_share'), '.1f', 100, '%')}  |  "
        f"budgets: " + ", ".join(f"{lbl}={b:,}" for lbl, b in budget_cols)
    )
    dr.text((14, 38), sub, fill=TEXT_SUB, font=f_sub)

    # Column header bar
    dr.rectangle([0, hdr_h, SHEET_WIDTH, hdr_h + col_hdr_h], fill=BG_COLHDR)
    col_titles = [f"Input ({int(model_info['input_tris']):,} tris)"] + [
        f"Budget {lbl} ({b:,} tris)" for lbl, b in budget_cols
    ]
    for ci, ctitle in enumerate(col_titles):
        dr.text((ci * cell_w + 12, hdr_h + 6), ctitle, fill=TEXT_LIGHT, font=f_col)
        if ci > 0:
            dr.line([(ci * cell_w, hdr_h), (ci * cell_w, hdr_h + col_hdr_h)], fill=(70, 78, 92))

    in_tile = _fit_tile(input_png, cell_w, img_h)

    y = hdr_h + col_hdr_h
    for arm_id, arm_label in arm_order:
        # Row header
        dr.rectangle([0, y, SHEET_WIDTH, y + row_hdr_h], fill=BG_ROWHDR)
        dr.line([(0, y), (SHEET_WIDTH, y)], fill=BORDER)

        # Summarize arm timing across budgets
        arm_rows = [rows_by_key.get((arm_id, lbl)) for lbl, _ in budget_cols]
        arm_rows_clean = [rows_by_key.get((arm_id, "unbudgeted"))] if arm_id == "clean" else []
        present = [r for r in (arm_rows + arm_rows_clean) if r is not None]
        walls = [float(r["wall_s"]) for r in present if r.get("wall_s") not in (None, "")]
        rsss = [float(r["peak_rss_mb"]) for r in present if r.get("peak_rss_mb") not in (None, "")]
        if arm_id in ("voxel", "quad", "quad-all") and walls:
            t_note = f"ladder wall={max(walls):.1f}s  peak={max(rsss) if rsss else 0:.0f} MB"
        elif walls:
            t_note = f"wall={' / '.join(f'{w:.1f}s' for w in walls)}  maxRSS={max(rsss) if rsss else 0:.0f} MB"
        else:
            t_note = ""
        dr.text((12, y + 4), f"{arm_label}", fill=TEXT_DARK, font=f_row)
        if t_note:
            dr.text((380, y + 5), t_note, fill=TEXT_MUTED, font=f_sub)

        cy = y + row_hdr_h

        # Col 0: Input reference tile
        if in_tile is not None:
            canvas.paste(in_tile, (0, cy))
        else:
            _draw_error_card(dr, 0, cy, cell_w, img_h, "MISSING INPUT RENDER", "input render unavailable")
        dr.rectangle([0, cy + img_h, cell_w - 1, cy + img_h + foot_h - 1], fill=BG_FOOTER, outline=BORDER)
        dr.text((8, cy + img_h + 4), f"Input: {int(model_info['input_tris']):,} tris", fill=TEXT_DARK, font=f_cell_b)
        in_wt = "WT" if model_info.get("closed_manifold") else ("OPEN" if int(model_info.get("nonmanifold_edges", 0)) == 0 else "NM")
        dr.text(
            (8, cy + img_h + 21),
            f"[{in_wt}] comp={model_info.get('components')} bnd={model_info.get('boundary_edges')} hid={_fmt_num(model_info.get('hidden_area_share'), '.1f', 100, '%')}",
            fill=TEXT_MUTED,
            font=f_cell,
        )
        dr.rectangle([0, cy, cell_w - 1, cy + img_h - 1], outline=BORDER)

        # Cols 1..3: budget outputs
        for bi, (blbl, btris) in enumerate(budget_cols):
            cx = (bi + 1) * cell_w
            if arm_id == "clean":
                if bi == 0:
                    row = rows_by_key.get((arm_id, "unbudgeted"))
                    tile_p = png_by_key.get((arm_id, "unbudgeted"))
                else:
                    _draw_error_card(
                        dr,
                        cx,
                        cy,
                        cell_w,
                        img_h + foot_h,
                        "N/A (UNBUDGETED)",
                        "builtin:clean (T210) strips hidden shells & fixes topology without a target face budget; see column 1.",
                        is_na=True,
                    )
                    continue
            else:
                row = rows_by_key.get((arm_id, blbl))
                tile_p = png_by_key.get((arm_id, blbl))

            if row is None:
                _draw_error_card(dr, cx, cy, cell_w, img_h + foot_h, "NOT RUN", "No record for this arm/budget.", is_na=True)
                continue

            status = str(row.get("status", ""))
            rc = str(row.get("rc", ""))
            if status != "ok" or rc not in ("0", ""):
                is_na = status == "skipped"
                reason = str(row.get("error") or status)
                _draw_error_card(dr, cx, cy, cell_w, img_h + foot_h, status or f"rc={rc}", reason, is_na=is_na)
                continue

            tile = _fit_tile(tile_p, cell_w, img_h)
            if tile is not None:
                canvas.paste(tile, (cx, cy))
                dr.rectangle([cx, cy, cx + cell_w - 1, cy + img_h - 1], outline=BORDER)
            else:
                _draw_error_card(dr, cx, cy, cell_w, img_h, "RENDER MISSING", str(row.get("mesh_path", "")))

            dr.rectangle([cx, cy + img_h, cx + cell_w - 1, cy + img_h + foot_h - 1], fill=BG_FOOTER, outline=BORDER)
            tris_out = row.get("tris_out")
            qshare = row.get("quad_share")
            if arm_id == "clean":
                line1 = f"{_fmt_int(tris_out)} tris (clean, no budget)"
            elif qshare not in (None, ""):
                pct = (float(tris_out) / max(btris, 1) * 100.0) if tris_out not in (None, "") else 0.0
                line1 = f"{_fmt_int(tris_out)} tris ({pct:.0f}%)  |  {_fmt_num(qshare, '.0f', 100, '%')} quads"
            else:
                pct = (float(tris_out) / max(btris, 1) * 100.0) if tris_out not in (None, "") else 0.0
                line1 = f"{_fmt_int(tris_out)} tris ({pct:.0f}% of {btris:,})"
            badge_txt, badge_col = _topo_badge(row)
            dr.text((cx + 8, cy + img_h + 4), line1, fill=TEXT_DARK, font=f_cell_b)
            dr.text((cx + cell_w - 46, cy + img_h + 4), f"[{badge_txt}]", fill=badge_col, font=f_cell_b)

            line2 = (
                f"mvis={_fmt_num(row.get('mean_vis'), '.4f')} "
                f"iou={_fmt_num(row.get('sil_iou_min'), '.3f')} "
                f"nd={_fmt_num(row.get('normal_dev_vis_deg'), '.1f')}° "
                f"hid={_fmt_num(row.get('hidden_area_share'), '.1f', 100, '%')}"
            )
            dr.text((cx + 8, cy + img_h + 21), line2, fill=TEXT_MUTED, font=f_cell)

        y += row_h

    return _save_under_limit(canvas, out_jpg)


def compose_special_sheet(
    title: str,
    subtitle: str,
    cells: Sequence[Mapping[str, Any]],
    out_jpg: Path,
    *,
    ncols: int = 4,
    img_h: int = 340,
) -> tuple[int, int]:
    """Compose a 1600 px close-up detail sheet or cut-away sheet (<= 600 KB JPEG)."""
    cell_w = SHEET_WIDTH // ncols
    foot_h = 54
    hdr_h = 62
    nrows = max(1, (len(cells) + ncols - 1) // ncols)
    total_h = hdr_h + nrows * (img_h + foot_h)

    canvas = Image.new("RGB", (SHEET_WIDTH, total_h), BG_CANVAS)
    dr = ImageDraw.Draw(canvas)

    f_title = _font(19, bold=True)
    f_sub = _font(12)
    f_cell_b = _font(13, bold=True)
    f_cell = _font(11)

    dr.rectangle([0, 0, SHEET_WIDTH, hdr_h], fill=BG_HEADER)
    dr.text((14, 10), title, fill=TEXT_LIGHT, font=f_title)
    dr.text((14, 38), subtitle, fill=TEXT_SUB, font=f_sub)

    for idx, cell in enumerate(cells):
        r = idx // ncols
        c = idx % ncols
        cx = c * cell_w
        cy = hdr_h + r * (img_h + foot_h)
        if cell.get("error_status"):
            _draw_error_card(
                dr,
                cx,
                cy,
                cell_w,
                img_h + foot_h,
                str(cell["error_status"]),
                str(cell.get("error_reason", "")),
                is_na=bool(cell.get("is_na")),
            )
            continue
        tile = _fit_tile(Path(cell["png"]) if cell.get("png") else None, cell_w, img_h)
        if tile is not None:
            canvas.paste(tile, (cx, cy))
            dr.rectangle([cx, cy, cx + cell_w - 1, cy + img_h - 1], outline=BORDER)
        else:
            _draw_error_card(dr, cx, cy, cell_w, img_h, "MISSING RENDER", str(cell.get("label", "")))
        dr.rectangle([cx, cy + img_h, cx + cell_w - 1, cy + img_h + foot_h - 1], fill=BG_FOOTER, outline=BORDER)
        dr.text((cx + 8, cy + img_h + 5), str(cell.get("line1", "")), fill=TEXT_DARK, font=f_cell_b)
        dr.text((cx + 8, cy + img_h + 23), str(cell.get("line2", "")), fill=TEXT_MUTED, font=f_cell)
        if cell.get("line3"):
            dr.text((cx + 8, cy + img_h + 37), str(cell.get("line3", "")), fill=TEXT_MUTED, font=f_cell)

    return _save_under_limit(canvas, out_jpg)
