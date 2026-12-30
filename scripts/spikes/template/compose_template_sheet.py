"""Compose 1600 px wide FYM-T1 comparison sheets (<= 600 KB JPEG) under out/template_v01/.

Layout per model:
  Header bar: model id, category, verdict badge (ACCEPTED / DECLINED), gate & loop summary.
  5 panels: [Input | Best Baseline | Template LOD0 | Template LOD1 | Template LOD2]
  On declined models (negatives / draped stress tests):
    [Input | Best Baseline (mid budget) | DECLINED Gate Evidence Panel (3-wide)]
"""
from __future__ import annotations

import os
import textwrap
from pathlib import Path
from typing import Any, Mapping, Sequence

from PIL import Image, ImageDraw, ImageFont

from common import assert_safe_output_path

SHEET_WIDTH = 1600
MAX_JPEG_BYTES = 585_000  # strictly < 600 KB

BG_CANVAS = (242, 244, 248)
BG_HEADER = (24, 29, 38)
BG_CARD = (252, 253, 255)
BG_DECLINE = (46, 32, 36)
BORDER = (194, 200, 212)
TEXT_DARK = (20, 24, 32)
TEXT_MUTED = (76, 84, 98)
TEXT_LIGHT = (242, 245, 250)
TEXT_SUB = (188, 198, 214)
BADGE_ACCEPT = (28, 124, 68)
BADGE_DECLINE = (176, 44, 52)
BADGE_SYNTH = (172, 102, 18)


def _font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    cands = (
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf")
        if bold
        else ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf")
    )
    for p in cands:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _fmt(v: Any, spec: str = ".4f", scale: float = 1.0, suffix: str = "") -> str:
    if v is None or v == "":
        return "-"
    try:
        f = float(v)
    except (ValueError, TypeError):
        return "-"
    if f != f:
        return "-"
    return f"{f * scale:{spec}}{suffix}"


def _save_jpeg_under_limit(img: Image.Image, dst: Path, max_bytes: int = MAX_JPEG_BYTES) -> tuple[int, int]:
    dst = assert_safe_output_path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".jpg.part")
    try:
        for q in (88, 84, 80, 76, 72, 66, 60, 54, 46, 38):
            img.save(tmp, "JPEG", quality=q, optimize=True, subsampling=1)
            sz = tmp.stat().st_size
            if sz <= max_bytes:
                os.replace(tmp, dst)
                return sz, q
        for q in (48, 40, 32):
            img.save(tmp, "JPEG", quality=q, optimize=True, subsampling=2)
            sz = tmp.stat().st_size
            if sz <= max_bytes:
                os.replace(tmp, dst)
                return sz, q
        w, h = img.size
        sc = (max_bytes * 0.90 / max(tmp.stat().st_size, 1)) ** 0.5
        small = img.resize((max(900, int(w * sc)), max(350, int(h * sc))), Image.Resampling.LANCZOS)
        small.save(tmp, "JPEG", quality=60, optimize=True, subsampling=2)
        sz = tmp.stat().st_size
        os.replace(tmp, dst)
        return sz, 60
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _load_tile(path: Path | None, w: int, h: int) -> Image.Image:
    if path is not None and path.is_file():
        im = Image.open(path).convert("RGB")
        if im.size != (w, h):
            im = im.resize((w, h), Image.Resampling.LANCZOS)
        return im
    im = Image.new("RGB", (w, h), (232, 235, 240))
    dr = ImageDraw.Draw(im)
    dr.text((16, h // 2 - 8), "(render unavailable)", fill=TEXT_MUTED, font=_font(14))
    return im


def compose_model_sheet(
    *,
    out_jpg: Path,
    model_id: str,
    role: str,
    input_tris: int,
    accepted: bool,
    template_kind: str | None,
    input_png: Path | None,
    best_baseline: Mapping[str, Any] | None,
    best_baseline_png: Path | None,
    template_panels: Sequence[Mapping[str, Any]],
    gate_summary: Mapping[str, Any],
    loop_summary: Mapping[str, Any] | None = None,
) -> tuple[int, int]:
    """Build 5-panel comparison sheet and save as JPEG strictly < 600 KB."""
    pad = 12
    hdr_h = 74
    col_hdr_h = 28
    tile_w = (SHEET_WIDTH - pad * 6) // 5  # 305 px each
    tile_h = tile_w
    footer_h = 114
    sheet_h = hdr_h + pad + col_hdr_h + tile_h + footer_h + pad

    canvas = Image.new("RGB", (SHEET_WIDTH, sheet_h), BG_CANVAS)
    dr = ImageDraw.Draw(canvas)

    # Header bar
    dr.rectangle([0, 0, SHEET_WIDTH, hdr_h], fill=BG_HEADER)
    f_title = _font(21, bold=True)
    f_sub = _font(13)
    f_badge = _font(13, bold=True)
    f_col = _font(13, bold=True)
    f_stat = _font(11)
    f_stat_b = _font(11, bold=True)

    title = f"FYM-T1  |  {model_id}  ({role})"
    dr.text((16, 12), title, fill=TEXT_LIGHT, font=f_title)

    if accepted:
        unexp = gate_summary.get("unexplained_input_share")
        unexp_txt = f"unexplained={_fmt(unexp, '.1f', 100, '%')} (-> ordinary recipes)" if unexp is not None else ""
        loop_txt = ""
        if loop_summary and loop_summary.get("loops_median_pct_diag_in") is not None:
            loop_txt = (
                f"  |  feature loops->crease: {loop_summary['loops_median_pct_diag_in']:.2f}% diag "
                f"(null {loop_summary.get('null_uniform_median_pct_diag_in', 0):.2f}%, "
                f"ratio {loop_summary.get('crease_enrichment_ratio', 0):.2f}x)"
            )
        sub_line = f"input={input_tris:,} tris  |  template={template_kind}  |  {unexp_txt}{loop_txt}"
    else:
        sub_line = f"input={input_tris:,} tris  |  DECLINED by fidelity + start-margin gate (route to ordinary recipes)"
    dr.text((16, 44), sub_line[:165], fill=TEXT_SUB, font=f_sub)

    # Verdict badge on top right
    badge_txt = f"ACCEPTED: {template_kind.upper()}" if accepted and template_kind else "DECLINED: NOT HEAD/BODY"
    badge_col = BADGE_ACCEPT if accepted else BADGE_DECLINE
    bw = int(dr.textlength(badge_txt, font=f_badge)) + 24
    bx = SHEET_WIDTH - bw - 16
    dr.rounded_rectangle([bx, 16, bx + bw, 46], radius=6, fill=badge_col)
    dr.text((bx + 12, 23), badge_txt, fill=(255, 255, 255), font=f_badge)

    y_col = hdr_h + pad
    y_img = y_col + col_hdr_h
    y_ftr = y_img + tile_h

    def draw_panel(col_i: int, header_txt: str, img_path: Path | None, lines: list[tuple[str, bool]]) -> None:
        x = pad + col_i * (tile_w + pad)
        dr.rectangle([x, y_col, x + tile_w, y_col + col_hdr_h], fill=(42, 48, 60))
        dr.text((x + 8, y_col + 6), header_txt[:36], fill=TEXT_LIGHT, font=f_col)
        im = _load_tile(img_path, tile_w, tile_h)
        canvas.paste(im, (x, y_img))
        dr.rectangle([x, y_img, x + tile_w, y_ftr + footer_h], outline=BORDER)
        dr.rectangle([x + 1, y_ftr, x + tile_w - 1, y_ftr + footer_h - 1], fill=BG_CARD)
        ty = y_ftr + 6
        for text, is_bold in lines[:7]:
            dr.text((x + 8, ty), text[:44], fill=TEXT_DARK if is_bold else TEXT_MUTED, font=f_stat_b if is_bold else f_stat)
            ty += 15

    # Panel 0: Input
    in_lines = [
        (f"Faces: {input_tris:,} tris", True),
        (f"Role: {role}", False),
        (f"Unexplained share: {_fmt(gate_summary.get('unexplained_input_share'), '.1f', 100, '%')}" if accepted else "Gate: DECLINED", False),
        ("Wire over flat clay shading", False),
    ]
    draw_panel(0, "INPUT MESH", input_png, in_lines)

    # Panel 1: Best Baseline
    if best_baseline:
        bl_name = str(best_baseline.get("arm", "baseline"))
        bl_tris = best_baseline.get("tris_out", best_baseline.get("tris_equiv", 0))
        bl_lines = [
            (f"{bl_name} @ {int(bl_tris):,} tris", True),
            (f"mvis={_fmt(best_baseline.get('mean_vis'))}  haus={_fmt(best_baseline.get('haus_vis'))}", False),
            (f"sil_iou={_fmt(best_baseline.get('sil_iou_min'), '.3f')}  ndev={_fmt(best_baseline.get('normal_dev_vis_deg'), '.1f', 1.0, '°')}", False),
            (f"quad%={_fmt(best_baseline.get('quad_share'), '.0f', 100, '%')}  time={_fmt(best_baseline.get('wall_s'), '.1f', 1.0, 's')}", False),
            (f"budget={int(best_baseline.get('budget_tris', 0)):,} tris", False),
        ]
        draw_panel(1, f"BEST BASELINE ({bl_name})", best_baseline_png, bl_lines)
    else:
        draw_panel(1, "BEST BASELINE", None, [("No baseline available", True)])

    if accepted and len(template_panels) >= 1:
        for pi in range(3):
            if pi < len(template_panels):
                tp = template_panels[pi]
                lod_lbl = tp.get("lod_name", f"LOD{pi}")
                q_n = int(tp.get("quads", 0))
                t_eq = int(tp.get("tris_equiv", 2 * q_n))
                trim_tag = " [trim]" if tp.get("was_trimmed") else ""
                lines = [
                    (f"{lod_lbl}{trim_tag}: {q_n:,}Q ({t_eq:,}T)", True),
                    (f"mvis={_fmt(tp.get('mean_vis'))}  haus={_fmt(tp.get('haus_vis'))}", False),
                    (f"sil_iou={_fmt(tp.get('sil_iou_min'), '.3f')}  ndev={_fmt(tp.get('normal_dev_vis_deg'), '.1f', 1.0, '°')}", False),
                    (f"quad%={_fmt(tp.get('quad_share', 1.0), '.0f', 100, '%')}  time={_fmt(tp.get('wall_s'), '.1f', 1.0, 's')}", False),
                    (f"pCov={_fmt(gate_summary.get('param_core_cov'), '.2f')} fCov={_fmt(gate_summary.get('final_core_cov'), '.2f')} str={_fmt(gate_summary.get('edge_stretch_p95'), '.2f')}", False),
                    (
                        f"mgn={_fmt(gate_summary.get('start_margin'), '.2f')} "
                        + (
                            f"sym85={_fmt(gate_summary.get('local_sym_p85'), '.3f')} nm={_fmt(gate_summary.get('nose_mth_ratio'), '+.2f')}"
                            if "local_sym_p85" in gate_summary
                            else f"exp={_fmt(gate_summary.get('input_explained_share'), '.0f', 100, '%')}"
                        ),
                        False,
                    ),
                ]
                draw_panel(2 + pi, f"TEMPLATE {lod_lbl} (b={int(tp.get('budget_tris', 0)):,})", tp.get("png"), lines)
            else:
                draw_panel(2 + pi, f"TEMPLATE LOD{pi}", None, [("(not emitted)", False)])
    else:
        # 3-panel wide DECLINED evidence card
        x0 = pad + 2 * (tile_w + pad)
        w3 = tile_w * 3 + pad * 2
        dr.rectangle([x0, y_col, x0 + w3, y_col + col_hdr_h], fill=(96, 32, 38))
        dr.text((x0 + 10, y_col + 6), "TEMPLATE GATE: DECLINED (BOTH HEAD & BODY REJECTED)", fill=TEXT_LIGHT, font=f_col)
        dr.rectangle([x0, y_img, x0 + w3, y_ftr + footer_h], fill=BG_DECLINE, outline=BORDER)

        f_dhdr = _font(16, bold=True)
        f_dbody = _font(13)
        ty = y_img + 18
        dr.text((x0 + 18, ty), "Result: DECLINED — not a human head / not a human body", fill=(255, 165, 165), font=f_dhdr)
        ty += 32
        attempts = gate_summary.get("attempts", {})
        for kind in ("head", "body"):
            att = attempts.get(kind)
            if not att:
                continue
            m = att.get("metrics", {})
            rs = att.get("decline_reasons", [])
            dr.text((x0 + 18, ty), f"[{kind.upper()} template attempt]", fill=(255, 220, 175), font=_font(14, bold=True))
            ty += 22
            rel_s = f"  relief={m['face_relief_corr']:+.2f}" if "face_relief_corr" in m else ""
            metric_line = (
                f"pCov={_fmt(m.get('param_core_cov'), '.2f')}  pMed={_fmt(m.get('param_core_med'))}  "
                f"pN={_fmt(m.get('param_normal_cos_med'), '.2f')}  |  "
                f"fCov={_fmt(m.get('final_core_cov'), '.2f')}  fMed={_fmt(m.get('final_core_med'))}  "
                f"fN={_fmt(m.get('normal_cos_med'), '.2f')}  stretch={_fmt(m.get('edge_stretch_p95'), '.2f')}  "
                f"margin={_fmt(m.get('start_margin'), '.2f')}  exp={_fmt(m.get('input_explained_share'), '.2f')}{rel_s}"
            )
            for ln in textwrap.wrap(metric_line, width=96):
                dr.text((x0 + 26, ty), ln, fill=(230, 232, 238), font=f_dbody)
                ty += 18
            fail_line = "Failed gates: " + ("; ".join(rs) if rs else "(none)")
            for ln in textwrap.wrap(fail_line, width=96)[:4]:
                dr.text((x0 + 26, ty), ln, fill=(255, 145, 145), font=f_dbody)
                ty += 18
            ty += 14

    return _save_jpeg_under_limit(canvas, out_jpg)
