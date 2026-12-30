"""Compose 1600 px wide FYM-T2 comparison & library overview sheets (< 600 KB JPEG) under out/template_v02/.

Sheet types:
  1. Per-accepted-model sheet (`compose_accepted_sheet`):
       [Input | Best Compliant Baseline | Template/Stitched b0 | b1 | b2]
     Shows whole-mesh bench-score, quad share, feature-loop alignment, and stitch/weld stats when stitched.
  2. Declined / OOD multi-model evidence sheet (`compose_declined_grid_sheet`):
       Up to 4 declined/OOD models per sheet showing wire-over-shaded input + top-3 ranked templates & exact gate/prefilter reasons.
  3. Template Library overview sheet (`compose_library_overview_sheet`):
       3x3 grid of all 9 templates (pure-quad LOD2 wire-over-shaded) with licence, source, LOD ladder, and committed KB.
"""
from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Any, Mapping, Sequence

from PIL import Image, ImageDraw

from compose_template_sheet import (
    BADGE_ACCEPT,
    BADGE_DECLINE,
    BG_CANVAS,
    BG_CARD,
    BG_DECLINE,
    BG_HEADER,
    BORDER,
    MAX_JPEG_BYTES,
    SHEET_WIDTH,
    TEXT_DARK,
    TEXT_LIGHT,
    TEXT_MUTED,
    TEXT_SUB,
    _fmt,
    _font,
    _load_tile,
    _save_jpeg_under_limit,
)

BADGE_STITCH = (26, 108, 138)


def compose_accepted_sheet(
    *,
    out_jpg: Path,
    model_id: str,
    role: str,
    input_tris: int,
    template_id: str,
    template_licence: str,
    stitched: bool,
    input_png: Path | None,
    best_baseline: Mapping[str, Any] | None,
    best_baseline_png: Path | None,
    arm_panels: Sequence[Mapping[str, Any]],
    gate_summary: Mapping[str, Any],
    loop_summary: Mapping[str, Any] | None = None,
    match_summary: Mapping[str, Any] | None = None,
) -> tuple[int, int]:
    pad = 12
    hdr_h = 82
    col_hdr_h = 28
    tile_w = (SHEET_WIDTH - pad * 6) // 5
    tile_h = tile_w
    footer_h = 132
    sheet_h = hdr_h + pad + col_hdr_h + tile_h + footer_h + pad

    canvas = Image.new("RGB", (SHEET_WIDTH, sheet_h), BG_CANVAS)
    dr = ImageDraw.Draw(canvas)

    dr.rectangle([0, 0, SHEET_WIDTH, hdr_h], fill=BG_HEADER)
    f_title = _font(20, bold=True)
    f_sub = _font(12)
    f_badge = _font(12, bold=True)
    f_col = _font(12, bold=True)
    f_stat = _font(11)
    f_stat_b = _font(11, bold=True)

    dr.text((16, 10), f"FYM-T2  |  {model_id}  ({role})", fill=TEXT_LIGHT, font=f_title)

    unexp = gate_summary.get("unexplained_input_share")
    unexp_txt = f"unexp={_fmt(unexp, '.1f', 100, '%')}" if unexp is not None else ""
    pref = ""
    if match_summary:
        pref = f"  |  prefilter={match_summary.get('candidates_after_prefilter')}/{match_summary.get('candidates_total')}"
    loop_txt = ""
    if loop_summary and loop_summary.get("loops_median_pct_diag_in") is not None:
        loop_txt = (
            f"  |  loops->crease={loop_summary['loops_median_pct_diag_in']:.2f}% diag "
            f"(null {loop_summary.get('null_uniform_median_pct_diag_in', 0):.2f}%, "
            f"{loop_summary.get('crease_enrichment_ratio', 0):.2f}x)"
        )
    sub1 = f"input={input_tris:,}T  |  chosen={template_id} ({template_licence})  |  {unexp_txt}{pref}{loop_txt}"
    dr.text((16, 39), sub1[:175], fill=TEXT_SUB, font=f_sub)

    g_line = (
        f"Gate evidence: pCov={_fmt(gate_summary.get('param_core_cov'), '.2f')} "
        f"fCov={_fmt(gate_summary.get('final_core_cov'), '.2f')} "
        f"fMed={_fmt(gate_summary.get('final_core_med'))} "
        f"fN={_fmt(gate_summary.get('normal_cos_med'), '.2f')} "
        f"str95={_fmt(gate_summary.get('edge_stretch_p95'), '.2f')} "
        f"mgn={_fmt(gate_summary.get('start_margin'), '.2f')}"
    )
    if gate_summary.get("mirrored"):
        g_line += "  [chiral-mirrored]"
    dr.text((16, 58), g_line[:175], fill=(168, 212, 186), font=f_sub)

    badge_txt = f"ACCEPT+STITCH: {template_id.upper()}" if stitched else f"ACCEPT: {template_id.upper()}"
    badge_col = BADGE_STITCH if stitched else BADGE_ACCEPT
    bw = int(dr.textlength(badge_txt, font=f_badge)) + 22
    bx = SHEET_WIDTH - bw - 16
    dr.rounded_rectangle([bx, 14, bx + bw, 44], radius=6, fill=badge_col)
    dr.text((bx + 11, 22), badge_txt, fill=(255, 255, 255), font=f_badge)

    y_col = hdr_h + pad
    y_img = y_col + col_hdr_h
    y_ftr = y_img + tile_h

    def draw_panel(col_i: int, header_txt: str, img_path: Path | None, lines: list[tuple[str, bool]]) -> None:
        x = pad + col_i * (tile_w + pad)
        dr.rectangle([x, y_col, x + tile_w, y_col + col_hdr_h], fill=(42, 48, 60))
        dr.text((x + 8, y_col + 6), header_txt[:38], fill=TEXT_LIGHT, font=f_col)
        im = _load_tile(img_path, tile_w, tile_h)
        canvas.paste(im, (x, y_img))
        dr.rectangle([x, y_img, x + tile_w, y_ftr + footer_h], outline=BORDER)
        dr.rectangle([x + 1, y_ftr, x + tile_w - 1, y_ftr + footer_h - 1], fill=BG_CARD)
        ty = y_ftr + 6
        for text, is_bold in lines[:8]:
            dr.text((x + 7, ty), text[:45], fill=TEXT_DARK if is_bold else TEXT_MUTED, font=f_stat_b if is_bold else f_stat)
            ty += 15

    in_lines = [
        (f"Input: {input_tris:,} tris", True),
        (f"Role: {role}", False),
        (f"Explained: {_fmt(gate_summary.get('input_explained_share'), '.1f', 100, '%')}", False),
        (f"Unexplained: {_fmt(unexp, '.1f', 100, '%')}", False),
        ("Mode: Stitched partial" if stitched else "Mode: Full template", True),
        ("Wire over flat clay shading", False),
    ]
    draw_panel(0, "INPUT MESH", input_png, in_lines)

    if best_baseline:
        bl_name = str(best_baseline.get("arm", "baseline"))
        bl_tris = int(best_baseline.get("tris_out", 0))
        bl_lines = [
            (f"{bl_name} @ {bl_tris:,}T", True),
            (f"mvis={_fmt(best_baseline.get('mean_vis'))}  haus={_fmt(best_baseline.get('haus_vis'))}", False),
            (f"sil_iou={_fmt(best_baseline.get('sil_iou_min'), '.3f')}  ndev={_fmt(best_baseline.get('normal_dev_vis_deg'), '.1f', 1.0, '°')}", False),
            (f"quad%={_fmt(best_baseline.get('quad_share'), '.0f', 100, '%')}  time={_fmt(best_baseline.get('wall_s'), '.1f', 1.0, 's')}", False),
            (f"budget={int(best_baseline.get('budget_tris', 0)):,}T", False),
        ]
        draw_panel(1, f"BEST BASELINE ({bl_name})", best_baseline_png, bl_lines)
    else:
        draw_panel(1, "BEST BASELINE", None, [("No baseline", True)])

    for pi in range(3):
        if pi < len(arm_panels):
            tp = arm_panels[pi]
            lod_lbl = tp.get("lod_name", f"LOD{pi}")
            q_n = int(tp.get("quads_out", 0))
            t_out = int(tp.get("tris_out", 0))
            is_st = bool(tp.get("stitched", False))
            tag = "STITCHED" if is_st else "TEMPLATE"
            lines = [
                (f"{lod_lbl}: {q_n:,}Q / {t_out:,}T eq", True),
                (f"mvis={_fmt(tp.get('mean_vis'))}  haus={_fmt(tp.get('haus_vis'))}", False),
                (f"sil_iou={_fmt(tp.get('sil_iou_min'), '.3f')}  ndev={_fmt(tp.get('normal_dev_vis_deg'), '.1f', 1.0, '°')}", False),
                (f"quad%={_fmt(tp.get('quad_share'), '.0f', 100, '%')}  time={_fmt(tp.get('wall_s'), '.1f', 1.0, 's')}", False),
            ]
            if is_st:
                lines.append((f"rem: {str(tp.get('remainder_tool', ''))[:32]}", False))
                lines.append((
                    f"weld: gap={_fmt(tp.get('post_weld_gap_max_rel'), '.4f')} "
                    f"Tj={tp.get('t_junctions', '-')} flip={tp.get('flipped_faces', '-')}",
                    False,
                ))
                lines.append((f"pre_gap={_fmt(tp.get('pre_weld_gap_median_rel'), '.4f')} nm={tp.get('seam_nm_edges', 0)}", False))
            else:
                lines.append((f"budget={int(tp.get('budget_tris', 0)):,}T (pure quads)", False))
            draw_panel(2 + pi, f"{tag} {lod_lbl} (b={int(tp.get('budget_tris', 0)):,})", tp.get("png"), lines)
        else:
            draw_panel(2 + pi, f"TEMPLATE b{pi}", None, [("(not emitted)", False)])

    return _save_jpeg_under_limit(canvas, out_jpg, MAX_JPEG_BYTES)


def compose_declined_grid_sheet(
    *,
    out_jpg: Path,
    title: str,
    subtitle: str,
    items: Sequence[Mapping[str, Any]],
) -> tuple[int, int]:
    """2x2 grid showing up to 4 declined/OOD models with wire-over-shaded input + top-3 ranked gate evidence."""
    pad = 12
    hdr_h = 64
    cols = 2
    rows = max(1, (len(items) + 1) // 2)
    cell_w = (SHEET_WIDTH - pad * 3) // 2
    img_sz = 230
    cell_h = img_sz + 36
    sheet_h = hdr_h + pad + rows * (cell_h + pad)

    canvas = Image.new("RGB", (SHEET_WIDTH, sheet_h), BG_CANVAS)
    dr = ImageDraw.Draw(canvas)
    dr.rectangle([0, 0, SHEET_WIDTH, hdr_h], fill=BG_HEADER)
    dr.text((16, 10), f"FYM-T2  |  {title}", fill=TEXT_LIGHT, font=_font(20, bold=True))
    dr.text((16, 38), subtitle[:165], fill=TEXT_SUB, font=_font(12))

    f_hdr = _font(13, bold=True)
    f_b = _font(11, bold=True)
    f_t = _font(11)

    for idx, it in enumerate(items):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (cell_w + pad)
        y0 = hdr_h + pad + r * (cell_h + pad)
        dr.rectangle([x0, y0, x0 + cell_w, y0 + cell_h], fill=BG_CARD, outline=BORDER)
        dr.rectangle([x0, y0, x0 + cell_w, y0 + 28], fill=(92, 34, 40))
        dr.text((x0 + 8, y0 + 6), f"{it['model_id']}  ({it['role']})  - DECLINED", fill=TEXT_LIGHT, font=f_hdr)

        im = _load_tile(it.get("input_png"), img_sz, img_sz)
        canvas.paste(im, (x0 + 4, y0 + 32))

        tx = x0 + img_sz + 14
        ty = y0 + 36
        d = it.get("descriptor", {})
        dr.text(
            (tx, ty),
            f"F={d.get('n_faces', 0):,} comps={d.get('components', 0)} bnd={_fmt(d.get('boundary_edge_share'), '.3f')} "
            f"pca=({_fmt(d.get('pca_ratio_2'), '.2f')},{_fmt(d.get('pca_ratio_3'), '.2f')})",
            fill=TEXT_DARK,
            font=f_b,
        )
        ty += 18
        dr.text(
            (tx, ty),
            f"Passed prefilter: {it.get('after_prefilter', 0)}/{it.get('total_templates', 9)}  |  wall={_fmt(it.get('wall_s'), '.1f', 1.0, 's')}",
            fill=TEXT_MUTED,
            font=f_t,
        )
        ty += 20
        for rk in it.get("top_ranking", [])[:4]:
            tid = rk["template_id"]
            if not rk["prefilter_passed"]:
                line = f"#{rk['rank']} {tid}: PREFILTER ({'; '.join(rk['prefilter_reasons'][:2])})"
                col = TEXT_MUTED
            else:
                m = rk.get("metrics", {})
                fail = "; ".join(rk.get("decline_reasons", [])[:2])
                line = (
                    f"#{rk['rank']} {tid} ({rk['gates_passed']}/{rk['gates_total']}): "
                    f"fCov={_fmt(m.get('final_core_cov'), '.2f')} fMed={_fmt(m.get('final_core_med'))} "
                    f"FAIL: {fail}"
                )
                col = (150, 32, 38)
            for wl in textwrap.wrap(line, width=74)[:2]:
                if ty < y0 + cell_h - 14:
                    dr.text((tx, ty), wl, fill=col, font=f_t)
                    ty += 14
            ty += 4

    return _save_jpeg_under_limit(canvas, out_jpg, MAX_JPEG_BYTES)


def compose_library_overview_sheet(
    *,
    out_jpg: Path,
    entries: Sequence[Mapping[str, Any]],
) -> tuple[int, int]:
    """3x3 contact sheet of all 9 committed templates showing pure-quad LOD2, licence, source, and sizes."""
    pad = 12
    hdr_h = 66
    cols = 3
    rows = max(1, (len(entries) + cols - 1) // cols)
    tile_w = (SHEET_WIDTH - pad * (cols + 1)) // cols
    img_h = 280
    ftr_h = 74
    cell_h = 26 + img_h + ftr_h
    sheet_h = hdr_h + pad + rows * (cell_h + pad)

    canvas = Image.new("RGB", (SHEET_WIDTH, sheet_h), BG_CANVAS)
    dr = ImageDraw.Draw(canvas)
    dr.rectangle([0, 0, SHEET_WIDTH, hdr_h], fill=BG_HEADER)
    dr.text((16, 10), "FYM-T2  |  Open Pure-Quad Template Library v0 (9 Classes, 0 Neural Nets)", fill=TEXT_LIGHT, font=_font(20, bold=True))
    dr.text((16, 39), "Every template: 100% pure manifold quads (nm=0), 3 LODs (nearest-vertex lineage), verified MIT/CC0-1.0 licence, < 2 MB committed", fill=TEXT_SUB, font=_font(12))

    f_col = _font(13, bold=True)
    f_b = _font(11, bold=True)
    f_t = _font(11)

    for idx, e in enumerate(entries):
        r, c = idx // cols, idx % cols
        x0 = pad + c * (tile_w + pad)
        y0 = hdr_h + pad + r * (cell_h + pad)
        dr.rectangle([x0, y0, x0 + tile_w, y0 + 26], fill=(38, 46, 58))
        dr.text((x0 + 8, y0 + 5), f"{e['id']}  [{e['licence']}]", fill=TEXT_LIGHT, font=f_col)
        im = _load_tile(e.get("png"), tile_w, img_h)
        canvas.paste(im, (x0, y0 + 26))
        dr.rectangle([x0, y0 + 26, x0 + tile_w, y0 + cell_h], outline=BORDER)
        dr.rectangle([x0 + 1, y0 + 26 + img_h, x0 + tile_w - 1, y0 + cell_h - 1], fill=BG_CARD)
        ty = y0 + 26 + img_h + 6
        lods_s = " / ".join(f"{q:,}Q" for _, q in e["lods"])
        dr.text((x0 + 8, ty), f"LODs: {lods_s}   ({e['committed_bytes']/1024:.0f} KB committed)", fill=TEXT_DARK, font=f_b)
        ty += 16
        dr.text((x0 + 8, ty), f"Source: {str(e['source'])[:68]}", fill=TEXT_MUTED, font=f_t)
        ty += 15
        dr.text((x0 + 8, ty), f"Fit: {e['fit_mode']}  |  Sym: {e['sym']}  |  Loops: {e['n_loops']}", fill=TEXT_MUTED, font=f_t)
        ty += 15
        dr.text((x0 + 8, ty), f"Storage: {e['storage']}", fill=(28, 110, 68), font=f_t)

    return _save_jpeg_under_limit(canvas, out_jpg, MAX_JPEG_BYTES)
