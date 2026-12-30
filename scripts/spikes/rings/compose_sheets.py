"""Compose 4-panel FYM-K1 visual comparison sheets (<= 600 KB JPEG) under out/rings_v01/."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


MAX_JPEG_BYTES = 580_000  # strict margin below 600 KB


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    paths = (
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf")
        if bold
        else ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf")
    )
    for p in paths:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _placeholder_tile(size: int, title: str, subtitle_lines: list[str], bg: tuple[int, int, int]) -> Image.Image:
    im = Image.new("RGB", (size, size), bg)
    dr = ImageDraw.Draw(im)
    f_big = _font(28, bold=True)
    f_sm = _font(15, bold=False)
    tw = dr.textlength(title, font=f_big)
    dr.text(((size - tw) / 2, size * 0.36), title, fill=(255, 220, 220), font=f_big)
    y = int(size * 0.48)
    for ln in subtitle_lines:
        w = dr.textlength(ln, font=f_sm)
        dr.text(((size - w) / 2, y), ln, fill=(230, 232, 238), font=f_sm)
        y += 22
    return im


def _save_jpeg_under_limit(img: Image.Image, out_path: Path, max_bytes: int = MAX_JPEG_BYTES) -> tuple[int, int]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".jpg.part")
    for q in (88, 84, 80, 76, 72, 66, 60, 52, 44):
        img.save(tmp, "JPEG", quality=q, optimize=True, subsampling=1)
        sz = tmp.stat().st_size
        if sz <= max_bytes:
            os.replace(tmp, out_path)
            return sz, q
    for q in (50, 42, 34):
        img.save(tmp, "JPEG", quality=q, optimize=True, subsampling=2)
        sz = tmp.stat().st_size
        if sz <= max_bytes:
            os.replace(tmp, out_path)
            return sz, q
    os.replace(tmp, out_path)
    return out_path.stat().st_size, 34


def compose_model_sheet(
    model_name: str,
    model_row: dict[str, Any],
    tile_paths: dict[str, str | None],
    out_jpg: Path,
    tile_size: int = 440,
) -> dict[str, Any]:
    """Compose a 1x4 sheet: Input+Landmarks | Rings+Spokes+Poles | Ring Quad Mesh | Blender QuadriFlow."""
    pad = 12
    hdr_h = 62
    col_h = 30
    ftr_h = 74
    W = 4 * tile_size + 5 * pad
    H = hdr_h + col_h + tile_size + ftr_h + 2 * pad

    canvas = Image.new("RGB", (W, H), (240, 243, 248))
    dr = ImageDraw.Draw(canvas)

    # Top title banner
    dr.rectangle([0, 0, W, hdr_h], fill=(24, 29, 38))
    accepted = bool(model_row["accepted"])
    badge_col = (30, 128, 72) if accepted else (182, 48, 52)
    badge_txt = "ACCEPT" if accepted else "DECLINE"
    f_hdr = _font(22, bold=True)
    f_sub = _font(13, bold=False)
    f_col = _font(14, bold=True)
    f_ftr = _font(12, bold=False)
    f_ftr_b = _font(12, bold=True)

    title = f"FYM-K1 Ring Landmarks: {model_name}  [{model_row['role']}]"
    dr.text((pad, 10), title, fill=(244, 247, 252), font=f_hdr)

    sym = model_row["symmetry"]
    gt_sc = model_row["per_field_gt"]["fused"]
    sub = (
        f"Input: {model_row['faces_raw']:,} tris (work {model_row['faces_work']:,}) | "
        f"Sym asym_med={sym['asym_med']:.4f} | "
        f"Fused landmarks: {gt_sc['n_det']} det, {gt_sc['found']}/{gt_sc['n_gt']} GT found, "
        f"{gt_sc['spurious']} spur | Stab<=2% T1/T2: "
        f"{model_row['stability']['fused']['stab2_T1']:.0%}/{model_row['stability']['fused']['stab2_T2']:.0%}"
    )
    dr.text((pad, 38), sub, fill=(186, 198, 214), font=f_sub)

    # Status badge on right
    bw = 112
    dr.rounded_rectangle([W - bw - pad, 14, W - pad, 48], radius=6, fill=badge_col)
    btw = dr.textlength(badge_txt, font=_font(16, bold=True))
    dr.text((W - bw - pad + (bw - btw) / 2, 22), badge_txt, fill=(255, 255, 255), font=_font(16, bold=True))

    panels = [
        ("landmarks", "1. Input + Landmarks (cyan=sock, org=prot)"),
        ("rings", "2. Rings + Spokes + Poles (Morse saddles)"),
        ("rings_mesh", "3. Ring-Landmarks Quad Mesh (B=5k)"),
        ("quadriflow_mesh", "4. Blender QuadriFlow (B=5k / 2.5k Q)"),
    ]

    # Build per-panel footer lines
    footers: dict[str, list[str]] = {}
    if accepted:
        lms = model_row["landmarks"]
        n_s = sum(1 for l in lms if l["kind"] == "socket")
        n_p = sum(1 for l in lms if l["kind"] == "protrusion")
        n_pair = sum(1 for l in lms if l["symmetry_role"] == "paired")
        footers["landmarks"] = [
            f"Detected: K={len(lms)} ({n_s} sock, {n_p} prot; {n_pair} paired)",
            f"GT recall: {gt_sc['found']}/{gt_sc['n_gt']} (err={gt_sc['mean_err'] or '-'})",
            f"Curv/Vis/SDF/Geo: {model_row['per_field_gt']['ms_mean_curv']['found']}/"
            f"{model_row['per_field_gt']['vis_ao']['found']}/"
            f"{model_row['per_field_gt']['sdf']['found']}/"
            f"{model_row['per_field_gt']['geo_centroid']['found']} of {gt_sc['n_gt']}",
        ]
        enc = model_row["encirclement"]
        ls = model_row["layout_summary"]
        footers["rings"] = [
            f"Encircled: {enc['n_encircled']}/{enc['n_landmarks']} (rim err={enc['mean_rim_dist_err_norm']:.4f})",
            f"Morse saddles: {ls['n_saddles']} | Open sink: {ls['is_open_sink']}",
            f"Layout sym med/p90: {ls['layout_sym_med_norm']:.4f} / {ls['layout_sym_p90_norm']:.4f}",
        ]
        rm = model_row["arms"]["rings_quad"]
        footers["rings_mesh"] = [
            f"Q={rm['quads']:,} (qs={rm['quad_share']:.0%}) | SJ={rm['sj_mean']:.3f} (neg={rm['sj_neg_count']})",
            f"Poles: {rm['irregular_interior']} ({rm['irregular_share']*100:.1f}%) | bnd={rm['boundary_edges']} nm={rm['nonmanifold_edges']}",
            f"mvis={rm['mean_vis']:.4f} haus={rm['haus_vis']:.4f} IoU={rm['sil_iou_min']:.3f} N={rm['normal_dev_vis_deg']:.1f}d",
        ]
    else:
        reasons = ", ".join(model_row["decline_reasons"])
        if len(reasons) > 46:
            reasons = reasons[:43] + "..."
        footers["landmarks"] = [
            f"DECLINED: {reasons}",
            f"pca3={model_row['gate_metrics']['pca_ratio_3']:.3f}, planar={model_row['gate_metrics']['planar_area_share']:.2f}, genus={model_row['gate_metrics']['genus_est']}",
            f"No stable organic landmarks (paired=0)",
        ]
        footers["rings"] = ["DECLINED by organic/landmark gate", "No ring system constructed", "Route to CAD / QEM / voxel lane"]
        footers["rings_mesh"] = ["DECLINED (no mesh emitted)", "0 false-positive rings on negative", ""]

    qf = model_row["arms"].get("blender_quadriflow", {})
    if qf.get("status") == "ok":
        footers["quadriflow_mesh"] = [
            f"Q={qf['quads']:,} (qs={qf['quad_share']:.0%}) | SJ={qf['sj_mean']:.3f} (neg={qf['sj_neg_count']})",
            f"Poles: {qf['irregular_interior']} ({qf['irregular_share']*100:.1f}%) | bnd={qf['boundary_edges']} nm={qf['nonmanifold_edges']}",
            f"mvis={qf['mean_vis']:.4f} haus={qf['haus_vis']:.4f} IoU={qf['sil_iou_min']:.3f} N={qf['normal_dev_vis_deg']:.1f}d",
        ]
    else:
        footers["quadriflow_mesh"] = [
            f"QuadriFlow FAILED: {str(qf.get('status', 'missing'))[:44]}",
            "Blender operator cancelled / non-manifold",
            "",
        ]

    for i, (key, col_title) in enumerate(panels):
        x0 = pad + i * (tile_size + pad)
        y_col = hdr_h + pad // 2
        y_img = y_col + col_h
        y_ftr = y_img + tile_size

        # Column header
        dr.rectangle([x0, y_col, x0 + tile_size, y_img], fill=(42, 48, 60))
        dr.text((x0 + 8, y_col + 7), col_title, fill=(238, 242, 248), font=f_col)

        # Tile image or crisp placeholder
        p = tile_paths.get(key)
        if p and Path(p).exists():
            tile = Image.open(p).convert("RGB").resize((tile_size, tile_size), Image.Resampling.LANCZOS)
        elif key in ("rings", "rings_mesh") and not accepted:
            tile = _placeholder_tile(
                tile_size, "DECLINED",
                model_row["decline_reasons"][:3] + ["(routed to non-landmark lane)"],
                bg=(52, 44, 52),
            )
        else:
            tile = _placeholder_tile(
                tile_size, "FAILED / N/A",
                [str(qf.get("status", "not available"))[:42]],
                bg=(60, 38, 42),
            )
        canvas.paste(tile, (x0, y_img))
        dr.rectangle([x0, y_img, x0 + tile_size - 1, y_img + tile_size - 1], outline=(185, 192, 204))

        # Footer box
        dr.rectangle([x0, y_ftr, x0 + tile_size, y_ftr + ftr_h], fill=(252, 253, 255), outline=(198, 204, 214))
        for li, ln in enumerate(footers.get(key, [])):
            dr.text((x0 + 8, y_ftr + 7 + li * 21), ln, fill=(26, 30, 38), font=f_ftr_b if li == 0 else f_ftr)

    sz, qual = _save_jpeg_under_limit(canvas, out_jpg)
    return {"sheet": str(out_jpg), "bytes": sz, "quality": qual, "size": [W, H]}
