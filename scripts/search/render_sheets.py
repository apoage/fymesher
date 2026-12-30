#!/usr/bin/env python3
"""Render visual audit comparison sheets for the 6 best + 6 most suspicious found recipes via Blender headless.

Each Blender invocation runs through `orch-res run blender -- timeout -s KILL 900 blender -b --factory-startup ...`.
Reuses `scripts/gallery/render_blender.py` (EEVEE pixel-space wireframe + terracotta backface tint) read-only,
and composes 1600 px wide JPEGs strictly under 600 KB under `out/search_v01/`.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any, Mapping, Sequence

from PIL import Image, ImageDraw, ImageFont

SEARCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = SEARCH_DIR.parents[1]
GALLERY_RENDERER = REPO_ROOT / "scripts" / "gallery" / "render_blender.py"

SHEET_WIDTH = 1600
MAX_JPEG_BYTES = 580_000  # strict margin under 600 KB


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


def _save_jpeg_under_limit(canvas: Image.Image, out_jpg: Path) -> tuple[int, int]:
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_jpg.with_suffix(".jpg.part")
    for q in (88, 84, 78, 72, 66, 60, 52, 44):
        canvas.save(tmp, "JPEG", quality=q, optimize=True, subsampling=1)
        sz = tmp.stat().st_size
        if sz <= MAX_JPEG_BYTES:
            os.replace(tmp, out_jpg)
            return sz, q
    for q in (48, 38, 30):
        canvas.save(tmp, "JPEG", quality=q, optimize=True, subsampling=2)
        sz = tmp.stat().st_size
        if sz <= MAX_JPEG_BYTES:
            os.replace(tmp, out_jpg)
            return sz, q
    os.replace(tmp, out_jpg)
    return out_jpg.stat().st_size, 30


def _fmt_m(m: Mapping[str, Any]) -> str:
    def _g(k: str, fmt: str = ".4f", scale: float = 1.0) -> str:
        v = m.get(k)
        if v is None:
            return "-"
        try:
            return f"{float(v) * scale:{fmt}}"
        except (TypeError, ValueError):
            return "-"

    t = m.get("tris_out", "-")
    return (
        f"tris={t}  mv={_g('mean_vis')}  hv={_g('haus_vis', '.3f')}  "
        f"sil={_g('sil_iou_min', '.3f')}  nd={_g('normal_dev_vis_deg', '.1f')}° (p95={_g('normal_dev_vis_p95_deg', '.1f')}°)\n"
        f"hid={_g('hidden_area_share', '.1f', 100)}%  slivA/T={_g('sliver_area_share', '.1f', 100)}%/{_g('sliver_tri_share', '.1f', 100)}%  "
        f"cpx={_g('sil_contour_px_max', '.1f')}px  bw={_g('bake_wrong_share', '.2f')}  bnd={m.get('boundary_edges', '-')}"
    )


def compose_triptych_sheet(
    *,
    title: str,
    subtitle: str,
    items: Sequence[Mapping[str, Any]],
    png_map: Mapping[tuple[str, str], Path],
    out_jpg: Path,
    is_suspicious: bool,
) -> tuple[int, int]:
    """Compose a 1600 px sheet: 6 rows x 3 cols (Input | Best Hand | Found Recipe)."""
    ncols = 3
    cell_w = SHEET_WIDTH // ncols  # 533 px
    img_h = 300
    row_hdr_h = 34
    foot_h = 50
    row_h = row_hdr_h + img_h + foot_h
    hdr_h = 64

    total_h = hdr_h + len(items) * row_h
    canvas = Image.new("RGB", (SHEET_WIDTH, total_h), (242, 244, 248))
    dr = ImageDraw.Draw(canvas)

    f_title = _font(19, bold=True)
    f_sub = _font(12)
    f_row = _font(12, bold=True)
    f_row_s = _font(11)
    f_foot_b = _font(11, bold=True)
    f_foot = _font(10)

    hdr_bg = (68, 28, 32) if is_suspicious else (24, 48, 36)
    dr.rectangle([0, 0, SHEET_WIDTH, hdr_h], fill=hdr_bg)
    dr.text((14, 10), title, fill=(244, 246, 250), font=f_title)
    dr.text((14, 38), subtitle, fill=(208, 214, 224), font=f_sub)

    y = hdr_h
    for idx, it in enumerate(items, start=1):
        tag = f"{'susp' if is_suspicious else 'best'}_{idx}"
        dr.rectangle([0, y, SHEET_WIDTH, y + row_hdr_h], fill=(224, 228, 236))
        dr.line([(0, y), (SHEET_WIDTH, y)], fill=(180, 188, 198))
        if is_suspicious:
            r_line = (
                f"#{idx} {it['cell_id']} ({it['class']}, B={it['budget_tris']})  |  "
                f"R={it['found_reward']:.4f}  susp={it['suspicion_score']:.2f}  flags={'; '.join(it['suspicion_reasons'][:3])}"
            )
        else:
            r_line = (
                f"#{idx} {it['cell_id']} ({it['class']}, B={it['budget_tris']})  |  "
                f"Hand R={it['hand_reward']:.4f} -> Found R={it['found_reward']:.4f} "
                f"(+{it['gain_vs_hand']:.4f} vs hand, +{it['gain_vs_default']:.4f} vs default)"
            )
        dr.text((10, y + 3), r_line[:165], fill=(20, 24, 30), font=f_row)
        dr.text((10, y + 19), f"Found: {it['found_sig'][:170]}", fill=(62, 72, 84), font=f_row_s)

        cy = y + row_hdr_h
        cols = [
            ("input", f"Input: {it['model_id']}", f"Class: {it['class']}  |  Target budget: {it['budget_tris']} tris ({it['budget_label']})"),
            ("hand", f"Best Hand: {it['hand_id']} (R={it['hand_reward']:.4f})", _fmt_m(it.get("hand_metrics") or {})),
            ("found", f"Found ({'SUSPICIOUS' if is_suspicious else 'BEST'}): R={it['found_reward']:.4f}", _fmt_m(it.get("found_metrics") or {})),
        ]
        for ci, (role, line_hdr, body) in enumerate(cols):
            cx = ci * cell_w
            w = cell_w if ci < 2 else (SHEET_WIDTH - 2 * cell_w)
            png_p = png_map.get((tag, role))
            if png_p and png_p.is_file():
                im = Image.open(png_p).convert("RGB").resize((w, img_h), Image.Resampling.LANCZOS)
                canvas.paste(im, (cx, cy))
            else:
                dr.rectangle([cx, cy, cx + w - 1, cy + img_h - 1], fill=(48, 36, 40))
                dr.text((cx + 12, cy + 20), f"MISSING RENDER ({role})", fill=(255, 160, 160), font=f_row)
            dr.rectangle([cx, cy, cx + w - 1, cy + img_h - 1], outline=(188, 194, 206))
            dr.rectangle([cx, cy + img_h, cx + w - 1, cy + img_h + foot_h - 1], fill=(250, 251, 253), outline=(188, 194, 206))
            dr.text((cx + 7, cy + img_h + 3), line_hdr[:76], fill=(20, 24, 30), font=f_foot_b)
            b_lines = body.splitlines()
            for li, bl in enumerate(b_lines[:2]):
                dr.text((cx + 7, cy + img_h + 18 + li * 14), bl[:88], fill=(70, 78, 92), font=f_foot)

        y += row_h

    return _save_jpeg_under_limit(canvas, out_jpg)


def main() -> int:
    ap = argparse.ArgumentParser(description="Render 6 best + 6 most suspicious found recipes via Blender")
    ap.add_argument("--out", default=str(REPO_ROOT / "out" / "search_v01"), help="Search output dir")
    ap.add_argument("--engine", default="BLENDER_EEVEE", help="Blender render engine")
    args = ap.parse_args()

    out_dir = Path(args.out)
    analysis = json.loads((out_dir / "analysis.json").read_text(encoding="utf-8"))
    sel = analysis["visual_audit_selection"]
    best_6 = sel["best_6"]
    susp_6 = sel["suspicious_6"]

    tiles_dir = out_dir / "render_tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)

    # Group render jobs by model input so each ref bbox is imported once per model
    by_model: dict[str, dict[str, Any]] = {}
    png_map: dict[tuple[str, str], Path] = {}

    def _queue_group(items: Sequence[Mapping[str, Any]], prefix: str) -> None:
        for idx, it in enumerate(items, start=1):
            tag = f"{prefix}_{idx}"
            mid = it["model_id"]
            mspec = by_model.setdefault(
                mid,
                {
                    "id": mid,
                    "input_mesh": it["input_mesh"],
                    "az_deg": it["az_deg"],
                    "el_deg": it["el_deg"],
                    "rot_xyz_deg": it["rot_xyz_deg"],
                    "jobs": [],
                },
            )
            # Deduplicate input render per model
            in_png = tiles_dir / f"{mid}_input.png"
            png_map[(tag, "input")] = in_png
            if not any(j["out_png"] == str(in_png) for j in mspec["jobs"]):
                mspec["jobs"].append(
                    {"kind": "standard", "mesh": it["input_mesh"], "out_png": str(in_png), "res_x": 533, "res_y": 300}
                )
            if it.get("hand_mesh"):
                h_png = tiles_dir / f"{tag}_{it['cell_id']}_hand.png"
                png_map[(tag, "hand")] = h_png
                mspec["jobs"].append(
                    {"kind": "standard", "mesh": it["hand_mesh"], "out_png": str(h_png), "res_x": 533, "res_y": 300}
                )
            if it.get("found_mesh"):
                f_png = tiles_dir / f"{tag}_{it['cell_id']}_found.png"
                png_map[(tag, "found")] = f_png
                mspec["jobs"].append(
                    {"kind": "standard", "mesh": it["found_mesh"], "out_png": str(f_png), "res_x": 533, "res_y": 300}
                )

    _queue_group(best_6, "best")
    _queue_group(susp_6, "susp")

    jobs_spec = {"engine": args.engine, "models": list(by_model.values())}
    jobs_path = out_dir / "render_jobs.json"
    report_path = out_dir / "render_report.json"
    jobs_path.write_text(json.dumps(jobs_spec, indent=2) + "\n", encoding="utf-8")

    cmd = [
        "orch-res",
        "run",
        "blender",
        "--",
        "timeout",
        "-s",
        "KILL",
        "900",
        "blender",
        "-b",
        "--factory-startup",
        "-P",
        str(GALLERY_RENDERER),
        "--",
        str(jobs_path),
        str(report_path),
    ]
    print("Running:", " ".join(cmd), file=sys.stderr, flush=True)
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        print(f"Blender render failed with exit code {proc.returncode}", file=sys.stderr)
        return proc.returncode

    # Compose 2 main 1600 px JPEGs (< 600 KB each) + split 3-row sheets if needed to keep crisp quality < 600 KB
    sheets: list[dict[str, Any]] = []
    for name, title, sub, items, is_susp in (
        (
            "sheet_best_6.jpg",
            "FYM-M1 Visual Audit: 6 Best Found Recipes (Input | Best Hand | Found)",
            "EEVEE shaded + pixel-space wireframe; terracotta = backfacing/flipped normals; 1600 px wide",
            best_6,
            False,
        ),
        (
            "sheet_suspicious_6.jpg",
            "FYM-M1 Visual Audit: 6 Most Suspicious High-Scoring Recipes (Metric Blind-Spot Check)",
            "Flagged by normal_dev_p95, sil_contour_px_max, bake_wrong, needle slivers, area distortion, or loader blind spot",
            susp_6,
            True,
        ),
    ):
        out_jpg = out_dir / name
        sz, q = compose_triptych_sheet(
            title=title,
            subtitle=sub,
            items=items,
            png_map=png_map,
            out_jpg=out_jpg,
            is_suspicious=is_susp,
        )
        sheets.append({"path": str(out_jpg), "bytes": sz, "quality": q, "count": len(items)})
        print(f"Wrote {out_jpg} ({sz / 1024:.1f} KB, q={q})")

    # Also write two crisp 3-row close-inspection sheets for suspicious items (1..3 and 4..6) so every defect is huge & legible
    for part_i, sl in ((1, slice(0, 3)), (2, slice(3, 6))):
        if susp_6[sl]:
            p_jpg = out_dir / f"sheet_suspicious_part{part_i}.jpg"
            sz, q = compose_triptych_sheet(
                title=f"FYM-M1 Suspicious Recipes (Part {part_i}: items {sl.start + 1}-{min(sl.stop, len(susp_6))})",
                subtitle="High-resolution check for blind-spot visual defects (wireframe + terracotta backface tint)",
                items=susp_6[sl],
                png_map={
                    (f"susp_{idx}", role): png_map[(f"susp_{sl.start + idx}", role)]
                    for idx in range(1, len(susp_6[sl]) + 1)
                    for role in ("input", "hand", "found")
                    if (f"susp_{sl.start + idx}", role) in png_map
                },
                out_jpg=p_jpg,
                is_suspicious=True,
            )
            sheets.append({"path": str(p_jpg), "bytes": sz, "quality": q, "count": len(susp_6[sl])})
            print(f"Wrote {p_jpg} ({sz / 1024:.1f} KB, q={q})")

    (out_dir / "sheets_manifest.json").write_text(json.dumps({"sheets": sheets}, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
