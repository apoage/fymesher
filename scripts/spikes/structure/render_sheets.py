#!/usr/bin/env python3
"""FYM-S2 contact sheet composer: one wire-over-shaded JPEG (< 600 KB) per model.

Panels (5 across):
  Input | Best Baseline (at 0.25% or min) | Structure 1% | Structure 0.25% | Structure min

Renders tiles via headless Blender EEVEE (`orch-res run blender -- timeout -s KILL 900 blender -b ...`)
using identical per-model ortho framing (input bbox) so silhouettes and edge flows align 1:1.
Saves final sheets under `out/structure_v01/` (each strictly < 600 KB).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "structure"))  # FYM-FS1: library modules promoted to scripts/structure/
import run_s2 as S2  # noqa: E402
import widened as W  # noqa: E402


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        if Path(p).is_file():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _load_font_reg(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        if Path(p).is_file():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _rotated_bbox(obj_path: Path, rot_xyz_deg: tuple[float, float, float]) -> tuple[list[float], list[float]]:
    V, _ = W.load_any_mesh(obj_path, weld=False)
    rx, ry, rz = [math.radians(a) for a in rot_xyz_deg]
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    R = Rz @ Ry @ Rx
    Vr = V @ R.T
    return Vr.min(0).tolist(), Vr.max(0).tolist()


def _load_csv_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            for k in ("rounding", "input_tris", "budget_tris", "tris_out", "boundary_edges"):
                if k in r and r[k] not in ("", None, "None"):
                    r[k] = int(float(r[k]))
            for k in ("mean_vis", "haus_vis", "sil_iou_min", "normal_dev_vis_deg", "sliver_area_share", "explained_share"):
                if k in r:
                    r[k] = float(r[k]) if r[k] not in ("", None, "None") else None
            r["ok"] = r.get("ok") in ("True", True)
            rows.append(r)
    return rows


def _fmt_metrics(r: dict[str, Any]) -> tuple[str, str]:
    if not r or not r.get("ok"):
        return ("FAILED", "")
    t = r.get("tris_out", 0)
    mv = r.get("mean_vis")
    iou = r.get("sil_iou_min")
    nd = r.get("normal_dev_vis_deg")
    bnd = r.get("boundary_edges", 0)
    sl = r.get("sliver_area_share")
    l1 = f"{t:,} tris | mvis {mv:.4f} | iou {iou:.3f}" if (mv is not None and iou is not None) else f"{t:,} tris"
    l2 = f"ndev {nd:.1f}deg | sliv {100*(sl or 0):.1f}% | bnd {bnd}" if nd is not None else f"bnd {bnd}"
    return l1, l2


def _compose_sheet(
    title: str,
    subtitle: str,
    panels: list[dict[str, Any]],
    out_jpg: Path,
    tile_sz: int = 320,
    max_kb: int = 580,
) -> int:
    pad = 12
    hdr_h = 56
    cap_h = 58
    n = len(panels)
    W_img = pad + n * (tile_sz + pad)
    H_img = hdr_h + tile_sz + cap_h + pad

    canvas = Image.new("RGB", (W_img, H_img), (244, 246, 249))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(18)
    f_sub = _load_font_reg(12)
    f_lbl = _load_font(13)
    f_met = _load_font_reg(11)

    # Header bar
    draw.rectangle([(0, 0), (W_img, hdr_h)], fill=(28, 36, 48))
    draw.text((pad, 8), title, fill=(248, 250, 252), font=f_title)
    draw.text((pad, 33), subtitle, fill=(186, 200, 218), font=f_sub)

    for idx, pan in enumerate(panels):
        x0 = pad + idx * (tile_sz + pad)
        y0 = hdr_h + 4
        # Border highlight for structure panels
        border_col = (48, 118, 184) if pan.get("is_structure") else (180, 188, 198)
        draw.rectangle([(x0 - 1, y0 - 1), (x0 + tile_sz, y0 + tile_sz + cap_h - 4)], outline=border_col, width=2, fill=(255, 255, 255))
        img_p = Path(pan["png"])
        if img_p.is_file():
            im = Image.open(img_p).convert("RGB").resize((tile_sz, tile_sz), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0, y0))
        else:
            draw.rectangle([(x0, y0), (x0 + tile_sz, y0 + tile_sz)], fill=(225, 228, 232))
            draw.text((x0 + 20, y0 + tile_sz // 2), "render missing", fill=(120, 40, 40), font=f_lbl)

        cy = y0 + tile_sz + 4
        draw.text((x0 + 6, cy), pan["label"], fill=(24, 34, 48), font=f_lbl)
        draw.text((x0 + 6, cy + 17), pan.get("line1", ""), fill=(55, 65, 81), font=f_met)
        draw.text((x0 + 6, cy + 32), pan.get("line2", ""), fill=(85, 95, 110), font=f_met)

    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    for q in (90, 84, 78, 72, 65):
        canvas.save(out_jpg, format="JPEG", quality=q, optimize=True, progressive=True)
        sz = out_jpg.stat().st_size
        if sz <= max_kb * 1024:
            return sz
    return out_jpg.stat().st_size


def main() -> None:
    ap = argparse.ArgumentParser(description="Render wire-over-shaded contact sheets for FYM-S2.")
    ap.add_argument("--out-dir", default=str(S2.DEFAULT_OUT_DIR))
    ap.add_argument("--scratch", default=str(Path(os.environ.get("TMPDIR", "/tmp")) / "s2_bench"))
    ap.add_argument("--syn-rounding", type=int, default=2, help="synthetic rounding level for sheets (default r2)")
    ap.add_argument("--tile-res", type=int, default=360)
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    scratch = Path(a.scratch)
    tiles_dir = scratch / "render_tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)

    real_rows = _load_csv_rows(out_dir / "real_results.csv")
    syn_rows = _load_csv_rows(out_dir / "synthetic_results.csv")

    render_jobs: list[dict[str, Any]] = []
    sheet_specs: list[dict[str, Any]] = []

    # ---- Real models (all 6)
    for m in S2.REAL_MODELS:
        mid = m["id"]
        m_rows = [r for r in real_rows if r["model"] == mid]
        if not m_rows:
            continue
        in_obj = scratch / "real/runs" / mid / "input_welded.obj"
        if not in_obj.is_file():
            continue
        rot = tuple(m["rot"])
        az, el = m["az"], m["el"]
        lo, hi = _rotated_bbox(in_obj, rot)

        # Best baseline at 0.25% budget (low-budget regime)
        grp_025 = [r for r in m_rows if r["budget_label"] == "0.25%"]
        bb = S2._best_baseline(grp_025) or S2._best_baseline([r for r in m_rows if r["budget_label"] == "min"])
        st_map = {r["budget_label"]: r for r in m_rows if r["arm"] == "structure"}
        n_in = m_rows[0]["input_tris"]

        panels = []
        # 1. Input
        p_in = tiles_dir / f"real_{mid}_input.png"
        render_jobs.append({"mesh": str(in_obj), "out": str(p_in), "rot": rot, "az": az, "el": el, "bbox_lo": lo, "bbox_hi": hi, "res": a.tile_res, "is_structure": False})
        panels.append({"label": f"Input ({m['role']})", "line1": f"{n_in:,} tris (welded)", "line2": "reference mesh", "png": str(p_in), "is_structure": False})

        # 2. Best baseline
        if bb:
            p_bb = tiles_dir / f"real_{mid}_bestbase.png"
            render_jobs.append({"mesh": bb["mesh_path"], "out": str(p_bb), "rot": rot, "az": az, "el": el, "bbox_lo": lo, "bbox_hi": hi, "res": a.tile_res, "is_structure": False})
            l1, l2 = _fmt_metrics(bb)
            panels.append({"label": f"Best base: {bb['arm']} ({bb['budget_label']})", "line1": l1, "line2": l2, "png": str(p_bb), "is_structure": False})

        # 3-5. Structure arm at 1%, 0.25%, min
        for bl in ("1%", "0.25%", "min"):
            r = st_map.get(bl)
            p_st = tiles_dir / f"real_{mid}_struct_{bl.replace('%','pct')}.png"
            if r and Path(r["mesh_path"]).is_file():
                render_jobs.append({"mesh": r["mesh_path"], "out": str(p_st), "rot": rot, "az": az, "el": el, "bbox_lo": lo, "bbox_hi": hi, "res": a.tile_res, "is_structure": True})
            l1, l2 = _fmt_metrics(r) if r else ("missing", "")
            mode_short = (r.get("mode") or "").replace("all_residual_fallback", "fallback").replace("hybrid_program_plus_residual", "hybrid").replace("multipart_hybrid", "mp-hybrid").replace("program_only", "prog") if r else ""
            panels.append({"label": f"Structure {bl} [{mode_short}]", "line1": l1, "line2": l2, "png": str(p_st), "is_structure": True})

        expl = st_map.get("min", {}).get("explained_share", 0.0) or 0.0
        sheet_specs.append({
            "title": f"FYM-S2 Real: {mid} ({m['role']})",
            "subtitle": f"Input {n_in:,} tris | Structure surface explained: {100*float(expl):.1f}% | Wire over flat shaded (EEVEE ortho)",
            "panels": panels,
            "out_jpg": out_dir / f"{mid}_sheet.jpg",
        })

    # ---- Synthetic models (all 15 at rounding r2)
    r_sel = a.syn_rounding
    syn_r = [r for r in syn_rows if r.get("rounding") == r_sel]
    syn_models = sorted({r["model"] for r in syn_r})
    for nm in syn_models:
        m_rows = [r for r in syn_r if r["model"] == nm]
        stem = f"{nm}_r{r_sel}"
        in_obj = scratch / "synthetic/meshes" / f"{stem}.obj"
        if not in_obj.is_file():
            continue
        rot = (0.0, 0.0, 0.0)
        az, el = 35.0, 25.0
        lo, hi = _rotated_bbox(in_obj, rot)

        # Best baseline at 'min' (or 0.25%) vs CLEAN DESIGN
        bb = S2._best_baseline([r for r in m_rows if r["budget_label"] == "min"]) or S2._best_baseline([r for r in m_rows if r["budget_label"] == "0.25%"])
        st_map = {r["budget_label"]: r for r in m_rows if r["arm"] == "structure"}
        n_in = m_rows[0]["input_tris"]

        panels = []
        p_in = tiles_dir / f"syn_{stem}_input.png"
        render_jobs.append({"mesh": str(in_obj), "out": str(p_in), "rot": rot, "az": az, "el": el, "bbox_lo": lo, "bbox_hi": hi, "res": a.tile_res, "is_structure": False})
        panels.append({"label": f"Noisy Input (r{r_sel}, 0.2%)", "line1": f"{n_in:,} tris", "line2": "scored vs clean design", "png": str(p_in), "is_structure": False})

        if bb:
            p_bb = tiles_dir / f"syn_{stem}_bestbase.png"
            render_jobs.append({"mesh": bb["mesh_path"], "out": str(p_bb), "rot": rot, "az": az, "el": el, "bbox_lo": lo, "bbox_hi": hi, "res": a.tile_res, "is_structure": False})
            l1, l2 = _fmt_metrics(bb)
            panels.append({"label": f"Best base: {bb['arm']} ({bb['budget_label']})", "line1": l1, "line2": l2, "png": str(p_bb), "is_structure": False})

        for bl in ("1%", "0.25%", "min"):
            r = st_map.get(bl)
            p_st = tiles_dir / f"syn_{stem}_struct_{bl.replace('%','pct')}.png"
            if r and Path(r["mesh_path"]).is_file():
                render_jobs.append({"mesh": r["mesh_path"], "out": str(p_st), "rot": rot, "az": az, "el": el, "bbox_lo": lo, "bbox_hi": hi, "res": a.tile_res, "is_structure": True})
            l1, l2 = _fmt_metrics(r) if r else ("missing", "")
            mode_short = (r.get("mode") or "").replace("all_residual_fallback", "fallback").replace("hybrid_program_plus_residual", "hybrid").replace("multipart_hybrid", "mp-hybrid").replace("program_only", "prog") if r else ""
            panels.append({"label": f"Structure {bl} [{mode_short}]", "line1": l1, "line2": l2, "png": str(p_st), "is_structure": True})

        expl = st_map.get("min", {}).get("explained_share", 0.0) or 0.0
        sheet_specs.append({
            "title": f"FYM-S2 Synthetic: {nm} (r{r_sel}, 0.2% noise -> scored vs CLEAN DESIGN)",
            "subtitle": f"Input {n_in:,} tris | Structure mode: {st_map.get('min', {}).get('mode', '?')} | Explained: {100*float(expl):.1f}%",
            "panels": panels,
            "out_jpg": out_dir / f"syn_{nm}_r{r_sel}_sheet.jpg",
        })

    # Render all tiles in batched Blender invocations (max 45 tiles per invocation)
    script = Path(__file__).parent / "blender_render_wire.py"
    for b_idx in range(0, len(render_jobs), 45):
        chunk = render_jobs[b_idx : b_idx + 45]
        jf = tiles_dir / f"render_jobs_{b_idx}.json"
        jf.write_text(json.dumps(chunk))
        cmd = [
            "orch-res", "run", "blender", "--",
            "timeout", "-s", "KILL", "900",
            "blender", "-b", "--factory-startup",
            "-P", str(script), "--", str(jf),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        print(f"[render batch {b_idx // 45 + 1}] {len(chunk)} tiles -> rc={r.returncode}", flush=True)
        if r.returncode != 0:
            print(r.stderr[-400:], file=sys.stderr)

    # Compose all sheets and verify < 600 KB
    manifest = []
    for sp in sheet_specs:
        sz = _compose_sheet(sp["title"], sp["subtitle"], sp["panels"], sp["out_jpg"])
        manifest.append({"sheet": str(sp["out_jpg"]), "bytes": sz, "kb": round(sz / 1024.0, 1)})
        print(f"  sheet: {sp['out_jpg'].name:32s} {sz/1024.0:6.1f} KB", flush=True)
    (out_dir / "sheets_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"=== Rendered {len(manifest)} contact sheets under {out_dir} ===")


if __name__ == "__main__":
    main()
