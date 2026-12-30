#!/usr/bin/env python3
"""FYM-X1 contact sheet composer: one wire-over-shaded flat-shaded JPEG (< 600 KB) per model at lowest budget.

Panels (3 across):
  Plain QEM (`game:qem_zero_crease`) | Protected (`prot_all`) | Blender (`bl_collapse` / `bl_planar`)

Reuses `scripts/spikes/structure/blender_render_wire.py` (flat-shaded + wireframe overlay, shared reference ortho bbox)
inside ONE `orch-res run blender -- timeout -s KILL 900 blender -b --factory-startup ...` lease.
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

PROTECT_DIR = Path(__file__).resolve().parent
REPO_ROOT = PROTECT_DIR.parents[2]
WIRE_RENDERER = REPO_ROOT / "scripts/spikes/structure/blender_render_wire.py"
DEFAULT_OUT_DIR = REPO_ROOT / "out/protect_v01"

sys.path.insert(0, str(PROTECT_DIR))
from mesh_io import parse_obj_fast  # noqa: E402


def _load_font(bold: bool, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    cands = (
        ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]
        if bold
        else ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"]
    )
    for p in cands:
        if Path(p).is_file():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _rotated_bbox(obj_path: Path, rot_xyz_deg: tuple[float, float, float]) -> tuple[list[float], list[float]]:
    V, _ = parse_obj_fast(obj_path)
    rx, ry, rz = [math.radians(a) for a in rot_xyz_deg]
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    Vr = V @ (Rz @ Ry @ Rx).T
    return Vr.min(0).tolist(), Vr.max(0).tolist()


def _fmt_float(val: Any, fmt: str = ".4f") -> str:
    if val in (None, "", "None"):
        return "-"
    try:
        return format(float(val), fmt)
    except Exception:
        return "-"


def _panel_lines(r: dict[str, Any] | None) -> tuple[str, str]:
    if not r or not r.get("ok"):
        return ("FAILED / missing", "")
    t = int(float(r.get("tris_out") or 0))
    mv = _fmt_float(r.get("mean_vis"), ".4f")
    hv = _fmt_float(r.get("haus_vis"), ".3f")
    iou = _fmt_float(r.get("sil_iou_min"), ".3f")
    nd = _fmt_float(r.get("normal_dev_vis_deg"), ".1f")
    l1 = f"{t:,}t | mv {mv} | hv {hv} | iou {iou} | nd {nd}d"
    parts = []
    if r.get("planarity_mean_rel") not in (None, "", "None"):
        parts.append(f"pl {_fmt_float(r['planarity_mean_rel'], '.4f')}")
    if r.get("flat_tris") not in (None, "", "None"):
        parts.append(f"flat {int(float(r['flat_tris']))}t")
    if r.get("sym_surf_haus_rel") not in (None, "", "None"):
        parts.append(f"sym {_fmt_float(r['sym_surf_haus_rel'], '.4f')}")
    if r.get("rim_seg_cv") not in (None, "", "None"):
        parts.append(f"rimCV {_fmt_float(r['rim_seg_cv'], '.2f')}")
    if r.get("inst_topo_id") not in (None, "", "None"):
        parts.append(f"inst {100*float(r['inst_topo_id']):.0f}%")
    if not parts:
        parts.append(f"bnd {r.get('boundary_edges', '-')} | sliv {100*float(r.get('sliver_area_share') or 0):.1f}%")
    return l1, " | ".join(parts[:4])


def _compose_sheet(
    title: str,
    subtitle: str,
    panels: list[dict[str, Any]],
    out_jpg: Path,
    tile_sz: int = 400,
    max_kb: int = 580,
) -> int:
    pad = 14
    hdr_h = 58
    cap_h = 62
    n = len(panels)
    W_img = pad + n * (tile_sz + pad)
    H_img = hdr_h + tile_sz + cap_h + pad

    canvas = Image.new("RGB", (W_img, H_img), (244, 246, 249))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(True, 18)
    f_sub = _load_font(False, 12)
    f_lbl = _load_font(True, 13)
    f_met = _load_font(False, 11)

    draw.rectangle([(0, 0), (W_img, hdr_h)], fill=(26, 34, 46))
    draw.text((pad, 8), title, fill=(248, 250, 252), font=f_title)
    draw.text((pad, 34), subtitle, fill=(186, 200, 218), font=f_sub)

    for idx, pan in enumerate(panels):
        x0 = pad + idx * (tile_sz + pad)
        y0 = hdr_h + 6
        bcol = (44, 118, 188) if pan.get("highlight") else (182, 190, 200)
        draw.rectangle(
            [(x0 - 1, y0 - 1), (x0 + tile_sz, y0 + tile_sz + cap_h - 4)],
            outline=bcol, width=2, fill=(255, 255, 255),
        )
        p_png = Path(pan["png"])
        if p_png.is_file():
            im = Image.open(p_png).convert("RGB").resize((tile_sz, tile_sz), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0, y0))
        else:
            draw.rectangle([(x0, y0), (x0 + tile_sz, y0 + tile_sz)], fill=(225, 228, 232))
            draw.text((x0 + 24, y0 + tile_sz // 2), "render missing", fill=(130, 40, 40), font=f_lbl)

        cy = y0 + tile_sz + 5
        draw.text((x0 + 6, cy), pan["label"], fill=(24, 34, 48), font=f_lbl)
        draw.text((x0 + 6, cy + 18), pan.get("line1", ""), fill=(50, 62, 78), font=f_met)
        draw.text((x0 + 6, cy + 34), pan.get("line2", ""), fill=(80, 92, 108), font=f_met)

    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    for q in (88, 82, 76, 70, 64):
        canvas.save(out_jpg, format="JPEG", quality=q, optimize=True, progressive=True)
        sz = out_jpg.stat().st_size
        if sz <= max_kb * 1024:
            return sz
    return out_jpg.stat().st_size


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render flat-shaded wire-over-shaded contact sheets for FYM-X1.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--scratch", type=Path, default=Path(os.environ.get("TMPDIR", "/tmp")) / "protect_bench")
    ap.add_argument("--tile-res", type=int, default=420)
    a = ap.parse_args(argv)

    metas = json.loads((a.out_dir / "coverage_summary.json").read_text(encoding="utf-8"))
    rows = json.loads((a.out_dir / "results.json").read_text(encoding="utf-8"))

    # Index rows by (model, budget_idx, arm) preferring non-stored rows with mesh_path
    rmap: dict[tuple[str, int, str], dict[str, Any]] = {}
    for r in rows:
        key = (r["model"], int(r["budget_idx"]), r["arm"])
        if key not in rmap or (r.get("mesh_path") and not rmap[key].get("mesh_path")):
            rmap[key] = r

    tiles_dir = a.scratch / "sheet_tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)

    render_jobs: list[dict[str, Any]] = []
    sheet_specs: list[dict[str, Any]] = []

    for meta in metas:
        mid = meta["id"]
        b_idx = 2  # lowest budget
        budget = meta["budgets"][b_idx]
        ref_obj = Path(meta["ref_obj"])
        rot = tuple(float(x) for x in meta.get("rot", (0, 0, 0)))
        az, el = float(meta.get("az", 35.0)), float(meta.get("el", 22.0))
        lo, hi = _rotated_bbox(ref_obj, rot)

        r_plain = rmap.get((mid, b_idx, "plain_qem"))
        r_prot = rmap.get((mid, b_idx, "prot_all"))
        r_blc = rmap.get((mid, b_idx, "bl_collapse"))
        r_blp = rmap.get((mid, b_idx, "bl_planar"))
        # Pick best usable Blender mesh at lowest budget (prefer bl_collapse unless bl_planar is clearly better & on budget)
        r_bl = r_blc
        bl_label = "Blender Collapse"
        if r_blp and r_blp.get("ok") and r_blp.get("mesh_path"):
            if (not r_blc or not r_blc.get("ok")) or (
                r_blp.get("mean_vis") is not None
                and r_blc.get("mean_vis") is not None
                and float(r_blp["mean_vis"]) < 0.95 * float(r_blc["mean_vis"])
                and int(r_blp.get("tris_out") or 0) <= int(1.05 * budget)
            ):
                r_bl = r_blp
                bl_label = "Blender Planar"

        panels = []
        for tag, lbl, rec, hi_flag in (
            ("plain", "Plain QEM (qem_zero_crease)", r_plain, False),
            ("prot", "Protected (FYM-X1 all)", r_prot, True),
            ("bl", bl_label, r_bl, False),
        ):
            png = tiles_dir / f"{mid}_{tag}.png"
            mpath = rec.get("mesh_path") if rec else None
            if mpath and Path(mpath).is_file():
                render_jobs.append({
                    "mesh": str(mpath),
                    "out": str(png),
                    "rot": list(rot),
                    "az": az,
                    "el": el,
                    "bbox_lo": lo,
                    "bbox_hi": hi,
                    "res": a.tile_res,
                    "is_structure": hi_flag,
                })
            l1, l2 = _panel_lines(rec)
            panels.append({"label": lbl, "line1": l1, "line2": l2, "png": str(png), "highlight": hi_flag})

        cov = meta["structure"]["coverage"]
        sub = (
            f"Input {meta['input_faces']:,}t | Labeled {100*cov['total_labeled_area_share']:.1f}% "
            f"(pl {100*cov['planar_area_share']:.0f}%, cyl {100*cov['cyl_cone_sphere_area_share']:.0f}%, "
            f"rev {100*cov['revolve_area_share']:.0f}%, fil {100*cov['fillet_area_share']:.0f}%, "
            f"rep {100*cov['repeat_area_share']:.0f}%, rim {cov['n_rim_circles']}, sym {cov['n_sym_planes']}) | Flat-shaded wire"
        )
        sheet_specs.append({
            "model": mid,
            "title": f"FYM-X1: {mid} ({meta['cls']}) @ {budget:,} tris",
            "subtitle": sub,
            "panels": panels,
            "out_jpg": a.out_dir / f"sheet_{mid}.jpg",
        })

    # Render all tiles in ONE batched Blender lease
    if render_jobs:
        jobs_json = a.scratch / "sheet_render_jobs.json"
        jobs_json.write_text(json.dumps(render_jobs, indent=2), encoding="utf-8")
        cmd = [
            "orch-res", "run", "blender", "--",
            "timeout", "-s", "KILL", "900",
            "blender", "-b", "--factory-startup",
            "-P", str(WIRE_RENDERER),
            "--", str(jobs_json),
        ]
        print(f"[sheets] rendering {len(render_jobs)} tiles in Blender EEVEE...", flush=True)
        p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True)
        print(f"[sheets] blender exit={p.returncode} {p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ''}", flush=True)
        if p.returncode != 0:
            print(p.stderr[-500:], file=sys.stderr, flush=True)

    manifest = []
    for sp in sheet_specs:
        sz = _compose_sheet(sp["title"], sp["subtitle"], sp["panels"], sp["out_jpg"], tile_sz=400, max_kb=580)
        manifest.append({"model": sp["model"], "path": str(sp["out_jpg"]), "bytes": sz, "kb": round(sz / 1024.0, 1)})
        print(f"  wrote {sp['out_jpg'].name:46s} ({sz/1024.0:.1f} KB)", flush=True)

    (a.out_dir / "sheets_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    over = [m for m in manifest if m["bytes"] >= 600 * 1024]
    if over:
        print(f"ERROR: sheets >= 600 KB: {over}", file=sys.stderr)
        return 1
    print(f"All {len(manifest)} sheets strictly < 600 KB.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
