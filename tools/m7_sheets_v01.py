#!/usr/bin/env python3
"""Build FYM-M7 visual comparison sheets under out/m7_v01/sheets/<short>_m7_v01.jpg (< 600 KB each).

Per prop (LOD0): HIGH reference vs game VC reference vs M7 best arm (oracle_all) vs router k=5 (if distinct)
vs M6 best eligible arm. Includes textured 3/4, textured back, shaded clay, wireframe, silhouette XOR,
raking light (R6:rake_low), and raking diff (R6:rake_diff).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FY_ROOT / "tools"))
sys.path.insert(0, os.path.join(os.environ.get("FYMESHER_GAME_PROPS_ROOT") or os.path.expanduser("~/game_props"), "tools/asset_bench"))
import contract as C  # noqa: E402
import m6_game_props_eval_v01 as EV  # noqa: E402

_BOXES = {c["key"]: (c["x"], c["y"], c["x"] + c["w"], c["y"] + c["h"]) for c in C.ATLAS_LAYOUT_V01["cells"]}

CELLS = [
    ("R1:1 tex 3/4", _BOXES["R1:1"]),
    ("R2:1 clay shaded", _BOXES["R2:1"]),
    ("R3:0 wireframe", _BOXES["R3:0"]),
    ("R4:1 sil XOR", _BOXES["R4:1"]),
    ("R6:rake low", _BOXES["R6:rake_low"]),
    ("R6:rake diff", _BOXES["R6:rake_diff"]),
]
REF_CELLS = [
    ("R1:1 HIGH tex", _BOXES["R1:1"]),
    ("R2:1 HIGH clay", _BOXES["R2:1"]),
    ("R5:8 HIGH norm", _BOXES["R5:8"]),
    ("R2:5 HIGH back", _BOXES["R2:5"]),
    ("R6:rake HIGH", _BOXES["R6:rake_high"]),
    ("R1:5 HIGH back", _BOXES["R1:5"]),
]

MAX_BYTES = 580_000  # strictly < 600 KB


def load_font(sz: int):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(p, sz)
        except OSError:
            pass
    return ImageFont.load_default()


def find_m6_atlas(m6_root: Path, short: str, arm: str) -> Path | None:
    for sub in ("measure_v02", "measure"):
        p = m6_root / sub / short / f"{arm}_atlas.jpg"
        if p.is_file():
            return p
    return None


def fmt_row_label(prefix: str, r: dict | None, ev: dict | None = None) -> str:
    if not r:
        return prefix
    parts = [
        prefix,
        f"L0: {r.get('tris')}/{r.get('budget')}t",
        f"IoU {r.get('s1_iou_mean', 0):.4f}" if r.get("s1_iou_mean") is not None else "IoU -",
        f"rake {r.get('c_mad_flt', 0):.4f}" if r.get("c_mad_flt") is not None else "rake -",
        f"F1 {r.get('b_f1', 0):.3f}" if r.get("b_f1") is not None else "F1 -",
        f"col {r.get('colour_mad', 0):.4f}" if r.get("colour_mad") is not None else "col -",
    ]
    if ev and ev.get("m_rake") is not None:
        parts.append(f"rake_m {ev['m_rake']:+.1f}x")
    return " | ".join(parts)


def build_sheet(m7_root: Path, m6_root: Path, summary: dict, short: str, out_jpg: Path, tile: int = 220) -> None:
    cfg = EV.PROPS[short]
    ref_atlas_p = Path(cfg["bench_root"]) / cfg["id"] / "reference_atlas_v01.jpg"

    strips: list[tuple[str, list[Image.Image]]] = []
    if ref_atlas_p.is_file():
        im = Image.open(ref_atlas_p).convert("RGB")
        crops = [im.crop(box).resize((tile, tile), Image.Resampling.LANCZOS) for _, box in REF_CELLS]
        strips.append((f"HIGH reference ({cfg['id']}, class={cfg['class']}, budgets={'/'.join(str(b) for b in cfg['budgets'])})", crops))

    # Row 1: game VC reference
    ref_row = summary["refs"].get(f"{short}_ref_vc_L0")
    ref_ap = find_m6_atlas(m6_root, short, "ref_vc")
    if ref_ap:
        im = Image.open(ref_ap).convert("RGB")
        crops = [im.crop(box).resize((tile, tile), Image.Resampling.LANCZOS) for _, box in CELLS]
        strips.append((fmt_row_label(f"game ref ({cfg['vc_primary_label']})", ref_row), crops))

    # Row 2: M7 best arm (oracle_all L0)
    oa = summary["oracle_all"].get(f"{short}_L0")
    oa_canon = None
    if oa:
        r = oa["row"]
        ev = oa["eval"]
        oa_canon = r["canon_key"]
        ap = m7_root / "measure" / short / f"{oa_canon}_atlas.jpg"
        if ap.is_file():
            im = Image.open(ap).convert("RGB")
            crops = [im.crop(box).resize((tile, tile), Image.Resampling.LANCZOS) for _, box in CELLS]
            strips.append((fmt_row_label(f"M7 best ({r['slug']})", r, ev), crops))

    # Row 3: Router k=5 (if distinct from M7 best and baked)
    r5 = next((r for r in summary["rows"] if r["short"] == short and r["slug"] == "route_k5" and r["lod"] == 0), None)
    if r5 and r5.get("canon_key") and r5["canon_key"] != oa_canon:
        ap = m7_root / "measure" / short / f"{r5['canon_key']}_atlas.jpg"
        if ap.is_file():
            im = Image.open(ap).convert("RGB")
            crops = [im.crop(box).resize((tile, tile), Image.Resampling.LANCZOS) for _, box in CELLS]
            strips.append((fmt_row_label(f"M7 route_k5 ({r5.get('winner_arm')})", r5, r5.get("eval_ref_vc")), crops))

    # Row 4: M6 best eligible arm
    mb_doc = summary["m6_best"].get(f"{short}_L0")
    if mb_doc:
        mb = mb_doc["row"]
        mbe = mb_doc["eval"]
        ap = find_m6_atlas(m6_root, short, mb["arm"])
        if ap:
            im = Image.open(ap).convert("RGB")
            crops = [im.crop(box).resize((tile, tile), Image.Resampling.LANCZOS) for _, box in CELLS]
            strips.append((fmt_row_label(f"M6 best ({mb['arm']})", mb, mbe), crops))

    ncols = len(CELLS)
    hdr_h = 46
    row_lbl_h = 22
    W = ncols * tile
    H = hdr_h + len(strips) * (row_lbl_h + tile)
    canvas = Image.new("RGB", (W, H), (245, 245, 245))
    dr = ImageDraw.Draw(canvas)
    f_title = load_font(16)
    f_col = load_font(12)
    f_row = load_font(12)

    dr.text((8, 6), f"FYM-M7 (BEFORE REVIEW): {cfg['id']} ({cfg['class']}) — game ref vs M7 best vs M6 best (LOD0)", fill=(10, 10, 10), font=f_title)
    for i, (cname, _) in enumerate(CELLS):
        dr.text((i * tile + 6, 28), cname, fill=(60, 60, 60), font=f_col)

    y = hdr_h
    for lbl, crops in strips:
        dr.rectangle([0, y, W, y + row_lbl_h], fill=(228, 228, 232))
        dr.text((6, y + 4), lbl, fill=(15, 15, 15), font=f_row)
        for i, c in enumerate(crops):
            canvas.paste(c, (i * tile, y + row_lbl_h))
        y += row_lbl_h + tile

    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    for q in (88, 82, 76, 70, 64, 56, 48, 40):
        canvas.save(out_jpg, "JPEG", quality=q, optimize=True)
        if out_jpg.stat().st_size <= MAX_BYTES:
            break
    if out_jpg.stat().st_size > MAX_BYTES:
        sc = (540_000 / out_jpg.stat().st_size) ** 0.5
        canvas2 = canvas.resize((int(W * sc), int(H * sc)), Image.Resampling.LANCZOS)
        canvas2.save(out_jpg, "JPEG", quality=70, optimize=True)
    print(f"sheet: {out_jpg} ({out_jpg.stat().st_size} bytes, {canvas.size})", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--m6-root", default=os.path.expanduser("~/fymesher-wt/m6/out/m6_v01"))
    p.add_argument("--summary", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    for short in ("barrel", "crate", "cooler", "shotgun", "shambler"):
        build_sheet(Path(args.root), Path(args.m6_root), summary, short, Path(args.out_dir) / f"{short}_m7_v01.jpg")


if __name__ == "__main__":
    main()
