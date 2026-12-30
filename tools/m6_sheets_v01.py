#!/usr/bin/env python3
"""Build M6 visual comparison sheets docs/m6/<short>_bench_v01.jpg (each <= 300 KB).
Composes crops straight from the project's bl_render_atlas.py atlases (reference_atlas_v01.jpg + per-arm
<arm>_atlas.jpg: R1 textured 3/4 front & back, R2 clay, R3 wireframe/quads, R4 silhouette XOR,
R6 raking diff) with exact metric annotations from bench_summary_v01.json. PIL only (fast, light)."""
import argparse
import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont

FY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(FY_ROOT, "tools"))
sys.path.insert(0, os.path.join(os.environ.get("FYMESHER_GAME_PROPS_ROOT") or os.path.expanduser("~/game_props"), "tools/asset_bench"))
import contract as C  # noqa: E402
import m6_game_props_eval_v01 as EV  # noqa: E402

_BOXES = {c["key"]: (c["x"], c["y"], c["x"] + c["w"], c["y"] + c["h"]) for c in C.ATLAS_LAYOUT_V01["cells"]}

CELLS = [
    ("R1:1 tex 3/4", _BOXES["R1:1"]),
    ("R1:5 tex back", _BOXES["R1:5"]),
    ("R2:1 clay", _BOXES["R2:1"]),
    ("R3:0 wire/quads", _BOXES["R3:0"]),
    ("R4:1 sil XOR", _BOXES["R4:1"]),
    ("R6:rake low", _BOXES["R6:rake_low"]),
]
REF_CELLS = [
    ("R1:1 HIGH tex", _BOXES["R1:1"]),
    ("R1:5 HIGH back", _BOXES["R1:5"]),
    ("R2:1 HIGH clay", _BOXES["R2:1"]),
    ("R5:8 HIGH norm", _BOXES["R5:8"]),
    ("R2:5 HIGH clay", _BOXES["R2:5"]),
    ("R6:rake HIGH", _BOXES["R6:rake_high"]),
]

SHEET_ARMS = ("ref_vc", "quad_a", "quad_guides", "tri_qem", "tri_iso", "route_b_lod0")


def load_font(sz):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(p, sz)
        except OSError:
            pass
    return ImageFont.load_default()


def build_sheet(root, summary, short, out_jpg, tile=210):
    cfg = EV.PROPS[short]
    mdir = os.path.join(root, "measure", short)
    mdir_v2 = os.path.join(root, "measure_v02", short)
    ref_atlas_p = os.path.join(cfg["bench_root"], cfg["id"], "reference_atlas_v01.jpg")
    rows_l0 = {r["arm"]: r for r in summary["rows"] if r["short"] == short and r["lod"] == 0 and r["status"] == "ok"}

    strips = []
    if os.path.isfile(ref_atlas_p):
        im = Image.open(ref_atlas_p).convert("RGB")
        crops = [im.crop(box).resize((tile, tile), Image.Resampling.LANCZOS) for _, box in REF_CELLS]
        strips.append(("HIGH reference (%s, budgets %s)" % (cfg["id"], "/".join(str(b) for b in cfg["budgets"])), crops))

    for arm in SHEET_ARMS:
        ap2 = os.path.join(mdir_v2, "%s_atlas.jpg" % arm)
        ap1 = os.path.join(mdir, "%s_atlas.jpg" % arm)
        ap = ap2 if os.path.isfile(ap2) else ap1
        if not os.path.isfile(ap):
            continue
        im = Image.open(ap).convert("RGB")
        crops = [im.crop(box).resize((tile, tile), Image.Resampling.LANCZOS) for _, box in CELLS]
        r = rows_l0.get(arm)
        if r:
            lbl = "%s  L0: %s/%d tris | IoU %.4f | rake %.4f | F1 %.3f | col %.4f | H %.1fmm" % (
                arm, r["tris"], r["budget"], r["s1_iou_mean"] or 0, r["c_mad_flt"] or 0,
                r["b_f1"] or 0, r["colour_mad"] or 0, r["haus_mm"] or 0)
            if not r["at_budget"]:
                lbl += " [OVER]"
        else:
            lbl = "%s (LOD0)" % arm
        strips.append((lbl, crops))

    ncols = len(CELLS)
    hdr_h = 46
    row_lbl_h = 20
    W = ncols * tile
    H = hdr_h + len(strips) * (row_lbl_h + tile)
    canvas = Image.new("RGB", (W, H), (245, 245, 245))
    dr = ImageDraw.Draw(canvas)
    f_title = load_font(16)
    f_col = load_font(12)
    f_row = load_font(12)

    dr.text((8, 6), "FYMESHER-M6 (BEFORE REVIEW): %s (%s) — LOD0 comparison" % (cfg["id"], cfg["class"]), fill=(10, 10, 10), font=f_title)
    for i, (cname, _) in enumerate(CELLS):
        dr.text((i * tile + 6, 28), cname, fill=(60, 60, 60), font=f_col)

    y = hdr_h
    for lbl, crops in strips:
        dr.rectangle([0, y, W, y + row_lbl_h], fill=(228, 228, 232))
        dr.text((6, y + 3), lbl, fill=(15, 15, 15), font=f_row)
        for i, c in enumerate(crops):
            canvas.paste(c, (i * tile, y + row_lbl_h))
        y += row_lbl_h + tile

    os.makedirs(os.path.dirname(os.path.abspath(out_jpg)), exist_ok=True)
    for q in (86, 80, 72, 64, 56, 48, 40, 32):
        canvas.save(out_jpg, "JPEG", quality=q, optimize=True)
        if os.path.getsize(out_jpg) <= 300_000:
            break
    if os.path.getsize(out_jpg) > 300_000:
        # Downscale slightly if still > 300 KB
        sc = (280_000 / os.path.getsize(out_jpg)) ** 0.5
        canvas2 = canvas.resize((int(W * sc), int(H * sc)), Image.Resampling.LANCZOS)
        canvas2.save(out_jpg, "JPEG", quality=68, optimize=True)
    print("sheet:", out_jpg, os.path.getsize(out_jpg), "bytes", canvas.size, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--summary", required=True)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    summary = json.load(open(args.summary, encoding="utf-8"))
    for short in ("barrel", "crate", "cooler", "shotgun", "shambler"):
        out_jpg = os.path.join(args.out_dir, "%s_bench_v01.jpg" % short)
        build_sheet(args.root, summary, short, out_jpg)


if __name__ == "__main__":
    main()
