"""Contact sheet per model of the FYM-B3 bake study: original | A1 | A2 | B1 | B2 (| B3) at one budget, 2 lit views +
1 unlit view, each tile labelled with faces and the 6-view PSNR (lit / unlit). JPEG, kept below 600 KB.

    python3 scripts/bake/study/sheets.py RESULTS_DIR OUT_DIR [--pct 10]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BG = (40, 42, 46)
COLS = ["input", "A1", "A2", "B1", "B2", "B3"]
ROWS = [("lit", 0), ("lit", 4), ("unlit", 1)]
TILE = 300
LABEL = {"input": "original (textured)", "A1": "A1 fymesher --attributes", "A2": "A2 Blender decimate (UVs)",
         "B1": "B1 fymesher + SmartUV + bake", "B2": "B2 fymesher + our UV + bake", "B3": "B3 Blender dec + SmartUV + bake"}


def font(sz):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/TTF/DejaVuSans.ttf"):
        if Path(p).is_file():
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def tile(path: Path) -> Image.Image:
    if not path.is_file():
        im = Image.new("RGB", (TILE, TILE), BG)
        ImageDraw.Draw(im).text((10, TILE // 2), "n/a", fill=(200, 120, 120), font=font(16))
        return im
    rgba = Image.open(path).convert("RGBA").resize((TILE, TILE), Image.LANCZOS)
    im = Image.new("RGB", (TILE, TILE), BG)
    im.paste(rgba, (0, 0), rgba)
    return im


def make(res: dict, out: Path, pct: str = "10") -> Path:
    rdir = Path(res["render_dir"])
    cell = res["cells"].get(pct, {})
    head, lab = 54, 40
    W, H = TILE * len(COLS), head + lab + TILE * len(ROWS)
    sheet = Image.new("RGB", (W, H), (24, 25, 28))
    d = ImageDraw.Draw(sheet)
    d.text((8, 6), f"FYM-B3 bake study: {res['model']} at {pct} % faces ({res['faces_src']} source faces); "
                   f"bake {res.get('size', 2048)} px base colour + normal + AO", fill=(235, 235, 235), font=font(18))
    d.text((8, 30), "rows: lit view 0, lit view 4, unlit (emission of base colour) view 1; "
                    "PSNR = 6-view mean vs the original, lit / unlit", fill=(180, 180, 180), font=font(14))
    for ci, arm in enumerate(COLS):
        x = ci * TILE
        d.text((x + 6, head), LABEL[arm], fill=(235, 235, 235), font=font(14))
        c = cell.get(arm)
        if arm == "input":
            sub = ""
        elif c is None or "error" in c:
            sub = "n/a" if c is None else "failed: " + c["error"][:30]
        else:
            sub = f"f={c.get('faces')}  {c['lit']['psnr']:.2f} / {c['unlit']['psnr']:.2f} dB"
        d.text((x + 6, head + 18), sub, fill=(180, 205, 245), font=font(13))
        for ri, (mode, v) in enumerate(ROWS):
            name = "input" if arm == "input" else f"{arm}_{pct}"
            sheet.paste(tile(rdir / mode / name / f"v{v}.png"), (x, head + lab + ri * TILE))
    out.parent.mkdir(parents=True, exist_ok=True)
    for q in (88, 80, 70, 60):
        sheet.save(out, "JPEG", quality=q, optimize=True)
        if out.stat().st_size < 600 * 1024:
            break
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--pct", default="10")
    a = ap.parse_args(argv)
    for p in sorted(a.results_dir.glob("*.json")):
        res = json.loads(p.read_text())
        o = make(res, a.out_dir / f"{res['model']}.jpg", a.pct)
        print(f"{o} {o.stat().st_size / 1024:.1f} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
