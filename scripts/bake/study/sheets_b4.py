"""FYM-B4 contact sheet per model: original | A2 | B1 (old bake) | B1n (bake + metal / rough / emission) at one
budget; rows lit view 0, lit view 4, unlit view 1. Tiles via sheets.tile; JPEG kept below 600 KB.

    python3 scripts/bake/study/sheets_b4.py RESULTS_DIR OUT_DIR [--pct 10]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sheets  # noqa: E402

COLS = ["input", "A2", "B1", "B1n"]
LABEL = {"input": "original (textured)", "A2": "A2 Blender decimate (UVs)", "B1": "B1 old bake (BC+N+AO)",
         "B1n": "B1n bake + metal/rough/emission"}


def make(res: dict, out: Path, pct: str) -> Path:
    T = sheets.TILE
    rdir = Path(res["render_dir"])
    cell = res["cells"].get(pct, {})
    head, lab = 54, 40
    sheet = Image.new("RGB", (T * len(COLS), head + lab + T * len(sheets.ROWS)), (24, 25, 28))
    d = ImageDraw.Draw(sheet)
    d.text((8, 6), f"FYM-B4: {res['model']} at {pct} % faces ({res['faces_src']} source faces); bake "
                   f"{res.get('size', 2048)} px", fill=(235, 235, 235), font=sheets.font(18))
    d.text((8, 30), "rows: lit view 0, lit view 4, unlit view 1; PSNR = 6-view mean vs the original, lit / unlit",
           fill=(180, 180, 180), font=sheets.font(14))
    for ci, arm in enumerate(COLS):
        x = ci * T
        d.text((x + 6, head), LABEL[arm], fill=(235, 235, 235), font=sheets.font(14))
        c = cell.get(arm)
        sub = "" if arm == "input" else ("n/a" if not c or "error" in c else
                                         f"{c['lit']['psnr']:.2f} / {c['unlit']['psnr']:.2f} dB")
        d.text((x + 6, head + 18), sub, fill=(180, 205, 245), font=sheets.font(13))
        for ri, (mode, v) in enumerate(sheets.ROWS):
            name = "input" if arm == "input" else f"{arm}_{pct}"
            sheet.paste(sheets.tile(rdir / mode / name / f"v{v}.png"), (x, head + lab + ri * T))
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
        o = make(res, a.out_dir / f"{res['model']}_{a.pct}.jpg", a.pct)
        print(f"{o.name} {o.stat().st_size / 1024:.1f} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
