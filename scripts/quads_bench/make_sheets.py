#!/usr/bin/env python3
"""FYM-Q2 contact sheets: ours | QuadriFlow | voxel+quads, same camera, wireframe over shaded.

  make_sheets.py --rows rows.json --summary summary.json --cells gearbox:2500,bunny:750,... \
      --frames DIR --out DIR --jobs-out jobs.json --sheets-out sheets.json
then
  orch-res run blender -- timeout -s KILL 900 blender -b --factory-startup \
      --python scripts/gallery/quad_render_sheets.py -- --render-frames jobs.json
  python scripts/gallery/quad_render_sheets.py --compose-sheets sheets.json
(Renderer + composer are the docs/QUADS.md ones in scripts/gallery/quad_render_sheets.py.)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "scripts" / "gallery"))
import qb  # noqa: E402
import quad_make_sheets as qms  # noqa: E402  (camera presets of docs/QUADS.md sheets)

EXTRA_VIEW = {
    "fandisk": {"swap_yz": False, "compare": {"azim_deg": 40.0, "elev_deg": 30.0, "zoom": 1.15}},
    "hub": {"swap_yz": False, "compare": {"azim_deg": 35.0, "elev_deg": 35.0, "zoom": 1.15}},
    "bunny": {"swap_yz": True, "compare": {"azim_deg": -70.0, "elev_deg": 18.0, "zoom": 1.15}},
    "squirrel": {"swap_yz": False, "compare": {"azim_deg": -60.0, "elev_deg": 20.0, "zoom": 1.15}},
}


def view(mid: str) -> dict[str, Any]:
    v = qms.MODELS.get(mid) or EXTRA_VIEW[mid]
    return {"swap_yz": v["swap_yz"], **v["compare"]}


def sub(r: dict[str, Any]) -> str:
    if not r.get("ok"):
        return ""
    return (f"{r['quads']}Q+{r['tris']}T  qs {100 * r['quad_share']:.0f}%  SJ {r['sj_mean'] or 0:.2f}  "
            f"irr {100 * (r['irr_share'] or 0):.0f}%  mv {r['mean_vis'] or 0:.5f}  IoU {r['iou_min'] or 0:.3f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs-out", required=True)
    ap.add_argument("--sheets-out", required=True)
    a = ap.parse_args()
    rows = json.loads(Path(a.rows).read_text())
    summ = json.loads(Path(a.summary).read_text())
    best = {(c["model"], c["budget_q"]): c["best_ours"] for c in summ["cells"]}
    by = {(r["model"], int(r["budget_q"]), r["arm"]): r for r in rows}
    jobs, sheets = [], []
    for spec in a.cells.split(","):
        mid, bq = spec.split(":")
        bq = int(bq)
        v = view(mid)
        arms = [best[(mid, bq)], "bl_qf_default", "bl_voxel"]
        ref_obj = by.get((mid, bq, arms[0]), {}).get("obj")
        bbox = qms._obj_bbox(ref_obj, v["swap_yz"]) if ref_obj else None
        cells = []
        for arm in arms:
            r = by.get((mid, bq, arm), {"ok": False, "error": "not run"})
            png = str(Path(a.frames) / f"{mid}_q{bq}_{arm}.png")
            if r.get("ok"):
                jobs.append({"mesh": r["obj"], "out_png": png, "swap_yz": v["swap_yz"], "ref_bbox": bbox,
                             "azim_deg": v["azim_deg"], "elev_deg": v["elev_deg"], "zoom": v["zoom"],
                             "width": 620, "height": 520})
            label = arm.replace("bl_qf_default", "Blender QuadriFlow").replace("bl_voxel", "Blender voxel+quads")
            cells.append({"png": png if r.get("ok") else None, "label": label, "sub": sub(r),
                          "fail": None if r.get("ok") else ("FAIL: " + str(r.get("error"))[-34:]),
                          "highlight": arm.startswith("ours")})
        sheets.append({"out_jpg": str(Path(a.out) / f"{mid}_q{bq}.jpg"),
                       "title": f"{mid} @ {bq} quads ({qb.CLASS_LABEL[qb.MODELS[mid]['cls']]})",
                       "subtitle": "ours best arm | Blender QuadriFlow (defaults) | Blender voxel remesh + tris-to-quads; same camera",
                       "rows": [cells], "width": 1800, "max_bytes": 580_000})
    Path(a.jobs_out).write_text(json.dumps(jobs, indent=1))
    Path(a.sheets_out).write_text(json.dumps(sheets, indent=1))
    print(f"{len(jobs)} frames, {len(sheets)} sheets")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
