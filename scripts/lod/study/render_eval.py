#!/usr/bin/env python3
"""FYM-LOD1 evaluation: render both candidates of every LOD of a make_lods.py run (made with --route best, so both
exist) and Blender's UV-keeping Decimate at the same target, against the input, with the FYM-B3 study harness
(scripts/bake/study: `_blender_study.py` render mode, 6 views @ 768 px, lit + unlit; metrics.compare_dirs = the B3 /
A5v PSNR). ONE Blender run per call (through orch-res when present).

    python3 scripts/lod/study/render_eval.py --lods-dir DIR --results FILE.json [--work WORKDIR]

Arms per LOD i: K<i> keep-uv (its GLB carries the input's materials), B<i> bake (own material), A<i> Blender Decimate
COLLAPSE keeping UVs at the LOD's target (the study's A2 arm).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1] / "bake" / "study"
sys.path.insert(0, str(STUDY))
sys.path.insert(0, str(STUDY.parent))
import metrics  # noqa: E402
import run_study  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lods-dir", required=True, type=Path)
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--work", type=Path, default=None)
    a = ap.parse_args(argv)
    doc = json.loads((a.lods_dir / "lods.json").read_text())
    work = a.work or (a.lods_dir / "work" / "eval")
    work.mkdir(parents=True, exist_ok=True)
    arms, meta = [], {}
    for e in doc["lods"][1:]:
        i = e["name"][3:]
        for tag, cn in (("K", "keep-uv"), ("B", "bake")):
            c = (e.get("candidates") or {}).get(cn)
            if c and c.get("ok"):
                arms.append({"name": f"{tag}{i}", "path": c["mesh"], "materials": "own"})
                meta[f"{tag}{i}"] = {"faces": c["faces"], "cheap": c.get("cheap")}
        arms.append({"name": f"A{i}", "bl_decimate": e["target"]})
    rdir = work / "render"
    t0 = time.perf_counter()
    info = run_study.blender({"mode": "render", "input": doc["input"]["path"], "render_dir": str(rdir),
                              "out_json": str(work / "render_info.json"), "arms": arms, "res": 768, "samples": 16},
                             work / "render_job.json", timeout=2400)
    out = {"input": doc["input"]["path"], "render_seconds": round(time.perf_counter() - t0, 1), "lods": []}
    for e in doc["lods"][1:]:
        i = e["name"][3:]
        row = {"name": e["name"], "target": e["target"], "pct": e.get("pct"), "picked_best": e.get("route"),
               "rule": (e.get("rule") or {}).get("id"), "arms": {}}
        for tag in ("K", "B", "A"):
            nm = f"{tag}{i}"
            if not (rdir / "lit" / nm).is_dir():
                continue
            r = dict(meta.get(nm, {}))
            r.update(info.get(nm, {}))
            r["lit"] = metrics.compare_dirs(rdir / "lit" / "input", rdir / "lit" / nm)
            r["unlit"] = metrics.compare_dirs(rdir / "unlit" / "input", rdir / "unlit" / nm)
            row["arms"][tag] = r
        out["lods"].append(row)
    a.results.parent.mkdir(parents=True, exist_ok=True)
    a.results.write_text(json.dumps(out, indent=1))
    for row in out["lods"]:
        print(row["name"], row["target"], {t: (r.get("faces"), r["lit"]["psnr"], r["unlit"]["psnr"]) for t, r in row["arms"].items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
