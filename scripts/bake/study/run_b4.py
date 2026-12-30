"""FYM-B4 re-measurement on top of the FYM-B3 study (same harness: run_study.bake / run_study.blender render mode /
metrics.compare_dirs; nothing of their logic is copied). One model per call, resumable.

    python3 scripts/bake/study/run_b4.py --model NAME --b3-work DIR --b3-results DIR --results DIR [--pcts 25,10,4]

Arms per budget:
  A2   Blender Decimate COLLAPSE keeping UVs + the original textures (re-rendered; the stored B3 number is kept too)
  B1   the stored B3 bake (base colour + normal + AO only: metallic / roughness / emission at glTF defaults)
  B1n  the SAME low mesh with the SAME Smart-UV unwrap (the B1 GLB itself is the --low) baked again by bake.py with
       today's default maps (basecolor, normal, ao, metalrough, emission; constant channels -> glTF factors)
Texture bytes = bytes of the images embedded in the GLB (what ships), for B1 and B1n alike.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import metrics  # noqa: E402
import run_study  # noqa: E402
import model_probe  # noqa: E402


def glb_texture_bytes(p: Path) -> int:
    return run_study.source_texture_bytes(p)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--b3-work", required=True, type=Path)
    ap.add_argument("--b3-results", required=True, type=Path)
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--pcts", default="25,10,4")
    ap.add_argument("--size", type=int, default=2048)
    a = ap.parse_args(argv)
    old = json.loads((a.b3_results / f"{a.model}.json").read_text())
    src = Path(old["source"].replace("~", str(Path.home()), 1))
    d = a.work / a.model
    d.mkdir(parents=True, exist_ok=True)
    a.results.mkdir(parents=True, exist_ok=True)
    out = {"model": a.model, "source": old["source"], "faces_src": old["faces_src"], "src_tex_bytes":
           old["src_tex_bytes"], "size": a.size, "cells": {}}
    arms, meta = [], {}
    for pct in a.pcts.split(","):
        oc = old["cells"].get(pct, {})
        b1 = oc.get("B1")
        if not b1 or "error" in b1:
            out["cells"][pct] = {"B1n": {"error": "no B1 bake in the B3 study"}}
            continue
        old_glb = a.b3_work / a.model / pct / f"b1_bake_{a.size}" / "low_baked.glb"
        nd = d / pct / f"b1n_bake_{a.size}"
        nd.parent.mkdir(parents=True, exist_ok=True)
        run_study.log(f"{a.model} {pct}%: B1n bake (low = the B1 GLB, its Smart UVs kept)")
        m = run_study.bake(src, old_glb, nd, a.size, "none", heavy=a.size > 2048)
        rep = json.loads((nd / "bake_report.json").read_text())
        new_glb = nd / "low_baked.glb"
        meta[(pct, "B1n")] = {"bake_seconds": m["bake_seconds"], "wall": m["wall"], "peak_rss_mb": m["peak_rss_mb"],
                              "tex_bytes_glb": glb_texture_bytes(new_glb), "low_faces": m["low_faces"],
                              "maps": {k: {kk: v.get(kk) for kk in ("file", "constant", "source", "factor")}
                                       for k, v in rep["maps"].items()},
                              "material": rep.get("material"), "unbaked_features": rep.get("unbaked_features"),
                              "glb": model_probe.glb_material_slots(new_glb)}
        meta[(pct, "B1")] = {"stored": {k: b1.get(k) for k in ("lit", "unlit", "faces", "seconds", "peak_rss_mb")},
                             "bake_seconds": b1.get("bake_seconds"), "peak_rss_mb": b1.get("peak_rss_mb"),
                             "tex_bytes_glb": glb_texture_bytes(old_glb)}
        a2 = oc.get("A2", {})
        meta[(pct, "A2")] = {"stored": {k: a2.get(k) for k in ("lit", "unlit", "faces")}}
        # the A2 target is the A3 target face count the B3 study used; recover it from the B3 render job
        arms += [{"name": f"A2_{pct}", "bl_decimate": None},
                 {"name": f"B1_{pct}", "path": str(old_glb), "materials": "own"},
                 {"name": f"B1n_{pct}", "path": str(new_glb), "materials": "own"}]
    job_b3 = json.loads((a.b3_work / a.model / f"render_{a.size}_job.json").read_text())
    a2_targets = {x["name"]: x["bl_decimate"] for x in job_b3["arms"] if "bl_decimate" in x}
    arms = [dict(x, bl_decimate=a2_targets[x["name"]]) if x["name"].startswith("A2_") else x for x in arms]
    rdir = d / f"render_{a.size}"
    run_study.log(f"{a.model}: render {len(arms)} arms lit + unlit")
    t0 = time.perf_counter()
    info = run_study.blender({"mode": "render", "input": str(src), "render_dir": str(rdir),
                              "out_json": str(d / f"render_{a.size}.json"), "arms": arms, "res": 768, "samples": 16},
                             d / f"render_{a.size}_job.json", timeout=1800)
    out["render_seconds"] = round(time.perf_counter() - t0, 1)
    for ra in arms:
        arm, pct = ra["name"].split("_")
        c = dict(meta.get((pct, arm), {}))
        c.update(info.get(ra["name"], {}))
        c["lit"] = metrics.compare_dirs(rdir / "lit" / "input", rdir / "lit" / ra["name"])
        c["unlit"] = metrics.compare_dirs(rdir / "unlit" / "input", rdir / "unlit" / ra["name"])
        out["cells"].setdefault(pct, {})[arm] = c
    out["render_dir"] = str(rdir)
    (a.results / f"{a.model}.json").write_text(json.dumps(out, indent=1))
    run_study.log(f"{a.model}: done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
