#!/usr/bin/env python3
"""FYM-FS2 step 1: what the FYM-U1 UV spike (scripts/spikes/uv) does today, on 5 synthetic exact-program objects
(scripts/spikes/structure/gen_testset.py, rounding 0) and 3 real public models. Calls the spike's own pipeline
(`run_uv_spike.run_ours_uv_pipeline`) read-only, with folding off (its default) and on (`--fold`: its stacking path).

    python3 scripts/structure_uv/tools/u1_state.py --out STATE.json [--fymesher-bin CLI]

Per model: faces, ground-truth terms (synthetic), U1 charts, charts per term, reuse factor (stacking), flips, unintended
overlap, seconds, error. Needs the spike's packages (scripts/spikes/requirements.txt).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts" / "spikes" / "uv"))

SYN = ["box", "cylinder", "box_boss", "two_boxes", "l_extrusion"]
REAL = ["gopro_clamp", "milk_truck", "water_bottle"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--fymesher-bin", default=None)
    a = ap.parse_args()
    import run_uv_spike as U  # noqa: PLC0415
    from uv_common import build_edge_topology, compute_face_visibility, import_structure_module  # noqa: PLC0415
    from mesh_io import make_untextured_rich_mesh  # noqa: PLC0415
    G = import_structure_module("gen_testset")
    specs = {s["name"]: s for s in U.build_model_specs()}
    gopro = {"name": "gopro_clamp", "kind": "obj", "path": Path.home() / ".cache/fymesher-bench/converted/t10k-1483721-gopro-longboard-clamp.obj"}
    specs.setdefault("gopro_clamp", gopro)
    fb = Path(a.fymesher_bin) if a.fymesher_bin else None
    rows = []
    items = [("syn", n) for n in SYN] + [("real", n) for n in REAL]
    for kind, name in items:
        for fold in (False, True):
            row = {"model": name, "kind": kind, "fold": fold}
            t0 = time.time()
            try:
                if kind == "syn":
                    V, F, gt = G.build(name, rounding=0, n=73, noise=0.0)
                    mesh = make_untextured_rich_mesh(f"syn_{name}", V, F, source_path=f"gen_testset:{name}")
                    row["gt_terms"] = len(gt.get("program", []))
                else:
                    mesh, _ = U.load_spec_mesh(specs[name], fymesher_bin=fb, work_dir=Path.cwd())
                topo = build_edge_topology(mesh.F)
                vis = compute_face_visibility(mesh.V, mesh.F, fymesher_bin=fb, work_dir=None)
                pipe = U.run_ours_uv_pipeline(mesh, topo, vis, fold=fold)
                ev = pipe["eval"]
                row.update({"faces": int(len(mesh.F)), "charts": int(ev.get("n_charts", -1)), "uv_islands": int(ev.get("n_uv_islands", -1)),
                            "reuse_factor": float(ev.get("reuse_factor", 1.0)), "flip_strict_pct": float(ev.get("flip_strict_pct", float("nan"))),
                            "unintended_overlap_pct": float(ev.get("unintended_overlap_pct", float("nan"))),
                            "area_dist_p95": float(ev.get("area_dist_p95", float("nan"))), "angle_dist_p95": float(ev.get("angle_dist_p95", float("nan"))),
                            "pack_eff_pct": float(ev.get("pack_eff_pct", float("nan"))), "ok": True})
                if "gt_terms" in row and row["gt_terms"]:
                    row["charts_per_term"] = round(row["charts"] / row["gt_terms"], 2)
            except Exception as e:  # noqa: BLE001 - record the break, keep going
                row.update({"ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-600:]})
            row["seconds"] = round(time.time() - t0, 1)
            print(json.dumps({k: v for k, v in row.items() if k != "trace"}), flush=True)
            rows.append(row)
    Path(a.out).write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
