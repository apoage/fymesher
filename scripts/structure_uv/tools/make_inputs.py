#!/usr/bin/env python3
"""FYM-FS2: build function-arm output directories (mesh + program file) for the measurement.

  --set A     bench-generator exact-program objects (~/.cache/fymesher-bench/synthetic, read-only): the clean mesh
              (the program's exact tessellation) + its ground-truth program  -> DIR/<name>/{mesh.glb, <name>.truth.json}
  --set B     the spike's function search end-to-end (scripts/spikes/structure/structure_arm.py, read-only, budget
              'min') on gen_testset objects at rounding r2 (noisy, rounded: the search's home ground)
              -> DIR/<name>/{mesh.obj (emitted), analysis.json (--cache-json), arm_report.json, gt.json}
  --set real  the same arm on public models (paths relative to ~/.cache/fymesher-bench)

Needs manifold3d for sets B / real (the spike's emitter). Every arm run is bounded (timeout 900 s).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
BENCH = Path.home() / ".cache" / "fymesher-bench"
SET_A = ["box_00", "cylinder_00", "cone_00", "sphere_00", "prism_00", "lathe_00", "crate_00", "table_00", "perforated_panel_00",
         "flange_00", "plate_holes_00", "angle_bracket_holes_00", "box_bosses_00", "cavity_block_00", "traffic_cone_00"]
SET_B = ["box", "cylinder", "box_boss", "two_boxes", "hex_prism", "sphere", "l_extrusion", "double_shell", "occluded_cyl",
         "cavity_sphere", "blind_pocket"]


def run_arm(py: str, src: Path, d: Path, cli: str) -> int:
    d.mkdir(parents=True, exist_ok=True)
    cmd = ["timeout", "-s", "KILL", "900", py, str(REPO / "scripts/spikes/structure/structure_arm.py"), str(src), "--budget", "min",
           "-o", str(d / "mesh.obj"), "--fymesher-bin", cli, "--cache-json", str(d / "analysis.json"), "--report", str(d / "arm_report.json")]
    r = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    (d / "arm_log.txt").write_text(r.stdout[-4000:] + "\n--- stderr ---\n" + r.stderr[-4000:])
    return r.returncode


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["A", "B", "real"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fymesher-bin", default=None)
    ap.add_argument("--models", default="", help="set real: comma list of id=relpath; set A/B: subset of names")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    if a.set == "A":
        names = [x for x in a.models.split(",") if x] or SET_A
        for n in names:
            d = out / n
            d.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(BENCH / "synthetic/meshes" / f"{n}__clean.glb", d / "mesh.glb")
            shutil.copyfile(BENCH / "synthetic/truth" / f"{n}.truth.json", d / f"{n}.truth.json")
            rows.append({"name": n, "rc": 0})
    elif a.set == "B":
        sys.path.insert(0, str(REPO / "scripts/spikes/structure"))
        import gen_testset as G  # noqa: PLC0415
        from common import save_obj  # noqa: PLC0415
        names = [x for x in a.models.split(",") if x] or SET_B
        for n in names:
            d = out / n
            d.mkdir(parents=True, exist_ok=True)
            V, F, gt = G.build(n, 2, n=161, noise=0.002)
            src = d / "input_r2.obj"
            save_obj(src, V, F)
            (d / "gt.json").write_text(json.dumps(gt, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)))
            rc = run_arm(sys.executable, src, d, a.fymesher_bin)
            src.unlink()
            rows.append({"name": n, "rc": rc})
            print(json.dumps(rows[-1]), flush=True)
    else:
        for item in a.models.split(","):
            n, rel = item.split("=", 1)
            rc = run_arm(sys.executable, BENCH / rel, out / n, a.fymesher_bin)
            rows.append({"name": n, "rel": rel, "rc": rc})
            print(json.dumps(rows[-1]), flush=True)
    (out / f"make_inputs_{a.set}.json").write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
