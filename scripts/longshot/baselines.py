#!/usr/bin/env python3
"""Run baseline arms (plain QEM + Blender Decimate collapse) for a single model+budget or full manifest."""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import load_welded_mesh, parse_time_v, run_fymesher, write_obj  # noqa: E402

BLENDER_SCRIPT = Path(__file__).resolve().parent / "_blender_decimate.py"


def run_qem_baseline(fymesher_bin: str, mesh_path: str | Path, budget: int, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_mesh = out_dir / "candidate.glb"
    time_file = out_dir / "arm.time"
    res = run_fymesher(
        fymesher_bin,
        ["decimate", str(mesh_path), "-o", str(out_mesh), "--target-faces", str(int(budget))],
        time_file=time_file,
    )
    return {
        "arm": "baseline_qem",
        "rc": res["rc"],
        "candidate": str(out_mesh) if res["rc"] == 0 and out_mesh.is_file() else None,
        "wall_s": res["wall_s"],
        "peak_kb": res["peak_kb"],
        "error": res["stderr"].strip()[-300:] if res["rc"] != 0 else "",
    }


def run_blender_baseline(mesh_path: str | Path, budget: int, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    in_obj = out_dir / "in_welded.obj"
    out_obj = out_dir / "candidate.obj"
    time_file = out_dir / "arm.time"
    V, F = load_welded_mesh(mesh_path)
    write_obj(in_obj, V, F)
    cmd = [
        "orch-res",
        "run",
        "blender",
        "--",
        "timeout",
        "-s",
        "KILL",
        "900",
        "/usr/bin/time",
        "-v",
        "-o",
        str(time_file),
        "blender",
        "-b",
        "--factory-startup",
        "-P",
        str(BLENDER_SCRIPT),
        "--",
        "--in-obj",
        str(in_obj),
        "--out-obj",
        str(out_obj),
        "--target-faces",
        str(int(budget)),
    ]
    t0 = time.monotonic()
    proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True)
    elapsed = time.monotonic() - t0
    wall_s, peak_kb = parse_time_v(time_file)
    if not math.isfinite(wall_s):
        wall_s = elapsed
    return {
        "arm": "baseline_blender",
        "rc": proc.returncode,
        "candidate": str(out_obj) if proc.returncode == 0 and out_obj.is_file() else None,
        "wall_s": wall_s,
        "peak_kb": peak_kb,
        "error": proc.stderr.strip()[-300:] if proc.returncode != 0 else "",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--budget", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fymesher", required=True)
    ap.add_argument("--arm", choices=["qem", "blender", "both"], default="both")
    args = ap.parse_args()
    out = Path(args.out)
    results = {}
    if args.arm in ("qem", "both"):
        results["qem"] = run_qem_baseline(args.fymesher, args.input, args.budget, out / "baseline_qem")
    if args.arm in ("blender", "both"):
        results["blender"] = run_blender_baseline(args.input, args.budget, out / "baseline_blender")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
