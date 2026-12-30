#!/usr/bin/env python3
"""FYM-X1 CLI entry point: Structure-protected decimation arm.

Usage:
  protect_arm.py <in> --budget N -o out.obj [--policies all|a|b|c|d|e|plain] [--fymesher-bin PATH] [--report FILE]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mesh_io import find_fymesher_bin, load_mesh_and_visibility, write_obj_fast  # noqa: E402
from policy import PolicyConfig, run_protected_decimation  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Structure-protected QEM decimation arm (FYM-X1).")
    ap.add_argument("input", type=Path, help="Input mesh (.obj, .glb, .gltf)")
    ap.add_argument("--budget", type=int, required=True, help="Target triangle count")
    ap.add_argument("-o", "--output", type=Path, required=True, help="Output .obj path")
    ap.add_argument("--policies", default="all", help="Policy switch: all|a|b|c|d|e|plain|abc (default: all)")
    ap.add_argument("--fymesher-bin", type=Path, default=None, help="Path to fymesher CLI binary")
    ap.add_argument("--vis-dirs", type=int, default=32, help="Visibility directions (default: 32)")
    ap.add_argument("--enable-rings", action="store_true", help="Enable optional K1 landmark rings probe")
    ap.add_argument("--report", type=Path, default=None, help="Optional path to write JSON report")
    a = ap.parse_args(argv)

    cli = find_fymesher_bin(a.fymesher_bin)
    cfg = PolicyConfig.from_name(a.policies)

    # Keep all scratch strictly under $TMPDIR (or output parent temp dir), auto-cleaned
    tmp_root = Path(os.environ.get("TMPDIR", str(a.output.parent)))
    tmp_root.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="protect_arm_", dir=str(tmp_root)))
    try:
        V, F, vis, _ = load_mesh_and_visibility(cli, a.input, work_dir / "load", vis_dirs=a.vis_dirs)
        V_out, F_out, report = run_protected_decimation(
            cli, V, F, a.budget, cfg, work_dir / "run",
            vis_scores=vis, enable_rings=a.enable_rings,
        )
        a.output.parent.mkdir(parents=True, exist_ok=True)
        write_obj_fast(a.output, V_out, F_out)
        report["input"] = str(a.input)
        report["output"] = str(a.output)
        report["budget"] = int(a.budget)
        if a.report is not None:
            a.report.parent.mkdir(parents=True, exist_ok=True)
            a.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({
            "ok": True,
            "mode": report.get("mode"),
            "policies": a.policies,
            "faces_in": report.get("faces_in"),
            "faces_out": report.get("faces_out"),
            "budget": a.budget,
            "wall_s": report.get("wall_s"),
            "coverage": report.get("structure", {}).get("coverage", {}),
        }))
        return 0
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
