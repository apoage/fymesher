#!/usr/bin/env python3
"""Family F long-shot prototype:
- L30: QuadWild + Bi-MDF via `fymesher quad --backend route-b --mode quad-dominant` (GPL-3.0 crate fymesher-quadwild).

Re-runnable standalone CLI; writes only under --out.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import run_fymesher  # noqa: E402


def run_l30(fymesher_bin: str, mesh_path: Path, budget: int, out_dir: Path, *, timeout_s: int = 300) -> dict[str, Any]:
    """L30: QuadWild + Bi-MDF via `fymesher quad --backend route-b` (outputs triangulated lod0_v01.glb + quads OBJ)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    qdir = out_dir / "quad_out"
    res = run_fymesher(
        fymesher_bin,
        [
            "quad",
            str(mesh_path),
            "-o",
            str(qdir),
            "--budgets",
            str(int(budget)),
            "--mode",
            "quad-dominant",
            "--backend",
            "route-b",
            "--params",
            '{"work_faces_min": 6000, "refit": {"samples": 50000, "rounds": 2}}',
        ],
        time_file=out_dir / "arm.time",
        timeout_s=timeout_s,
    )
    cand = qdir / "lod0_v01.glb"
    return {
        "arm": "l30_quadwild_bimdf",
        "rc": res["rc"],
        "candidate": str(cand) if res["rc"] == 0 and cand.is_file() else None,
        "wall_s": res["wall_s"],
        "peak_kb": res["peak_kb"],
        "error": res["stderr"].strip()[-300:] if res["rc"] != 0 else "",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--budget", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fymesher", required=True)
    args = ap.parse_args()
    r = run_l30(args.fymesher, Path(args.input), args.budget, Path(args.out))
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
