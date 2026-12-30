#!/usr/bin/env python3
"""FYM-QF2 extra 2: the 12 cells where Blender's QuadriFlow arm failed with `arm_error` in docs/BEAT_BLENDER.md
(out/beat_blender_v01/scores.csv: 4 models x 3 tris budgets). Per cell two arms of `quad.quadriflow`:
  plain   scripts/quadriflow/blender_equivalent.json (no clean, no extras: upstream as Blender would call it)
  gallery recipes/gallery/quad_quadriflow.json (clean.t210 in front, unit box, budget retry)
Budget: `--set budget.tris=<tris>` (quads = tris / 2). Success = exit 0 and a quad OBJ.

  rejected12.py --fym <fymesher with quadriflow> --work <dir> --out <json>   (needs FYMESHER_QUADRIFLOW)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BENCH = Path(os.environ.get("FYMESHER_BENCH_DIR", os.path.expanduser("~/.cache/fymesher-bench")))
CELLS = {
    "arena-trellis-sweatshirt": ("raw/arena-trellis-sweatshirt/a_sweatshirt.glb", (508, 2540, 12700)),
    "ph-anthurium-botany-01": ("raw/ph-anthurium-botany-01/anthurium_botany_01_1k.gltf", (672, 3358, 16788)),
    "ph-portable-generator": ("raw/ph-portable-generator/portable_generator_1k.gltf", (300, 1321, 6605)),
    "t10k-1483721-gopro-longboard-clamp": ("converted/t10k-1483721-gopro-longboard-clamp.obj", (474, 2372, 11858)),
}
ARMS = {
    "plain": REPO / "scripts" / "quadriflow" / "blender_equivalent.json",
    "gallery": REPO / "recipes" / "gallery" / "quad_quadriflow.json",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fym", required=True)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    rows = []
    for mid, (rel, budgets) in CELLS.items():
        for tris in budgets:
            for arm, recipe in ARMS.items():
                d = a.work / mid / f"t{tris}" / arm
                cmd = ["timeout", "-s", "KILL", "900", "prlimit", "--as=12000000000", a.fym, "run", str(recipe),
                       str(BENCH / rel), "-o", str(d), "--set", f"budget.tris={tris}"]
                t0 = time.monotonic()
                p = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
                r = {"model": mid, "tris": tris, "arm": arm, "rc": p.returncode, "wall_s": round(time.monotonic() - t0, 2)}
                rep = d / "quad" / "quadriflow_report.json"
                # FYM-BH1 / BH1v: exit 4 = the quad LOD was written over its budget: still a scored arm, the miss kept
                r["ok"] = p.returncode in (0, 4) and rep.exists()
                r["budget_missed"] = p.returncode == 4
                if r["ok"]:
                    j = json.loads(rep.read_text())
                    ch = j.get("check") or {}
                    sol = j["report"]["solves"]
                    r.update({"faces": sol[j["report"]["chosen_solve"]]["faces"], "solves": len(sol),
                              "budget_ratio": j["report"]["budget_ratio"], "check": ch})
                else:
                    r["error"] = (p.stderr or p.stdout).strip()[-300:]
                rows.append(r)
                print(json.dumps({k: r.get(k) for k in ("model", "tris", "arm", "ok", "faces", "budget_ratio", "wall_s", "error")}), flush=True)
    summ = {arm: sum(r["ok"] for r in rows if r["arm"] == arm) for arm in ARMS}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"ok_per_arm": summ, "cells": len(rows) // len(ARMS), "rows": rows}, indent=1))
    print(summ)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
