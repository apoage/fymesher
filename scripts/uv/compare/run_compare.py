#!/usr/bin/env python3
"""FYM-X1b: run every unwrapper arm on every input mesh, measure with uv_metrics (one implementation), save UVs.

Usage: run_compare.py <inputs-dir with manifest.json> <out-dir> [--arms a,b] [--meshes m1,m2]
Writes <out>/uv/<mesh>__<arm>.npz (uv corners) and appends to <out>/rows.json (resumable: done pairs are skipped).
Blender arms: set UV_BLENDER_PREFIX (e.g. "orch-res run blender -- timeout -s KILL 900 prlimit --as=10000000000").
One mesh, one setting per Blender process; arms run one at a time.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import methods  # noqa: E402
from uv_metrics import qualified, uv_metrics  # noqa: E402


def load(path: Path):
    m = trimesh.load(path, force="mesh", process=False)
    return np.asarray(m.vertices, float), np.asarray(m.faces, np.int64)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs")
    ap.add_argument("out")
    ap.add_argument("--arms", default=",".join(methods.METHODS))
    ap.add_argument("--meshes", default="")
    a = ap.parse_args()
    inp, out = Path(a.inputs), Path(a.out)
    (out / "uv").mkdir(parents=True, exist_ok=True)
    manifest = json.loads((inp / "manifest.json").read_text())
    rows_p = out / "rows.json"
    rows = json.loads(rows_p.read_text()) if rows_p.exists() else []
    done = {(r["mesh"], r["arm"]) for r in rows}
    only = set(a.meshes.split(",")) if a.meshes else None
    arms = a.arms.split(",")
    for ent in manifest:  # bounded: 16 meshes x len(arms)
        name = ent["name"]
        if only and name not in only:
            continue
        V, F = load(inp / f"{name}.glb")
        for arm in arms:
            if (name, arm) in done:
                continue
            t0 = time.perf_counter()
            row = {"mesh": name, "kind": ent["kind"], "arm": arm, "faces": int(len(F))}
            try:
                uv, sec = methods.unwrap(V, F, arm)
                row["seconds"] = round(sec, 4)
                row["wall_seconds"] = round(time.perf_counter() - t0, 3)
                m = uv_metrics(V, F, uv)
                row.update(m)
                row["qualified"] = qualified(m)
                np.savez_compressed(out / "uv" / f"{name}__{arm}.npz", uv=uv)
            except Exception as e:  # an arm that crashes is disqualified on that mesh, the run goes on
                row.update({"valid": False, "qualified": False, "error": f"{type(e).__name__}: {e}"[:600]})
                traceback.print_exc()
            rows.append(row)
            rows_p.write_text(json.dumps(rows, indent=1, default=float))
            print(f"{name:26s} {arm:26s} q={row.get('qualified')} isl={row.get('islands')} "
                  f"single={row.get('single_tri_islands')} L2={row.get('stretch_l2', float('nan')):.3f} "
                  f"flip={row.get('flipped')} ov={row.get('overlap_faces')} pack={row.get('packing', float('nan')):.3f} "
                  f"t={row.get('seconds')}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
