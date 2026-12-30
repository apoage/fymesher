#!/usr/bin/env python3
"""FYM-QF2 acceptance: `quad.quadriflow` (fymesher built with --features quadriflow) vs the same upstream QuadriFlow
executable run standalone, on the 6 public models of docs/research/QUADRIFLOW_PATH_v01.md x 3 targets, seed 1,
-boundary. Per cell: both succeed, equal V / F counts, equal face lists (connectivity), max vertex distance relative
to the bounding-box diagonal, wall time of the module run.

  acceptance.py --fym <fymesher with quadriflow> --qf <upstream quadriflow> --work <dir> --out <json>
                [--models a,b] [--targets 750,2500,10000] [--extra normalize]

The canonical input of a cell is `<work>/<model>/canon.obj`: the model loaded by fymesher (weld exact) and saved as
OBJ (shortest round-trip f64 text). The standalone run reads that file; the module run loads it (weld raw), so both
solvers get the same doubles. Every process runs under `timeout -s KILL 900 prlimit --as=12000000000`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any

BENCH = Path(os.environ.get("FYMESHER_BENCH_DIR", os.path.expanduser("~/.cache/fymesher-bench")))
MODELS = {
    "armadillo": "converted/stanford-armadillo.obj",
    "spot": "raw/crane-spot/spot_triangulated.obj",
    "nerdy_bear": "raw/arena-instantmesh-nerdy-bear/a_nerdy_bear_wearing_glasses_and_a_bowtie.glb",
    "lincoln_mask": "raw/si-lincoln-life-mask/abraham-lincoln-mills-life-mask-150k-4096.glb",
    "spar3d_fox": "raw/arena-spar3d-fox/a_fox.glb",
    "bracket_inches": "raw/quadwild300-bracketinches/BracketInches.obj",
}
TARGETS = (750, 2500, 10000)
LIMIT = ["timeout", "-s", "KILL", "900", "prlimit", "--as=12000000000"]


def run(cmd: list[str], env: dict[str, str] | None = None) -> tuple[int, str, float]:
    t0 = time.monotonic()
    p = subprocess.run(LIMIT + cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL, env=env)
    return p.returncode, (p.stdout + p.stderr)[-2000:], time.monotonic() - t0


def read_obj(p: Path) -> tuple[list[tuple[float, float, float]], list[tuple[int, ...]]]:
    V, F = [], []
    for line in p.read_text().splitlines():
        t = line.split()
        if not t:
            continue
        if t[0] == "v":
            V.append((float(t[1]), float(t[2]), float(t[3])))
        elif t[0] == "f":
            F.append(tuple(int(x.split("/")[0]) for x in t[1:]))
    return V, F


def recipe(work: Path, cell_extra: dict[str, Any], target: int) -> Path:
    params = {"target_faces": target, "seed": 1, "preserve_boundary": True}
    params.update(cell_extra)
    r = {
        "recipe": 1, "id": "qf2-acceptance", "load": {"weld": {"mode": "raw"}},
        "steps": [
            {"do": "run", "id": "qf", "module": "quad.quadriflow", "params": params},
            {"do": "save", "id": "out", "path": "quad", "what": "artefact:quadriflow_dir", "writer": "quad.quadriflow_dir"},
        ],
    }
    p = work / f"recipe_{target}_{'_'.join(sorted(cell_extra)) or 'plain'}.json"
    p.write_text(json.dumps(r, indent=1))
    return p


def canon(fym: str, mid: str, work: Path) -> Path:
    d = work / mid
    d.mkdir(parents=True, exist_ok=True)
    c = d / "canon.obj"
    if c.exists():
        return c
    # pass 1: weld exact; pass 2: weld raw on pass 1. The OBJ loader numbers vertices in first-use order, so pass 2 is
    # the fixed point the module sees when it loads canon.obj (checked: a third pass is byte-identical).
    src = BENCH / MODELS[mid]
    for k, weld in enumerate(("exact", "raw", "raw")):
        r = {"recipe": 1, "id": "canon", "load": {"weld": {"mode": weld}},
             "steps": [{"do": "save", "id": "c", "path": "canon.obj"}]}
        rp = d / f"canon_recipe_{k}.json"
        rp.write_text(json.dumps(r))
        rc, log, _ = run([fym, "run", str(rp), str(src), "-o", str(d / f"canon_run{k}")])
        if rc != 0:
            raise SystemExit(f"canon {mid} pass {k}: rc={rc} {log}")
        src = d / f"canon_run{k}" / "canon.obj"
    if (d / "canon_run1" / "canon.obj").read_bytes() != src.read_bytes():
        raise SystemExit(f"canon {mid}: load/save is not a fixed point after 2 passes")
    # drop the `# fymesher ...` header: upstream's loader result changes with it (nerdy_bear@2500 moved 2.3 % of the
    # diagonal with the comment line present; the module writes no comment), so both sides read the same bytes
    c.write_text("".join(ln for ln in src.read_text().splitlines(keepends=True) if not ln.startswith("#")))
    return c


def cell(fym: str, qf: str, mid: str, t: int, work: Path, extra: dict[str, Any]) -> dict[str, Any]:
    c = canon(fym, mid, work)
    tag = "_".join(sorted(extra)) or "plain"
    d = work / mid / f"t{t}_{tag}"
    d.mkdir(parents=True, exist_ok=True)
    rec: dict[str, Any] = {"model": mid, "target": t, "extra": extra}
    so = d / "standalone.obj"
    rc, log, wall = run([qf, "-i", str(c), "-o", str(so), "-f", str(t), "-seed", "1", "-boundary"])
    rec["standalone"] = {"rc": rc, "wall_s": round(wall, 2), "ok": rc == 0 and so.exists()}
    env = dict(os.environ, FYMESHER_QUADRIFLOW=qf)
    out = d / "module"
    rc, log2, wall2 = run([fym, "run", str(recipe(work, extra, t)), str(c), "-o", str(out)], env=env)
    mo = out / "quad" / "lod0_quads_v01.obj"
    # FYM-BH1 / BH1v: the module run's exit 4 = LOD written over budget (kept as a candidate, the miss recorded)
    rec["module"] = {"rc": rc, "wall_s": round(wall2, 2), "ok": rc in (0, 4) and mo.exists(), "budget_missed": rc == 4}
    if rc not in (0, 4):
        rec["module"]["log"] = log2[-600:]
    if not (rec["standalone"]["ok"] and rec["module"]["ok"]):
        rec["pass"] = False
        return rec
    rj = json.loads((out / "quad" / "quadriflow_report.json").read_text())
    rec["module"]["solve_s"] = round(sum(s["seconds"] for s in rj["report"]["solves"]), 2)
    Vs, Fs = read_obj(so)
    Vm, Fm = read_obj(mo)
    cv, cf = read_obj(c)
    lo = [min(p[k] for p in cv) for k in range(3)]
    hi = [max(p[k] for p in cv) for k in range(3)]
    diag = math.dist(lo, hi) or 1.0
    same_vf = (len(Vs), len(Fs)) == (len(Vm), len(Fm))
    rec.update({
        "V": [len(Vs), len(Vm)], "F": [len(Fs), len(Fm)], "same_vf": same_vf, "same_faces": Fs == Fm,
        "max_dist_rel": (max(math.dist(a, b) for a, b in zip(Vs, Vm)) / diag) if same_vf and Vs else None,
    })
    rec["pass"] = bool(same_vf and rec["same_faces"] and rec["max_dist_rel"] is not None
                       and rec["max_dist_rel"] <= 1e-5 and wall2 < 12.0)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fym", required=True)
    ap.add_argument("--qf", required=True)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--targets", default=",".join(map(str, TARGETS)))
    ap.add_argument("--extra", default="", help="comma list of module flags set true (e.g. normalize)")
    a = ap.parse_args()
    extra = {k: True for k in a.extra.split(",") if k}
    rows = []
    for mid in a.models.split(","):
        for t in map(int, a.targets.split(",")):
            r = cell(a.fym, a.qf, mid, t, a.work, extra)
            rows.append(r)
            print(json.dumps({k: r.get(k) for k in ("model", "target", "V", "F", "same_faces", "max_dist_rel", "pass")}
                             | {"wall": r["module"]["wall_s"]}), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"rows": rows, "passed": sum(r["pass"] for r in rows), "cells": len(rows)}, indent=1))
    print(f"passed {sum(r['pass'] for r in rows)} of {len(rows)}")


if __name__ == "__main__":
    main()
