#!/usr/bin/env python3
"""FYM-G1q root cause by stage: one quad run with FYM_DEBUG_STAGES=<dir> (a CLI built from a tree that has the dumps),
then the loop counter (loops.py) on every stage mesh: s1_extract, s2_cleanup (+ caps), s3_imprint, s4_lod0_reduce,
s5_lod0_refit (+ re-projection of locked vertices), s6_lod0_final (walk, doublets, final imprint).

Usage: stages.py --cli <dbg-fymesher> --out <dir> --case name=<mesh>:<guides> [--budget 5000] [--params JSON]
Writes <out>/<name>/stages.json: per stage {mesh stats, per guide: share, turns, chain poles, loop poles}.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import loops as LP

STAGES = ("s1_extract", "s2_cleanup", "s3_imprint", "s4_lod0_reduce", "s5_lod0_refit", "s6_lod0_final")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--case", action="append", required=True)
    ap.add_argument("--budget", type=int, default=5000)
    ap.add_argument("--params", default="")
    ap.add_argument("--tag", default="g")
    a = ap.parse_args()
    for cs in a.case[:20]:
        name, rest = cs.split("=", 1)
        mesh, guides = (Path(x) for x in rest.split(":", 1))
        od = a.out / name / f"{a.tag}_{a.budget}"
        sd = od / "stages"
        sd.mkdir(parents=True, exist_ok=True)
        cmd = ["timeout", "-s", "KILL", "900", "prlimit", "--as=12000000000", a.cli, "quad", str(mesh), "--out", str(od),
               "--budgets", str(a.budget), "--guides", str(guides)]
        if a.params:
            cmd += ["--params", a.params]
        r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, FYM_DEBUG_STAGES=str(sd)))
        res = {"rc": r.returncode, "stages": {}}
        for st in STAGES:
            p = sd / f"{st}.obj"
            if p.is_file():
                m = LP.measure(p, guides)
                res["stages"][st] = {"mesh": m["mesh"], "guides": {k: {kk: v[kk] for kk in (
                    "edge_on_curve_share", "chain_turns", "chain_poles", "loop_poles", "loop_on_curve", "concentric_loops",
                    "curve_len_over_h")} for k, v in m["guides"].items()}}
        (od / "stages.json").write_text(json.dumps(res, indent=1))
        line = [f"{name:12s} rc={r.returncode}"]
        for st, v in res["stages"].items():
            g = list(v["guides"].values())
            n = max(len(g), 1)
            line.append(f"{st}: share={sum(x['edge_on_curve_share'] for x in g) / n:.2f} turns={sum(x['chain_turns'] for x in g)} "
                        f"poles={sum(x['chain_poles'] for x in g)} loops={sum(x['loop_poles'] is not None for x in g)}/{len(g)}")
        print("\n  ".join(line), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
