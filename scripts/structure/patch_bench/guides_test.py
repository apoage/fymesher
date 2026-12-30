#!/usr/bin/env python3
"""FYM-FS10 step 5: the found curves as guides for `fymesher quad --guides` (one model). Does the quad arm follow the
curves better with them? Counter: FYM-G1q loops.py (edge-on-curve share, length-weighted; closed curves as loops).

    python3 guides_test.py RUN_DIR INPUT --cli FYMESHER [--guides-level 6000] [--budgets 300,1500,6000]"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import measure as ME  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("input")
    ap.add_argument("--cli", required=True)
    ap.add_argument("--guides-level", default="6000")
    ap.add_argument("--budgets", default="300,1500,6000")
    a = ap.parse_args()
    rd = Path(a.run)
    desc = json.loads((rd / "description.json").read_text())
    polys = ME.curve_polys(desc)
    g = rd / f"guides_{a.guides_level}.json"
    rc, out = ME.run([a.cli, "validate-guides", str(g)])
    res = {"guides": g.name, "validate_rc": rc, "validate": out[-300:], "arms": {}}
    budgets = [int(x) for x in a.budgets.split(",")]
    for arm, extra in (("quad", []), ("quad_guides", ["--guides", str(g)]),
                       ("quad_flow", ["--params", '{"integer_solver":"flow"}']),
                       ("quad_flow_guides", ["--params", '{"integer_solver":"flow"}', "--guides", str(g)])):
        qd = rd / f"g5_{arm}"
        qd.mkdir(exist_ok=True)
        rc, msg = ME.run([a.cli, "quad", a.input, "--out", str(qd), "--budgets", a.budgets] + extra)
        rows = {}
        for k, b in enumerate(budgets):
            f = qd / f"lod{k}_quads_v01.obj"
            if f.exists():
                rows[b] = {**ME.obj_stats(f), **ME.score(a.cli, Path(a.input), f), **ME.curve_share(f, desc, polys)}
        res["arms"][arm] = {"rc": rc, "levels": rows, "msg": msg[-300:] if rc else ""}
        print(arm, json.dumps(rows), flush=True)
    (rd / "guides_test.json").write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
