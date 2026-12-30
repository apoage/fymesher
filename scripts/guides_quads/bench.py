#!/usr/bin/env python3
"""FYM-G1q bench: quad runs with / without guides per arm; the loop counter (loops.py) on each LOD0 quads OBJ.

Usage: bench.py --cli <fymesher> --out <dir> --case name=<mesh.obj>:<guides.json> [--case ...]
                [--budgets 5000] [--arms none,g,g_noimprint,g_extra2,flow_none,flow_g] [--score]
Arms: <solver>_<guides> with solver greedy (no prefix) or flow_; guides: none | g (as given) | g_noimprint
(guide.imprint false) | g_extra2 (every loop gets extra_loops 2) | g_<json> via --arm-params name='<QuadParams JSON>'.
Writes <out>/rows.json (one row per case x arm x budget). Every CLI call: timeout 900 s, address space 12 GB.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import loops as LP

ARMS = {
    "none": ({}, None),
    "g": ({}, "as"),
    "g_noimprint": ({"guide": {"imprint": False}}, "as"),
    "g_extra2": ({}, "extra2"),
    "flow_none": ({"integer_solver": "flow"}, None),
    "flow_g": ({"integer_solver": "flow"}, "as"),
    "flow_g_noimprint": ({"integer_solver": "flow", "guide": {"imprint": False}}, "as"),
}


def run(cmd: list[str], timeout: int = 900) -> subprocess.CompletedProcess:
    return subprocess.run(["timeout", "-s", "KILL", str(timeout), "prlimit", "--as=12000000000"] + cmd,
                          capture_output=True, text=True)


def guides_variant(src: Path, how: str, out: Path) -> Path:
    if how == "as":
        return src
    g = json.loads(src.read_text())
    if how == "extra2":
        for lp in g["loops"]:
            lp["extra_loops"] = 2
    p = out / f"guides_{how}.json"
    p.write_text(json.dumps(g))
    return p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--case", action="append", required=True)
    ap.add_argument("--budgets", default="5000")
    ap.add_argument("--arms", default="none,g")
    ap.add_argument("--arm-params", action="append", default=[], help="name=<QuadParams JSON> (guides as given)")
    ap.add_argument("--score", action="store_true", help="bench-score mean_vis of lod0 against the input")
    ap.add_argument("--keep-env", default="", help="KEY=VAL;... extra environment for the quad runs")
    a = ap.parse_args()
    arms = dict(ARMS)
    for s in a.arm_params:
        k, v = s.split("=", 1)
        js = json.loads(v)
        arms[k] = (js, None if k.endswith("none") else "as")
    a.out.mkdir(parents=True, exist_ok=True)
    rows_path = a.out / "rows.json"
    rows = json.loads(rows_path.read_text()) if rows_path.is_file() else []
    have = {(r["case"], r["arm"], r["budget"]) for r in rows}
    for cs in a.case[:20]:
        name, rest = cs.split("=", 1)
        mesh, guides = (Path(x) for x in rest.split(":", 1))
        for b in [int(x) for x in a.budgets.split(",")][:4]:
            for arm in a.arms.split(",")[:12]:
                if (name, arm, b) in have:
                    continue
                params, gh = arms[arm]
                od = a.out / name / f"{arm}_{b}"
                od.mkdir(parents=True, exist_ok=True)
                cmd = [a.cli, "quad", str(mesh), "--out", str(od), "--budgets", str(b)]
                if params:
                    cmd += ["--params", json.dumps(params)]
                if gh:
                    cmd += ["--guides", str(guides_variant(guides, gh, od))]
                t0 = time.perf_counter()
                r = run(cmd)
                row = {"case": name, "arm": arm, "budget": b, "rc": r.returncode,
                       "seconds": round(time.perf_counter() - t0, 2), "params": params, "guides_variant": gh}
                q = od / "lod0_quads_v01.obj"
                if r.returncode in (0, 3) and q.is_file():
                    res = LP.measure(q, guides)
                    row.update(res)
                    rep = json.loads((od / "quad_report.json").read_text()) if (od / "quad_report.json").is_file() else {}
                    wt = rep.get("watertight_check") or (rep.get("lods") or [{}])[0].get("watertight_check")
                    row["watertight_check"] = wt
                    if a.score:
                        s = run([a.cli, "bench-score", str(od / "lod0_v01.glb"), str(mesh)])
                        try:
                            js = json.loads(s.stdout)
                            row["mean_vis"] = js.get("metrics", js).get("mean_vis")
                        except json.JSONDecodeError:
                            row["mean_vis"] = None
                else:
                    row["stderr"] = r.stderr[-400:]
                rows.append(row)
                rows_path.write_text(json.dumps(rows, indent=1))
                gs = row.get("guides") if isinstance(row.get("guides"), dict) else {}
                sh = [v["edge_on_curve_share"] for v in gs.values()] if gs else []
                lp = [v["loop_on_curve"] for v in gs.values()] if gs else []
                print(f"{name:12s} {arm:18s} {b:6d} rc={r.returncode} {row['seconds']:6.1f}s "
                      f"share={[round(x, 2) for x in sh]} loops={sum(lp)}/{len(lp)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
