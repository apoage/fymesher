#!/usr/bin/env python3
"""FYM-FS10 measurements: ours (run_patches levels) vs `fymesher quad` (greedy and flow integer solver) and
`fymesher decimate` at equal triangles, per model and level.

    python3 measure.py RUNS_DIR --cli FYMESHER [--only a,b] [--out rows.jsonl]

Per row: patches by type, analytic share, curves by type, triangles, budget hit, watertight (own count on the
polygon OBJ), quad share, `bench-score` sil_iou_mean + mean_vis vs the input, and the share of the detected feature
curves covered by mesh edges (FYM-G1q loop counter, scripts/guides_quads/loops.py, tol 0.2 h, length-weighted), plus
closed curves that are edge loops (<= 2 poles). Every CLI call runs under timeout + prlimit, one at a time."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "guides_quads"))
sys.path.insert(0, str(HERE.parents[0]))
import loops as LP  # noqa: E402
import models as M  # noqa: E402
from fym_io import load_any_mesh  # noqa: E402
from terms import patches as PT  # noqa: E402

LIM = ["timeout", "-s", "KILL", "900", "prlimit", "--as=12000000000"]


def run(cmd: list[str]) -> tuple[int, str]:
    r = subprocess.run(LIM + cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr[-600:]


def obj_stats(path: Path) -> dict:
    V, F = LP.read_obj(path)
    nq = sum(1 for f in F if len(f) == 4)
    tris = sum(len(f) - 2 for f in F)
    wt = PT.watertight(V, F)
    return {"triangles": int(tris), "quads": int(nq), "quad_share": round(2 * nq / max(tris, 1), 4),
            "closed": int(wt["closed"]), "boundary_edges": wt["boundary_edges"]}


def score(cli: str, ref: Path, cand: Path) -> dict:
    rc, out = run([cli, "bench-score", str(ref), str(cand), "--samples", "100000"])
    try:
        m = json.loads(out[: out.rindex("}") + 1])["metrics"]
        return {"sil_iou_mean": round(m["sil_iou_mean"], 4), "mean_vis": m["mean_vis"]}
    except (ValueError, KeyError):
        return {"score_error": out[-200:]}


def curve_share(path: Path, desc: dict, polys: list[tuple[np.ndarray, bool]]) -> dict:
    V, F = LP.read_obj(path)
    m = LP.Mesh(V, F)
    tot = cov = 0.0
    nloop = nclosed = 0
    for P, closed in polys:
        L = float(np.linalg.norm(np.diff(np.r_[P, P[:1]] if closed else P, axis=0), axis=1).sum())
        if L <= 0:
            continue
        r = LP.measure_guide(m, P, closed=closed)
        tot += L
        cov += L * r["edge_on_curve_share"]
        if closed:
            nclosed += 1
            nloop += int(bool(r.get("loop_on_curve")))
    return {"edges_on_curves": round(cov / max(tot, 1e-30), 4), "closed_curves": nclosed, "closed_curve_loops": nloop}


def curve_polys(desc: dict) -> list[tuple[np.ndarray, bool]]:
    C = np.asarray(desc["corners"], float).reshape(-1, 3)
    out = []
    for c in desc["curves"]:
        n = 2 if c["geom"]["type"] == "line" else 96
        t = np.linspace(0, 1, n + 1) if not c["closed"] else np.arange(n) / n
        out.append((PT.curve_point(c, t, C), bool(c["closed"])))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--cli", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-flow", action="store_true")
    a = ap.parse_args()
    runs = Path(a.runs)
    only = set(x for x in a.only.split(",") if x)
    out = Path(a.out) if a.out else runs / "rows.jsonl"
    rows = []
    for name, rel in M.CAD + M.ORGANIC:
        if only and name not in only:
            continue
        rd = runs / name
        if not (rd / "description.json").exists():
            continue
        inp = M.path(rel)
        if inp.suffix.lower() not in (".obj", ".glb", ".gltf"):
            # the CLI reads .obj/.glb/.gltf only: the same welded mesh run_patches saw, as an OBJ in the run dir
            Vi, Fi = load_any_mesh(inp)
            inp = rd / "input.obj"
            PT.write_obj(inp, Vi, Fi.tolist())
        desc = json.loads((rd / "description.json").read_text())
        lv = json.loads((rd / "levels.json").read_text())
        polys = curve_polys(desc)
        s = desc["summary"]
        base = {"model": name, "group": "cad" if (name, rel) in M.CAD else "organic", "declined": lv["declined"],
                "patches_by_type": {k: v for k, v in s["patches_by_type"].items() if v},
                "analytic_share": round(s["analytic_share"], 4),
                "curves_by_type": {k: v for k, v in s["curves_by_type"].items() if v},
                "open_creases": s["open_creases"], "corners": s["corners"], "describe_s": desc.get("describe_s")}
        budgets = ",".join(str(b) for b in M.LEVELS)
        arms = {"quad": [], "quad_flow": ["--params", '{"integer_solver":"flow"}']}
        if a.no_flow:
            arms.pop("quad_flow")
        qfiles: dict[str, dict[int, Path]] = {}
        for arm, extra in arms.items():
            qd = rd / arm
            qd.mkdir(exist_ok=True)
            rc, msg = run([a.cli, "quad", str(inp), "--out", str(qd), "--budgets", budgets] + extra)
            qfiles[arm] = {}
            rep = qd / "quad_report.json"
            if rep.exists():
                for k, b in enumerate(M.LEVELS):
                    f = qd / f"lod{k}_quads_v01.obj"
                    if f.exists():
                        qfiles[arm][b] = f
            (qd / "rc.txt").write_text(f"{rc}\n{msg[-2000:]}")
        for b in M.LEVELS:
            row = dict(base, level=b)
            lrow = next((r for r in lv["levels"] if r["level"] == str(b)), {})
            f = rd / f"level_{b}.obj"
            if lrow.get("ok") and f.exists():
                row["ours"] = {**obj_stats(f), "budget_hit": lrow["budget_hit"], **score(a.cli, inp, f),
                               **curve_share(f, desc, polys)}
                tri = row["ours"]["triangles"]
                dfile = rd / f"decimate_{b}.obj"
                rc, msg = run([a.cli, "decimate", str(inp), "-o", str(dfile), "--target-faces", str(tri)])
                if dfile.exists():
                    row["decimate"] = {**obj_stats(dfile), **score(a.cli, inp, dfile), **curve_share(dfile, desc, polys)}
                else:
                    row["decimate"] = {"error": msg[-200:]}
            else:
                row["ours"] = {"error": lrow.get("reason", "no level")}
            for arm in arms:
                qf = qfiles[arm].get(b)
                if qf is not None:
                    st = obj_stats(qf)
                    row[arm] = {**st, "budget_hit": st["triangles"] <= b, **score(a.cli, inp, qf),
                                **curve_share(qf, desc, polys)}
                else:
                    row[arm] = {"error": (rd / arm / "rc.txt").read_text()[:200]}
            rows.append(row)
            print(json.dumps(row), flush=True)
    with open(out, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
