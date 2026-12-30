#!/usr/bin/env python3
"""FYM-BK3v: re-test of the residual probe (`fymesher bake --probe-only`) against a FULL bake + render, on 8 models x
5 budgets x 2 routes (decimate, quad) = 80 candidate low meshes.

Per candidate: probe (ms, no UVs) -> `fymesher uv` -> `fymesher bake` 1024 (CPU) -> render with the FYM-RD1 renderer
(12 views, light rig 0, 384 px; one Blender process per model renders all of its candidates) -> lit PSNR + FLIP
against the high. Reports within-model and pooled Spearman(-composite_residual, lit PSNR) and, for the router, the
same-model same-budget route pairs where the probe and the render disagree.

    python3 scripts/bake/probe_study_bk3v.py --cli <fymesher> --work $TMPDIR/probe --csv docs/perf/bk3v_probe_v01.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "study"))
import parity_bk3 as pb  # noqa: E402
import metrics as sm  # noqa: E402

RAW = Path.home() / ".cache" / "fymesher-bench" / "raw"
MODELS = [
    ("khr-water-bottle", "khr-water-bottle/WaterBottle.glb"),
    ("khr-lantern", "khr-lantern/Lantern.glb"),
    ("khr-traffic-cone", "khr-traffic-cone/TrafficCone.glb"),
    ("khr-chair-damask", "khr-chair-damask/ChairDamaskPurplegold.glb"),
    ("arena-spar3d-fox", "arena-spar3d-fox/a_fox.glb"),
    ("arena-instantmesh-nerdy-bear", "arena-instantmesh-nerdy-bear/a_nerdy_bear_wearing_glasses_and_a_bowtie.glb"),
    ("si-helen-keller-bust", "si-helen-keller-bust/HK_NPG_75_16-150k-4096.glb"),
    ("step1x3d-texture-example-000", "step1x3d-texture-example-000/000.glb"),
]
BUDGETS = [30, 15, 8, 4, 2]  # percent of the high's faces
ROUTES = ["decimate", "quad"]
VIEWS = 12


def run(argv, env, label, check=True):
    if check:
        return pb.run_checked(argv, env=env, label=label)
    import subprocess
    return subprocess.run(argv, env=env, capture_output=True, text=True)


def lim(sec, cap="12000000000"):
    return ["timeout", "-s", "KILL", str(sec), "prlimit", f"--as={cap}"]


def flip_mean(a8, b8):
    import flip_evaluator as fe
    a, b = a8.astype(np.float32) / 255.0, b8.astype(np.float32) / 255.0
    m = (a[..., 3] > 0) | (b[..., 3] > 0)
    fm, _, _ = fe.evaluate(np.ascontiguousarray(a[..., :3]), np.ascontiguousarray(b[..., :3]), "LDR")
    return float(np.asarray(fm)[m].mean())


def make_candidate(cli, high, route, target, d, env):
    raw = d / "raw.glb"
    if route == "decimate":
        run(lim(600) + [str(cli), "decimate", str(high), "-o", str(raw), "--target-faces", str(target), "--allow-open"], env, "decimate")
    else:
        qd = d / "quad"
        cp = run(lim(900) + [str(cli), "quad", str(high), "-o", str(qd), "--budgets", str(target), "--allow-open"], env, "quad", check=False)
        lods = sorted(qd.glob("lod*_v01.glb")) if qd.is_dir() else []
        lods = [p for p in lods if "quads" not in p.name and "guides" not in p.name]
        if cp.returncode != 0 or not lods:
            return None, f"quad exit {cp.returncode}: {cp.stderr[-300:]}"
        shutil.copy(lods[0], raw)
        shutil.rmtree(qd, ignore_errors=True)
    return raw, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    cli = Path(a.cli).resolve()
    work = Path(a.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    env = pb.isolated_blender_env(work)
    state = work / "probe_bk3v.json"
    saved = json.loads(state.read_text()) if state.is_file() else {}
    only = {x for x in a.only.split(",") if x}
    for mid, rel in MODELS:
        if only and mid not in only:
            continue
        high = RAW / rel
        hf = int(json.loads(run(lim(300) + [str(cli), "info", str(high)], env, "info").stdout)["quality"]["faces"])
        mdir = work / mid
        cands = [{"name": "ref"}]
        todo = []
        for route in ROUTES:
            for pct in BUDGETS:
                key = f"{mid}|{route}|{pct}"
                if key in saved and "lit_psnr" in saved[key]:
                    continue
                d = mdir / f"{route}_{pct}"
                d.mkdir(parents=True, exist_ok=True)
                target = max(200, int(hf * pct / 100))
                row = {"model_id": mid, "route": route, "budget_pct": pct, "high_faces": hf, "target": target}
                try:
                    raw, err = make_candidate(cli, high, route, target, d, env)
                    if raw is None:
                        row["error"] = err
                        saved[key] = row
                        continue
                    t0 = time.perf_counter()
                    pdoc = json.loads(run(lim(300) + [str(cli), "bake", "--high", str(high), "--low", str(raw), "--probe-only"], env, "probe").stdout)
                    row["probe_cli_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                    for k in ("low_faces", "probe_seconds", "height_rms_rel", "normal_energy_mean", "color_energy_mean", "composite_residual"):
                        row[k] = pdoc.get(k)
                    uvp = d / "uv.glb"
                    run(lim(600) + [str(cli), "uv", str(raw), "-o", str(uvp), "--texture-size", "1024", "--margin-px", "6", "--allow-open"], env, "uv")
                    t1 = time.perf_counter()
                    run(lim(900) + [str(cli), "bake", "--high", str(high), "--low", str(uvp), "-o", str(d / "bake"), "--size", "1024",
                                    "--maps", "basecolor,normal,ao,metalrough,emission", "--margin-px", "6", "--rays", "32", "--backend", "cpu"], env, "bake")
                    row["bake_s"] = round(time.perf_counter() - t1, 2)
                    rep = json.loads((d / "bake" / "bake_report.json").read_text())
                    row["bvh_s"] = rep.get("stage_seconds", {}).get("bvh")
                    cands.append({"name": f"{route}_{pct}", "path": str(d / "bake" / "low_baked.glb")})
                    todo.append((key, route, pct))
                except Exception as e:  # noqa: BLE001  (a failed candidate is a row, not a crash)
                    row["error"] = str(e)[-400:]
                saved[key] = row
                state.write_text(json.dumps(saved, indent=2))
        if todo:
            ren = mdir / "renders"
            job = ren / "job.json"
            ren.mkdir(parents=True, exist_ok=True)
            job.write_text(json.dumps({"source": str(high), "res": 384, "samples": 16, "out": str(ren), "cands": cands}))
            # rig 0 only: the renderer renders 3 rigs; we score r0 (12 views)
            run(["orch-res", "run", "blender", "--", "timeout", "-s", "KILL", "3000", "prlimit", "--as=10000000000", "blender", "-b",
                 "--factory-startup", "-P", str(REPO / "scripts" / "rd" / "_blender_rd_render.py"), "--", str(job)], env, f"render {mid}")
            for key, route, pct in todo:
                ps, fl = [], []
                for v in range(VIEWS):
                    a8 = sm.load_rgba(ren / "ref" / f"r0_v{v}.png")
                    b8 = sm.load_rgba(ren / f"{route}_{pct}" / f"r0_v{v}.png")
                    ps.append(sm.psnr(a8, b8))
                    fl.append(flip_mean(a8, b8))
                saved[key]["lit_psnr"] = round(float(np.mean(ps)), 3)
                saved[key]["flip"] = round(float(np.mean(fl)), 5)
            state.write_text(json.dumps(saved, indent=2))
            for key, route, pct in todo:
                shutil.rmtree(mdir / f"{route}_{pct}" / "bake", ignore_errors=True)
            shutil.rmtree(ren, ignore_errors=True)
        print(f"[model] {mid} done", flush=True)
    rows = [r for r in saved.values() if "lit_psnr" in r]
    summary = {"cells": len(rows), "errors": [k for k, r in saved.items() if "error" in r]}

    def rho(rs, key="lit_psnr"):
        if len(rs) < 3:
            return None
        return round(float(spearmanr([-r["composite_residual"] for r in rs], [r[key] for r in rs]).correlation), 4)

    summary["pooled_spearman_lit"] = rho(rows)
    summary["pooled_spearman_flip"] = rho([{**r, "neg_flip": -r["flip"]} for r in rows], "neg_flip")
    summary["within_model"] = {m: rho([r for r in rows if r["model_id"] == m]) for m, _ in MODELS}
    summary["within_model_route"] = {f"{m}|{rt}": rho([r for r in rows if r["model_id"] == m and r["route"] == rt]) for m, _ in MODELS for rt in ROUTES}
    pairs, disagree = 0, []
    for m, _ in MODELS:
        for pct in BUDGETS:
            d = [r for r in rows if r["model_id"] == m and r["budget_pct"] == pct and r["route"] == "decimate"]
            q = [r for r in rows if r["model_id"] == m and r["budget_pct"] == pct and r["route"] == "quad"]
            if d and q:
                pairs += 1
                probe_says = "decimate" if d[0]["composite_residual"] < q[0]["composite_residual"] else "quad"
                render_says = "decimate" if d[0]["lit_psnr"] > q[0]["lit_psnr"] else "quad"
                if probe_says != render_says:
                    disagree.append({"model": m, "pct": pct, "probe": probe_says, "render": render_says,
                                     "comp_dec": d[0]["composite_residual"], "comp_quad": q[0]["composite_residual"],
                                     "psnr_dec": d[0]["lit_psnr"], "psnr_quad": q[0]["lit_psnr"]})
    summary["route_pairs"] = pairs
    summary["route_pairs_disagree"] = disagree
    ms = sorted(r["probe_seconds"] * 1000 for r in rows if r.get("probe_seconds") is not None)
    summary["probe_ms_median"] = ms[len(ms) // 2] if ms else None
    (work / "probe_summary.json").write_text(json.dumps(summary, indent=2))
    cols = ["model_id", "route", "budget_pct", "high_faces", "target", "low_faces", "probe_seconds", "probe_cli_ms",
            "height_rms_rel", "normal_energy_mean", "color_energy_mean", "composite_residual", "bake_s", "bvh_s", "lit_psnr", "flip", "error"]
    Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
    with open(a.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for k in sorted(saved):
            w.writerow(saved[k])
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
