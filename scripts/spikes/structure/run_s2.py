#!/usr/bin/env python3
"""FYM-S2: End-to-end benchmark runner (synthetic 15 x r0/2/4 + 6 real gallery models x 3 budgets x 5 arms).

Arms:
  - structure    : structure_arm.py (found functions -> manifold3d emit + cooked residual / fallback)
  - decimate     : fymesher decimate --target-faces B
  - voxel        : fymesher voxel --faces B
  - bl_collapse  : Blender Decimate COLLAPSE (via orch-res run blender -- timeout -s KILL 900 blender -b ...)
  - bl_planar    : Blender Decimate DISSOLVE planar + COLLAPSE (via orch-res run blender -- ...)

Budgets (3 per model):
  - 1%    : max(36, round(0.01 * F_in))
  - 0.25% : max(24, round(0.0025 * F_in))
  - min   : 'as few as the program needs' (structure_arm --budget min); baselines get structure's emitted tris

Scoring:
  - Synthetic: fymesher bench-score vs CLEAN DESIGN (--design) AND vs noisy input
  - Real     : fymesher bench-score vs original input (200k samples)

Every run is bounded by `timeout -s KILL 900 prlimit --as=12000000000` (at most 2 in parallel).
Writes intermediate meshes/scores under `$TMPDIR/s2_bench/` and final CSVs / summaries under `--out-dir`
(default `out/structure_v01/`). Never writes to `~/.cache/fymesher-bench`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "structure"))  # FYM-FS1: library modules promoted to scripts/structure/
import emit_mesh as E  # noqa: E402
import gen_testset as G  # noqa: E402
import widened as W  # noqa: E402
from common import find_cli, save_obj  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
BENCH_CACHE = Path.home() / ".cache/fymesher-bench"
DEFAULT_OUT_DIR = REPO_ROOT / "out/structure_v01"
PRLIMIT_BYTES = 12_000_000_000
TIMEOUT_S = 900
ARMS = ("structure", "decimate", "voxel", "bl_collapse", "bl_planar")
BUDGET_LABELS = ("1%", "0.25%", "min")

# 4 CAD-like / hard-surface real models + 1 organic + 1 scan negative controls (public only, from FYM-G1 gallery list)
REAL_MODELS: list[dict[str, Any]] = [
    {"id": "gopro_clamp",   "role": "CAD",          "rel": "converted/t10k-1483721-gopro-longboard-clamp.obj", "az": 38.0, "el": 28.0, "rot": (0.0, 0.0, 0.0)},
    {"id": "drill_press",   "role": "hard-surface", "rel": "raw/ph-drill-press-01/drill_press_01_1k.gltf",     "az": 38.0, "el": 20.0, "rot": (90.0, 0.0, 0.0)},
    {"id": "deltic_engine", "role": "hard-surface", "rel": "converted/t10k-134705-napier-deltic-engine.obj",   "az": 38.0, "el": 24.0, "rot": (0.0, 0.0, 0.0)},
    {"id": "flight_helmet", "role": "hard-surface", "rel": "raw/khr-flight-helmet/FlightHelmet.gltf",          "az": 32.0, "el": 18.0, "rot": (90.0, 0.0, 0.0)},
    {"id": "nerdy_bear",    "role": "organic-neg",  "rel": "raw/arena-instantmesh-nerdy-bear/a_nerdy_bear_wearing_glasses_and_a_bowtie.glb", "az": 210.0, "el": 18.0, "rot": (90.0, 0.0, 0.0)},
    {"id": "lincoln_mask",  "role": "scan-neg",     "rel": "raw/si-lincoln-life-mask/abraham-lincoln-mills-life-mask-150k-4096.glb",        "az": 28.0, "el": 15.0, "rot": (90.0, 0.0, 0.0)},
]


def _bounded_cmd(cmd: list[str], timeout_s: int = TIMEOUT_S) -> list[str]:
    return ["timeout", "-s", "KILL", str(timeout_s), "prlimit", f"--as={PRLIMIT_BYTES}"] + cmd


def _run(cmd: list[str], env: dict[str, str] | None = None) -> tuple[int, str, str, float]:
    t0 = time.monotonic()
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    return r.returncode, r.stdout, r.stderr, round(time.monotonic() - t0, 3)


def _count_obj_faces(path: Path) -> int:
    if not path.is_file():
        return 0
    cnt = 0
    with open(path, "r", errors="replace") as f:
        for line in f:
            if line.startswith("f "):
                cnt += 1
    return cnt


def _run_bench_score(
    cli: Path, ref: Path, cand: Path, design: Path | None, samples: int, out_json: Path, resume: bool
) -> dict[str, Any]:
    if resume and out_json.is_file():
        try:
            return json.loads(out_json.read_text())
        except Exception:
            pass
    if not cand.is_file() or _count_obj_faces(cand) == 0:
        d = {"ok": False, "error": "empty_or_missing_candidate"}
        out_json.write_text(json.dumps(d))
        return d
    cmd = [str(cli), "bench-score", str(ref), str(cand), "--samples", str(samples), "--seed", "1", "--json"]
    if design is not None:
        cmd += ["--design", str(design)]
    rc, out, err, sec = _run(_bounded_cmd(cmd))
    if rc != 0:
        d = {"ok": False, "rc": rc, "error": err.strip()[:300], "seconds": sec}
        out_json.write_text(json.dumps(d))
        return d
    data = json.loads(out)
    data["ok"] = True
    data["score_seconds"] = sec
    out_json.write_text(json.dumps(data))
    return data


def _run_fymesher_arm(
    cli: Path, arm: str, inp: Path, out: Path, budget: int, rep_json: Path, resume: bool
) -> dict[str, Any]:
    if resume and out.is_file() and _count_obj_faces(out) > 0 and rep_json.is_file():
        try:
            return json.loads(rep_json.read_text())
        except Exception:
            pass
    b = max(4, int(budget))
    if arm == "decimate":
        cmd = [str(cli), "decimate", str(inp), "-o", str(out), "--target-faces", str(b)]
    elif arm == "voxel":
        cmd = [str(cli), "voxel", str(inp), "-o", str(out), "--faces", str(b)]
    else:
        raise ValueError(arm)
    rc, so, se, sec = _run(_bounded_cmd(cmd))
    ok = (rc == 0) and out.is_file() and _count_obj_faces(out) > 0
    rep = {"ok": ok, "arm": arm, "budget": b, "tris": _count_obj_faces(out) if ok else 0, "rc": rc, "seconds": sec}
    if not ok:
        rep["error"] = se.strip()[:300]
    rep_json.write_text(json.dumps(rep))
    return rep


def _run_structure_arm(
    py: str, cli: Path, inp: Path, out: Path, budget: int | str, cache_json: Path, rep_json: Path, resume: bool
) -> dict[str, Any]:
    if resume and out.is_file() and _count_obj_faces(out) > 0 and rep_json.is_file():
        try:
            return json.loads(rep_json.read_text())
        except Exception:
            pass
    script = Path(__file__).parent / "structure_arm.py"
    cmd = [
        py, str(script), str(inp),
        "--budget", str(budget),
        "-o", str(out),
        "--fymesher-bin", str(cli),
        "--cache-json", str(cache_json),
        "--report", str(rep_json),
        "--timeout", str(TIMEOUT_S - 30),
    ]
    rc, so, se, sec = _run(_bounded_cmd(cmd))
    if rc == 0 and rep_json.is_file():
        rep = json.loads(rep_json.read_text())
        rep["ok"] = bool(rep.get("emit", {}).get("ok")) and out.is_file() and _count_obj_faces(out) > 0
        rep["tris"] = _count_obj_faces(out)
        rep["wall_seconds"] = sec
        rep_json.write_text(json.dumps(rep))
        return rep
    rep = {"ok": False, "rc": rc, "error": se.strip()[-400:], "tris": 0, "wall_seconds": sec}
    rep_json.write_text(json.dumps(rep))
    return rep


def _run_blender_batch(jobs: list[dict[str, Any]], scratch: Path, tag: str, batch_size: int = 24) -> dict[str, dict[str, Any]]:
    """Run all pending Blender baseline jobs in bounded batches under `orch-res run blender --`."""
    script = Path(__file__).parent / "blender_baseline.py"
    results: dict[str, dict[str, Any]] = {}
    todo = []
    for j in jobs:
        rep_p = Path(j["rep_json"])
        out_p = Path(j["output"])
        if j.get("resume") and out_p.is_file() and _count_obj_faces(out_p) > 0 and rep_p.is_file():
            try:
                results[j["id"]] = json.loads(rep_p.read_text())
                continue
            except Exception:
                pass
        todo.append(j)
    if not todo:
        return results

    for b_idx in range(0, len(todo), batch_size):
        chunk = todo[b_idx : b_idx + batch_size]
        jf = scratch / f"bl_jobs_{tag}_{b_idx}.json"
        rf = scratch / f"bl_rep_{tag}_{b_idx}.json"
        jf.write_text(json.dumps(chunk))
        cmd = [
            "orch-res", "run", "blender", "--",
            "timeout", "-s", "KILL", str(TIMEOUT_S),
            "blender", "-b", "--factory-startup",
            "-P", str(script), "--", str(jf), str(rf),
        ]
        rc, so, se, sec = _run(cmd)
        print(f"[blender {tag} batch {b_idx // batch_size + 1}] {len(chunk)} jobs -> rc={rc} ({sec:.1f}s)", flush=True)
        if rf.is_file():
            for entry in json.loads(rf.read_text()):
                jmatch = next((x for x in chunk if x["id"] == entry["id"]), None)
                if jmatch:
                    Path(jmatch["rep_json"]).write_text(json.dumps(entry))
                results[entry["id"]] = entry
        else:
            for j in chunk:
                entry = {"id": j["id"], "ok": False, "rc": rc, "error": se.strip()[-300:], "tris": 0}
                Path(j["rep_json"]).write_text(json.dumps(entry))
                results[j["id"]] = entry
    return results


# ---------------------------------------------------------------- synthetic suite

def run_synthetic_suite(
    scratch: Path, out_dir: Path, cli: Path, py: str, roundings: list[int], workers: int, resume: bool, samples: int
) -> list[dict[str, Any]]:
    syn_dir = scratch / "synthetic"
    mesh_dir = syn_dir / "meshes"
    des_dir = syn_dir / "designs"
    runs_dir = syn_dir / "runs"
    for d in (mesh_dir, des_dir, runs_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Generate clean designs (15) + noisy inputs (15 x roundings)
    print(f"=== [SYNTHETIC] Generating {len(G.OBJECTS)} objects x roundings {roundings} ===", flush=True)
    items: list[dict[str, Any]] = []
    for name in G.OBJECTS:
        des_obj = des_dir / f"{name}_design.obj"
        for r in roundings:
            stem = f"{name}_r{r}"
            in_obj = mesh_dir / f"{stem}.obj"
            gt_path = mesh_dir / f"{stem}.gt.json"
            if not (resume and in_obj.is_file() and gt_path.is_file() and des_obj.is_file()):
                V, F, gt = G.build(name, r, n=161, noise=0.002)
                save_obj(in_obj, V, F)
                gt["grid_n"] = 161
                gt_path.write_text(json.dumps(gt))
                if not des_obj.is_file():
                    Vd, Fd = E.build_clean_design(gt, cyl_segs=128, sph_segs=64)
                    save_obj(des_obj, Vd, Fd)
            n_in = _count_obj_faces(in_obj)
            gt = json.loads(gt_path.read_text())
            items.append({
                "suite": "synthetic",
                "model": name,
                "rounding": r,
                "stem": stem,
                "input": in_obj,
                "design": des_obj,
                "n_in": n_in,
                "program_exact": bool(gt.get("program_exact", False)),
            })

    # 2. Run structure_arm FIRST for all 3 budgets (1%, 0.25%, min) so we know exact `min` tri count for baselines!
    print(f"=== [SYNTHETIC] Running structure_arm on {len(items)} items (workers={workers}) ===", flush=True)

    def _do_struct_item(it: dict[str, Any]) -> dict[str, Any]:
        mdir = runs_dir / it["stem"]
        mdir.mkdir(parents=True, exist_ok=True)
        cache_j = mdir / "analysis_cache.json"
        n_in = it["n_in"]
        b_map: dict[str, int | str] = {
            "1%": max(36, int(round(0.01 * n_in))),
            "0.25%": max(24, int(round(0.0025 * n_in))),
            "min": "min",
        }
        reps = {}
        # Run 'min' first so cache is built once and reused for 0.25% and 1%!
        for bl in ("min", "0.25%", "1%"):
            tag = bl.replace("%", "pct")
            out_o = mdir / f"structure_{tag}.obj"
            rep_j = mdir / f"structure_{tag}.rep.json"
            reps[bl] = _run_structure_arm(py, cli, it["input"], out_o, b_map[bl], cache_j, rep_j, resume)
        return {"stem": it["stem"], "reps": reps, "cache_json": str(cache_j)}

    struct_res: dict[str, Any] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_do_struct_item, items):
            struct_res[res["stem"]] = res
            r_min = res["reps"]["min"]
            em = r_min.get("emit", {})
            print(f"  [struct] {res['stem']:18s}: mode={em.get('mode','?'):22s} terms={em.get('program_terms',0)} min_tris={r_min.get('tris',0):4d} expl={em.get('explained_surface_share',0):.2f} t={r_min.get('wall_seconds',0):.1f}s", flush=True)

    # 3. Build exact budget table per item (baselines get structure's emitted tris for 'min'!)
    bl_jobs: list[dict[str, Any]] = []
    fym_tasks: list[tuple[dict[str, Any], str, str, int, Path, Path]] = []
    for it in items:
        mdir = runs_dir / it["stem"]
        n_in = it["n_in"]
        s_min_tris = max(12, int(struct_res[it["stem"]]["reps"]["min"].get("tris", 0) or max(60, round(0.001 * n_in))))
        it["budgets"] = {
            "1%": max(36, int(round(0.01 * n_in))),
            "0.25%": max(24, int(round(0.0025 * n_in))),
            "min": s_min_tris,
        }
        for bl in BUDGET_LABELS:
            tag = bl.replace("%", "pct")
            b_val = it["budgets"][bl]
            for arm in ("decimate", "voxel"):
                out_o = mdir / f"{arm}_{tag}.obj"
                rep_j = mdir / f"{arm}_{tag}.rep.json"
                fym_tasks.append((it, bl, arm, b_val, out_o, rep_j))
            for arm in ("bl_collapse", "bl_planar"):
                out_o = mdir / f"{arm}_{tag}.obj"
                rep_j = mdir / f"{arm}_{tag}.rep.json"
                bl_jobs.append({
                    "id": f"{it['stem']}__{arm}__{tag}",
                    "arm": arm,
                    "input": str(it["input"]),
                    "output": str(out_o),
                    "budget": b_val,
                    "rep_json": str(rep_j),
                    "resume": resume,
                })

    print(f"=== [SYNTHETIC] Running fymesher baselines ({len(fym_tasks)} jobs, workers={workers}) ===", flush=True)
    fym_res: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(_run_fymesher_arm, cli, arm, it["input"], out_o, b_val, rep_j, resume): f"{it['stem']}__{arm}__{bl.replace('%','pct')}"
            for it, bl, arm, b_val, out_o, rep_j in fym_tasks
        }
        for fut in concurrent.futures.as_completed(futs):
            fym_res[futs[fut]] = fut.result()

    print(f"=== [SYNTHETIC] Running Blender baselines ({len(bl_jobs)} jobs in batches) ===", flush=True)
    bl_res = _run_blender_batch(bl_jobs, syn_dir, "syn", batch_size=24)

    # 4. Score ALL cells with fymesher bench-score (against CLEAN DESIGN and against NOISY INPUT)
    score_jobs = []
    for it in items:
        mdir = runs_dir / it["stem"]
        for bl in BUDGET_LABELS:
            tag = bl.replace("%", "pct")
            for arm in ARMS:
                cand = mdir / f"{arm}_{tag}.obj"
                sc_des = mdir / f"{arm}_{tag}.score_design.json"
                sc_inp = mdir / f"{arm}_{tag}.score_input.json"
                score_jobs.append((it, bl, arm, cand, sc_des, sc_inp))

    print(f"=== [SYNTHETIC] Scoring {len(score_jobs)} cells (vs design + vs input, samples={samples}) ===", flush=True)

    def _do_score(job):
        it, bl, arm, cand, sc_des, sc_inp = job
        d_des = _run_bench_score(cli, it["input"], cand, it["design"], samples, sc_des, resume)
        d_inp = _run_bench_score(cli, it["input"], cand, None, samples, sc_inp, resume)
        return (it["stem"], bl, arm, d_des, d_inp)

    scores: dict[tuple[str, str, str], tuple[dict[str, Any], dict[str, Any]]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for stem, bl, arm, d_des, d_inp in ex.map(_do_score, score_jobs):
            scores[(stem, bl, arm)] = (d_des, d_inp)

    # 5. Assemble flat CSV rows
    rows = []
    for it in items:
        stem = it["stem"]
        mdir = runs_dir / stem
        cache_data = json.loads(Path(struct_res[stem]["cache_json"]).read_text()) if Path(struct_res[stem]["cache_json"]).is_file() else {}
        for bl in BUDGET_LABELS:
            tag = bl.replace("%", "pct")
            b_val = it["budgets"][bl]
            for arm in ARMS:
                key = f"{stem}__{arm}__{tag}"
                if arm == "structure":
                    arm_rep = struct_res[stem]["reps"][bl]
                    sec = arm_rep.get("wall_seconds", arm_rep.get("total_seconds", 0.0))
                    mode = arm_rep.get("emit", {}).get("mode", "")
                    expl = arm_rep.get("emit", {}).get("explained_surface_share", 0.0)
                    terms = arm_rep.get("emit", {}).get("program_terms", 0)
                    sym_app = arm_rep.get("emit", {}).get("symmetry_applied", False)
                elif arm in ("decimate", "voxel"):
                    arm_rep = fym_res.get(key, {})
                    sec = arm_rep.get("seconds", 0.0)
                    mode, expl, terms, sym_app = arm, "", "", False
                else:
                    arm_rep = bl_res.get(key, {})
                    sec = arm_rep.get("seconds", 0.0)
                    mode, expl, terms, sym_app = arm, "", "", False

                d_des, d_inp = scores[(stem, bl, arm)]
                md = d_des.get("metrics", {}) if d_des.get("ok") else {}
                mi = d_inp.get("metrics", {}) if d_inp.get("ok") else {}
                rows.append({
                    "suite": "synthetic",
                    "model": it["model"],
                    "rounding": it["rounding"],
                    "stem": stem,
                    "program_exact": it["program_exact"],
                    "input_tris": it["n_in"],
                    "budget_label": bl,
                    "budget_tris": b_val,
                    "arm": arm,
                    "ok": bool(arm_rep.get("ok") and d_des.get("ok")),
                    "tris_out": _count_obj_faces(mdir / f"{arm}_{tag}.obj"),
                    "mean_vis": md.get("mean_vis"),
                    "haus_vis": md.get("haus_vis"),
                    "sil_iou_min": md.get("sil_iou_min"),
                    "normal_dev_vis_deg": md.get("normal_dev_vis_deg"),
                    "sliver_area_share": md.get("sliver_area_share"),
                    "boundary_edges": md.get("boundary_edges"),
                    "hidden_area_share": md.get("hidden_area_share"),
                    "watertight": md.get("watertight"),
                    "mean_vis_in": mi.get("mean_vis"),
                    "haus_vis_in": mi.get("haus_vis"),
                    "sil_iou_min_in": mi.get("sil_iou_min"),
                    "normal_dev_vis_deg_in": mi.get("normal_dev_vis_deg"),
                    "mode": mode,
                    "explained_share": expl,
                    "program_terms": terms,
                    "symmetry_applied": sym_app,
                    "sym_planes_found": len(cache_data.get("symmetry", {}).get("planes", [])),
                    "seconds": sec,
                    "mesh_path": str(mdir / f"{arm}_{tag}.obj"),
                })

    _write_csv(out_dir / "synthetic_results.csv", rows)
    return rows


# ---------------------------------------------------------------- real gallery suite

def run_real_suite(
    scratch: Path, out_dir: Path, cli: Path, py: str, workers: int, resume: bool, samples: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    real_dir = scratch / "real"
    runs_dir = real_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    items = []
    for m in REAL_MODELS:
        src = BENCH_CACHE / m["rel"]
        if not src.is_file():
            raise FileNotFoundError(f"missing gallery model: {src}")
        mdir = runs_dir / m["id"]
        mdir.mkdir(parents=True, exist_ok=True)
        welded = mdir / "input_welded.obj"
        if not (resume and welded.is_file() and _count_obj_faces(welded) > 0):
            V, F = W.load_any_mesh(src, weld=True)
            save_obj(welded, V, F)
        n_in = _count_obj_faces(welded)
        items.append(dict(m, src=src, input=welded, n_in=n_in, mdir=mdir))

    # 1. Run structure_arm (min, 0.25%, 1%) sequentially/2-way
    print(f"=== [REAL] Running structure_arm on {len(items)} gallery models (workers={workers}) ===", flush=True)

    def _do_struct_real(it: dict[str, Any]) -> dict[str, Any]:
        mdir = it["mdir"]
        cache_j = mdir / "analysis_cache.json"
        n_in = it["n_in"]
        b_map: dict[str, int | str] = {
            "1%": max(36, int(round(0.01 * n_in))),
            "0.25%": max(24, int(round(0.0025 * n_in))),
            "min": "min",
        }
        reps = {}
        for bl in ("min", "0.25%", "1%"):
            tag = bl.replace("%", "pct")
            out_o = mdir / f"structure_{tag}.obj"
            rep_j = mdir / f"structure_{tag}.rep.json"
            reps[bl] = _run_structure_arm(py, cli, it["input"], out_o, b_map[bl], cache_j, rep_j, resume)
        return {"id": it["id"], "reps": reps, "cache_json": str(cache_j)}

    struct_res: dict[str, Any] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_do_struct_real, items):
            struct_res[res["id"]] = res
            r_min = res["reps"]["min"]
            em = r_min.get("emit", {})
            print(f"  [struct] {res['id']:14s}: mode={em.get('mode','?'):22s} terms={em.get('program_terms',0)} min_tris={r_min.get('tris',0):4d} expl={em.get('explained_surface_share',0):.3f} t={r_min.get('wall_seconds',0):.1f}s", flush=True)

    # 2. Run fymesher & Blender baselines at exact same budgets
    fym_tasks = []
    bl_jobs = []
    for it in items:
        mdir = it["mdir"]
        n_in = it["n_in"]
        s_min_tris = max(12, int(struct_res[it["id"]]["reps"]["min"].get("tris", 0) or max(60, round(0.001 * n_in))))
        it["budgets"] = {
            "1%": max(36, int(round(0.01 * n_in))),
            "0.25%": max(24, int(round(0.0025 * n_in))),
            "min": s_min_tris,
        }
        for bl in BUDGET_LABELS:
            tag = bl.replace("%", "pct")
            b_val = it["budgets"][bl]
            for arm in ("decimate", "voxel"):
                fym_tasks.append((it, bl, arm, b_val, mdir / f"{arm}_{tag}.obj", mdir / f"{arm}_{tag}.rep.json"))
            for arm in ("bl_collapse", "bl_planar"):
                bl_jobs.append({
                    "id": f"{it['id']}__{arm}__{tag}",
                    "arm": arm,
                    "input": str(it["input"]),
                    "output": str(mdir / f"{arm}_{tag}.obj"),
                    "budget": b_val,
                    "rep_json": str(mdir / f"{arm}_{tag}.rep.json"),
                    "resume": resume,
                })

    print(f"=== [REAL] Running fymesher baselines ({len(fym_tasks)} jobs) ===", flush=True)
    fym_res: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(_run_fymesher_arm, cli, arm, it["input"], out_o, b_val, rep_j, resume): f"{it['id']}__{arm}__{bl.replace('%','pct')}"
            for it, bl, arm, b_val, out_o, rep_j in fym_tasks
        }
        for fut in concurrent.futures.as_completed(futs):
            fym_res[futs[fut]] = fut.result()

    print(f"=== [REAL] Running Blender baselines ({len(bl_jobs)} jobs) ===", flush=True)
    bl_res = _run_blender_batch(bl_jobs, real_dir, "real", batch_size=18)

    # 3. Score all real cells with bench-score (200k samples)
    score_jobs = []
    for it in items:
        mdir = it["mdir"]
        for bl in BUDGET_LABELS:
            tag = bl.replace("%", "pct")
            for arm in ARMS:
                cand = mdir / f"{arm}_{tag}.obj"
                sc_j = mdir / f"{arm}_{tag}.score.json"
                score_jobs.append((it, bl, arm, cand, sc_j))

    print(f"=== [REAL] Scoring {len(score_jobs)} cells (samples={samples}) ===", flush=True)
    scores: dict[tuple[str, str, str], dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(_run_bench_score, cli, it["input"], cand, None, samples, sc_j, resume): (it["id"], bl, arm)
            for it, bl, arm, cand, sc_j in score_jobs
        }
        for fut in concurrent.futures.as_completed(futs):
            scores[futs[fut]] = fut.result()

    # 4. Assemble rows & widened-function report
    rows = []
    widened_report: dict[str, Any] = {}
    for it in items:
        mid = it["id"]
        mdir = it["mdir"]
        cache_p = Path(struct_res[mid]["cache_json"])
        cdata = json.loads(cache_p.read_text()) if cache_p.is_file() else {}
        widened_report[mid] = {
            "role": it["role"],
            "input_tris": it["n_in"],
            "n_components": cdata.get("n_components", 1),
            "pipeline": cdata.get("pipeline", ""),
            "explained_surface_share": cdata.get("explained_surface_share", 0.0),
            "kind_counts": cdata.get("kind_counts", {}),
            "symmetry_planes": cdata.get("symmetry", {}).get("planes", []),
            "repetition": {k: v for k, v in cdata.get("repetition", {}).items() if k != "groups"},
            "planar_diag": cdata.get("planar_diag", {}),
            "analysis_seconds": cdata.get("analysis_seconds", 0.0),
        }
        for bl in BUDGET_LABELS:
            tag = bl.replace("%", "pct")
            b_val = it["budgets"][bl]
            for arm in ARMS:
                key = f"{mid}__{arm}__{tag}"
                if arm == "structure":
                    arm_rep = struct_res[mid]["reps"][bl]
                    sec = arm_rep.get("wall_seconds", arm_rep.get("total_seconds", 0.0))
                    em = arm_rep.get("emit", {})
                    mode = em.get("mode", "")
                    expl = em.get("explained_surface_share", 0.0)
                    terms = em.get("program_terms", 0)
                    sym_app = em.get("symmetry_applied", False)
                    inst_saved = em.get("instanced_emitted_tris_saved", 0)
                elif arm in ("decimate", "voxel"):
                    arm_rep = fym_res.get(key, {})
                    sec = arm_rep.get("seconds", 0.0)
                    mode, expl, terms, sym_app, inst_saved = arm, "", "", False, 0
                else:
                    arm_rep = bl_res.get(key, {})
                    sec = arm_rep.get("seconds", 0.0)
                    mode, expl, terms, sym_app, inst_saved = arm, "", "", False, 0

                sc = scores[(mid, bl, arm)]
                m = sc.get("metrics", {}) if sc.get("ok") else {}
                rows.append({
                    "suite": "real",
                    "model": mid,
                    "role": it["role"],
                    "input_tris": it["n_in"],
                    "budget_label": bl,
                    "budget_tris": b_val,
                    "arm": arm,
                    "ok": bool(arm_rep.get("ok") and sc.get("ok")),
                    "tris_out": _count_obj_faces(mdir / f"{arm}_{tag}.obj"),
                    "mean_vis": m.get("mean_vis"),
                    "haus_vis": m.get("haus_vis"),
                    "sil_iou_min": m.get("sil_iou_min"),
                    "normal_dev_vis_deg": m.get("normal_dev_vis_deg"),
                    "sliver_area_share": m.get("sliver_area_share"),
                    "boundary_edges": m.get("boundary_edges"),
                    "hidden_area_share": m.get("hidden_area_share"),
                    "watertight": m.get("watertight"),
                    "mode": mode,
                    "explained_share": expl,
                    "program_terms": terms,
                    "symmetry_applied": sym_app,
                    "instanced_tris_saved": inst_saved,
                    "seconds": sec,
                    "mesh_path": str(mdir / f"{arm}_{tag}.obj"),
                })

    _write_csv(out_dir / "real_results.csv", rows)
    (out_dir / "widened_real.json").write_text(json.dumps(widened_report, indent=2))
    return rows, widened_report


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _best_baseline(group: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Best baseline among decimate / voxel / bl_collapse / bl_planar: lowest mean_vis among ok arms within 1.15x budget (else lowest mean_vis)."""
    bases = [r for r in group if r["arm"] != "structure" and r["ok"] and r["mean_vis"] is not None]
    if not bases:
        return None
    on_b = [r for r in bases if r["tris_out"] <= max(r["budget_tris"] * 1.15, r["budget_tris"] + 16)]
    pool = on_b if on_b else bases
    return min(pool, key=lambda r: float(r["mean_vis"]))


def summarize(syn_rows: list[dict[str, Any]], real_rows: list[dict[str, Any]], out_dir: Path) -> dict[str, Any]:
    """Compute head-to-head verdict tables (structure vs best baseline)."""
    summary: dict[str, Any] = {"synthetic": {}, "real": {}}

    if syn_rows:
        # Group by (rounding, model, budget_label)
        by_key: dict[tuple[int, str, str], list[dict[str, Any]]] = {}
        for r in syn_rows:
            by_key.setdefault((int(r["rounding"]), r["model"], r["budget_label"]), []).append(r)
        syn_verdict = []
        wins_r2 = 0
        tot_r2_exact = 0
        for (rd, nm, bl), grp in sorted(by_key.items()):
            st = next((x for x in grp if x["arm"] == "structure"), None)
            bb = _best_baseline(grp)
            if not st or not bb or not st["ok"]:
                continue
            ratio = float(bb["mean_vis"]) / max(float(st["mean_vis"]), 1e-9)
            win = float(st["mean_vis"]) < float(bb["mean_vis"])
            if rd == 2 and st["program_exact"]:
                tot_r2_exact += 1
                if win:
                    wins_r2 += 1
            syn_verdict.append({
                "rounding": rd, "model": nm, "budget": bl, "exact": st["program_exact"],
                "struct_tris": st["tris_out"], "struct_mvis": st["mean_vis"], "struct_iou": st["sil_iou_min"], "struct_ndev": st["normal_dev_vis_deg"],
                "struct_mode": st["mode"], "struct_expl": st["explained_share"],
                "best_base": bb["arm"], "base_tris": bb["tris_out"], "base_mvis": bb["mean_vis"], "base_iou": bb["sil_iou_min"], "base_ndev": bb["normal_dev_vis_deg"],
                "mvis_speedup": round(ratio, 2), "struct_wins": win,
            })
        summary["synthetic"] = {"rows": syn_verdict, "r2_exact_wins": wins_r2, "r2_exact_total": tot_r2_exact}

    if real_rows:
        by_key_r: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for r in real_rows:
            by_key_r.setdefault((r["model"], r["budget_label"]), []).append(r)
        real_verdict = []
        for (nm, bl), grp in sorted(by_key_r.items()):
            st = next((x for x in grp if x["arm"] == "structure"), None)
            bb = _best_baseline(grp)
            if not st or not bb or not st["ok"]:
                continue
            ratio = float(bb["mean_vis"]) / max(float(st["mean_vis"]), 1e-9)
            real_verdict.append({
                "model": nm, "role": st["role"], "budget": bl, "budget_tris": st["budget_tris"],
                "struct_tris": st["tris_out"], "struct_mvis": st["mean_vis"], "struct_haus": st["haus_vis"],
                "struct_iou": st["sil_iou_min"], "struct_ndev": st["normal_dev_vis_deg"], "struct_sliv": st["sliver_area_share"], "struct_bnd": st["boundary_edges"],
                "struct_mode": st["mode"], "struct_expl": st["explained_share"],
                "best_base": bb["arm"], "base_tris": bb["tris_out"], "base_mvis": bb["mean_vis"], "base_haus": bb["haus_vis"],
                "base_iou": bb["sil_iou_min"], "base_ndev": bb["normal_dev_vis_deg"], "base_sliv": bb["sliver_area_share"], "base_bnd": bb["boundary_edges"],
                "mvis_ratio": round(ratio, 2), "struct_wins": float(st["mean_vis"]) < float(bb["mean_vis"]),
            })
        summary["real"] = {"rows": real_verdict}

    (out_dir / "verdict_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Run FYM-S2 full synthetic + real gallery benchmarks.")
    ap.add_argument("--suite", choices=["synthetic", "real", "all"], default="all")
    ap.add_argument("--rounding", default="0,2,4", help="synthetic roundings (default 0,2,4)")
    ap.add_argument("--workers", type=int, default=2, help="max parallel workers (capped at 2)")
    ap.add_argument("--syn-samples", type=int, default=100000)
    ap.add_argument("--real-samples", type=int, default=200000)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--scratch", default=str(Path(os.environ.get("TMPDIR", "/tmp")) / "s2_bench"))
    ap.add_argument("--fymesher-bin", help="path to fymesher CLI binary")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    workers = max(1, min(2, int(a.workers)))
    cli = Path(a.fymesher_bin) if a.fymesher_bin else find_cli()
    py = sys.executable
    scratch = Path(a.scratch)
    out_dir = Path(a.out_dir)
    scratch.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    syn_rows, real_rows = [], []
    if a.suite in ("real", "all"):
        real_rows, _ = run_real_suite(scratch, out_dir, cli, py, workers, a.resume, a.real_samples)
    if a.suite in ("synthetic", "all"):
        roundings = [int(x) for x in a.rounding.split(",")]
        syn_rows = run_synthetic_suite(scratch, out_dir, cli, py, roundings, workers, a.resume, a.syn_samples)

    # Load existing CSVs if running one suite so verdict_summary has both
    if not syn_rows and (out_dir / "synthetic_results.csv").is_file():
        with open(out_dir / "synthetic_results.csv") as f:
            syn_rows = list(csv.DictReader(f))
            for r in syn_rows:
                for k in ("rounding", "input_tris", "budget_tris", "tris_out", "boundary_edges"):
                    if r.get(k) not in ("", None):
                        r[k] = int(float(r[k]))
                for k in ("mean_vis", "haus_vis", "sil_iou_min", "normal_dev_vis_deg", "sliver_area_share"):
                    r[k] = float(r[k]) if r.get(k) not in ("", None, "None") else None
                r["ok"] = r.get("ok") in ("True", True)
                r["program_exact"] = r.get("program_exact") in ("True", True)
    if not real_rows and (out_dir / "real_results.csv").is_file():
        with open(out_dir / "real_results.csv") as f:
            real_rows = list(csv.DictReader(f))
            for r in real_rows:
                for k in ("input_tris", "budget_tris", "tris_out", "boundary_edges"):
                    if r.get(k) not in ("", None):
                        r[k] = int(float(r[k]))
                for k in ("mean_vis", "haus_vis", "sil_iou_min", "normal_dev_vis_deg", "sliver_area_share"):
                    r[k] = float(r[k]) if r.get(k) not in ("", None, "None") else None
                r["ok"] = r.get("ok") in ("True", True)

    summarize(syn_rows, real_rows, out_dir)
    print(f"=== FYM-S2 DONE (suite={a.suite}) -> {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
