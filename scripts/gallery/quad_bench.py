#!/usr/bin/env python3
"""Experiment runner & logger for FYM-Q1 quad recipe search.

Runs fymesher builtins and custom recipes across the 6 public/synthetic models at
3 triangle-equivalent budgets (20000, 5000, 1500 -> ~10k, ~2.5k, ~750 quads),
bounded by `timeout -s KILL` and `prlimit --as=12000000000` with at most 2
parallel workers. Collects quad_metrics.py + fymesher bench-score for every run
and appends structured records to a JSONL log.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Allow importing quad_metrics from sibling file
sys.path.insert(0, str(Path(__file__).resolve().parent))
import quad_metrics  # noqa: E402

BENCH_ROOT = Path(os.environ.get("FYMESHER_BENCH_DIR", os.path.expanduser("~/.cache/fymesher-bench")))

MODELS: dict[str, dict[str, Any]] = {
    "gearbox": {
        "category": "hard-surface (genus 78)",
        "rel_path": "raw/quadwild300-gearbox/gearbox.obj",
        "closeup_desc": "bolt-hole flange & intersecting ribs",
    },
    "flight_helmet": {
        "category": "hard-surface (multi-part)",
        "rel_path": "raw/khr-flight-helmet/FlightHelmet.gltf",
        "closeup_desc": "goggles / oxygen mask & hose junction",
    },
    "armadillo": {
        "category": "organic character",
        "rel_path": "converted/stanford-armadillo.obj",
        "closeup_desc": "head / snout / ears",
    },
    "helen_bust": {
        "category": "photoscan (open base)",
        "rel_path": "raw/si-helen-keller-bust/HK_NPG_75_16-150k-4096.glb",
        "closeup_desc": "face & sculpted hair strands",
    },
    "gopro_clamp": {
        "category": "CAD sharp creases (genus 5)",
        "rel_path": "converted/t10k-1483721-gopro-longboard-clamp.obj",
        "closeup_desc": "chamfered corner & mounting bore",
    },
    "double_shell_gear": {
        "category": "synthetic double shell",
        "rel_path": "synthetic/meshes/double_shell_24__gen.glb",
        "closeup_desc": "gear tooth tips & planar cap",
    },
}

BUDGETS = [20000, 5000, 1500]
MEM_LIMIT_BYTES = 12_000_000_000


def model_path(model_id: str) -> Path:
    return BENCH_ROOT / MODELS[model_id]["rel_path"]


def run_bounded(cmd: list[str], timeout_s: int = 300) -> tuple[int, str, str, float]:
    full = [
        "timeout", "-s", "KILL", str(timeout_s),
        "prlimit", f"--as={MEM_LIMIT_BYTES}",
    ] + cmd
    t0 = time.monotonic()
    p = subprocess.run(full, capture_output=True, text=True)
    dt = time.monotonic() - t0
    return p.returncode, p.stdout, p.stderr, dt


def find_quad_outputs(out_dir: Path, lod: int = 0) -> tuple[Path | None, Path | None, Path | None]:
    for sub in (out_dir / "quad", out_dir):
        obj = sub / f"lod{lod}_quads_v01.obj"
        glb = sub / f"lod{lod}_v01.glb"
        rep = sub / "quad_report.json"
        if obj.exists() and glb.exists():
            return obj, glb, (rep if rep.exists() else None)
    return None, None, None


def evaluate_lod(
    fym_bin: str,
    ref_mesh: Path,
    out_dir: Path,
    lod: int,
    budget: int,
    samples: int = 100_000,
    score_timeout: int = 180,
) -> dict[str, Any]:
    obj, glb, rep = find_quad_outputs(out_dir, lod=lod)
    if obj is None or glb is None:
        return {"ok": False, "error": f"missing lod{lod} output in {out_dir}"}

    V, faces = quad_metrics.load_poly_obj(obj)
    qm = quad_metrics.compute_quad_metrics(V, faces, crease_deg=35.0, budget_tris=budget)
    rj = None
    run_json = out_dir / "run.json"
    if run_json.exists():
        rj = json.loads(run_json.read_text(encoding="utf-8"))
        qm["run"] = {
            "recipe": rj.get("recipe"),
            "seconds": rj.get("seconds"),
            "peak_rss_mb": rj.get("peak_rss_mb"),
            "faces_in": rj.get("faces_in"),
            "faces_out": rj.get("faces_out"),
        }
    if rep is not None:
        qr = json.loads(rep.read_text(encoding="utf-8"))
        qm["pipeline"] = quad_metrics.extract_field_report(qr, lod=lod, run_json=rj)

    # bench-score vs input reference
    bs_path = out_dir / f"bench_score_lod{lod}.json"
    if not bs_path.exists():
        rc, out, err, _ = run_bounded(
            [fym_bin, "bench-score", str(ref_mesh), str(glb), "--samples", str(samples), "--seed", "1"],
            timeout_s=score_timeout,
        )
        if rc == 0 and out.strip():
            bs_path.write_text(out, encoding="utf-8")
        else:
            qm["bench_score_error"] = f"rc={rc}: {err.strip()[:200]}"
    if bs_path.exists():
        bs = json.loads(bs_path.read_text(encoding="utf-8"))
        m = bs.get("metrics") or {}
        qm["bench_score"] = {
            "status": bs.get("status"),
            "mean_vis": m.get("mean_vis"),
            "p99_vis": m.get("p99_vis"),
            "haus_vis": m.get("haus_vis"),
            "mean_all": m.get("mean_all"),
            "haus_all": m.get("haus_all"),
            "normal_dev_vis_deg": m.get("normal_dev_vis_deg"),
            "sil_iou_mean": m.get("sil_iou_mean"),
            "sil_iou_min": m.get("sil_iou_min"),
            "sil_contour_px_mean": m.get("sil_contour_px_mean"),
            "hidden_tri_share": m.get("hidden_tri_share"),
            "hidden_area_share": m.get("hidden_area_share"),
            "sliver_area_share": m.get("sliver_area_share"),
            "manifold": m.get("manifold"),
            "watertight": m.get("watertight"),
            "components_out": m.get("components_out"),
            "boundary_edges": m.get("boundary_edges"),
        }

    qm["ok"] = True
    qm["obj"] = str(obj)
    qm["glb"] = str(glb)
    (out_dir / f"metrics_lod{lod}.json").write_text(json.dumps(qm, indent=2) + "\n", encoding="utf-8")
    return qm


def run_one_job(job: dict[str, Any]) -> list[dict[str, Any]]:
    fym_bin: str = job["fym_bin"]
    arm: str = job["arm"]
    recipe: str = job["recipe"]
    model_id: str = job["model_id"]
    budgets: list[int] = job["budgets"]
    multi_lod: bool = job["multi_lod"]
    extra_sets: list[str] = job.get("sets", [])
    out_dir = Path(job["out_dir"])
    timeout_s: int = job.get("timeout_s", 300)
    samples: int = job.get("samples", 100_000)
    force: bool = job.get("force", False)

    ref = model_path(model_id)
    marker = out_dir / "_done_records.json"
    if marker.exists() and not force:
        return json.loads(marker.read_text(encoding="utf-8"))

    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [fym_bin, "run", recipe, str(ref), "-o", str(out_dir)]
    if multi_lod:
        b_str = "[" + ",".join(str(b) for b in budgets) + "]"
        cmd += ["--set", f"quad.budgets={b_str}"]
    else:
        cmd += ["--set", f"budget.tris={budgets[0]}"]
    for s in extra_sets:
        cmd += ["--set", s]

    rc, stdout, stderr, wall_s = run_bounded(cmd, timeout_s=timeout_s)
    records: list[dict[str, Any]] = []
    # FYM-BH1 / BH1v: exit 4 = the LODs were written but at least one is over its budget (the report says which):
    # not a failure of the run; the LODs are measured and the miss is recorded per record.
    written = rc in (0, 4)
    budget_missed_rows: list[dict[str, Any]] = []
    if rc == 4:
        try:
            budget_missed_rows = (json.loads(stdout.strip().splitlines()[-1]) or {}).get("budget_check", {}).get("missed", [])
        except (ValueError, IndexError, AttributeError):
            budget_missed_rows = []
    if not written:
        err_msg = stderr.strip()[:300] or (f"killed/timeout ({timeout_s}s)" if rc in (124, 137, -9) else f"rc={rc}")
        for k, b in enumerate(budgets):
            records.append({
                "arm": arm,
                "recipe": recipe,
                "model": model_id,
                "budget": b,
                "lod": k,
                "multi_lod": multi_lod,
                "sets": extra_sets,
                "ok": False,
                "rc": rc,
                "wall_s": round(wall_s, 2),
                "error": err_msg,
                "out_dir": str(out_dir),
            })
        marker.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
        return records

    for k, b in enumerate(budgets):
        qm = evaluate_lod(fym_bin, ref, out_dir, lod=k, budget=b, samples=samples)
        rec = {
            "arm": arm,
            "recipe": recipe,
            "model": model_id,
            "budget": b,
            "lod": k,
            "multi_lod": multi_lod,
            "sets": extra_sets,
            "ok": bool(qm.get("ok")),
            "rc": rc,
            "wall_s": round(wall_s, 2),
            "out_dir": str(out_dir),
            "metrics": qm,
            # FYM-BH1 / BH1v: non-empty when this LOD is the one the CLI reported over budget (exit 4)
            "budget_missed": [m for m in budget_missed_rows if f"LOD {k}" in str(m.get("what", ""))],
        }
        records.append(rec)

    marker.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    return records


def fmt_row(r: dict[str, Any]) -> str:
    if not r.get("ok"):
        return f"{r['arm']:26s} {r['model']:17s} B={r['budget']:5d} FAIL rc={r.get('rc')} dt={r.get('wall_s',0):5.1f}s {r.get('error','')[:60]}"
    m = r["metrics"]
    qq = m["quad_quality"]
    sg = m["singularities"]
    bs = m.get("bench_score") or {}
    pl = m.get("pipeline") or {}
    sj_m = qq["scaled_jacobian_mean"] or 0.0
    ang_m = qq["angle_dev_mean_deg"] or 0.0
    mv = bs.get("mean_vis")
    hv = bs.get("haus_vis")
    iou = bs.get("sil_iou_min")
    hid = bs.get("hidden_area_share")
    mv_s = f"{mv:.5f}" if mv is not None else "  -    "
    hv_s = f"{hv:.4f}" if hv is not None else "  -   "
    iou_s = f"{iou:.4f}" if iou is not None else "  -   "
    hid_s = f"{hid:.3f}" if hid is not None else "  -  "
    fb = "FB" if pl.get("tri_fallback") else "  "
    return (
        f"{r['arm']:26s} {r['model']:17s} B={r['budget']:5d} "
        f"tri={m['tri_equiv']:5d}({m['budget_ratio']:.2f}) q={m['n_quads']:5d} qs={m['quad_share']:.3f} {fb} "
        f"sj={sj_m:.3f} ang={ang_m:4.1f} irr={sg['irregular_interior_share']:.3f} "
        f"mv={mv_s} hv={hv_s} iou={iou_s} hid={hid_s} dt={r['wall_s']:5.1f}s"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Run FYM-Q1 quad experiments.")
    ap.add_argument("--bin", required=True, help="Path to copied fymesher CLI binary")
    ap.add_argument("--work-dir", required=True, help="Output directory under $TMPDIR")
    ap.add_argument("--spec", required=True, help="JSON spec listing arms to run")
    ap.add_argument("--models", default=",".join(MODELS.keys()), help="Comma-separated model IDs")
    ap.add_argument("--budgets", default="20000,5000,1500", help="Comma-separated triangle budgets")
    ap.add_argument("--workers", type=int, default=2, help="Max parallel fymesher jobs (<= 2)")
    ap.add_argument("--samples", type=int, default=100_000, help="bench-score samples")
    ap.add_argument("--timeout", type=int, default=300, help="Per-run timeout seconds")
    ap.add_argument("--force", action="store_true", help="Re-run completed jobs")
    args = ap.parse_args()

    workers = max(1, min(2, args.workers))
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    log_path = work_dir / "experiment_log.jsonl"

    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    model_ids = [x.strip() for x in args.models.split(",") if x.strip()]
    budgets = [int(x.strip()) for x in args.budgets.split(",") if x.strip()]

    jobs: list[dict[str, Any]] = []
    for arm_cfg in spec["arms"]:
        arm = arm_cfg["arm"]
        recipe = arm_cfg["recipe"]
        multi_lod = bool(arm_cfg.get("multi_lod", False))
        sets = list(arm_cfg.get("sets", []))
        arm_timeout = int(arm_cfg.get("timeout_s", args.timeout))
        arm_models = arm_cfg.get("models", model_ids)
        arm_budgets = arm_cfg.get("budgets", budgets)
        for mid in arm_models:
            if multi_lod:
                jobs.append({
                    "fym_bin": args.bin,
                    "arm": arm,
                    "recipe": recipe,
                    "model_id": mid,
                    "budgets": arm_budgets,
                    "multi_lod": True,
                    "sets": sets,
                    "out_dir": str(work_dir / arm / mid / "multi"),
                    "timeout_s": arm_timeout,
                    "samples": args.samples,
                    "force": args.force,
                })
            else:
                for b in arm_budgets:
                    # Optional per-budget dynamic parameter overrides
                    b_sets = list(sets)
                    for k, v_expr in (arm_cfg.get("per_budget_sets", {}) or {}).items():
                        val = v_expr[str(b)] if isinstance(v_expr, dict) else v_expr
                        b_sets.append(f"{k}={val}")
                    jobs.append({
                        "fym_bin": args.bin,
                        "arm": arm,
                        "recipe": recipe,
                        "model_id": mid,
                        "budgets": [b],
                        "multi_lod": False,
                        "sets": b_sets,
                        "out_dir": str(work_dir / arm / mid / f"b{b}"),
                        "timeout_s": arm_timeout,
                        "samples": args.samples,
                        "force": args.force,
                    })

    print(f"Dispatching {len(jobs)} jobs (workers={workers}, samples={args.samples})", flush=True)
    all_records: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_one_job, j) for j in jobs]
        for fut in concurrent.futures.as_completed(futs):
            recs = fut.result()
            with open(log_path, "a", encoding="utf-8") as lf:
                for r in recs:
                    all_records.append(r)
                    lf.write(json.dumps(r) + "\n")
                    print(fmt_row(r), flush=True)

    summary_path = work_dir / f"summary_{Path(args.spec).stem}.json"
    summary_path.write_text(json.dumps(all_records, indent=2) + "\n", encoding="utf-8")
    print(f"Done. Wrote {len(all_records)} records to {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
