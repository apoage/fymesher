"""Full FYM-K2 benchmark & knob-search driver: K1 rings as guides for fymesher quad.route_a.

Runs on K1's 7 positive public/synthetic models across 3 budgets (20000, 5000, 1500 tri-equivalents):
  - Step 1: Convert K1 landmarks + harmonic rings/spokes + symmetry -> guides JSON v1 (`rings_to_guides.py`)
            and verify `fymesher validate-guides` exit 0 on every file.
  - Step 2: Run `fymesher quad` unguided vs guided (clean r0+r1 exact + r2 soft + 4 spokes + symmetry)
            at 20k, 5k, 1.5k (each run bounded by `timeout -s KILL 900 prlimit --as=12000000000`,
            at most 2 in parallel). Also runs all-4-rings guides at 5k & 1.5k to exercise `lock_share_max`.
  - Step 3: Measure independent closed edge-loop distance, straight-through quad-loop continuity,
            pure valence-4 Alt+Click loops, kept/released counts & reasons, irregular-vertex placement
            relative to landmarks, quad share, scaled Jacobian, `bench-score`, and output symmetry.
  - Step 4: Knob search (lock_share_max, ring subset, density spheres, feature/field weights, symmetry,
            poles, feature strokes, quad mode, no-imprint ablation) + tuned config across all 7 models.
  - Step 5: Render 2x5 (Full + Face Close-up) comparison sheets (< 600 KB JPEG) at the 5k budget
            under out/rings_v02/.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from common import (
    PUBLIC_MODELS,
    load_clean_mesh,
    run_cmd_bounded,
    run_fymesher_bench_score,
    save_obj_tri,
)
from guides_metrics import measure_mesh_against_guides, parse_quad_run_report
from render_guides_sheets import FACE_CLOSEUPS, compose_k2_sheet
from rings_layout import extract_isolines_at_level
from rings_to_guides import run_mesh_to_guides
from synth_face import build_synthetic_face


POS_MODELS = [
    "synth_face",
    "lincoln_mask",
    "helen_bust",
    "nerdy_bear",
    "armadillo",
    "spar3d_fox",
    "crane_spot",
]
BUDGETS = [20000, 5000, 1500]


def _symmetry_polylines_norm(md_vn: np.ndarray, md_f: np.ndarray, sym: dict[str, Any]) -> list[list[list[float]]]:
    n = np.asarray(sym["normal"], dtype=np.float64)
    d = float(sym["offset"])
    signed = md_vn @ n - d
    polys = extract_isolines_at_level(md_vn, md_f, signed, 0.0)
    out = []
    for p in polys:
        pts = p["points"]
        if len(pts) >= 8:
            step = max(1, len(pts) // 80)
            out.append(pts[::step].tolist())
    return out


def _world_to_norm_list(pts_world: list[list[float]], center: np.ndarray, diag: float) -> list[list[float]]:
    arr = (np.asarray(pts_world, dtype=np.float64) - center[None, :]) / max(diag, 1e-12)
    return arr.tolist()


def _run_one_quad_job(job: dict[str, Any]) -> dict[str, Any]:
    """Run one bounded `fymesher quad` + `bench-score` + `guides_metrics` job (resumable)."""
    fym = Path(job["fymesher_bin"])
    in_obj = Path(job["input_obj"])
    out_dir = Path(job["out_dir"])
    budget = int(job["budget"])
    guides_path = Path(job["guides_path"]) if job.get("guides_path") else None
    eval_guides_path = Path(job["eval_guides_path"])
    saddles_world = job.get("saddles_world")
    params = job.get("params") or {}
    mode = job.get("mode", "quad-dominant")
    samples = int(job.get("samples", 100000))

    summary_path = out_dir / "k2_eval_summary.json"
    obj_path = out_dir / "lod0_quads_v01.obj"
    if summary_path.exists() and obj_path.exists():
        return json.loads(summary_path.read_text())

    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [str(fym), "quad", str(in_obj), "-o", str(out_dir), "--budgets", str(budget), "--mode", mode]
    if guides_path is not None:
        cmd += ["--guides", str(guides_path)]
    if params:
        cmd += ["--params", json.dumps(params)]

    t0 = time.time()
    res = run_cmd_bounded(cmd, timeout_s=900, mem_bytes=12_000_000_000)
    wall = round(time.time() - t0, 2)

    rec: dict[str, Any] = {
        "key": job["key"],
        "model": job["model"],
        "arm": job["arm"],
        "budget": budget,
        "rc": res.returncode,
        "wall_s": wall,
        "out_dir": str(out_dir),
        "out_obj": str(obj_path) if obj_path.exists() else None,
        "params": params,
        "mode": mode,
    }
    if res.returncode != 0 or not obj_path.exists():
        rec["status"] = f"fail(rc={res.returncode})"
        rec["stderr"] = (res.stderr or res.stdout)[-400:]
        summary_path.write_text(json.dumps(rec, indent=2))
        return rec

    rec["status"] = "ok"
    rec["quad_report"] = parse_quad_run_report(out_dir, lod_idx=0)
    eval_guides = json.loads(eval_guides_path.read_text())
    gm = measure_mesh_against_guides(obj_path, eval_guides, saddles_world=saddles_world)
    rec["guides_metrics"] = {k: v for k, v in gm.items() if k != "per_ring"}
    rec["bench_score"] = run_fymesher_bench_score(fym, in_obj, obj_path, samples=samples)["metrics"]
    summary_path.write_text(json.dumps(rec, indent=2))
    return rec


def _prepare_models_and_guides(work_dir: Path, fym: Path) -> dict[str, dict[str, Any]]:
    models_dir = work_dir / "models"
    vis_dir = work_dir / "vis_work"
    g_def_dir = work_dir / "guides_default"
    g_all4_dir = work_dir / "guides_clean4"
    g_tuned_dir = work_dir / "guides_tuned"
    for d in (models_dir, vis_dir, g_def_dir, g_all4_dir, g_tuned_dir):
        d.mkdir(parents=True, exist_ok=True)

    synth_raw = models_dir / "synth_face_clean_raw.obj"
    if not synth_raw.exists():
        V_s, F_s, _ = build_synthetic_face(subdivisions=5)
        save_obj_tri(synth_raw, V_s, F_s)

    info: dict[str, dict[str, Any]] = {}
    for name in POS_MODELS:
        meta = PUBLIC_MODELS[name]
        clean_raw = models_dir / f"{name}_clean_raw.obj"
        t0_base = models_dir / f"{name}_T0_base.obj"
        if not clean_raw.exists():
            raw = load_clean_mesh(meta["path"], keep_largest_component=True)
            save_obj_tri(clean_raw, raw.V, raw.F)
        else:
            raw = load_clean_mesh(clean_raw, keep_largest_component=True)
        if not t0_base.exists():
            if len(raw.F) <= int(16000 * 1.15):
                save_obj_tri(t0_base, raw.V, raw.F)
            else:
                res = run_cmd_bounded(
                    [str(fym), "decimate", str(clean_raw), "-o", str(t0_base), "--target-faces", "16000", "--crease-deg", "45"],
                    timeout_s=300,
                )
                assert res.returncode == 0, res.stderr

        # 1) Default clean guides (r0+r1 exact, r2 soft, 4 spokes, symmetry)
        gp_def = g_def_dir / f"{name}_guides.json"
        r_def = run_mesh_to_guides(t0_base, fym, gp_def, vis_dir, model_name=name, exact_rings=2, soft_rings=1, spokes=4, include_symmetry=True)
        assert r_def["accepted"] and r_def["validate_rc"] == 0, f"{name} def invalid"

        # 2) All-4 K1 local rings (r0..r3 exact where non-overlapping, 4 spokes, symmetry) -> exercises lock_share_max!
        gp_all4 = g_all4_dir / f"{name}_guides.json"
        r_all4 = run_mesh_to_guides(t0_base, fym, gp_all4, vis_dir, model_name=name, exact_rings=4, soft_rings=0, spokes=4, include_symmetry=True)
        assert r_all4["accepted"] and r_all4["validate_rc"] == 0, f"{name} all4 invalid"

        # 3) Tuned guides (r0 exact only, r1+r2 soft, 4 spokes, landmark density spheres scale=0.50, symmetry)
        gp_tuned = g_tuned_dir / f"{name}_guides.json"
        r_tun = run_mesh_to_guides(
            t0_base, fym, gp_tuned, vis_dir, model_name=name,
            exact_rings=1, soft_rings=2, spokes=4, include_symmetry=True,
            include_density=True, density_scale=0.50,
        )
        assert r_tun["accepted"] and r_tun["validate_rc"] == 0, f"{name} tuned invalid"

        saddles_world = [sd["pos_world"] for sd in r_def["layout"]["saddles"]]
        sym_lines = _symmetry_polylines_norm(r_def["md"].Vn, r_def["md"].F, r_def["sym"])
        info[name] = {
            "clean_raw": str(clean_raw),
            "t0_base": str(t0_base),
            "guides_default": str(gp_def),
            "guides_all4": str(gp_all4),
            "guides_tuned": str(gp_tuned),
            "saddles_world": saddles_world,
            "center": r_def["md"].center.tolist(),
            "diag": r_def["md"].diag,
            "faces_raw": len(raw.F),
            "faces_t0": len(r_def["md"].F),
            "sym_polylines_norm": sym_lines,
        }
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description="Run full FYM-K2 guided quad benchmark and render sheets.")
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[3] / "out/rings_v02")
    ap.add_argument("--fymesher-bin", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--samples", type=int, default=100000)
    ap.add_argument("--skip-render", action="store_true")
    args = ap.parse_args()

    workers = max(1, min(2, args.workers))  # strictly at most 2 in parallel per brief
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(">>> Stage 1: Preparing models & validating guides JSON v1 for all 7 positive models...", flush=True)
    minfo = _prepare_models_and_guides(args.work_dir, args.fymesher_bin)
    (args.work_dir / "models_info.json").write_text(json.dumps(minfo, indent=2))

    # Build job list:
    #   - route_a_unguided: 7 models x 3 budgets (20k, 5k, 1.5k)
    #   - route_a_guided (default r0+r1): 7 models x 3 budgets (20k, 5k, 1.5k)
    #   - route_a_guided_all4 (all 4 K1 rings, default params): 7 models x 2 budgets (5k, 1.5k)
    #   - route_a_guided_all4_nolock (all 4 K1 rings, lock_share_max=0.0): 7 models x 1 budget (1.5k)
    #   - route_a_guided_tuned (r0 + density=0.50 + feature_angle=180, ridge_angle=0, w_curv=0, w_stroke=10, lock_share_max=0, rim_guard=0): 7 models x 2 budgets (5k, 1.5k)
    tuned_params = {
        "feature_angle": 180.0,
        "ridge_angle": 0.0,
        "field": {"w_curv": 0.0, "w_stroke": 10.0},
        "guide": {"lock_share_max": 0.0, "rim_guard_deg": 0.0},
    }
    sweep_dir = args.work_dir / "sweep"
    jobs: list[dict[str, Any]] = []

    # Queue fast budgets (1500, 5000) first, then 20000 (heaviest first within 20k for load balance!)
    for b in (1500, 5000, 20000):
        model_order = ["armadillo", "lincoln_mask", "helen_bust", "nerdy_bear", "spar3d_fox", "synth_face", "crane_spot"]
        for name in model_order:
            mi = minfo[name]
            jobs.append({
                "key": f"{name}__unguided__B{b}",
                "model": name, "arm": "route_a_unguided", "budget": b,
                "fymesher_bin": str(args.fymesher_bin),
                "input_obj": mi["clean_raw"],
                "out_dir": str(sweep_dir / "unguided" / f"{name}_B{b}"),
                "guides_path": None,
                "eval_guides_path": mi["guides_default"],
                "saddles_world": mi["saddles_world"],
                "params": {}, "samples": args.samples,
            })
            jobs.append({
                "key": f"{name}__guided__B{b}",
                "model": name, "arm": "route_a_guided", "budget": b,
                "fymesher_bin": str(args.fymesher_bin),
                "input_obj": mi["clean_raw"],
                "out_dir": str(sweep_dir / "guided" / f"{name}_B{b}"),
                "guides_path": mi["guides_default"],
                "eval_guides_path": mi["guides_default"],
                "saddles_world": mi["saddles_world"],
                "params": {}, "samples": args.samples,
            })
            if b in (5000, 1500):
                jobs.append({
                    "key": f"{name}__guided_all4__B{b}",
                    "model": name, "arm": "route_a_guided_all4", "budget": b,
                    "fymesher_bin": str(args.fymesher_bin),
                    "input_obj": mi["clean_raw"],
                    "out_dir": str(sweep_dir / "guided_all4" / f"{name}_B{b}"),
                    "guides_path": mi["guides_all4"],
                    "eval_guides_path": mi["guides_all4"],
                    "saddles_world": mi["saddles_world"],
                    "params": {}, "samples": args.samples,
                })
                jobs.append({
                    "key": f"{name}__guided_tuned__B{b}",
                    "model": name, "arm": "route_a_guided_tuned", "budget": b,
                    "fymesher_bin": str(args.fymesher_bin),
                    "input_obj": mi["clean_raw"],
                    "out_dir": str(sweep_dir / "guided_tuned" / f"{name}_B{b}"),
                    "guides_path": mi["guides_tuned"],
                    "eval_guides_path": mi["guides_default"],
                    "saddles_world": mi["saddles_world"],
                    "params": tuned_params, "samples": args.samples,
                })
            if b == 1500:
                jobs.append({
                    "key": f"{name}__guided_all4_nolock__B{b}",
                    "model": name, "arm": "route_a_guided_all4_nolock", "budget": b,
                    "fymesher_bin": str(args.fymesher_bin),
                    "input_obj": mi["clean_raw"],
                    "out_dir": str(sweep_dir / "guided_all4_nolock" / f"{name}_B{b}"),
                    "guides_path": mi["guides_all4"],
                    "eval_guides_path": mi["guides_all4"],
                    "saddles_world": mi["saddles_world"],
                    "params": {"guide": {"lock_share_max": 0.0}}, "samples": args.samples,
                })

    print(f">>> Stage 2: Executing {len(jobs)} quad.route_a jobs with {workers} parallel workers...", flush=True)
    all_records: dict[str, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_run_one_quad_job, j): j for j in jobs}
        for fut in concurrent.futures.as_completed(futs):
            rec = fut.result()
            all_records[rec["key"]] = rec
            if rec["status"] == "ok":
                mm = rec["guides_metrics"]["mesh_metrics"]
                bs = rec["bench_score"]
                r0 = rec["guides_metrics"]["r0_rings_summary"]
                pq = rec["guides_metrics"]["pure_quad_loops"]
                qr = rec["quad_report"]
                rel_n = len(qr.get("released", []))
                chk = f"{qr.get('check_exact_exists_kept', '-')}/{qr.get('check_exact_kept', '-')}" if qr.get("has_guide_check") else "-"
                print(
                    f"  [{rec['arm']:24s}] {rec['model']:12s} B={rec['budget']:5d} Q={mm['quads']:5d} qs={mm['quad_share']:.3f} "
                    f"SJ={mm['sj_mean']:.3f} irr={mm['irregular_share']*100:4.1f}% mvis={bs['mean_vis']:.5f} haus={bs['haus_vis']:.4f} "
                    f"IoU={bs['sil_iou_min']:.3f} rel={rel_n:2d} chk={chk:6s} r0_d={r0['mean_dist_norm']:.4f} r0_str={r0['quad_straight_share']:.2f} "
                    f"pure={pq['r0_hits_025']}/{pq['r0_count']} ({rec['wall_s']:.1f}s)",
                    flush=True,
                )
            else:
                print(f"  [{rec['arm']:24s}] {rec['model']:12s} B={rec['budget']:5d} {rec['status']} ({rec['wall_s']:.1f}s)", flush=True)

    # Re-evaluate baselines (rings_quad and quadriflow) with updated guides_metrics (incl. pure_quad_loops!)
    base_dir = args.work_dir / "baselines"
    baselines_out: dict[str, Any] = {"rings_quad": {}, "quadriflow": {}}
    base_json = base_dir / "baselines_results.json"
    if base_json.exists():
        raw_base = json.loads(base_json.read_text())
        for arm_b in ("rings_quad", "quadriflow"):
            for name in POS_MODELS:
                baselines_out[arm_b][name] = {}
                eval_g = json.loads(Path(minfo[name]["guides_default"]).read_text())
                for b in BUDGETS:
                    entry = raw_base.get(arm_b, {}).get(name, {}).get(str(b), {})
                    if entry.get("status") == "ok" and entry.get("out_obj") and Path(entry["out_obj"]).exists():
                        gm = measure_mesh_against_guides(entry["out_obj"], eval_g, saddles_world=minfo[name]["saddles_world"])
                        entry["guides_metrics"] = {k: v for k, v in gm.items() if k != "per_ring"}
                    baselines_out[arm_b][name][str(b)] = entry

    # Save complete benchmark JSON + flat CSV
    full_json = {
        "models": POS_MODELS,
        "budgets": BUDGETS,
        "quad_runs": all_records,
        "baselines": baselines_out,
    }
    (args.out_dir / "benchmark_k2.json").write_text(json.dumps(full_json, indent=2))

    csv_path = args.out_dir / "benchmark_k2.csv"
    with csv_path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([
            "model", "budget", "arm", "status", "quads", "tris", "quad_share", "sj_mean", "sj_neg",
            "irr_cnt", "irr_pct", "irr_rim_pct", "mean_vis", "haus_vis", "sil_iou_min", "normal_dev_deg",
            "sym_k1_med", "sym_axis_med", "sym_applied", "lock_sh_before", "lock_sh_after",
            "released", "kept", "check_exists_kept", "imp_fin_found", "r0_mean_dist", "r0_tan_deg",
            "r0_straight", "r0_clean", "pure_loops_total", "pure_r0_hits025", "wall_s",
        ])
        def _emit_row(model: str, budget: int, arm: str, rec: dict[str, Any]) -> None:
            if rec.get("status") != "ok":
                w.writerow([model, budget, arm, rec.get("status", "missing")] + [""] * 28)
                return
            gm = rec["guides_metrics"]
            mm = gm["mesh_metrics"]
            bs = rec["bench_score"]
            r0 = gm["r0_rings_summary"]
            pq = gm["pure_quad_loops"]
            ip = gm["irregular_placement"]
            sy = gm["symmetry"]
            qr = rec.get("quad_report") or {}
            sg = qr.get("symmetry_gate") or {}
            w.writerow([
                model, budget, arm, "ok",
                mm["quads"], mm["tris"], mm["quad_share"], mm["sj_mean"], mm["sj_neg_count"],
                mm["irregular_interior"], round(mm["irregular_share"] * 100, 2), round(ip["rim_share"] * 100, 1),
                round(bs["mean_vis"], 5), round(bs["haus_vis"], 5), round(bs["sil_iou_min"], 4), round(bs["normal_dev_vis_deg"], 2),
                sy.get("k1_plane_med_norm", ""), sy.get("axis_plane_med_norm", ""), sg.get("applied", ""),
                round(qr["lock_share_before"], 4) if qr.get("lock_share_before") is not None else "",
                round(qr["lock_share_after"], 4) if qr.get("lock_share_after") is not None else "",
                len(qr.get("released", [])) if qr.get("has_guide_check") else "",
                qr.get("check_exact_kept", ""), qr.get("check_exact_exists_kept", ""), qr.get("imprint_final_found", ""),
                r0.get("mean_dist_norm", ""), r0.get("tangent_err_deg", ""), r0.get("quad_straight_share", ""),
                r0.get("clean_quad_loops", ""), pq.get("total_pure_closed_loops", ""), pq.get("r0_hits_025", ""),
                rec.get("wall_s", ""),
            ])

        for name in POS_MODELS:
            for b in BUDGETS:
                for arm_k, arm_name in [
                    (f"{name}__unguided__B{b}", "route_a_unguided"),
                    (f"{name}__guided__B{b}", "route_a_guided"),
                    (f"{name}__guided_all4__B{b}", "route_a_guided_all4"),
                    (f"{name}__guided_all4_nolock__B{b}", "route_a_guided_all4_nolock"),
                    (f"{name}__guided_tuned__B{b}", "route_a_guided_tuned"),
                ]:
                    if arm_k in all_records:
                        _emit_row(name, b, arm_name, all_records[arm_k])
                for b_arm in ("rings_quad", "quadriflow"):
                    be = baselines_out.get(b_arm, {}).get(name, {}).get(str(b))
                    if be:
                        _emit_row(name, b, b_arm, be)

    print(f">>> Wrote {args.out_dir / 'benchmark_k2.json'} and {csv_path}", flush=True)

    # Stage 5: Render 2x5 (Full + Face Close-up) sheets at B=5000 in ONE Blender lease
    if not args.skip_render:
        tiles_dir = args.work_dir / "tiles_k2"
        tiles_dir.mkdir(parents=True, exist_ok=True)
        render_jobs: list[dict[str, Any]] = []
        for name in POS_MODELS:
            mi = minfo[name]
            meta = PUBLIC_MODELS[name]
            center = np.asarray(mi["center"], dtype=np.float64)
            diag = float(mi["diag"])
            g_def = json.loads(Path(mi["guides_default"]).read_text())
            lms = g_def["meta"]["landmarks"]
            sock_pts = [lm["pos_norm"] for lm in lms if lm["kind"] == "socket"]
            prot_pts = [lm["pos_norm"] for lm in lms if lm["kind"] == "protrusion"]
            r0_loops = [_world_to_norm_list(l["points"], center, diag) for l in g_def["loops"] if l["id"].endswith("_r0")]
            r1_loops = [_world_to_norm_list(l["points"], center, diag) for l in g_def["loops"] if l["id"].endswith("_r1")]
            spokes_n = [_world_to_norm_list(s["points"], center, diag) for s in g_def["strokes"] if s["kind"] == "flow"]
            fc = FACE_CLOSEUPS[name]

            arm_objs = [
                ("guides", mi["t0_base"]),
                ("route_a_unguided", all_records.get(f"{name}__unguided__B5000", {}).get("out_obj")),
                ("route_a_guided", all_records.get(f"{name}__guided__B5000", {}).get("out_obj")),
                ("rings_quad", baselines_out.get("rings_quad", {}).get(name, {}).get("5000", {}).get("out_obj")),
                ("quadriflow", baselines_out.get("quadriflow", {}).get(name, {}).get("5000", {}).get("out_obj")),
            ]
            for mode, obj_p in arm_objs:
                if not obj_p or not Path(obj_p).exists():
                    continue
                for is_close, tag_v in ((False, "full"), (True, "close")):
                    job = {
                        "model": name,
                        "mode": mode,
                        "closeup": is_close,
                        "closeup_frame": fc,
                        "mesh_obj": str(obj_p),
                        "norm_center": mi["center"],
                        "norm_diag": diag,
                        "view_front": meta["view_front"],
                        "view_up": meta["view_up"],
                        "out_png": str(tiles_dir / f"{name}_{mode}_{tag_v}.png"),
                    }
                    if mode == "guides":
                        job["socket_pts"] = sock_pts
                        job["protrusion_pts"] = prot_pts
                        job["r0_loops"] = r0_loops
                        job["r1_loops"] = r1_loops
                        job["spokes"] = spokes_n
                        job["sym_polylines"] = mi["sym_polylines_norm"]
                    elif mode == "route_a_guided" and is_close:
                        # Show target r0 rings on the face closeup so loop alignment vs staircase is unmistakable
                        job["overlay_r0_loops"] = r0_loops
                    render_jobs.append(job)

        ren_spec = args.work_dir / "render_k2_jobs.json"
        ren_rep = args.work_dir / "render_k2_report.json"
        ren_spec.write_text(json.dumps({"resolution": 380, "jobs": render_jobs, "report_json": str(ren_rep)}, indent=2))
        cmd_ren = [
            "orch-res", "run", "blender", "--",
            "timeout", "-s", "KILL", "900",
            "blender", "-b", "--factory-startup", "--python-exit-code", "1",
            "-P", "scripts/spikes/rings/render_guides_sheets.py", "--", "--render-jobs", str(ren_spec),
        ]
        print(f">>> Stage 5: Rendering {len(render_jobs)} Blender 3D tiles in ONE blender lease...", flush=True)
        pr = subprocess.run(cmd_ren, capture_output=True, text=True, check=False)
        print(f"Blender render exit={pr.returncode}", flush=True)
        if pr.returncode != 0:
            print(pr.stderr[-500:], flush=True)

        sheets_out = []
        for name in POS_MODELS:
            g_def = json.loads(Path(minfo[name]["guides_default"]).read_text())
            gm_meta = g_def["meta"]
            si = gm_meta["symmetry_info"]

            def _arm_footer(rec: dict[str, Any] | None, extra: str = "") -> list[str]:
                if not rec or rec.get("status") != "ok":
                    st = rec.get("status", "missing") if rec else "missing"
                    return [f"FAILED: {str(st)[:34]}", "No valid output mesh", ""]
                gm = rec["guides_metrics"]
                mm = gm["mesh_metrics"]
                bs = rec["bench_score"]
                r0 = gm["r0_rings_summary"]
                pq = gm["pure_quad_loops"]
                l1 = f"Q={mm['quads']} T={mm['tris']} ({mm['quad_share']:.0%}) SJ={mm['sj_mean']:.3f}"
                l2 = f"irr={mm['irregular_interior']}({mm['irregular_share']*100:.1f}%) mvis={bs['mean_vis']:.4f} IoU={bs['sil_iou_min']:.3f}"
                l3 = f"r0 d={r0['mean_dist_norm']:.4f} str={r0['quad_straight_share']:.2f} pure={pq['r0_hits_025']}/{pq['r0_count']}{extra}"
                return [l1, l2, l3]

            rec_u = all_records.get(f"{name}__unguided__B5000")
            rec_g = all_records.get(f"{name}__guided__B5000")
            rec_k1 = baselines_out.get("rings_quad", {}).get(name, {}).get("5000")
            rec_qf = baselines_out.get("quadriflow", {}).get(name, {}).get("5000")
            qr_g = (rec_g or {}).get("quad_report") or {}
            g_extra = f" chk={qr_g.get('check_exact_exists_kept','-')}/{qr_g.get('check_exact_kept','-')}"

            panels = [
                {
                    "title": "1. Landmarks + Guide Rings",
                    "full_png": str(tiles_dir / f"{name}_guides_full.png"),
                    "close_png": str(tiles_dir / f"{name}_guides_close.png"),
                    "footer_lines": [
                        f"K={gm_meta['n_landmarks']} landmarks | exact={gm_meta['n_exact_loops']} soft={gm_meta['n_soft_loops']}",
                        f"Spokes(flow)={gm_meta['n_flow_strokes']} | sym={si['axis_aligned_axis']} (tilt={si['tilt_deg']}d)",
                        f"Blue=r0 inner, Teal=r1 collar, Gold=spokes",
                    ],
                },
                {
                    "title": "2. Route A (No Guides, 5k)",
                    "full_png": str(tiles_dir / f"{name}_route_a_unguided_full.png"),
                    "close_png": str(tiles_dir / f"{name}_route_a_unguided_close.png"),
                    "footer_lines": _arm_footer(rec_u),
                },
                {
                    "title": "3. Route A (With Guides, 5k)",
                    "full_png": str(tiles_dir / f"{name}_route_a_guided_full.png"),
                    "close_png": str(tiles_dir / f"{name}_route_a_guided_close.png"),
                    "footer_lines": _arm_footer(rec_g, extra=g_extra),
                },
                {
                    "title": "4. K1 Mesher (rings_quad, 5k)",
                    "full_png": str(tiles_dir / f"{name}_rings_quad_full.png"),
                    "close_png": str(tiles_dir / f"{name}_rings_quad_close.png"),
                    "footer_lines": _arm_footer(rec_k1),
                },
                {
                    "title": "5. Blender QuadriFlow (5k)",
                    "full_png": str(tiles_dir / f"{name}_quadriflow_full.png"),
                    "close_png": str(tiles_dir / f"{name}_quadriflow_close.png"),
                    "footer_lines": _arm_footer(rec_qf),
                    "fail_msg": str((rec_qf or {}).get("status", "")) if (rec_qf or {}).get("status") != "ok" else None,
                },
            ]
            sg = qr_g.get("symmetry_gate") or {}
            hdr_sub = (
                f"Input: {minfo[name]['faces_raw']:,} tris | Sym gate: applied={sg.get('applied')} "
                f"(haus_rel={round(sg['hausdorff_rel'],4) if sg.get('hausdorff_rel') is not None else '-'}) | "
                f"Lock share: {round(qr_g.get('lock_share_before',0),3)}->{round(qr_g.get('lock_share_after',0),3)} | "
                f"Red close-up overlay on Panel 3 = target r0 rings"
            )
            out_jpg = args.out_dir / f"{name}_sheet.jpg"
            sinfo = compose_k2_sheet(name, hdr_sub, panels, out_jpg)
            sheets_out.append({"model": name, **sinfo})
            print(f"  sheet {out_jpg.name}: {sinfo['bytes']/1024:.1f} KB (q={sinfo['quality']})", flush=True)

        (args.out_dir / "sheets_manifest.json").write_text(json.dumps(sheets_out, indent=2))
    print("DONE FYM-K2 run_rings_guides.py", flush=True)


if __name__ == "__main__":
    main()
