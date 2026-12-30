#!/usr/bin/env python3
"""End-to-end FYM-T1 benchmark harness: template arm vs fymesher & Blender baselines + sheets.

Runs:
  - Positives: si-lincoln-life-mask, si-helen-keller-bust, + 3 SYNTHETIC posed bodies (voxel re-tessellated)
  - Stress tests: obja-diane-iv-louvre-museum-84dbfc (draped statue), t10k-79093-northern-warrior (caped fig)
  - Negatives (must decline): arena-instantmesh-nerdy-bear, ph-coast-rocks-01, khr-flight-helmet,
    t10k-1483721-gopro-longboard-clamp
  - 3 budgets per model matching the 3 template LODs
  - Baselines: fymesher decimate, fymesher remesh (or builtin:remesh-budget if present),
    Blender Decimate collapse, Blender QuadriFlow (via orch-res run blender)
  - Metrics: fymesher bench-score (mean_vis, haus_vis, sil_iou_min, normal_dev_vis_deg),
    quad_share, feature-loop-to-crease alignment, unexplained_input_share, wall_s
  - Sheets: 1 wire-over-shaded JPEG (< 600 KB) per model under --out (out/template_v01)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

SPIKE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SPIKE_DIR))

from common import (
    BENCH_DIR,
    assert_safe_output_path,
    load_input_trimesh,
    quad_share_of_obj,
    run_bounded,
    run_fymesher_bench_score,
    write_obj_polygons,
)
from compose_template_sheet import compose_model_sheet
from fitter import _umeyama_weighted, fit_template_to_mesh, load_template, pick_lod_for_budget


def _model_specs(synth_dir: Path) -> list[dict[str, Any]]:
    return [
        # Positives: real public heads
        {
            "short": "lincoln_mask",
            "id": "si-lincoln-life-mask",
            "role": "POS-head",
            "synthetic": False,
            "path": BENCH_DIR / "raw/si-lincoln-life-mask/abraham-lincoln-mills-life-mask-150k-4096.glb",
            "budgets": [2400, 6000, 22000],
            "view_rot_deg": (0.0, 0.0, 0.0),
            "azim_deg": 20.0,
            "elev_deg": 10.0,
        },
        {
            "short": "helen_keller_bust",
            "id": "si-helen-keller-bust",
            "role": "POS-head",
            "synthetic": False,
            "path": BENCH_DIR / "raw/si-helen-keller-bust/HK_NPG_75_16-150k-4096.glb",
            "budgets": [2400, 6000, 22000],
            "view_rot_deg": (90.0, 0.0, 0.0),
            "azim_deg": 22.0,
            "elev_deg": 10.0,
        },
        # Positives: 3 SYNTHETIC posed full bodies (voxel re-tessellated + noise + 3D pose)
        {
            "short": "synth_body_01",
            "id": "synth_body_01_apose",
            "role": "POS-body(SYNTHETIC)",
            "synthetic": True,
            "path": synth_dir / "synth_body_01_apose.obj",
            "budgets": [2900, 7400, 26800],
            "view_rot_deg": (0.0, 0.0, 0.0),
            "azim_deg": 18.0,
            "elev_deg": 10.0,
        },
        {
            "short": "synth_body_02",
            "id": "synth_body_02_contrapposto",
            "role": "POS-body(SYNTHETIC)",
            "synthetic": True,
            "path": synth_dir / "synth_body_02_contrapposto.obj",
            "budgets": [2900, 7400, 26800],
            "view_rot_deg": (0.0, 0.0, 0.0),
            "azim_deg": 18.0,
            "elev_deg": 10.0,
        },
        {
            "short": "synth_body_03",
            "id": "synth_body_03_stride",
            "role": "POS-body(SYNTHETIC)",
            "synthetic": True,
            "path": synth_dir / "synth_body_03_stride.obj",
            "budgets": [2900, 7400, 26800],
            "view_rot_deg": (0.0, 0.0, 0.0),
            "azim_deg": 22.0,
            "elev_deg": 10.0,
        },
        # Real public clothed/statue stress tests
        {
            "short": "diane_louvre",
            "id": "obja-diane-iv-louvre-museum-84dbfc",
            "role": "STRESS-draped-statue",
            "synthetic": False,
            "path": BENCH_DIR / "raw/obja-diane-iv-louvre-museum-84dbfc/84dbfc59f41a4ceaa71be6cce3bc3899.glb",
            "budgets": [2900, 7400, 15000],
            "view_rot_deg": (90.0, 0.0, 0.0),
            "azim_deg": 24.0,
            "elev_deg": 12.0,
        },
        {
            "short": "northern_warrior",
            "id": "t10k-79093-northern-warrior",
            "role": "STRESS-caped-figure",
            "synthetic": False,
            "path": BENCH_DIR / "converted/t10k-79093-northern-warrior.obj",
            "budgets": [2900, 7400, 26800],
            "view_rot_deg": (0.0, 0.0, 0.0),
            "azim_deg": 22.0,
            "elev_deg": 12.0,
        },
        # Negatives (must be declined)
        {
            "short": "nerdy_bear",
            "id": "arena-instantmesh-nerdy-bear",
            "role": "NEG-bear",
            "synthetic": False,
            "path": BENCH_DIR / "raw/arena-instantmesh-nerdy-bear/a_nerdy_bear_wearing_glasses_and_a_bowtie.glb",
            "budgets": [2400, 6000, 22000],
            "view_rot_deg": (90.0, 0.0, 180.0),
            "azim_deg": 24.0,
            "elev_deg": 12.0,
        },
        {
            "short": "coast_rocks",
            "id": "ph-coast-rocks-01",
            "role": "NEG-rock",
            "synthetic": False,
            "path": BENCH_DIR / "raw/ph-coast-rocks-01/coast_rocks_01_1k.gltf",
            "budgets": [2400, 6000, 22000],
            "view_rot_deg": (90.0, 0.0, 0.0),
            "azim_deg": 32.0,
            "elev_deg": 28.0,
        },
        {
            "short": "flight_helmet",
            "id": "khr-flight-helmet",
            "role": "NEG-helmet",
            "synthetic": False,
            "path": BENCH_DIR / "raw/khr-flight-helmet/FlightHelmet.gltf",
            "budgets": [2400, 6000, 22000],
            "view_rot_deg": (90.0, 0.0, 0.0),
            "azim_deg": 28.0,
            "elev_deg": 12.0,
        },
        {
            "short": "gopro_clamp",
            "id": "t10k-1483721-gopro-longboard-clamp",
            "role": "NEG-clamp",
            "synthetic": False,
            "path": BENCH_DIR / "converted/t10k-1483721-gopro-longboard-clamp.obj",
            "budgets": [2400, 6000, 22000],
            "view_rot_deg": (0.0, 0.0, 0.0),
            "azim_deg": 35.0,
            "elev_deg": 22.0,
        },
    ]


def _has_remesh_budget_recipe(fymesher_bin: Path) -> bool:
    rc, out, _, _ = run_bounded([str(fymesher_bin), "recipes", "--json"], timeout_s=30)
    if rc != 0:
        return False
    return "remesh-budget" in out


def _upright_view_rot_from_template(V_rest: np.ndarray, V_fit: np.ndarray) -> tuple[float, float, float]:
    """Compute Blender Euler XYZ degrees putting template +Y -> Blender +Z (up) and +Z -> Blender -Y (facing camera)."""
    R_fit, _, _ = _umeyama_weighted(V_rest, V_fit, np.ones(len(V_rest)), allow_scale=True)
    R_target = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ], dtype=np.float64)
    R_view = R_target @ R_fit.T
    eul = Rotation.from_matrix(R_view).as_euler("xyz", degrees=True)
    return (float(eul[0]), float(eul[1]), float(eul[2]))


def _rotated_bbox(V: np.ndarray, rot_xyz_deg: tuple[float, float, float]) -> tuple[list[float], list[float]]:
    R = Rotation.from_euler("xyz", rot_xyz_deg, degrees=True).as_matrix()
    Vr = V @ R.T
    return Vr.min(axis=0).tolist(), Vr.max(axis=0).tolist()


def _extract_explained_submesh(
    V_in: np.ndarray,
    F_in: np.ndarray,
    V_tpl_hi: np.ndarray,
    scale_tpl: float,
    out_obj: Path,
) -> bool:
    tree = cKDTree(V_tpl_hi)
    tri_c = V_in[F_in].mean(axis=1)
    d, _ = tree.query(tri_c, workers=1)
    keep = (d / max(scale_tpl, 1e-12)) <= 0.045
    if int(keep.sum()) < 50:
        return False
    F_sub = F_in[keep]
    used = np.unique(F_sub)
    remap = np.full(len(V_in), -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    write_obj_polygons(out_obj, V_in[used], remap[F_sub])
    return True


def _run_blender_batch(script: Path, jobs: list[dict[str, Any]], work_dir: Path, label: str) -> list[dict[str, Any]]:
    if not jobs:
        return []
    jobs_p = work_dir / f"{label}_jobs.json"
    rep_p = work_dir / f"{label}_report.json"
    jobs_p.write_text(json.dumps(jobs, indent=2), encoding="utf-8")
    cmd = [
        "orch-res", "run", "blender", "--",
        "timeout", "-s", "KILL", "900",
        "blender", "-b", "--factory-startup",
        "-P", str(script), "--", str(jobs_p), str(rep_p),
    ]
    print(f"[blender:{label}] running {len(jobs)} jobs via orch-res...", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    dt = time.perf_counter() - t0
    print(f"[blender:{label}] exit={proc.returncode} wall={dt:.1f}s", flush=True)
    if proc.returncode != 0:
        print(f"[blender:{label}] stderr tail: {proc.stderr[-500:]}", file=sys.stderr, flush=True)
    if rep_p.is_file():
        return json.loads(rep_p.read_text(encoding="utf-8"))
    return []


def _run_fit_and_baselines(
    args: argparse.Namespace,
    out_dir: Path,
    work_dir: Path,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    inputs_dir = work_dir / "inputs"
    meshes_dir = work_dir / "meshes"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    meshes_dir.mkdir(parents=True, exist_ok=True)

    fbin = args.fymesher_bin
    if not fbin.is_file():
        raise FileNotFoundError(f"fymesher CLI binary missing at {fbin}")

    has_rb = _has_remesh_budget_recipe(fbin)
    print(f"[bench] fymesher={fbin}, has_remesh_budget={has_rb}, out={out_dir}", flush=True)

    head_tpl = load_template(args.templates_dir / "head_ict.npz")
    body_tpl = load_template(args.templates_dir / "body_makehuman.npz")
    specs = _model_specs(args.synth_dir)

    model_state: dict[str, dict[str, Any]] = {}
    all_rows: list[dict[str, Any]] = []
    blender_bl_jobs: list[dict[str, Any]] = []

    for sp in specs:
        short = sp["short"]
        print(f"\n=== [{short}] ({sp['role']}) ===", flush=True)
        V_in, F_in = load_input_trimesh(sp["path"])
        in_obj = inputs_dir / f"{short}.obj"
        write_obj_polygons(in_obj, V_in, F_in, header=f"Canonical input for {sp['id']}")

        attempts: dict[str, dict[str, Any]] = {}
        accepted_list: list[dict[str, Any]] = []
        t_fit_total = 0.0
        for kind, tpl in (("head", head_tpl), ("body", body_tpl)):
            res = fit_template_to_mesh(tpl, V_in, F_in, seed=42, trim_partial=True)
            t_fit_total += res["timings_s"]["total"]
            attempts[kind] = {
                "accepted": res["accepted"],
                "decline_reasons": res["decline_reasons"],
                "metrics": res["metrics"],
                "feature_loop_alignment": res["feature_loop_alignment"],
                "timings_s": res["timings_s"],
            }
            if res["accepted"]:
                accepted_list.append(res)

        winner = None
        if accepted_list:
            winner = max(
                accepted_list,
                key=lambda r: r["metrics"]["input_explained_share"] - 2.0 * r["metrics"]["final_core_med"],
            )
            print(
                f"  TEMPLATE ACCEPTED: {winner['template_kind']} (t={winner['timings_s']['total']:.1f}s, "
                f"unexp={winner['metrics']['unexplained_input_share']*100:.1f}%, "
                f"loops={winner['feature_loop_alignment'].get('loops_median_pct_diag_in')}% "
                f"vs null={winner['feature_loop_alignment'].get('null_uniform_median_pct_diag_in')}%)",
                flush=True,
            )
            tpl_win = head_tpl if winner["template_kind"] == "head" else body_tpl
            view_rot = _upright_view_rot_from_template(tpl_win.lods[2]["V"], winner["lods_fitted"][2]["V_full"])
        else:
            print(
                f"  TEMPLATE DECLINED (total {t_fit_total:.1f}s): "
                f"head={attempts['head']['decline_reasons'][:2]} | body={attempts['body']['decline_reasons'][:2]}",
                flush=True,
            )
            view_rot = sp["view_rot_deg"]

        bbox_lo, bbox_hi = _rotated_bbox(V_in, view_rot)

        explained_ref_obj = None
        if winner is not None and winner["metrics"]["unexplained_input_share"] > 0.15:
            cand_ref = inputs_dir / f"{short}_explained_region.obj"
            if _extract_explained_submesh(V_in, F_in, winner["lods_fitted"][2]["V_full"], winner["metrics"]["scale_tpl"], cand_ref):
                explained_ref_obj = cand_ref

        st_entry: dict[str, Any] = {
            "spec": {k: (str(v) if isinstance(v, Path) else v) for k, v in sp.items()},
            "in_obj": str(in_obj),
            "explained_ref_obj": str(explained_ref_obj) if explained_ref_obj else None,
            "n_tris_in": int(len(F_in)),
            "accepted": winner is not None,
            "template_kind": winner["template_kind"] if winner else None,
            "winner_metrics": winner["metrics"] if winner else None,
            "winner_loops": winner["feature_loop_alignment"] if winner else None,
            "attempts": attempts,
            "t_fit_total": round(t_fit_total, 3),
            "view_rot": list(view_rot),
            "bbox_lo": bbox_lo,
            "bbox_hi": bbox_hi,
            "template_lod_rows": [],
            "baseline_rows": [],
        }
        model_state[short] = st_entry

        for budget in sp["budgets"]:
            if winner is not None:
                lv = pick_lod_for_budget(winner["lods_fitted"], budget)
                tpl_obj = meshes_dir / f"{short}_template_b{budget}.obj"
                write_obj_polygons(tpl_obj, lv["V"], lv["Q"], header=f"FYM-T1 {winner['template_kind']} {lv['name']}")
                bs = run_fymesher_bench_score(fbin, in_obj, tpl_obj, samples=args.samples)
                m = bs.get("metrics", {})
                exp_m: dict[str, Any] = {}
                if explained_ref_obj is not None:
                    bs_exp = run_fymesher_bench_score(fbin, explained_ref_obj, tpl_obj, samples=args.samples)
                    exp_m = bs_exp.get("metrics", {})
                q_share, nq, nt, _ = quad_share_of_obj(tpl_obj)
                row = {
                    "short": short, "model_id": sp["id"], "role": sp["role"], "synthetic": sp["synthetic"],
                    "budget_tris": budget, "arm": "template",
                    "status": "ok" if "error" not in bs else "score_error",
                    "accepted": True, "template_kind": winner["template_kind"],
                    "lod_name": lv["name"], "was_trimmed": lv["was_trimmed"],
                    "quads_out": nq, "tris_out": 2 * nq + nt, "quad_share": round(q_share, 4),
                    "mean_vis": m.get("mean_vis"), "haus_vis": m.get("haus_vis"),
                    "sil_iou_min": m.get("sil_iou_min"), "normal_dev_vis_deg": m.get("normal_dev_vis_deg"),
                    "mean_vis_explained": exp_m.get("mean_vis"), "haus_vis_explained": exp_m.get("haus_vis"),
                    "sil_iou_min_explained": exp_m.get("sil_iou_min"), "normal_dev_explained_deg": exp_m.get("normal_dev_vis_deg"),
                    "unexplained_input_share": winner["metrics"]["unexplained_input_share"],
                    "loops_median_pct_diag_in": winner["feature_loop_alignment"].get("loops_median_pct_diag_in"),
                    "null_uniform_median_pct_diag_in": winner["feature_loop_alignment"].get("null_uniform_median_pct_diag_in"),
                    "crease_enrichment_ratio": winner["feature_loop_alignment"].get("crease_enrichment_ratio"),
                    "wall_s": winner["timings_s"]["total"], "out_obj": str(tpl_obj), "error": bs.get("error", ""),
                }
                all_rows.append(row)
                st_entry["template_lod_rows"].append(row)
            else:
                all_rows.append({
                    "short": short, "model_id": sp["id"], "role": sp["role"], "synthetic": sp["synthetic"],
                    "budget_tris": budget, "arm": "template", "status": "declined", "accepted": False,
                    "template_kind": "", "lod_name": "", "was_trimmed": False,
                    "quads_out": 0, "tris_out": 0, "quad_share": 0.0,
                    "wall_s": round(t_fit_total, 3), "error": "not a head / not a body",
                })

            # Baseline 1: fymesher decimate
            dec_obj = meshes_dir / f"{short}_fym_decimate_b{budget}.obj"
            rc, out_s, err_s, dt = run_bounded(
                [str(fbin), "decimate", str(in_obj), "-o", str(dec_obj), "--target-faces", str(budget)],
                timeout_s=300,
            )
            if rc == 0 and dec_obj.is_file():
                bs = run_fymesher_bench_score(fbin, in_obj, dec_obj, samples=args.samples)
                m = bs.get("metrics", {})
                q_share, nq, nt, _ = quad_share_of_obj(dec_obj)
                b_row = {
                    "short": short, "model_id": sp["id"], "role": sp["role"], "synthetic": sp["synthetic"],
                    "budget_tris": budget, "arm": "fymesher_decimate",
                    "status": "ok" if "error" not in bs else "score_error",
                    "quads_out": nq, "tris_out": 2 * nq + nt, "quad_share": round(q_share, 4),
                    "mean_vis": m.get("mean_vis"), "haus_vis": m.get("haus_vis"),
                    "sil_iou_min": m.get("sil_iou_min"), "normal_dev_vis_deg": m.get("normal_dev_vis_deg"),
                    "wall_s": round(dt, 3), "out_obj": str(dec_obj), "error": bs.get("error", ""),
                }
            else:
                b_row = {
                    "short": short, "model_id": sp["id"], "role": sp["role"], "synthetic": sp["synthetic"],
                    "budget_tris": budget, "arm": "fymesher_decimate", "status": "failed",
                    "wall_s": round(dt, 3), "error": (err_s or out_s).strip()[:200],
                }
            all_rows.append(b_row)
            st_entry["baseline_rows"].append(b_row)

            # Baseline 2: fymesher remesh (or builtin:remesh-budget)
            rem_obj = meshes_dir / f"{short}_fym_remesh_b{budget}.obj"
            arm_rem_name = "fymesher_remesh_budget" if has_rb else "fymesher_remesh"
            if has_rb:
                rem_dir = meshes_dir / f"{short}_fym_rb_b{budget}"
                rem_dir.mkdir(exist_ok=True)
                rc, out_s, err_s, dt = run_bounded(
                    [str(fbin), "run", "builtin:remesh-budget", str(in_obj), "-o", str(rem_dir),
                     "--set", f"remesh.target_faces={budget}", "--save", "remesh.obj"],
                    timeout_s=300,
                )
                rem_obj = rem_dir / "remesh.obj"
            else:
                rc, out_s, err_s, dt = run_bounded(
                    [str(fbin), "remesh", str(in_obj), "-o", str(rem_obj), "--target-faces", str(budget)],
                    timeout_s=300,
                )
            if rc == 0 and rem_obj.is_file():
                bs = run_fymesher_bench_score(fbin, in_obj, rem_obj, samples=args.samples)
                m = bs.get("metrics", {})
                q_share, nq, nt, _ = quad_share_of_obj(rem_obj)
                r_row = {
                    "short": short, "model_id": sp["id"], "role": sp["role"], "synthetic": sp["synthetic"],
                    "budget_tris": budget, "arm": arm_rem_name,
                    "status": "ok" if "error" not in bs else "score_error",
                    "quads_out": nq, "tris_out": 2 * nq + nt, "quad_share": round(q_share, 4),
                    "mean_vis": m.get("mean_vis"), "haus_vis": m.get("haus_vis"),
                    "sil_iou_min": m.get("sil_iou_min"), "normal_dev_vis_deg": m.get("normal_dev_vis_deg"),
                    "wall_s": round(dt, 3), "out_obj": str(rem_obj), "error": bs.get("error", ""),
                }
            else:
                r_row = {
                    "short": short, "model_id": sp["id"], "role": sp["role"], "synthetic": sp["synthetic"],
                    "budget_tris": budget, "arm": arm_rem_name,
                    "status": "refused" if rc == 2 else "failed",
                    "wall_s": round(dt, 3), "error": (err_s or out_s).strip()[:200],
                }
            all_rows.append(r_row)
            st_entry["baseline_rows"].append(r_row)

            # Queue Blender baselines
            if not args.skip_blender_baselines:
                for b_arm in ("blender_decimate", "blender_quadriflow"):
                    blender_bl_jobs.append({
                        "id": f"{short}_{b_arm}_b{budget}",
                        "short": short, "model_id": sp["id"], "role": sp["role"], "synthetic": sp["synthetic"],
                        "arm": b_arm, "in_obj": str(in_obj),
                        "out_obj": str(meshes_dir / f"{short}_{b_arm}_b{budget}.obj"),
                        "budget_tris": budget,
                    })

    # Phase 2: Headless Blender baselines through orch-res run blender
    if blender_bl_jobs:
        bl_dec_jobs = [j for j in blender_bl_jobs if j["arm"] == "blender_decimate"]
        bl_qf_jobs = [j for j in blender_bl_jobs if j["arm"] == "blender_quadriflow"]
        bl_results = []
        bl_results.extend(_run_blender_batch(SPIKE_DIR / "blender_baselines.py", bl_dec_jobs, work_dir, "bl_decimate"))
        mid = len(bl_qf_jobs) // 2
        bl_results.extend(_run_blender_batch(SPIKE_DIR / "blender_baselines.py", bl_qf_jobs[:mid], work_dir, "bl_qf_1"))
        bl_results.extend(_run_blender_batch(SPIKE_DIR / "blender_baselines.py", bl_qf_jobs[mid:], work_dir, "bl_qf_2"))

        job_by_id = {j["id"]: j for j in blender_bl_jobs}
        for res in bl_results:
            j = job_by_id[res["id"]]
            short = j["short"]
            in_obj = Path(model_state[short]["in_obj"])
            out_obj = Path(res["out_obj"])
            if res.get("status") == "ok" and out_obj.is_file():
                bs = run_fymesher_bench_score(fbin, in_obj, out_obj, samples=args.samples)
                m = bs.get("metrics", {})
                row = {
                    "short": short, "model_id": j["model_id"], "role": j["role"], "synthetic": j["synthetic"],
                    "budget_tris": j["budget_tris"], "arm": j["arm"],
                    "status": "ok" if "error" not in bs else "score_error",
                    "quads_out": res.get("quads", 0), "tris_out": res.get("tris_equiv", 0),
                    "quad_share": round(float(res.get("quad_share", 0.0)), 4),
                    "mean_vis": m.get("mean_vis"), "haus_vis": m.get("haus_vis"),
                    "sil_iou_min": m.get("sil_iou_min"), "normal_dev_vis_deg": m.get("normal_dev_vis_deg"),
                    "wall_s": res.get("wall_s"), "out_obj": str(out_obj), "error": bs.get("error", ""),
                }
            else:
                row = {
                    "short": short, "model_id": j["model_id"], "role": j["role"], "synthetic": j["synthetic"],
                    "budget_tris": j["budget_tris"], "arm": j["arm"], "status": "failed",
                    "wall_s": res.get("wall_s"), "error": str(res.get("error", ""))[:200],
                }
            all_rows.append(row)
            model_state[short]["baseline_rows"].append(row)

    # Save CSV, JSON, and resumable state
    fieldnames = [
        "short", "model_id", "role", "synthetic", "budget_tris", "arm", "status", "accepted",
        "template_kind", "lod_name", "was_trimmed", "quads_out", "tris_out", "quad_share",
        "mean_vis", "haus_vis", "sil_iou_min", "normal_dev_vis_deg",
        "mean_vis_explained", "haus_vis_explained", "sil_iou_min_explained", "normal_dev_explained_deg",
        "unexplained_input_share", "loops_median_pct_diag_in", "null_uniform_median_pct_diag_in",
        "crease_enrichment_ratio", "wall_s", "error",
    ]
    csv_path = out_dir / "benchmark.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in all_rows:
            w.writerow(r)

    full_summary = {
        "models": {
            short: {
                "id": st["spec"]["id"],
                "role": st["spec"]["role"],
                "synthetic": st["spec"]["synthetic"],
                "n_tris_in": st["n_tris_in"],
                "accepted": st["accepted"],
                "template_kind": st["template_kind"],
                "winner_metrics": st["winner_metrics"],
                "feature_loop_alignment": st["winner_loops"],
                "attempts": st["attempts"],
            }
            for short, st in model_state.items()
        },
        "rows": all_rows,
    }
    (out_dir / "benchmark.json").write_text(json.dumps(full_summary, indent=2), encoding="utf-8")
    (work_dir / "bench_state.json").write_text(
        json.dumps({"model_state": model_state, "all_rows": all_rows}, indent=2), encoding="utf-8"
    )
    print(f"[bench] wrote {len(all_rows)} rows to {csv_path}", flush=True)
    return model_state, all_rows


def _run_render_sheets(
    model_state: dict[str, dict[str, Any]],
    out_dir: Path,
    work_dir: Path,
) -> None:
    tiles_dir = work_dir / "tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)
    render_jobs: list[dict[str, Any]] = []
    best_bl_by_model: dict[str, dict[str, Any] | None] = {}

    for short, st in model_state.items():
        sp = st["spec"]
        mid_budget = sp["budgets"][1]
        ok_mid = [
            r for r in st["baseline_rows"]
            if r.get("budget_tris") == mid_budget and r.get("status") == "ok" and r.get("mean_vis") is not None
        ]
        # Prefer budget-compliant baselines (<= 1.25x target budget) so a 60k-tri stall isn't called "best at 7.4k"
        ok_compliant = [r for r in ok_mid if int(r.get("tris_out", 0)) <= int(1.25 * mid_budget)]
        pool = ok_compliant if ok_compliant else ok_mid
        best_bl = min(pool, key=lambda r: float(r["mean_vis"])) if pool else None
        best_bl_by_model[short] = best_bl

        common_cam = {
            "rot_xyz_deg": list(st["view_rot"]),
            "bbox_lo": st["bbox_lo"],
            "bbox_hi": st["bbox_hi"],
            "azim_deg": sp["azim_deg"],
            "elev_deg": sp["elev_deg"],
            "res_x": 420,
            "res_y": 420,
        }
        render_jobs.append({
            "id": f"{short}_input",
            "mesh_obj": st["in_obj"],
            "out_png": str(tiles_dir / f"{short}_input.png"),
            "is_quad": False,
            **common_cam,
        })
        if best_bl and best_bl.get("out_obj"):
            render_jobs.append({
                "id": f"{short}_best_bl",
                "mesh_obj": best_bl["out_obj"],
                "out_png": str(tiles_dir / f"{short}_best_bl.png"),
                "is_quad": float(best_bl.get("quad_share", 0.0)) > 0.5,
                **common_cam,
            })
        if st["accepted"]:
            for ti, tr in enumerate(st["template_lod_rows"]):
                render_jobs.append({
                    "id": f"{short}_tpl_{ti}",
                    "mesh_obj": tr["out_obj"],
                    "out_png": str(tiles_dir / f"{short}_tpl_{ti}.png"),
                    "is_quad": True,
                    **common_cam,
                })

    _run_blender_batch(SPIKE_DIR / "blender_render_tile.py", render_jobs, work_dir, "render_tiles")

    sheet_manifest = []
    for short, st in model_state.items():
        sp = st["spec"]
        accepted = bool(st["accepted"])
        best_bl = best_bl_by_model[short]
        tpl_panels = []
        if accepted:
            for ti, tr in enumerate(st["template_lod_rows"]):
                tpl_panels.append({
                    **tr,
                    "quads": tr.get("quads_out", 0),
                    "tris_equiv": tr.get("tris_out", 0),
                    "png": tiles_dir / f"{short}_tpl_{ti}.png",
                })
        gate_sum = dict(st["winner_metrics"]) if accepted else {"attempts": st["attempts"]}
        sheet_jpg = out_dir / f"{short}_sheet.jpg"
        sz, qual = compose_model_sheet(
            out_jpg=sheet_jpg,
            model_id=sp["id"],
            role=sp["role"],
            input_tris=st["n_tris_in"],
            accepted=accepted,
            template_kind=st["template_kind"],
            input_png=tiles_dir / f"{short}_input.png",
            best_baseline=best_bl,
            best_baseline_png=(tiles_dir / f"{short}_best_bl.png") if best_bl else None,
            template_panels=tpl_panels,
            gate_summary=gate_sum,
            loop_summary=st["winner_loops"],
        )
        sheet_manifest.append({"short": short, "sheet": str(sheet_jpg), "bytes": sz, "quality": qual})
        print(f"[sheet] {sheet_jpg.name}: {sz/1024:.1f} KB (q={qual})", flush=True)

    (out_dir / "sheets_manifest.json").write_text(json.dumps(sheet_manifest, indent=2), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Run full FYM-T1 benchmark, baselines, metrics, and sheets.")
    tmp = Path(os.environ.get("TMPDIR", "/tmp"))
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[3] / "out/template_v01")
    ap.add_argument("--work-dir", type=Path, default=tmp / "bench_work")
    ap.add_argument("--templates-dir", type=Path, default=tmp / "templates")
    ap.add_argument("--synth-dir", type=Path, default=tmp / "synthetic_bodies")
    ap.add_argument("--fymesher-bin", type=Path, default=tmp / "fymesher")
    ap.add_argument("--samples", type=int, default=80_000, help="bench-score sample count")
    ap.add_argument("--skip-blender-baselines", action="store_true")
    ap.add_argument("--skip-render", action="store_true")
    ap.add_argument("--render-only", action="store_true", help="Reload saved bench_state.json and run rendering only")
    args = ap.parse_args()

    out_dir = assert_safe_output_path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = assert_safe_output_path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    if args.render_only:
        saved = json.loads((work_dir / "bench_state.json").read_text(encoding="utf-8"))
        model_state = saved["model_state"]
    else:
        model_state, _ = _run_fit_and_baselines(args, out_dir, work_dir)

    if not args.skip_render:
        _run_render_sheets(model_state, out_dir, work_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
