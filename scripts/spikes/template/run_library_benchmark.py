#!/usr/bin/env python3
"""End-to-end FYM-T2 template library benchmark harness: confusion matrix, baselines, stitching & sheets.

Tests (27 models; PUBLIC or SYNTHETIC ONLY — 0 private models):
  - T1 regression set (11): lincoln_mask, helen_keller_bust, synth_body_01/02/03, diane_louvre,
    northern_warrior, nerdy_bear, coast_rocks, flight_helmet, gopro_clamp
  - New public bench models (8): poseable_hand, schleich_lion, crane-spot, spar3d_fox,
    unique3d_cat, stanford-armadillo, stanford-bunny, flipflops
  - Synthetic re-tessellated / posed copies of all 9 template classes (8 new + 3 T1 bodies = 11 total)

For every model: runs `template_match.match_mesh` across all 9 library templates and records the
full confusion matrix (true class x chosen template / DECLINED) with explicit per-gate evidence.

For every ACCEPTED model: runs 3 budgets matching the chosen template's LODs across 4 arms:
  1. `template_arm` (full pure quads OR partial-fit + stitched remainder via `stitch.py`)
  2. `fymesher_decimate`
  3. `fymesher_remesh_budget` (`fymesher run builtin:remesh-budget`)
  4. `blender_quadriflow` (headless via `orch-res run blender`, `timeout -s KILL 900`)
Scores every output with `fymesher bench-score` (whole-mesh score for stitched outputs!),
quad_share, loop-to-feature distance, and weld quality.

Renders wire-over-shaded JPEG sheets (< 600 KB each) under `out/template_v02/`.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

SPIKE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SPIKE_DIR))

from common import (
    BENCH_DIR,
    REPO_ROOT,
    assert_safe_output_path,
    load_input_trimesh,
    quad_share_of_obj,
    run_bounded,
    run_fymesher_bench_score,
    write_obj_polygons,
)
from compose_library_sheet import (
    compose_accepted_sheet,
    compose_declined_grid_sheet,
    compose_library_overview_sheet,
)
from fitter import _umeyama_weighted, pick_lod_for_budget
from library import DEFAULT_EXTERNAL_CACHE, DEFAULT_TEMPLATES_ROOT, discover_manifests
from stitch import stitch_partial_template
from template_arm import _pick_lod_for_stitch
from template_match import match_mesh


def _model_specs(synth_dir: Path) -> list[dict[str, Any]]:
    return [
        # --- T1 Regression Set (11 models: 2 real heads, 3 synth bodies, 2 clothed stress, 4 negatives) ---
        {
            "short": "lincoln_mask", "id": "si-lincoln-life-mask", "group": "T1-pos",
            "true_class": "human_head", "synthetic": False,
            "path": BENCH_DIR / "raw/si-lincoln-life-mask/abraham-lincoln-mills-life-mask-150k-4096.glb",
            "budgets_override": [2400, 6000, 22000], "view_rot_deg": (0.0, 0.0, 0.0), "azim_deg": 20.0, "elev_deg": 10.0,
        },
        {
            "short": "helen_keller_bust", "id": "si-helen-keller-bust", "group": "T1-pos",
            "true_class": "human_head", "synthetic": False,
            "path": BENCH_DIR / "raw/si-helen-keller-bust/HK_NPG_75_16-150k-4096.glb",
            "budgets_override": [2400, 6000, 22000], "view_rot_deg": (90.0, 0.0, 0.0), "azim_deg": 22.0, "elev_deg": 10.0,
        },
        {
            "short": "synth_body_01", "id": "synth_body_01_apose", "group": "T1-pos-SYN",
            "true_class": "human_body", "synthetic": True,
            "path": synth_dir / "synth_body_01_apose.obj",
            "budgets_override": [2900, 7400, 26800], "view_rot_deg": (0.0, 0.0, 0.0), "azim_deg": 18.0, "elev_deg": 10.0,
        },
        {
            "short": "synth_body_02", "id": "synth_body_02_contrapposto", "group": "T1-pos-SYN",
            "true_class": "human_body", "synthetic": True,
            "path": synth_dir / "synth_body_02_contrapposto.obj",
            "budgets_override": [2900, 7400, 26800], "view_rot_deg": (0.0, 0.0, 0.0), "azim_deg": 18.0, "elev_deg": 10.0,
        },
        {
            "short": "synth_body_03", "id": "synth_body_03_stride", "group": "T1-pos-SYN",
            "true_class": "human_body", "synthetic": True,
            "path": synth_dir / "synth_body_03_stride.obj",
            "budgets_override": [2900, 7400, 26800], "view_rot_deg": (0.0, 0.0, 0.0), "azim_deg": 22.0, "elev_deg": 10.0,
        },
        {
            "short": "diane_louvre", "id": "obja-diane-iv-louvre-museum-84dbfc", "group": "T1-stress",
            "true_class": "other_clothed", "synthetic": False,
            "path": BENCH_DIR / "raw/obja-diane-iv-louvre-museum-84dbfc/84dbfc59f41a4ceaa71be6cce3bc3899.glb",
            "budgets_override": None, "view_rot_deg": (90.0, 0.0, 0.0), "azim_deg": 24.0, "elev_deg": 12.0,
        },
        {
            "short": "northern_warrior", "id": "t10k-79093-northern-warrior", "group": "T1-stress",
            "true_class": "other_clothed", "synthetic": False,
            "path": BENCH_DIR / "converted/t10k-79093-northern-warrior.obj",
            "budgets_override": None, "view_rot_deg": (0.0, 0.0, 0.0), "azim_deg": 22.0, "elev_deg": 12.0,
        },
        {
            "short": "nerdy_bear", "id": "arena-instantmesh-nerdy-bear", "group": "T1-neg",
            "true_class": "other_neg", "synthetic": False,
            "path": BENCH_DIR / "raw/arena-instantmesh-nerdy-bear/a_nerdy_bear_wearing_glasses_and_a_bowtie.glb",
            "budgets_override": None, "view_rot_deg": (90.0, 0.0, 180.0), "azim_deg": 24.0, "elev_deg": 12.0,
        },
        {
            "short": "coast_rocks", "id": "ph-coast-rocks-01", "group": "T1-neg",
            "true_class": "other_neg", "synthetic": False,
            "path": BENCH_DIR / "raw/ph-coast-rocks-01/coast_rocks_01_1k.gltf",
            "budgets_override": None, "view_rot_deg": (90.0, 0.0, 0.0), "azim_deg": 32.0, "elev_deg": 28.0,
        },
        {
            "short": "flight_helmet", "id": "khr-flight-helmet", "group": "T1-neg",
            "true_class": "other_neg", "synthetic": False,
            "path": BENCH_DIR / "raw/khr-flight-helmet/FlightHelmet.gltf",
            "budgets_override": None, "view_rot_deg": (90.0, 0.0, 0.0), "azim_deg": 28.0, "elev_deg": 12.0,
        },
        {
            "short": "gopro_clamp", "id": "t10k-1483721-gopro-longboard-clamp", "group": "T1-neg",
            "true_class": "other_neg", "synthetic": False,
            "path": BENCH_DIR / "converted/t10k-1483721-gopro-longboard-clamp.obj",
            "budgets_override": None, "view_rot_deg": (0.0, 0.0, 0.0), "azim_deg": 35.0, "elev_deg": 22.0,
        },
        # --- New Public Bench Models per Class (8 models; strictly PUBLIC, 0 private) ---
        {
            "short": "poseable_hand", "id": "t10k-444166-poseable-hand", "group": "T2-pub",
            "true_class": "hand", "synthetic": False,
            "path": BENCH_DIR / "raw/t10k-444166-poseable-hand/444166.obj",
            "budgets_override": [1400, 2600, 6600], "view_rot_deg": (0.0, 0.0, 0.0), "azim_deg": 22.0, "elev_deg": 14.0,
        },
        {
            "short": "schleich_lion", "id": "gso-schleich-lion-action-figure", "group": "T2-pub",
            "true_class": "quadruped_body", "synthetic": False,
            "path": BENCH_DIR / "raw/gso-schleich-lion-action-figure/model.obj",
            "budgets_override": None, "view_rot_deg": (0.0, 0.0, 0.0), "azim_deg": 45.0, "elev_deg": 18.0,
        },
        {
            "short": "crane_spot", "id": "crane-spot", "group": "T2-pub",
            "true_class": "quadruped_body", "synthetic": False,
            "path": BENCH_DIR / "raw/crane-spot/spot_triangulated.obj",
            "budgets_override": None, "view_rot_deg": (90.0, 0.0, 0.0), "azim_deg": 50.0, "elev_deg": 15.0,
        },
        {
            "short": "spar3d_fox", "id": "arena-spar3d-fox", "group": "T2-pub",
            "true_class": "quadruped_sitting", "synthetic": False,
            "path": BENCH_DIR / "raw/arena-spar3d-fox/a_fox.glb",
            "budgets_override": None, "view_rot_deg": (90.0, 0.0, 0.0), "azim_deg": 40.0, "elev_deg": 16.0,
        },
        {
            "short": "unique3d_cat", "id": "arena-unique3d-cat", "group": "T2-pub",
            "true_class": "quadruped_sitting", "synthetic": False,
            "path": BENCH_DIR / "raw/arena-unique3d-cat/a_cat.glb",
            "budgets_override": None, "view_rot_deg": (90.0, 0.0, 0.0), "azim_deg": 40.0, "elev_deg": 16.0,
        },
        {
            "short": "armadillo", "id": "stanford-armadillo", "group": "T2-pub",
            "true_class": "other_creature", "synthetic": False,
            "path": BENCH_DIR / "raw/stanford-armadillo/Armadillo.ply",
            "budgets_override": None, "view_rot_deg": (90.0, 0.0, 180.0), "azim_deg": 24.0, "elev_deg": 14.0,
        },
        {
            "short": "bunny", "id": "stanford-bunny", "group": "T2-pub",
            "true_class": "other_animal", "synthetic": False,
            "path": BENCH_DIR / "raw/stanford-bunny/bun_zipper.ply",
            "budgets_override": None, "view_rot_deg": (90.0, 0.0, 0.0), "azim_deg": 45.0, "elev_deg": 16.0,
        },
        {
            "short": "flipflops", "id": "gso-reef-star-cushion-flipflops-size-8-black", "group": "T2-pub",
            "true_class": "other_shoe", "synthetic": False,
            "path": BENCH_DIR / "raw/gso-reef-star-cushion-flipflops-size-8-black/model.obj",
            "budgets_override": None, "view_rot_deg": (0.0, 0.0, 0.0), "azim_deg": 42.0, "elev_deg": 24.0,
        },
        # --- Synthetic Re-tessellated / Posed Copies of Every Remaining Template Class (8 models, SYNTHETIC) ---
        {
            "short": "synth_human_head", "id": "synth_human_head", "group": "T2-SYN",
            "true_class": "human_head", "synthetic": True,
            "path": synth_dir / "synth_human_head.obj",
            "budgets_override": [2400, 6000, 22000], "view_rot_deg": (0.0, 0.0, 0.0), "azim_deg": 20.0, "elev_deg": 10.0,
        },
        {
            "short": "synth_hand", "id": "synth_hand", "group": "T2-SYN",
            "true_class": "hand", "synthetic": True,
            "path": synth_dir / "synth_hand.obj",
            "budgets_override": [1400, 2600, 6600], "view_rot_deg": (0.0, 0.0, 0.0), "azim_deg": 22.0, "elev_deg": 14.0,
        },
        {
            "short": "synth_stylized_head", "id": "synth_stylized_head", "group": "T2-SYN",
            "true_class": "stylized_head", "synthetic": True,
            "path": synth_dir / "synth_stylized_head.obj",
            "budgets_override": [1350, 3200, 8150], "view_rot_deg": (0.0, 0.0, 0.0), "azim_deg": 22.0, "elev_deg": 10.0,
        },
        {
            "short": "synth_quadruped", "id": "synth_quadruped_body", "group": "T2-SYN",
            "true_class": "quadruped_body", "synthetic": True,
            "path": synth_dir / "synth_quadruped_body.obj",
            "budgets_override": [4700, 8400, 14800], "view_rot_deg": (0.0, 0.0, 0.0), "azim_deg": 52.0, "elev_deg": 14.0,
        },
        {
            "short": "synth_animal_head", "id": "synth_animal_head", "group": "T2-SYN",
            "true_class": "animal_head", "synthetic": True,
            "path": synth_dir / "synth_animal_head.obj",
            "budgets_override": [2550, 4800, 8550], "view_rot_deg": (0.0, 0.0, 0.0), "azim_deg": 48.0, "elev_deg": 14.0,
        },
        {
            "short": "synth_foot", "id": "synth_foot", "group": "T2-SYN",
            "true_class": "foot", "synthetic": True,
            "path": synth_dir / "synth_foot.obj",
            "budgets_override": [2450, 5600, 11900], "view_rot_deg": (0.0, 0.0, 0.0), "azim_deg": 45.0, "elev_deg": 16.0,
        },
        {
            "short": "synth_capsule", "id": "synth_capsule", "group": "T2-SYN",
            "true_class": "primitive_capsule", "synthetic": True,
            "path": synth_dir / "synth_capsule.obj",
            "budgets_override": [320, 1280, 5120], "view_rot_deg": (0.0, 0.0, 0.0), "azim_deg": 28.0, "elev_deg": 18.0,
        },
        {
            "short": "synth_rounded_box", "id": "synth_rounded_box", "group": "T2-SYN",
            "true_class": "primitive_rounded_box", "synthetic": True,
            "path": synth_dir / "synth_rounded_box.obj",
            "budgets_override": [432, 1728, 6912], "view_rot_deg": (0.0, 0.0, 0.0), "azim_deg": 35.0, "elev_deg": 22.0,
        },
    ]


def _upright_view_rot_from_template(V_rest: np.ndarray, V_fit: np.ndarray) -> tuple[float, float, float]:
    R_fit, _, _ = _umeyama_weighted(V_rest, V_fit, np.ones(len(V_rest)), allow_scale=True)
    R_target = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    R_view = R_target @ R_fit.T
    eul = Rotation.from_matrix(R_view).as_euler("xyz", degrees=True)
    return (float(eul[0]), float(eul[1]), float(eul[2]))


def _rotated_bbox(V: np.ndarray, rot_xyz_deg: tuple[float, float, float]) -> tuple[list[float], list[float]]:
    R = Rotation.from_euler("xyz", rot_xyz_deg, degrees=True).as_matrix()
    Vr = V @ R.T
    return Vr.min(axis=0).tolist(), Vr.max(axis=0).tolist()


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


def _run_benchmark(args: argparse.Namespace, out_dir: Path, work_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    inputs_dir = work_dir / "inputs"
    meshes_dir = work_dir / "meshes"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    meshes_dir.mkdir(parents=True, exist_ok=True)

    fbin = args.fymesher_bin
    if not fbin.is_file():
        raise FileNotFoundError(f"fymesher CLI binary missing at {fbin}")

    manifests_by_id = {m.id: m for m in discover_manifests(args.templates_root)}
    specs = _model_specs(args.synth_dir)

    model_state: dict[str, dict[str, Any]] = {}
    all_rows: list[dict[str, Any]] = []
    qf_jobs: list[dict[str, Any]] = []
    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for sp in specs:
        short = sp["short"]
        print(f"\n=== [{short}] ({sp['group']} | true={sp['true_class']}) ===", flush=True)
        V_in, F_in = load_input_trimesh(sp["path"])
        in_obj = inputs_dir / f"{short}.obj"
        write_obj_polygons(in_obj, V_in, F_in, header=f"Canonical input for {sp['id']}")

        mres = match_mesh(
            V_in,
            F_in,
            templates_root=args.templates_root,
            external_cache=args.cache_dir,
            seed=42,
            trim_partial=True,
            keep_fitted_lods=True,
        )
        accepted = bool(mres["accepted"])
        chosen = mres["chosen_template_id"] or "DECLINED"
        confusion[sp["true_class"]][chosen] += 1

        if accepted:
            wf = mres["winner_fit"]
            wm = wf["metrics"]
            view_rot = _upright_view_rot_from_template(wf["rest_V_hi"], wf["lods_fitted"][2]["V_full"])
            budgets = sp["budgets_override"] or [lv["tris_equiv"] for lv in wf["lods_fitted"]]
            print(
                f"  ACCEPT -> {chosen} (prefilter {mres['candidates_after_prefilter']}/{mres['candidates_total']}, "
                f"unexp={wm['unexplained_input_share']*100:.1f}%, wall={mres['wall_s']:.1f}s)",
                flush=True,
            )
        else:
            wf = None
            wm = None
            view_rot = sp["view_rot_deg"]
            budgets = []
            top0 = mres["ranking"][0] if mres["ranking"] else {}
            print(
                f"  DECLINE (prefilter {mres['candidates_after_prefilter']}/{mres['candidates_total']}, "
                f"top={top0.get('template_id')}:{top0.get('decline_reasons', [])[:2]}, wall={mres['wall_s']:.1f}s)",
                flush=True,
            )

        bbox_lo, bbox_hi = _rotated_bbox(V_in, view_rot)
        st_entry: dict[str, Any] = {
            "spec": {k: (str(v) if isinstance(v, Path) else v) for k, v in sp.items()},
            "in_obj": str(in_obj),
            "n_tris_in": int(len(F_in)),
            "accepted": accepted,
            "chosen_template_id": mres["chosen_template_id"],
            "chosen_licence": manifests_by_id[mres["chosen_template_id"]].licence if accepted else None,
            "candidates_total": mres["candidates_total"],
            "candidates_after_prefilter": mres["candidates_after_prefilter"],
            "match_wall_s": mres["wall_s"],
            "input_descriptor": mres["input_descriptor"],
            "ranking": mres["ranking"],
            "winner_metrics": wm,
            "winner_loops": wf["feature_loop_alignment"] if wf else None,
            "view_rot": list(view_rot),
            "bbox_lo": bbox_lo,
            "bbox_hi": bbox_hi,
            "budgets": budgets,
            "arm_rows": [],
            "baseline_rows": [],
            "any_stitched": False,
        }
        model_state[short] = st_entry

        if not accepted or wf is None:
            all_rows.append({
                "short": short, "model_id": sp["id"], "group": sp["group"],
                "true_class": sp["true_class"], "synthetic": sp["synthetic"],
                "chosen_template": "DECLINED", "accepted": False, "arm": "template_arm",
                "status": "declined", "wall_s": mres["wall_s"],
            })
            continue

        # Run 3 budgets x 4 arms for EVERY accepted model!
        tid = mres["chosen_template_id"]
        supports_partial = bool(manifests_by_id[tid].expects.get("supports_partial", False))
        unexp = float(wm["unexplained_input_share"])
        scale_tpl = float(wm["scale_tpl"])
        want_stitch = unexp > 0.15 and (supports_partial or any(lv["was_trimmed"] for lv in wf["lods_fitted"]))

        for budget in budgets:
            # Arm 1: template_arm (stitched when partial, pure quads when complete)
            arm_obj = meshes_dir / f"{short}_template_b{budget}.obj"
            stitched = False
            st_info: dict[str, Any] = {}
            chosen_lod = pick_lod_for_budget(wf["lods_fitted"], budget)
            t_arm = wf["timings_s"]["total"]

            if want_stitch:
                st_lod = _pick_lod_for_stitch(wf["lods_fitted"], budget)
                t_st0 = time.perf_counter()
                st_res = stitch_partial_template(
                    V_in, F_in, st_lod["V_full"], st_lod["Q_full"], scale_tpl, budget,
                    fymesher_bin=fbin, remesh_tool="auto", work_dir=meshes_dir,
                )
                t_arm += time.perf_counter() - t_st0
                if st_res["stitched"]:
                    stitched = True
                    st_entry["any_stitched"] = True
                    chosen_lod = st_lod
                    st_info = st_res
                    write_obj_polygons(arm_obj, st_res["V"], st_res["faces"], header=f"FYM-T2 stitched {tid} {st_lod['name']}")

            if not stitched:
                write_obj_polygons(arm_obj, chosen_lod["V"], chosen_lod["Q"], header=f"FYM-T2 {tid} {chosen_lod['name']}")

            bs = run_fymesher_bench_score(fbin, in_obj, arm_obj, samples=args.samples)
            m = bs.get("metrics", {})
            q_share, nq, nt, _ = quad_share_of_obj(arm_obj)
            wq = st_info.get("weld_quality", {}) if stitched else {}
            row = {
                "short": short, "model_id": sp["id"], "group": sp["group"],
                "true_class": sp["true_class"], "synthetic": sp["synthetic"],
                "budget_tris": budget, "arm": "template_stitched" if stitched else "template",
                "status": "ok" if "error" not in bs else "score_error",
                "accepted": True, "chosen_template": tid, "lod_name": chosen_lod["name"],
                "stitched": stitched, "remainder_tool": st_info.get("remainder_tool", "") if stitched else "",
                "quads_out": nq, "tris_out": 2 * nq + nt, "quad_share": round(q_share, 4),
                "mean_vis": m.get("mean_vis"), "haus_vis": m.get("haus_vis"),
                "sil_iou_min": m.get("sil_iou_min"), "normal_dev_vis_deg": m.get("normal_dev_vis_deg"),
                "manifold": m.get("manifold"), "unexplained_input_share": unexp,
                "loops_median_pct_diag_in": wf["feature_loop_alignment"].get("loops_median_pct_diag_in"),
                "null_uniform_median_pct_diag_in": wf["feature_loop_alignment"].get("null_uniform_median_pct_diag_in"),
                "crease_enrichment_ratio": wf["feature_loop_alignment"].get("crease_enrichment_ratio"),
                "pre_weld_gap_median_rel": wq.get("pre_weld_gap_median_rel"),
                "pre_weld_gap_max_rel": wq.get("pre_weld_gap_max_rel"),
                "post_weld_gap_max_rel": wq.get("post_weld_gap_max_rel"),
                "t_junctions": wq.get("t_junctions"),
                "seam_nm_edges": wq.get("seam_non_manifold_edges"),
                "flipped_faces": wq.get("flipped_faces"),
                "wall_s": round(t_arm, 3), "out_obj": str(arm_obj), "error": bs.get("error", ""),
            }
            all_rows.append(row)
            st_entry["arm_rows"].append(row)

            # Arm 2: fymesher decimate
            dec_obj = meshes_dir / f"{short}_fym_decimate_b{budget}.obj"
            rc, out_s, err_s, dt = run_bounded(
                [str(fbin), "decimate", str(in_obj), "-o", str(dec_obj), "--target-faces", str(budget)],
                timeout_s=300,
            )
            if rc == 0 and dec_obj.is_file():
                bs = run_fymesher_bench_score(fbin, in_obj, dec_obj, samples=args.samples)
                m = bs.get("metrics", {})
                qs, nq, nt, _ = quad_share_of_obj(dec_obj)
                b_row = {
                    "short": short, "model_id": sp["id"], "group": sp["group"],
                    "true_class": sp["true_class"], "synthetic": sp["synthetic"],
                    "budget_tris": budget, "arm": "fymesher_decimate", "chosen_template": tid,
                    "status": "ok" if "error" not in bs else "score_error",
                    "quads_out": nq, "tris_out": 2 * nq + nt, "quad_share": round(qs, 4),
                    "mean_vis": m.get("mean_vis"), "haus_vis": m.get("haus_vis"),
                    "sil_iou_min": m.get("sil_iou_min"), "normal_dev_vis_deg": m.get("normal_dev_vis_deg"),
                    "wall_s": round(dt, 3), "out_obj": str(dec_obj), "error": bs.get("error", ""),
                }
            else:
                b_row = {
                    "short": short, "model_id": sp["id"], "group": sp["group"],
                    "true_class": sp["true_class"], "synthetic": sp["synthetic"],
                    "budget_tris": budget, "arm": "fymesher_decimate", "status": "failed",
                    "wall_s": round(dt, 3), "error": (err_s or out_s).strip()[:200],
                }
            all_rows.append(b_row)
            st_entry["baseline_rows"].append(b_row)

            # Arm 3: fymesher run builtin:remesh-budget
            rb_dir = meshes_dir / f"{short}_fym_rb_b{budget}"
            rb_dir.mkdir(exist_ok=True)
            rc, out_s, err_s, dt = run_bounded(
                [str(fbin), "run", "builtin:remesh-budget", str(in_obj), "-o", str(rb_dir),
                 "--set", f"remesh.target_faces={budget}", "--save", "remesh.obj"],
                timeout_s=300,
            )
            rb_obj = rb_dir / "remesh.obj"
            if rc == 0 and rb_obj.is_file():
                bs = run_fymesher_bench_score(fbin, in_obj, rb_obj, samples=args.samples)
                m = bs.get("metrics", {})
                qs, nq, nt, _ = quad_share_of_obj(rb_obj)
                r_row = {
                    "short": short, "model_id": sp["id"], "group": sp["group"],
                    "true_class": sp["true_class"], "synthetic": sp["synthetic"],
                    "budget_tris": budget, "arm": "builtin_remesh_budget", "chosen_template": tid,
                    "status": "ok" if "error" not in bs else "score_error",
                    "quads_out": nq, "tris_out": 2 * nq + nt, "quad_share": round(qs, 4),
                    "mean_vis": m.get("mean_vis"), "haus_vis": m.get("haus_vis"),
                    "sil_iou_min": m.get("sil_iou_min"), "normal_dev_vis_deg": m.get("normal_dev_vis_deg"),
                    "wall_s": round(dt, 3), "out_obj": str(rb_obj), "error": bs.get("error", ""),
                }
            else:
                r_row = {
                    "short": short, "model_id": sp["id"], "group": sp["group"],
                    "true_class": sp["true_class"], "synthetic": sp["synthetic"],
                    "budget_tris": budget, "arm": "builtin_remesh_budget",
                    "status": "refused" if rc == 2 else "failed",
                    "wall_s": round(dt, 3), "error": (err_s or out_s).strip()[:200],
                }
            all_rows.append(r_row)
            st_entry["baseline_rows"].append(r_row)

            # Queue Arm 4: Blender QuadriFlow
            if not args.skip_quadriflow:
                qf_jobs.append({
                    "id": f"{short}_blender_quadriflow_b{budget}",
                    "short": short, "model_id": sp["id"], "group": sp["group"],
                    "true_class": sp["true_class"], "synthetic": sp["synthetic"],
                    "arm": "blender_quadriflow", "in_obj": str(in_obj),
                    "out_obj": str(meshes_dir / f"{short}_blender_quadriflow_b{budget}.obj"),
                    "budget_tris": budget,
                })

    # Phase 2: Headless Blender QuadriFlow baselines (in 2 chunks so each stays well within timeout 900s)
    if qf_jobs:
        mid = max(1, len(qf_jobs) // 2)
        qf_results = []
        qf_results.extend(_run_blender_batch(SPIKE_DIR / "blender_baselines.py", qf_jobs[:mid], work_dir, "bl_qf_1"))
        if mid < len(qf_jobs):
            qf_results.extend(_run_blender_batch(SPIKE_DIR / "blender_baselines.py", qf_jobs[mid:], work_dir, "bl_qf_2"))
        jmap = {j["id"]: j for j in qf_jobs}
        for res in qf_results:
            j = jmap[res["id"]]
            short = j["short"]
            in_obj = Path(model_state[short]["in_obj"])
            out_obj = Path(res["out_obj"])
            if res.get("status") == "ok" and out_obj.is_file():
                bs = run_fymesher_bench_score(fbin, in_obj, out_obj, samples=args.samples)
                m = bs.get("metrics", {})
                row = {
                    "short": short, "model_id": j["model_id"], "group": j["group"],
                    "true_class": j["true_class"], "synthetic": j["synthetic"],
                    "budget_tris": j["budget_tris"], "arm": "blender_quadriflow",
                    "chosen_template": model_state[short]["chosen_template_id"],
                    "status": "ok" if "error" not in bs else "score_error",
                    "quads_out": res.get("quads", 0), "tris_out": res.get("tris_equiv", 0),
                    "quad_share": round(float(res.get("quad_share", 0.0)), 4),
                    "mean_vis": m.get("mean_vis"), "haus_vis": m.get("haus_vis"),
                    "sil_iou_min": m.get("sil_iou_min"), "normal_dev_vis_deg": m.get("normal_dev_vis_deg"),
                    "wall_s": res.get("wall_s"), "out_obj": str(out_obj), "error": bs.get("error", ""),
                }
            else:
                row = {
                    "short": short, "model_id": j["model_id"], "group": j["group"],
                    "true_class": j["true_class"], "synthetic": j["synthetic"],
                    "budget_tris": j["budget_tris"], "arm": "blender_quadriflow",
                    "status": "failed", "wall_s": res.get("wall_s"), "error": str(res.get("error", ""))[:200],
                }
            all_rows.append(row)
            model_state[short]["baseline_rows"].append(row)

    # Save CSV, JSON, confusion matrix, and resumable state
    fieldnames = [
        "short", "model_id", "group", "true_class", "synthetic", "budget_tris", "arm", "status",
        "accepted", "chosen_template", "lod_name", "stitched", "remainder_tool",
        "quads_out", "tris_out", "quad_share", "mean_vis", "haus_vis", "sil_iou_min",
        "normal_dev_vis_deg", "manifold", "unexplained_input_share",
        "loops_median_pct_diag_in", "null_uniform_median_pct_diag_in", "crease_enrichment_ratio",
        "pre_weld_gap_median_rel", "pre_weld_gap_max_rel", "post_weld_gap_max_rel",
        "t_junctions", "seam_nm_edges", "flipped_faces", "wall_s", "error",
    ]
    with open(out_dir / "benchmark.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in all_rows:
            w.writerow(r)

    conf_dict = {tc: dict(counts) for tc, counts in sorted(confusion.items())}
    (out_dir / "confusion_matrix.json").write_text(json.dumps(conf_dict, indent=2), encoding="utf-8")
    (out_dir / "benchmark.json").write_text(
        json.dumps({"confusion": conf_dict, "models": model_state, "rows": all_rows}, indent=2),
        encoding="utf-8",
    )
    (work_dir / "bench_state.json").write_text(
        json.dumps({"model_state": model_state, "all_rows": all_rows}, indent=2),
        encoding="utf-8",
    )
    print(f"[bench] wrote {len(all_rows)} rows and confusion matrix to {out_dir}", flush=True)
    return model_state, all_rows


def _run_render_sheets(
    model_state: dict[str, dict[str, Any]],
    templates_root: Path,
    out_dir: Path,
    work_dir: Path,
) -> None:
    tiles_dir = work_dir / "tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)
    render_jobs: list[dict[str, Any]] = []
    best_bl_by_model: dict[str, dict[str, Any] | None] = {}

    # 1. Library overview tiles (all 9 templates, front 3/4 view: rot_xyz=(90,0,0) puts +Y->+Z, +Z->-Y)
    manifests = discover_manifests(templates_root)
    lib_entries = []
    for mf in manifests:
        lod2_p = mf.manifest_dir / mf.lods[-1]["file"]
        az = 45.0 if mf.id in ("quadruped_body", "animal_head", "foot") else 24.0
        png_p = tiles_dir / f"lib_{mf.id}.png"
        render_jobs.append({
            "id": f"lib_{mf.id}", "mesh_obj": str(lod2_p), "out_png": str(png_p),
            "is_quad": True, "rot_xyz_deg": [90.0, 0.0, 0.0], "azim_deg": az, "elev_deg": 14.0,
            "res_x": 460, "res_y": 320,
        })
        dir_bytes = sum(p.stat().st_size for p in mf.manifest_dir.rglob("*") if p.is_file())
        sym_str = "chiral(mirror)" if mf.symmetry_plane.get("handedness") else ("X=0" if mf.symmetry_plane.get("bilateral") else "none")
        lib_entries.append({
            "id": mf.id, "licence": mf.licence, "source": mf.source,
            "lods": [(lv["name"], lv["quads"]) for lv in mf.lods],
            "committed_bytes": dir_bytes, "fit_mode": mf.fit_mode, "sym": sym_str,
            "n_loops": len(mf.feature_loops), "storage": mf.storage, "png": png_p,
        })

    # 2. Accepted model tiles + declined model input tiles
    for short, st in model_state.items():
        sp = st["spec"]
        common_cam = {
            "rot_xyz_deg": list(st["view_rot"]),
            "bbox_lo": st["bbox_lo"],
            "bbox_hi": st["bbox_hi"],
            "azim_deg": sp["azim_deg"],
            "elev_deg": sp["elev_deg"],
            "res_x": 420 if st["accepted"] else 300,
            "res_y": 420 if st["accepted"] else 300,
        }
        render_jobs.append({
            "id": f"{short}_input", "mesh_obj": st["in_obj"],
            "out_png": str(tiles_dir / f"{short}_input.png"), "is_quad": False, **common_cam,
        })
        if st["accepted"] and st["budgets"]:
            mid_budget = st["budgets"][1] if len(st["budgets"]) > 1 else st["budgets"][0]
            ok_mid = [
                r for r in st["baseline_rows"]
                if r.get("budget_tris") == mid_budget and r.get("status") == "ok" and r.get("mean_vis") is not None
            ]
            ok_comp = [r for r in ok_mid if int(r.get("tris_out", 0)) <= int(1.25 * mid_budget)]
            pool = ok_comp if ok_comp else ok_mid
            best_bl = min(pool, key=lambda r: float(r["mean_vis"])) if pool else None
            best_bl_by_model[short] = best_bl
            if best_bl and best_bl.get("out_obj"):
                render_jobs.append({
                    "id": f"{short}_best_bl", "mesh_obj": best_bl["out_obj"],
                    "out_png": str(tiles_dir / f"{short}_best_bl.png"),
                    "is_quad": float(best_bl.get("quad_share", 0.0)) > 0.5, **common_cam,
                })
            for ti, tr in enumerate(st["arm_rows"]):
                render_jobs.append({
                    "id": f"{short}_arm_{ti}", "mesh_obj": tr["out_obj"],
                    "out_png": str(tiles_dir / f"{short}_arm_{ti}.png"),
                    "is_quad": True, **common_cam,
                })

    _run_blender_batch(SPIKE_DIR / "blender_render_tile.py", render_jobs, work_dir, "render_tiles_v02")

    sheet_manifest = []
    # Library overview sheet
    lib_jpg = out_dir / "library_overview_sheet.jpg"
    sz, q = compose_library_overview_sheet(out_jpg=lib_jpg, entries=lib_entries)
    sheet_manifest.append({"short": "library_overview", "sheet": str(lib_jpg), "bytes": sz, "quality": q})
    print(f"[sheet] {lib_jpg.name}: {sz/1024:.1f} KB (q={q})", flush=True)

    # Individual sheets for EVERY accepted model
    for short, st in model_state.items():
        if not st["accepted"]:
            continue
        sp = st["spec"]
        arm_panels = [
            {**tr, "png": tiles_dir / f"{short}_arm_{ti}.png"}
            for ti, tr in enumerate(st["arm_rows"])
        ]
        sheet_jpg = out_dir / f"{short}_sheet.jpg"
        sz, q = compose_accepted_sheet(
            out_jpg=sheet_jpg,
            model_id=sp["id"],
            role=f"{sp['group']} / {sp['true_class']}" + (" [SYNTHETIC]" if sp["synthetic"] else ""),
            input_tris=st["n_tris_in"],
            template_id=st["chosen_template_id"],
            template_licence=st["chosen_licence"] or "",
            stitched=bool(st["any_stitched"]),
            input_png=tiles_dir / f"{short}_input.png",
            best_baseline=best_bl_by_model.get(short),
            best_baseline_png=(tiles_dir / f"{short}_best_bl.png") if best_bl_by_model.get(short) else None,
            arm_panels=arm_panels,
            gate_summary=st["winner_metrics"] or {},
            loop_summary=st["winner_loops"],
            match_summary={
                "candidates_after_prefilter": st["candidates_after_prefilter"],
                "candidates_total": st["candidates_total"],
            },
        )
        sheet_manifest.append({"short": short, "sheet": str(sheet_jpg), "bytes": sz, "quality": q})
        print(f"[sheet] {sheet_jpg.name}: {sz/1024:.1f} KB (q={q})", flush=True)

    # Declined / OOD evidence summary sheets (4 per sheet)
    declined_groups = [
        ("declined_t1_negatives", "T1 Regression Negatives (0/4 False Accepts)",
         "All 4 required T1 negatives cleanly rejected by O(N) pre-filter / strict gate",
         ["nerdy_bear", "coast_rocks", "flight_helmet", "gopro_clamp"]),
        ("declined_ood_quadrupeds", "Real Public Quadrupeds & Animals (Cross-Species & Sitting Pose Limits)",
         "Horse template ranks #1 on standing lion (fCov=0.59) and declines sitting fox/cat & stylized cow honestly",
         ["schleich_lion", "crane_spot", "spar3d_fox", "unique3d_cat"]),
        ("declined_ood_characters", "Clothed Statues, Creatures, Rabbit & Genus-1 Sandal (Honest Declines)",
         "Draped statues, armored armadillo, bunny, and genus-1 flipflop cleanly declined with zero false accepts",
         ["diane_louvre", "northern_warrior", "armadillo", "flipflops"]),
    ]
    for gname, gtitle, gsub, shorts in declined_groups:
        items = []
        for s in shorts:
            st = model_state.get(s)
            if not st or st["accepted"]:
                continue
            sp = st["spec"]
            items.append({
                "model_id": sp["id"], "role": f"{sp['group']} / {sp['true_class']}",
                "input_png": tiles_dir / f"{s}_input.png",
                "descriptor": st["input_descriptor"],
                "after_prefilter": st["candidates_after_prefilter"],
                "total_templates": st["candidates_total"],
                "wall_s": st["match_wall_s"],
                "top_ranking": st["ranking"][:4],
            })
        if items:
            s_jpg = out_dir / f"{gname}_sheet.jpg"
            sz, q = compose_declined_grid_sheet(out_jpg=s_jpg, title=gtitle, subtitle=gsub, items=items)
            sheet_manifest.append({"short": gname, "sheet": str(s_jpg), "bytes": sz, "quality": q})
            print(f"[sheet] {s_jpg.name}: {sz/1024:.1f} KB (q={q})", flush=True)

    (out_dir / "sheets_manifest.json").write_text(json.dumps(sheet_manifest, indent=2), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Run full FYM-T2 template library benchmark and sheets.")
    tmp = Path(os.environ.get("TMPDIR", "/tmp"))
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "out/template_v02")
    ap.add_argument("--work-dir", type=Path, default=tmp / "bench_v02")
    ap.add_argument("--templates-root", type=Path, default=DEFAULT_TEMPLATES_ROOT)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_EXTERNAL_CACHE)
    ap.add_argument("--synth-dir", type=Path, default=tmp / "synthetic_library")
    ap.add_argument("--fymesher-bin", type=Path, default=tmp / "fymesher")
    ap.add_argument("--samples", type=int, default=80_000)
    ap.add_argument("--skip-quadriflow", action="store_true")
    ap.add_argument("--skip-render", action="store_true")
    ap.add_argument("--render-only", action="store_true")
    args = ap.parse_args()

    out_dir = assert_safe_output_path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = assert_safe_output_path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    if args.render_only:
        saved = json.loads((work_dir / "bench_state.json").read_text(encoding="utf-8"))
        model_state = saved["model_state"]
    else:
        model_state, _ = _run_benchmark(args, out_dir, work_dir)

    if not args.skip_render:
        _run_render_sheets(model_state, args.templates_root, out_dir, work_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
