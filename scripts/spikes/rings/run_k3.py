"""FYM-K3 full benchmark & visual sheet driver: 7 positive models x 3 budgets (20k, 5k, 1.5k) + 2 negatives.

Compares K3 (global MILP quantised + bilateral mirror) against:
  - K1 (`rings_quad`, monotonic n_out = n_L + n_R)
  - G2 (`g2_local`, local bridge-solver annulus reducers)
  - Blender QuadriFlow (`quadriflow`)
  - fymesher field route (`fymesher run builtin:remesh-quad-dominant`, `route_a_unguided`)

Reuses committed baseline numbers from `out/{rings_v01,rings_v02,bridge_v01}/`
where budgets match, runs K1 + QuadriFlow at 5k to capture exact OBJs & full pole/CV/loop metrics for
the 5k 2x3 sheets (`K1 | K3 | QuadriFlow`, full + face close-up, poles marked), and renders all tiles
in ONE Blender lease under `orch-res run blender -- timeout -s KILL 900 blender -b --factory-startup ...`.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

RINGS_DIR = Path(__file__).resolve().parent
BRIDGE_DIR = RINGS_DIR.parent / "bridge"
for _p in (str(RINGS_DIR), str(BRIDGE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common import (
    PUBLIC_MODELS,
    load_clean_mesh,
    make_working_tessellations,
    run_fymesher_bench_score,
    save_obj_poly,
    save_obj_tri,
)
from landmarks import (
    compute_organic_gate_metrics,
    detect_bilateral_symmetry,
    evaluate_decline_gate,
    extract_landmarks_per_field,
)
from mesher import emit_ring_landmark_quad_mesh
from rings_layout import build_global_harmonic_layout, build_local_rings_and_spokes
from scalar_fields import compute_all_scalar_fields
from synth_face import build_synthetic_face
from weld import load_obj_poly

from layout_graph import build_layout_graph
from loop_metrics_k3 import measure_k3_topology_and_loops
from mesher_v2 import emit_quantised_ring_mesh
from render_k3_sheets import FACE_CLOSEUPS, compose_k3_sheet


BUDGETS = (20000, 5000, 1500)


def _load_k2_baselines(csv_path: Path) -> dict[tuple[str, int, str], dict[str, Any]]:
    """Load K1 (`rings_quad`), QuadriFlow (`quadriflow`), and field route (`route_a_unguided`) from K2 CSV."""
    out: dict[tuple[str, int, str], dict[str, Any]] = {}
    if not csv_path.exists():
        return out
    arm_map = {
        "rings_quad": "k1",
        "quadriflow": "quadriflow",
        "route_a_unguided": "fymesher_qd",
    }
    with csv_path.open("r", newline="") as fh:
        for row in csv.DictReader(fh):
            arm_raw = row.get("arm", "")
            if arm_raw not in arm_map:
                continue
            model = row["model"]
            budget = int(row["budget"])
            akey = arm_map[arm_raw]
            st = row.get("status", "")
            if st != "ok":
                out[(model, budget, akey)] = {"status": st, "source": str(csv_path)}
                continue

            def _f(k: str) -> float | None:
                v = row.get(k, "")
                return float(v) if v not in ("", None) else None

            def _i(k: str) -> int | None:
                v = row.get(k, "")
                return int(float(v)) if v not in ("", None) else None

            quads = _i("quads") or 0
            target_q = budget // 2
            out[(model, budget, akey)] = {
                "status": "ok",
                "source": str(csv_path),
                "quads": quads,
                "tris": _i("tris") or 0,
                "quad_share": _f("quad_share"),
                "budget_err_rel": round((quads - target_q) / max(target_q, 1), 4),
                "sj_mean": _f("sj_mean"),
                "sj_neg_count": _i("sj_neg"),
                "sj_neg_share": round((_i("sj_neg") or 0) / max(quads, 1), 5),
                "irregular_interior": _i("irr_cnt"),
                "irregular_share": round((_f("irr_pct") or 0.0) / 100.0, 4),
                "mean_vis": _f("mean_vis"),
                "haus_vis": _f("haus_vis"),
                "sil_iou_min": _f("sil_iou_min"),
                "normal_dev_vis_deg": _f("normal_dev_deg"),
                "sym_med_norm": _f("sym_k1_med"),
                "pure_quad_loops": {
                    "total_pure_closed_loops": _i("pure_loops_total"),
                    "r0_hits_025": _i("pure_r0_hits025"),
                },
                "wall_s": _f("wall_s"),
            }
    return out


def _load_g2_baselines(csv_path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    """Load G2 local-reducer numbers at 5k from `out/bridge_v01/real_joins.csv`."""
    out: dict[tuple[str, int], dict[str, Any]] = {}
    if not csv_path.exists():
        return out
    with csv_path.open("r", newline="") as fh:
        for row in csv.DictReader(fh):
            rid = row.get("id", "")
            if not rid.startswith("rings_"):
                continue
            model = row["model"]
            quads = int(float(row["our_quads"]))
            out[(model, 5000)] = {
                "status": "ok",
                "source": str(csv_path),
                "quads": quads,
                "tris": int(float(row["our_tris"])),
                "quad_share": float(row["our_quad_share"]),
                "budget_err_rel": round((quads - 2500) / 2500.0, 4),
                "sj_mean": float(row["our_sj_mean"]),
                "irregular_interior": int(float(row["our_poles"])),
                "irregular_share": round(int(float(row["our_poles"])) / max(quads, 1), 4),
                "mean_vis": round(float(row["our_mean_vis"]), 5),
                "haus_vis": round(float(row["our_haus_vis"]), 5),
                "sil_iou_min": round(float(row["our_sil_iou_min"]), 4),
                "normal_dev_vis_deg": round(float(row["our_ndev_deg"]), 2),
                "wall_s": round(float(row["wall_s"]), 2),
            }
    return out


def _score_obj_full(
    fymesher_bin: Path,
    clean_raw_obj: Path,
    cand_obj: Path,
    *,
    center: np.ndarray,
    diag: float,
    sym: dict[str, Any],
    landmarks_dict: list[dict[str, Any]],
    local_rings_norm: dict[str, list[np.ndarray]],
    saddles_world: list[list[float]],
    budget_tris: int,
    samples: int = 100000,
) -> dict[str, Any]:
    V_w, faces = load_obj_poly(cand_obj)
    tm = measure_k3_topology_and_loops(
        V_w, faces,
        center=center, diag=diag, sym=sym,
        landmarks_dict=landmarks_dict,
        local_rings_norm=local_rings_norm,
        saddles_world=saddles_world,
    )
    bs = run_fymesher_bench_score(fymesher_bin, clean_raw_obj, cand_obj, samples=samples)["metrics"]
    target_q = budget_tris // 2
    return {
        "status": "ok",
        "out_obj": str(cand_obj),
        **tm,
        "budget_tris": budget_tris,
        "target_quads": target_q,
        "budget_err_rel": round((tm["quads"] - target_q) / max(target_q, 1), 4),
        "mean_vis": round(float(bs["mean_vis"]), 5) if bs.get("mean_vis") is not None else None,
        "haus_vis": round(float(bs["haus_vis"]), 5) if bs.get("haus_vis") is not None else None,
        "sil_iou_min": round(float(bs["sil_iou_min"]), 4) if bs.get("sil_iou_min") is not None else None,
        "normal_dev_vis_deg": round(float(bs["normal_dev_vis_deg"]), 2) if bs.get("normal_dev_vis_deg") is not None else None,
        "watertight": bool(bs.get("watertight", False)),
        "manifold": bool(bs.get("manifold", False)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run FYM-K3 full 7x3 + 2-neg benchmark and render 5k sheets.")
    ap.add_argument("--work-dir", type=Path, required=True)
    repo_root = Path(__file__).resolve().parents[3]
    ap.add_argument("--out-dir", type=Path, default=repo_root / "out/rings_v03")
    ap.add_argument("--fymesher-bin", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=100000)
    ap.add_argument("--skip-render", action="store_true")
    ap.add_argument("--skip-blender", action="store_true", help="Run Python K3/K1/bench-score only (save intermediate state)")
    ap.add_argument("--blender-only", action="store_true", help="Resume saved state to run Blender QF 5k + render sheets")
    ap.add_argument("--models", type=str, default="", help="Optional comma-separated subset of models to run/update in state")
    args = ap.parse_args()

    t_all0 = time.time()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tess_dir = args.work_dir / "tess"
    vis_dir = args.work_dir / "vis"
    meshes_dir = args.work_dir / "meshes"
    qf_dir = args.work_dir / "quadriflow"
    tiles_dir = args.work_dir / "tiles"
    for d in (tess_dir, vis_dir, meshes_dir, qf_dir, tiles_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Generate synthetic face (subdivisions=5 -> 20,480 tris, exact match with K1/K2)
    synth_obj = args.work_dir / "synth_face.obj"
    Vs, Fs, _ = build_synthetic_face(subdivisions=5)
    save_obj_tri(synth_obj, Vs, Fs)

    # Load existing matching baselines from K2 and G2 CSVs
    k2_base = _load_k2_baselines(repo_root / "out/rings_v02/benchmark_k2.csv")
    g2_base = _load_g2_baselines(repo_root / "out/bridge_v01/real_joins.csv")

    results: dict[str, Any] = {
        "budgets": list(BUDGETS),
        "models": {},
        "sheets": [],
        "exact_mirror_ablation_5k": {},
    }
    qf_jobs: list[dict[str, Any]] = []
    model_cache: dict[str, dict[str, Any]] = {}

    state_path = args.work_dir / "k3_bench_state.json"

    if args.blender_only:
        assert state_path.exists(), f"Missing saved state: {state_path}"
        saved = json.loads(state_path.read_text())
        results = saved["results"]
        qf_jobs = saved["qf_jobs"]
        meta_cache = saved["meta_cache"]
        for name, mc_s in meta_cache.items():
            md0 = load_clean_mesh(tess_dir / f"{name}_T0_base.obj", keep_largest_component=True)
            fields = compute_all_scalar_fields(md0, args.fymesher_bin, vis_dir, f"{name}_T0")
            sym = mc_s["sym"]
            fused = extract_landmarks_per_field(md0, fields, sym)["fused"]
            local = build_local_rings_and_spokes(md0, fields["L_psd"], fused)
            model_cache[name] = {
                "md0": md0,
                "clean_raw": Path(mc_s["clean_raw"]),
                "sym": sym,
                "lms_dict": mc_s["lms_dict"],
                "local_rings": local["local_rings"],
                "saddles_k1_w": mc_s["saddles_k1_w"],
                "saddles_k3_w": mc_s["saddles_k3_w"],
            }
    else:
      # 1. Process requested models (resuming/merging into existing state if present)
      meta_cache: dict[str, Any] = {}
      if state_path.exists() and args.models:
          prev_s = json.loads(state_path.read_text())
          results = prev_s["results"]
          qf_jobs = prev_s["qf_jobs"]
          meta_cache = prev_s["meta_cache"]
      selected = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else list(PUBLIC_MODELS.keys())
      for name in selected:
        meta = PUBLIC_MODELS[name]
        print(f"\n==================== {name} ({meta['role']}) ====================", flush=True)
        in_path = synth_obj if name == "synth_face" else meta["path"]
        tpaths = make_working_tessellations(args.fymesher_bin, in_path, tess_dir, name)
        clean_raw = tess_dir / f"{name}_clean_raw.obj"
        md0 = load_clean_mesh(tpaths["T0_base"], keep_largest_component=True)

        fields = compute_all_scalar_fields(md0, args.fymesher_bin, vis_dir, f"{name}_T0")
        sym = detect_bilateral_symmetry(md0)
        gm = compute_organic_gate_metrics(md0)
        fused = extract_landmarks_per_field(md0, fields, sym)["fused"]
        accepted, decline_reasons = evaluate_decline_gate(gm, sym, fused)

        row: dict[str, Any] = {
            "model": name,
            "role": meta["role"],
            "expect_accept": bool(meta["expect_accept"]),
            "accepted": bool(accepted),
            "decline_reasons": decline_reasons,
            "gate_metrics": gm,
            "symmetry": sym,
            "n_landmarks_k1": len(fused),
            "budgets": {},
        }

        if not accepted:
            print(f"  DECLINED cleanly: {decline_reasons}", flush=True)
            results["models"][name] = row
            continue

        # Local rings (for K2-faithful pure loop detection) & K1 global layout (for K1 5k mesh + saddles)
        local = build_local_rings_and_spokes(md0, fields["L_psd"], fused)
        glob_k1 = build_global_harmonic_layout(md0, fields["L_psd"], fused)
        lms_dict = [l.to_public_dict() for l in fused]

        # Build K3 layout graph ONCE per model, then quantise + mesh at all 3 budgets!
        t_lg0 = time.time()
        lg = build_layout_graph(md0, fields["L_psd"], fused, sym, symmetry_mode="auto")
        lg_wall = time.time() - t_lg0

        # P5 predictions:
        #   p5_raw: 4*(2*g + b + 2*K - 2) for K1's K landmarks (b=1 if open else 0, g=0 in genus-0 layout)
        #   p5_occiput: p5_raw + (8 if closed else 0) (P5 with explicit antipodal closure cap)
        #   p5_active_base: exact 0-reducer pole count for K3's active symmetric/full layout
        b_open = 1 if lg.is_open_sink else 0
        g_in = int(gm.get("genus_est", 0))
        K_k1 = len(fused)
        p5_raw_k1 = 4 * (b_open + 2 * K_k1 - 2)
        p5_occ_k1 = p5_raw_k1 + (0 if lg.is_open_sink else 8)
        p5_raw_act = 4 * (b_open + 2 * lg.n_active_landmarks_full - 2)
        p5_occ_act = p5_raw_act + (0 if lg.is_open_sink else 8)

        row["layout_info"] = {
            "symmetry_mode": lg.mode,
            "is_half": lg.is_half,
            "is_open_sink": lg.is_open_sink,
            "pt2surf_med": round(lg.pt2surf_med, 5),
            "pt2surf_p95": round(lg.pt2surf_p95, 5),
            "n_active_landmarks_full": lg.n_active_landmarks_full,
            "n_branches": len(lg.branches),
            "n_saddles": len(lg.saddles),
            "n_caps": len(lg.caps),
            "layout_wall_s": round(lg_wall, 3),
        }
        row["p5_predictions"] = {
            "g_input": g_in,
            "b_open": b_open,
            "K_k1": K_k1,
            "K_active": lg.n_active_landmarks_full,
            "p5_raw_k1": p5_raw_k1,
            "p5_occiput_k1": p5_occ_k1,
            "p5_raw_active": p5_raw_act,
            "p5_occiput_active": p5_occ_act,
            "p5_raw": p5_raw_k1,
            "p5_occiput": p5_occ_k1,
            "p5_active_base": p5_occ_act,
        }

        saddles_k3_w = [(np.asarray(sd.saddle_pos_norm) * md0.diag + md0.center).tolist() for sd in lg.saddles.values()]
        saddles_k1_w = [sd["pos_world"] for sd in glob_k1["saddles"]]

        model_cache[name] = {
            "md0": md0,
            "clean_raw": clean_raw,
            "sym": sym,
            "lms_dict": lms_dict,
            "local_rings": local["local_rings"],
            "saddles_k1_w": saddles_k1_w,
            "saddles_k3_w": saddles_k3_w,
            "lg": lg,
        }
        meta_cache[name] = {
            "clean_raw": str(clean_raw),
            "sym": sym,
            "lms_dict": lms_dict,
            "saddles_k1_w": saddles_k1_w,
            "saddles_k3_w": saddles_k3_w,
        }

        # Queue Blender QuadriFlow at 5k (deduplicated for resumable runs)
        qf_5k_obj = qf_dir / f"{name}_qf_5000.obj"
        qf_jobs = [j for j in qf_jobs if j["model"] != name]
        qf_jobs.append({
            "model": name,
            "input_obj": str(tpaths["T0_base"]),
            "out_obj": str(qf_5k_obj),
            "target_quads": 2500,
        })

        for budget in BUDGETS:
            b_arms: dict[str, Any] = {}

            # 1a. K3 quantised mesher
            t_k3 = time.time()
            k3_res = emit_quantised_ring_mesh(
                md0, fields["L_psd"], fused, sym,
                budget_tris=budget, symmetry_mode="auto", precomputed_layout=lg,
            )
            k3_wall = round(lg_wall + (time.time() - t_k3), 3)
            k3_obj = meshes_dir / f"{name}_k3_{budget}.obj"
            save_obj_poly(k3_obj, k3_res["V_world"], k3_res["quads"])

            k3_sc = _score_obj_full(
                args.fymesher_bin, clean_raw, k3_obj,
                center=md0.center, diag=md0.diag, sym=sym,
                landmarks_dict=lms_dict, local_rings_norm=local["local_rings"],
                saddles_world=saddles_k3_w, budget_tris=budget, samples=args.samples,
            )
            sol = k3_res["quantisation"]
            k3_sc["wall_s"] = k3_wall
            k3_sc["symmetry_mode"] = lg.mode
            k3_sc["target_h"] = round(sol.target_h, 5)
            k3_sc["milp_rel_arc_err"] = sol.mean_rel_arc_err
            k3_sc["reducers_used"] = sol.total_reducer_units
            k3_sc["reducer_poles_full"] = sol.total_reducer_poles_full
            k3_sc["reducer_locations"] = sol.reducer_locations
            k3_sc["p5_active_base"] = sol.p5_base_poles_full
            b_arms["k3"] = k3_sc

            # 1b. K1 baseline: run directly at 5k (exact OBJ for sheets + CV/SJ_min/poles); reuse K2 CSV at 20k/1.5k
            if budget == 5000:
                t_k1 = time.time()
                k1_res = emit_ring_landmark_quad_mesh(md0, fused, glob_k1, budget_tris=5000)
                k1_wall = round(time.time() - t_k1, 3)
                k1_obj = meshes_dir / f"{name}_k1_5000.obj"
                save_obj_poly(k1_obj, k1_res["V_world"], k1_res["quads"])
                k1_sc = _score_obj_full(
                    args.fymesher_bin, clean_raw, k1_obj,
                    center=md0.center, diag=md0.diag, sym=sym,
                    landmarks_dict=lms_dict, local_rings_norm=local["local_rings"],
                    saddles_world=saddles_k1_w, budget_tris=5000, samples=args.samples,
                )
                k1_sc["wall_s"] = k1_wall
                b_arms["k1"] = k1_sc
            else:
                k1_prev = k2_base.get((name, budget, "k1"))
                if k1_prev:
                    k1_prev = dict(k1_prev)
                    k1_prev.setdefault("pure_quad_loops", {})["r0_count"] = len(fused)
                    b_arms["k1"] = k1_prev
                else:
                    t_k1 = time.time()
                    k1_res = emit_ring_landmark_quad_mesh(md0, fused, glob_k1, budget_tris=budget)
                    k1_wall = round(time.time() - t_k1, 3)
                    k1_obj = meshes_dir / f"{name}_k1_{budget}.obj"
                    save_obj_poly(k1_obj, k1_res["V_world"], k1_res["quads"])
                    k1_sc = _score_obj_full(
                        args.fymesher_bin, clean_raw, k1_obj,
                        center=md0.center, diag=md0.diag, sym=sym,
                        landmarks_dict=lms_dict, local_rings_norm=local["local_rings"],
                        saddles_world=saddles_k1_w, budget_tris=budget, samples=args.samples,
                    )
                    k1_sc["wall_s"] = k1_wall
                    b_arms["k1"] = k1_sc

            # 1c. G2 local-reducer baseline (from bridge_v01/real_joins.csv where measured)
            if (name, budget) in g2_base:
                b_arms["g2_local"] = dict(g2_base[(name, budget)])

            # 1d. QuadriFlow & fymesher_qd baselines from K2 CSV (5k QF will be augmented with exact OBJ metrics below)
            for b_arm in ("quadriflow", "fymesher_qd"):
                prev = k2_base.get((name, budget, b_arm))
                if prev:
                    p_cp = dict(prev)
                    if p_cp.get("status") == "ok":
                        p_cp.setdefault("pure_quad_loops", {})["r0_count"] = len(fused)
                    b_arms[b_arm] = p_cp

            row["budgets"][str(budget)] = b_arms
            pl = k3_sc["pure_quad_loops"]
            print(
                f"  B={budget:5d} | K3: Q={k3_sc['quads']:5d}({k3_sc['budget_err_rel']:+.1%}) "
                f"SJ={k3_sc['sj_mean']:.3f}(min={k3_sc['sj_min']:.2f},neg={k3_sc['sj_neg_count']:2d}) "
                f"irr={k3_sc['irregular_interior']:3d}(red={sol.total_reducer_units}) "
                f"pure={pl['r0_hits_025']:2d}/{pl['r0_count']:2d} cv={k3_sc['edge_len_cv']:.3f} "
                f"sym={k3_sc['sym_med_norm']:.5f} mvis={k3_sc['mean_vis']:.5f} haus={k3_sc['haus_vis']:.4f} "
                f"IoU={k3_sc['sil_iou_min']:.3f} ({k3_wall:.1f}s)",
                flush=True,
            )

        # Quick exact_mirror ablation at 5k for topo_mirror models so we document exact trade-off!
        if lg.mode == "topo_mirror":
            lg_ex = build_layout_graph(md0, fields["L_psd"], fused, sym, symmetry_mode="exact_mirror")
            ex_res = emit_quantised_ring_mesh(
                md0, fields["L_psd"], fused, sym, budget_tris=5000, precomputed_layout=lg_ex,
            )
            ex_obj = meshes_dir / f"{name}_k3_exact_5000.obj"
            save_obj_poly(ex_obj, ex_res["V_world"], ex_res["quads"])
            ex_sc = _score_obj_full(
                args.fymesher_bin, clean_raw, ex_obj,
                center=md0.center, diag=md0.diag, sym=sym,
                landmarks_dict=lms_dict, local_rings_norm=local["local_rings"],
                saddles_world=saddles_k3_w, budget_tris=5000, samples=args.samples,
            )
            results["exact_mirror_ablation_5k"][name] = {
                "quads": ex_sc["quads"],
                "sj_mean": ex_sc["sj_mean"],
                "sym_med_norm": ex_sc["sym_med_norm"],
                "mean_vis": ex_sc["mean_vis"],
                "haus_vis": ex_sc["haus_vis"],
                "sil_iou_min": ex_sc["sil_iou_min"],
                "topo_mean_vis": row["budgets"]["5000"]["k3"]["mean_vis"],
            }
            print(
                f"  [ablation exact_mirror 5k] sym={ex_sc['sym_med_norm']:.6f} mvis={ex_sc['mean_vis']:.5f} "
                f"(vs topo_mirror {row['budgets']['5000']['k3']['mean_vis']:.5f})",
                flush=True,
            )

        results["models"][name] = row
        # Persist checkpoint after every model so long runs are 100% resumable
        state_path.write_text(json.dumps({"results": results, "qf_jobs": qf_jobs, "meta_cache": meta_cache}, indent=2))

      state_path.write_text(json.dumps({"results": results, "qf_jobs": qf_jobs, "meta_cache": meta_cache}, indent=2))
      if args.skip_blender:
          print(f"\nSaved Python phase state -> {state_path} ({time.time() - t_all0:.1f}s)", flush=True)
          return

    # 2. Run Blender QuadriFlow at 5k in ONE Blender lease (for 5k sheet OBJs + exact CV/SJ_min/poles)
    qf_spec_path = args.work_dir / "qf_5k_jobs.json"
    qf_rep_path = args.work_dir / "qf_5k_report.json"
    qf_spec_path.write_text(json.dumps({"jobs": qf_jobs, "report_json": str(qf_rep_path)}, indent=2))
    qf_script = RINGS_DIR / "blender_baselines.py"
    cmd_qf = [
        "orch-res", "run", "blender", "--",
        "timeout", "-s", "KILL", "900",
        "blender", "-b", "--factory-startup", "--python-exit-code", "1",
        "-P", str(qf_script), "--", "--quadriflow-jobs", str(qf_spec_path),
    ]
    print("\n>>> Running Blender QuadriFlow 5k batch in one blender lease...", flush=True)
    p_qf = subprocess.run(cmd_qf, capture_output=True, text=True, check=False)
    print(f"QuadriFlow 5k batch exit={p_qf.returncode}", flush=True)
    if p_qf.returncode != 0:
        print(p_qf.stderr[-600:], flush=True)

    if qf_rep_path.exists():
        qf_rep = json.loads(qf_rep_path.read_text())
        for entry in qf_rep.get("results", []):
            name = entry["model"]
            mc = model_cache[name]
            if entry["status"] == "ok" and Path(entry["out_obj"]).exists():
                qf_sc = _score_obj_full(
                    args.fymesher_bin, mc["clean_raw"], Path(entry["out_obj"]),
                    center=mc["md0"].center, diag=mc["md0"].diag, sym=mc["sym"],
                    landmarks_dict=mc["lms_dict"], local_rings_norm=mc["local_rings"],
                    saddles_world=mc["saddles_k1_w"], budget_tris=5000, samples=args.samples,
                )
                qf_sc["wall_s"] = entry["wall_s"]
                results["models"][name]["budgets"]["5000"]["quadriflow"] = qf_sc
                print(
                    f"  QF 5k {name:13s}: Q={qf_sc['quads']} SJ={qf_sc['sj_mean']:.3f} cv={qf_sc['edge_len_cv']:.3f} "
                    f"irr={qf_sc['irregular_interior']} pure={qf_sc['pure_quad_loops']['r0_hits_025']}/{qf_sc['pure_quad_loops']['r0_count']} "
                    f"mvis={qf_sc['mean_vis']:.5f}",
                    flush=True,
                )
            else:
                results["models"][name]["budgets"]["5000"]["quadriflow"] = entry

    # 3. Render all 5k comparison tiles (K1 | K3 | QuadriFlow x Full + Face Close-up) in ONE Blender lease!
    if not args.skip_render:
        render_jobs: list[dict[str, Any]] = []
        for name, mc in model_cache.items():
            meta = PUBLIC_MODELS[name]
            md0 = mc["md0"]
            cu_cfg = FACE_CLOSEUPS[name]
            arms_5k = results["models"][name]["budgets"]["5000"]
            for akey in ("k1", "k3", "quadriflow"):
                ar = arms_5k.get(akey, {})
                if ar.get("status") != "ok" or not ar.get("out_obj") or not Path(ar["out_obj"]).exists():
                    continue
                for is_cu, tag in ((False, "full"), (True, "closeup")):
                    render_jobs.append({
                        "model": name,
                        "arm": akey,
                        "closeup": is_cu,
                        "closeup_cfg": cu_cfg,
                        "mesh_obj": ar["out_obj"],
                        "norm_center": md0.center.tolist(),
                        "norm_diag": md0.diag,
                        "view_front": meta["view_front"],
                        "view_up": meta["view_up"],
                        "out_png": str(tiles_dir / f"{name}_{akey}_{tag}.png"),
                    })

        ren_spec = args.work_dir / "render_k3_jobs.json"
        ren_rep = args.work_dir / "render_k3_report.json"
        ren_spec.write_text(json.dumps({"resolution": 460, "jobs": render_jobs, "report_json": str(ren_rep)}, indent=2))
        ren_script = RINGS_DIR / "render_k3_sheets.py"
        cmd_ren = [
            "orch-res", "run", "blender", "--",
            "timeout", "-s", "KILL", "900",
            "blender", "-b", "--factory-startup", "--python-exit-code", "1",
            "-P", str(ren_script), "--", "--render-jobs", str(ren_spec),
        ]
        print(f"\n>>> Rendering {len(render_jobs)} Blender 3D tiles in one blender lease...", flush=True)
        p_ren = subprocess.run(cmd_ren, capture_output=True, text=True, check=False)
        print(f"Blender render batch exit={p_ren.returncode}", flush=True)
        if p_ren.returncode != 0:
            print(p_ren.stderr[-600:], flush=True)

        for name in model_cache:
            row = results["models"][name]
            tile_map = {}
            for akey in ("k1", "k3", "quadriflow"):
                for tag in ("full", "closeup"):
                    tile_map[f"{akey}_{tag}"] = str(tiles_dir / f"{name}_{akey}_{tag}.png")
            out_jpg = args.out_dir / f"{name}_sheet.jpg"
            info = compose_k3_sheet(
                name, row["role"], row["budgets"]["5000"], tile_map, out_jpg, row["p5_predictions"],
            )
            results["sheets"].append({"model": name, **info})
            print(f"  sheet {out_jpg.name}: {info['bytes']/1024:.1f} KB (q={info['quality']})", flush=True)

    # 4. Write JSON + flat CSV summary
    results["total_wall_s"] = round(time.time() - t_all0, 2)
    out_json = args.out_dir / "benchmark_k3.json"
    out_json.write_text(json.dumps(results, indent=2))

    csv_path = args.out_dir / "benchmark_k3.csv"
    with csv_path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([
            "model", "role", "accepted", "budget", "arm", "status", "sym_mode",
            "quads", "tris", "quad_share", "budget_err_pct",
            "sj_mean", "sj_min", "sj_neg", "sj_neg_pct",
            "irr_cnt", "irr_pct", "v3", "v5", "v6plus",
            "pole_core", "pole_rim", "pole_sad", "pole_else",
            "p5_raw", "p5_occ", "reducers",
            "pure_loops_hit", "pure_loops_tot",
            "edge_cv", "sym_med", "mean_vis", "haus_vis", "sil_iou_min", "ndev_deg", "wall_s",
        ])
        for name, row in results["models"].items():
            if not row["accepted"]:
                w.writerow([name, row["role"], False, "", "k3", "declined:" + ";".join(row["decline_reasons"])] + [""] * 30)
                continue
            p5 = row["p5_predictions"]
            for budget in BUDGETS:
                arms = row["budgets"].get(str(budget), {})
                for akey in ("k1", "g2_local", "k3", "quadriflow", "fymesher_qd"):
                    if akey not in arms:
                        continue
                    a = arms[akey]
                    if a.get("status") != "ok":
                        w.writerow([name, row["role"], True, budget, akey, a.get("status")] + [""] * 30)
                        continue
                    pp = a.get("pole_placement", {})
                    pl = a.get("pure_quad_loops", {})
                    w.writerow([
                        name, row["role"], True, budget, akey, "ok", a.get("symmetry_mode", ""),
                        a.get("quads", ""), a.get("tris", ""), a.get("quad_share", ""),
                        round(a["budget_err_rel"] * 100.0, 2) if a.get("budget_err_rel") is not None else "",
                        a.get("sj_mean", ""), a.get("sj_min", ""), a.get("sj_neg_count", ""),
                        round(a["sj_neg_share"] * 100.0, 3) if a.get("sj_neg_share") is not None else "",
                        a.get("irregular_interior", ""),
                        round(a["irregular_share"] * 100.0, 2) if a.get("irregular_share") is not None else "",
                        pp.get("val_3", ""), pp.get("val_5", ""), pp.get("val_6plus", ""),
                        pp.get("in_core", ""), pp.get("on_rim", ""), pp.get("at_saddle", ""), pp.get("elsewhere", ""),
                        p5["p5_raw"], p5["p5_occiput"], a.get("reducers_used", ""),
                        pl.get("r0_hits_025", ""), pl.get("r0_count", ""),
                        a.get("edge_len_cv", ""), a.get("sym_med_norm", ""),
                        a.get("mean_vis", ""), a.get("haus_vis", ""), a.get("sil_iou_min", ""),
                        a.get("normal_dev_vis_deg", ""), a.get("wall_s", ""),
                    ])

    (args.out_dir / "sheets_manifest.json").write_text(json.dumps(results["sheets"], indent=2))
    print(f"\nDONE in {results['total_wall_s']:.1f}s -> {out_json}, {csv_path}, {len(results['sheets'])} sheets", flush=True)


if __name__ == "__main__":
    main()
