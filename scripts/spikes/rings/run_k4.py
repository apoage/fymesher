"""FYM-K4 full benchmark & visual sheet driver: 7 positive models x 3 budgets (20k, 5k, 1.5k) + 2 negatives.

Compares cumulative FYM-K4 arms (`k4_s1`, `k4_s12`, `k4`, plus `k4_colour` on `spar3d_fox`) against:
  - K3 (`k3`, global MILP quantised + mirror, 1D isoline resampling)
  - Blender QuadriFlow (`quadriflow`)
  - fymesher field route (`fymesher_qd`)

Reuses matching stored baseline rows from `out/rings_v03/benchmark_k3.csv`,
runs K3 + QuadriFlow at 5k to capture exact OBJs for 2x3 sheets (`K3 | K4 | QuadriFlow`, full +
face close-up, poles marked) and `scripts/spikes/toposcore` (`FOLLOWS` / `USABLE`), and invokes
Blender strictly inside `orch-res run blender -- timeout -s KILL 900 blender -b --factory-startup ...`.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

RINGS_DIR = Path(__file__).resolve().parent
BRIDGE_DIR = RINGS_DIR.parent / "bridge"
SPIKES_DIR = RINGS_DIR.parent
for _p in (str(RINGS_DIR), str(BRIDGE_DIR), str(SPIKES_DIR)):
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
from genus_cut import _mesh_genus_stats, detect_and_cut_handles
from landmarks import (
    compute_organic_gate_metrics,
    detect_bilateral_symmetry,
    evaluate_decline_gate,
    extract_landmarks_per_field,
)
from layout_graph import build_layout_graph
from loop_metrics_k3 import measure_k3_topology_and_loops
from mesher_v2 import emit_quantised_ring_mesh
from mesher_v3 import emit_conformal_ring_mesh
from render_k4_sheets import FACE_CLOSEUPS, compose_k4_sheet
from rings_layout import build_local_rings_and_spokes
from scalar_fields import compute_all_scalar_fields
from sizing_field import compute_sizing_field
from synth_face import build_synthetic_face
from toposcore.input_analysis import InputAnalysis, analyze_input
from toposcore.score import score_mesh
from weld import load_obj_poly

BUDGETS = (20000, 5000, 1500)


def _fval(s: str) -> float | None:
    s = (s or "").strip()
    return float(s) if s else None


def _ival(s: str) -> int | None:
    s = (s or "").strip()
    return int(float(s)) if s else None


def _load_k3_baselines(csv_path: Path) -> dict[tuple[str, int, str], dict[str, Any]]:
    """Load stored `k3`, `quadriflow`, `fymesher_qd` metrics from FYM-K3 benchmark CSV."""
    out: dict[tuple[str, int, str], dict[str, Any]] = {}
    if not csv_path.exists():
        return out
    with csv_path.open("r", newline="") as fh:
        for r in csv.DictReader(fh):
            if r.get("accepted") != "True" or not r.get("budget"):
                continue
            arm = r["arm"]
            if arm not in ("k3", "quadriflow", "fymesher_qd"):
                continue
            key = (r["model"], int(r["budget"]), arm)
            status = r["status"]
            if status != "ok":
                out[key] = {"status": status, "source": "k3_csv"}
                continue
            quads = _ival(r["quads"]) or 0
            tris = _ival(r["tris"]) or 0
            sj_neg = _ival(r["sj_neg"]) or 0
            out[key] = {
                "status": "ok",
                "source": "k3_csv",
                "symmetry_mode": r.get("sym_mode") or "",
                "quads": quads,
                "tris": tris,
                "quad_share": _fval(r["quad_share"]) or 1.0,
                "budget_err_rel": (_fval(r["budget_err_pct"]) or 0.0) / 100.0,
                "sj_mean": _fval(r["sj_mean"]),
                "sj_min": _fval(r["sj_min"]),
                "sj_neg_count": sj_neg,
                "sj_neg_share": (_fval(r["sj_neg_pct"]) or 0.0) / 100.0,
                "irregular_interior": _ival(r["irr_cnt"]),
                "irregular_share": (_fval(r["irr_pct"]) or 0.0) / 100.0,
                "pole_placement": {
                    "val_3": _ival(r["v3"]),
                    "val_5": _ival(r["v5"]),
                    "val_6plus": _ival(r["v6plus"]),
                    "in_core": _ival(r["pole_core"]),
                    "on_rim": _ival(r["pole_rim"]),
                    "at_saddle": _ival(r["pole_sad"]),
                    "elsewhere": _ival(r["pole_else"]),
                },
                "reducers_used": _ival(r["reducers"]),
                "pure_quad_loops": {
                    "r0_hits_025": _ival(r["pure_loops_hit"]),
                    "r0_count": _ival(r["pure_loops_tot"]),
                },
                "edge_len_cv": _fval(r["edge_cv"]),
                "sym_med_norm": _fval(r["sym_med"]),
                "mean_vis": _fval(r["mean_vis"]),
                "haus_vis": _fval(r["haus_vis"]),
                "sil_iou_min": _fval(r["sil_iou_min"]),
                "normal_dev_vis_deg": _fval(r["ndev_deg"]),
                "wall_s": _fval(r["wall_s"]),
            }
    return out


def _compact_toposcore(ts: dict[str, Any]) -> dict[str, Any]:
    comps = ts.get("components", {})
    return {
        "version": ts.get("version"),
        "follows": ts.get("follows"),
        "usable": ts.get("usable"),
        "topo_score": ts.get("topo_score"),
        "c1_curv": comps.get("curv_align", {}).get("score"),
        "c2_feat": comps.get("feature_capture", {}).get("score"),
        "c3_lm_loops_biased": comps.get("landmark_loops", {}).get("score"),
        "c4_sweep": comps.get("sweep_loops", {}).get("score"),
        "c5_sym": comps.get("symmetry", {}).get("score"),
        "c6_poles": comps.get("poles", {}).get("score"),
        "c7_loops": comps.get("loop_structure", {}).get("score"),
        "c8_patches": comps.get("patch_layout", {}).get("score"),
        "c9_qual": comps.get("element_quality", {}).get("score"),
        "c10_dens": comps.get("density_fit", {}).get("score"),
    }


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
    topo_inp: InputAnalysis | None = None,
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
    rec: dict[str, Any] = {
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
    if topo_inp is not None:
        ts_raw = score_mesh(cand_obj, topo_inp, fymesher_bin=fymesher_bin)
        rec["toposcore"] = _compact_toposcore(ts_raw)
    return rec


def _evaluate_targets(results: dict[str, Any]) -> dict[str, Any]:
    """Bluntly evaluate all FYM-K4 brief targets at B=5k (zero threshold tuning)."""
    pos_models = [m for m, r in results["models"].items() if r.get("accepted")]
    sj_pass, cv_pass, mvis_pass, mvis_avail, loops_pass, sym_pass = [], [], [], [], [], []
    per_model: dict[str, Any] = {}

    for name in pos_models:
        arms = results["models"][name]["budgets"].get("5000", {})
        k4 = arms.get("k4", {})
        k3 = arms.get("k3", {})
        qf = arms.get("quadriflow", {})
        if k4.get("status") != "ok":
            per_model[name] = {"status": k4.get("status", "missing")}
            continue

        ok_sj = bool((k4.get("sj_mean") or 0.0) >= 0.90 and (k4.get("sj_neg_count") or 0) == 0)
        ok_cv = bool((k4.get("edge_len_cv") or 99.0) <= 0.30)
        k4_mv = k4.get("mean_vis")
        qf_mv = qf.get("mean_vis") if qf.get("status") == "ok" else None
        mv_ratio = round(k4_mv / qf_mv, 3) if (k4_mv is not None and qf_mv is not None and qf_mv > 0) else None
        ok_mv = (mv_ratio is not None and mv_ratio <= 1.30) if mv_ratio is not None else None

        k4_lp = (k4.get("pure_quad_loops") or {}).get("r0_hits_025")
        k3_lp = (k3.get("pure_quad_loops") or {}).get("r0_hits_025")
        ok_lp = bool(k4_lp is not None and k3_lp is not None and k4_lp >= k3_lp)

        k3_exact = (k3.get("sym_med_norm") is not None and float(k3["sym_med_norm"]) == 0.0)
        k4_exact = (k4.get("sym_med_norm") is not None and float(k4["sym_med_norm"]) == 0.0)
        ok_sym = (k4_exact if k3_exact else True)

        if ok_sj:
            sj_pass.append(name)
        if ok_cv:
            cv_pass.append(name)
        if mv_ratio is not None:
            mvis_avail.append(name)
            if ok_mv:
                mvis_pass.append(name)
        if ok_lp:
            loops_pass.append(name)
        if ok_sym:
            sym_pass.append(name)

        per_model[name] = {
            "sj_mean": k4.get("sj_mean"),
            "sj_neg": k4.get("sj_neg_count"),
            "pass_sj_and_neg0": ok_sj,
            "edge_cv": k4.get("edge_len_cv"),
            "pass_cv_le_030": ok_cv,
            "mean_vis": k4_mv,
            "qf_mean_vis": qf_mv,
            "mvis_vs_qf": mv_ratio,
            "pass_mvis_le_130x_qf": ok_mv,
            "pure_loops_k4": k4_lp,
            "pure_loops_k3": k3_lp,
            "pass_loops_ge_k3": ok_lp,
            "sym_med": k4.get("sym_med_norm"),
            "k3_was_exact_sym": k3_exact,
            "pass_exact_sym": ok_sym,
        }

    n_pos = len(pos_models)
    return {
        "n_positive": n_pos,
        "sj_ge_090_and_neg0": {
            "count": len(sj_pass), "of": n_pos, "target": ">= 5/7",
            "pass": len(sj_pass) >= 5, "models": sj_pass,
        },
        "edge_cv_le_030": {
            "count": len(cv_pass), "of": n_pos, "target": "<= 0.30",
            "pass": len(cv_pass) == n_pos, "models": cv_pass,
        },
        "mean_vis_le_130x_qf": {
            "count": len(mvis_pass), "of_qf_avail": len(mvis_avail), "of_all": n_pos,
            "target": ">= 5/7 (note: QF cancelled on spar3d_fox -> 6 QF available)",
            "pass": len(mvis_pass) >= 5, "models": mvis_pass,
        },
        "pure_loops_ge_k3": {
            "count": len(loops_pass), "of": n_pos, "target": ">= K3 on all",
            "pass": len(loops_pass) == n_pos, "models": loops_pass,
        },
        "exact_sym_where_k3_exact": {
            "count": len(sym_pass), "of": n_pos, "target": "exact (0.0) on synth_face & crane_spot",
            "pass": len(sym_pass) == n_pos,
        },
        "per_model_5k": per_model,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run FYM-K4 full 7x3 + 2-neg cumulative benchmark and 5k sheets.")
    ap.add_argument("--work-dir", type=Path, required=True)
    repo_root = Path(__file__).resolve().parents[3]
    ap.add_argument("--out-dir", type=Path, default=repo_root / "out/rings_v04")
    ap.add_argument("--fymesher-bin", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=100000)
    ap.add_argument("--skip-render", action="store_true")
    ap.add_argument("--skip-blender", action="store_true", help="Run Python K4/K3/bench-score/toposcore only (save checkpoint)")
    ap.add_argument("--blender-only", action="store_true", help="Resume saved checkpoint to run Blender QF 5k + render sheets")
    ap.add_argument("--models", type=str, default="", help="Optional comma-separated subset of models to run/update")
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

    synth_obj = args.work_dir / "synth_face.obj"
    if not synth_obj.exists():
        Vs, Fs, _ = build_synthetic_face(subdivisions=5)
        save_obj_tri(synth_obj, Vs, Fs)

    k3_base = _load_k3_baselines(repo_root / "out/rings_v03/benchmark_k3.csv")

    results: dict[str, Any] = {
        "budgets": list(BUDGETS),
        "models": {},
        "sheets": [],
        "colour_ablation_5k": {},
        "toposcore_note": (
            "toposcore v1.0 C3 (landmark_loops) shares K1's landmark detector and is therefore biased "
            "toward K3/K4 over QuadriFlow; inspect FOLLOWS components and USABLE separately."
        ),
    }
    qf_jobs: list[dict[str, Any]] = []
    model_cache: dict[str, dict[str, Any]] = {}
    meta_cache: dict[str, Any] = {}
    state_path = args.work_dir / "k4_bench_state.json"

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
            topo_inp = analyze_input(Path(mc_s["clean_raw"]), fymesher_bin=args.fymesher_bin, detect_landmarks=True)
            model_cache[name] = {
                "md0": md0,
                "clean_raw": Path(mc_s["clean_raw"]),
                "sym": sym,
                "lms_dict": mc_s["lms_dict"],
                "local_rings": local["local_rings"],
                "saddles_w": mc_s["saddles_w"],
                "topo_inp": topo_inp,
            }
    else:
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
                state_path.write_text(json.dumps({"results": results, "qf_jobs": qf_jobs, "meta_cache": meta_cache}, indent=2))
                continue

            local = build_local_rings_and_spokes(md0, fields["L_psd"], fused)
            lms_dict = [l.to_public_dict() for l in fused]

            # Build K3 layout, sizing field, genus cut, and toposcore InputAnalysis ONCE per model!
            t_prep0 = time.time()
            lg = build_layout_graph(md0, fields["L_psd"], fused, sym, symmetry_mode="auto")
            lg_wall = time.time() - t_prep0

            t_sz0 = time.time()
            sz = compute_sizing_field(md0, fields)
            sz_wall = time.time() - t_sz0

            g_st = _mesh_genus_stats(md0.F)
            is_closed_m = (int(g_st.get("n_bnd", 0)) == 0 and int(g_st.get("n_nm", 0)) == 0)
            g_in = max(0, int(g_st["genus"])) if is_closed_m else 0
            gcut = None
            gcut_wall = 0.0
            if g_in > 0:
                t_gc0 = time.time()
                gcut = detect_and_cut_handles(md0)
                gcut_wall = time.time() - t_gc0
                print(
                    f"  [genus={g_in}] handle cut: status={gcut.get('status')} "
                    f"cut_lens={gcut.get('cut_lengths')} ({gcut_wall:.2f}s)",
                    flush=True,
                )

            topo_inp = analyze_input(clean_raw, fymesher_bin=args.fymesher_bin, detect_landmarks=True)

            b_open = 1 if lg.is_open_sink else 0
            K_k1 = len(fused)
            p5_raw_k1 = 4 * (2 * g_in + b_open + 2 * K_k1 - 2)
            p5_occ_k1 = p5_raw_k1 + (0 if lg.is_open_sink else 8)
            p5_raw_act = 4 * (2 * g_in + b_open + 2 * lg.n_active_landmarks_full - 2)
            p5_occ_act = p5_raw_act + (0 if lg.is_open_sink else 8)

            row["layout_info"] = {
                "symmetry_mode": lg.mode,
                "is_half": lg.is_half,
                "is_open_sink": lg.is_open_sink,
                "input_genus": g_in,
                "genus_cut_status": gcut.get("status") if gcut else "genus_zero",
                "genus_cut_lengths": gcut.get("cut_lengths", []) if gcut else [],
                "n_active_landmarks_full": lg.n_active_landmarks_full,
                "layout_wall_s": round(lg_wall, 3),
                "sizing_wall_s": round(sz_wall, 3),
                "genus_cut_wall_s": round(gcut_wall, 3),
                "sizing_stats": {k: v for k, v in sz.items() if k not in ("sizing_vertex", "eval_fn")},
            }
            row["p5_predictions"] = {
                "g_input": g_in,
                "b_open": b_open,
                "K_k1": K_k1,
                "K_active": lg.n_active_landmarks_full,
                "p5_raw": p5_raw_k1,
                "p5_occiput": p5_occ_k1,
                "p5_active_base": p5_occ_act,
            }

            saddles_w = [(np.asarray(sd.saddle_pos_norm) * md0.diag + md0.center).tolist() for sd in lg.saddles.values()]
            model_cache[name] = {
                "md0": md0,
                "clean_raw": clean_raw,
                "sym": sym,
                "lms_dict": lms_dict,
                "local_rings": local["local_rings"],
                "saddles_w": saddles_w,
                "topo_inp": topo_inp,
            }
            meta_cache[name] = {
                "clean_raw": str(clean_raw),
                "sym": sym,
                "lms_dict": lms_dict,
                "saddles_w": saddles_w,
            }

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

                # Reuse stored QuadriFlow, fymesher_qd, and (at 20k/1.5k) K3 from K3 CSV
                for base_arm in ("k3", "quadriflow", "fymesher_qd"):
                    prev = k3_base.get((name, budget, base_arm))
                    if prev:
                        b_arms[base_arm] = dict(prev)

                # At 5k: run K3 once to save exact OBJ for sheets & compute toposcore!
                if budget == 5000:
                    t_k3 = time.time()
                    k3_res = emit_quantised_ring_mesh(
                        md0, fields["L_psd"], fused, sym,
                        budget_tris=5000, symmetry_mode="auto", precomputed_layout=lg,
                    )
                    k3_wall = round(lg_wall + (time.time() - t_k3), 3)
                    k3_obj = meshes_dir / f"{name}_k3_5000.obj"
                    save_obj_poly(k3_obj, k3_res["V_world"], k3_res["quads"])
                    k3_sc = _score_obj_full(
                        args.fymesher_bin, clean_raw, k3_obj,
                        center=md0.center, diag=md0.diag, sym=sym,
                        landmarks_dict=lms_dict, local_rings_norm=local["local_rings"],
                        saddles_world=saddles_w, budget_tris=5000, samples=args.samples,
                        topo_inp=topo_inp,
                    )
                    k3_sc["wall_s"] = k3_wall
                    k3_sc["symmetry_mode"] = lg.mode
                    k3_sc["reducers_used"] = k3_res["quantisation"].total_reducer_units
                    b_arms["k3"] = k3_sc

                # Cumulative K4 arms:
                #   At 5k: k4_s1 (Step 1), k4_s12 (Steps 1+2), k4 (Steps 1+2+3+4)
                #   At 20k & 1.5k: k4_s12 (without sizing) + k4 (full Steps 1+2+3+4)
                arm_specs = (
                    [
                        ("k4_s1",  True, False, False, True),
                        ("k4_s12", True, True,  False, True),
                        ("k4",     True, True,  True,  True),
                    ]
                    if budget == 5000
                    else [
                        ("k4_s12", True, True, False, True),
                        ("k4",     True, True, True,  True),
                    ]
                )

                for akey, uc, ur, us, hg in arm_specs:
                    t_a = time.time()
                    k4_res = emit_conformal_ring_mesh(
                        md0, fields, fused, sym,
                        budget_tris=budget, symmetry_mode="auto",
                        use_conformal=uc, use_global_relax=ur, use_sizing=us, handle_genus=hg,
                        precomputed_layout=lg,
                        precomputed_sizing=(sz if us else None),
                        precomputed_genus_cut=(gcut if hg else None),
                    )
                    extra_w = (gcut_wall if (hg and g_in > 0) else lg_wall) + (sz_wall if us else 0.0)
                    a_wall = round(extra_w + (time.time() - t_a), 3)

                    if k4_res["status"] != "ok":
                        dec_rec: dict[str, Any] = {
                            "status": k4_res["status"],
                            "reason": k4_res.get("reason", ""),
                            "genus_info": k4_res.get("genus_info", {}),
                            "patch_stats": k4_res.get("patch_stats", {}),
                            "wall_s": a_wall,
                        }
                        # Save & score diagnostic genus-cut mesh when topology succeeded but micro-handle quality failed
                        if k4_res.get("diag_V_world") is not None and k4_res.get("diag_quads") is not None:
                            d_obj = meshes_dir / f"{name}_{akey}_{budget}_genus_diag.obj"
                            save_obj_poly(d_obj, k4_res["diag_V_world"], k4_res["diag_quads"])
                            d_sc = _score_obj_full(
                                args.fymesher_bin, clean_raw, d_obj,
                                center=md0.center, diag=md0.diag, sym=sym,
                                landmarks_dict=lms_dict, local_rings_norm=local["local_rings"],
                                saddles_world=saddles_w, budget_tris=budget, samples=args.samples,
                                topo_inp=(topo_inp if budget == 5000 else None),
                            )
                            dec_rec["diag_obj"] = str(d_obj)
                            dec_rec["diag_metrics"] = d_sc
                        b_arms[akey] = dec_rec
                        print(f"  B={budget:5d} | {akey:7s}: STATUS={k4_res['status']} ({k4_res.get('reason')})", flush=True)
                        continue

                    a_obj = meshes_dir / f"{name}_{akey}_{budget}.obj"
                    save_obj_poly(a_obj, k4_res["V_world"], k4_res["quads"])
                    a_sc = _score_obj_full(
                        args.fymesher_bin, clean_raw, a_obj,
                        center=md0.center, diag=md0.diag, sym=sym,
                        landmarks_dict=lms_dict, local_rings_norm=local["local_rings"],
                        saddles_world=saddles_w, budget_tris=budget, samples=args.samples,
                        topo_inp=(topo_inp if budget == 5000 else None),
                    )
                    sol = k4_res["quantisation"]
                    a_sc["wall_s"] = a_wall
                    a_sc["symmetry_mode"] = k4_res["symmetry_mode"]
                    a_sc["reducers_used"] = sol.total_reducer_units
                    a_sc["patch_stats"] = k4_res["patch_stats"]
                    a_sc["genus_info"] = k4_res["genus_info"]
                    a_sc["sizing_stats"] = k4_res.get("sizing_stats")
                    b_arms[akey] = a_sc

                    pl = a_sc["pure_quad_loops"]
                    ts = a_sc.get("toposcore", {})
                    ts_s = f" TS=({ts['follows']:.3f}/{ts['usable']:.3f})" if ts.get("follows") is not None else ""
                    print(
                        f"  B={budget:5d} | {akey:7s}: Q={a_sc['quads']:5d}({a_sc['budget_err_rel']:+.1%}) "
                        f"SJ={a_sc['sj_mean']:.3f}(min={a_sc['sj_min']:+.2f},neg={a_sc['sj_neg_count']:2d}) "
                        f"irr={a_sc['irregular_interior']:3d} pure={pl['r0_hits_025']:2d}/{pl['r0_count']:2d} "
                        f"cv={a_sc['edge_len_cv']:.3f} sym={a_sc['sym_med_norm']:.5f} "
                        f"mvis={a_sc['mean_vis']:.5f} haus={a_sc['haus_vis']:.4f} IoU={a_sc['sil_iou_min']:.3f} "
                        f"2d={k4_res['patch_stats']['conformal_share']:.2f}{ts_s} ({a_wall:.1f}s)",
                        flush=True,
                    )

                row["budgets"][str(budget)] = b_arms

            # Step 5 opt-in colour landmarks ablation on spar3d_fox at 5k!
            if name == "spar3d_fox":
                t_c = time.time()
                col_res = emit_conformal_ring_mesh(
                    md0, fields, fused, sym,
                    budget_tris=5000, symmetry_mode="auto",
                    use_conformal=True, use_global_relax=True, use_sizing=True, handle_genus=True,
                    use_colour_landmarks=True, raw_mesh_path=meta["path"],
                    precomputed_sizing=sz,
                )
                c_wall = round(sz_wall + (time.time() - t_c), 3)
                if col_res["status"] == "ok":
                    col_obj = meshes_dir / f"{name}_k4_colour_5000.obj"
                    save_obj_poly(col_obj, col_res["V_world"], col_res["quads"])
                    col_sc = _score_obj_full(
                        args.fymesher_bin, clean_raw, col_obj,
                        center=md0.center, diag=md0.diag, sym=sym,
                        landmarks_dict=lms_dict, local_rings_norm=local["local_rings"],
                        saddles_world=saddles_w, budget_tris=5000, samples=args.samples,
                        topo_inp=topo_inp,
                    )
                    col_sc["wall_s"] = c_wall
                    col_sc["colour_stats"] = col_res.get("colour_stats", {})
                    col_sc["patch_stats"] = col_res.get("patch_stats", {})
                    col_sc["symmetry_mode"] = col_res["symmetry_mode"]
                    col_sc["reducers_used"] = col_res["quantisation"].total_reducer_units
                    row["budgets"]["5000"]["k4_colour"] = col_sc
                    results["colour_ablation_5k"][name] = {
                        "k4_geom_only": {
                            "quads": row["budgets"]["5000"]["k4"]["quads"],
                            "sj_mean": row["budgets"]["5000"]["k4"]["sj_mean"],
                            "sj_neg": row["budgets"]["5000"]["k4"]["sj_neg_count"],
                            "edge_cv": row["budgets"]["5000"]["k4"]["edge_len_cv"],
                            "pure_loops_hit": row["budgets"]["5000"]["k4"]["pure_quad_loops"]["r0_hits_025"],
                            "mean_vis": row["budgets"]["5000"]["k4"]["mean_vis"],
                            "haus_vis": row["budgets"]["5000"]["k4"]["haus_vis"],
                            "sil_iou_min": row["budgets"]["5000"]["k4"]["sil_iou_min"],
                            "toposcore": row["budgets"]["5000"]["k4"].get("toposcore"),
                        },
                        "k4_with_colour": {
                            "quads": col_sc["quads"],
                            "sj_mean": col_sc["sj_mean"],
                            "sj_neg": col_sc["sj_neg_count"],
                            "edge_cv": col_sc["edge_len_cv"],
                            "pure_loops_hit": col_sc["pure_quad_loops"]["r0_hits_025"],
                            "mean_vis": col_sc["mean_vis"],
                            "haus_vis": col_sc["haus_vis"],
                            "sil_iou_min": col_sc["sil_iou_min"],
                            "toposcore": col_sc.get("toposcore"),
                            "colour_stats": col_sc["colour_stats"],
                        },
                    }
                    print(
                        f"  [colour ablation 5k] added={col_sc['colour_stats'].get('n_added_consensus',0)} "
                        f"({col_sc['colour_stats'].get('added_ids')}) SJ={col_sc['sj_mean']:.3f}(neg={col_sc['sj_neg_count']}) "
                        f"cv={col_sc['edge_len_cv']:.3f} mvis={col_sc['mean_vis']:.5f} "
                        f"pure={col_sc['pure_quad_loops']['r0_hits_025']}/{col_sc['pure_quad_loops']['r0_count']} ({c_wall:.1f}s)",
                        flush=True,
                    )

            results["models"][name] = row
            state_path.write_text(json.dumps({"results": results, "qf_jobs": qf_jobs, "meta_cache": meta_cache}, indent=2))

        state_path.write_text(json.dumps({"results": results, "qf_jobs": qf_jobs, "meta_cache": meta_cache}, indent=2))
        if args.skip_blender:
            print(f"\nSaved Python phase checkpoint -> {state_path} ({time.time() - t_all0:.1f}s)", flush=True)
            return

    # 2. Run Blender QuadriFlow at 5k in ONE Blender lease (for 5k sheet OBJs + exact toposcore!)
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
                    saddles_world=mc["saddles_w"], budget_tris=5000, samples=args.samples,
                    topo_inp=mc["topo_inp"],
                )
                qf_sc["wall_s"] = entry["wall_s"]
                results["models"][name]["budgets"]["5000"]["quadriflow"] = qf_sc
                ts = qf_sc.get("toposcore", {})
                print(
                    f"  QF 5k {name:13s}: Q={qf_sc['quads']} SJ={qf_sc['sj_mean']:.3f}(neg={qf_sc['sj_neg_count']}) "
                    f"cv={qf_sc['edge_len_cv']:.3f} mvis={qf_sc['mean_vis']:.5f} "
                    f"TS=({ts.get('follows')}/{ts.get('usable')})",
                    flush=True,
                )
            else:
                results["models"][name]["budgets"]["5000"]["quadriflow"] = entry

    # 3. Render all 5k comparison tiles (K3 | K4 | QuadriFlow x Full + Face Close-up) in ONE Blender lease!
    if not args.skip_render:
        render_jobs: list[dict[str, Any]] = []
        for name, mc in model_cache.items():
            meta = PUBLIC_MODELS[name]
            md0 = mc["md0"]
            cu_cfg = FACE_CLOSEUPS[name]
            arms_5k = results["models"][name]["budgets"]["5000"]
            for akey in ("k3", "k4", "quadriflow"):
                ar = arms_5k.get(akey, {})
                mesh_src = ar.get("out_obj") if ar.get("status") == "ok" else ar.get("diag_obj")
                if not mesh_src or not Path(mesh_src).exists():
                    continue
                for is_cu, tag in ((False, "full"), (True, "closeup")):
                    render_jobs.append({
                        "model": name,
                        "arm": akey,
                        "closeup": is_cu,
                        "closeup_cfg": cu_cfg,
                        "mesh_obj": mesh_src,
                        "norm_center": md0.center.tolist(),
                        "norm_diag": md0.diag,
                        "view_front": meta["view_front"],
                        "view_up": meta["view_up"],
                        "out_png": str(tiles_dir / f"{name}_{akey}_{tag}.png"),
                    })

        ren_spec = args.work_dir / "render_k4_jobs.json"
        ren_rep = args.work_dir / "render_k4_report.json"
        ren_spec.write_text(json.dumps({"resolution": 460, "jobs": render_jobs, "report_json": str(ren_rep)}, indent=2))
        ren_script = RINGS_DIR / "render_k4_sheets.py"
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

        results["sheets"] = []
        for name in model_cache:
            row = results["models"][name]
            tile_map = {}
            for akey in ("k3", "k4", "quadriflow"):
                for tag in ("full", "closeup"):
                    tile_map[f"{akey}_{tag}"] = str(tiles_dir / f"{name}_{akey}_{tag}.png")
            out_jpg = args.out_dir / f"{name}_sheet.jpg"
            info = compose_k4_sheet(
                name, row["role"], row["budgets"]["5000"], tile_map, out_jpg, row["p5_predictions"],
            )
            results["sheets"].append({"model": name, **info})
            print(f"  sheet {out_jpg.name}: {info['bytes']/1024:.1f} KB (q={info['quality']})", flush=True)

    # 4. Evaluate brief targets bluntly and write JSON + CSV + manifest
    results["targets_eval_5k"] = _evaluate_targets(results)
    results["total_wall_s"] = round(time.time() - t_all0, 2)
    out_json = args.out_dir / "benchmark_k4.json"
    out_json.write_text(json.dumps(results, indent=2))

    csv_path = args.out_dir / "benchmark_k4.csv"
    with csv_path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([
            "model", "role", "accepted", "budget", "arm", "status", "sym_mode",
            "quads", "tris", "quad_share", "budget_err_pct",
            "sj_mean", "sj_min", "sj_neg", "sj_neg_pct",
            "irr_cnt", "irr_pct", "v3", "v5", "v6plus",
            "p5_raw", "p5_occ", "reducers",
            "pure_loops_hit", "pure_loops_tot",
            "edge_cv", "sym_med", "mean_vis", "haus_vis", "sil_iou_min", "ndev_deg",
            "conformal_2d_pct", "genus_mode",
            "ts_follows", "ts_usable", "ts_c3_lm_biased", "wall_s",
        ])
        for name, row in results["models"].items():
            if not row["accepted"]:
                w.writerow([name, row["role"], False, "", "k4", "declined:" + ";".join(row["decline_reasons"])] + [""] * 31)
                continue
            p5 = row["p5_predictions"]
            for budget in BUDGETS:
                arms = row["budgets"].get(str(budget), {})
                for akey in ("k3", "k4_s1", "k4_s12", "k4", "k4_colour", "quadriflow", "fymesher_qd"):
                    if akey not in arms:
                        continue
                    a = arms[akey]
                    if a.get("status") != "ok":
                        w.writerow([name, row["role"], True, budget, akey, a.get("status")] + [""] * 31)
                        continue
                    pp = a.get("pole_placement", {})
                    pl = a.get("pure_quad_loops", {})
                    ps = a.get("patch_stats", {})
                    gi = a.get("genus_info", {})
                    ts = a.get("toposcore", {})
                    w.writerow([
                        name, row["role"], True, budget, akey, "ok", a.get("symmetry_mode", ""),
                        a.get("quads", ""), a.get("tris", ""), a.get("quad_share", ""),
                        round(a["budget_err_rel"] * 100.0, 2) if a.get("budget_err_rel") is not None else "",
                        a.get("sj_mean", ""), a.get("sj_min", ""), a.get("sj_neg_count", ""),
                        round(a["sj_neg_share"] * 100.0, 3) if a.get("sj_neg_share") is not None else "",
                        a.get("irregular_interior", ""),
                        round(a["irregular_share"] * 100.0, 2) if a.get("irregular_share") is not None else "",
                        pp.get("val_3", ""), pp.get("val_5", ""), pp.get("val_6plus", ""),
                        p5["p5_raw"], p5["p5_occiput"], a.get("reducers_used", ""),
                        pl.get("r0_hits_025", ""), pl.get("r0_count", ""),
                        a.get("edge_len_cv", ""), a.get("sym_med_norm", ""),
                        a.get("mean_vis", ""), a.get("haus_vis", ""), a.get("sil_iou_min", ""),
                        a.get("normal_dev_vis_deg", ""),
                        round(ps["conformal_share"] * 100.0, 1) if ps.get("conformal_share") is not None else "",
                        gi.get("mode", ""),
                        ts.get("follows", ""), ts.get("usable", ""), ts.get("c3_lm_biased", ""),
                        a.get("wall_s", ""),
                    ])

    (args.out_dir / "sheets_manifest.json").write_text(json.dumps(results["sheets"], indent=2))
    print("\n=== TARGETS SUMMARY (5k) ===")
    print(json.dumps(results["targets_eval_5k"], indent=2))
    print(f"\nDONE in {results['total_wall_s']:.1f}s -> {out_json}, {csv_path}, {len(results['sheets'])} sheets", flush=True)


if __name__ == "__main__":
    main()
