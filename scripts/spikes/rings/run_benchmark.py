"""Full FYM-K1 benchmark runner: 3-tessellation landmark stability, rings+layout+mesh, baselines, and Blender sheets."""
from __future__ import annotations

import argparse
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
    make_working_tessellations,
    run_cmd_bounded,
    run_fymesher_bench_score,
    save_obj_poly,
    save_obj_tri,
)
from compose_sheets import compose_model_sheet
from landmarks import (
    Landmark,
    compute_organic_gate_metrics,
    detect_bilateral_symmetry,
    evaluate_decline_gate,
    extract_landmarks_per_field,
    score_landmarks_against_gt,
)
from landmarks_gt import build_all_gt
from mesher import emit_ring_landmark_quad_mesh
from quad_metrics import analyze_obj_file
from rings_layout import build_global_harmonic_layout, build_local_rings_and_spokes
from scalar_fields import compute_all_scalar_fields
from synth_face import build_synthetic_face


SCALAR_FIELD_NAMES = ["ms_mean_curv", "vis_ao", "sdf", "geo_centroid", "fused"]


def compute_tessellation_stability(
    lms_ref: list[Landmark],
    lms_other: list[Landmark],
    tol_2pct: float = 0.02,
) -> dict[str, Any]:
    """Measure what fraction of T0 landmarks persist within 2% of bbox diagonal on another tessellation."""
    if not lms_ref:
        return {"n_ref": 0, "n_other": len(lms_other), "match_2pct": 1.0 if not lms_other else 0.0, "med_shift": 0.0}
    if not lms_other:
        return {"n_ref": len(lms_ref), "n_other": 0, "match_2pct": 0.0, "med_shift": 1.0}

    shifts = []
    hits_2pct = 0
    for lr in lms_ref:
        pr = np.asarray(lr.pos_norm, dtype=np.float64)
        same_kind = [lo for lo in lms_other if lo.kind == lr.kind]
        if not same_kind:
            shifts.append(1.0)
            continue
        dists = [float(np.linalg.norm(pr - np.asarray(lo.pos_norm, dtype=np.float64))) for lo in same_kind]
        dmin = min(dists)
        shifts.append(dmin)
        if dmin <= tol_2pct:
            hits_2pct += 1

    return {
        "n_ref": len(lms_ref),
        "n_other": len(lms_other),
        "hits_2pct": hits_2pct,
        "match_2pct": round(hits_2pct / len(lms_ref), 3),
        "med_shift": round(float(np.median(shifts)), 4),
    }


def _symmetry_plane_polylines(md_vn: np.ndarray, md_f: np.ndarray, sym: dict[str, Any]) -> list[list[list[float]]]:
    """Extract mesh-plane intersection curve of the detected symmetry plane for Panel 1 visualization."""
    from rings_layout import extract_isolines_at_level
    n = np.asarray(sym["normal"], dtype=np.float64)
    d = float(sym["offset"])
    signed = md_vn @ n - d
    polys = extract_isolines_at_level(md_vn, md_f, signed, 0.0)
    out = []
    for p in polys:
        pts = p["points"]
        if len(pts) >= 8:
            # Downsample slightly for clean lightweight curve tube
            step = max(1, len(pts) // 80)
            out.append(pts[::step].tolist())
    return out


def _run_fymesher_remesh_qd(
    fymesher_bin: Path,
    in_obj: Path,
    out_dir: Path,
    budget_tris: int = 5000,
) -> dict[str, Any]:
    """Run `fymesher run builtin:remesh-quad-dominant` under 600s timeout."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_cmd_bounded(
        [
            str(fymesher_bin), "run", "builtin:remesh-quad-dominant", str(in_obj),
            "-o", str(out_dir), "--set", f"budget.tris={budget_tris}",
        ],
        timeout_s=600,
    )
    quad_obj = out_dir / "quad" / "lod0_quads_v01.obj"
    wall = round(time.time() - t0, 3)
    if res.returncode == 0 and quad_obj.exists():
        return {"status": "ok", "out_obj": str(quad_obj), "wall_s": wall}
    return {
        "status": f"fail(rc={res.returncode})",
        "error": (res.stderr or res.stdout)[:240],
        "out_obj": None,
        "wall_s": wall,
    }


def _score_arm_obj(
    fymesher_bin: Path,
    ref_obj: Path,
    cand_obj: Path,
    samples: int = 100000,
) -> dict[str, Any]:
    qm = analyze_obj_file(cand_obj)
    bs = run_fymesher_bench_score(fymesher_bin, ref_obj, cand_obj, samples=samples)
    bm = bs["metrics"]
    return {
        "status": "ok",
        "out_obj": str(cand_obj),
        "vertices": qm["vertices"],
        "faces": qm["faces"],
        "quads": qm["quads"],
        "tris": qm["tris"],
        "tri_equiv": qm["tri_equiv"],
        "quad_share": qm["quad_share"],
        "sj_mean": qm["sj_mean"],
        "sj_p05": qm["sj_p05"],
        "sj_neg_count": qm["sj_neg_count"],
        "irregular_interior": qm["irregular_interior"],
        "irregular_share": qm["irregular_share"],
        "valence_hist": qm["valence_hist"],
        "boundary_edges": qm["boundary_edges"],
        "nonmanifold_edges": qm["nonmanifold_edges"],
        "mean_vis": round(float(bm["mean_vis"]), 5) if bm["mean_vis"] is not None else None,
        "haus_vis": round(float(bm["haus_vis"]), 5) if bm["haus_vis"] is not None else None,
        "sil_iou_min": round(float(bm["sil_iou_min"]), 4) if bm["sil_iou_min"] is not None else None,
        "normal_dev_vis_deg": round(float(bm["normal_dev_vis_deg"]), 2) if bm["normal_dev_vis_deg"] is not None else None,
        "hidden_area_share": round(float(bm["hidden_area_share"]), 4) if bm["hidden_area_share"] is not None else None,
        "watertight": bool(bm["watertight"]),
        "manifold": bool(bm["manifold"]),
    }


def _load_t1_template_baselines() -> dict[str, Any]:
    p = Path(__file__).resolve().parents[3] / "out/template_v01/benchmark.json"
    if not p.exists():
        return {}
    data = json.loads(p.read_text())
    out: dict[str, Any] = {}
    name_map = {"lincoln_mask": "lincoln_mask", "helen_keller_bust": "helen_bust", "nerdy_bear": "nerdy_bear"}
    for r in data.get("rows", []):
        m = name_map.get(r.get("short"))
        if not m:
            continue
        if r.get("arm") in ("template", "template_trimmed") and r.get("budget_tris") in (6000, 2400):
            key = f"{r['arm']}_{r['budget_tris']}"
            out.setdefault(m, {})[key] = {
                "accepted": r.get("accepted"),
                "quads": r.get("quads_out"),
                "tris_out": r.get("tris_out"),
                "quad_share": r.get("quad_share"),
                "mean_vis": r.get("mean_vis"),
                "mean_vis_explained": r.get("mean_vis_explained"),
                "haus_vis": r.get("haus_vis"),
                "sil_iou_min": r.get("sil_iou_min"),
                "normal_dev_vis_deg": r.get("normal_dev_vis_deg"),
                "wall_s": r.get("wall_s"),
            }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Run full FYM-K1 ring-landmarks benchmark & render sheets.")
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[3] / "out/rings_v01")
    ap.add_argument("--fymesher-bin", type=Path, required=True)
    ap.add_argument("--budget", type=int, default=5000)
    ap.add_argument("--samples", type=int, default=100000)
    ap.add_argument("--skip-baselines", action="store_true")
    ap.add_argument("--skip-render", action="store_true")
    args = ap.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tess_dir = args.work_dir / "tess"
    vis_dir = args.work_dir / "vis_work"
    meshes_dir = args.work_dir / "meshes"
    tiles_dir = args.work_dir / "tiles"
    qf_dir = args.work_dir / "quadriflow"
    fym_qd_dir = args.work_dir / "fymesher_qd"
    for d in (tess_dir, vis_dir, meshes_dir, tiles_dir, qf_dir, fym_qd_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Generate synth_face + locked pre-run modeller ground truth
    synth_obj = args.work_dir / "synth_face.obj"
    V_s, F_s, _ = build_synthetic_face(subdivisions=5)
    save_obj_tri(synth_obj, V_s, F_s)
    gt_all = build_all_gt()
    (args.work_dir / "gt_landmarks.json").write_text(json.dumps(gt_all, indent=2))

    t1_baselines = _load_t1_template_baselines()

    all_rows: dict[str, Any] = {}
    render_jobs: list[dict[str, Any]] = []
    qf_jobs: list[dict[str, Any]] = []

    # 2. Per-model 3-tessellation landmark sweep + rings + layout + all-quad mesher
    for name, meta in PUBLIC_MODELS.items():
        print(f"\n================ {name} ================", flush=True)
        in_path = synth_obj if name == "synth_face" else meta["path"]
        tpaths = make_working_tessellations(args.fymesher_bin, in_path, tess_dir, name)
        clean_raw_obj = tess_dir / f"{name}_clean_raw.obj"
        md_raw = load_clean_mesh(clean_raw_obj, keep_largest_component=True)

        # Run detector on all 3 tessellations (T0_base, T1_coarse, T2_noisy)
        tess_results: dict[str, dict[str, list[Landmark]]] = {}
        t0_data: dict[str, Any] = {}
        for tkey in ("T0_base", "T1_coarse", "T2_noisy"):
            md_t = load_clean_mesh(tpaths[tkey], keep_largest_component=True)
            fields_t = compute_all_scalar_fields(md_t, args.fymesher_bin, vis_dir, f"{name}_{tkey}")
            sym_t = detect_bilateral_symmetry(md_t)
            per_f_t = extract_landmarks_per_field(md_t, fields_t, sym_t)
            tess_results[tkey] = per_f_t
            if tkey == "T0_base":
                gate_m = compute_organic_gate_metrics(md_t)
                accepted, decline_reasons = evaluate_decline_gate(gate_m, sym_t, per_f_t["fused"])
                t0_data = {
                    "md": md_t,
                    "fields": fields_t,
                    "sym": sym_t,
                    "gate_m": gate_m,
                    "per_f": per_f_t,
                    "accepted": accepted,
                    "decline_reasons": decline_reasons,
                }

        md0 = t0_data["md"]
        sym0 = t0_data["sym"]
        per_f0 = t0_data["per_f"]
        accepted = t0_data["accepted"]
        fused0 = per_f0["fused"]

        # Score each scalar field against pre-run modeller GT on T0_base
        per_field_gt: dict[str, Any] = {}
        stability: dict[str, Any] = {}
        for fn in SCALAR_FIELD_NAMES:
            per_field_gt[fn] = score_landmarks_against_gt(
                per_f0[fn], gt_all[name]["landmarks"], match_tol=0.075, kind_aware=True
            )
            st1 = compute_tessellation_stability(per_f0[fn], tess_results["T1_coarse"][fn], tol_2pct=0.02)
            st2 = compute_tessellation_stability(per_f0[fn], tess_results["T2_noisy"][fn], tol_2pct=0.02)
            stability[fn] = {
                "stab2_T1": st1["match_2pct"],
                "med_shift_T1": st1["med_shift"],
                "stab2_T2": st2["match_2pct"],
                "med_shift_T2": st2["med_shift"],
            }

        row: dict[str, Any] = {
            "model": name,
            "role": meta["role"],
            "expect_accept": meta["expect_accept"],
            "accepted": accepted,
            "decline_reasons": t0_data["decline_reasons"],
            "faces_raw": len(md_raw.F),
            "faces_work": len(md0.F),
            "diag": md0.diag,
            "gate_metrics": t0_data["gate_m"],
            "symmetry": sym0,
            "sdf_miss_rate": round(float(t0_data["fields"]["sdf"]["miss_rate"]), 4),
            "per_field_gt": per_field_gt,
            "stability": stability,
            "landmarks": [lm.to_public_dict() for lm in fused0],
            "arms": {},
            "t1_template": t1_baselines.get(name),
        }

        # Queue QuadriFlow job on the clean working input mesh (same mesh `rings_quad` uses, scored vs clean_raw!)
        qf_out = qf_dir / f"{name}_quadriflow.obj"
        qf_jobs.append({
            "model": name,
            "input_obj": str(tpaths["T0_base"]),
            "out_obj": str(qf_out),
            "target_quads": args.budget // 2,
        })

        # Queue Panel 1 (Input + Landmarks) render job
        sock_pts = [lm.pos_norm for lm in fused0 if lm.kind == "socket"]
        prot_pts = [lm.pos_norm for lm in fused0 if lm.kind == "protrusion"]
        sym_lines = _symmetry_plane_polylines(md0.Vn, md0.F, sym0) if accepted else []
        render_jobs.append({
            "model": name,
            "mode": "landmarks",
            "mesh_obj": str(tpaths["T0_base"]),
            "norm_center": md0.center.tolist(),
            "norm_diag": md0.diag,
            "view_front": meta["view_front"],
            "view_up": meta["view_up"],
            "socket_pts": sock_pts if accepted else [],
            "protrusion_pts": prot_pts if accepted else [],
            "sym_polylines": sym_lines,
            "out_png": str(tiles_dir / f"{name}_1_landmarks.png"),
        })

        if accepted:
            t_mesh0 = time.time()
            local = build_local_rings_and_spokes(md0, t0_data["fields"]["L_psd"], fused0)
            glob = build_global_harmonic_layout(md0, t0_data["fields"]["L_psd"], fused0)
            mesh_res = emit_ring_landmark_quad_mesh(md0, fused0, glob, budget_tris=args.budget)
            rings_obj = meshes_dir / f"{name}_rings_quad.obj"
            save_obj_poly(rings_obj, mesh_res["V_world"], mesh_res["quads"])
            mesh_wall = round(time.time() - t_mesh0, 3)

            # Layout symmetry of emitted quad vertices
            from scipy.spatial import cKDTree
            Vn_q = mesh_res["V_norm"]
            n_s = np.asarray(sym0["normal"], dtype=np.float64)
            d_s = float(sym0["offset"])
            sgn = Vn_q @ n_s - d_s
            V_ref = Vn_q - 2.0 * sgn[:, None] * n_s[None, :]
            d_sym_q, _ = cKDTree(Vn_q).query(V_ref, k=1)

            row["encirclement"] = local["encirclement"]
            row["layout_summary"] = {
                "n_landmarks": len(fused0),
                "n_saddles": len(glob["saddles"]),
                "is_open_sink": bool(glob["is_open_sink"]),
                "saddles": glob["saddles"],
                "layout_sym_med_norm": round(float(np.median(d_sym_q)), 5),
                "layout_sym_p90_norm": round(float(np.percentile(d_sym_q, 90.0)), 5),
            }

            arm_r = _score_arm_obj(args.fymesher_bin, clean_raw_obj, rings_obj, samples=args.samples)
            arm_r["wall_s"] = mesh_wall
            row["arms"]["rings_quad"] = arm_r
            print(
                f"  rings_quad: Q={arm_r['quads']} SJ={arm_r['sj_mean']} irr={arm_r['irregular_interior']}({arm_r['irregular_share']*100:.1f}%) "
                f"mvis={arm_r['mean_vis']} iou={arm_r['sil_iou_min']} ndev={arm_r['normal_dev_vis_deg']} ({mesh_wall}s)",
                flush=True,
            )

            # Queue Panel 2 (Rings + Spokes + Poles) & Panel 3 (Ring-Landmarks Quad Mesh)
            local_ring_list = [lp.tolist() for loops in local["local_rings"].values() for lp in loops[:3]]
            spoke_list = [sp_c.tolist() for sps in local["local_spokes"].values() for sp_c in sps]
            spoke_list.extend([c.tolist() for c in glob["sep_asc"]])
            glob_iso_list = [pts.tolist() for _, pts in glob["global_isolines"][::2]]
            saddle_pts = [sd["pos_norm"] for sd in glob["saddles"]]

            render_jobs.append({
                "model": name,
                "mode": "rings",
                "mesh_obj": str(tpaths["T0_base"]),
                "norm_center": md0.center.tolist(),
                "norm_diag": md0.diag,
                "view_front": meta["view_front"],
                "view_up": meta["view_up"],
                "local_rings": local_ring_list,
                "global_isolines": glob_iso_list,
                "spokes": spoke_list,
                "saddle_pts": saddle_pts,
                "out_png": str(tiles_dir / f"{name}_2_rings.png"),
            })
            render_jobs.append({
                "model": name,
                "mode": "rings_mesh",
                "mesh_obj": str(rings_obj),
                "norm_center": md0.center.tolist(),
                "norm_diag": md0.diag,
                "view_front": meta["view_front"],
                "view_up": meta["view_up"],
                "pole_pts": mesh_res["saddle_pole_pos_norm"],
                "out_png": str(tiles_dir / f"{name}_3_rings_mesh.png"),
            })
        else:
            print(f"  DECLINED: {t0_data['decline_reasons']}", flush=True)

        # Baseline 2: fymesher run builtin:remesh-quad-dominant (if not skipped)
        if not args.skip_baselines:
            fym_res = _run_fymesher_remesh_qd(
                args.fymesher_bin, tpaths["T0_base"], fym_qd_dir / name, budget_tris=args.budget
            )
            if fym_res["status"] == "ok" and fym_res["out_obj"]:
                arm_f = _score_arm_obj(args.fymesher_bin, clean_raw_obj, Path(fym_res["out_obj"]), samples=args.samples)
                arm_f["wall_s"] = fym_res["wall_s"]
                row["arms"]["fymesher_qd"] = arm_f
                print(
                    f"  fymesher_qd: Q={arm_f['quads']} T={arm_f['tris']} qs={arm_f['quad_share']} SJ={arm_f['sj_mean']} "
                    f"irr={arm_f['irregular_interior']}({arm_f['irregular_share']*100:.1f}%) mvis={arm_f['mean_vis']} ({fym_res['wall_s']}s)",
                    flush=True,
                )
            else:
                row["arms"]["fymesher_qd"] = fym_res
                print(f"  fymesher_qd: {fym_res['status']} ({fym_res['wall_s']}s)", flush=True)

        all_rows[name] = row

    # 3. Baseline 1: Run Blender QuadriFlow across all 9 models in ONE blender lease!
    if not args.skip_baselines:
        qf_spec_path = args.work_dir / "quadriflow_jobs.json"
        qf_rep_path = args.work_dir / "quadriflow_report.json"
        qf_spec_path.write_text(json.dumps({"jobs": qf_jobs, "report_json": str(qf_rep_path)}, indent=2))
        blender_script = Path(__file__).resolve().parent / "blender_baselines.py"
        cmd_qf = [
            "orch-res", "run", "blender", "--",
            "timeout", "-s", "KILL", "900",
            "blender", "-b", "--factory-startup", "--python-exit-code", "1",
            "-P", str(blender_script), "--", "--quadriflow-jobs", str(qf_spec_path),
        ]
        print("\n>>> Running Blender QuadriFlow baseline batch...", flush=True)
        p_qf = subprocess.run(cmd_qf, capture_output=True, text=True, check=False)
        print(f"QuadriFlow batch exit={p_qf.returncode}", flush=True)
        if p_qf.returncode != 0:
            print(p_qf.stderr[-600:], flush=True)
        if qf_rep_path.exists():
            qf_rep = json.loads(qf_rep_path.read_text())
            for entry in qf_rep.get("results", []):
                name = entry["model"]
                clean_raw_obj = tess_dir / f"{name}_clean_raw.obj"
                if entry["status"] == "ok" and Path(entry["out_obj"]).exists():
                    arm_q = _score_arm_obj(args.fymesher_bin, clean_raw_obj, Path(entry["out_obj"]), samples=args.samples)
                    arm_q["wall_s"] = entry["wall_s"]
                    all_rows[name]["arms"]["blender_quadriflow"] = arm_q
                    print(
                        f"  quadriflow {name:13s}: Q={arm_q['quads']} SJ={arm_q['sj_mean']} "
                        f"irr={arm_q['irregular_interior']}({arm_q['irregular_share']*100:.1f}%) "
                        f"mvis={arm_q['mean_vis']} iou={arm_q['sil_iou_min']} ({entry['wall_s']}s)",
                        flush=True,
                    )
                    # Add Panel 4 render job!
                    md0 = load_clean_mesh(tess_dir / f"{name}_T0_base.obj", keep_largest_component=True)
                    meta = PUBLIC_MODELS[name]
                    render_jobs.append({
                        "model": name,
                        "mode": "quadriflow_mesh",
                        "mesh_obj": entry["out_obj"],
                        "norm_center": md0.center.tolist(),
                        "norm_diag": md0.diag,
                        "view_front": meta["view_front"],
                        "view_up": meta["view_up"],
                        "out_png": str(tiles_dir / f"{name}_4_quadriflow.png"),
                    })
                else:
                    all_rows[name]["arms"]["blender_quadriflow"] = entry
                    print(f"  quadriflow {name:13s}: {entry['status']} ({entry['wall_s']}s)", flush=True)

    # 4. Render all 3D tiles in ONE Blender lease, then compose <= 600 KB JPEGs
    sheets_manifest = []
    if not args.skip_render:
        ren_spec = args.work_dir / "render_jobs.json"
        ren_rep = args.work_dir / "render_report.json"
        ren_spec.write_text(json.dumps({"resolution": 480, "jobs": render_jobs, "report_json": str(ren_rep)}, indent=2))
        blender_script = Path(__file__).resolve().parent / "blender_baselines.py"
        cmd_ren = [
            "orch-res", "run", "blender", "--",
            "timeout", "-s", "KILL", "900",
            "blender", "-b", "--factory-startup", "--python-exit-code", "1",
            "-P", str(blender_script), "--", "--render-jobs", str(ren_spec),
        ]
        print(f"\n>>> Rendering {len(render_jobs)} Blender 3D tiles in one batch...", flush=True)
        p_ren = subprocess.run(cmd_ren, capture_output=True, text=True, check=False)
        print(f"Blender render batch exit={p_ren.returncode}", flush=True)
        if p_ren.returncode != 0:
            print(p_ren.stderr[-600:], flush=True)

        for name in PUBLIC_MODELS:
            tile_map = {
                "landmarks": str(tiles_dir / f"{name}_1_landmarks.png"),
                "rings": str(tiles_dir / f"{name}_2_rings.png"),
                "rings_mesh": str(tiles_dir / f"{name}_3_rings_mesh.png"),
                "quadriflow_mesh": str(tiles_dir / f"{name}_4_quadriflow.png"),
            }
            out_jpg = args.out_dir / f"{name}_sheet.jpg"
            info = compose_model_sheet(name, all_rows[name], tile_map, out_jpg)
            sheets_manifest.append({"model": name, **info})
            print(f"  sheet {out_jpg.name}: {info['bytes']/1024:.1f} KB (q={info['quality']})", flush=True)

    # 5. Save benchmark JSON + flat CSV summary under out_dir
    out_json = args.out_dir / "benchmark.json"
    out_json.write_text(json.dumps({"budget_tris": args.budget, "models": all_rows, "sheets": sheets_manifest}, indent=2))

    csv_path = args.out_dir / "benchmark.csv"
    with csv_path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([
            "model", "role", "accepted", "arm", "status", "quads", "tris", "quad_share",
            "sj_mean", "sj_p05", "sj_neg", "irr_cnt", "irr_pct", "bnd_edges", "nm_edges",
            "mean_vis", "haus_vis", "sil_iou_min", "normal_dev_deg", "wall_s",
        ])
        for name, row in all_rows.items():
            for arm_name, arm in row["arms"].items():
                if arm.get("status") == "ok":
                    w.writerow([
                        name, row["role"], row["accepted"], arm_name, "ok",
                        arm["quads"], arm["tris"], arm["quad_share"],
                        arm["sj_mean"], arm["sj_p05"], arm["sj_neg_count"],
                        arm["irregular_interior"], round(arm["irregular_share"] * 100, 2),
                        arm["boundary_edges"], arm["nonmanifold_edges"],
                        arm["mean_vis"], arm["haus_vis"], arm["sil_iou_min"],
                        arm["normal_dev_vis_deg"], arm.get("wall_s"),
                    ])
                else:
                    w.writerow([name, row["role"], row["accepted"], arm_name, arm.get("status"), "", "", "", "", "", "", "", "", "", "", "", "", "", "", arm.get("wall_s")])

    print(f"\nDONE. Wrote {out_json}, {csv_path}, and {len(sheets_manifest)} sheets to {args.out_dir}")


if __name__ == "__main__":
    main()
