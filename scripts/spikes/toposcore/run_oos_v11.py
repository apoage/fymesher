"""FYM-TQ2 Out-of-Sample Candidate Generator, v1.1 Scorer, and Selection-Rule Evaluator.

Uses the pre-registered frozen v1.1 definition (`toposcore_v11.py`) and pre-registered modeller
prior labels (`oos_priors_v11.py`) committed BEFORE any candidate generation or scoring.

Subcommands (--phase):
  prep       : Prepare clean welded inputs + posed synthetic template copies into <out_dir>/inputs/.
  gen        : Generate all 5 candidate arms (decimate, remesh_qd, rings_quad, template, quadriflow)
               across all 42 (model, budget) cases (8 in-sample + 34 out-of-sample).
               QuadriFlow runs headless ONLY via `orch-res run blender -- timeout -s KILL 900 blender ...`.
  score      : Compute cached InputAnalysisV11 (once per model), score every candidate with v1.1
               (with region mask for stitched templates, reporting BOTH region and whole) + bench-score,
               and evaluate all selection-rule band variants (marking in-sample vs out-of-sample).
  all        : Run prep -> gen -> score sequentially.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from toposcore.mesh_io import load_poly_mesh, save_poly_obj
from toposcore.oos_priors_v11 import OOS_MODELS, PRIOR_LABELS
from toposcore.toposcore_v11 import (
    COMP_NAMES,
    analyze_input_v11,
    extract_stitched_template_mask,
    score_mesh_v11,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
TEMPLATES_ROOT = REPO_ROOT / "templates"
EXTERNAL_TPL_CACHE = Path.home() / ".cache/fymesher-bench-templates"


def _compact_v11(res: dict[str, Any]) -> dict[str, Any]:
    def _pack(sc: dict[str, Any]) -> dict[str, Any]:
        return {
            "follows": sc["follows"],
            "usable": sc["usable"],
            "topo_score": sc["topo_score"],
            "follows_applicable": sc["follows_applicable"],
            "quads": sc["mesh_summary"]["quads"],
            "tris": sc["mesh_summary"]["tris"],
            "tri_equiv": sc["mesh_summary"]["tri_equiv"],
            "components": {k: sc["components"][k]["score"] for k in COMP_NAMES},
            "c3_status": sc["components"]["landmark_loops"].get("status", "ok" if sc["components"]["landmark_loops"]["applicable"] else "n/a"),
            "c3_source": sc["components"]["landmark_loops"].get("source", "n/a"),
            "c6_rho_star": sc["components"]["poles"].get("rho_star"),
            "c9_s_quad": sc["components"]["element_quality"].get("s_quad"),
        }

    out = {
        "primary_scope": res["primary_scope"],
        "follows": res["follows"],
        "usable": res["usable"],
        "topo_score": res["topo_score"],
        "whole": _pack(res["whole"]),
        "region": _pack(res["region"]) if res["region"] is not None else None,
        "mask_summary": res["mask_summary"],
        "score_s": res["timing"]["score_s"],
    }
    return out


def _run_bench_score(fymesher_bin: Path, ref_path: Path, cand_path: Path, samples: int = 100000) -> dict[str, Any]:
    cmd = [
        str(fymesher_bin),
        "bench-score",
        str(ref_path),
        str(cand_path),
        "--samples",
        str(samples),
        "--seed",
        "1",
        "--json",
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired:
        return {"error": "timeout"}
    if r.returncode != 0:
        return {"error": (r.stderr or r.stdout).strip()[:300]}
    data = json.loads(r.stdout)
    m = data.get("metrics", data)
    return {
        "mean_vis": m.get("mean_vis"),
        "haus_vis": m.get("haus_vis"),
        "sil_iou_min": m.get("sil_iou_min"),
        "normal_dev_vis_deg": m.get("normal_dev_vis_deg"),
        "hidden_area_share": m.get("hidden_area_share"),
        "manifold": m.get("manifold"),
        "watertight": m.get("watertight"),
    }


def prepare_inputs(out_dir: Path, fymesher_bin: Path) -> dict[str, dict[str, Any]]:
    """Build clean welded OBJ inputs for all 18 models (public read-only + synthetic posed copies)."""
    inputs_dir = out_dir / "inputs"
    synth_dir = out_dir / "synth_library"
    inputs_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build posed/morphed synthetic template copies once into out_dir/synth_library
    need_synth = any(
        not (synth_dir / fn).is_file()
        for fn in ("synth_body_01_apose.obj", "synth_hand.obj", "synth_stylized_head.obj")
    )
    if need_synth:
        print("[prep] Building posed synthetic template library test meshes...", flush=True)
        code = (
            f"import sys; from pathlib import Path; "
            f"sys.path.insert(0, {str(REPO_ROOT / 'scripts/spikes/template')!r}); "
            f"import build_library; "
            f"build_library.build_synthetic_library_tests("
            f"Path({str(TEMPLATES_ROOT)!r}), Path({str(EXTERNAL_TPL_CACHE)!r}), "
            f"Path({str(synth_dir)!r}), fymesher_bin=Path({str(fymesher_bin)!r}))"
        )
        subprocess.run([sys.executable, "-c", code], check=True, timeout=300)

    synth_map = {
        "synth_body_01": synth_dir / "synth_body_01_apose.obj",
        "synth_hand": synth_dir / "synth_hand.obj",
        "synth_stylized_head": synth_dir / "synth_stylized_head.obj",
    }

    input_manifest: dict[str, dict[str, Any]] = {}
    for name, spec in OOS_MODELS.items():
        in_obj = inputs_dir / f"{name}.obj"
        if spec["source"] == "synth_face":
            if not in_obj.exists():
                rings_dir = str(REPO_ROOT / "scripts/spikes/rings")
                if rings_dir not in sys.path:
                    sys.path.insert(0, rings_dir)
                import synth_face  # type: ignore

                V, F, _ = synth_face.build_synthetic_face(subdivisions=5)
                save_poly_obj(in_obj, V, F)
            ref_path = in_obj
        elif spec["source"] == "synth_template":
            src = synth_map[name]
            if not in_obj.exists():
                pm = load_poly_mesh(src, weld=True)
                Vw, T = pm.to_tri_arrays()
                save_poly_obj(in_obj, Vw, T)
            ref_path = in_obj
        else:
            src = Path(spec["path"])
            assert "private/" not in str(src), f"Refusing private path: {src}"
            if not in_obj.exists():
                pm = load_poly_mesh(src, weld=True)
                Vw, T = pm.to_tri_arrays()
                save_poly_obj(in_obj, Vw, T)
            ref_path = src

        # Prepare cached working copies for rings (~16k) and QuadriFlow (<= 30k) if input is dense
        pm_in = load_poly_mesh(in_obj, weld=False)
        n_faces = len(pm_in.faces)
        work16k = in_obj
        if n_faces > 20000:
            w16 = inputs_dir / f"{name}_w16k.obj"
            if not w16.exists():
                subprocess.run(
                    [str(fymesher_bin), "decimate", str(in_obj), "-o", str(w16), "--target-faces", "16000"],
                    capture_output=True, text=True, timeout=180,
                )
            if w16.exists():
                work16k = w16
        work30k = in_obj
        if n_faces > 35000:
            w30 = inputs_dir / f"{name}_w30k.obj"
            if not w30.exists():
                subprocess.run(
                    [str(fymesher_bin), "decimate", str(in_obj), "-o", str(w30), "--target-faces", "30000"],
                    capture_output=True, text=True, timeout=180,
                )
            if w30.exists():
                work30k = w30

        input_manifest[name] = {
            "in_obj": str(in_obj),
            "ref_path": str(ref_path),
            "work16k": str(work16k),
            "work30k": str(work30k),
            "n_faces": n_faces,
            "spec": spec,
        }
        print(f"[prep] {name:20s}: faces={n_faces:7d} work16k={work16k.name} work30k={work30k.name}", flush=True)

    (out_dir / "inputs_manifest.json").write_text(json.dumps(input_manifest, indent=2), encoding="utf-8")
    return input_manifest


def _gen_single_case_non_blender(
    case: dict[str, Any],
    in_entry: dict[str, Any],
    out_dir: Path,
    fymesher_bin: Path,
) -> tuple[str, dict[str, Any]]:
    """Generate decimate, remesh_qd, rings_quad, and template arms for one (model, budget) case."""
    model = case["model"]
    budget = int(case["budget"])
    spec = in_entry["spec"]
    src_cli = Path(in_entry["ref_path"])
    in_obj = Path(in_entry["in_obj"])
    if src_cli.suffix.lower() not in (".obj", ".glb", ".gltf"):
        src_cli = in_obj
    work16k = Path(in_entry["work16k"])

    cdir = out_dir / "candidates" / f"{model}_b{budget}"
    cdir.mkdir(parents=True, exist_ok=True)
    arms: dict[str, dict[str, Any]] = {}

    # 1. Decimate
    dec_obj = cdir / "decimate.obj"
    if not dec_obj.exists():
        r = subprocess.run(
            [str(fymesher_bin), "decimate", str(src_cli), "-o", str(dec_obj), "--target-faces", str(budget)],
            capture_output=True, text=True, timeout=240,
        )
        if r.returncode != 0:
            print(f"[gen] {model}@{budget} decimate FAIL: {r.stderr[:160]}", flush=True)
    if dec_obj.exists():
        arms["decimate"] = {"path": str(dec_obj)}

    # 2. builtin:remesh-quad-dominant
    rqd_dir = cdir / "remesh_qd_run"
    rqd_obj = rqd_dir / "quad/lod0_quads_v01.obj"
    rqd_meta = cdir / "remesh_qd_status.json"
    if not rqd_obj.exists() and not rqd_meta.exists():
        try:
            r = subprocess.run(
                [
                    str(fymesher_bin), "run", "builtin:remesh-quad-dominant", str(src_cli),
                    "-o", str(rqd_dir), "--set", f"budget.tris={budget}",
                ],
                capture_output=True, text=True, timeout=240,
            )
            if r.returncode != 0:
                print(f"[gen] {model}@{budget} remesh_qd FAIL: {r.stderr[:180]}", flush=True)
                rqd_meta.write_text(json.dumps({"ok": False, "rc": r.returncode, "err": r.stderr[:240]}), encoding="utf-8")
        except subprocess.TimeoutExpired:
            print(f"[gen] {model}@{budget} remesh_qd TIMEOUT (240s)", flush=True)
            rqd_meta.write_text(json.dumps({"ok": False, "err": "timeout_240s"}), encoding="utf-8")
    if not rqd_obj.exists():
        # Check alternate quad obj path if produced
        alt = sorted((rqd_dir / "quad").glob("*.obj")) if (rqd_dir / "quad").is_dir() else []
        if alt:
            rqd_obj = alt[0]
    if rqd_obj.exists():
        arms["remesh_qd"] = {"path": str(rqd_obj)}

    # 3. Ring mesher (scripts/spikes/rings)
    if spec.get("use_rings", False):
        rings_obj = cdir / "rings_quad.obj"
        rings_meta = cdir / "rings_status.json"
        if not rings_obj.exists() and not rings_meta.exists():
            rings_dir = str(REPO_ROOT / "scripts/spikes/rings")
            if rings_dir not in sys.path:
                sys.path.insert(0, rings_dir)
            import rings_arm  # type: ignore

            try:
                res_r = rings_arm.solve_ring_landmarks(
                    work16k,
                    fymesher_bin=fymesher_bin,
                    budget_tris=budget,
                    out_obj=rings_obj,
                    work_dir=out_dir / "tmp_rings" / f"{model}_b{budget}",
                )
                rings_meta.write_text(json.dumps({"accepted": bool(res_r.get("accepted", rings_obj.exists())), "status": res_r.get("status")}, indent=2), encoding="utf-8")
            except Exception as exc:
                rings_meta.write_text(json.dumps({"accepted": False, "error": str(exc)[:240]}, indent=2), encoding="utf-8")
                print(f"[gen] {model}@{budget} rings_quad declined/err: {str(exc)[:140]}", flush=True)
        if rings_obj.exists():
            arms["rings_quad"] = {"path": str(rings_obj)}

    # 4. Template arm (scripts/spikes/template/template_arm.py) where it accepts!
    if spec.get("use_template", False):
        tpl_obj = cdir / "template.obj"
        tpl_rep = cdir / "template_report.json"
        if not tpl_rep.exists():
            cmd_t = [
                sys.executable,
                str(REPO_ROOT / "scripts/spikes/template/template_arm.py"),
                str(in_obj),
                "--budget",
                str(budget),
                "-o",
                str(tpl_obj),
                "--fymesher-bin",
                str(fymesher_bin),
                "--report",
                str(tpl_rep),
            ]
            try:
                r = subprocess.run(cmd_t, capture_output=True, text=True, timeout=360)
                if r.returncode != 0 and not tpl_rep.exists():
                    tpl_rep.write_text(json.dumps({"accepted": False, "error": r.stderr[:240]}), encoding="utf-8")
            except subprocess.TimeoutExpired:
                tpl_rep.write_text(json.dumps({"accepted": False, "error": "timeout"}), encoding="utf-8")
        if tpl_obj.exists() and tpl_rep.exists():
            rep_d = json.loads(tpl_rep.read_text(encoding="utf-8"))
            if rep_d.get("accepted"):
                arms["template"] = {
                    "path": str(tpl_obj),
                    "report_path": str(tpl_rep),
                    "stitched": bool(rep_d.get("stitched", False)),
                    "template_id": rep_d.get("template_id"),
                    "template_quads": rep_d.get("stitch_info", {}).get("template_quads") if rep_d.get("stitched") else None,
                }

    key = f"{model}@{budget}"
    print(f"[gen] {key:26s}: {sorted(arms.keys())}", flush=True)
    return key, arms


def generate_arms_non_blender(
    out_dir: Path,
    fymesher_bin: Path,
    max_workers: int = 2,
    models_filter: set[str] | None = None,
) -> dict[str, Any]:
    """Generate decimate, remesh_qd, rings_quad, template arms (resumable, <= 2 workers)."""
    in_manifest = json.loads((out_dir / "inputs_manifest.json").read_text(encoding="utf-8"))
    cm_path = out_dir / "candidates_manifest.json"
    cand_manifest: dict[str, dict[str, Any]] = json.loads(cm_path.read_text(encoding="utf-8")) if cm_path.exists() else {}

    target_cases = [c for c in PRIOR_LABELS if (models_filter is None or c["model"] in models_filter)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(2, max_workers)) as pool:
        futs = [
            pool.submit(_gen_single_case_non_blender, case, in_manifest[case["model"]], out_dir, fymesher_bin)
            for case in target_cases
        ]
        for fut in concurrent.futures.as_completed(futs):
            key, arms = fut.result()
            existing = cand_manifest.get(key, {})
            existing.update(arms)
            cand_manifest[key] = existing
            cm_path.write_text(json.dumps(cand_manifest, indent=2), encoding="utf-8")

    print(f"[gen-arms] Updated {cm_path} ({len(target_cases)} cases)", flush=True)
    return cand_manifest


def generate_quadriflow(
    out_dir: Path,
    models_filter: set[str] | None = None,
) -> dict[str, Any]:
    """Run all missing Blender QuadriFlow jobs in <=22-job batches under orch-res blender."""
    in_manifest = json.loads((out_dir / "inputs_manifest.json").read_text(encoding="utf-8"))
    cm_path = out_dir / "candidates_manifest.json"
    cand_manifest: dict[str, dict[str, Any]] = json.loads(cm_path.read_text(encoding="utf-8")) if cm_path.exists() else {}

    target_cases = [c for c in PRIOR_LABELS if (models_filter is None or c["model"] in models_filter)]
    qf_jobs: list[dict[str, Any]] = []
    for case in target_cases:
        model = case["model"]
        budget = int(case["budget"])
        key = f"{model}@{budget}"
        cdir = out_dir / "candidates" / f"{model}_b{budget}"
        qf_obj = cdir / "quadriflow.obj"
        if not qf_obj.exists():
            qf_in = in_manifest[model]["work30k"]
            qf_jobs.append({
                "model": key,
                "input_obj": qf_in,
                "out_obj": str(qf_obj),
                "target_quads": max(100, budget // 2),
            })

    chunk_size = 22
    for ci in range(0, len(qf_jobs), chunk_size):
        chunk = qf_jobs[ci : ci + chunk_size]
        jobs_json = out_dir / f"qf_jobs_chunk{ci // chunk_size}.json"
        rep_json = out_dir / f"qf_report_chunk{ci // chunk_size}.json"
        jobs_json.write_text(json.dumps({"jobs": chunk, "report_json": str(rep_json)}, indent=2), encoding="utf-8")
        cmd = [
            "orch-res", "run", "blender", "--",
            "timeout", "-s", "KILL", "900",
            "blender", "-b", "--factory-startup", "--python-exit-code", "1",
            "-P", str(REPO_ROOT / "scripts/spikes/rings/blender_baselines.py"),
            "--", "--quadriflow-jobs", str(jobs_json),
        ]
        print(f"[gen-qf] Chunk {ci // chunk_size}: running {len(chunk)} QuadriFlow jobs under orch-res blender...", flush=True)
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=960)
        print(r.stdout[-1500:], flush=True)
        if r.returncode != 0:
            print(f"[gen-qf] Blender exit={r.returncode} stderr={r.stderr[-400:]}", flush=True)

    for case in target_cases:
        model = case["model"]
        budget = int(case["budget"])
        key = f"{model}@{budget}"
        qf_obj = out_dir / "candidates" / f"{model}_b{budget}" / "quadriflow.obj"
        if qf_obj.exists():
            cand_manifest.setdefault(key, {})["quadriflow"] = {"path": str(qf_obj)}

    cm_path.write_text(json.dumps(cand_manifest, indent=2), encoding="utf-8")
    print(f"[gen-qf] Saved {cm_path}", flush=True)
    return cand_manifest


def generate_candidates(out_dir: Path, fymesher_bin: Path, max_workers: int = 2) -> dict[str, Any]:
    generate_arms_non_blender(out_dir, fymesher_bin, max_workers=max_workers)
    return generate_quadriflow(out_dir)


# ----------------------------------------------------------------------------
# Selection rules (TQ1 absolute vs mixed relative+abs vs budget-scaled)
# ----------------------------------------------------------------------------


def _select_rule(
    rows: list[dict[str, Any]],
    *,
    budget: int,
    variant: str,
    use_region_score: bool = True,
    enforce_budget_cap: bool = True,
) -> dict[str, Any]:
    """Apply error-guarded topology selection rule over a model-budget's candidates."""
    # Filter to valid scored candidates
    valid = [
        r for r in rows
        if isinstance(r.get("bench_score", {}).get("mean_vis"), (int, float))
        and isinstance(r.get("bench_score", {}).get("haus_vis"), (int, float))
    ]
    if not valid:
        return {"pick": None, "band_arms": [], "reason": "no_valid_candidates"}

    # Budget cap guard: prevent a fixed-LOD template from cheating a 1.5k budget with 2x the polygons!
    # Allow up to 1.45x budget (matching standard QuadriFlow/rings variance), fallback if empty.
    if enforce_budget_cap:
        in_bud = [r for r in valid if r["v11"]["whole"]["tri_equiv"] <= 1.45 * budget]
        if in_bud:
            valid = in_bud

    # Manifold filter (fallback to all valid if input is broken non-manifold so no arm is manifold)
    manif = [r for r in valid if r["bench_score"].get("manifold") is True]
    pool = manif if manif else valid

    best_mv = min(r["bench_score"]["mean_vis"] for r in pool)
    best_hv = min(r["bench_score"]["haus_vis"] for r in pool)

    def _topo_val(r: dict[str, Any]) -> float:
        if use_region_score:
            return float(r["v11"]["topo_score"])
        return float(r["v11"]["whole"]["topo_score"])

    if variant == "error_only":
        pick = min(pool, key=lambda r: r["bench_score"]["mean_vis"])
        return {"pick": pick["arm"], "band_arms": [pick["arm"]], "best_mv": best_mv, "best_hv": best_hv}
    if variant == "topo_only":
        pick = max(pool, key=_topo_val)
        return {"pick": pick["arm"], "band_arms": [r["arm"] for r in pool], "best_mv": best_mv, "best_hv": best_hv}

    if variant == "tq1_abs":
        # Exact TQ1 in-sample 5k band: best + 0.0010*d, best + 0.035*d
        mv_lim = best_mv + 0.0010
        hv_lim = best_hv + 0.0350
    elif variant == "mixed_3x_abs":
        # TQ1 open question 3 exact formula: max(3*best, best + 0.0008*d)
        mv_lim = max(3.0 * best_mv, best_mv + 0.0008)
        hv_lim = max(3.0 * best_hv, best_hv + 0.0250)
    elif variant == "budget_sqrt":
        # TQ1 open question 1/3 budget-scaled band: sqrt(5000 / B)
        s = math.sqrt(5000.0 / float(budget))
        mv_lim = best_mv + 0.0010 * s
        hv_lim = best_hv + 0.0350 * s
    elif variant == "mixed_budget_sqrt":
        # Hybrid: relative 3x + budget-scaled absolute floor (c=0.0008*sqrt(5000/B))
        s = math.sqrt(5000.0 / float(budget))
        mv_lim = max(3.0 * best_mv, best_mv + 0.0008 * s)
        hv_lim = max(3.0 * best_hv, best_hv + 0.0300 * s)
    elif variant == "budget_linear":
        # Linear-in-1/B (quadratic-in-h) scaling anchored at 5k, capped in [0.25, 3.0]
        s = min(3.0, max(0.25, 5000.0 / float(budget)))
        mv_lim = best_mv + 0.0010 * s
        hv_lim = best_hv + 0.0350 * s
    else:
        raise ValueError(f"unknown variant {variant}")

    in_band = [
        r for r in pool
        if r["bench_score"]["mean_vis"] <= mv_lim + 1e-12
        and r["bench_score"]["haus_vis"] <= hv_lim + 1e-12
    ]
    if not in_band:
        in_band = [min(pool, key=lambda r: r["bench_score"]["mean_vis"])]

    pick = max(in_band, key=_topo_val)
    return {
        "pick": pick["arm"],
        "band_arms": [r["arm"] for r in in_band],
        "mv_lim": round(mv_lim, 6),
        "hv_lim": round(hv_lim, 5),
        "best_mv": round(best_mv, 6),
        "best_hv": round(best_hv, 5),
    }


def rebuild_candidates_manifest_from_disk(out_dir: Path) -> dict[str, dict[str, Any]]:
    """Scan out_dir/candidates/ to build a race-free, complete candidates_manifest.json."""
    cand_manifest: dict[str, dict[str, Any]] = {}
    for case in PRIOR_LABELS:
        model = case["model"]
        budget = int(case["budget"])
        key = f"{model}@{budget}"
        cdir = out_dir / "candidates" / f"{model}_b{budget}"
        arms: dict[str, Any] = {}
        if (cdir / "decimate.obj").is_file():
            arms["decimate"] = {"path": str(cdir / "decimate.obj")}
        rqd_obj = cdir / "remesh_qd_run/quad/lod0_quads_v01.obj"
        if not rqd_obj.is_file() and (cdir / "remesh_qd_run/quad").is_dir():
            alt = sorted((cdir / "remesh_qd_run/quad").glob("*.obj"))
            if alt:
                rqd_obj = alt[0]
        if rqd_obj.is_file():
            arms["remesh_qd"] = {"path": str(rqd_obj)}
        if (cdir / "rings_quad.obj").is_file():
            arms["rings_quad"] = {"path": str(cdir / "rings_quad.obj")}
        if (cdir / "quadriflow.obj").is_file():
            arms["quadriflow"] = {"path": str(cdir / "quadriflow.obj")}
        tpl_obj = cdir / "template.obj"
        tpl_rep = cdir / "template_report.json"
        if tpl_obj.is_file() and tpl_rep.is_file():
            rep_d = json.loads(tpl_rep.read_text(encoding="utf-8"))
            if rep_d.get("accepted"):
                arms["template"] = {
                    "path": str(tpl_obj),
                    "report_path": str(tpl_rep),
                    "stitched": bool(rep_d.get("stitched", False)),
                    "template_id": rep_d.get("template_id"),
                    "template_quads": rep_d.get("stitch_info", {}).get("template_quads") if rep_d.get("stitched") else None,
                }
        cand_manifest[key] = arms
    (out_dir / "candidates_manifest.json").write_text(json.dumps(cand_manifest, indent=2), encoding="utf-8")
    return cand_manifest


def score_and_evaluate(
    out_dir: Path,
    fymesher_bin: Path,
    models_filter: set[str] | None = None,
) -> dict[str, Any]:
    in_manifest = json.loads((out_dir / "inputs_manifest.json").read_text(encoding="utf-8"))
    cand_manifest = rebuild_candidates_manifest_from_disk(out_dir)
    cache_dir = out_dir / "score_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    rings_dir = str(REPO_ROOT / "scripts/spikes/rings")
    if rings_dir not in sys.path:
        sys.path.insert(0, rings_dir)
    import landmarks_gt as rgt  # type: ignore

    gt_all = rgt.build_all_gt()
    gt_models = {"synth_face", "lincoln_mask", "helen_bust", "nerdy_bear", "armadillo", "spar3d_fox", "crane_spot"}

    # Score per model (cached to score_cache/<model>.json so batches resume cleanly & never hit 900s!)
    cases_by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in PRIOR_LABELS:
        cases_by_model[case["model"]].append(case)

    target_models = [m for m in in_manifest.keys() if (models_filter is None or m in models_filter)]
    for name in target_models:
        cfile = cache_dir / f"{name}.json"
        if cfile.is_file():
            print(f"[score] Cache hit for {name}", flush=True)
            continue
        entry = in_manifest[name]
        print(f"[score] Analyzing input {name} (v1.1)...", flush=True)
        inp = analyze_input_v11(entry["in_obj"], fymesher_bin=fymesher_bin, detect_landmarks=True)
        mmeta = {
            "analysis_s": inp.analysis_seconds,
            "aniso_mean": inp.aniso_mean,
            "feature_len_d": round(float(inp.features["total_len"]), 4),
            "is_symmetric": inp.symmetry["is_symmetric"],
            "sym_sigma_ratio": inp.symmetry["sigma_ratio"],
            "sym_reject": inp.symmetry["reject_reason"],
            "n_tube_stations": len(inp.tube_stations),
            "landmarks_source": inp.landmarks_source,
            "n_landmarks": len(inp.landmarks),
            "landmarks_declined": inp.landmarks_declined,
        }
        print(
            f"  in={inp.analysis_seconds:.2f}s feat={mmeta['feature_len_d']:.2f}d "
            f"sym={inp.symmetry['is_symmetric']} tubes={len(inp.tube_stations)} "
            f"lm={len(inp.landmarks)}({inp.landmarks_source})",
            flush=True,
        )

        ref_path = Path(entry["ref_path"])
        if ref_path.suffix.lower() not in (".obj", ".glb", ".gltf"):
            ref_path = Path(entry["in_obj"])

        spurious_chk = None
        if name in gt_models:
            key5k = f"{name}@5000"
            rq_info = cand_manifest.get(key5k, {}).get("rings_quad")
            if rq_info:
                res_rq = score_mesh_v11(rq_info["path"], inp)
                c3 = res_rq["components"]["landmark_loops"]
                gt_lms = gt_all[name]["landmarks"]
                gt_c = np.asarray(gt_all[name]["center"], dtype=np.float64)
                gt_d = float(gt_all[name]["diag"])
                enc_gt = 0
                enc_spur = 0
                if c3["applicable"]:
                    for lm, hit in zip(inp.landmarks, c3.get("per_landmark", [])):
                        if not hit["encircled"]:
                            continue
                        pw = np.asarray(lm["pos_world"], dtype=np.float64)
                        pn_gt = (pw - gt_c) / gt_d
                        is_gt = any(
                            float(np.linalg.norm(pn_gt - np.asarray(g["pos_norm"]))) <= 0.075 and g["kind"] == lm["kind"]
                            for g in gt_lms
                        )
                        if is_gt:
                            enc_gt += 1
                        else:
                            enc_spur += 1
                spurious_chk = {
                    "v11_c3_score": c3["score"],
                    "v11_c3_status": c3.get("status"),
                    "n_landmarks": c3["n_landmarks"],
                    "encircled_gt": enc_gt,
                    "encircled_spurious": enc_spur,
                }

        scored_cases: dict[str, list[dict[str, Any]]] = {}
        for case in cases_by_model[name]:
            budget = int(case["budget"])
            key = f"{name}@{budget}"
            arms_dict = cand_manifest.get(key, {})
            arm_rows: list[dict[str, Any]] = []
            for arm_name, ainfo in sorted(arms_dict.items()):
                cand_p = Path(ainfo["path"])
                cand_pm = load_poly_mesh(cand_p, weld=True)
                fmask = None
                if arm_name == "template" and ainfo.get("stitched"):
                    fmask = extract_stitched_template_mask(
                        cand_pm,
                        template_quads=ainfo.get("template_quads"),
                        report_path=ainfo.get("report_path"),
                        obj_path=cand_p,
                    )
                ts = score_mesh_v11(cand_pm, inp, face_mask=fmask)
                bs = _run_bench_score(fymesher_bin, ref_path, cand_p, samples=100000)
                arm_rows.append({
                    "model": name,
                    "budget": budget,
                    "arm": arm_name,
                    "path": str(cand_p),
                    "stitched": bool(ainfo.get("stitched", False)),
                    "v11": _compact_v11(ts),
                    "bench_score": bs,
                })
            scored_cases[key] = arm_rows
            print(f"  [scored] {key:24s}: {len(arm_rows)} arms", flush=True)

        cfile.write_text(
            json.dumps({"model": name, "meta": mmeta, "spurious_check": spurious_chk, "cases": scored_cases}, indent=2),
            encoding="utf-8",
        )

    # Assemble complete evaluation from all cached models (if all 18 exist, else partial)
    model_meta: dict[str, Any] = {}
    spurious_reward_check: dict[str, Any] = {}
    all_scored_arms: dict[str, list[dict[str, Any]]] = {}
    for name in in_manifest.keys():
        cfile = cache_dir / f"{name}.json"
        if not cfile.is_file():
            continue
        cd = json.loads(cfile.read_text(encoding="utf-8"))
        model_meta[name] = cd["meta"]
        if cd.get("spurious_check") is not None:
            spurious_reward_check[name] = cd["spurious_check"]
        all_scored_arms.update(cd["cases"])

    case_results: list[dict[str, Any]] = []
    rule_variants = ["tq1_abs", "mixed_3x_abs", "budget_sqrt", "mixed_budget_sqrt", "budget_linear", "error_only", "topo_only"]

    for case in PRIOR_LABELS:
        model = case["model"]
        budget = int(case["budget"])
        key = f"{model}@{budget}"
        if key not in all_scored_arms:
            continue
        arm_rows = all_scored_arms[key]
        picks = {v: _select_rule(arm_rows, budget=budget, variant=v, use_region_score=True) for v in rule_variants}
        picks_whole = {v: _select_rule(arm_rows, budget=budget, variant=v, use_region_score=False) for v in ("tq1_abs", "mixed_3x_abs", "budget_sqrt", "mixed_budget_sqrt")}

        prior = case["prior_arm"]
        avail_arms = [r["arm"] for r in arm_rows]
        case_rec = {
            "key": key,
            "model": model,
            "budget": budget,
            "in_sample": case["in_sample"],
            "is_new_model": OOS_MODELS[model]["is_new_model"],
            "prior_arm": prior,
            "prior_available": prior in avail_arms,
            "rationale": case["rationale"],
            "available_arms": avail_arms,
            "picks": picks,
            "picks_whole_unmasked": picks_whole,
            "agree": {v: (picks[v]["pick"] == prior) for v in rule_variants},
            "arms": arm_rows,
        }
        case_results.append(case_rec)
        print(
            f"[eval] {key:24s} ({'IN ' if case['in_sample'] else 'OOS'}) prior={prior:10s} | "
            f"tq1={str(picks['tq1_abs']['pick']):10s} mix={str(picks['mixed_3x_abs']['pick']):10s} "
            f"bsq={str(picks['budget_sqrt']['pick']):10s} hyb={str(picks['mixed_budget_sqrt']['pick']):10s}",
            flush=True,
        )

    # Aggregate accuracy tables cleanly split by IN-SAMPLE vs OUT-OF-SAMPLE (and OOS sub-splits!)
    def _agg(subset: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(subset)
        out_a: dict[str, Any] = {"n": n}
        for v in rule_variants:
            hits = sum(1 for c in subset if c["agree"][v])
            hits_avail = sum(1 for c in subset if c["prior_available"] and c["agree"][v])
            n_avail = sum(1 for c in subset if c["prior_available"])
            out_a[v] = {
                "hits": hits, "n": n, "rate": round(hits / max(n, 1), 4),
                "hits_where_prior_avail": hits_avail, "n_avail": n_avail,
                "rate_avail": round(hits_avail / max(n_avail, 1), 4),
            }
        return out_a

    in_sample_cases = [c for c in case_results if c["in_sample"]]
    oos_all = [c for c in case_results if not c["in_sample"]]
    oos_budget_shift = [c for c in oos_all if not c["is_new_model"]]
    oos_new_models = [c for c in oos_all if c["is_new_model"]]

    summary = {
        "in_sample_5k": _agg(in_sample_cases),
        "oos_all": _agg(oos_all),
        "oos_budget_shift_1k5_20k": _agg(oos_budget_shift),
        "oos_new_models": _agg(oos_new_models),
    }

    payload = {
        "summary": summary,
        "spurious_reward_check": spurious_reward_check,
        "model_meta": model_meta,
        "cases": case_results,
    }
    out_json = out_dir / "oos_results_v11.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===", flush=True)
    for split, sdata in summary.items():
        line = f"  {split:26s} (n={sdata['n']:2d}): " + " | ".join(
            f"{v}={sdata[v]['hits']}/{sdata[v]['n']} ({sdata[v]['rate']*100:.0f}%)"
            for v in ("tq1_abs", "mixed_3x_abs", "budget_sqrt", "mixed_budget_sqrt", "error_only", "topo_only")
        )
        print(line, flush=True)
    print(f"Saved {out_json}", flush=True)
    return payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="FYM-TQ2 out-of-sample runner.")
    ap.add_argument("--phase", choices=("prep", "gen", "gen-arms", "gen-qf", "score", "all"), required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--fymesher-bin", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--models", type=str, default=None, help="Optional comma-separated model subset for gen-arms/gen-qf")
    args = ap.parse_args(argv)

    mfilter = {m.strip() for m in args.models.split(",") if m.strip()} if args.models else None
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.phase in ("prep", "all"):
        prepare_inputs(args.out_dir, args.fymesher_bin)
    if args.phase in ("gen", "all"):
        generate_candidates(args.out_dir, args.fymesher_bin, max_workers=min(2, args.workers))
    if args.phase == "gen-arms":
        generate_arms_non_blender(args.out_dir, args.fymesher_bin, max_workers=min(2, args.workers), models_filter=mfilter)
    if args.phase == "gen-qf":
        generate_quadriflow(args.out_dir, models_filter=mfilter)
    if args.phase in ("score", "all"):
        score_and_evaluate(args.out_dir, args.fymesher_bin, models_filter=mfilter)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
