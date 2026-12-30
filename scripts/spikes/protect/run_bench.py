#!/usr/bin/env python3
"""FYM-X1 full benchmark & ablation runner (15 models x 3 budgets = 45 cells).

Models (PUBLIC / SYNTHETIC only, ~/.cache/fymesher-bench READ-ONLY):
  - 10 beat-Blender public models (including CAD clamp `t10k-1483721-gopro-longboard-clamp`)
  - 3 noisy synthetic CAD-like shapes from `scripts/spikes/structure/gen_testset.py` (r2, 0.2% noise)
  - 2 extra organic negatives (`stanford-bunny`, `arena-nerdy-bear`)

Arms:
  - Stored references (for the 10 beat-Blender models): `bb_best_single`, `bb_oracle`, `l07_sil_creases`,
    `bl_collapse` (stored + lowest-budget fresh mesh for structure metrics & sheets), `bl_planar` (same)
  - Fresh runs on all 45 cells: `plain_qem` (`game:qem_zero_crease`), `prot_a`, `prot_b`, `prot_c`,
    `prot_d`, `prot_e`, `prot_all`
  - Fresh Blender `bl_collapse` & `bl_planar` on the 5 new models (all 3 budgets) + lowest budget of the 10 beat-Blender models

Every subprocess runs under `nice -n 10 timeout -s KILL 900 prlimit --as=12000000000`, at most 2 in parallel.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PROTECT_DIR = Path(__file__).resolve().parent
REPO_ROOT = PROTECT_DIR.parents[2]
STRUCT_DIR = REPO_ROOT / "scripts/spikes/structure"
for d in (str(PROTECT_DIR), str(STRUCT_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)

import gen_testset as GT  # noqa: E402
from detect import detect_structure, summary_json_safe  # noqa: E402
from mesh_io import (  # noqa: E402
    find_fymesher_bin,
    load_mesh_and_visibility,
    parse_obj_fast,
    run_bench_score,
    run_fymesher_recipe,
    write_obj_fast,
)
from metrics import ReferenceStructureContext, evaluate_structure_metrics  # noqa: E402
from policy import PolicyConfig, QEM_ZERO_CREASE_RECIPE, run_protected_decimation  # noqa: E402

BENCH_CACHE = Path.home() / ".cache/fymesher-bench"
BEAT_BLENDER_CSV = REPO_ROOT / "out/beat_blender_v01/scores.csv"
R4B_CSV = REPO_ROOT / "out/FYM-R4b_v01/results.csv"
DEFAULT_OUT_DIR = REPO_ROOT / "out/protect_v01"

# 10 beat-Blender models (exact names, paths, budgets, and camera views for sheets)
BEAT_BLENDER_MODELS: list[dict[str, Any]] = [
    {"id": "ph-portable-generator",              "cls": "hard-surface",      "rel": "raw/ph-portable-generator/portable_generator_1k.gltf",      "budgets": [6605, 1321, 300],  "rot": (90, 0, 0), "az": 38, "el": 22},
    {"id": "crane-sdcc-building",                "cls": "hard-surface",      "rel": "raw/crane-sdcc-building/building.obj",                       "budgets": [9874, 1975, 395],  "rot": (0, 0, 0),  "az": 38, "el": 24},
    {"id": "ph-rusted-wheel-rim-01",             "cls": "hard-surface",      "rel": "raw/ph-rusted-wheel-rim-01/rusted_wheel_rim_01_1k.gltf",    "budgets": [4110, 822, 300],   "rot": (90, 0, 0), "az": 35, "el": 22},
    {"id": "ph-dead-tree-trunk",                 "cls": "photoscan",         "rel": "raw/ph-dead-tree-trunk/dead_tree_trunk_1k.gltf",            "budgets": [25450, 5090, 1018],"rot": (90, 0, 0), "az": 35, "el": 20},
    {"id": "si-helen-keller-bust",               "cls": "photoscan",         "rel": "raw/si-helen-keller-bust/HK_NPG_75_16-150k-4096.glb",       "budgets": [37500, 7500, 1500],"rot": (90, 0, 0), "az": 25, "el": 15},
    {"id": "crane-blub",                         "cls": "organic",           "rel": "raw/crane-blub/blub_triangulated.obj",                       "budgets": [3552, 710, 300],   "rot": (90, 0, 0), "az": 42, "el": 18},
    {"id": "arena-trellis-sweatshirt",           "cls": "organic",           "rel": "raw/arena-trellis-sweatshirt/a_sweatshirt.glb",              "budgets": [12700, 2540, 508], "rot": (90, 0, 0), "az": 30, "el": 18},
    {"id": "ph-anthurium-botany-01",             "cls": "thin-sheet",        "rel": "raw/ph-anthurium-botany-01/anthurium_botany_01_1k.gltf",    "budgets": [16788, 3358, 672], "rot": (90, 0, 0), "az": 38, "el": 22},
    {"id": "khr-flight-helmet",                  "cls": "multi-part-hidden", "rel": "raw/khr-flight-helmet/FlightHelmet.gltf",                    "budgets": [23680, 4736, 947], "rot": (90, 0, 0), "az": 32, "el": 18},
    {"id": "t10k-1483721-gopro-longboard-clamp", "cls": "cad",               "rel": "converted/t10k-1483721-gopro-longboard-clamp.obj",         "budgets": [11858, 2372, 474], "rot": (0, 0, 0),  "az": 38, "el": 28},
]

SYNTHETIC_MODELS: list[dict[str, Any]] = [
    {"id": "syn-box-boss-r2",    "cls": "syn-cad", "syn_name": "box_boss",    "rounding": 2, "rot": (0, 0, 0), "az": 38, "el": 26},
    {"id": "syn-l-extrusion-r2", "cls": "syn-cad", "syn_name": "l_extrusion", "rounding": 2, "rot": (0, 0, 0), "az": 38, "el": 26},
    {"id": "syn-fillet-box-r2",  "cls": "syn-cad", "syn_name": "fillet_box",  "rounding": 2, "rot": (0, 0, 0), "az": 38, "el": 26},
]

ORGANIC_NEG_MODELS: list[dict[str, Any]] = [
    {"id": "stanford-bunny",   "cls": "organic-neg", "rel": "converted/stanford-bunny.obj",                                                  "rot": (90, 0, 0), "az": 32, "el": 18},
    {"id": "arena-nerdy-bear", "cls": "organic-neg", "rel": "raw/arena-instantmesh-nerdy-bear/a_nerdy_bear_wearing_glasses_and_a_bowtie.glb", "rot": (90, 0, 0), "az": 210, "el": 18},
]

ALL_MODELS = BEAT_BLENDER_MODELS + SYNTHETIC_MODELS + ORGANIC_NEG_MODELS
POLICY_ARMS = ("plain", "a", "b", "c", "d", "e", "all")


def _budgets_for_faces(nf: int) -> list[int]:
    return [max(300, int(round(0.25 * nf))), max(300, int(round(0.05 * nf))), max(300, int(round(0.01 * nf)))]


def _prepare_model(cli: Path, spec: dict[str, Any], scratch: Path) -> dict[str, Any]:
    """Ensure welded reference OBJ, visibility scores, budgets, and cached structure detection exist."""
    mid = spec["id"]
    mdir = scratch / "models" / mid
    mdir.mkdir(parents=True, exist_ok=True)
    ref_obj = mdir / "ref_welded.obj"
    vis_npy = mdir / "vis.npy"
    det_pkl = mdir / "det.pkl"
    meta_json = mdir / "meta.json"

    if ref_obj.is_file() and vis_npy.is_file() and det_pkl.is_file() and meta_json.is_file():
        meta = json.loads(meta_json.read_text(encoding="utf-8"))
        return meta

    if "syn_name" in spec:
        raw_obj = mdir / "syn_raw.obj"
        if not raw_obj.is_file():
            V_s, F_s, gt = GT.build(spec["syn_name"], spec["rounding"], n=161, noise=0.002)
            write_obj_fast(raw_obj, V_s, F_s)
            (mdir / "syn_gt.json").write_text(json.dumps(gt), encoding="utf-8")
        src_path = raw_obj
    else:
        src_path = BENCH_CACHE / spec["rel"]
        if not src_path.is_file():
            raise FileNotFoundError(f"missing bench model: {src_path}")

    V, F, vis, _ = load_mesh_and_visibility(cli, src_path, mdir / "load_vis", vis_dirs=32)
    write_obj_fast(ref_obj, V, F)
    np.save(vis_npy, vis)

    det = detect_structure(V, F, vis_scores=vis, enable_symmetry=True, enable_repeat=True, enable_rings=False)
    with open(det_pkl, "wb") as fh:
        pickle.dump(det, fh)

    budgets = spec.get("budgets") or _budgets_for_faces(len(F))
    meta = {
        "id": mid,
        "cls": spec["cls"],
        "src_path": str(src_path),
        "ref_obj": str(ref_obj),
        "vis_npy": str(vis_npy),
        "det_pkl": str(det_pkl),
        "input_verts": len(V),
        "input_faces": len(F),
        "budgets": [int(b) for b in budgets],
        "rot": list(spec.get("rot", (0, 0, 0))),
        "az": float(spec.get("az", 35.0)),
        "el": float(spec.get("el", 22.0)),
        "structure": summary_json_safe(det),
    }
    meta_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _load_stored_references() -> dict[tuple[str, int], dict[str, dict[str, Any]]]:
    """Load stored beat-Blender & R4b L07 scores keyed by `(model_id, budget)`."""
    refs: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}

    if BEAT_BLENDER_CSV.is_file():
        with open(BEAT_BLENDER_CSV, "r", encoding="utf-8") as fh:
            lines = [ln for ln in fh if not ln.startswith("#")]
        by_cell: dict[tuple[str, int], list[dict[str, Any]]] = {}
        for r in csv.DictReader(lines):
            key = (r["item"], int(r["budget"]))
            by_cell.setdefault(key, []).append(r)

        def _row_to_rec(r: dict[str, Any], arm_name: str) -> dict[str, Any]:
            ok = r.get("status") == "ok" and r.get("mean_vis", "") not in ("", "None")
            return {
                "arm": arm_name,
                "source_arm": r["arm"],
                "ok": ok,
                "tris_out": int(float(r["tris_out"])) if r.get("tris_out") else 0,
                "mean_vis": float(r["mean_vis"]) if ok else None,
                "haus_vis": float(r["haus_vis"]) if ok else None,
                "sil_iou_min": float(r["sil_iou_min"]) if ok else None,
                "normal_dev_vis_deg": float(r["normal_dev_vis_deg"]) if ok else None,
                "boundary_edges": int(float(r["boundary_edges"])) if r.get("boundary_edges") else None,
                "sliver_area_share": float(r["sliver_area_share"]) if r.get("sliver_area_share") else None,
                "hidden_area_share": float(r["hidden_area_share"]) if r.get("hidden_area_share") else None,
                "wall_s": float(r["wall_s"]) if r.get("wall_s") else None,
                "stored": True,
            }

        for key, rows in by_cell.items():
            bud = key[1]
            amap = {r["arm"]: r for r in rows}
            cell_refs = refs.setdefault(key, {})
            for src_arm, alias in (
                ("recipe:recipes/game/qem_zero_crease.json", "stored_qem_zero_crease"),
                ("recipe:recipes/game/qem_open_boundary.json", "bb_best_single"),
                ("bl_collapse", "stored_bl_collapse"),
                ("bl_planar", "stored_bl_planar"),
            ):
                if src_arm in amap:
                    cell_refs[alias] = _row_to_rec(amap[src_arm], alias)
            # Beat-Blender per-cell oracle among usable ours (status=ok, tris <= 1.02*budget, rank by sqrt(mv*hv))
            ours_usable = [
                r for r in rows
                if not r["arm"].startswith("bl_")
                and r.get("status") == "ok"
                and r.get("mean_vis", "") not in ("", "None")
                and int(float(r["tris_out"])) <= int(round(1.02 * bud))
            ]
            if ours_usable:
                ours_usable.sort(key=lambda r: (float(r["mean_vis"]) * max(float(r["haus_vis"]), 1e-9)) ** 0.5)
                cell_refs["bb_oracle"] = _row_to_rec(ours_usable[0], "bb_oracle")

    if R4B_CSV.is_file():
        with open(R4B_CSV, "r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r.get("arm") == "l07_sil_creases_k15":
                    key = (r["model"], int(r["budget"]))
                    ok = r.get("status") == "ok" and r.get("mean_vis", "") not in ("", "None")
                    refs.setdefault(key, {})["l07_sil_creases"] = {
                        "arm": "l07_sil_creases",
                        "source_arm": r["arm"],
                        "ok": ok,
                        "tris_out": int(float(r["tris_out"])) if r.get("tris_out") else 0,
                        "mean_vis": float(r["mean_vis"]) if ok else None,
                        "haus_vis": float(r["haus_vis"]) if ok else None,
                        "sil_iou_min": float(r["sil_iou_min"]) if ok else None,
                        "normal_dev_vis_deg": float(r["normal_dev_vis_deg"]) if ok else None,
                        "boundary_edges": int(float(r["boundary_edges"])) if r.get("boundary_edges") else None,
                        "sliver_area_share": float(r["sliver_area_share"]) if r.get("sliver_area_share") else None,
                        "hidden_area_share": float(r["hidden_area_share"]) if r.get("hidden_area_share") else None,
                        "wall_s": float(r["wall_s"]) if r.get("wall_s") else None,
                        "stored": True,
                    }
    return refs


def _policy_would_activate(policy_name: str, det: dict[str, Any]) -> bool:
    cov = det["coverage"]
    if policy_name == "plain":
        return True
    if policy_name == "a":
        return cov["n_planes"] > 0 and float(cov["planar_area_share"]) >= 0.03
    if policy_name == "b":
        return (cov["n_cylinders"] + cov["n_cones"] + cov["n_revolves"]) > 0
    if policy_name == "c":
        return (cov["n_rim_circles"] + cov["n_fillets"]) > 0
    if policy_name == "d":
        return cov["n_sym_planes"] > 0
    if policy_name == "e":
        return cov["n_repeat_groups"] > 0
    if policy_name == "all":
        return True  # Always execute prot_all end-to-end (including organic negatives!)
    return True


def _extract_bs_fields(bs: dict[str, Any]) -> dict[str, Any]:
    if not bs.get("ok"):
        return {"ok": False, "error": bs.get("error", "bench_score_failed")}
    m = bs.get("metrics", bs)
    return {
        "ok": True,
        "tris_out": int(bs.get("candidate_faces", m.get("faces_out", 0))),
        "mean_vis": round(float(m["mean_vis"]), 6) if m.get("mean_vis") is not None else None,
        "haus_vis": round(float(m["haus_vis"]), 6) if m.get("haus_vis") is not None else None,
        "sil_iou_min": round(float(m["sil_iou_min"]), 5) if m.get("sil_iou_min") is not None else None,
        "sil_iou_mean": round(float(m["sil_iou_mean"]), 5) if m.get("sil_iou_mean") is not None else None,
        "normal_dev_vis_deg": round(float(m["normal_dev_vis_deg"]), 3) if m.get("normal_dev_vis_deg") is not None else None,
        "boundary_edges": int(m["boundary_edges"]) if m.get("boundary_edges") is not None else None,
        "sliver_area_share": round(float(m["sliver_area_share"]), 5) if m.get("sliver_area_share") is not None else None,
        "hidden_area_share": round(float(m["hidden_area_share"]), 5) if m.get("hidden_area_share") is not None else None,
    }


def _run_model_policies(
    cli: Path,
    meta: dict[str, Any],
    scratch: Path,
    samples: int,
    resume: bool,
) -> list[dict[str, Any]]:
    """Run plain + ablations (a, b, c, d, e, all) for all 3 budgets of one model."""
    mid = meta["id"]
    ref_obj = Path(meta["ref_obj"])
    V_ref, F_ref = parse_obj_fast(ref_obj)
    vis = np.load(meta["vis_npy"])
    with open(meta["det_pkl"], "rb") as fh:
        det = pickle.load(fh)
    ctx = ReferenceStructureContext(V_ref, F_ref, det)

    rows: list[dict[str, Any]] = []
    for b_idx, budget in enumerate(meta["budgets"]):
        b_tag = f"b{b_idx}_{budget}"
        cell_dir = scratch / "runs" / mid / b_tag
        cell_dir.mkdir(parents=True, exist_ok=True)
        plain_row: dict[str, Any] | None = None

        for pname in POLICY_ARMS:
            arm_id = "plain_qem" if pname == "plain" else f"prot_{pname}"
            out_obj = cell_dir / f"{arm_id}.obj"
            res_json = cell_dir / f"{arm_id}.json"

            if resume and res_json.is_file() and (out_obj.is_file() or pname not in ("plain", "all")):
                try:
                    cached = json.loads(res_json.read_text(encoding="utf-8"))
                    if cached.get("ok"):
                        if pname == "plain":
                            plain_row = cached
                        rows.append(cached)
                        continue
                except Exception:
                    pass

            # Exact no-op short-circuit for single-policy ablations when that structure is absent (always run plain & all!)
            if pname not in ("plain", "all") and not _policy_would_activate(pname, det) and plain_row is not None:
                row = dict(plain_row)
                row["arm"] = arm_id
                row["mode"] = "noop_matches_plain"
                row["wall_s"] = 0.0
                res_json.write_text(json.dumps(row, indent=2), encoding="utf-8")
                rows.append(row)
                continue

            t0 = time.monotonic()
            cfg = PolicyConfig.from_name(pname)
            work_sub = cell_dir / f"work_{arm_id}"
            try:
                Vo, Fo, rep = run_protected_decimation(
                    cli, V_ref, F_ref, budget, cfg, work_sub,
                    vis_scores=vis, det=det,
                )
                write_obj_fast(out_obj, Vo, Fo)
                wall_s = round(time.monotonic() - t0, 3)
                # Score vs ref_welded.obj (exact same welded mesh input as beat-Blender!)
                bs = run_bench_score(cli, ref_obj, out_obj, samples=samples, seed=1)
                bf = _extract_bs_fields(bs)
                sm = evaluate_structure_metrics(ctx, Vo, Fo)
                row = {
                    "model": mid,
                    "cls": meta["cls"],
                    "input_tris": meta["input_faces"],
                    "budget_idx": b_idx,
                    "budget": budget,
                    "arm": arm_id,
                    "mode": rep.get("mode", ""),
                    "wall_s": wall_s,
                    "mesh_path": str(out_obj),
                    "stored": False,
                    **bf,
                    **sm,
                }
                if not row.get("tris_out"):
                    row["tris_out"] = len(Fo)
            except Exception as exc:
                row = {
                    "model": mid,
                    "cls": meta["cls"],
                    "input_tris": meta["input_faces"],
                    "budget_idx": b_idx,
                    "budget": budget,
                    "arm": arm_id,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "wall_s": round(time.monotonic() - t0, 3),
                }
            res_json.write_text(json.dumps(row, indent=2), encoding="utf-8")
            if pname == "plain" and row.get("ok"):
                plain_row = row
            rows.append(row)
    return rows


def _run_blender_baselines(
    cli: Path,
    metas: list[dict[str, Any]],
    scratch: Path,
    samples: int,
    resume: bool,
) -> list[dict[str, Any]]:
    """Run Blender Collapse + Planar in ONE batched `orch-res run blender` lease:
    - all 3 budgets for the 5 non-beat-Blender models (3 synthetic + 2 organic negatives)
    - lowest budget (b2) for the 10 beat-Blender models (for structure metrics & contact sheets!)"""
    bb_ids = {m["id"] for m in BEAT_BLENDER_MODELS}
    jobs: list[dict[str, Any]] = []
    job_meta: list[tuple[dict[str, Any], int, int, str, Path]] = []

    for meta in metas:
        mid = meta["id"]
        is_bb = mid in bb_ids
        for b_idx, budget in enumerate(meta["budgets"]):
            if is_bb and b_idx != 2:
                continue  # Reuse stored beat-Blender numbers for b0/b1; generate mesh at lowest budget b2 for sheets+struct!
            cell_dir = scratch / "runs" / mid / f"b{b_idx}_{budget}"
            cell_dir.mkdir(parents=True, exist_ok=True)
            for arm in ("bl_collapse", "bl_planar"):
                # Skip bl_planar on 150k bust where it historically timed out in beat-Blender
                if arm == "bl_planar" and mid == "si-helen-keller-bust":
                    continue
                out_obj = cell_dir / f"{arm}.obj"
                jobs.append({
                    "id": f"{mid}_b{b_idx}_{arm}",
                    "mesh": meta["ref_obj"],
                    "arm": arm,
                    "budget": budget,
                    "out": str(out_obj),
                    "resume": resume,
                })
                job_meta.append((meta, b_idx, budget, arm, out_obj))

    if jobs:
        jobs_json = scratch / "blender_jobs.json"
        res_json = scratch / "blender_jobs.results.json"
        jobs_json.write_text(json.dumps(jobs, indent=2), encoding="utf-8")
        cmd = [
            "orch-res", "run", "blender", "--",
            "timeout", "-s", "KILL", "900",
            "blender", "-b", "--factory-startup",
            "-P", str(PROTECT_DIR / "blender_batch.py"),
            "--", str(jobs_json), str(res_json),
        ]
        print(f"[blender] launching batch of {len(jobs)} jobs...", flush=True)
        p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True)
        print(f"[blender] exit={p.returncode} {p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ''}", flush=True)
        if p.returncode != 0:
            print(f"[blender] stderr tail: {p.stderr[-500:]}", file=sys.stderr, flush=True)

    # Score all generated Blender meshes (bench-score + all 6 structure metrics!)
    bl_rows: list[dict[str, Any]] = []
    ctx_cache: dict[str, ReferenceStructureContext] = {}

    def _score_one(item: tuple[dict[str, Any], int, int, str, Path]) -> dict[str, Any]:
        meta, b_idx, budget, arm, out_obj = item
        mid = meta["id"]
        score_cache = out_obj.with_suffix(".score.json")
        if resume and score_cache.is_file():
            try:
                c = json.loads(score_cache.read_text(encoding="utf-8"))
                if c.get("ok"):
                    return c
            except Exception:
                pass
        if not out_obj.is_file():
            return {"model": mid, "cls": meta["cls"], "input_tris": meta["input_faces"], "budget_idx": b_idx, "budget": budget, "arm": arm, "ok": False, "error": "missing_blender_obj"}
        Vo, Fo = parse_obj_fast(out_obj)
        if len(Fo) == 0:
            return {"model": mid, "cls": meta["cls"], "input_tris": meta["input_faces"], "budget_idx": b_idx, "budget": budget, "arm": arm, "ok": False, "error": "empty_blender_obj"}
        bs = run_bench_score(cli, meta["ref_obj"], out_obj, samples=samples, seed=1)
        bf = _extract_bs_fields(bs)
        ctx = ctx_cache.get(mid)
        if ctx is None:
            Vr, Fr = parse_obj_fast(meta["ref_obj"])
            with open(meta["det_pkl"], "rb") as fh:
                det = pickle.load(fh)
            ctx = ReferenceStructureContext(Vr, Fr, det)
            ctx_cache[mid] = ctx
        sm = evaluate_structure_metrics(ctx, Vo, Fo)
        row = {
            "model": mid,
            "cls": meta["cls"],
            "input_tris": meta["input_faces"],
            "budget_idx": b_idx,
            "budget": budget,
            "arm": arm,
            "mode": "blender_fresh",
            "mesh_path": str(out_obj),
            "stored": False,
            **bf,
            **sm,
        }
        if not row.get("tris_out"):
            row["tris_out"] = len(Fo)
        score_cache.write_text(json.dumps(row, indent=2), encoding="utf-8")
        return row

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        for r in ex.map(_score_one, job_meta):
            bl_rows.append(r)
    return bl_rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="FYM-X1 15-model benchmark & policy ablation runner.")
    ap.add_argument("--fymesher-bin", type=Path, default=None)
    ap.add_argument("--scratch", type=Path, default=Path(os.environ.get("TMPDIR", "/tmp")) / "protect_bench")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--samples", type=int, default=200_000)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", default="", help="Comma-separated subset of model IDs")
    ap.add_argument("--detect-only", action="store_true", help="Only run structure detection & print coverage table")
    ap.add_argument("--skip-blender", action="store_true")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv)

    cli = find_fymesher_bin(a.fymesher_bin)
    a.scratch.mkdir(parents=True, exist_ok=True)
    a.out_dir.mkdir(parents=True, exist_ok=True)

    only_set = {x.strip() for x in a.only.split(",") if x.strip()} if a.only else None
    specs = [m for m in ALL_MODELS if only_set is None or m["id"] in only_set]

    print(f"=== Step 1: Preparing & detecting partial structure on {len(specs)} models ===", flush=True)
    metas: list[dict[str, Any]] = []
    for sp in specs:
        t0 = time.monotonic()
        meta = _prepare_model(cli, sp, a.scratch)
        metas.append(meta)
        cov = meta["structure"]["coverage"]
        print(
            f"  {meta['id']:36s} ({meta['cls']:17s}) F={meta['input_faces']:7d} noisy={str(meta['structure']['is_noisy']):5s} "
            f"| tot={100*cov['total_labeled_area_share']:5.1f}% (pl={100*cov['planar_area_share']:4.1f}%/{cov['n_planes']} "
            f"cyl={100*cov['cyl_cone_sphere_area_share']:4.1f}%/{cov['n_cylinders']} "
            f"rev={100*cov['revolve_area_share']:4.1f}%/{cov['n_revolves']} "
            f"fil={100*cov['fillet_area_share']:4.1f}%/{cov['n_fillets']} "
            f"rep={100*cov['repeat_area_share']:4.1f}%/{cov['n_repeat_groups']}g) "
            f"rim={cov['n_rim_circles']} sym={cov['n_sym_planes']} [{time.monotonic()-t0:.1f}s]",
            flush=True,
        )

    cov_path = a.out_dir / "coverage_summary.json"
    cov_path.write_text(json.dumps(metas, indent=2), encoding="utf-8")
    if a.detect_only:
        print(f"Saved detection summary -> {cov_path}")
        return 0

    print(f"=== Step 2: Running policies {POLICY_ARMS} ({len(metas)*3} cells, workers={min(2, a.workers)}) ===", flush=True)
    all_rows: list[dict[str, Any]] = []
    max_w = max(1, min(2, int(a.workers)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_w) as ex:
        futs = {ex.submit(_run_model_policies, cli, m, a.scratch, a.samples, a.resume): m["id"] for m in metas}
        for fut in concurrent.futures.as_completed(futs):
            mid = futs[fut]
            mrows = fut.result()
            all_rows.extend(mrows)
            ok_n = sum(1 for r in mrows if r.get("ok"))
            print(f"  [done] {mid:36s}: {ok_n}/{len(mrows)} runs ok", flush=True)

    # Step 3: Blender baselines
    if not a.skip_blender:
        print("=== Step 3: Running Blender collapse/planar baselines ===", flush=True)
        bl_rows = _run_blender_baselines(cli, metas, a.scratch, a.samples, a.resume)
        all_rows.extend(bl_rows)

    # Step 4: Merge stored beat-Blender & R4b L07 references
    stored_refs = _load_stored_references()
    for meta in metas:
        mid = meta["id"]
        for b_idx, budget in enumerate(meta["budgets"]):
            refs_cell = stored_refs.get((mid, budget), {})
            for alias, rec in refs_cell.items():
                all_rows.append({
                    "model": mid,
                    "cls": meta["cls"],
                    "input_tris": meta["input_faces"],
                    "budget_idx": b_idx,
                    "budget": budget,
                    **rec,
                })

    # Write combined CSV + JSON
    fieldnames = [
        "model", "cls", "input_tris", "budget_idx", "budget", "arm", "source_arm", "mode", "stored", "ok",
        "tris_out", "mean_vis", "haus_vis", "sil_iou_min", "sil_iou_mean", "normal_dev_vis_deg",
        "boundary_edges", "sliver_area_share", "hidden_area_share",
        "planarity_mean_rel", "planarity_p95_rel", "planar_wobble_deg",
        "flat_tris", "flat_tris_min", "flat_tris_wasted", "flat_tri_share",
        "rim_circ_p95_rel", "rim_seg_cv", "rim_intact_share",
        "sym_surf_p95_rel", "sym_surf_haus_rel", "sym_vert_max_rel",
        "inst_topo_id", "inst_geom_p95_rel",
        "crease_straight_p95_rel", "crease_straight_mean_rel",
        "wall_s", "mesh_path", "error",
    ]
    all_rows.sort(key=lambda r: (r["model"], r["budget_idx"], r["arm"]))
    csv_path = a.out_dir / "results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)
    (a.out_dir / "results.json").write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    print(f"=== Wrote {len(all_rows)} rows -> {csv_path} ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
