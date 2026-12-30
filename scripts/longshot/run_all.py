#!/usr/bin/env python3
"""Master experiment runner for FYM-R4b long-shot prototypes.

Runs baselines (`baseline_qem`, `baseline_blender`), existing reference (`ref_decimate_vis`), and all testable
long-shots (L01-L04, L06-L12, L15-L28, L30) across the 10-model manifest, scores every output with
`fymesher bench-score` (at most 2 concurrent fymesher processes), computes L23 Best-of-N oracle arbiter,
and writes one unified CSV under --out.

Resumable: completed `(model, budget, arm)` cells with `cell.json` are reused on re-run.
Writes ONLY under --out.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import bench_score_mesh, run_fymesher  # noqa: E402
from baselines import run_blender_baseline, run_qem_baseline  # noqa: E402
import family_a_wraps as fa  # noqa: E402
import family_b_image as fb  # noqa: E402
import family_c_proxies as fc  # noqa: E402
import family_d_weights as fd  # noqa: E402
import family_e_chains as fe  # noqa: E402
import family_f_quadwild as ff  # noqa: E402

def _item_mesh(it: dict[str, Any]) -> Path:
    if it.get("mesh"):
        return Path(it["mesh"]).expanduser()
    return Path.home() / ".cache" / "fymesher-bench" / it["rel_path"]


CSV_COLS = [
    "model",
    "class",
    "input_tris",
    "budget_idx",
    "budget",
    "arm",
    "longshot_id",
    "status",
    "rc",
    "tris_out",
    "tris_vs_budget",
    "mean_vis",
    "haus_vis",
    "sil_iou_min",
    "sil_iou_mean",
    "normal_dev_vis_deg",
    "hidden_area_share",
    "boundary_edges",
    "sliver_tri_share",
    "sliver_area_share",
    "manifold",
    "watertight",
    "components_out",
    "wall_s",
    "peak_rss_mb",
    "note",
    "candidate_path",
]


def _run_ref_decimate_vis(fymesher_bin: str, mesh_path: Path, budget: int, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rdir = out_dir / "router_out"
    res = run_fymesher(
        fymesher_bin,
        ["run", "builtin:decimate-vis", str(mesh_path), "-o", str(rdir), "--set", f"budget.tris={int(budget)}"],
        time_file=out_dir / "arm.time",
    )
    cand = rdir / "out.glb"
    return {
        "arm": "ref_decimate_vis",
        "rc": res["rc"],
        "candidate": str(cand) if res["rc"] == 0 and cand.is_file() else None,
        "wall_s": res["wall_s"],
        "peak_kb": res["peak_kb"],
        "error": res["stderr"].strip()[-300:] if res["rc"] != 0 else "",
    }


def _arm_to_longshot(arm: str) -> str:
    if arm.startswith("baseline_") or arm.startswith("ref_"):
        return arm
    head = arm.split("_")[0]
    if head.startswith("l") and head[1:].isdigit():
        return head.upper()
    return arm


def _score_and_record(
    fymesher_bin: str,
    item: dict[str, Any],
    budget_idx: int,
    budget: int,
    arm: str,
    meta: dict[str, Any],
    cell_dir: Path,
    samples: int,
) -> dict[str, Any]:
    cell_json = cell_dir / "cell.json"
    cand = meta.get("candidate")
    rc = int(meta.get("rc", 1))
    wall_s = float(meta.get("wall_s", math.nan))
    peak_kb = meta.get("peak_kb")
    peak_mb = round(peak_kb / 1024.0, 2) if peak_kb is not None else ""
    note = str(meta.get("error", "") or "")
    if meta.get("skipped_asymmetric"):
        status = "skipped_asymmetric"
    elif rc != 0 or not cand or not Path(cand).is_file():
        status = "arm_error"
    else:
        status = "ok"

    row: dict[str, Any] = {
        "model": item["id"],
        "class": item["class"],
        "input_tris": item["props"]["tris"],
        "budget_idx": budget_idx,
        "budget": budget,
        "arm": arm,
        "longshot_id": _arm_to_longshot(arm),
        "status": status,
        "rc": rc,
        "tris_out": "",
        "tris_vs_budget": "",
        "mean_vis": "",
        "haus_vis": "",
        "sil_iou_min": "",
        "sil_iou_mean": "",
        "normal_dev_vis_deg": "",
        "hidden_area_share": "",
        "boundary_edges": "",
        "sliver_tri_share": "",
        "sliver_area_share": "",
        "manifold": "",
        "watertight": "",
        "components_out": "",
        "wall_s": round(wall_s, 3) if math.isfinite(wall_s) else "",
        "peak_rss_mb": peak_mb,
        "note": note[:240],
        "candidate_path": cand or "",
    }
    if status == "ok":
        try:
            sc = bench_score_mesh(fymesher_bin, _item_mesh(item), cand, samples=samples)
            st = sc.get("status", "ok")
            row["status"] = st
            row["tris_out"] = sc.get("tris_out", "")
            if isinstance(row["tris_out"], int) and budget > 0:
                row["tris_vs_budget"] = round(row["tris_out"] / float(budget), 4)
            m = sc.get("metrics") or {}
            for k in (
                "mean_vis",
                "haus_vis",
                "sil_iou_min",
                "sil_iou_mean",
                "normal_dev_vis_deg",
                "hidden_area_share",
                "boundary_edges",
                "sliver_tri_share",
                "sliver_area_share",
                "manifold",
                "watertight",
                "components_out",
            ):
                val = m.get(k)
                row[k] = "" if val is None else val
        except Exception as e:
            row["status"] = "score_error"
            row["note"] = f"score_error: {str(e)[:200]}"
    cell_dir.mkdir(parents=True, exist_ok=True)
    cell_json.write_text(json.dumps({"row": row, "meta": meta}, indent=2), encoding="utf-8")
    return row


def _load_or_run(
    fymesher_bin: str,
    item: dict[str, Any],
    budget_idx: int,
    budget: int,
    arm: str,
    out_root: Path,
    fn,
    samples: int,
) -> dict[str, Any]:
    cell_dir = out_root / "runs" / item["id"] / f"b{budget_idx}_{budget}" / arm
    cell_json = cell_dir / "cell.json"
    if cell_json.is_file():
        try:
            return json.loads(cell_json.read_text(encoding="utf-8"))["row"]
        except Exception:
            pass
    try:
        meta = fn(cell_dir)
    except Exception as e:
        meta = {"arm": arm, "rc": 1, "candidate": None, "wall_s": 0.0, "peak_kb": None, "error": f"exception: {e}"}
    return _score_and_record(fymesher_bin, item, budget_idx, budget, arm, meta, cell_dir, samples)


def compute_l23_best_of_n(rows: list[dict[str, Any]], manifest: dict[str, Any], out_root: Path) -> list[dict[str, Any]]:
    """Compute L23 Best-of-N oracle meta-arbiter over candidate pool (with guard checks vs baseline_qem)."""
    pool = {
        "baseline_qem",
        "l01_alpha_wrap",
        "l04_offset_flow",
        "l06_image_weights",
        "l07_sil_creases_k15",
        "l15_prob_quadrics",
        "l18_cavity_ao",
        "l20_iso_qem",
        "l21_qem_iso_proj_qem",
        "l22_voxel_reproject",
        "l24_delete_hidden",
    }
    by_cell: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}
    for r in rows:
        by_cell.setdefault((r["model"], int(r["budget_idx"])), {})[r["arm"]] = r

    props_by_model = {it["id"]: it["props"] for it in manifest["items"]}
    l23_rows = []
    winner_log = []

    for it in manifest["items"]:
        mid = it["id"]
        for bidx, budget in enumerate(it["budgets"]):
            arms = by_cell.get((mid, bidx), {})
            base = arms.get("baseline_qem")
            base_ndev = float(base["normal_dev_vis_deg"]) if (base and base["normal_dev_vis_deg"] != "") else 90.0
            base_hid = float(base["hidden_area_share"]) if (base and base["hidden_area_share"] != "") else 1.0
            cands = []
            total_wall = 0.0
            for aname in sorted(pool):
                ar = arms.get(aname)
                if not ar:
                    continue
                if ar["wall_s"] != "":
                    total_wall += float(ar["wall_s"])
                if ar["status"] != "ok" or ar["mean_vis"] == "":
                    continue
                # Guard: triangle budget <= 1.15x, normal dev not blown up (> base + 12 deg), hidden area not stuffed (> base + 0.08)
                t_ratio = float(ar["tris_vs_budget"]) if ar["tris_vs_budget"] != "" else 99.0
                ndev = float(ar["normal_dev_vis_deg"]) if ar["normal_dev_vis_deg"] != "" else 180.0
                hid = float(ar["hidden_area_share"]) if ar["hidden_area_share"] != "" else 1.0
                if t_ratio <= 1.15 and ndev <= base_ndev + 12.0 and hid <= base_hid + 0.08:
                    cands.append((float(ar["mean_vis"]), aname, ar))
            if not cands and base:
                cands.append((float(base["mean_vis"]), "baseline_qem", base))
            if not cands:
                continue
            cands.sort(key=lambda x: x[0])
            _, win_arm, win_r = cands[0]
            r23 = dict(win_r)
            r23["arm"] = "l23_best_of_n"
            r23["longshot_id"] = "L23"
            r23["wall_s"] = round(total_wall, 3)
            r23["note"] = f"winner={win_arm} (pool={len(cands)})"
            l23_rows.append(r23)
            winner_log.append({
                "model": mid,
                "class": it["class"],
                "budget_idx": bidx,
                "budget": budget,
                "winner_arm": win_arm,
                "winner_mean_vis": win_r["mean_vis"],
                "qem_mean_vis": base["mean_vis"] if base else None,
                "blender_mean_vis": arms.get("baseline_blender", {}).get("mean_vis"),
                "total_pool_wall_s": round(total_wall, 3),
                "props": props_by_model.get(mid, {}),
            })

    (out_root / "l23_winner_log.json").write_text(json.dumps(winner_log, indent=2), encoding="utf-8")
    return l23_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(Path(__file__).resolve().parent / "manifest_v01.json"))
    ap.add_argument("--fymesher", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=80_000)
    ap.add_argument("--phase", choices=["all", "baselines", "fast", "heavy", "l09", "l30", "finalize"], default="all")
    ap.add_argument("--only-models", default="", help="Comma-separated subset of model IDs (optional)")
    args = ap.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    items = manifest["items"]
    if args.only_models.strip():
        keep = {s.strip() for s in args.only_models.split(",") if s.strip()}
        items = [it for it in items if it["id"] in keep]

    fym = args.fymesher
    rows: list[dict[str, Any]] = []

    def run_phase_baselines() -> None:
        print("=== PHASE: BASELINES (QEM, Blender, builtin:decimate-vis) ===", flush=True)
        for it in items:
            mesh = _item_mesh(it)
            for bidx, b in enumerate(it["budgets"]):
                r_q = _load_or_run(fym, it, bidx, b, "baseline_qem", out_root, lambda d, m=mesh, bb=b: run_qem_baseline(fym, m, bb, d), args.samples)
                r_v = _load_or_run(fym, it, bidx, b, "ref_decimate_vis", out_root, lambda d, m=mesh, bb=b: _run_ref_decimate_vis(fym, m, bb, d), args.samples)
                r_b = _load_or_run(fym, it, bidx, b, "baseline_blender", out_root, lambda d, m=mesh, bb=b: run_blender_baseline(m, bb, d), args.samples)
                print(
                    f"  {it['id']:35s} b{bidx}={b:5d} | qem={r_q['mean_vis']} vis={r_v['mean_vis']} bl={r_b['mean_vis']}",
                    flush=True,
                )

    def run_phase_fast() -> None:
        print("=== PHASE: FAST PROTOTYPES (L06, L07, L15, L16, L17, L18, L19, L20, L21, L22, L24, L25, L26, L27, L28) ===", flush=True)
        for it in items:
            mesh = _item_mesh(it)
            budgets = it["budgets"]
            print(f"--- Model: {it['id']} ({it['class']}, tris={it['props']['tris']}) ---", flush=True)

            # Multi-budget sequence arms first (L26 LOD-up, L27 chained & strict half-edge)
            for seq_arm, seq_fn in [
                ("l26_lod_up", lambda d, m=mesh, bs=budgets: fe.run_l26(fym, m, bs, d)),
                ("l27_nested_chain", lambda d, m=mesh, bs=budgets: fe.run_l27(fym, m, bs, d, strict_half_edge=False)),
                ("l27_nested_halfedge", lambda d, m=mesh, bs=budgets: fe.run_l27(fym, m, bs, d, strict_half_edge=True)),
            ]:
                seq_dir = out_root / "seq" / it["id"] / seq_arm
                done_flag = all((out_root / "runs" / it["id"] / f"b{bi}_{bb}" / seq_arm / "cell.json").is_file() for bi, bb in enumerate(budgets))
                if not done_flag:
                    try:
                        sres = seq_fn(seq_dir)
                    except Exception as e:
                        sres = {"rc": 1, "outputs": {}, "wall_s": 0.0, "error": str(e)}
                    outs = sres.get("outputs", {})
                    for bi, bb in enumerate(budgets):
                        cdir = out_root / "runs" / it["id"] / f"b{bi}_{bb}" / seq_arm
                        cand = outs.get(str(bb))
                        meta = {
                            "arm": seq_arm,
                            "rc": sres.get("rc", 1),
                            "candidate": cand,
                            "wall_s": float(sres.get("wall_s", 0.0)) / max(len(budgets), 1),
                            "peak_kb": None,
                            "error": sres.get("error", ""),
                        }
                        _score_and_record(fym, it, bi, bb, seq_arm, meta, cdir, args.samples)

            # Per-budget arms
            for bidx, b in enumerate(budgets):
                arm_specs: list[tuple[str, Any]] = [
                    ("l06_image_weights", lambda d, m=mesh, bb=b: fb.run_l06(fym, m, bb, d)),
                    ("l07_sil_creases_k15", lambda d, m=mesh, bb=b: fb.run_l07(fym, m, bb, d, k_pct=15.0)),
                    ("l15_prob_quadrics", lambda d, m=mesh, bb=b: fd.run_l15(m, bb, d, sigma_p_rel=0.001, sigma_n=0.05)),
                    ("l16_mesh_saliency", lambda d, m=mesh, bb=b: fd.run_l16(fym, m, bb, d)),
                    ("l17_sdf_thickness", lambda d, m=mesh, bb=b: fd.run_l17(fym, m, bb, d)),
                    ("l18_cavity_ao", lambda d, m=mesh, bb=b: fd.run_l18(fym, m, bb, d)),
                    ("l19_cluster_dag", lambda d, m=mesh, bb=b: fd.run_l19(m, bb, d)),
                    ("l20_iso_qem", lambda d, m=mesh, bb=b: fe.run_l20(fym, m, bb, d)),
                    ("l21_qem_iso_qem_recipe", lambda d, m=mesh, bb=b: fe.run_l21(fym, m, bb, d, project_to_orig=False)),
                    ("l22_voxel_reproject", lambda d, m=mesh, bb=b: fe.run_l22(fym, m, bb, d, sharp=False)),
                    ("l24_delete_hidden", lambda d, m=mesh, bb=b: fe.run_l24(fym, m, bb, d, mode="vis_drop")),
                    ("l25_half_mirror", lambda d, m=mesh, bb=b: fe.run_l25(fym, m, bb, d)),
                ]
                # Additional sweeps & variants on mid/far budgets (5%, 1%)
                if bidx >= 1:
                    arm_specs += [
                        ("l07_sil_creases_k5", lambda d, m=mesh, bb=b: fb.run_l07(fym, m, bb, d, k_pct=5.0)),
                        ("l07_sil_creases_k30", lambda d, m=mesh, bb=b: fb.run_l07(fym, m, bb, d, k_pct=30.0)),
                        ("l15_prob_quadrics_tight", lambda d, m=mesh, bb=b: fd.run_l15(m, bb, d, sigma_p_rel=0.0005, sigma_n=0.015)),
                        ("l21_qem_iso_proj_qem", lambda d, m=mesh, bb=b: fe.run_l21(fym, m, bb, d, project_to_orig=True)),
                        ("l22_voxel_sharp", lambda d, m=mesh, bb=b: fe.run_l22(fym, m, bb, d, sharp=True)),
                        ("l24_clean_drop_qem", lambda d, m=mesh, bb=b: fe.run_l24(fym, m, bb, d, mode="clean_recipe")),
                        ("l28_rebuild_cylinders", lambda d, m=mesh, bb=b: fe.run_l28(fym, m, bb, d)),
                    ]
                # Run at most 2 in parallel (rule: max 2 fymesher processes in parallel)
                with ThreadPoolExecutor(max_workers=2) as ex:
                    futs = {
                        ex.submit(_load_or_run, fym, it, bidx, b, aname, out_root, afn, args.samples): aname
                        for aname, afn in arm_specs
                    }
                    for fut in as_completed(futs):
                        r = fut.result()
                        if r["status"] != "ok":
                            print(f"    [{it['id']} b{bidx}] {r['arm']}: {r['status']} ({r['note'][:70]})", flush=True)

    def run_phase_heavy() -> None:
        print("=== PHASE: EXTERNAL-BLOCK PROTOTYPES (L01, L02, L03, L04, L08, L10, L11, L12) ===", flush=True)
        for it in items:
            mesh = _item_mesh(it)
            budgets = it["budgets"]
            print(f"--- External blocks: {it['id']} ({it['class']}) ---", flush=True)
            for bidx, b in enumerate(budgets):
                arm_specs: list[tuple[str, Any]] = [
                    ("l01_alpha_wrap", lambda d, m=mesh, bb=b, bi=bidx: fa.run_l01(fym, m, bb, d, alpha_div=40.0 if bi == 0 else 20.0)),
                    ("l02_wrap_ladder", lambda d, m=mesh, bb=b, bi=bidx: fa.run_l02(fym, m, bb, bi, d)),
                ]
                if bidx >= 1:
                    arm_specs += [
                        ("l03_visual_hull", lambda d, m=mesh, bb=b: fa.run_l03(fym, m, bb, d)),
                        ("l04_offset_flow", lambda d, m=mesh, bb=b: fa.run_l04(fym, m, bb, d)),
                        ("l08_diffrender_polish", lambda d, m=mesh, bb=b: fb.run_l08(fym, m, bb, d)),
                        ("l10_vsa_proxies", lambda d, m=mesh, bb=b: fc.run_l10(fym, m, bb, d)),
                    ]
                if bidx == 2:
                    arm_specs += [
                        ("l11_coacd_hulls", lambda d, m=mesh, bb=b: fc.run_l11(fym, m, bb, d)),
                        ("l12_coacd_boxes", lambda d, m=mesh, bb=b: fc.run_l12(fym, m, bb, d)),
                    ]
                for aname, afn in arm_specs:
                    r = _load_or_run(fym, it, bidx, b, aname, out_root, afn, args.samples)
                    print(
                        f"    [{it['id']} b{bidx}={b}] {aname:22s} st={r['status']:10s} tris={str(r['tris_out']):6s} mv={str(r['mean_vis'])[:8]:8s} t={r['wall_s']}s",
                        flush=True,
                    )

    def run_phase_l09() -> None:
        print("=== PHASE: L09 RENDER-DIFFERENCE ARBITER ===", flush=True)
        l09_all = {}
        for it in items:
            d = out_root / "l09" / it["id"]
            rp = d / "l09_report.json"
            if rp.is_file():
                rep = json.loads(rp.read_text(encoding="utf-8"))
            else:
                rep = fb.run_l09(fym, _item_mesh(it), it["budgets"], d)
            l09_all[it["id"]] = rep
            # Also score each L09 pick at matched budget_idx so L09 has rows in the main CSV!
            for bi, (thr_key, pick) in enumerate(sorted(rep.get("picks", {}).items())):
                if pick and pick.get("path"):
                    bb = it["budgets"][min(bi, len(it["budgets"]) - 1)]
                    cdir = out_root / "runs" / it["id"] / f"b{bi}_{bb}" / "l09_render_arbiter"
                    if not (cdir / "cell.json").is_file():
                        meta = {
                            "arm": "l09_render_arbiter",
                            "rc": 0,
                            "candidate": pick["path"],
                            "wall_s": float(rep.get("wall_s", 0.0)) / 3.0,
                            "peak_kb": None,
                            "error": f"{thr_key} picked {pick['tris']} tris (render_l1={pick['render_l1']:.4f})",
                        }
                        _score_and_record(fym, it, bi, bb, "l09_render_arbiter", meta, cdir, args.samples)
            print(f"  L09 {it['id']:35s}: { {k: (v['tris'], round(v['render_l1'],4)) for k,v in rep.get('picks',{}).items() if v} }", flush=True)
        (out_root / "l09_summary.json").write_text(json.dumps(l09_all, indent=2), encoding="utf-8")

    def run_phase_l30() -> None:
        print("=== PHASE: L30 QUADWILD + BI-MDF (route-b) ===", flush=True)
        for it in items:
            mesh = _item_mesh(it)
            # Run at LOD1 (5%) on all 10 models, plus LOD0 (25%) on clean manifold CAD/hard-surface/organic reps
            b_indices = [1]
            if it["id"] in ("t10k-1483721-gopro-longboard-clamp", "ph-rusted-wheel-rim-01", "crane-blub"):
                b_indices = [0, 1]
            for bidx in b_indices:
                b = it["budgets"][bidx]
                r = _load_or_run(fym, it, bidx, b, "l30_quadwild_bimdf", out_root, lambda d, m=mesh, bb=b: ff.run_l30(fym, m, bb, d, timeout_s=120), args.samples)
                print(
                    f"    L30 [{it['id']} b{bidx}={b}] st={r['status']:10s} tris={str(r['tris_out']):6s} mv={str(r['mean_vis'])[:8]:8s} t={r['wall_s']}s err={r['note'][:60]}",
                    flush=True,
                )

    def finalize_csv() -> None:
        all_rows = []
        runs_dir = out_root / "runs"
        if runs_dir.is_dir():
            for cj in sorted(runs_dir.glob("*/*/*/cell.json")):
                try:
                    all_rows.append(json.loads(cj.read_text(encoding="utf-8"))["row"])
                except Exception:
                    pass
        # Compute L23 Best-of-N
        l23_rows = compute_l23_best_of_n(all_rows, manifest, out_root)
        all_rows = [r for r in all_rows if r["arm"] != "l23_best_of_n"] + l23_rows
        all_rows.sort(key=lambda r: (r["model"], int(r["budget_idx"]), r["arm"]))
        csv_path = out_root / "results.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=CSV_COLS)
            w.writeheader()
            for r in all_rows:
                w.writerow({c: r.get(c, "") for c in CSV_COLS})
        print(f"Wrote {len(all_rows)} rows to {csv_path}", flush=True)

    if args.phase in ("all", "baselines"):
        run_phase_baselines()
    if args.phase in ("all", "fast"):
        run_phase_fast()
    if args.phase in ("all", "heavy"):
        run_phase_heavy()
    if args.phase in ("all", "l09"):
        run_phase_l09()
    if args.phase in ("all", "l30"):
        run_phase_l30()
    if args.phase in ("all", "finalize"):
        finalize_csv()


if __name__ == "__main__":
    main()
