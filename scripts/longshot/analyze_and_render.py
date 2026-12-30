#!/usr/bin/env python3
"""Analyze FYM-R4b results.csv against plain QEM and Blender baselines and render 8 telling sheets."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_sheets import render_comparison_sheet  # noqa: E402


def _flt(x: Any) -> float | None:
    if x is None or x == "":
        return None
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (ValueError, TypeError):
        return None


def analyze_csv(csv_path: Path) -> dict[str, Any]:
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    by_cell: dict[tuple[str, int], dict[str, dict[str, Any]]] = defaultdict(dict)
    arms_set: set[str] = set()
    for r in rows:
        key = (r["model"], int(r["budget_idx"]))
        by_cell[key][r["arm"]] = r
        arms_set.add(r["arm"])

    # Per-arm summary vs baseline_qem and baseline_blender
    summary: dict[str, Any] = {}
    for arm in sorted(arms_set):
        if arm in ("baseline_qem", "baseline_blender"):
            continue
        ok_n = 0
        fail_n = 0
        skip_n = 0
        ratios_qem: list[float] = []
        ratios_bl: list[float] = []
        ratios_both: list[float] = []  # mean_vis / min(qem, bl)
        sil_deltas_both: list[float] = []
        sliv_vals: list[float] = []
        sliv_qem_vals: list[float] = []
        walls: list[float] = []
        by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_bidx: dict[int, list[dict[str, Any]]] = defaultdict(list)
        wins_both: list[dict[str, Any]] = []
        wins_qem: list[dict[str, Any]] = []
        best_cell = None

        for (model, bidx), arm_map in sorted(by_cell.items()):
            r = arm_map.get(arm)
            if r is None:
                continue
            st = r["status"]
            if st == "skipped_asymmetric":
                skip_n += 1
                continue
            if st != "ok":
                fail_n += 1
                continue
            ok_n += 1
            mv = _flt(r["mean_vis"])
            rq = arm_map.get("baseline_qem")
            rb = arm_map.get("baseline_blender")
            mv_q = _flt(rq["mean_vis"]) if rq else None
            mv_b = _flt(rb["mean_vis"]) if rb else None
            sil = _flt(r["sil_iou_min"])
            sil_q = _flt(rq["sil_iou_min"]) if rq else None
            sil_b = _flt(rb["sil_iou_min"]) if rb else None
            ndev = _flt(r["normal_dev_vis_deg"])
            ndev_q = _flt(rq["normal_dev_vis_deg"]) if rq else None
            ndev_b = _flt(rb["normal_dev_vis_deg"]) if rb else None
            sliv = _flt(r["sliver_tri_share"])
            sliv_q = _flt(rq["sliver_tri_share"]) if rq else None
            tvb = _flt(r["tris_vs_budget"])
            w_s = _flt(r["wall_s"])
            if w_s is not None:
                walls.append(w_s)
            if sliv is not None:
                sliv_vals.append(sliv)
            if sliv_q is not None:
                sliv_qem_vals.append(sliv_q)
            if mv is not None and mv_q is not None and mv_q > 0:
                rq_val = mv / mv_q
                ratios_qem.append(rq_val)
            else:
                rq_val = None
            if mv is not None and mv_b is not None and mv_b > 0:
                rb_val = mv / mv_b
                ratios_bl.append(rb_val)
            else:
                rb_val = None
            best_base = min(x for x in (mv_q, mv_b) if x is not None and x > 0) if (mv_q or mv_b) else None
            if mv is not None and best_base is not None:
                r_both = mv / best_base
                ratios_both.append(r_both)
            else:
                r_both = None
            best_sil_base = max(x for x in (sil_q, sil_b) if x is not None) if (sil_q is not None or sil_b is not None) else None
            sil_d = (sil - best_sil_base) if (sil is not None and best_sil_base is not None) else None
            if sil_d is not None:
                sil_deltas_both.append(sil_d)

            rec = {
                "model": model,
                "class": r["class"],
                "bidx": bidx,
                "budget": int(r["budget"]),
                "tris_out": _flt(r["tris_out"]),
                "tris_vs_budget": tvb,
                "mean_vis": mv,
                "mv_qem": mv_q,
                "mv_bl": mv_b,
                "ratio_qem": rq_val,
                "ratio_bl": rb_val,
                "ratio_both": r_both,
                "sil_iou_min": sil,
                "sil_delta_both": sil_d,
                "normal_dev": ndev,
                "ndev_qem": ndev_q,
                "ndev_bl": ndev_b,
                "sliver_tri_share": sliv,
                "hidden_area_share": _flt(r["hidden_area_share"]),
                "watertight": r["watertight"],
                "wall_s": w_s,
                "candidate_path": r["candidate_path"],
            }
            by_class[r["class"]].append(rec)
            by_bidx[bidx].append(rec)
            # Fair budget check (<= 1.15x budget) for genuine win accounting
            budget_ok = tvb is None or tvb <= 1.15
            if rq_val is not None and rq_val < 0.95 and budget_ok:
                wins_qem.append(rec)
            if r_both is not None and r_both < 0.95 and budget_ok:
                wins_both.append(rec)
            if r_both is not None and budget_ok:
                if best_cell is None or r_both < best_cell["ratio_both"]:
                    best_cell = rec

        cls_summary = {}
        for cls, crecs in sorted(by_class.items()):
            rb_list = [x["ratio_both"] for x in crecs if x["ratio_both"] is not None and (x["tris_vs_budget"] or 1.0) <= 1.15]
            rq_list = [x["ratio_qem"] for x in crecs if x["ratio_qem"] is not None and (x["tris_vs_budget"] or 1.0) <= 1.15]
            cls_summary[cls] = {
                "n": len(crecs),
                "med_vs_qem": round(float(np.median(rq_list)), 3) if rq_list else None,
                "med_vs_both": round(float(np.median(rb_list)), 3) if rb_list else None,
                "wins_both": sum(1 for x in rb_list if x < 0.95),
            }

        bidx_summary = {}
        for bi, brecs in sorted(by_bidx.items()):
            rb_list = [x["ratio_both"] for x in brecs if x["ratio_both"] is not None and (x["tris_vs_budget"] or 1.0) <= 1.15]
            rq_list = [x["ratio_qem"] for x in brecs if x["ratio_qem"] is not None and (x["tris_vs_budget"] or 1.0) <= 1.15]
            bidx_summary[f"b{bi}"] = {
                "n": len(brecs),
                "med_vs_qem": round(float(np.median(rq_list)), 3) if rq_list else None,
                "med_vs_both": round(float(np.median(rb_list)), 3) if rb_list else None,
                "wins_both": sum(1 for x in rb_list if x < 0.95),
            }

        summary[arm] = {
            "ok": ok_n,
            "fail": fail_n,
            "skip": skip_n,
            "med_vs_qem": round(float(np.median(ratios_qem)), 3) if ratios_qem else None,
            "med_vs_bl": round(float(np.median(ratios_bl)), 3) if ratios_bl else None,
            "med_vs_both": round(float(np.median(ratios_both)), 3) if ratios_both else None,
            "med_sil_delta_both": round(float(np.median(sil_deltas_both)), 4) if sil_deltas_both else None,
            "med_sliv": round(float(np.median(sliv_vals)), 4) if sliv_vals else None,
            "med_sliv_qem": round(float(np.median(sliv_qem_vals)), 4) if sliv_qem_vals else None,
            "med_wall_s": round(float(np.median(walls)), 2) if walls else None,
            "wins_qem_gt5pct": len(wins_qem),
            "wins_both_gt5pct": len(wins_both),
            "best_cell": best_cell,
            "by_class": cls_summary,
            "by_budget": bidx_summary,
        }
    return {"arms": summary, "by_cell": {f"{k[0]}|b{k[1]}": v for k, v in by_cell.items()}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()
    res = analyze_csv(Path(args.csv))
    Path(args.out_json).write_text(json.dumps(res["arms"], indent=2), encoding="utf-8")
    print(f"{'ARM':26s} {'OK':>3s} {'FL':>2s} {'vsQEM':>6s} {'vsBL':>6s} {'vsMIN':>6s} {'W_Q':>3s} {'W_B':>3s} {'sliv':>6s} {'t_s':>5s} | BEST CELL")
    print("-" * 115)
    for arm, d in sorted(res["arms"].items()):
        bc = d["best_cell"]
        bc_s = f"{bc['model']} b{bc['bidx']} ({bc['ratio_both']:.2f}x min)" if bc else "-"
        print(
            f"{arm:26s} {d['ok']:3d} {d['fail']:2d} "
            f"{str(d['med_vs_qem']):>6s} {str(d['med_vs_bl']):>6s} {str(d['med_vs_both']):>6s} "
            f"{d['wins_qem_gt5pct']:3d} {d['wins_both_gt5pct']:3d} {str(d['med_sliv']):>6s} {str(d['med_wall_s']):>5s} | {bc_s}"
        )


if __name__ == "__main__":
    main()
