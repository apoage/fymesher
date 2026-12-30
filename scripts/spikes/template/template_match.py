#!/usr/bin/env python3
"""Unified template library matcher: cheap O(N) pre-filter -> T1/T2 fit -> strict gate -> transparent ranking.

Usage:
  template_match.py <in> [--classes human_head,hand,...] [--templates-root templates]
                    [--cache-dir ~/.cache/fymesher-bench-templates] [--json] [--report out.json]

Reports EVERY template's pre-filter verdict and (for surviving candidates) EVERY gate value
and threshold (readable evidence, zero opaque score).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

SPIKE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SPIKE_DIR))

from common import load_input_trimesh, sample_surface_uniform
from library import (
    DEFAULT_EXTERNAL_CACHE,
    DEFAULT_TEMPLATES_ROOT,
    compute_mesh_descriptor,
    discover_manifests,
    load_library_template,
    prefilter_manifest,
)
from library_fitter import fit_library_template


def _tie_break_residual(metrics: dict[str, Any]) -> float:
    """Explicit, transparent tie-breaker among accepted templates (lower is better):
      param_core_med + final_core_med + 0.015 * max(0, edge_stretch_p95 - 1.0)
    """
    pm = float(metrics.get("param_core_med", 1.0))
    fm = float(metrics.get("final_core_med", 1.0))
    st = float(metrics.get("edge_stretch_p95", 1.5))
    return pm + fm + 0.015 * max(0.0, st - 1.0)


def _rank_candidates(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rank all evaluated templates cleanly with explicit, non-opaque ordering rules:
      1. Accepted before Declined-at-gate before Rejected-at-prefilter.
      2. Among Accepted: if one template explains >= 25 percentage points more of the input surface
         (e.g. full quadruped_body 90% vs partial animal_head 25%), prefer the fuller template;
         otherwise prefer lower transparent `fit_residual = param_core_med + final_core_med + 0.015*max(0, stretch-1)`.
      3. Among Declined-at-gate: more gates passed -> higher final_core_cov -> lower final_core_med.
    """
    accepted = [e for e in entries if e["accepted"]]
    declined_gate = [e for e in entries if e["prefilter_passed"] and not e["accepted"]]
    declined_pre = [e for e in entries if not e["prefilter_passed"]]

    if len(accepted) > 1:
        # Pairwise dominance: fuller coverage (+0.25 share) beats partial; else lower fit_residual
        max_exp = max(float(e["metrics"]["input_explained_share"]) for e in accepted)
        # Partition into "near-fullest explained" (within 0.25 of max_exp) vs partial subsets
        full_tier = [e for e in accepted if float(e["metrics"]["input_explained_share"]) >= max_exp - 0.25]
        part_tier = [e for e in accepted if float(e["metrics"]["input_explained_share"]) < max_exp - 0.25]
        full_tier.sort(key=lambda e: _tie_break_residual(e["metrics"]))
        part_tier.sort(key=lambda e: _tie_break_residual(e["metrics"]))
        accepted = full_tier + part_tier

    declined_gate.sort(
        key=lambda e: (
            -int(e["gates_passed"]),
            -float(e["metrics"].get("final_core_cov", 0.0)),
            float(e["metrics"].get("final_core_med", 1.0)),
        )
    )
    declined_pre.sort(key=lambda e: (len(e["prefilter_reasons"]), e["template_id"]))

    ranked = accepted + declined_gate + declined_pre
    for rank_i, e in enumerate(ranked, start=1):
        e["rank"] = rank_i
    return ranked


def match_mesh(
    V_in: np.ndarray,
    F_in: np.ndarray,
    *,
    templates_root: Path = DEFAULT_TEMPLATES_ROOT,
    external_cache: Path = DEFAULT_EXTERNAL_CACHE,
    classes: list[str] | None = None,
    seed: int = 42,
    trim_partial: bool = True,
    keep_fitted_lods: bool = False,
) -> dict[str, Any]:
    """Run cheap pre-filter + template fit + strict gate across library and return full readable ranking."""
    t0 = time.perf_counter()
    manifests = discover_manifests(templates_root, classes=classes)
    desc = compute_mesh_descriptor(V_in, F_in, seed=seed)
    t_desc = time.perf_counter() - t0

    # Pre-sample surface once for all surviving non-T1 templates
    P_in, N_in = sample_surface_uniform(V_in, F_in, n_samples=12000, seed=seed, smooth_normals=True)
    kdtree_in = cKDTree(P_in)
    pre_samples = (P_in, N_in, kdtree_in)

    entries: list[dict[str, Any]] = []
    full_fit_by_id: dict[str, dict[str, Any]] = {}

    for mf in manifests:
        ok_pre, pre_reasons = prefilter_manifest(mf, desc)
        if not ok_pre:
            entries.append({
                "template_id": mf.id,
                "template_class": mf.template_class,
                "licence": mf.licence,
                "prefilter_passed": False,
                "prefilter_reasons": pre_reasons,
                "accepted": False,
                "gates_passed": 0,
                "gates_total": 0,
                "gate_evidence": [],
                "decline_reasons": [f"prefilter:{r}" for r in pre_reasons],
                "metrics": {},
                "fit_residual": None,
                "wall_s": 0.0,
            })
            continue

        tpl = load_library_template(mf, external_cache=external_cache)
        fit_res = fit_library_template(
            tpl,
            V_in,
            F_in,
            seed=seed,
            trim_partial=trim_partial,
            precomputed_samples=pre_samples,
        )
        g_ev = fit_res["gate_evidence"]
        n_pass = sum(1 for g in g_ev if g["passed"])
        entry: dict[str, Any] = {
            "template_id": mf.id,
            "template_class": mf.template_class,
            "licence": mf.licence,
            "source": mf.source,
            "prefilter_passed": True,
            "prefilter_reasons": [],
            "accepted": bool(fit_res["accepted"]),
            "gates_passed": int(n_pass),
            "gates_total": int(len(g_ev)),
            "gate_evidence": g_ev,
            "decline_reasons": list(fit_res["decline_reasons"]),
            "metrics": dict(fit_res["metrics"]),
            "fit_residual": round(_tie_break_residual(fit_res["metrics"]), 5),
            "feature_loop_alignment": fit_res["feature_loop_alignment"],
            "wall_s": fit_res["timings_s"]["total"],
        }
        entries.append(entry)
        if keep_fitted_lods:
            full_fit_by_id[mf.id] = fit_res

    ranked = _rank_candidates(entries)
    winner = ranked[0] if (ranked and ranked[0]["accepted"]) else None
    wall_total = time.perf_counter() - t0

    out: dict[str, Any] = {
        "status": "accepted" if winner else "declined",
        "accepted": winner is not None,
        "chosen_template_id": winner["template_id"] if winner else None,
        "chosen_class": winner["template_class"] if winner else None,
        "candidates_total": len(manifests),
        "candidates_after_prefilter": sum(1 for e in ranked if e["prefilter_passed"]),
        "candidates_accepted": sum(1 for e in ranked if e["accepted"]),
        "descriptor_s": round(t_desc, 3),
        "wall_s": round(wall_total, 3),
        "input_descriptor": desc,
        "ranking": ranked,
    }
    if keep_fitted_lods and winner is not None:
        out["winner_fit"] = full_fit_by_id[winner["template_id"]]
    return out


def format_readable_report(res: dict[str, Any], input_label: str) -> str:
    lines = []
    d = res["input_descriptor"]
    lines.append(
        f"=== template_match: {input_label} | V={d['n_verts']:,} F={d['n_faces']:,} "
        f"comps={d['components']} bnd={d['boundary_edge_share']:.4f} "
        f"pca=({d['pca_ratio_2']:.2f},{d['pca_ratio_3']:.2f}) sym85={d['bilateral_sym_p85']:.3f} "
        f"crease35={d['crease_share_35deg']:.3f} ==="
    )
    if res["accepted"]:
        lines.append(
            f"VERDICT: ACCEPT -> {res['chosen_template_id']} (class={res['chosen_class']}) "
            f"[{res['candidates_after_prefilter']}/{res['candidates_total']} passed prefilter, "
            f"{res['candidates_accepted']} accepted, {res['wall_s']:.2f}s]"
        )
    else:
        lines.append(
            f"VERDICT: DECLINE [{res['candidates_after_prefilter']}/{res['candidates_total']} passed prefilter, "
            f"0 accepted, {res['wall_s']:.2f}s]"
        )
    lines.append("Ranking (explicit gate evidence):")
    for e in res["ranking"]:
        tid = e["template_id"]
        if not e["prefilter_passed"]:
            lines.append(f"  #{e['rank']} {tid:22s} PREFILTER_SKIP  ({'; '.join(e['prefilter_reasons'])})")
            continue
        status = "ACCEPT" if e["accepted"] else "DECLINE"
        m = e["metrics"]
        g_str = f"{e['gates_passed']}/{e['gates_total']}"
        line = (
            f"  #{e['rank']} {tid:22s} {status:7s} gates={g_str:5s} "
            f"pCov={m.get('param_core_cov',0):.2f} pMed={m.get('param_core_med',0):.4f} "
            f"fCov={m.get('final_core_cov',0):.2f} fMed={m.get('final_core_med',0):.4f} "
            f"fN={m.get('normal_cos_med',0):.2f} str={m.get('edge_stretch_p95',0):.2f} "
            f"mgn={m.get('start_margin',0):.2f} exp={m.get('input_explained_share',0):.2f} "
            f"res={e['fit_residual']:.4f} ({e['wall_s']:.1f}s)"
        )
        if e["decline_reasons"]:
            line += f"  FAIL: {'; '.join(e['decline_reasons'][:3])}"
        lines.append(line)
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Match input mesh against the FYM-T2 template library.")
    ap.add_argument("input", type=Path, help="Input mesh (.obj/.glb/.gltf/.ply/.stl)")
    ap.add_argument("--classes", type=str, default=None, help="Comma-separated subset of classes/ids to try")
    ap.add_argument("--templates-root", type=Path, default=DEFAULT_TEMPLATES_ROOT)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_EXTERNAL_CACHE)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--json", action="store_true", help="Emit full JSON instead of readable table")
    ap.add_argument("--report", type=Path, default=None, help="Optional path to save full JSON report")
    args = ap.parse_args()

    classes = [c.strip() for c in args.classes.split(",") if c.strip()] if args.classes else None
    V_in, F_in = load_input_trimesh(args.input)
    res = match_mesh(
        V_in,
        F_in,
        templates_root=args.templates_root,
        external_cache=args.cache_dir,
        classes=classes,
        seed=args.seed,
        keep_fitted_lods=False,
    )
    res["input"] = str(args.input)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(res, indent=2), encoding="utf-8")
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(format_readable_report(res, str(args.input)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
