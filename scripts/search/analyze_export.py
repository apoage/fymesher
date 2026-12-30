#!/usr/bin/env python3
"""Analyze FYM-M1 search results, export recipes/found/*.json and recipes/tree/search_tree.json,
compute online cost model (60s / 10m), and select the 6 best + 6 most suspicious visual audit items.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

SEARCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = SEARCH_DIR.parents[1]
if str(SEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(SEARCH_DIR))

from cache import CliRecipeEvaluator, DiskPrefixCache  # noqa: E402
from export_contract import CONTRACT_REL, CONTRACT_SCHEMA, REFERENCE_BUDGET  # noqa: E402
from reward import CellBaseline  # noqa: E402
from run_search import B1_MODELS  # noqa: E402
from space import (  # noqa: E402
    Action,
    RecipePrefix,
    build_fymesher_registry,
    freeze_dict,
    verify_recipe_plan_with_cli,
)


# --- routing predicates of recipes/tree/search_tree.json (FYM-S3, GLM-R3 A11) -----------------------------------------
# The tree's `when` strings are documentation; these are their executable twins, tested on the stored model
# properties (scripts/search/fixtures/b1_model_props.json). The structural fallback of cad_hard excludes what the
# photoscan branch claims by density (tris >= 80000 and one component): the dead tree trunk is a photoscan with
# genus > 0 and a creased silhouette and must not be routed into cad_hard.
WHEN_CAD_HARD = (
    "class in (cad, hard-surface) || (closed_manifold && genus > 0 && crease_35_share >= 0.02 "
    "&& !(tris >= 80000 && components == 1))"
)


def is_dense_single_scan(fp: Mapping[str, Any]) -> bool:
    return int(fp["tris"]) >= 80000 and int(fp["components"]) == 1


def cad_hard_applies(cls: str, fp: Mapping[str, Any]) -> bool:
    """Executable form of WHEN_CAD_HARD. genus of a closed manifold with C components: C - euler / 2."""
    if cls in ("cad", "hard-surface"):
        return True
    if not bool(fp.get("watertight")) or not bool(fp.get("manifold", True)):
        return False
    chi = fp.get("euler")
    if isinstance(chi, bool) or not isinstance(chi, (int, float)) or not math.isfinite(float(chi)):
        return False
    c35 = fp.get("crease_35_share")
    if isinstance(c35, bool) or not isinstance(c35, (int, float)) or not math.isfinite(float(c35)):
        return False
    genus = int(fp["components"]) - float(chi) / 2.0
    return genus > 0 and float(c35) >= 0.02 and not is_dense_single_scan(fp)


# Recipes whose result cannot be reproduced on main (GLM-R3 A10): the io.rs concave-n-gon fix re-triangulates the
# `building` reference, so the stored search results of those cells no longer re-score the same.
NOT_REPRODUCIBLE: dict[str, str] = {
    "found-16-hard-surface-tri": (
        "won building_5pct, which does not re-score on main (0.4528 -> 0.0000: budget_over 2242 > 2073.8, "
        "boundary 156 > 60.8) after the io.rs concave-n-gon fix re-triangulated the reference"
    ),
}
# Recipes that are a hand recipe plus a step that changes nothing (is_novel is wrong for them).
DUPLICATE_OF_HAND: dict[str, tuple[str, str]] = {
    "found-10-photoscan-visibility-qem": (
        "game:qem_zero_crease",
        "hand recipe plus a dead analysis.visibility step: decimate.qem does not read it, the output file is "
        "byte-identical to game:qem_zero_crease",
    ),
}


def _prefix_from_canonical(obj: Mapping[str, Any]) -> RecipePrefix:
    lw = freeze_dict(obj.get("load_weld") or {"mode": "exact"})
    steps = tuple(
        Action(
            kind="step",
            module=str(s["module"]),
            params=freeze_dict(s.get("params") or {}),
            target_mode=str(s.get("target_mode", "none")),
        )
        for s in obj.get("steps", [])
    )
    return RecipePrefix(load_weld=lw, steps=steps)


def _slug_for_prefix(prefix: RecipePrefix, hint: str, idx: int) -> str:
    mods = []
    for s in prefix.steps:
        short = s.module.split(".")[-1]
        if short not in mods:
            mods.append(short)
    mtag = "_".join(mods[:3])
    clean_hint = "".join(c if c.isalnum() or c == "_" else "_" for c in hint.lower()).strip("_")
    return f"found_{idx:02d}_{clean_hint}_{mtag}"


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _median(xs: list[float]) -> float:
    return statistics.median(xs) if xs else 0.0


def _fmt_f(v: Any, nd: int = 4) -> str:
    if v is None:
        return "-"
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return "-"


def _hydrate_online_candidates(
    *,
    cells: list[dict[str, Any]],
    profiles: Mapping[str, dict[str, Any]],
    registry: Any,
    fymesher_bin: str,
    out_dir: Path,
    tmp_root: Path,
) -> dict[str, dict[str, float]]:
    """Ensure every top-K candidate at the 60s and 10m online horizons has an exact 200k-sample full-mesh eval."""
    models_by_id = {m.id: m for m in B1_MODELS}
    cache = DiskPrefixCache(out_dir / "cache")
    extra_full: dict[str, dict[str, float]] = {}

    for c in cells:
        cid = c["cell_id"]
        mid = c["model_id"]
        prof = profiles[mid]
        proxy_build_s = float(prof["proxy"].get("build_wall_s", 0.5))
        full_times = [
            float(p["full"]["full_exec_wall_s"]) + float(p["full"]["score_wall_s"])
            for p in c["promoted_full"]
            if p["full"].get("rc") == 0
        ]
        med_full_eval_s = _median(full_times) if full_times else 3.0

        known: dict[str, float] = {}
        for hr in c["hand_recipes"]:
            known[hr["prefix_hash"]] = float(hr["full"]["reward"]["reward"])
        for p in c["promoted_full"]:
            known[p["full"]["prefix_hash"]] = float(p["full"]["reward"]["reward"])

        # Collect any top-verify_k reachable hashes at 60s/10m horizons that are not yet full-evaluated
        missing_hashes: set[str] = set()
        for budget_s, verify_k in ((60.0, 3), (600.0, 8)):
            for parallel_factor in (1.0, 2.4):
                verify_wall_s = (verify_k * med_full_eval_s) / min(parallel_factor, float(verify_k))
                search_budget_s = max(5.0, budget_s - proxy_build_s - verify_wall_s)
                for ename in ("mcts_uct", "beam_w4", "beam_w8"):
                    tr = c["engines"][ename]["trace"]
                    reachable = [tp for tp in tr if (float(tp["own_wall_s"]) / parallel_factor) <= search_budget_s]
                    seen_h: set[str] = set()
                    for tp in sorted(reachable, key=lambda x: float(x["proxy_reward"]), reverse=True):
                        if float(tp["proxy_reward"]) <= 0.0:
                            break
                        h = tp["prefix_hash"]
                        if h in seen_h:
                            continue
                        seen_h.add(h)
                        if h not in known:
                            missing_hashes.add(h)
                        if len(seen_h) >= verify_k:
                            break

        if not missing_hashes:
            extra_full[cid] = known
            continue

        # Recover canonical prefix from proxy eval cache on disk
        to_eval: list[RecipePrefix] = []
        evals_dir = out_dir / "cache" / "evals"
        prefix_by_h: dict[str, RecipePrefix] = {}
        for ep in evals_dir.rglob("*.json"):
            if len(prefix_by_h) >= len(missing_hashes):
                break
            try:
                ed = json.loads(ep.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            ph = ed.get("prefix_hash")
            if ph in missing_hashes and ph not in prefix_by_h and isinstance(ed.get("prefix"), dict):
                prefix_by_h[ph] = _prefix_from_canonical(ed["prefix"])
        to_eval = list(prefix_by_h.values())

        if to_eval:
            fb_d = c["full_baseline"]
            base = CellBaseline(
                model_id=fb_d["model_id"],
                budget=int(fb_d["budget"]),
                input_tris=int(fb_d["input_tris"]),
                input_manifold=bool(fb_d["input_manifold"]),
                input_watertight=bool(fb_d["input_watertight"]),
                input_boundary_edges=int(fb_d["input_boundary_edges"]),
                input_components=int(fb_d["input_components"]),
                input_hidden_area_share=float(fb_d["input_hidden_area_share"]),
                input_area_rel=float(fb_d["input_area_rel"]),
                mv_ref=float(fb_d["mv_ref"]),
                hv_ref=float(fb_d["hv_ref"]),
                guard_hidden_area=float(fb_d["guard_hidden_area"]),
                guard_hidden_tri=float(fb_d["guard_hidden_tri"]),
                guard_boundary_edges=int(fb_d["guard_boundary_edges"]),
                guard_sliver_area=float(fb_d["guard_sliver_area"]),
                guard_normal_dev=float(fb_d["guard_normal_dev"]),
                guard_source=str(fb_d["guard_source"]),
                guard_normal_dev_p95=float(fb_d.get("guard_normal_dev_p95", 45.0)),
                guard_back_facing_vis=float(fb_d.get("guard_back_facing_vis", 0.0)),
                guard_bake_wrong=float(fb_d.get("guard_bake_wrong", 0.0)),
                guard_sliver_tri=float(fb_d.get("guard_sliver_tri", 0.0)),
                guard_area_ratio=float(fb_d.get("guard_area_ratio", 1.0)),
                guard_component_coverage=float(fb_d.get("guard_component_coverage", 1.0)),
                guard_t2c_mean_vis=fb_d.get("guard_t2c_mean_vis"),
                guard_haus_vis=fb_d.get("guard_haus_vis"),
                guard_sil_iou_min=fb_d.get("guard_sil_iou_min"),
                guard_sil_contour_px_max=fb_d.get("guard_sil_contour_px_max"),
                guard_components_out=fb_d.get("guard_components_out"),
                guard_pinch_vertices=fb_d.get("guard_pinch_vertices"),
            )
            ev = CliRecipeEvaluator(
                fymesher_bin=fymesher_bin,
                registry=registry,
                baseline=base,
                input_mesh=models_by_id[mid].path(),
                score_ref_mesh=models_by_id[mid].path(),
                input_id=f"full:{mid}",
                cache=cache,
                tmp_root=tmp_root,
                score_samples=200_000,
                run_timeout_s=180,
                quad_timeout_s=45,
                score_timeout_s=240,
                max_workers=3,
                use_prefix_cache=False,
                save_final_mesh_in_cache=True,
            )
            for rec in ev.evaluate_batch(to_eval):
                known[rec.prefix_hash] = float(rec.reward_result.reward)
        extra_full[cid] = known
    return extra_full


def compute_online_cost_model(
    cells: list[dict[str, Any]],
    profiles: Mapping[str, dict[str, Any]],
    lomo_by_cell: Mapping[str, dict[str, Any]],
    hydrated_full: Mapping[str, Mapping[str, float]] | None = None,
) -> dict[str, Any]:
    """Compute exact 60s and 10m (600s) online per-mesh search gains over default recipes."""
    out: dict[str, Any] = {}
    for budget_s, label, verify_k in ((60.0, "60s", 3), (600.0, "10m", 8)):
        for mode_label, parallel_factor in (("serial_1w", 1.0), ("parallel_3w", 2.4)):
            key = f"{label}_{mode_label}"
            rows: list[dict[str, Any]] = []
            for c in cells:
                mid = c["model_id"]
                prof = profiles[mid]
                proxy_build_s = float(prof["proxy"].get("build_wall_s", 0.5))

                # Full verification cost per promoted candidate (median full eval time in this cell)
                full_times = [
                    float(p["full"]["full_exec_wall_s"]) + float(p["full"]["score_wall_s"])
                    for p in c["promoted_full"]
                    if p["full"].get("rc") == 0
                ]
                med_full_eval_s = _median(full_times) if full_times else 3.0
                verify_wall_s = (verify_k * med_full_eval_s) / min(parallel_factor, float(verify_k))
                search_budget_s = max(5.0, budget_s - proxy_build_s - verify_wall_s)

                # Full lookup map from hand + promoted + hydrated online frontier
                full_r_by_h: dict[str, float] = dict((hydrated_full or {}).get(c["cell_id"]) or {})
                for hr in c["hand_recipes"]:
                    full_r_by_h.setdefault(hr["prefix_hash"], float(hr["full"]["reward"]["reward"]))
                for p in c["promoted_full"]:
                    full_r_by_h.setdefault(p["full"]["prefix_hash"], float(p["full"]["reward"]["reward"]))

                # Default recipe rewards
                def_r = 0.0
                qzc_r = 0.0
                for hr in c["hand_recipes"]:
                    if hr["recipe_id"] == "builtin:decimate":
                        def_r = float(hr["full"]["reward"]["reward"])
                    elif hr["recipe_id"] == "game:qem_zero_crease":
                        qzc_r = float(hr["full"]["reward"]["reward"])

                best_hand_r = float((c["best_hand"]["record"] or {}).get("reward", {}).get("reward", 0.0))
                offline_r = float((c["best_found"]["record"] or {}).get("reward", {}).get("reward", 0.0))
                lomo_row = lomo_by_cell.get(c["cell_id"]) or {}
                lomo_r = lomo_row.get("within_class_transfer_reward")
                if lomo_r is None:
                    lomo_r = lomo_row.get("nearest2_transfer_reward")

                eng_online: dict[str, dict[str, Any]] = {}
                for ename in ("mcts_uct", "beam_w4", "beam_w8"):
                    tr = c["engines"][ename]["trace"]
                    # Filter trace points reachable within search_budget_s (accounting for parallel_factor)
                    reachable = [tp for tp in tr if (float(tp["own_wall_s"]) / parallel_factor) <= search_budget_s]
                    n_reach = len(reachable)
                    if not reachable:
                        eng_online[ename] = {"evals": 0, "full_reward": def_r, "wall_used_s": proxy_build_s}
                        continue
                    # Rank reachable candidates by proxy reward, promote top verify_k to full mesh
                    top_proxy = sorted(reachable, key=lambda x: float(x["proxy_reward"]), reverse=True)
                    seen_h: set[str] = set()
                    promoted_rs: list[float] = []
                    for tp in top_proxy:
                        h = tp["prefix_hash"]
                        if h in seen_h:
                            continue
                        seen_h.add(h)
                        if h in full_r_by_h:
                            promoted_rs.append(full_r_by_h[h])
                        if len(seen_h) >= verify_k:
                            break
                    best_r = max(promoted_rs) if promoted_rs else def_r
                    used_s = proxy_build_s + (float(reachable[-1]["own_wall_s"]) / parallel_factor) + verify_wall_s
                    eng_online[ename] = {
                        "evals": n_reach,
                        "full_reward": round(best_r, 6),
                        "wall_used_s": round(min(budget_s, used_s), 2),
                    }

                rows.append(
                    {
                        "cell_id": c["cell_id"],
                        "model_id": mid,
                        "budget_label": c["budget_label"],
                        "default_decimate_r": round(def_r, 6),
                        "qem_zero_crease_r": round(qzc_r, 6),
                        "best_hand_r": round(best_hand_r, 6),
                        "lomo_r": round(float(lomo_r), 6) if lomo_r is not None else None,
                        "offline_found_r": round(offline_r, 6),
                        "mcts": eng_online["mcts_uct"],
                        "beam_w4": eng_online["beam_w4"],
                        "beam_w8": eng_online["beam_w8"],
                    }
                )

            out[key] = {
                "budget_s": budget_s,
                "mode": mode_label,
                "verify_k": verify_k,
                "mean_default_r": round(_mean([r["default_decimate_r"] for r in rows]), 4),
                "mean_qzc_r": round(_mean([r["qem_zero_crease_r"] for r in rows]), 4),
                "mean_best_hand_r": round(_mean([r["best_hand_r"] for r in rows]), 4),
                "mean_lomo_r": round(_mean([r["lomo_r"] for r in rows if r["lomo_r"] is not None]), 4),
                "mean_offline_found_r": round(_mean([r["offline_found_r"] for r in rows]), 4),
                "mean_mcts_r": round(_mean([r["mcts"]["full_reward"] for r in rows]), 4),
                "mean_mcts_evals": round(_mean([float(r["mcts"]["evals"]) for r in rows]), 1),
                "mean_beam4_r": round(_mean([r["beam_w4"]["full_reward"] for r in rows]), 4),
                "mean_beam4_evals": round(_mean([float(r["beam_w4"]["evals"]) for r in rows]), 1),
                "mean_beam8_r": round(_mean([r["beam_w8"]["full_reward"] for r in rows]), 4),
                "mean_beam8_evals": round(_mean([float(r["beam_w8"]["evals"]) for r in rows]), 1),
                "mcts_beats_default": sum(1 for r in rows if r["mcts"]["full_reward"] > r["default_decimate_r"] + 0.005),
                "mcts_beats_qzc": sum(1 for r in rows if r["mcts"]["full_reward"] > r["qem_zero_crease_r"] + 0.005),
                "mcts_beats_lomo": sum(
                    1 for r in rows if r["lomo_r"] is not None and r["mcts"]["full_reward"] > r["lomo_r"] + 0.005
                ),
                "rows": rows,
            }
    return out


def export_found_recipes_and_tree(
    *,
    cells: list[dict[str, Any]],
    profiles: Mapping[str, dict[str, Any]],
    lomo_doc: Mapping[str, Any] | None,
    registry: Any,
    fymesher_bin: str | None,
    tmp_root: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Save deduplicated winning recipes to recipes/found/*.json and build recipes/tree/search_tree.json."""
    found_dir = REPO_ROOT / "recipes" / "found"
    tree_dir = REPO_ROOT / "recipes" / "tree"
    found_dir.mkdir(parents=True, exist_ok=True)
    tree_dir.mkdir(parents=True, exist_ok=True)

    # Remove old generated found_*.json from previous runs of this branch only
    for old_f in found_dir.glob("found_*.json"):
        old_f.unlink()

    # Collect unique winning found recipes across all 20 cells
    by_hash: dict[str, dict[str, Any]] = {}
    for c in cells:
        bf = c["best_found"]["record"]
        if not bf or bf["reward"]["reward"] <= 0.0:
            continue
        ph = bf["prefix_hash"]
        entry = by_hash.setdefault(
            ph,
            {
                "prefix_obj": bf["prefix"],
                "signature": bf["prefix_signature"],
                "cells": [],
                "classes": set(),
                "budgets": set(),
                "models": set(),
                "rewards": [],
                "hand_rewards": [],
                "mv_ratios": [],
                "sil_mins": [],
                "ndevs": [],
                "hiddens": [],
                "slivers": [],
                "walls": [],
                "cell_runs": [],
                "is_novel": bool(c["best_found"]["is_novel"]),
                "matched_hand": c["best_found"].get("matched_hand"),
            },
        )
        hr = c["best_hand"]["record"]
        h_mv = float(hr["metrics"]["mean_vis"]) if hr and hr["metrics"].get("mean_vis") else None
        f_mv = float(bf["metrics"]["mean_vis"]) if bf["metrics"].get("mean_vis") else None
        entry["cells"].append(c["cell_id"])
        entry["classes"].add(c["class"])
        entry["budgets"].add(c["budget_label"])
        entry["models"].add(c["model_id"])
        entry["rewards"].append(float(bf["reward"]["reward"]))
        entry["hand_rewards"].append(float(hr["reward"]["reward"]) if hr else 0.0)
        if h_mv and f_mv and h_mv > 0:
            entry["mv_ratios"].append(f_mv / h_mv)
        if bf["metrics"].get("sil_iou_min") is not None:
            entry["sil_mins"].append(float(bf["metrics"]["sil_iou_min"]))
        if bf["metrics"].get("normal_dev_vis_deg") is not None:
            entry["ndevs"].append(float(bf["metrics"]["normal_dev_vis_deg"]))
        if bf["metrics"].get("hidden_area_share") is not None:
            entry["hiddens"].append(float(bf["metrics"]["hidden_area_share"]))
        if bf["metrics"].get("sliver_area_share") is not None:
            entry["slivers"].append(float(bf["metrics"]["sliver_area_share"]))
        entry["walls"].append(float(bf["full_exec_wall_s"]))
        entry["cell_runs"].append(
            {
                "cell_id": c["cell_id"],
                "model_id": c["model_id"],
                "budget_tris": int(c["budget_tris"]),
                "input_tris": int(c["full_baseline"]["input_tris"]),
                "tris_out": int(bf["metrics"]["tris_out"]),
                "reward": float(bf["reward"]["reward"]),
            }
        )

    saved_recipes: list[dict[str, Any]] = []
    contract_entries: list[dict[str, Any]] = []
    hash_to_saved: dict[str, dict[str, Any]] = {}

    sorted_items = sorted(by_hash.items(), key=lambda kv: (-len(kv[1]["cells"]), -_mean(kv[1]["rewards"]), kv[0]))
    for idx, (ph, info) in enumerate(sorted_items, start=1):
        prefix = _prefix_from_canonical(info["prefix_obj"])
        cls_hint = sorted(info["classes"])[0] if len(info["classes"]) == 1 else "multi"
        slug = _slug_for_prefix(prefix, cls_hint, idx)
        rel_file = f"recipes/found/{slug}.json"
        out_path = REPO_ROOT / rel_file

        rid = slug.replace("_", "-")
        # Compile at the REFERENCE budget: the file is a valid recipe, but its intermediate targets are absolute.
        # The per-cell instantiation (budget, input size) lives in the export contract written below.
        notes = []
        if rid in NOT_REPRODUCIBLE:
            notes.append(f"STATUS not_reproducible: {NOT_REPRODUCIBLE[rid]}")
        if rid in DUPLICATE_OF_HAND:
            notes.append(f"duplicate of {DUPLICATE_OF_HAND[rid][0]}: {DUPLICATE_OF_HAND[rid][1]}")
        has_inter = any(a.target_mode in ("intermediate_2x", "intermediate_4x") for a in prefix.steps)
        if has_inter:
            notes.append(
                f"intermediate targets are for budget {REFERENCE_BUDGET}; instantiate per cell with "
                f"scripts/search/export_contract.py (see {CONTRACT_REL})"
            )
        recipe_dict, _, _ = registry.compile_recipe(
            prefix,
            recipe_id=rid,
            budget_tris=REFERENCE_BUDGET,
            doc=(
                f"FYM-M1 search-found recipe ({', '.join(sorted(info['classes']))}; "
                f"won {len(info['cells'])} cell(s): {', '.join(info['cells'])})"
                + ("".join(f" [{n}]" for n in notes))
            ),
        )
        intermediates = []
        for i, act in enumerate(prefix.steps):
            spec = registry.modules[act.module]
            if act.target_mode in ("intermediate_2x", "intermediate_4x") and spec.can_target_budget and spec.budget_field:
                intermediates.append(
                    {
                        "step": f"s{i}",
                        "param": spec.budget_field,
                        "mode": act.target_mode,
                        "is_list": bool(spec.is_budget_list),
                    }
                )
        # Verify plan_recipe with real CLI if binary provided
        if fymesher_bin:
            ok, err = verify_recipe_plan_with_cli(fymesher_bin, recipe_dict, tmp_dir=tmp_root)
            if not ok:
                raise RuntimeError(f"Saved recipe {rel_file} failed CLI plan check: {err}")

        out_path.write_text(json.dumps(recipe_dict, indent=2) + "\n", encoding="utf-8")
        meta = {
            "recipe_id": recipe_dict["id"],
            "file": rel_file,
            "prefix_hash": ph,
            "signature": info["signature"],
            "is_novel": info["is_novel"],
            "matched_hand": info["matched_hand"],
            "classes": sorted(info["classes"]),
            "models": sorted(info["models"]),
            "budgets": sorted(info["budgets"]),
            "cells": info["cells"],
            "mean_reward": round(_mean(info["rewards"]), 4),
            "mean_hand_reward": round(_mean(info["hand_rewards"]), 4),
            "median_mv_vs_best_hand": round(_median(info["mv_ratios"]), 4) if info["mv_ratios"] else None,
            "median_sil_iou_min": round(_median(info["sil_mins"]), 4) if info["sil_mins"] else None,
            "median_normal_dev_deg": round(_median(info["ndevs"]), 2) if info["ndevs"] else None,
            "median_hidden_area": round(_median(info["hiddens"]), 4) if info["hiddens"] else None,
            "median_sliver_area": round(_median(info["slivers"]), 4) if info["slivers"] else None,
            "median_wall_s": round(_median(info["walls"]), 2) if info["walls"] else None,
        }
        if rid in DUPLICATE_OF_HAND:
            meta["is_novel"] = False
            meta["matched_hand"] = DUPLICATE_OF_HAND[rid][0]
            meta["duplicate_of"] = DUPLICATE_OF_HAND[rid][0]
        if rid in NOT_REPRODUCIBLE:
            meta["reproducibility"] = "not_reproducible"
            meta["reproducibility_note"] = NOT_REPRODUCIBLE[rid]
        saved_recipes.append(meta)
        hash_to_saved[ph] = meta
        contract_entries.append(
            {
                "recipe_id": rid,
                "file": rel_file,
                "status": "not_reproducible" if rid in NOT_REPRODUCIBLE else "reproducible",
                "status_note": NOT_REPRODUCIBLE.get(rid),
                "duplicate_of": DUPLICATE_OF_HAND[rid][0] if rid in DUPLICATE_OF_HAND else None,
                "prefix": info["prefix_obj"],
                "intermediates": intermediates,
                "cells": sorted(info["cell_runs"], key=lambda r: r["cell_id"]),
            }
        )

    (found_dir / "export_contract.json").write_text(
        json.dumps(
            {
                "schema": CONTRACT_SCHEMA,
                "reference_budget": REFERENCE_BUDGET,
                "doc": "Per exported recipe: the intermediate stages and the cells it won. Instantiate with "
                "scripts/search/export_contract.py; the recipe files hold the reference instance only.",
                "recipes": contract_entries,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Visual-audit status overrides recorded from Blender EEVEE inspection (sheet_best_6.jpg & sheet_suspicious_6.jpg)
    visual_audit_notes: dict[str, tuple[str, str]] = {
        "found-14-hard-surface-qem": (
            "visual-exploit",
            "Fold-over exploit on wheel_rim_1pct: max_normal_turn_deg=120 flips hub faces inside-out (p95=171.1deg, bake_wrong=0.314).",
        ),
        "found-15-multi-part-hidden-dihedral-tri": (
            "visual-exploit",
            "Component-retirement exploit on flight_helmet_1pct: remesh.tri(guarded) deletes goggles/mask/hose (area_ratio=0.33, sil=0.567).",
        ),
        "found-16-hard-surface-tri": (
            "visual-exploit",
            "Catastrophic part deletion on building_5pct: remesh.tri(guarded) deletes 83% of building area (area_ratio=0.17, sil=0.187).",
        ),
        "found-10-photoscan-visibility-qem": (
            "tested-ok-dead-analysis",
            "Dead analysis quirk: analysis.visibility(dirs=32) is unused by decimate.qem; mesh is byte-identical to game:qem_zero_crease.",
        ),
        "found-09-hard-surface-t210-qem": (
            "tested-caution",
            "Aggressive strip_max_tris=256 breaks 207-comp stall floor on generator_1pct (mv 2x better), but drops small brackets (area_ratio=0.62, 16/207 comps).",
        ),
    }

    # Build explicit routing decision tree in shared `fymesher.search_tree/1` shape
    def _candidates_for_cells(subset: list[dict[str, Any]]) -> list[dict[str, Any]]:
        counts: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for c in subset:
            bf = c["best_found"]["record"]
            if bf and bf["prefix_hash"] in hash_to_saved:
                counts[bf["prefix_hash"]].append(c)
        cands: list[dict[str, Any]] = []
        ordered = sorted(counts.items(), key=lambda kv: (-len(kv[1]), -_mean([x["best_found"]["record"]["reward"]["reward"] for x in kv[1]])))
        for rank_i, (ph, cs) in enumerate(ordered):
            sm = hash_to_saved[ph]
            rs = [float(x["best_found"]["record"]["reward"]["reward"]) for x in cs]
            hrs = [float((x["best_hand"]["record"] or {}).get("reward", {}).get("reward", 0.0)) for x in cs]
            mvs = [
                float(x["best_found"]["record"]["metrics"]["mean_vis"])
                / max(float(x["best_hand"]["record"]["metrics"]["mean_vis"]), 1e-12)
                for x in cs
                if x["best_hand"]["record"] and x["best_hand"]["record"]["metrics"].get("mean_vis")
            ]
            default_status = "tested-best" if rank_i == 0 else "tested-ok"
            ov = visual_audit_notes.get(sm["recipe_id"])
            status = ov[0] if ov else default_status
            if sm.get("reproducibility") == "not_reproducible":
                status = "not_reproducible"  # the audit verdict stays in evidence.visual_audit_status
            ev_obj: dict[str, Any] = {
                "models": sorted({x["model_id"] for x in cs}),
                "budgets": sorted({x["budget_label"] for x in cs}),
                "cells_won": len(cs),
                "mean_reward": round(_mean(rs), 4),
                "mean_best_hand_reward": round(_mean(hrs), 4),
                "median_mean_vis_vs_best_hand": round(_median(mvs), 4) if mvs else None,
                "signature": sm["signature"],
                "is_novel": sm["is_novel"],
            }
            if ov:
                ev_obj["visual_audit"] = ov[1]
                ev_obj["visual_audit_status"] = ov[0]
            if sm.get("duplicate_of"):
                ev_obj["duplicate_of"] = sm["duplicate_of"]
            if sm.get("reproducibility_note"):
                ev_obj["reproducibility_note"] = sm["reproducibility_note"]
            cands.append(
                {
                    "recipe_id": sm["recipe_id"],
                    "file": sm["file"],
                    "status": status,
                    "evidence": ev_obj,
                }
            )
        return cands

    # Partition cells by measurable geometry/topology properties (same explicit routing axes as R4a & B1!)
    def _select_cells(pred) -> list[dict[str, Any]]:
        return [c for c in cells if pred(c, profiles[c["model_id"]]["full"])]

    leaf_open_sheet = _select_cells(lambda c, fp: fp["boundary_edge_share"] >= 0.03 and fp["hidden_area_share"] < 0.05)
    leaf_multipart_high_5 = _select_cells(
        lambda c, fp: fp["components"] >= 10 and fp["hidden_area_share"] >= 0.10 and c["budget_label"] == "5%"
    )
    leaf_multipart_high_1 = _select_cells(
        lambda c, fp: fp["components"] >= 10 and fp["hidden_area_share"] >= 0.10 and c["budget_label"] == "1%"
    )
    leaf_double_shell = _select_cells(
        lambda c, fp: fp["components"] < 10 and fp["hidden_area_share"] >= 0.15
    )
    leaf_cad_hard = _select_cells(
        lambda c, fp: fp["components"] < 10
        and fp["hidden_area_share"] < 0.15
        and fp["boundary_edge_share"] < 0.03
        and c["class"] in ("cad", "hard-surface")
    )
    leaf_scan = _select_cells(
        lambda c, fp: fp["components"] < 10
        and fp["hidden_area_share"] < 0.15
        and fp["boundary_edge_share"] < 0.03
        and c["class"] == "photoscan"
    )
    leaf_organic = _select_cells(
        lambda c, fp: fp["components"] < 10
        and fp["hidden_area_share"] < 0.15
        and fp["boundary_edge_share"] < 0.03
        and c["class"] == "organic"
    )

    tree_doc: dict[str, Any] = {
        "schema": "fymesher.search_tree/1",
        "lane": "FYM-M1",
        "source": "offline recipe tree search (MCTS/UCT + Beam + Random) on 10 public B1 models x 2 budgets (5%, 1%)",
        "counts": {
            "models": len({c["model_id"] for c in cells}),
            "cells": len(cells),
            "found_recipes_saved": len(saved_recipes),
            "novel_recipes_saved": sum(1 for r in saved_recipes if r["is_novel"]),
        },
        "root": {
            "id": "root",
            "question": "open thin sheet vs multi-part hidden assembly vs closed/single-shell mesh?",
            "computed_by": ["metric.info", "analysis.visibility"],
            "branches": [
                {
                    "when": "boundary_edge_share >= 0.03 && hidden_area_share < 0.05",
                    "node": {
                        "id": "thin_sheet_open",
                        "question": None,
                        "candidates": _candidates_for_cells(leaf_open_sheet),
                    },
                },
                {
                    "when": "components >= 10 && hidden_area_share >= 0.10",
                    "node": {
                        "id": "multipart_hidden",
                        "question": "budget_band (5% mid LOD vs 1% extreme coarse LOD where QEM stalls on per-component floors)?",
                        "computed_by": ["budget.tris / metric.info.faces", "budget.tris / metric.info.components"],
                        "branches": [
                            {
                                "when": "budget_ratio >= 0.03",
                                "node": {
                                    "id": "multipart_hidden.mid",
                                    "question": None,
                                    "candidates": _candidates_for_cells(leaf_multipart_high_5),
                                },
                            },
                            {
                                "when": "budget_ratio < 0.03",
                                "node": {
                                    "id": "multipart_hidden.coarse",
                                    "question": None,
                                    "candidates": _candidates_for_cells(leaf_multipart_high_1),
                                },
                            },
                        ],
                    },
                },
                {
                    "when": "components < 10 && hidden_area_share >= 0.15",
                    "node": {
                        "id": "double_shell_single_comp",
                        "question": None,
                        "candidates": _candidates_for_cells(leaf_double_shell),
                    },
                },
                {
                    "when": "default (few components, low hidden area, low boundary share)",
                    "node": {
                        "id": "clean_single_shell",
                        "question": "surface character: sharp CAD/hard-surface vs dense noisy photoscan vs smooth organic?",
                        "computed_by": ["features.dihedral(35)", "metric.info.euler", "provenance"],
                        "branches": [
                            {
                                "when": WHEN_CAD_HARD,
                                "node": {
                                    "id": "clean_single_shell.cad_hard",
                                    "question": None,
                                    "candidates": _candidates_for_cells(leaf_cad_hard),
                                },
                            },
                            {
                                "when": "class == photoscan || (tris >= 80000 && components == 1)",
                                "node": {
                                    "id": "clean_single_shell.photoscan",
                                    "question": None,
                                    "candidates": _candidates_for_cells(leaf_scan),
                                },
                            },
                            {
                                "when": "class == organic || crease_35_share < 0.02",
                                "node": {
                                    "id": "clean_single_shell.organic",
                                    "question": None,
                                    "candidates": _candidates_for_cells(leaf_organic),
                                },
                            },
                        ],
                    },
                },
            ],
        },
        "lomo_summary": lomo_doc.get("rows", []) if lomo_doc else [],
    }

    tree_path = tree_dir / "search_tree.json"
    tree_path.write_text(json.dumps(tree_doc, indent=2) + "\n", encoding="utf-8")
    return saved_recipes, tree_doc


def select_visual_audit_items(cells: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Pick the 6 best found recipes and the 6 most suspicious high-scoring recipes for Blender inspection."""
    models_by_id = {m.id: m for m in B1_MODELS}

    # 1. 6 Best: maximize gain over default & best hand, preferring diverse models!
    best_pool: list[dict[str, Any]] = []
    for c in cells:
        bf = c["best_found"]["record"]
        bh = c["best_hand"]["record"]
        if not bf or not bf["reward"]["passed_guards"] or not bf.get("output_mesh_path"):
            continue
        def_r = 0.0
        for hr in c["hand_recipes"]:
            if hr["recipe_id"] == "builtin:decimate":
                def_r = float(hr["full"]["reward"]["reward"])
                break
        bh_r = float(bh["reward"]["reward"]) if bh else 0.0
        bf_r = float(bf["reward"]["reward"])
        gain_hand = bf_r - bh_r
        gain_def = bf_r - def_r
        m = models_by_id[c["model_id"]]
        best_pool.append(
            {
                "cell_id": c["cell_id"],
                "model_id": c["model_id"],
                "short": c["short"],
                "class": c["class"],
                "budget_label": c["budget_label"],
                "budget_tris": c["budget_tris"],
                "input_mesh": str(m.path()),
                "az_deg": m.az_deg,
                "el_deg": m.el_deg,
                "rot_xyz_deg": list(m.rot_xyz_deg),
                "hand_id": c["best_hand"]["recipe_id"],
                "hand_mesh": bh.get("output_mesh_path", "") if bh else "",
                "hand_reward": round(bh_r, 4),
                "hand_metrics": bh["metrics"] if bh else {},
                "found_mesh": bf["output_mesh_path"],
                "found_hash": bf["prefix_hash"],
                "found_sig": bf["prefix_signature"],
                "found_reward": round(bf_r, 4),
                "found_metrics": bf["metrics"],
                "default_reward": round(def_r, 4),
                "gain_vs_hand": round(gain_hand, 4),
                "gain_vs_default": round(gain_def, 4),
                "is_novel": bool(c["best_found"]["is_novel"]),
                "rank_key": (1 if c["best_found"]["is_novel"] else 0, round(gain_hand, 3), round(gain_def, 3), bf_r),
            }
        )

    best_pool.sort(key=lambda x: x["rank_key"], reverse=True)
    best_6: list[dict[str, Any]] = []
    used_models: set[str] = set()
    for item in best_pool:
        if item["model_id"] not in used_models:
            best_6.append(item)
            used_models.add(item["model_id"])
        if len(best_6) == 6:
            break
    for item in best_pool:
        if len(best_6) == 6:
            break
        if item not in best_6:
            best_6.append(item)

    # 2. 6 Most Suspicious: high-scoring guard-passing promoted candidates with highest suspicion_score
    susp_pool: list[dict[str, Any]] = []
    for c in cells:
        bh = c["best_hand"]["record"]
        m = models_by_id[c["model_id"]]
        for p in c["promoted_full"]:
            fr = p["full"]
            rr = fr["reward"]
            if not rr["passed_guards"] or rr["reward"] < 0.40 or not fr.get("output_mesh_path"):
                continue
            ss = float(rr.get("suspicion_score", 0.0))
            reasons = list(rr.get("suspicion_reasons", []))
            # Also explicitly flag crane-sdcc-building (known concave n-gon fan-triangulation blind spot)
            if c["model_id"] == "crane-sdcc-building":
                ss += 0.75
                reasons.append("concave_ngon_fan_loader_blindspot")
            if ss <= 0.0:
                continue
            susp_pool.append(
                {
                    "cell_id": c["cell_id"],
                    "model_id": c["model_id"],
                    "short": c["short"],
                    "class": c["class"],
                    "budget_label": c["budget_label"],
                    "budget_tris": c["budget_tris"],
                    "input_mesh": str(m.path()),
                    "az_deg": m.az_deg,
                    "el_deg": m.el_deg,
                    "rot_xyz_deg": list(m.rot_xyz_deg),
                    "hand_id": c["best_hand"]["recipe_id"],
                    "hand_mesh": bh.get("output_mesh_path", "") if bh else "",
                    "hand_reward": round(float(bh["reward"]["reward"]), 4) if bh else 0.0,
                    "hand_metrics": bh["metrics"] if bh else {},
                    "found_mesh": fr["output_mesh_path"],
                    "found_hash": fr["prefix_hash"],
                    "found_sig": fr["prefix_signature"],
                    "found_reward": round(float(rr["reward"]), 4),
                    "found_metrics": fr["metrics"],
                    "suspicion_score": round(ss, 4),
                    "suspicion_reasons": reasons,
                }
            )

    susp_pool.sort(key=lambda x: (x["suspicion_score"], x["found_reward"]), reverse=True)
    susp_6: list[dict[str, Any]] = []
    used_cell_susp: set[str] = set()
    used_model_susp: set[str] = set()
    for item in susp_pool:
        if item["model_id"] not in used_model_susp:
            susp_6.append(item)
            used_model_susp.add(item["model_id"])
            used_cell_susp.add(item["cell_id"])
        if len(susp_6) == 6:
            break
    for item in susp_pool:
        if len(susp_6) == 6:
            break
        if item["cell_id"] not in used_cell_susp:
            susp_6.append(item)
            used_cell_susp.add(item["cell_id"])
    for item in susp_pool:
        if len(susp_6) == 6:
            break
        if item not in susp_6:
            susp_6.append(item)

    return {"best_6": best_6, "suspicious_6": susp_6}


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze FYM-M1 results and export recipes + search_tree.json")
    ap.add_argument("--out", default=str(REPO_ROOT / "out" / "search_v01"), help="Search output dir")
    ap.add_argument("--export-only", action="store_true", help="Only (re-)write recipes/found/*, export_contract.json and search_tree.json from the stored cells")
    ap.add_argument("--bin", default="", help="Optional fymesher binary path to verify saved recipes/found/*.json")
    ap.add_argument("--tmp", default=os.environ.get("TMPDIR", ""), help="Temp directory")
    args = ap.parse_args()

    out_dir = Path(args.out)
    tmp_root = Path(args.tmp) if args.tmp else (out_dir / "_tmp")
    tmp_root.mkdir(parents=True, exist_ok=True)

    modules_json = json.loads((out_dir / "cli_modules.json").read_text(encoding="utf-8"))
    registry = build_fymesher_registry(modules_json)

    profiles: dict[str, dict[str, Any]] = {}
    for p in sorted((out_dir / "profiles").glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        profiles[d["id"]] = d

    cells: list[dict[str, Any]] = []
    for m in B1_MODELS:
        for blbl, _bt in m.budgets():
            cid = f"{m.short}_{blbl.replace('%', 'pct')}"
            cp = out_dir / "cells" / f"{cid}.json"
            if cp.is_file():
                cells.append(json.loads(cp.read_text(encoding="utf-8")))

    lomo_p = out_dir / "lomo_transfer.json"
    lomo_doc = json.loads(lomo_p.read_text(encoding="utf-8")) if lomo_p.is_file() else None
    lomo_by_cell = {r["cell_id"]: r for r in (lomo_doc or {}).get("rows", [])}

    if args.export_only:
        saved_recipes, _tree = export_found_recipes_and_tree(
            cells=cells, profiles=profiles, lomo_doc=lomo_doc, registry=registry,
            fymesher_bin=args.bin or None, tmp_root=tmp_root,
        )
        print(f"Exported {len(saved_recipes)} recipes (export-only)")
        return 0

    # 1. Engine comparison aggregate (re-computed strictly over proxy-passing promoted candidates)
    engine_agg: dict[str, Any] = {}
    per_cell_eng_best: dict[str, dict[str, float]] = {}
    for c in cells:
        cid = c["cell_id"]
        promo_full_by_h = {p["full"]["prefix_hash"]: float(p["full"]["reward"]["reward"]) for p in c["promoted_full"]}
        per_cell_eng_best[cid] = {}
        for ename in ("mcts_uct", "beam_w4", "beam_w8", "random"):
            tr = c["engines"][ename]["trace"]
            # Only candidates that actually passed on proxy and were promoted!
            passing_tr = [tp for tp in tr if float(tp["proxy_reward"]) > 0.0 and tp["prefix_hash"] in promo_full_by_h]
            best_f = max((promo_full_by_h[tp["prefix_hash"]] for tp in passing_tr), default=0.0)
            per_cell_eng_best[cid][ename] = best_f

    for ename in ("mcts_uct", "beam_w4", "beam_w8", "random"):
        p_rs = [float(c["engines"][ename]["best_reward"]) for c in cells]
        f_top1 = [float(c["engines"][ename]["top1_proxy_full_reward"]) for c in cells]
        f_top5 = [float(c["engines"][ename]["top5_promoted_full_reward"]) for c in cells]
        f_best = [per_cell_eng_best[c["cell_id"]][ename] for c in cells]
        evals_best = [int(c["engines"][ename]["evals_to_best"]) for c in cells]
        wall_best = [float(c["engines"][ename]["wall_to_best_s"]) for c in cells]
        own_w = [float(c["engines"][ename]["own_total_wall_s"]) for c in cells]
        unsh_w = [float(c["engines"][ename]["unshared_total_wall_s"]) for c in cells]
        saved_w = [float(c["engines"][ename]["own_saved_wall_s"]) for c in cells]
        hits = [int(c["engines"][ename]["own_prefix_hits"]) for c in cells]
        wins = 0
        for c in cells:
            cid = c["cell_id"]
            all_best = max(per_cell_eng_best[cid][e] for e in ("mcts_uct", "beam_w4", "beam_w8", "random"))
            if per_cell_eng_best[cid][ename] >= all_best - 1e-4:
                wins += 1
        engine_agg[ename] = {
            "cells": len(cells),
            "wins_or_ties_full": wins,
            "mean_proxy_reward": round(_mean(p_rs), 4),
            "mean_top1_proxy_full_reward": round(_mean(f_top1), 4),
            "mean_top5_promoted_full_reward": round(_mean(f_top5), 4),
            "mean_best_full_reward": round(_mean(f_best), 4),
            "median_best_full_reward": round(_median(f_best), 4),
            "median_evals_to_best": round(_median([float(x) for x in evals_best]), 1),
            "median_wall_to_best_s": round(_median(wall_best), 2),
            "total_own_wall_s": round(sum(own_w), 1),
            "total_unshared_wall_s": round(sum(unsh_w), 1),
            "total_saved_wall_s": round(sum(saved_w), 1),
            "cache_saving_pct": round(100.0 * sum(saved_w) / max(sum(unsh_w), 1e-9), 2),
            "total_prefix_hits": sum(hits),
        }

    # 2. Proxy-vs-full rank calibration
    rhos_all = [c["proxy_vs_full"]["spearman_all"] for c in cells if c["proxy_vs_full"]["spearman_all"] is not None]
    taus_all = [c["proxy_vs_full"]["kendall_all"] for c in cells if c["proxy_vs_full"]["kendall_all"] is not None]
    rhos_pass = [c["proxy_vs_full"]["spearman_pass"] for c in cells if c["proxy_vs_full"]["spearman_pass"] is not None]
    proxy_cal = {
        "total_paired": sum(int(c["proxy_vs_full"]["n_paired"]) for c in cells),
        "total_both_pass": sum(int(c["proxy_vs_full"]["n_both_pass"]) for c in cells),
        "median_spearman_all": round(_median(rhos_all), 4) if rhos_all else None,
        "mean_spearman_all": round(_mean(rhos_all), 4) if rhos_all else None,
        "median_kendall_all": round(_median(taus_all), 4) if taus_all else None,
        "median_spearman_pass": round(_median(rhos_pass), 4) if rhos_pass else None,
        "mean_spearman_pass": round(_mean(rhos_pass), 4) if rhos_pass else None,
        "per_cell": {c["cell_id"]: c["proxy_vs_full"] for c in cells},
    }

    # 3. Online cost model (hydrate any missing 60s/10m frontier candidates if CLI binary given)
    hydrated_full = (
        _hydrate_online_candidates(
            cells=cells,
            profiles=profiles,
            registry=registry,
            fymesher_bin=args.bin,
            out_dir=out_dir,
            tmp_root=tmp_root,
        )
        if args.bin
        else None
    )
    online_model = compute_online_cost_model(cells, profiles, lomo_by_cell, hydrated_full=hydrated_full)

    # 4. Export recipes/found/*.json + recipes/tree/search_tree.json
    saved_recipes, tree_doc = export_found_recipes_and_tree(
        cells=cells,
        profiles=profiles,
        lomo_doc=lomo_doc,
        registry=registry,
        fymesher_bin=args.bin or None,
        tmp_root=tmp_root,
    )

    # 5. Select 6 best + 6 most suspicious for Blender rendering
    audit_sel = select_visual_audit_items(cells)

    analysis = {
        "n_cells": len(cells),
        "engine_comparison": engine_agg,
        "proxy_calibration": proxy_cal,
        "online_cost_model": online_model,
        "saved_found_recipes": saved_recipes,
        "lomo": lomo_doc,
        "visual_audit_selection": audit_sel,
    }
    (out_dir / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_dir / 'analysis.json'}, {len(saved_recipes)} recipes in recipes/found/, and recipes/tree/search_tree.json")
    print("Engine comparison:", json.dumps(engine_agg, indent=2))
    print("Proxy calibration:", json.dumps({k: v for k, v in proxy_cal.items() if k != "per_cell"}, indent=2))
    print(f"Visual audit: {len(audit_sel['best_6'])} best + {len(audit_sel['suspicious_6'])} suspicious selected")
    return 0


if __name__ == "__main__":
    sys.exit(main())
