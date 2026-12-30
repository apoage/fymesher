#!/usr/bin/env python3
"""FYM-RT1: produce recipes/tree/router_v1.json MECHANICALLY from a list of cells (no hand-set cut values).

    python3 scripts/router/fit_tree.py --cells scripts/router/data/cells_v1.json --out recipes/tree/router_v1.json
    python3 scripts/router/fit_tree.py --cells ... --holdout MODEL --out held_out_tree.json   # leave-one-MODEL-out

A cell = one (model, budget): measured input properties, the input's self-score (guard anchors) and, per arm, the scored
bench-score row. Loss of an arm in a cell = mean_vis / best usable mean_vis of that cell (1.0 = best); an arm that is
unusable or fails a guard (route.guard_reasons: the same function the router applies online) scores PENALTY.
The fit is a greedy depth-limited tree of axis-aligned cuts (cut values rounded to 2 significant figures so they read),
subject to a measurement-scale minimum-gap rule (MIN_ABS_GAP + MIN_REL_GAP) so noise-level splits never enter the tree.
A leaf's ranking = arms sorted by shrunken mean loss; every internal split node also records `fallback_ranking` over its
training cells, and `fit.global_ranking` gives the global order used by route.py's single capped widening wave (after
untried families under default `--pick diverse`, or directly under `--pick rank`).
`fit()` takes the cells it is given and nothing else: held-out models are removed BEFORE it is called, `forbid_models`
fails closed if any held-out model appears in the fit inputs, and the output lists the models it saw (`fitted_on_models`).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import route  # noqa: E402

CELLS_SCHEMA = "fymesher.router_cells/1"
PENALTY = 5.0
LOSS_CAP = 4.0
FIT_PROPS = ("boundary_edge_share", "hidden_area_share", "budget_ratio", "tris_per_component", "components",
             "closed_manifold", "crease35_length", "crease15_share", "genus")
# FYM-RT2 leaf ranking (stated in the tree file under fit.ranking_formula): shrunk estimate
#   score(arm, leaf) = w * leaf_mean_loss(arm) + (1 - w) * global_mean_loss(arm),  w = n_models / (n_models + SHRINK_MODELS)
# n_models = distinct MODELS in the leaf (the 3 budgets of one model are not independent evidence). A leaf with
# SHRINK_MODELS = 3 models weighs half; one with MIN_LEAF_MODELS = 3 models is the smallest a split may create.
# Both are fixed a priori (not tuned on the held-out result).
SHRINK_MODELS = 3.0
MIN_LEAF_MODELS = 3
RANKING_FORMULA = ("score = w * leaf_mean_loss + (1 - w) * global_mean_loss, w = n_models / (n_models + shrink_models); "
                   "n_models = distinct models in the leaf; lower score ranks first; ties by arm name")
# Minimum-gap rule: reject candidate split (lo, hi) unless (hi - lo) >= MIN_ABS_GAP[prop] AND
# (hi - lo) >= MIN_REL_GAP * max(|lo|, |hi|). Derived from property units / measurement precision (NOT from the cells):
#   - [0, 1] shares: 0.01 (1 percentage point; self bench-score ray visibility noise is ~1e-3, score.HIDDEN_DELTA=0.05)
#   - counts: 1.0 (at least 1 triangle/component)
#   - crease35_length (length / sqrt(area); a unit cube is 4.9): 0.1, one fiftieth of that cube
#   - binary indicator: 0.5 (always satisfied by 0 vs 1)
#   - relative gap: 0.10 (10% separation avoids knife-edge cuts such as 207 vs 210 components)
MIN_ABS_GAP: dict[str, float] = {
    "boundary_edge_share": 0.01,
    "hidden_area_share": 0.01,
    "budget_ratio": 0.01,
    "tris_per_component": 1.0,
    "components": 1.0,
    "closed_manifold": 0.5,
    "crease35_length": 0.1,
    "crease15_share": 0.01,
    "genus": 1.0,
}
MIN_REL_GAP = 0.10

PROP_TEXT = {
    "boundary_edge_share": "open-edge share of the input = boundary_edges / (1.5 * tris)",
    "hidden_area_share": "area share of input faces no view sees (self bench-score, hidden_area_share)",
    "budget_ratio": "budget / input tris",
    "tris_per_component": "budget / max(components, 1)",
    "components": "edge-connected components of the input (fymesher info)",
    "closed_manifold": "1 if the input is closed and manifold (fymesher info), else 0",
    "crease35_length": "length of the input feature edges at 35 deg (dihedral > 35 deg + boundary/non-manifold) / sqrt(area) = fymesher features --mode dihedral --angle 35 --length-per-area: feature_length_per_sqrt_area (does not depend on tessellation)",
    "crease15_share": "share of input feature edges at 15 deg (dihedral > 15 deg + boundary/non-manifold) = fymesher features --mode dihedral --angle 15 feature_edges / info topology.edges",
    "genus": "genus of the input = (2 * components - euler) / 2, measured only when the input is closed and manifold (fymesher info topology.euler), else not measured",
}
MEASURABLE = [
    {"name": "tris", "source": "fymesher info: topology.faces"},
    {"name": "components", "source": "fymesher info: topology.components"},
    {"name": "boundary_edges", "source": "fymesher info: topology.boundary_edges"},
    {"name": "closed_manifold", "source": "fymesher info: topology.closed_manifold (0/1)"},
    {"name": "boundary_edge_share", "source": "derived: boundary_edges / (1.5 * tris)"},
    {"name": "hidden_area_share", "source": "fymesher bench-score input input: metrics.hidden_area_share"},
    {"name": "budget_ratio", "source": "derived: budget / tris"},
    {"name": "tris_per_component", "source": "derived: budget / max(components, 1)"},
    {"name": "crease35_length", "source": "fymesher features --mode dihedral --angle 35 --length-per-area: feature_length_per_sqrt_area (docs/API.md `fymesher features`)"},
    {"name": "crease15_share", "source": "fymesher features --mode dihedral --angle 15: feature_edges / fymesher info: topology.edges"},
    {"name": "genus", "source": "fymesher info: topology.euler, components (closed manifold inputs only; docs/API.md topology_report)"},
    {"name": "want", "source": "CLI flag --want (tris default | quads)"},
]
# tris-output pool: builtin / voxel arms + every recipes/game recipe. Not in the pool: bl_* (Blender), builtin:remesh and
# builtin:remesh-quad-dominant (output is not a plain triangle mesh at the budget), recipes/found (intermediate stage
# targets are absolute numbers: they need scripts/search/export_contract.py instantiation, not --set budget.tris).
POOL_BUILTIN = ("builtin:decimate", "builtin:decimate-vis", "builtin:game-multipart", "builtin:work", "vc_ours")


def in_pool(arm: str) -> bool:
    return arm in POOL_BUILTIN or arm.startswith("recipe:recipes/game/")


def cell_losses(cell: Mapping[str, Any], pool: Sequence[str]) -> dict[str, float]:
    """arm -> loss in this cell (1.0 = the best usable arm)."""
    b = int(cell["budget"])
    selfrow = cell["input_metrics"]
    arms = cell["arms"]
    comp = arms.get(route.COMPARATOR_ARM)
    comp_m = route.comparator_for(comp, selfrow, b)
    ok: dict[str, float] = {}
    for a in pool:
        r = arms.get(a)
        if r is None:
            continue
        if not route.guard_reasons(r, selfrow, b, comp_m if a != route.COMPARATOR_ARM else None):
            ok[a] = float(r["mean_vis"])
    best = min(ok.values()) if ok else None
    out: dict[str, float] = {}
    for a in pool:
        if a in ok and best is not None:
            out[a] = min(LOSS_CAP, ok[a] / best if best > 0 else 1.0)
        else:
            out[a] = PENALTY
    return out


def _leaf_cost(L: list[dict[str, float]], pool: Sequence[str]) -> float:
    return min(sum(c[a] for c in L) for a in pool) if L else 0.0


def _round2(x: float) -> float:
    return float(f"{x:.2g}")


def _valid_gap(prop: str, lo: float, hi: float, min_abs_gap: Mapping[str, float], min_rel_gap: float) -> bool:
    """True iff adjacent distinct values (lo, hi) satisfy both absolute and relative minimum-gap floors."""
    gap = hi - lo
    abs_floor = float(min_abs_gap.get(prop, 0.0))
    rel_floor = float(min_rel_gap) * max(abs(lo), abs(hi))
    return gap >= abs_floor and gap >= rel_floor


def _best_split(idx: list[int], cells: list[Mapping[str, Any]], losses: list[dict[str, float]], pool: Sequence[str],
                min_leaf: int, min_abs_gap: Mapping[str, float], min_rel_gap: float, min_leaf_models: int = 1, props: Sequence[str] = ()):
    base = _leaf_cost([losses[i] for i in idx], pool)
    best = None
    for prop in (props or FIT_PROPS):
        vals = sorted({cells[i]["props"][prop] for i in idx if cells[i]["props"].get(prop) is not None})
        for lo, hi in zip(vals, vals[1:]):
            if not _valid_gap(prop, float(lo), float(hi), min_abs_gap, min_rel_gap):
                continue
            cut = _round2((lo + hi) / 2.0)
            if not (lo < cut <= hi):
                continue
            left = [i for i in idx if cells[i]["props"].get(prop) is not None and cells[i]["props"][prop] < cut]
            right = [i for i in idx if i not in set(left)]
            if len(left) < min_leaf or len(right) < min_leaf:
                continue
            if (len({cells[i]["model"] for i in left}) < min_leaf_models
                    or len({cells[i]["model"] for i in right}) < min_leaf_models):
                continue
            cost = _leaf_cost([losses[i] for i in left], pool) + _leaf_cost([losses[i] for i in right], pool)
            key = (cost, FIT_PROPS.index(prop) if prop in FIT_PROPS else len(FIT_PROPS), cut)
            if best is None or key < best[0]:
                best = (key, prop, cut, left, right)
    if best is None:
        return None
    return best[0][0], base, best[1], best[2], best[3], best[4]


def leaf_weight(n_models: int, shrink_models: float) -> float:
    return n_models / (n_models + shrink_models) if n_models + shrink_models > 0 else 0.0


def _rank_arms(idx: list[int], cells: Sequence[Mapping[str, Any]], losses: list[dict[str, float]],
               pool: Sequence[str], glob: Mapping[str, float], shrink_models: float) -> tuple[list[str], dict[str, float]]:
    n = max(len(idx), 1)
    w = leaf_weight(len({cells[i]["model"] for i in idx}), shrink_models)
    score = {a: w * (sum(losses[i][a] for i in idx) / n) + (1.0 - w) * glob[a] for a in pool}
    ranked = sorted(pool, key=lambda a: (score[a], a))
    return ranked, score


def _leaf(idx: list[int], cells, losses, pool, glob: Mapping[str, float], leaf_id: str, shrink: float, top: int,
          evidence_source: str):
    n = len(idx)
    ranked_all, score = _rank_arms(idx, cells, losses, pool, glob, shrink)
    n_models = len({cells[i]["model"] for i in idx})
    ranked = ranked_all[:top]
    models = sorted({cells[i]["model"] for i in idx})
    return {
        "id": leaf_id,
        "question": None,
        # FYM-RT4: the full ranking (every pool arm) so route.py --pick diverse can take the best of each family
        "ranking_all": ranked_all,
        "candidates": [
            {
                "rank": r + 1,
                "arm": a,
                "recipe_id": a,
                "status": "fitted",
                "evidence": {
                    "source": evidence_source,
                    "leaf_cells": n,
                    "leaf_n_models": n_models,
                    "leaf_weight": round(leaf_weight(n_models, shrink), 4),
                    "global_mean_loss": round(glob[a], 4),
                    "leaf_models": models,
                    "mean_loss_in_leaf": round(sum(losses[i][a] for i in idx) / max(n, 1), 4),
                    "shrunk_score": round(score[a], 4),
                    "wins_in_leaf": sum(1 for i in idx if losses[i][a] <= 1.0 + 1e-12),
                },
            }
            for r, a in enumerate(ranked)
        ],
    }


def _quad_leaf() -> dict[str, Any]:
    return {
        "id": "rt.quads",
        "question": "--want quads: quad output requested",
        "candidates": [
            {
                "rank": 1,
                "arm": "builtin:remesh-quad-dominant",
                "recipe_id": "builtin:remesh-quad-dominant",
                "status": "measured-single-source",
                "evidence": {
                    "source": "docs/BEAT_BLENDER.md sec 1 (29/30 ok) + scripts/router/README.md --want quads 3-model check (2/3 guard wins; failed open-scan S1c guards on 1/3)",
                },
            },
            {
                "rank": 2,
                "arm": "builtin:remesh-quad",
                "recipe_id": "builtin:remesh-quad",
                "status": "measured-single-source",
                "evidence": {
                    "source": "scripts/router/README.md --want quads 3-model check (identical metrics to builtin:remesh-quad-dominant on 3/3 models)",
                },
            },
            {
                "rank": 3,
                "arm": "builtin:remesh-quad+flow",
                "recipe_id": "builtin:remesh-quad",
                "set": ["quad.integer_solver=flow"],
                "status": "measured-single-source",
                "evidence": {
                    "source": "FYM-QF3 integer_solver=flow; scripts/router/README.md --want quads 3-model check (99.8-100% quads hitting budget on 3/3, 0/3 guard wins: extra component / open boundary / open-scan S1c)",
                },
            },
        ],
    }


def prefilter_evidence(cells: Sequence[Mapping[str, Any]], pool: Sequence[str]) -> list[dict[str, Any]]:
    """FYM-RT4: per route.PREFILTER_RULES rule, over the cells given (the fit cells): in how many cells the rule fires,
    and in how many of those the family it skips had an arm passing the guards / held the cell's best passing arm."""
    out: list[dict[str, Any]] = []
    for r in route.PREFILTER_RULES:
        fam_arms = [a for a in pool if route.family_of(a) == r["family"]]
        fired = passed = best = 0
        for c in cells:
            if not route.prefilter(c["props"], [r]):
                continue
            fired += 1
            b, selfrow, arms = int(c["budget"]), c["input_metrics"], c["arms"]
            comp = route.comparator_for(arms.get(route.COMPARATOR_ARM), selfrow, b)
            ok = {a: float(arms[a]["mean_vis"]) for a in pool if a in arms
                  and not route.guard_reasons(arms[a], selfrow, b, comp if a != route.COMPARATOR_ARM else None)}
            if any(a in ok for a in fam_arms):
                passed += 1
            if ok and route.family_of(min(ok, key=lambda a: (ok[a], a))) == r["family"]:
                best += 1
        out.append({
            "family": r["family"], "rule": f"{r['prop']} {r['op']} {r['value']}", "text": r["text"],
            "cells_fired": fired, "family_passed_when_skipped": passed, "family_best_when_skipped": best,
            "evidence_text": f"fires on {fired}/{len(cells)} fit cells; family passed the guards in {passed} of them, "
                             f"held the best passing arm in {best}",
        })
    return out


def fit(cells: Sequence[Mapping[str, Any]], *, max_depth: int = 2, min_leaf: int = 4, min_gain: float = 1.0,
        shrink: float = SHRINK_MODELS, top: int = 5, min_leaf_models: int = MIN_LEAF_MODELS, props: Sequence[str] = FIT_PROPS, min_abs_gap: Mapping[str, float] | None = None,
        min_rel_gap: float = MIN_REL_GAP, forbid_models: Sequence[str] = (),
        evidence_source: str = "fit_tree.py over live cells (scripts/router/data/cells_v1.json)") -> dict[str, Any]:
    """Fit from exactly these cells. Fails closed if any model in `forbid_models` appears in `cells`."""
    cells = list(cells)
    if not cells:
        raise ValueError("no cells to fit")
    if forbid_models:
        leaked = sorted({c["model"] for c in cells} & set(forbid_models))
        if leaked:
            raise ValueError(f"held-out model(s) present in fit inputs: {leaked}")
    gaps = dict(MIN_ABS_GAP) if min_abs_gap is None else dict(min_abs_gap)
    pool = sorted({a for c in cells for a in c["arms"] if in_pool(a)})
    if not pool:
        raise ValueError("no pool arms present in cells")
    losses = [cell_losses(c, pool) for c in cells]
    glob = {a: sum(l[a] for l in losses) / len(losses) for a in pool}
    counter = [0]

    def build(idx: list[int], depth: int, name: str) -> dict[str, Any]:
        counter[0] += 1
        sp = _best_split(idx, cells, losses, pool, min_leaf, gaps, min_rel_gap, min_leaf_models, props) if depth < max_depth else None
        if sp is None or sp[1] - sp[0] < min_gain:
            return _leaf(idx, cells, losses, pool, glob, f"rt.leaf{counter[0]}", shrink, top, evidence_source)
        _, _, prop, cut, left, right = sp
        # Store parent fallback order (NOT under key 'candidates', so tree-leaf walkers never mistake a split for a leaf)
        parent_ranked, _ = _rank_arms(idx, cells, losses, pool, glob, shrink)
        node = {
            "id": f"rt.split{counter[0]}",
            "question": f"{prop} < {cut}?  ({PROP_TEXT[prop]})",
            "computed_by": "route.py measure()",
            "fallback_ranking": parent_ranked,
            "branches": [
                {"when": {"prop": prop, "op": "<", "value": cut}, "when_text": f"{prop} < {cut}",
                 "node": build(left, depth + 1, name + "L")},
                {"when": {"always": True}, "when_text": f"{prop} >= {cut} (or not measured)",
                 "node": build(right, depth + 1, name + "R")},
            ],
        }
        return node

    body = build(list(range(len(cells))), 0, "r")
    gl = sorted(pool, key=lambda a: (glob[a], a))
    return {
        "schema": "fymesher.search_tree/1",
        "lane": "FYM-RT2",
        "tree_version": "router_v1",
        "source_doc": "docs/design/ROUTER_v03.md section 2; fit: scripts/router/fit_tree.py",
        "note": "GENERATED by scripts/router/fit_tree.py; do not edit by hand (edit the cells or the fitter). "
                "Levels 1-2 of ROUTER_v03 (source type, deforming-or-static) are not measurable today: not branched. "
                "Level 3 = the property cuts, level 4 (budget band) = the budget_ratio / tris_per_component cuts, level 5 = ranked leaves.",
        "fit": {
            "max_depth": max_depth,
            "min_leaf": min_leaf,
            "min_gain": min_gain,
            "shrink_models": shrink,
            "min_leaf_models": min_leaf_models,
            "props": list(props),
            "ranking_formula": RANKING_FORMULA,
            "penalty": PENALTY,
            "loss_cap": LOSS_CAP,
            "min_abs_gap": gaps,
            "min_rel_gap": min_rel_gap,
            "cells": len(cells),
            "fitted_on_models": sorted({c["model"] for c in cells}),
            "pool": pool,
            "global_ranking": gl,
            "prefilter": prefilter_evidence(cells, pool),
        },
        "measurable_properties": MEASURABLE,
        "excluded_from_pool": {
            "bl_*": "Blender arms: the comparison target, not ours",
            "builtin:remesh, builtin:remesh-quad-dominant": "not a triangle mesh at the budget (quad output only via --want quads)",
            "recipes/found/*": "absolute intermediate stage targets need export_contract.py instantiation; not routed here",
            "protect arm (decimate.qem protect, FYM-X1)": "loses on error at equal face counts (docs/research/PROTECTED_DECIMATION_v01.md): no leaf routes to it",
        },
        "root": {
            "id": "rt.root",
            "question": "quads requested?",
            "branches": [
                {"when": {"prop": "want", "op": "==", "value": "quads"}, "when_text": "want == quads", "node": _quad_leaf()},
                {"when": {"always": True}, "when_text": "want == tris (default)", "node": body},
            ],
        },
    }


def load_cells(path: Path) -> list[dict[str, Any]]:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if doc.get("schema") != CELLS_SCHEMA:
        raise ValueError(f"cells schema must be {CELLS_SCHEMA!r}")
    return doc["cells"]


def holdout(cells: Sequence[Mapping[str, Any]], model: str) -> list[Mapping[str, Any]]:
    rest = [c for c in cells if c["model"] != model]
    if len(rest) == len(cells):
        raise ValueError(f"model {model!r} not in cells")
    return rest


def fit_holdout(cells: Sequence[Mapping[str, Any]], model: str, **kw: Any) -> dict[str, Any]:
    """Remove every cell of `model` BEFORE fitting and assert fail-closed inside `fit()`."""
    held = holdout(cells, model)
    return fit(held, forbid_models=(model,), **kw)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--holdout", help="leave this model out of the fit")
    a = ap.parse_args(argv)
    cells = load_cells(a.cells)
    if a.holdout:
        tree = fit_holdout(cells, a.holdout)
    else:
        tree = fit(cells)
    a.out.write_text(json.dumps(tree, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    print(f"fit_tree: {tree['fit']['cells']} cells, models {tree['fit']['fitted_on_models']} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
