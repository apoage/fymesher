#!/usr/bin/env python3
"""FYM-RT1 router: ONE explicit tree + measured selection (best-of-k against the input).

    python3 scripts/router/route.py --in MESH --budget N --out DIR [--k 3] [--tree recipes/tree/router_v1.json]
                                    [--no-arbiter] [--time-cap-s 600] [--want tris|quads] [--widen-m 3]
                                    [--pick diverse|rank] [--second-try closest|near_miss|off]
                                    [--purpose NAME] [--screen-px 256] [--m2 on|off] [--families +structure]
                                    [--consolidate off|auto|on] [--consolidate-rule layers|r5]
                                    [--wt-preference absolute|banded|wide] [--inner-parts keep|drop]
                                    [--source auto|generated|authored]
                                    [--progress stderr|fd:N|PATH] [--fymesher CLI]

1. measure the properties the tree names (fymesher info + a self bench-score of the input: nothing else, no hidden
   heuristics: every property used is listed in the tree file's `measurable_properties`);
2. walk the tree (first matching branch wins; every cut value and the measured value go into route.json);
3. run the leaf's k candidates (round-robin over recipe families under default `--pick diverse`, skipping pre-filtered
   families; top-k by leaf rank under `--pick rank`) through `fymesher run` (budget passed as `--set budget.tris=N`,
   exactly as the benchmark arms do), score each against the INPUT with `fymesher bench-score`, apply the guards
   (absolute guards against the input, plus `score.comparative_guard_reasons` against the plain-decimation comparator),
   keep the best `mean_vis` of those that pass;
4. if every initial leaf candidate fails the guards (arbiter mode), widen by ONE wave of `--widen-m` (default 3)
   untried candidates — best untried arm of each untried family first, then by global rank under default `--pick diverse`
   (next m by global rank under `--pick rank`; quads: leaf remainder; FYM-RT2 cap: a second wave is never run; recorded
   under `widening`);
4b. FYM-RT5: if the wave ran and still nothing passes (diverse, tris), a within-family second try runs at most 2
   next-ranked arms of tried families (`--second-try closest`, the default: families whose arm gave a usable on-budget
   mesh that failed quality guards only; `near_miss`: an arm failed exactly one guard within 20 % of its limit; `off`:
   RT4 behaviour), recorded under `second_try`;
5. write the chosen mesh and route.json (schema fymesher.route/1; each written under a temp name, then renamed; a previous
   run's router outputs in --out are removed first, once the arguments are accepted). If still nothing passes: status
   `no_candidate_passed`, exit 3, and the best guard-FAILING candidate is written as `routed_best_failing.<ext>`
   with its failing guards under `best_failing` in route.json (never presented as a pass).

Deterministic (no randomness; tie -> lower rank). Refuses out == in and --time-cap-s <= 0; writes only below --out (created
only after the argument checks). A budget >= the input face count is accepted and noted under `notes` in route.json.
Exit codes: 0 ok, 2 refused / bad arguments, 3 no candidate passed the guards (see best_failing in route.json).
FYM-WT1 (WATERTIGHT RULE): an arm whose `fymesher run` reports `watertight_check.opened` without `open_by_design`
fails the hard guard `opened (...)` on every purpose (the CLI exits 3 for it, so the arm is a failed run with no candidate); a
best_failing row that opened a closed input ranks after every row that did not; an `open_by_design` arm is labelled.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import struct
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO / "scripts" / "bench", REPO / "scripts" / "bench" / "baselines"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import score as bench_score_mod  # noqa: E402  (scripts/bench/score.py: the shared guard function lives there)
from score import comparative_guard_reasons  # noqa: E402
import purpose as purpose_mod  # noqa: E402  (FYM-RT6: recipes/tree/purpose/<name>.json)

ROUTE_SCHEMA = "fymesher.route/1"
TREE_SCHEMA = "fymesher.search_tree/1"
DEFAULT_TREE = REPO / "recipes" / "tree" / "router_v1.json"
BUDGET_TOL = 1.02
COMPARATOR_ARM = "builtin:decimate"  # plain decimation: the guard comparator and the always-available fallback
COMPARATIVE_COLS = ("haus_vis", "sil_iou_min", "sil_contour_px_max", "pinch_vertices", "components_out")
EXIT_OK, EXIT_REFUSED, EXIT_NONE = 0, 2, 3

# FYM-P1: the run's progress stream (`--progress`): one stage per arm ('arm 3 of 9: quad'); None = off
_PROGRESS: Any = None
_PROGRESS_PLANNED = 0


def _progress_mod() -> Any:
    """scripts/progress/reader.py, loaded once under a private module name."""
    import importlib.util
    name = "fymesher_progress_reader"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parents[1] / "progress" / "reader.py")
        mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
        sys.modules[name] = mod
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return sys.modules[name]


def _progress_arm(idx: int, arm: str) -> None:
    global _PROGRESS_PLANNED
    if _PROGRESS is None:
        return
    _PROGRESS_PLANNED = max(_PROGRESS_PLANNED, idx + 1)
    _PROGRESS.stage(f"arm {idx + 1} of {_PROGRESS_PLANNED}: {arm}", idx, _PROGRESS_PLANNED, calls=2)
DEFAULT_WIDEN_M = 3  # FYM-RT2: size of the ONE widening wave
# Comparator-absent shape guard constants live in ONE place: scripts/bench/score.py
# (`ABS_HAUS_VIS_CAP`, `ABS_SIL_IOU_MIN_FLOOR`, enforced via `score.abs_shape_guard_reasons`).

OPS: dict[str, Callable[[float, float], bool]] = {
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
}


class Refused(Exception):
    pass


# ---------------------------------------------------------------- properties
CREASE_ANGLES = (35, 15)  # degrees: sharp (CAD-like) and rough (noisy-surface) dihedral thresholds of `fymesher features`


def derive_properties(info: Mapping[str, Any], selfscore: Mapping[str, Any], budget: int,
                      features: Mapping[int, Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """The named properties of the tree, from `fymesher info` JSON, the input's self bench-score row and (FYM-RT2) the
    `fymesher features --mode dihedral --angle A` JSON per angle. Nothing is computed in python except ratios of
    numbers the CLI reports."""
    topo = info["topology"]
    tris = int(topo["faces"])
    comps = int(topo["components"])
    be = int(topo["boundary_edges"])
    closed = bool(topo["closed_manifold"])
    euler = topo.get("euler")
    genus = None
    if closed and comps >= 1 and euler is not None:
        genus = (2 * comps - int(euler)) // 2
    hid = selfscore.get("hidden_area_share")
    n_edges = int(topo.get("edges") or 0)

    # FYM-FIX306: crease LENGTH / sqrt(area), not a share of edges: an edge count falls as a mesh is subdivided
    crease_len = ((features or {}).get(35) or {}).get("feature_length_per_sqrt_area")

    def crease_share(angle: int) -> float | None:
        f = (features or {}).get(angle)
        if f is None or not n_edges or f.get("feature_edges") is None:
            return None
        return int(f["feature_edges"]) / n_edges

    return {
        "tris": tris,
        "crease35_length": None if crease_len is None else float(crease_len),
        "crease15_share": crease_share(15),
        "components": comps,
        "boundary_edges": be,
        "nonmanifold_edges": int(topo["nonmanifold_edges"]),
        "closed_manifold": 1 if closed else 0,
        "genus": genus,
        "boundary_edge_share": be / (1.5 * tris) if tris else None,
        "hidden_area_share": None if hid is None else float(hid),
        "budget": int(budget),
        "budget_ratio": budget / tris if tris else None,
        "tris_per_component": budget / max(comps, 1),
    }


# ---------------------------------------------------------------- tree
def _eval_cond(cond: Mapping[str, Any], props: Mapping[str, Any]) -> tuple[bool, list[dict[str, Any]]]:
    if cond.get("always"):
        return True, []
    if "all" in cond:
        trail: list[dict[str, Any]] = []
        for c in cond["all"]:
            ok, t = _eval_cond(c, props)
            trail += t
            if not ok:
                return False, trail
        return True, trail
    prop, op, val = cond["prop"], cond["op"], cond["value"]
    measured = props.get(prop)
    if op not in OPS:
        raise ValueError(f"unknown operator {op!r}")
    ok = measured is not None and OPS[op](measured, val)
    return ok, [{"prop": prop, "op": op, "cut": val, "measured": measured, "holds": bool(ok)}]


NEGATED_OP = {"<": ">=", "<=": ">", ">": "<=", ">=": "<", "==": "!=", "!=": "=="}


def _fmt_measured(v: Any) -> str:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return str(v)
    return f"{v:.4g}" if isinstance(v, float) else str(v)


def test_text(t: Mapping[str, Any]) -> str:
    """FYM-RT5 (audit P3-6): one readable line per tree test, always with the measured value:
    `crease35_length = 3.1 < 5.4` (the test held) / `crease35_length = 3.1 >= 5.4` (it failed: the negated
    operator is printed, so the line is true as written); a property that was not measured says so by name."""
    if t.get("measured") is None:
        return f"{t['prop']} not measured (test {t['prop']} {t['op']} {t['cut']} cannot hold)"
    op = t["op"] if t.get("holds") else NEGATED_OP[t["op"]]
    return f"{t['prop']} = {_fmt_measured(t['measured'])} {op} {_fmt_measured(t['cut'])}"


def walk_tree_with_ancestors(
    tree: Mapping[str, Any], props: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], Mapping[str, Any], list[Mapping[str, Any]]]:
    """Walk root -> leaf. Returns (path, leaf node, ancestor split nodes from root to parent).
    FYM-RT5: every path entry carries `tests` (with `text`); an else-branch (`always`) carries the tests of the earlier
    branches that did NOT hold, with their measured values (`else_of`), never an empty list."""
    if tree.get("schema") != TREE_SCHEMA:
        raise ValueError(f"tree schema must be {TREE_SCHEMA!r}")
    node = tree["root"]
    path: list[dict[str, Any]] = []
    ancestors: list[Mapping[str, Any]] = []
    for _ in range(64):
        branches = node.get("branches")
        if not branches:
            return path, node, ancestors
        failed: list[tuple[int, dict[str, Any]]] = []
        for i, br in enumerate(branches):
            ok, trail = _eval_cond(br["when"], props)
            if ok:
                ancestors.append(node)
                entry: dict[str, Any] = {"node": node["id"], "branch": i, "when_text": br.get("when_text", "")}
                if trail:
                    tests = trail
                else:  # else-branch: explain it by the earlier branch tests that failed (the deciding one per branch)
                    tests = [dict(t, else_of=j) for j, t in failed]
                    if not tests:
                        tests = [{"always": True, "holds": True, "text": "always (no earlier branch)"}]
                for t in tests:
                    if "text" not in t:
                        t["text"] = test_text(t)
                entry["tests"] = tests
                if not trail and failed:
                    entry["tree_when_text"] = entry["when_text"]
                    entry["when_text"] = " and ".join(t["text"] for t in tests)
                path.append(entry)
                node = br["node"]
                break
            fails = [t for t in trail if not t["holds"]]
            if fails:
                failed.append((i, fails[-1]))
        else:
            raise ValueError(f"node {node.get('id')!r}: no branch matched and no always-branch")
    raise ValueError("tree deeper than 64 levels")


def walk_tree(tree: Mapping[str, Any], props: Mapping[str, Any]) -> tuple[list[dict[str, Any]], Mapping[str, Any]]:
    """Walk root -> leaf. Returns (path, leaf node). Branches are ordered, the first whose condition holds is taken."""
    path, leaf, _ = walk_tree_with_ancestors(tree, props)
    return path, leaf


def ranked_candidates(leaf: Mapping[str, Any]) -> list[dict[str, Any]]:
    cands = sorted(leaf["candidates"], key=lambda c: c["rank"])
    if not cands:
        raise ValueError(f"leaf {leaf.get('id')!r} has no candidates")
    return cands


def build_widening_queue(
    leaf: Mapping[str, Any],
    ancestors: Sequence[Mapping[str, Any]],
    tree: Mapping[str, Any],
    *,
    k: int,
    want: str,
    tried_arms: set[str],
    pick: str = "rank",
    skip_families: set[str] | None = None,
) -> list[tuple[dict[str, Any], str, str]]:
    """Untried widening candidates, in order. tris: the tree's global ranking (FYM-RT2: the one wave takes the next m by
    global rank; `ancestors` is kept for the signature only). quads: the leaf's remainder (global ranking is tris-only).
    FYM-RT4 `pick == "diverse"` (tris): first the best untried arm of each family NOT yet tried (families ordered by
    that arm's global rank; pre-filtered families left out), then the remaining untried arms by global rank."""
    queue: list[tuple[dict[str, Any], str, str]] = []
    seen = set(tried_arms)
    if want == "tris":
        glob = list(tree.get("fit", {}).get("global_ranking") or [])
        if pick == "diverse":
            skip = set(skip_families or ())
            tried_fams = {family_of(a) for a in tried_arms}
            fam_seen: set[str] = set()
            for idx, arm in enumerate(glob):
                f = family_of(arm)
                if arm in seen or f in skip or f in tried_fams or f in fam_seen:
                    continue
                fam_seen.add(f)
                seen.add(arm)
                queue.append(({"arm": arm, "rank": idx + 1, "family": f,
                               "why": f"widening: best untried arm of untried family {f} (global rank {idx + 1})"},
                              "widened_global", "global"))
            for idx, arm in enumerate(glob):
                f = family_of(arm)
                if arm in seen or f in skip:
                    continue
                seen.add(arm)
                queue.append(({"arm": arm, "rank": idx + 1, "family": f,
                               "why": f"widening: next by global rank {idx + 1} (family {f})"},
                              "widened_global", "global"))
            return queue
        for idx, arm in enumerate(glob):
            if arm not in seen:
                seen.add(arm)
                queue.append(({"arm": arm, "rank": idx + 1}, "widened_global", "global"))
    else:
        for c in ranked_candidates(leaf)[k:]:
            if c["arm"] not in seen:
                seen.add(c["arm"])
                queue.append((dict(c), "widened_leaf", f"leaf:{leaf.get('id')}"))
    return queue


# ---------------------------------------------------------------- families (FYM-RT4)
# ONE family table. A pool arm's family = the family of the FIRST step of its recipe file (in recipe order) whose module
# is listed here; nothing is read from the arm's name. Builtins read their embedded recipe file
# (crates/fymesher-core/recipes/<name>.json), `recipe:` arms their recipes/... file; `vc_ours` is the `fymesher voxel`
# subcommand (no recipe file), listed under FAMILY_BY_COMMAND.
FAMILY_BY_MODULE: tuple[tuple[str, str, str], ...] = (
    ("voxel.remesh", "voxel", "rebuild the surface on a voxel grid, then decimate"),
    ("remesh.tri", "remesh", "isotropic triangle remesh, then decimate"),
    ("quad.route_a", "quad", "quad remesh (--want quads only)"),
    ("decimate.qem_multipart", "multipart", "per-part budget split / culls / proxies, QEM per part"),
    ("decimate.qem_vis", "qem_vis", "visibility-weighted QEM"),
    ("decimate.work", "work", "work-based decimation"),
    ("decimate.qem", "qem", "plain quadric edge collapse (with or without pre-steps)"),
    ("weld.components", "consolidate", "generated-mesh consolidation (zip -> outer skin -> T210 keep_closed), then "
                                       "decimate / quads (FYM-R5: added only when the consolidation signal fires)"),
)
FAMILY_BY_COMMAND: dict[str, tuple[str, str]] = {
    "vc_ours": ("voxel", "`fymesher voxel` subcommand (voxel remesher to a face budget; not a recipe file)"),
    "structure": ("structure", "scripts/structure/run.py --engine terms: the function search (found terms emitted at "
                               "the budget, the rest cooked; opt-in: --families +structure)"),
}
# FYM-FS1 opt-in families: not in any tree leaf; added as ONE extra candidate after the leaf picks when requested.
# The arm is its own pre-filter: the search runs first and, when its explained visible-exterior share is under the
# 5 % line, it exits STRUCTURE_DECLINED_RC with no mesh (no cooking spent); the row then reads status 'declined'.
OPT_IN_FAMILIES: dict[str, str] = {"structure": "structure"}
STRUCTURE_DECLINED_RC = 10
DEFAULT_STRUCTURE_TIMEOUT_S = 240.0  # FYM-FS1bv: bounded per-route timeout for the additive structure arm
BUILTIN_RECIPE_DIR = REPO / "crates" / "fymesher-core" / "recipes"
PICK_MODES = ("diverse", "rank")
DEFAULT_PICK = "diverse"
# FYM-RT4 cheap pre-filter: a family is skipped (leaf fill and widening, --pick diverse only) when the stated input
# property rules it out. One line per rule; thresholds are stated a priori, not fitted. The evidence (how often the
# family passed the guards on the stored cells when the rule would have skipped it) is written by fit_tree.py into the
# tree file under fit.prefilter.
PREFILTER_RULES: tuple[dict[str, Any], ...] = (
    {"family": "multipart", "prop": "components", "op": "<", "value": 2,
     "text": "skip multipart when the input has 1 edge-connected component (nothing to split per part)"},
)


def recipe_file(arm: str) -> Path | None:
    """The recipe file an arm runs (None for a subcommand arm such as vc_ours)."""
    base, _ = parse_arm_spec(arm)
    if base.startswith("builtin:"):
        return BUILTIN_RECIPE_DIR / (base[len("builtin:"):].replace("-", "_") + ".json")
    if base.startswith("recipe:"):
        return REPO / base[len("recipe:"):]
    return None


def arm_family(arm: str) -> str:
    """Family of an arm from its recipe file (FAMILY_BY_MODULE), or FAMILY_BY_COMMAND. Raises if it has none."""
    base, _ = parse_arm_spec(arm)
    if base in FAMILY_BY_COMMAND:
        return FAMILY_BY_COMMAND[base][0]
    rf = recipe_file(arm)
    if rf is None or not rf.is_file():
        raise ValueError(f"arm {arm!r}: no recipe file to derive its family from")
    table = {m: f for m, f, _ in FAMILY_BY_MODULE}
    for st in json.loads(rf.read_text(encoding="utf-8")).get("steps") or []:
        fam = table.get(str(st.get("module") or ""))
        if fam is not None:
            return fam
    raise ValueError(f"arm {arm!r}: no step of {rf} has a module listed in FAMILY_BY_MODULE")


_FAMILY_CACHE: dict[str, str] = {}


def family_of(arm: str) -> str:
    """arm_family(), except that an arm with no recipe file / listed module is its own family `own:<arm>` (so a
    tree naming unknown arms routes exactly as --pick rank does). Every real pool arm has a listed family (tested)."""
    if arm not in _FAMILY_CACHE:
        try:
            _FAMILY_CACHE[arm] = arm_family(arm)
        except (ValueError, OSError):
            _FAMILY_CACHE[arm] = f"own:{arm}"
    return _FAMILY_CACHE[arm]


def family_source(arm: str) -> str:
    base, _ = parse_arm_spec(arm)
    if base in FAMILY_BY_COMMAND:
        return FAMILY_BY_COMMAND[base][1]
    rf = recipe_file(arm)
    table = {m for m, _, _ in FAMILY_BY_MODULE}
    mods = [str(st.get("module")) for st in json.loads(rf.read_text(encoding="utf-8")).get("steps") or []]  # type: ignore[union-attr]
    first = next(m for m in mods if m in table)
    return f"{rf.relative_to(REPO)}: first listed module {first}"


def prefilter(props: Mapping[str, Any], rules: Sequence[Mapping[str, Any]] = PREFILTER_RULES) -> list[dict[str, Any]]:
    """The pre-filter rules that fire on these input properties (family skipped), each with the measured value."""
    fired: list[dict[str, Any]] = []
    for r in rules:
        v = props.get(r["prop"])
        if v is not None and OPS[r["op"]](v, r["value"]):
            fired.append({"family": r["family"], "rule": f"{r['prop']} {r['op']} {r['value']}", "measured": v,
                          "text": r["text"]})
    return fired


def leaf_ranking_all(leaf: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The leaf's FULL ranking (fit_tree writes `ranking_all`; older trees: the top candidates only)."""
    full = leaf.get("ranking_all")
    if full:
        return [{"arm": a, "rank": i + 1} for i, a in enumerate(full)]
    return [{"arm": c["arm"], "rank": c["rank"]} for c in ranked_candidates(leaf)]


def diverse_pick(ranked: Sequence[Mapping[str, Any]], k: int, skip_families: set[str]
                 ) -> list[dict[str, Any]]:
    """Round-robin over families in leaf-rank order: round 1 = the best arm of each family (families ordered by their
    best arm's leaf rank), round 2 = the second best of each, ... until k. Pre-filtered families are left out."""
    fam_lists: dict[str, list[dict[str, Any]]] = {}
    for c in ranked:
        f = family_of(c["arm"])
        if f not in skip_families:
            fam_lists.setdefault(f, []).append(dict(c))
    picks: list[dict[str, Any]] = []
    rnd = 0
    while len(picks) < k and any(len(v) > rnd for v in fam_lists.values()):
        for f, lst in fam_lists.items():
            if len(picks) >= k:
                break
            if len(lst) > rnd:
                c = lst[rnd]
                c["family"] = f
                c["why"] = (f"round {rnd + 1}: {'best' if rnd == 0 else f'#{rnd + 1}'} of family {f} "
                            f"(leaf rank {c['rank']})")
                picks.append(c)
        rnd += 1
    return picks


# ---------------------------------------------------------------- consolidation arm (FYM-R5)
# Generated meshes (image-to-3D output: isosurfaces of a learned field) come as one main body with small closed bubbles
# buried inside it, colour patches split into separate pieces, double walls. The tree's leaf arms only decimate, so
# the router never welded / skinned / sealed them. FYM-R5 adds ONE signal-gated arm (family `consolidate`): it runs
# next to the leaf picks (an extra candidate like an opt-in family: it never replaces a leaf pick, never suppresses the
# widening wave or the second try) and wins only by the router's own selection. Signal measured from existing CLI
# reports: `fymesher info` (already run by measure()) and, only when the input has 2 or more components, one
# `fymesher visibility` call (per-component visibility rows). Rule stated on the tune half of the pre-registered split
# (scripts/router/data/r5_split.json, docs/status/FYM-R5.md); every test is a readable cut value, no per-model constant.
CONSOLIDATE_ARMS: dict[str, str] = {
    "tris": "recipe:recipes/gallery/generated_consolidate_decimate.json",
    "quads": "recipe:recipes/gallery/generated_consolidate_quad_noise.json",
}
CONSOLIDATE_MODES = ("auto", "off", "on")  # FYM-R6: on = the arm runs on every input (forced; the safety net still applies)
DEFAULT_CONSOLIDATE = "off"  # FYM-R5v: opt-in (--consolidate auto); buried_under_main_body false-fires on multi-part non-generated assets
# FYM-R6: which rule decides `--consolidate auto`: `layers` = the `fymesher diagnose` route_signals rule of FYM-DG2 (one
# extra CLI call on every input), `r5` = FYM-R5's CONSOLIDATE_RULES (info --weld + visibility, 2+ components only)
CONSOLIDATE_RULE_NAMES = ("layers", "r5")
DEFAULT_CONSOLIDATE_RULE = "layers"
WELD_REL = 1e-5  # x bbox diagonal: the weld tolerance of the 'touching but unwelded' test
WT_MAX_LOSS_DB = 1.0  # FYM-R5v: max mean_vis loss (dB) a watertight candidate may incur when overriding an open winner
WT_MAX_MEAN_VIS_RATIO = 10.0 ** (WT_MAX_LOSS_DB / 20.0)
# The signal fires when ANY rule holds; a rule holds when ALL its tests hold. components_fully_hidden: components no
# view direction sees (buried bubbles); largest_component_area_share: area of the largest component / total area;
# components_welded: components after welding vertices closer than WELD_REL x bbox diagonal.
CONSOLIDATE_RULES: tuple[dict[str, Any], ...] = (
    {"id": "buried_under_main_body", "tests": (
        {"prop": "components", "op": ">=", "value": 2,
         "text": "more than one edge-connected component"},
        {"prop": "components_fully_hidden", "op": ">=", "value": 1,
         "text": "at least one component is seen from no view direction (buried inside another part)"},
        {"prop": "largest_component_area_share", "op": ">=", "value": 0.5,
         "text": "one component holds at least half of the surface area (one main body, not a kit of parts)"})},
    {"id": "split_patches_of_one_body", "tests": (
        {"prop": "components", "op": ">=", "value": 2,
         "text": "more than one edge-connected component"},
        {"prop": "components_welded", "op": "==", "value": 1,
         "text": "welding vertices within 1e-5 x diagonal joins every piece into ONE component (patches of one body "
                 "split along seams, e.g. per colour)"})},
)
# FYM-R6: the FYM-DG2 rule on `fymesher diagnose`'s route_signals, thresholds as DG2 states them (fixed; not tuned in
# FYM-R6): fire iff inner_parts == 0 AND (double_shell_area_share >= 0.5 OR cavities >= 3). Written as two rules of the
# same table form (fires when ANY rule holds; a rule holds when ALL its tests hold).
LAYERS_RULES: tuple[dict[str, Any], ...] = (
    {"id": "double_shell_without_inner_parts", "tests": (
        {"prop": "inner_parts", "op": "==", "value": 0,
         "text": "no closed, positive-volume, non-debris part nested inside another (a deliberate inner part: eyeball, "
                 "bulb, liquid, screw)"},
        {"prop": "double_shell_area_share", "op": ">=", "value": 0.5,
         "text": "at least half of the surface area lies in offset (back-to-back) shells: a generated double shell"})},
    {"id": "cavities_without_inner_parts", "tests": (
        {"prop": "inner_parts", "op": "==", "value": 0,
         "text": "no closed, positive-volume, non-debris part nested inside another"},
        {"prop": "cavities", "op": ">=", "value": 3,
         "text": "3 or more closed inward-facing shells nested inside the body (buried bubbles of an isosurface)"})},
)
LAYERS_SIGNAL_KEYS = ("double_shell_area_share", "offset_shells", "inner_parts", "inner_parts_small", "cavities",
                      "inner_part_components", "inner_part_volume")  # the last two: FYM-K1
# FYM-R6 safety net (independent of the rule; runs whenever the consolidation arm produced a candidate, also with
# --consolidate on and with --consolidate-rule r5): `fymesher diagnose` on the input and on the consolidated candidate;
# when the input has >= 1 inner part (route_signals.inner_parts: closed, positive volume, nested in another component,
# area share >= diagnose's debris share 0.001) and the candidate has fewer, the candidate fails this guard (it stays in
# route.json with `inner_parts_lost`) and cannot win.
INNER_PARTS_LOST_REASON = ("inner_parts_lost (FYM-R6 safety net: the consolidated candidate has fewer closed inner "
                           "parts than the input)")
# FYM-R5 watertight preference: when the signal fired (the input is a generated mesh that asks for one closed skin) and
# at least one guard-passing candidate is watertight, a passing candidate that is NOT watertight fails this extra guard.
WT_PREFERENCE_REASON = "not watertight (FYM-R5: consolidation signal fired and a watertight candidate passed)"
# FYM-R7 / FYM-R7v: `--wt-preference` = which watertight preference the arbiter applies among guard-passing candidates.
#   absolute (default since FYM-R7v): a guard-passing watertight candidate always beats a guard-passing open one (no
#            band) whenever the input has no open boundary (`boundary_edges == 0`, including non-manifold inputs) OR
#            consolidation fired / was forced; skipped (`verdict: skipped_open_input`) on non-generated inputs with
#            `boundary_edges > 0` so deliberate openings and open parts are never sealed or dropped;
#   banded:  the pre-FYM-R7v default: only when the consolidation arm fired, within WT_MAX_LOSS_DB (1 dB);
#   wide:    on every route, unless the watertight candidate loses more than WT_WIDE_MAX_LOSS_DB (3 dB).
# On a CLOSED manifold input the guard 'watertight lost' already fails every open candidate.
WT_PREFERENCE_MODES = ("banded", "absolute", "wide")
DEFAULT_WT_PREFERENCE = "absolute"
WT_WIDE_MAX_LOSS_DB = 3.0
WT_ALWAYS_REASON = "not watertight (FYM-R7 --wt-preference {mode}: a watertight candidate passed)"
# FYM-K1 (2026-12-16): preserve inner parts unless the target requires aggressive removal (`--inner-parts keep|drop`).
# keep (DEFAULT) = FYM-R7's check on EVERY arm's would-be winner (lazy: the
# winner, then the next): `fymesher diagnose` of the input (once) and of the candidate; a candidate that keeps less than
# INNER_KEEP_ALL_SHARE of the input's inner-part VOLUME (route_signals.inner_part_volume; the count when a CLI has no
# volume) cannot win while another can; when every guard-passing candidate loses some, the fallback order
# INNER_PARTS_FALLBACK applies (never exit 3 only because of inner parts). drop = aggressive mode: no
# protection; a winner that dropped them is labelled `interior_dropped_by_design`. Which one applies: the explicit
# switch, else the purpose's rule file (`inner_parts.policy`, recipes/tree/purpose/<name>.json: DATA, not code), else
# keep. FYM-R7's `--keep-inner-parts on|off` is an alias (on = keep, off = drop).
INNER_PARTS_MODES = ("keep", "drop")
DEFAULT_INNER_PARTS = "keep"
KEEP_INNER_PARTS_ALIAS = {"on": "keep", "off": "drop"}
KEEP_INNER_PARTS_MODES = tuple(KEEP_INNER_PARTS_ALIAS)  # FYM-R7 names, kept for the alias
# Stated before any K1 measurement (FYM-K1 hand-back, pre-registration): a candidate "keeps all" inner parts when it
# keeps at least 90 % of their summed enclosed volume (decimation shrinks small closed parts a little; a count would
# weigh the dragon's nine tiny nested parts like a liquid fill, and route_signals.inner_parts counts container PAIRS).
INNER_KEEP_ALL_SHARE = 0.9
# The fallback order when no guard-passing candidate keeps all inner parts (data; evaluated top to bottom):
INNER_PARTS_FALLBACK: tuple[dict[str, str], ...] = (
    {"id": "all_kept", "rule": f"a guard-passing candidate keeps >= {INNER_KEEP_ALL_SHARE} of the inner-part volume: "
                               "the purpose's selection among those (normal route)", "outcome": "kept"},
    {"id": "largest_share", "rule": "else the guard-passing candidate that keeps the largest inner-part volume share "
                                    "(> 0; ties: lowest mean_vis; watertight first when the watertight preference is "
                                    "active)", "outcome": "partially_kept"},
    {"id": "best_lost", "rule": "else the purpose's own best guard-passing candidate, with a stderr warning",
     "outcome": "lost"},
)
# FYM-K1 / FYM-K1v: the generated-shell evidence = the layers rule (LAYERS_RULES) WITHOUT its 'no inner part' test.
# Validated in FYM-K1v as ADVISORY ONLY (conservative default): recorded in route.json `inner_parts.generated_shell`
# (`fired`, `advisory: True`), NEVER silently disabling inner-part protection under `--inner-parts keep` (thin
# sheet-metal props such as a drill press or wheel rim and multi-chamber housings match these thresholds). Only
# `--inner-parts drop` (or a purpose whose policy is drop) removes nested parts.
GENERATED_SHELL_RULES: tuple[dict[str, Any], ...] = (
    {"id": "double_shell", "tests": (
        {"prop": "double_shell_area_share", "op": ">=", "value": 0.5,
         "text": "at least half of the surface area lies in offset (back-to-back) shells: a generated double shell"},)},
    {"id": "cavities", "tests": (
        {"prop": "cavities", "op": ">=", "value": 3,
         "text": "3 or more closed inward-facing shells nested inside the body (buried bubbles of an isosurface)"},)},
)
KEEP_INNER_PARTS_REASON = ("inner_parts_lost (FYM-K1 --inner-parts keep: the candidate keeps less than "
                           f"{INNER_KEEP_ALL_SHARE} of the input's inner-part volume)")
INNER_PARTS_WARNING = ("route: warning: every guard-passing candidate at this budget loses the input's inner parts "
                       "(--inner-parts keep); the best one is returned with inner_parts_lost (raise --budget, or pass "
                       "--inner-parts drop to accept it)")


# FYM-KL2 (2026-12-17): use aggressive cleanup for generated meshes but keep the default conservative.
# `--source auto|generated|authored` is a hint from the user about where the mesh came from.
# Precedence everywhere: explicit switch > source hint > purpose > default. generated = inner parts drop + the
# consolidation arm forced (--consolidate on: weld, outer skin, closed; the watertight preference then applies);
# authored = the conservative line (inner parts keep, no consolidation arm) even when diagnose's generated signal fires;
# auto (default) = the router before KL2, byte-identical route.json; it only PRINTS the advice SOURCE_ADVICE on stderr
# when the STRICT layers rule (LAYERS_RULES: no inner parts AND a double shell or cavities) holds on the diagnose report it
# measured anyway (no extra call). FYM-FIX299: the advisory generated_shell rule also fires on authored props.
SOURCE_MODES = ("auto", "generated", "authored")
DEFAULT_SOURCE = "auto"
SOURCE_HINT = {"generated": {"inner_parts": "drop", "consolidate": "on"},
               "authored": {"inner_parts": "keep", "consolidate": "off"}}
SOURCE_ADVICE = "may be generated: try --source generated"


def resolve_consolidate(switch: str | None, source: str = DEFAULT_SOURCE) -> tuple[str, str]:
    """FYM-KL2: (mode, origin): the explicit --consolidate wins, else the --source hint, else DEFAULT_CONSOLIDATE."""
    if source not in SOURCE_MODES:
        raise Refused(f"--source must be one of {SOURCE_MODES}")
    if switch is not None:
        return switch, "switch"
    if source in SOURCE_HINT:
        return SOURCE_HINT[source]["consolidate"], "source_hint"
    return DEFAULT_CONSOLIDATE, "default"


def inner_parts_policy(switch: str | None, alias: str | None, pplan: Mapping[str, Any] | None,
                       source: str = DEFAULT_SOURCE) -> dict[str, Any]:
    """FYM-K1: {policy, source, why}: the explicit switch (`--inner-parts`, or its alias `--keep-inner-parts on|off`)
    wins, else (FYM-KL2) the `--source` hint (generated = drop, authored = keep), else the purpose's rule file
    (`inner_parts.policy`), else DEFAULT_INNER_PARTS."""
    if switch is not None and switch not in INNER_PARTS_MODES:
        raise Refused(f"--inner-parts must be one of {INNER_PARTS_MODES}")
    if alias is not None and alias not in KEEP_INNER_PARTS_ALIAS:
        raise Refused(f"--keep-inner-parts must be one of {KEEP_INNER_PARTS_MODES}")
    via_alias = KEEP_INNER_PARTS_ALIAS.get(alias) if alias is not None else None
    if switch is not None and via_alias is not None and switch != via_alias:
        raise Refused(f"--inner-parts {switch} contradicts --keep-inner-parts {alias}; give one of them")
    if switch is not None or via_alias is not None:
        pol = switch or via_alias
        return {"policy": pol, "source": "switch",
                "why": f"--inner-parts {switch}" if switch is not None else f"--keep-inner-parts {alias} (alias)"}
    if source in SOURCE_HINT:
        return {"policy": SOURCE_HINT[source]["inner_parts"], "source": "source_hint", "why": f"--source {source}"}
    ip = (pplan or {}).get("inner_parts")
    if isinstance(ip, Mapping) and ip.get("policy") in INNER_PARTS_MODES:
        return {"policy": ip["policy"], "source": "purpose", "why": ip.get("why", ""),
                "purposes": dict(ip.get("per_purpose") or {})}
    return {"policy": DEFAULT_INNER_PARTS, "source": "default",
            "why": "owner decision 2026-12-16: deliberate inner parts are kept by default"}


def inner_parts_kept_share(input_sig: Mapping[str, Any] | None, output_sig: Mapping[str, Any] | None) -> float | None:
    """FYM-K1: the share of the input's inner parts the candidate keeps: summed enclosed volume out / in
    (route_signals.inner_part_volume) when both reports have it, else the count ratio (inner_parts); capped at 1.
    None when it cannot be judged (input count unknown); 1.0 when the input has none."""
    n_in = (input_sig or {}).get("inner_parts")
    if not isinstance(n_in, int):
        return None
    if n_in < 1:
        return 1.0
    if output_sig is None:
        return 0.0
    v_in, v_out = (input_sig or {}).get("inner_part_volume"), output_sig.get("inner_part_volume")
    if isinstance(v_in, (int, float)) and v_in > 0 and isinstance(v_out, (int, float)):
        return min(1.0, float(v_out) / float(v_in))
    n_out = output_sig.get("inner_parts")
    if not isinstance(n_out, int):
        return 0.0
    return min(1.0, n_out / n_in)


def consolidation_signals(info: Mapping[str, Any], info_welded: Mapping[str, Any] | None,
                          visibility: Mapping[str, Any] | None) -> dict[str, Any]:
    """The signal values from `fymesher info` (exact weld), `fymesher info --weld WELD_REL x diag` and the `fymesher
    visibility` report; the last two only for 2+ components. With one component nothing is buried under another part,
    that component is all the area and there is nothing to weld to (no extra CLI call)."""
    comps = int(info["topology"]["components"])
    if comps < 1:
        return {"components": comps, "components_welded": comps, "components_fully_hidden": 0,
                "largest_component_area_share": None, "source": "info (0 components: no extra call)"}
    if comps < 2:
        return {"components": comps, "components_welded": comps, "components_fully_hidden": 0,
                "largest_component_area_share": 1.0, "source": "info (1 component: no extra call)"}
    cw = int(info_welded["topology"]["components"]) if info_welded is not None else None
    hid = None
    lshare = None
    if visibility is not None:
        hs = visibility["hidden_share"]
        total = float(hs.get("total_area") or 0.0)
        areas = [float(r["area"]) for r in hs.get("component_rows") or []]
        hid = int(hs.get("components_fully_hidden") or 0)
        lshare = (max(areas) / total) if areas and total > 0 else None
    return {
        "components": comps,
        "components_welded": cw,
        "components_fully_hidden": hid,
        "largest_component_area_share": lshare,
        "source": "info + info --weld + visibility",
    }


def consolidation_fires(sig: Mapping[str, Any], rules: Sequence[Mapping[str, Any]] = CONSOLIDATE_RULES
                        ) -> tuple[bool, list[dict[str, Any]]]:
    """(fired, per-rule trace). A missing value fails its test (never fires on a guess)."""
    trace: list[dict[str, Any]] = []
    fired = False
    for rule in rules:
        tests = []
        for t in rule["tests"]:
            v = sig.get(t["prop"])
            tests.append({"prop": t["prop"], "op": t["op"], "value": t["value"], "measured": v,
                          "holds": v is not None and OPS[t["op"]](v, t["value"]), "text": t["text"]})
        holds = all(t["holds"] for t in tests)
        trace.append({"rule": rule["id"], "holds": holds, "tests": tests})
        fired = fired or holds
    return fired, trace


def layers_signals(diag: Mapping[str, Any] | None) -> dict[str, Any]:
    """FYM-R6: the rule's inputs from a `fymesher diagnose` report (its `route_signals`); every value None when the
    report is missing (a missing value fails its test: never fires on a guess)."""
    rs = (diag or {}).get("route_signals") if isinstance(diag, Mapping) else None
    if not isinstance(rs, Mapping):
        return {k: None for k in LAYERS_SIGNAL_KEYS} | {"components": None, "source": "diagnose (no route_signals)"}
    comps = (diag.get("components") or {}).get("count") if isinstance(diag.get("components"), Mapping) else None
    return {k: rs.get(k) for k in LAYERS_SIGNAL_KEYS} | {"components": comps, "source": "diagnose route_signals"}


def inner_parts_lost(input_sig: Mapping[str, Any] | None, output_sig: Mapping[str, Any] | None) -> bool | None:
    """FYM-R6 safety net verdict: True when the input has >= 1 inner part and the candidate has fewer (or its count is
    unknown); False when nothing was lost; None when the input count is unknown (the net cannot judge)."""
    n_in = (input_sig or {}).get("inner_parts")
    if not isinstance(n_in, int):
        return None
    if n_in < 1:
        return False
    n_out = (output_sig or {}).get("inner_parts")
    return not isinstance(n_out, int) or n_out < n_in


def is_watertight(row: Mapping[str, Any]) -> bool:
    return (row.get("metrics") or {}).get("watertight") in (True, "true", "True")


def watertight_preference_loss_db(rows: Sequence[Mapping[str, Any]]) -> float | None:
    """Loss in dB (`20 * log10(best_wt_mean_vis / best_open_mean_vis)`) of the best passing watertight row against
    the best passing non-watertight row; None when either side is absent."""
    passing = [i for i, r in enumerate(rows) if not r["guard_reasons"] and r.get("metrics")]
    wt_mvs = [mv for i in passing if is_watertight(rows[i]) for mv in (_num(rows[i]["metrics"].get("mean_vis")),) if mv is not None]
    op_mvs = [mv for i in passing if not is_watertight(rows[i]) for mv in (_num(rows[i]["metrics"].get("mean_vis")),) if mv is not None]
    if not wt_mvs or not op_mvs:
        return None
    bw, bo = min(wt_mvs), min(op_mvs)
    if bo <= 0:
        return 0.0 if bw <= 0 else math.inf
    if bw <= 0:
        return -math.inf
    return 20.0 * math.log10(bw / bo)


def apply_watertight_preference(rows: Sequence[dict[str, Any]], max_loss_db: float = WT_MAX_LOSS_DB,
                                reason: str = WT_PREFERENCE_REASON) -> list[int]:
    """FYM-R5 / FYM-R5v: among guard-passing rows, if any is watertight and within `max_loss_db` (+1.0 dB) of the best
    passing open row, every passing non-watertight row gets `reason` (WT_PREFERENCE_REASON). Returns the indices
    demoted. FYM-R7: max_loss_db = math.inf is the absolute preference."""
    passing = [i for i, r in enumerate(rows) if not r["guard_reasons"] and r.get("metrics")]
    if not any(is_watertight(rows[i]) for i in passing):
        return []
    demoted = [i for i in passing if not is_watertight(rows[i])]
    if not demoted:
        return []
    loss_db = watertight_preference_loss_db(rows)
    if loss_db is not None and loss_db > max_loss_db:
        return []
    for i in demoted:
        rows[i]["guard_reasons"].append(reason)
    return demoted


def wt_preference_band(mode: str) -> float:
    return {"banded": WT_MAX_LOSS_DB, "absolute": math.inf, "wide": WT_WIDE_MAX_LOSS_DB}[mode]


def wt_preference_reason(mode: str) -> str:
    return WT_PREFERENCE_REASON if mode == "banded" else WT_ALWAYS_REASON.format(mode=mode)


def _strip_wt_reasons(rows: Sequence[dict[str, Any]]) -> None:
    drop = {WT_PREFERENCE_REASON} | {WT_ALWAYS_REASON.format(mode=m) for m in WT_PREFERENCE_MODES}
    for r in rows:
        if any(g in drop for g in r["guard_reasons"]):
            r["guard_reasons"] = [g for g in r["guard_reasons"] if g not in drop]


def input_boundary_edges(props: Mapping[str, Any], selfrow: Mapping[str, Any]) -> int | None:
    """Exact-weld open boundary edge count of the input (from self bench-score, falling back to `info` properties).
    None when neither source carries the field (an older binary): unknown is NOT "closed" (FYM-F2, GLM-LD3-1)."""
    v = _num(selfrow.get("boundary_edges"))
    if v is None:
        v = _num(props.get("boundary_edges"))
    return max(0, int(round(v))) if v is not None else None


def wt_preference_state(wt_mode: str, *, cons_active: bool, input_boundary_edges: int | None) -> tuple[bool, bool]:
    """Return `(wt_active, skipped_open_input)` for `wt_mode`.
    FYM-R7v: `absolute` is active whenever consolidation is active (generated mesh asking for one closed skin) OR the
    input has no open boundary (`boundary_edges == 0`); when the input has `boundary_edges > 0` and consolidation is not
    active, `absolute` skips demoting open rows so deliberate openings / open parts are preserved."""
    if wt_mode == "banded":
        return cons_active, False
    if wt_mode == "wide":
        return True, False
    if cons_active:
        return True, False
    if input_boundary_edges is None or input_boundary_edges > 0:  # unknown counts as possibly open (FYM-F2)
        return False, True
    return True, False


def select_with_preferences(
    rows: Sequence[dict[str, Any]], *, select_fn: Callable[[Sequence[Mapping[str, Any]]], tuple[int | None, Any]],
    wt_mode: str = DEFAULT_WT_PREFERENCE, wt_active: bool = False, keep_inner: bool = False,
    inner_lost_fn: Callable[[int], tuple[bool | None, dict[str, Any]]] | None = None, by_design: bool = False,
    skipped_open_input: bool = False, input_be: int | None = None, fallback: bool = False,
) -> tuple[int | None, Any, dict[str, Any] | None, dict[str, Any]]:
    """FYM-R7 / FYM-R7v: the arbiter's last step. (1) the watertight preference of `wt_mode` (`wt_active`: banded only
    when consolidation fired; absolute when consolidation fired or `input_be == 0`, else `skipped_open_input`; wide on
    every route); (2) `select_fn` (the purpose's selection) among the
    guard-passing rows; (3) with `keep_inner`, `inner_lost_fn(w)` checks the would-be winner: a row that lost inner parts
    gets KEEP_INNER_PARTS_REASON (or the label `interior_dropped_by_design` when `by_design`), the preference is applied
    again without it and the next would-be winner is checked. Bounded: at most len(rows) checks.
    FYM-K1: `inner_lost_fn` returns (lost, info) with info["kept_share"]; with `fallback` (--inner-parts keep), when
    every guard-passing row lost inner parts, INNER_PARTS_FALLBACK picks among the rows demoted ONLY for that
    (`ip_rec["fallback"]`, `ip_rec["outcome"]`).
    Returns (winner index, select trace, watertight record or None when not active, inner-parts record)."""
    wt_rec: dict[str, Any] | None = None
    ip_rec: dict[str, Any] = {"checked": []}
    checked: set[int] = set()
    w: int | None = None
    trace: Any = {}
    for _ in range(len(rows) + 1):
        if skipped_open_input and not wt_active:
            _strip_wt_reasons(rows)
            loss_db = watertight_preference_loss_db(rows)
            wt_rec = {
                "mode": wt_mode,
                "verdict": "skipped_open_input",
                "input_boundary_edges": input_be,
                "loss_db": None if loss_db is None or not math.isfinite(loss_db) else round(loss_db, 4),
                "max_loss_db": None,
                "demoted_rows": [],
                "reason": wt_preference_reason(wt_mode),
            }
        elif wt_active:
            _strip_wt_reasons(rows)
            band = wt_preference_band(wt_mode)
            loss_db = watertight_preference_loss_db(rows)
            demoted = apply_watertight_preference(rows, band, wt_preference_reason(wt_mode))
            wt_rec = {"demoted_rows": demoted, "reason": wt_preference_reason(wt_mode),
                      "max_loss_db": band if math.isfinite(band) else None}
            if not demoted and loss_db is not None and loss_db > band:
                wt_rec["skipped_loss_db"] = round(loss_db, 4)
            if wt_mode != "banded":
                wt_rec["mode"] = wt_mode
                wt_rec["loss_db"] = None if loss_db is None or not math.isfinite(loss_db) else round(loss_db, 4)
                wt_rec["verdict"] = ("watertight_preferred" if demoted else
                                     "watertight_skipped" if "skipped_loss_db" in wt_rec else "not_applicable")
        if not any(not r["guard_reasons"] for r in rows):
            w, trace = None, {}
            break
        w, trace = select_fn(rows)
        if not keep_inner or w is None or inner_lost_fn is None or w in checked:
            break
        checked.add(w)
        lost, info = inner_lost_fn(w)
        ip_rec["checked"].append({"row": w, "arm": rows[w].get("arm"), "inner_parts_lost": lost,
                                  **{k: v for k, v in info.items() if k != "row"}})
        if not lost:
            break
        rows[w]["inner_parts_lost"] = True
        if by_design:
            rows[w]["interior_dropped_by_design"] = True
            ip_rec["checked"][-1]["interior_dropped_by_design"] = True
            break
        rows[w]["guard_reasons"].append(KEEP_INNER_PARTS_REASON)
    if w is None and keep_inner and fallback and not by_design:
        w, trace = _inner_parts_fallback(rows, ip_rec, select_fn=select_fn, wt_active=wt_active)
    return w, trace, wt_rec, ip_rec


def _wt_reasons() -> set[str]:
    return {WT_PREFERENCE_REASON} | {WT_ALWAYS_REASON.format(mode=m) for m in WT_PREFERENCE_MODES}


def _inner_parts_fallback(rows: Sequence[dict[str, Any]], ip_rec: dict[str, Any], *,
                          select_fn: Callable[[Sequence[Mapping[str, Any]]], tuple[int | None, Any]],
                          wt_active: bool) -> tuple[int | None, Any]:
    """FYM-K1 item 4: INNER_PARTS_FALLBACK steps 2 and 3. Pool = the rows whose only failing reasons are the inner-parts
    demotion (and the watertight preference). Returns (winner, select trace)."""
    wt_r = _wt_reasons()
    shares = {c["row"]: c.get("kept_share") for c in ip_rec["checked"]}
    pool = [i for i, r in enumerate(rows) if r.get("inner_parts_lost") and KEEP_INNER_PARTS_REASON in r["guard_reasons"]
            and all(g == KEEP_INNER_PARTS_REASON or g in wt_r for g in r["guard_reasons"])]
    fb: dict[str, Any] = {"order": [f["id"] for f in INNER_PARTS_FALLBACK], "pool": list(pool),
                          "shares": {i: shares.get(i) for i in pool}}
    ip_rec["fallback"] = fb
    if not pool:
        fb["step"] = None
        return None, {}
    if wt_active and any(is_watertight(rows[i]) for i in pool):
        pool = [i for i in pool if is_watertight(rows[i])]
        fb["watertight_only"] = True
    known = [i for i in pool if isinstance(shares.get(i), (int, float))]
    best = max((float(shares[i]) for i in known), default=0.0)
    if best > 0.0:
        top = [i for i in known if float(shares[i]) >= best - 1e-12]
        w = min(top, key=lambda i: (_num(rows[i]["metrics"].get("mean_vis")) or math.inf, i))
        step, trace = INNER_PARTS_FALLBACK[1], {"mode": "inner_parts_fallback", "winner_index": w, "share": best}
        rows[w]["inner_parts_partially_kept"] = round(best, 6)
    else:
        view = [dict(r, guard_reasons=[] if i in pool else (r["guard_reasons"] or ["(not in the fallback pool)"]))
                for i, r in enumerate(rows)]
        w, trace = select_fn(view)
        if w is None:
            fb["step"] = None
            return None, {}
        step = INNER_PARTS_FALLBACK[2]
        print(INNER_PARTS_WARNING, file=sys.stderr)
    rows[w]["guard_reasons"] = [g for g in rows[w]["guard_reasons"] if g != KEEP_INNER_PARTS_REASON and g not in wt_r]
    fb["step"] = step["id"]
    fb["winner"] = w
    fb["kept_share"] = shares.get(w)
    ip_rec["outcome"] = step["outcome"]
    return w, trace


# ---------------------------------------------------------------- second try (FYM-RT5)
# Stated in advance (commit before the v2 run; see scripts/router/README.md "FYM-RT5"). Runs ONLY when the one widening
# wave ran and still no candidate passes (arbiter mode, --want tris, --pick diverse). At most SECOND_TRY_MAX extra arm
# runs per route; each is the NEXT-ranked untried arm (leaf `ranking_all` order) of an eligible family.
#   near_miss: a family is eligible when one of its tried rows failed EXACTLY ONE guard and that guard is a near miss
#              (NEAR_MISS_TABLE); families ordered by that margin (smallest first).
#   closest:   a family is eligible when one of its tried rows is a usable on-budget mesh (status ok, tris_out within
#              the budget, mean_vis present: it failed quality guards only); families ordered by the router's own
#              best_failing() order of that row (fewest failed guards, then lowest mean_vis); one arm per family.
SECOND_TRY_MODES = ("off", "near_miss", "closest")
DEFAULT_SECOND_TRY = "closest"  # chosen on set v1 (LOMO) only, stated before the v2 run: README "FYM-RT5"
SECOND_TRY_MAX = 2
NEAR_MISS_BAND = 0.20
# ONE table. margin = |value - limit| / |limit| from the guard's own reason line ("<guard> <value> <op> <limit>");
# near miss = margin <= NEAR_MISS_BAND. Guards with no meaningful margin are never a near miss.
NEAR_MISS_TABLE: tuple[tuple[str, str], ...] = (
    ("tris_out (over budget)", "tris_out <= 1.2 * (1.02 * budget)"),
    ("hidden_area_share / sliver_area_share / sliver_tri_share / back_facing_vis_share", "value <= 1.2 * (input + delta)"),
    ("boundary_edges", "value <= 1.2 * (1.1 * input + 8)"),
    ("area_ratio_visible / area_ratio below the minimum", "value >= 0.8 * 0.8"),
    ("area_ratio_visible / area_ratio above the maximum", "value <= 1.2 * 1.25"),
    ("component_coverage", "value >= 0.8 * (input - 0.05)"),
    ("normal_dev_vis_deg", "value <= 1.2 * cap"),
    ("haus_vis (vs comparator or absolute cap)", "value <= 1.2 * limit"),
    ("sil_iou_min", "value >= 0.8 * limit"),
    ("sil_contour_px_max", "value <= 1.2 * limit"),
    ("pinch_vertices / components_out", "never (a topology change has no margin)"),
    ("manifold lost / watertight lost / missing value / status / run failed / uniform error", "never"),
)
NEAR_MISS_NEVER = ("pinch_vertices", "components_out")


def _eval_limit(expr: str) -> float | None:
    import ast
    import operator
    ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}

    def ev(n: Any) -> float:
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return float(n.value)
        if isinstance(n, ast.BinOp) and type(n.op) in ops:
            return ops[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -ev(n.operand)
        raise ValueError(expr)
    try:
        return ev(ast.parse(expr, mode="eval").body)
    except (ValueError, SyntaxError):
        return None


def reason_margin(reason: str) -> dict[str, Any] | None:
    """Parse one guard reason line into {guard, value, op, limit, margin}; None when it has no numeric margin
    (booleans, missing values, status / run failures, topology counts: NEAR_MISS_TABLE 'never' rows)."""
    import re
    m = re.match(r"^([a-z_0-9]+) (-?[0-9.]+(?:e[-+]?[0-9]+)?) ([<>]) (.+)$", reason)
    if not m:
        return None
    guard, val, op, lim_s = m.group(1), float(m.group(2)), m.group(3), m.group(4)
    if guard in NEAR_MISS_NEVER:
        return None
    lim_s = re.sub(r"\(total-area ratio [^)]*\)", "", lim_s)
    lim_s = re.sub(r"budget \((\d+)\)", r"\1", lim_s).replace("input ", "").strip()
    lim = _eval_limit(lim_s)
    if lim is None or lim == 0 or not math.isfinite(lim):
        return None
    return {"guard": guard, "value": val, "op": op, "limit": lim, "margin": abs(val - lim) / abs(lim)}


def _next_family_arm(family: str, ranking: Sequence[str], tried: set[str]) -> str | None:
    return next((a for a in ranking if a not in tried and family_of(a) == family), None)


def second_try_queue(rows: Sequence[Mapping[str, Any]], mode: str, ranking: Sequence[str], skip_families: set[str],
                     max_runs: int = SECOND_TRY_MAX) -> list[dict[str, Any]]:
    """The second-try arms (at most `max_runs`), each with {family, because, margin, from_arm, arm, why}."""
    if mode == "off" or max_runs <= 0:
        return []
    tried = {r["arm"] for r in rows}
    best: dict[str, tuple[Any, dict[str, Any]]] = {}  # family -> (sort key, info)
    for i, r in enumerate(rows):
        f = r.get("family") or family_of(r["arm"])
        if f in skip_families or r.get("status") == "skipped_time_cap" or not r["guard_reasons"]:
            continue
        if mode == "near_miss":
            if len(r["guard_reasons"]) != 1:
                continue
            mg = reason_margin(r["guard_reasons"][0])
            if mg is None or mg["margin"] > NEAR_MISS_BAND:
                continue
            key: Any = (mg["margin"], i)
            info = {"because": r["guard_reasons"][0], "guard": mg["guard"], "margin": round(mg["margin"], 4)}
        else:  # closest
            m = r.get("metrics") or {}
            mv = _num(m.get("mean_vis"))
            if not r.get("candidate_path") or str(m.get("status") or "") != "ok" or mv is None or any(
                    g.startswith(("status=", "tris_out", "mean_vis", "run failed")) for g in r["guard_reasons"]):
                continue
            key = (len(r["guard_reasons"]), mv, i)
            info = {"because": "; ".join(r["guard_reasons"]), "guard": "closest usable failing mesh",
                    "margin": {"failed_guards": len(r["guard_reasons"]), "mean_vis": mv}}
        if f not in best or key < best[f][0]:
            best[f] = (key, dict(info, from_arm=r["arm"]))
    out: list[dict[str, Any]] = []
    for f, (_, info) in sorted(best.items(), key=lambda kv: kv[1][0]):
        if len(out) >= max_runs:
            break
        nxt = _next_family_arm(f, ranking, tried)
        if nxt is None:
            continue
        tried.add(nxt)
        out.append(dict(info, family=f, arm=nxt,
                        why=f"second try ({mode}): next arm of family {f} after {info['from_arm']} ({info['because']})"))
    return out


# ---------------------------------------------------------------- guards
def _num(v: Any) -> float | None:
    if isinstance(v, bool) or v is None or v == "":
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def usable_row(row: Mapping[str, Any], budget: int) -> list[str]:
    """Budget / status checks; empty list = usable."""
    bad: list[str] = []
    if str(row.get("status") or "") != "ok":
        bad.append(f"status={row.get('status') or 'missing'}")
        return bad
    t = _num(row.get("tris_out"))
    if t is None or t <= 0:
        bad.append("tris_out missing")
    elif t > BUDGET_TOL * budget:
        bad.append(f"tris_out {int(t)} > {BUDGET_TOL} * budget ({budget})")
    if _num(row.get("mean_vis")) is None:
        bad.append("mean_vis missing")
    return bad


def guard_reasons(row: Mapping[str, Any], selfrow: Mapping[str, Any], budget: int,
                  comparator: Mapping[str, Any] | None, *, sil_contour_tol: float = 1.0) -> list[str]:
    """Why a candidate may NOT win ([] = passes). `selfrow` = the input scored against itself (guard anchors);
    `comparator` = the plain-decimation row of the same cell (None when unusable / fails absolute guards: comparative
    guards against decimate are skipped, while input-anchored pinch & component guards stay active)."""
    bad = usable_row(row, budget)
    if bad:
        return bad
    S = bench_score_mod
    out: list[str] = []
    if selfrow.get("manifold") in (True, "true", "True") and row.get("manifold") not in (True, "true", "True"):
        out.append("manifold lost")
    if selfrow.get("watertight") in (True, "true", "True") and row.get("watertight") not in (True, "true", "True"):
        out.append("watertight lost")

    def lim(col: str, delta: float) -> None:
        a, b = _num(row.get(col)), _num(selfrow.get(col))
        if a is None:
            out.append(f"{col} missing")
        elif b is not None and a > b + delta:
            out.append(f"{col} {a:.4g} > input {b:.4g} + {delta}")

    lim("hidden_area_share", S.HIDDEN_DELTA)
    lim("sliver_area_share", S.SLIVER_AREA_DELTA)
    lim("sliver_tri_share", S.SLIVER_TRI_DELTA)
    be, be_in = _num(row.get("boundary_edges")), _num(selfrow.get("boundary_edges"))
    if be is None:
        out.append("boundary_edges missing")
    elif be_in is not None and be > S.BOUNDARY_FACTOR * be_in + S.BOUNDARY_SLACK:
        out.append(f"boundary_edges {int(be)} > {S.BOUNDARY_FACTOR} * input {int(be_in)} + {S.BOUNDARY_SLACK}")
    ar = _num(row.get("area_ratio"))
    arv = S.area_ratio_visible(row, selfrow)  # FYM-MP1: against the VISIBLE input area where the scorer has it
    if ar is None and _num(selfrow.get("area_ratio")) is not None:
        out.append("area_ratio missing")
    elif arv is not None:
        if arv < S.AREA_RATIO_MIN_FACTOR:
            out.append(f"area_ratio_visible {arv:.3f} < {S.AREA_RATIO_MIN_FACTOR} (total-area ratio {ar:.3f})")
        elif arv > S.AREA_RATIO_MAX_FACTOR:
            out.append(f"area_ratio_visible {arv:.3f} > {S.AREA_RATIO_MAX_FACTOR} (total-area ratio {ar:.3f})")
        elif ar is not None and ar > S.AREA_RATIO_MAX_FACTOR:
            out.append(f"area_ratio {ar:.3f} > {S.AREA_RATIO_MAX_FACTOR}")
    elif ar is not None:
        if ar < S.AREA_RATIO_MIN_FACTOR:
            out.append(f"area_ratio {ar:.3f} < {S.AREA_RATIO_MIN_FACTOR}")
        elif ar > S.AREA_RATIO_MAX_FACTOR:
            out.append(f"area_ratio {ar:.3f} > {S.AREA_RATIO_MAX_FACTOR}")
    cc, cc_in = _num(row.get("component_coverage")), _num(selfrow.get("component_coverage"))
    if cc is None and cc_in is not None:
        out.append("component_coverage missing")
    elif cc is not None and cc_in is not None and cc < cc_in - S.COMPONENT_COVERAGE_DELTA:
        out.append(f"component_coverage {cc:.3f} < input {cc_in:.3f} - {S.COMPONENT_COVERAGE_DELTA}")
    nd = _num(row.get("normal_dev_vis_deg"))
    cap = S.NORMAL_DEV_CAP
    if comparator is not None:
        cnd = _num(comparator.get("normal_dev_vis_deg"))
        if cnd is not None:
            cap = min(cnd + S.NORMAL_DEV_DELTA, S.NORMAL_DEV_CAP)
    if nd is not None and nd > cap:
        out.append(f"normal_dev_vis_deg {nd:.1f} > {cap:.1f}")
    if comparator is not None:
        def pair(col: str):
            a, b = _num(row.get(col)), _num(comparator.get(col))
            return None if a is None or b is None else (a, b)
        out += comparative_guard_reasons(pair, COMPARATIVE_COLS, sil_contour_tol=sil_contour_tol)
    else:
        # When comparator is absent (e.g. decimate stalled over budget or folded normals), keep input-anchored
        # topology and absolute shape guards active so candidates cannot introduce new pinch vertices, shatter
        # into extra components, or collapse / crush visible parts (GLM-R8 F3).
        pv, pv_in = _num(row.get("pinch_vertices")), _num(selfrow.get("pinch_vertices"))
        if pv is not None and pv_in is not None and pv > pv_in:
            out.append(f"pinch_vertices {int(pv)} > input {int(pv_in)}")
        co, co_in = _num(row.get("components_out")), _num(selfrow.get("components_out"))
        if co is not None and co_in is not None and co > co_in:
            out.append(f"components_out {int(co)} > input {int(co_in)}")
        # Single comparator-absent shape guard from scripts/bench/score.py (FYM-I3 reconciling MP1v + RT3 F3)
        out += S.abs_shape_guard_reasons(row)
        out += S.abs_selfcheck_guard_reasons(row, selfrow)  # FYM-RT5: back-facing + uniform-error (noise) self-checks
    return out


def _exact_slivers(candidate: Mapping[str, Any], selfrow: Mapping[str, Any], budget: int) -> bool:
    """Only waive excess slivers on an apparently unchanged closed surface, never missing scores."""
    reasons = candidate["guard_reasons"]
    if not reasons or not all(r.startswith(("sliver_area_share ", "sliver_tri_share ")) for r in reasons):
        return False
    m = candidate["metrics"]
    for row in (selfrow, m):
        if row.get("manifold") is not True or row.get("watertight") is not True:
            return False
        for key in ("sliver_area_share", "sliver_tri_share"):
            share = _num(row.get(key))
            if share is None or not 0 <= share <= 1:
                return False
    components = _num(selfrow.get("components_out"))
    if components is None or _num(m.get("components_out")) != components or _num(m.get("tris_out")) != budget:
        return False
    # Round-off only: normalized two-sided distances and visible facet angles (degrees).
    for key, cap in (("mean_vis", 1e-9), ("haus_vis", 1e-7), ("normal_dev_vis_deg", 1e-5),
                     ("normal_dev_vis_p95_deg", 1e-5)):
        v = _num(m.get(key))
        if v is None or not 0 <= v <= cap:
            return False
    area = _num(m.get("area_ratio"))
    return (area is not None and abs(area - 1) <= 1e-7
            and _num(m.get("sil_iou_min")) == _num(m.get("component_coverage")) == 1
            and all(_num(m.get(k)) == 0 for k in ("sil_contour_px_max", "back_facing_vis_share", "bake_wrong_share",
                                                   "hidden_area_share", "pinch_vertices", "boundary_edges")))


def comparator_for(row: Mapping[str, Any] | None, selfrow: Mapping[str, Any], budget: int) -> Mapping[str, Any] | None:
    """The comparative-guard anchor: the plain-decimation row, but ONLY when it passes the absolute guards itself
    (a comparator that is itself unacceptable, e.g. stalled over budget or folded normals, would distort the anchor)."""
    if not row or guard_reasons(row, selfrow, budget, None):
        return None
    return row


def pick_winner(rows: Sequence[Mapping[str, Any]]) -> int | None:
    """Index of the guard-passing row with the lowest mean_vis; ties -> earlier (lower rank). None if none passes."""
    best, best_v = None, math.inf
    for i, r in enumerate(rows):
        if r["guard_reasons"]:
            continue
        v = _num(r["metrics"].get("mean_vis"))
        if v is not None and v < best_v:
            best, best_v = i, v
    return best


def best_failing(rows: Sequence[Mapping[str, Any]]) -> int | None:
    """Index of the guard-FAILING candidate that has a mesh and fails the least: usable on-budget meshes first (so an
    empty 0-face output or an over-budget stall whose guard_reasons short-circuited at 1 item never beats an on-budget
    failing mesh), then fewest reasons, then lowest mean_vis, then earlier row."""
    best, best_key = None, None
    for i, r in enumerate(rows):
        if not r.get("candidate_path") or not r["guard_reasons"]:
            continue
        m = r.get("metrics") or {}
        mv = _num(m.get("mean_vis"))
        usable_ok = (
            str(m.get("status") or "") == "ok"
            and mv is not None
            and not any(g.startswith(("status=", "tris_out", "mean_vis")) for g in r["guard_reasons"])
        )
        opened = OPENED_REASON in r["guard_reasons"] or "watertight lost" in r["guard_reasons"]
        key = (1 if opened else 0, 0 if usable_ok else 1, len(r["guard_reasons"]), math.inf if mv is None else mv, i)
        if best_key is None or key < best_key:
            best, best_key = i, key
    return best


# ---------------------------------------------------------------- backend (real CLI)
SCORE_COLS = (
    "mean_vis", "haus_vis", "t2c_mean_vis", "tris_out", "status", "normal_dev_vis_deg", "normal_dev_vis_p95_deg",
    "back_facing_vis_share", "bake_wrong_share", "sil_iou_min", "sil_contour_px_max", "hidden_area_share",
    "sliver_area_share", "sliver_tri_share", "area_ratio", "component_coverage", "manifold", "watertight",
    "pinch_vertices", "components_out", "boundary_edges",
)


def parse_arm_spec(arm: str) -> tuple[str, list[str]]:
    """Split optional '+flow' suffix on a builtin quad arm into (base_arm, extra_set_flags)."""
    if arm.endswith("+flow"):
        return arm[:-len("+flow")], ["quad.integer_solver=flow"]
    return arm, []


class CliBackend:
    """Runs the real fymesher CLI through the bench harness helpers (bounded, memory-limited, deterministic)."""

    def __init__(self, fymesher_bin: str, work: Path, samples: int = 200_000, seed: int = 1, timeout_s: int = 900,
                 structure_timeout_s: float = DEFAULT_STRUCTURE_TIMEOUT_S):
        import arms  # noqa: F401  (scripts/bench/baselines/arms.py via sys.path above)
        self.bin, self.work, self.samples, self.seed, self.timeout_s = fymesher_bin, Path(work), samples, seed, timeout_s
        self.structure_timeout_s = max(1, int(math.ceil(structure_timeout_s)))
        self.mem = 12_000_000_000

    def _run_json(self, cmd: list[str], name: str) -> dict[str, Any]:
        import arms
        res = arms.run_bounded(cmd, self.work / "logs" / f"{name}.time", timeout_s=self.timeout_s, mem_bytes=self.mem)
        if res.rc != 0:
            # FYM-FIX299: the reason only, on one line; the internal command and the CLI's own prefix are not the user's
            lines = [x.strip() for x in res.stderr.splitlines() if x.strip()]
            reason = lines[-1].removeprefix("fymesher:").strip() if lines else ""
            raise RuntimeError(reason[-200:] or f"fymesher {cmd[1]} failed (rc={res.rc})")
        return json.loads(res.stdout)

    def measure(self, mesh: Path, budget: int) -> tuple[dict[str, Any], dict[str, Any], list[list[str]]]:
        info_cmd = [self.bin, "info", str(mesh)]
        info = self._run_json(info_cmd, "info")
        self._last_info, self._last_info_mesh = info, str(mesh)  # FYM-R5: reused by measure_consolidation
        selfrow = self.score(mesh, mesh, "input-self", samples=min(self.samples, 50_000))[0]
        feats: dict[int, dict[str, Any]] = {}
        cmds = [info_cmd]
        for ang in CREASE_ANGLES:
            fcmd = [self.bin, "features", str(mesh), "--mode", "dihedral", "--angle", str(ang)]
            if ang == 35:
                fcmd.append("--length-per-area")  # FYM-FIX306: the crease35_length property
            feats[ang] = self._run_json(fcmd, f"features{ang}")
            cmds.append(fcmd)
        return derive_properties(info, selfrow, budget, feats), selfrow, cmds

    def _try_run_json(self, cmd: list[str], name: str) -> tuple[dict[str, Any] | None, str | None]:
        import arms
        res = arms.run_bounded(cmd, self.work / "logs" / f"{name}.time", timeout_s=self.timeout_s, mem_bytes=self.mem)
        if res.rc != 0:
            return None, f"{' '.join(cmd[:3])} failed rc={res.rc}: {res.stderr.strip()[-200:]}"
        try:
            return json.loads(res.stdout), None
        except ValueError as exc:
            return None, f"{' '.join(cmd[:3])} invalid json: {exc}"

    def measure_consolidation(self, mesh: Path, props: Mapping[str, Any]) -> tuple[dict[str, Any], list[list[str]]]:
        """FYM-R5 signal: for 2+ components, `fymesher info --weld WELD_REL x diag` and `fymesher visibility`."""
        info = self._last_info if getattr(self, "_last_info_mesh", None) == str(mesh) else None
        cmds: list[list[str]] = []
        if info is None:
            cmd = [self.bin, "info", str(mesh)]
            info = self._run_json(cmd, "info_consolidate")
            cmds.append(cmd)
        if int(info["topology"]["components"]) < 2:
            return consolidation_signals(info, None, None), cmds
        diag = float(info.get("bbox_diag") or 0.0)
        infow, err_w = None, None
        if math.isfinite(diag) and diag > 0.0:
            wcmd = [self.bin, "info", str(mesh), "--weld", repr(WELD_REL * diag)]
            infow, err_w = self._try_run_json(wcmd, "info_weld_consolidate")
            cmds.append(wcmd)
        vcmd = [self.bin, "visibility", str(mesh)]
        vis, err_v = self._try_run_json(vcmd, "visibility_consolidate")
        cmds.append(vcmd)
        sig = consolidation_signals(info, infow, vis)
        errs = [e for e in (err_w, err_v) if e]
        if errs:
            sig["errors"] = errs
        return sig, cmds

    def measure_layers(self, mesh: Path) -> tuple[dict[str, Any], list[list[str]]]:
        """FYM-R6: one `fymesher diagnose` call (no visibility / self-intersection pass); the signals of LAYERS_RULES."""
        cmd = [self.bin, "diagnose", str(mesh)]
        t0 = time.monotonic()
        import hashlib
        doc, err = self._try_run_json(cmd, "diagnose_" + hashlib.sha1(str(mesh).encode()).hexdigest()[:10])
        sig = layers_signals(doc)
        sig["seconds"] = round(time.monotonic() - t0, 3)
        if err:
            sig["errors"] = [err]
        return sig, [cmd]

    def arm_command(self, arm: str, mesh: Path, budget: int, outdir: Path,
                    extra_set: Sequence[str] = ()) -> list[str]:
        base_arm, suffix_set = parse_arm_spec(arm)
        all_set = list(suffix_set) + [s for s in extra_set if s not in suffix_set]
        if base_arm == "vc_ours":
            return [self.bin, "voxel", str(mesh), "-o", str(outdir / "candidate.glb"), "--faces", str(int(budget))]
        if base_arm == "structure":
            import arms
            return arms.structure_command(mesh, budget, outdir, self.bin, timeout_s=self.structure_timeout_s)
        recipe = base_arm if base_arm.startswith("builtin:") else str(REPO / base_arm[len("recipe:"):])
        cmd = [self.bin, "run", recipe, str(mesh), "-o", str(outdir / "router_out"), "--set", f"budget.tris={int(budget)}"]
        if base_arm == "builtin:remesh":
            cmd += ["--set", f"remesh.target_faces={int(budget)}"]
        elif base_arm == "builtin:quad":
            cmd += ["--set", f"quad.budgets=[{int(budget)}]"]
        for s in all_set:
            cmd += ["--set", s]
        return cmd

    def run(self, arm: str, mesh: Path, budget: int, name: str,
            extra_set: Sequence[str] = ()) -> dict[str, Any]:
        import arms
        base_arm, suffix_set = parse_arm_spec(arm)
        all_set = list(suffix_set) + [s for s in extra_set if s not in suffix_set]
        rel = ("cands", name)
        d = arms.safe_file(self.work, *rel)
        if not all_set:
            arm_to = self.structure_timeout_s if base_arm == "structure" else self.timeout_s
            res = arms.run_arm(base_arm, mesh, budget, self.work, rel, fymesher_bin=self.bin,
                               timeout_s=arm_to, mem_bytes=self.mem)
            res["command"] = self.arm_command(arm, mesh, budget, d)
            return res
        # Custom --set overrides (e.g. quad.integer_solver=flow): execute through the same bounded runner
        run_dir = arms.safe_file(self.work, *rel, "router_out")
        run_dir.mkdir(parents=True, exist_ok=True)
        run_json_path = arms.safe_file(self.work, *rel, "router_out", "run.json")
        time_file = arms.safe_file(self.work, *rel, "arm.time")
        cmd = self.arm_command(arm, mesh, budget, d, extra_set=all_set)
        proc = arms.run_bounded(cmd, time_file, timeout_s=self.timeout_s, mem_bytes=self.mem)
        arms.fresh(arms.safe_file(self.work, *rel, "arm.stdout.txt")).write_text(proc.stdout, encoding="utf-8")
        arms.fresh(arms.safe_file(self.work, *rel, "arm.stderr.txt")).write_text(proc.stderr, encoding="utf-8")
        written = proc.rc in arms.WRITTEN_RCS  # FYM-BH1: 4 = written over budget; the budget guard judges it
        status = "ok" if written else arms.classify_rc(proc.rc)
        actual_cand = arms._find_builtin_mesh(run_dir, run_json_path) if written else None
        if written and actual_cand is None:
            status = "no_mesh_output"
        return {
            "arm": arm,
            "rc": proc.rc,
            "status": status,
            "candidate": str(actual_cand) if actual_cand is not None else None,
            "run_json": str(run_json_path) if run_json_path.is_file() else None,
            "wall_s": proc.wall_s,
            "peak_kb": proc.peak_kb,
            "command": cmd,
        }

    def score(self, ref: Path, cand: Path, name: str, samples: int | None = None) -> tuple[dict[str, Any], float, list[str]]:
        t0 = time.monotonic()
        entry = {"item": name, "arm": name, "budget": 0, "rc": 0, "status": "ok", "candidate": str(cand),
                 "reference": str(ref), "set": "route", "truth": "input", "work_rel": ("score", name)}
        row = bench_score_mod.score_entry(entry, fymesher_bin=self.bin, out_root=self.work,
                                          samples=samples or self.samples, seed=self.seed, timeout_s=self.timeout_s,
                                          mem_bytes=self.mem)
        cmd = [self.bin, "bench-score", str(ref), str(cand), "--samples", str(samples or self.samples),
               "--seed", str(self.seed), "--json"]
        return {k: row.get(k) for k in SCORE_COLS}, time.monotonic() - t0, cmd


def _run_candidate(
    c: Mapping[str, Any],
    role: str,
    idx: int,
    *,
    mesh_r: Path,
    budget: int,
    backend: Any,
    t_start: float,
    time_cap_s: float,
    allow_skip: bool,
    widened_from: str | None = None,
    contain_errors: bool = False,
) -> dict[str, Any]:
    _progress_arm(idx, str(c["arm"]))
    row: dict[str, Any] = {
        "arm": c["arm"],
        "rank": c.get("rank", 0),
        "family": family_of(c["arm"]),
        "why": c.get("why", ""),
        "role": role,
        "status": "",
        "seconds": {},
        "metrics": {},
        "guard_reasons": [],
        "commands": [],
    }
    if widened_from is not None:
        row["widened_from"] = widened_from
    remaining = time_cap_s - (time.monotonic() - t_start)
    if allow_skip and remaining <= 0:
        row["status"] = "skipped_time_cap"
        row["guard_reasons"] = ["skipped: time cap reached"]
        return row
    safe_arm = c["arm"].replace(":", "_").replace("/", "_").replace(".", "_").replace("+", "_")
    name = f"{idx:02d}_{safe_arm}"
    extra_set = c.get("set") or ()
    try:
        if extra_set:
            try:
                res = backend.run(c["arm"], mesh_r, budget, name, extra_set=extra_set)
            except TypeError:
                res = backend.run(c["arm"], mesh_r, budget, name)
        else:
            res = backend.run(c["arm"], mesh_r, budget, name)
    except Exception as exc:
        if not contain_errors:
            raise
        err_s = f"{type(exc).__name__}: {str(exc)[:200]}"
        row["status"] = "arm_error"
        row["run_rc"] = -1
        row["error"] = err_s
        row["guard_reasons"] = [f"run failed: status=arm_error rc=-1 ({err_s})"]
        return row
    row["seconds"]["run"] = res.get("wall_s")
    row["commands"].append(res.get("command"))
    row["status"] = res.get("status", "")
    row["run_rc"] = res.get("rc")
    if res.get("error"):
        row["error"] = str(res["error"])
    wt = read_watertight_check(res.get("run_json"))
    if wt is not None:
        row["watertight_check"] = wt
        if wt.get("open_by_design"):
            row["open_by_design"] = True  # FYM-WT1: a card / billboard arm, labelled in route.json
    if res.get("rc") in (0, 4) and res.get("candidate"):  # FYM-BH1: 4 = written over budget (the guards judge it)
        try:
            m, secs, cmd = backend.score(mesh_r, Path(res["candidate"]), name)
            row["metrics"], row["seconds"]["score"] = m, secs
            row["commands"].append(cmd)
            row["candidate_path"] = res["candidate"]
            row["status"] = m.get("status") or row["status"]
        except Exception as exc:
            if not contain_errors:
                raise
            err_s = f"{type(exc).__name__}: {str(exc)[:200]}"
            row["status"] = "score_error"
            row["error"] = err_s
            row["guard_reasons"] = [f"run failed: status=score_error ({err_s})"]
    else:
        row["guard_reasons"] = [f"run failed: status={res.get('status')} rc={res.get('rc')}"]
        if opened_unlabelled(row):
            row["guard_reasons"].append(OPENED_REASON)
    return row


OPENED_REASON = "opened (watertight rule: closed input, open output)"


def read_watertight_check(run_json: str | os.PathLike[str] | None) -> dict[str, Any] | None:
    """FYM-WT1: the `watertight_check` record of an arm's run.json (None when absent / unreadable)."""
    if not run_json:
        return None
    try:
        wt = json.loads(Path(run_json).read_text(encoding="utf-8")).get("watertight_check")
    except (OSError, ValueError, AttributeError):
        return None
    return wt if isinstance(wt, dict) else None


def opened_unlabelled(row: Mapping[str, Any]) -> bool:
    """FYM-WT1 hard guard on every arm and every purpose: the arm's own post-condition says a closed input came out
    open and no step labelled the output `open_by_design` (a card arm declares that in its recipe)."""
    wt = row.get("watertight_check") or {}
    return bool(wt.get("opened")) and not bool(wt.get("open_by_design"))


def _read_quad_meta(cand_path: Path) -> tuple[Path | None, dict[str, Any] | None]:
    q_obj = cand_path.parent / "lod0_quads_v01.obj"
    q_rep = cand_path.parent / "quad_report.json"
    meta: dict[str, Any] | None = None
    if q_rep.is_file():
        try:
            meta = json.loads(q_rep.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            meta = None
    return (q_obj if q_obj.is_file() else None), meta


# ---------------------------------------------------------------- outputs
_OUTPUT_STEMS = ("routed", "routed_best_failing")


def _is_router_output(name: str) -> bool:
    """Files this router writes into --out (and their temp names): route.json, routed.<ext>, routed_quads.obj,
    routed_best_failing.<ext>, `.<name>.tmp`."""
    if name.startswith(".") and name.endswith(".tmp"):
        name = name[1:-len(".tmp")]
    return name in ("route.json", "routed_quads.obj") or Path(name).stem in _OUTPUT_STEMS


def clear_previous_outputs(out_r: Path) -> list[str]:
    """FYM-RT3 (GLM-R8 F4): remove a previous run's router outputs from --out before this run writes anything, so a
    run that ends rc 3 (or fails after the argument checks) never leaves an older routed.<ext> next to its route.json.
    Only regular files / symlinks with the router's own names are removed (never followed, never a directory)."""
    removed: list[str] = []
    if not out_r.is_dir():
        return removed
    for p in sorted(out_r.iterdir()):
        if _is_router_output(p.name) and (p.is_symlink() or p.is_file()):
            p.unlink()
            removed.append(p.name)
    return removed


_ATTRIBUTE_NAMES = (
    "UVs",
    "normals",
    "vertex colours",
    "materials",
    "textures",
    "skin weights",
    "morph targets",
    "animations",
)
_MAX_ATTR_SCAN_BYTES = 256 << 20


def _gltf_attribute_names(doc: Any) -> list[str] | None:
    if not isinstance(doc, dict):
        return None
    has = [False] * len(_ATTRIBUTE_NAMES)
    meshes = doc.get("meshes")
    if isinstance(meshes, list):
        for mesh in meshes:
            if not isinstance(mesh, dict):
                continue
            prims = mesh.get("primitives")
            if not isinstance(prims, list):
                continue
            for prim in prims:
                if not isinstance(prim, dict):
                    continue
                attrs = prim.get("attributes")
                if isinstance(attrs, dict):
                    for key in attrs:
                        if not isinstance(key, str):
                            continue
                        if key.startswith("TEXCOORD_"):
                            has[0] = True
                        if key == "NORMAL":
                            has[1] = True
                        if key.startswith("COLOR_"):
                            has[2] = True
                        if key.startswith("JOINTS_"):
                            has[5] = True
                if prim.get("material") is not None:
                    has[3] = True
                if prim.get("targets") is not None:
                    has[6] = True
    images = doc.get("images")
    has[4] = isinstance(images, list) and len(images) > 0
    anims = doc.get("animations")
    has[7] = isinstance(anims, list) and len(anims) > 0
    return [name for name, present in zip(_ATTRIBUTE_NAMES, has) if present]


def _mesh_attribute_names(path: Path) -> list[str] | None:
    """Same attribute names/order as `fymesher_core::attrs::input_attribute_names`; None if unreadable / unsupported."""
    ext = path.suffix.lower()
    try:
        st = path.stat()
        if not path.is_file():
            return None
        if ext == ".obj":
            if st.st_size > _MAX_ATTR_SCAN_BYTES:
                return None
            has = [False] * len(_ATTRIBUTE_NAMES)
            saw_geom = False
            with path.open("rb") as fh:
                for line in fh:
                    parts = line.split()
                    if not parts:
                        continue
                    head = parts[0]
                    if head == b"vt":
                        has[0] = True
                    elif head == b"vn":
                        has[1] = True
                    elif head == b"v":
                        saw_geom = True
                        count = 0
                        for tok in parts[1:]:
                            if tok[0:1] == b"#":
                                break
                            count += 1
                        if count >= 6:
                            has[2] = True
                    elif head == b"usemtl":
                        has[3] = True
                    elif head == b"f":
                        saw_geom = True
            if not saw_geom:
                return None
            return [name for name, present in zip(_ATTRIBUTE_NAMES, has) if present]
        if ext == ".gltf":
            if st.st_size > _MAX_ATTR_SCAN_BYTES:
                return None
            doc = json.loads(path.read_text(encoding="utf-8"))
            return _gltf_attribute_names(doc)
        if ext == ".glb":
            if st.st_size < 20:
                return None
            with path.open("rb") as fh:
                hdr = fh.read(20)
                if len(hdr) < 20 or hdr[:4] != b"glTF" or hdr[16:20] != b"JSON":
                    return None
                jlen = struct.unpack_from("<I", hdr, 12)[0]
                if jlen > st.st_size - 20 or jlen > _MAX_ATTR_SCAN_BYTES:
                    return None
                raw_json = fh.read(jlen)
            doc = json.loads(raw_json.decode("utf-8"))
            return _gltf_attribute_names(doc)
    except (OSError, ValueError, TypeError, struct.error):
        return None
    return None


def _warn_dropped_attributes(inp: Path, out: Path) -> None:
    """FYM-FIX281 (E1): warn on stderr (matching the CLI wording) when `out` drops attributes present in `inp`."""
    in_attrs = _mesh_attribute_names(inp)
    if not in_attrs:
        return
    out_attrs = _mesh_attribute_names(out)
    if out_attrs is None:
        return
    out_set = set(out_attrs)
    dropped = [name for name in in_attrs if name not in out_set]
    if not dropped:
        return
    if not out_attrs:
        print(
            f"warning: the output keeps positions and faces only; dropped from the input: {', '.join(dropped)}",
            file=sys.stderr,
        )
    else:
        print(f"warning: dropped from the input: {', '.join(dropped)}", file=sys.stderr)


def _atomic_copy(src: Path, dest: Path) -> None:
    """Copy to a temp name in the same directory, then rename (a reader never sees a half-written output)."""
    tmp = dest.with_name(f".{dest.name}.tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dest)


def _atomic_write_text(dest: Path, text: str) -> None:
    tmp = dest.with_name(f".{dest.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, dest)


def _inner_outcome(ip_rec: Mapping[str, Any], w: int | None, rows: Sequence[Mapping[str, Any]],
                   by_design: bool) -> str | None:
    """FYM-K1: route.json `inner_parts.outcome`: kept | partially_kept | lost | dropped_by_design | no_inner_parts |
    not_judged (no diagnose) | None (no winner)."""
    if w is None:
        return None
    if ip_rec.get("outcome"):
        return str(ip_rec["outcome"])
    mine = [c for c in ip_rec.get("checked") or [] if c.get("row") == w]
    if not mine or mine[-1].get("inner_parts_lost") is None:
        return "not_judged"
    if mine[-1].get("inner_parts_lost"):
        return "dropped_by_design" if by_design else "lost"
    n_in = mine[-1].get("input_inner_parts")
    return "kept" if isinstance(n_in, int) and n_in >= 1 else "no_inner_parts"


# ---------------------------------------------------------------- routing
def route(mesh: Path, budget: int, out: Path, *, backend: Any, tree: Mapping[str, Any], k: int = 3,
          arbiter: bool = True, want: str = "tris", time_cap_s: float = 600.0,
          tree_path: str = "", widen_m: int = DEFAULT_WIDEN_M, pick: str = DEFAULT_PICK,
          prefilter_rules: Sequence[Mapping[str, Any]] | None = None,
          second_try: str = DEFAULT_SECOND_TRY, purpose_plan: Mapping[str, Any] | None = None,
          m2: bool = True, families_extra: Sequence[str] = (),
          consolidate: str | None = None,
          consolidate_rule: str = DEFAULT_CONSOLIDATE_RULE,
          wt_preference: str = DEFAULT_WT_PREFERENCE,
          keep_inner_parts: str | None = None, inner_parts: str | None = None,
          source: str = DEFAULT_SOURCE, exact_slivers: bool = False) -> dict[str, Any]:
    t_start = time.monotonic()
    # FYM-RT6: the purpose (default static_prop = the router before RT6: every guard kept, lowest mean_vis wins)
    pplan = purpose_plan if purpose_plan is not None else purpose_mod.plan(None)
    mesh_r = Path(mesh).resolve()
    out_r = Path(out).resolve()
    if not mesh_r.is_file():
        raise Refused(f"input is not a file: {mesh}")
    if budget <= 0:
        raise Refused("budget must be > 0")
    if k < 1:
        raise Refused("k must be >= 1")
    if widen_m < 0:
        raise Refused("widen_m must be >= 0")
    if want not in ("tris", "quads"):
        raise Refused("--want must be tris or quads")
    if pick not in PICK_MODES:
        raise Refused(f"--pick must be one of {PICK_MODES}")
    if second_try not in SECOND_TRY_MODES:
        raise Refused(f"--second-try must be one of {SECOND_TRY_MODES}")
    consolidate, cons_origin = resolve_consolidate(consolidate, source)  # FYM-KL2: switch > --source > default
    if consolidate not in CONSOLIDATE_MODES:
        raise Refused(f"--consolidate must be one of {CONSOLIDATE_MODES}")
    if consolidate_rule not in CONSOLIDATE_RULE_NAMES:
        raise Refused(f"--consolidate-rule must be one of {CONSOLIDATE_RULE_NAMES}")
    if wt_preference not in WT_PREFERENCE_MODES:
        raise Refused(f"--wt-preference must be one of {WT_PREFERENCE_MODES}")
    # FYM-K1/KL2: switch (or its `keep_inner_parts` on|off alias, FYM-R7) > --source hint > purpose (rule file data) > default keep
    ip_pol = inner_parts_policy(inner_parts, keep_inner_parts, pplan, source)
    wt_top: dict[str, Any] | None = None
    bad_fam = [f for f in families_extra if f not in OPT_IN_FAMILIES]
    if bad_fam:
        raise Refused(f"--families: unknown opt-in family {bad_fam[0]!r} (known: {', '.join(sorted(OPT_IN_FAMILIES))})")
    if not (isinstance(time_cap_s, (int, float)) and math.isfinite(time_cap_s) and time_cap_s > 0):
        raise Refused(f"time cap must be a finite number of seconds > 0 (got {time_cap_s})")
    if out_r == mesh_r:
        raise Refused(f"output path is the input file: {out}")
    if out_r.is_file():
        raise Refused(f"--out is a file: {out}")
    if out_r.is_relative_to(mesh_r):
        raise Refused("--out lies inside the input path")
    if mesh_r.is_relative_to(out_r):
        raise Refused("the input lies inside --out (candidates would overwrite it)")
    out_r.mkdir(parents=True, exist_ok=True)
    clear_previous_outputs(out_r)

    # FYM-R5m: with --consolidate auto the signal measurement is its own stage ('consolidation signal', index 1)
    sig_method = "measure_layers" if consolidate_rule == "layers" else "measure_consolidation"
    cons_stage = bool(arbiter and consolidate != "off" and hasattr(backend, sig_method))
    if _PROGRESS is not None:
        _PROGRESS.stage("measure", 0, max(k + 1 + int(cons_stage), 1), calls=4)
    props, selfrow, prop_cmds = backend.measure(mesh_r, budget)
    props["want"] = want
    notes: list[str] = []
    in_faces = props.get("tris")
    if isinstance(in_faces, int) and in_faces > 0 and budget >= in_faces:
        notes.append(f"budget {budget} >= input faces {in_faces}: nothing needs removing; the candidates may return "
                     f"the input nearly unchanged (accepted, not refused)")
    path, leaf, ancestors = walk_tree_with_ancestors(tree, props)
    cands = ranked_candidates(leaf)
    ctol = purpose_mod.contour_tol(pplan)
    all_arms = [c["arm"] for c in leaf_ranking_all(leaf)] + list(tree.get("fit", {}).get("global_ranking") or [])
    purpose_skip = {family_of(a) for a in all_arms if not purpose_mod.family_allowed(pplan, family_of(a))}
    if purpose_skip:
        cands = [c for c in cands if family_of(c["arm"]) not in purpose_skip]
        if not cands:
            raise Refused(f"purpose {pplan['names']}: no leaf candidate of an allowed family "
                          f"({pplan['families_allowed']})")

    def _guards(r: Mapping[str, Any], cmp_row: Mapping[str, Any] | None) -> list[str]:
        g = guard_reasons(r["metrics"], selfrow, budget, cmp_row, sil_contour_tol=ctol)
        if opened_unlabelled(r) and OPENED_REASON not in g:
            g.append(OPENED_REASON)
        if family_of(r["arm"]) in purpose_skip:
            g.append(f"family {family_of(r['arm'])} not allowed for purpose {'+'.join(pplan['names'])}")
        return g
    # FYM-RT4: diverse = round-robin over families of the leaf's full ranking (arbiter, tris only; static = rank 1)
    diverse = pick == "diverse" and arbiter and want == "tris"
    fired = prefilter(props, PREFILTER_RULES if prefilter_rules is None else prefilter_rules) if diverse else []
    skip_fams = {f["family"] for f in fired}
    if diverse:
        chosen = diverse_pick(leaf_ranking_all(leaf), k, skip_fams | purpose_skip)
    else:
        chosen = [dict(c, why=f"leaf rank {c['rank']}") for c in cands[: (k if arbiter else 1)]]
    # FYM-FS1: opt-in families (tris + arbiter only): one extra candidate each, after the leaf picks
    if arbiter and want == "tris":
        for f in families_extra:
            arm = OPT_IN_FAMILIES[f]
            if not purpose_mod.family_allowed(pplan, family_of(arm)):
                continue  # FYM-FS1b: an opt-in family obeys the purpose's family list like every other family
            if all(c["arm"] != arm for c in chosen):
                chosen = chosen + [{"arm": arm, "rank": 0, "why": f"opt-in family {f} (--families +{f})"}]
    # FYM-R5: the signal-gated consolidation arm (arbiter only; one extra candidate after the leaf picks)
    cons: dict[str, Any] = {"mode": consolidate if arbiter else "off", "fired": False, "arm": None}
    cons_arm = None
    input_layers: dict[str, Any] | None = None
    if cons_stage:
        t_sig = time.monotonic()
        if consolidate_rule == "layers":
            if _PROGRESS is not None:
                _PROGRESS.stage("consolidation signal", 1, calls=1)  # one `diagnose` (FYM-R6)
            sig, sig_cmds = backend.measure_layers(mesh_r)
            input_layers = sig
            rule_fired, tests = consolidation_fires(sig, LAYERS_RULES)
        else:
            if _PROGRESS is not None:
                _PROGRESS.stage("consolidation signal", 1, calls=2)  # `info --weld` + `visibility` (2+ components only)
            sig, sig_cmds = backend.measure_consolidation(mesh_r, props)
            rule_fired, tests = consolidation_fires(sig)
        fired = rule_fired or consolidate == "on"
        cons.update(rule=consolidate_rule, signals=sig, rules=tests, fired=fired, rule_fired=rule_fired,
                    verdict=("forced (--consolidate on)" if consolidate == "on" else
                             ("fired" if rule_fired else "not fired")),
                    seconds_signal=time.monotonic() - t_sig, commands=sig_cmds)
        arm = CONSOLIDATE_ARMS[want]
        if fired and not purpose_mod.family_allowed(pplan, family_of(arm)):
            cons["skipped"] = f"family {family_of(arm)} not allowed for purpose {'+'.join(pplan['names'])}"
        elif fired and all(c["arm"] != arm for c in chosen):
            cons_arm = arm
            cons["arm"] = arm
            chosen = chosen + [{"arm": arm, "rank": 0,
                                "why": ("FYM-R5 consolidation signal fired: " + ", ".join(
                                    r["rule"] for r in tests if r["holds"])) if rule_fired else
                                       "FYM-R6 consolidation arm forced (--consolidate on)"}]
    arms = [c["arm"] for c in chosen]
    comparator_extra = arbiter and COMPARATOR_ARM not in arms and want == "tris"
    run_list = [(c, "candidate") for c in chosen] + (
        [({"arm": COMPARATOR_ARM, "rank": 0, "why": "comparator: plain decimation (guard anchor)"}, "comparator")]
        if comparator_extra else [])

    global _PROGRESS_PLANNED
    _PROGRESS_PLANNED = len(run_list)  # FYM-R5m: run_list already holds the consolidation arm when it fired
    # additive arms (opt-in families + the FYM-R5 consolidation arm): never a leaf pick, never stop widening / second try
    opt_in_arms = set(OPT_IN_FAMILIES.values()) | ({cons_arm} if cons_arm else set())
    opt_in_elapsed = 0.0
    rows: list[dict[str, Any]] = []
    for c, role in run_list:
        is_opt_in = c["arm"] in opt_in_arms
        has_base = any(r["arm"] not in opt_in_arms for r in rows)
        t_c0 = time.monotonic()
        row = _run_candidate(
            c, role, len(rows), mesh_r=mesh_r, budget=budget, backend=backend,
            t_start=t_start + (0.0 if is_opt_in else opt_in_elapsed), time_cap_s=time_cap_s,
            allow_skip=is_opt_in or has_base, contain_errors=is_opt_in,
        )
        if is_opt_in:
            opt_in_elapsed += max(0.0, time.monotonic() - t_c0)
            if row["status"] not in ("ok", "declined"):
                err_1line = " ".join(str(row.get("error") or "").splitlines()).strip()[:180]
                warn = (f"route: warning: {c['arm']} arm failed (status={row['status']}, rc={row.get('run_rc')})"
                        + (f": {err_1line}" if err_1line else "") + "; continuing without it")
                print(warn, file=sys.stderr)
                notes.append(warn)
        rows.append(row)

    comp = next((r for r in rows if r["arm"] == COMPARATOR_ARM and r["metrics"]), None)
    comp_abs_reasons = guard_reasons(comp["metrics"], selfrow, budget, None) if comp else []
    comp_metrics = comparator_for(comp["metrics"], selfrow, budget) if comp else None
    comp_status = (
        "not_run" if comp is None else ("used" if comp_metrics is not None else "dropped_failed_abs_guards")
    )
    for r in rows:
        if r["metrics"]:
            r["guard_reasons"] = _guards(r, comp_metrics if r is not comp else None)
    # FYM-R6 safety net: the consolidated candidate must keep the input's closed inner parts (independent of the rule)
    cons_row = next((r for r in rows if cons_arm and r["arm"] == cons_arm), None)
    if cons_row is not None and cons_row.get("candidate_path") and hasattr(backend, "measure_layers"):
        t_net = time.monotonic()
        net_cmds: list[list[str]] = []
        if input_layers is None:
            input_layers, c_in = backend.measure_layers(mesh_r)
            net_cmds += c_in
        out_layers, c_out = backend.measure_layers(Path(cons_row["candidate_path"]))
        net_cmds += c_out
        lost = inner_parts_lost(input_layers, out_layers)
        cons["safety_net"] = {"input_inner_parts": input_layers.get("inner_parts"),
                              "output_inner_parts": out_layers.get("inner_parts"),
                              "input_signals": input_layers, "output_signals": out_layers,
                              "inner_parts_lost": lost, "reason": INNER_PARTS_LOST_REASON,
                              "seconds": round(time.monotonic() - t_net, 3), "commands": net_cmds}
        if lost:
            cons_row["inner_parts_lost"] = True
            cons_row["guard_reasons"].append(INNER_PARTS_LOST_REASON)

    widening: dict[str, Any] = {
        "triggered": False,
        "waves": 0,
        "tried_arms": [],
        "sources_used": [],
        "rescued": False,
        "reason": None,
        "cap": {"m": widen_m, "untried_left": 0},
    }
    second: dict[str, Any] = {"mode": second_try if (pick == "diverse" and arbiter and want == "tris") else "off",
                              "max_runs": SECOND_TRY_MAX, "triggered": False, "tries": [], "rescued": False}
    if arbiter:
        w = pick_winner(rows)
        # FYM-FS1b: an opt-in family's extra candidate is not a leaf pick: its passing must not stop the widening
        # (else `--families +structure` replaced a better widened winner by a worse structure row on a held-out cell)
        leaf_rows = [r for r in rows if r["role"] == "candidate" and r["arm"] not in opt_in_arms]
        all_leaf_failed = bool(leaf_rows) and all(bool(r["guard_reasons"]) for r in leaf_rows)
        t_base = t_start + opt_in_elapsed  # additive opt-in wall time must never starve widening or second_try
        if all_leaf_failed:
            tried = {r["arm"] for r in rows}
            queue = build_widening_queue(leaf, ancestors, tree, k=k, want=want, tried_arms=tried,
                                         pick="diverse" if diverse else "rank", skip_families=skip_fams | purpose_skip)
            if purpose_skip:
                queue = [q for q in queue if family_of(q[0]["arm"]) not in purpose_skip]
            widening["cap"] = {"m": widen_m, "untried_left": len(queue)}
            if queue and widen_m > 0:
                widening["triggered"] = True
                widening["reason"] = "all initial leaf candidates failed guards"
                if time_cap_s - (time.monotonic() - t_base) > 0:
                    wave = queue[:widen_m]  # ONE wave: after it the router stops (FYM-RT2 cap)
                    widening["waves"] += 1
                    widening["cap"] = {"m": widen_m, "untried_left": max(len(queue) - len(wave), 0)}
                    wave_passed = False
                    for c, role, src in wave:
                        row = _run_candidate(
                            c, role, len(rows), mesh_r=mesh_r, budget=budget, backend=backend,
                            t_start=t_base, time_cap_s=time_cap_s, allow_skip=True, widened_from=src,
                        )
                        if row["metrics"]:
                            row["guard_reasons"] = _guards(row, comp_metrics)
                        rows.append(row)
                        widening["tried_arms"].append(c["arm"])
                        if src not in widening["sources_used"]:
                            widening["sources_used"].append(src)
                        if not row["guard_reasons"]:
                            wave_passed = True
                        if row["status"] == "skipped_time_cap":
                            break
                    w = pick_winner(rows)
                    if wave_passed:
                        widening["rescued"] = True
        # FYM-RT5 second try: only after the ONE wave ran and still no baseline arm passes (diverse, tris; additive opt-in does not suppress it)
        base_passed = any(not r["guard_reasons"] for r in rows if r["arm"] not in opt_in_arms)
        if diverse and widening["waves"] and not base_passed and second_try != "off":
            second["triggered"] = True
            ranking = [c["arm"] for c in leaf_ranking_all(leaf)]
            ranking += [a for a in tree.get("fit", {}).get("global_ranking") or [] if a not in ranking]
            for st in second_try_queue(rows, second_try, ranking, skip_fams | purpose_skip):
                c = {"arm": st["arm"], "rank": (ranking.index(st["arm"]) + 1), "why": st["why"]}
                row = _run_candidate(c, "second_try", len(rows), mesh_r=mesh_r, budget=budget, backend=backend,
                                     t_start=t_base, time_cap_s=time_cap_s, allow_skip=True)
                if row["metrics"]:
                    row["guard_reasons"] = _guards(row, comp_metrics)
                rows.append(row)
                second["tries"].append({k: st[k] for k in ("family", "because", "guard", "margin", "from_arm", "arm")}
                                       | {"passed": not row["guard_reasons"]})
                if row["status"] == "skipped_time_cap":
                    break
            w = pick_winner(rows)
            second["rescued"] = w is not None
    else:  # static: the leaf's rank-1 candidate, no measurement decides; it still has to exist and pass the guards
        w = 0 if rows and not rows[0]["guard_reasons"] else None

    # FYM-R7 / FYM-K1: the inner-parts check of the would-be winner (lazy). The input's diagnose is the layers rule's
    # (or the R6 net's) when it ran; one diagnose per checked candidate, cached by candidate path. keep: a winner that
    # keeps < INNER_KEEP_ALL_SHARE of the inner-part volume is demoted (fallback order INNER_PARTS_FALLBACK); drop: a
    # winner that dropped them is labelled interior_dropped_by_design. On a generated shell (GENERATED_SHELL_RULES) the
    # input's nested parts are not counted (nothing to protect).
    # an explicit `--inner-parts drop` is the router before FYM-K1 (no check, no extra CLI call); a purpose that drops by
    # design is checked on the winner only, for the label (FYM-R7's low_poly behaviour)
    keep_on = not (ip_pol["policy"] == "drop" and ip_pol["source"] == "switch")
    by_design = ip_pol["policy"] == "drop"
    ip_cmds: list[list[str]] = []
    ip_cache: dict[str, dict[str, Any]] = {}
    t_ip = [0.0]
    gen_state: dict[str, Any] = {}

    def _effective_input() -> dict[str, Any] | None:
        nonlocal input_layers
        if input_layers is None:
            input_layers, c_in = backend.measure_layers(mesh_r)
            ip_cmds.extend(c_in)
        if not gen_state:
            fired_g, trace_g = consolidation_fires(input_layers, GENERATED_SHELL_RULES)
            gen_state.update({"fired": fired_g, "advisory": True, "rules": trace_g})
        # FYM-K1v: generated_shell is advisory only under the conservative default (`keep` still protects nested closed
        # parts; only `drop` removes them)
        return input_layers

    def _inner_lost(i: int) -> tuple[bool | None, dict[str, Any]]:
        t0 = time.monotonic()
        try:
            if not hasattr(backend, "measure_layers"):
                return None, {"note": "backend has no diagnose (measure_layers): cannot judge"}
            eff = _effective_input()
            n_in = eff.get("inner_parts")
            if not isinstance(n_in, int) or n_in < 1:
                share0 = inner_parts_kept_share(eff, None)
                return (None if share0 is None else False), {"input_inner_parts": n_in, "kept_share": share0}
            cp = str(rows[i].get("candidate_path") or "")
            if cp not in ip_cache:
                ip_cache[cp], c_out = backend.measure_layers(Path(cp))
                ip_cmds.extend(c_out)
            out_l = ip_cache[cp]
            share = inner_parts_kept_share(eff, out_l)
            return (share is None or share < INNER_KEEP_ALL_SHARE), {
                "input_inner_parts": n_in, "output_inner_parts": out_l.get("inner_parts"),
                "kept_share": None if share is None else round(share, 6), "seconds": out_l.get("seconds")}
        finally:
            t_ip[0] += time.monotonic() - t0

    sel_trace: dict[str, Any] = {"mode": "static_rank1"} if not arbiter else {}
    ip_rec: dict[str, Any] = {"checked": []}
    if arbiter:
        # Late admission only: never anchor comparative guards or suppress widening / second tries.
        if (exact_slivers and want == "tris" and list(pplan["names"]) == ["static_prop"]
                and comp is not None and _exact_slivers(comp, selfrow, budget)):
            comp["waived_sliver_reasons"] = comp["guard_reasons"]
            comp["guard_reasons"] = []
        cons_wt = bool(cons["fired"]) and not cons.get("skipped")
        in_be = input_boundary_edges(props, selfrow)
        wt_active, skipped_open = wt_preference_state(wt_preference, cons_active=cons_wt, input_boundary_edges=in_be)
        w, sel_trace, wt_rec, ip_rec = select_with_preferences(
            rows, select_fn=lambda rs: purpose_mod.select(rs, pplan, budget, m2=m2), wt_mode=wt_preference,
            wt_active=wt_active, keep_inner=keep_on, inner_lost_fn=_inner_lost, by_design=by_design,
            skipped_open_input=skipped_open, input_be=in_be, fallback=True)
        if wt_rec is not None and wt_preference == "banded":
            cons["watertight_preference"] = wt_rec
        if wt_preference != "banded":
            wt_top = wt_rec
        if w is None:
            sel_trace = {}
    elif keep_on and w is not None:
        # static pick: no other candidate to fall back to: the winner stays, labelled (FYM-K1: never exit 3 only
        # because of inner parts)
        lost, info = _inner_lost(w)
        ip_rec["checked"].append({"row": w, "arm": rows[w].get("arm"), "inner_parts_lost": lost, **info})
        if lost:
            rows[w]["inner_parts_lost"] = True
            if by_design:
                rows[w]["interior_dropped_by_design"] = True
                ip_rec["checked"][-1]["interior_dropped_by_design"] = True
            elif (info.get("kept_share") or 0.0) > 0.0:
                rows[w]["inner_parts_partially_kept"] = info["kept_share"]
                ip_rec["outcome"] = "partially_kept"
            else:
                ip_rec["outcome"] = "lost"
                print(INNER_PARTS_WARNING, file=sys.stderr)
    ip_outcome = _inner_outcome(ip_rec, w, rows, by_design) if keep_on else (None if w is None else "not_checked")
    doc: dict[str, Any] = {
        "schema": ROUTE_SCHEMA,
        "input": str(mesh_r), "budget": budget, "want": want, "k": k, "arbiter": arbiter,
        "tree": tree_path, "tree_id": tree.get("tree_version"),
        "properties": props,
        "input_self_score": {c: selfrow.get(c) for c in SCORE_COLS},
        "path": path,
        "leaf": {"id": leaf.get("id"), "candidates_ranked": [c["arm"] for c in cands]},
        "pick": {"mode": "diverse" if diverse else "rank", "requested": pick,
                 "rule": ("leaf: round-robin over families in leaf-rank order (best of each family first); widening: best "
                          "untried arm of each family not yet tried, then by global rank" if diverse else
                          "leaf: top-k by leaf rank; widening: next by global rank"),
                 "prefilter_fired": fired, "families_skipped": sorted(skip_fams)},
        "families_tried": sorted({r["family"] for r in rows if r.get("family") and r["status"] != "skipped_time_cap"}),
        **({"families_extra": list(families_extra)} if families_extra else {}),
        "candidates": rows,
        "comparator": COMPARATOR_ARM if comp_metrics is not None else None,
        "comparator_status": comp_status,
        "comparator_guard_reasons": comp_abs_reasons,
        "widening": widening,
        "second_try": second,
        "consolidate": cons,
        **({"watertight_preference": wt_top} if wt_preference != "banded" else {}),
        "inner_parts": {
            "policy": ip_pol["policy"], "source": ip_pol["source"], "why": ip_pol["why"],
            **({"purposes": ip_pol["purposes"]} if "purposes" in ip_pol else {}),
            "keep_all_share": INNER_KEEP_ALL_SHARE,
            "input_inner_parts": (input_layers or {}).get("inner_parts"),
            "input_inner_part_components": (input_layers or {}).get("inner_part_components"),
            "input_inner_part_volume": (input_layers or {}).get("inner_part_volume"),
            "generated_shell": ({"fired": gen_state["fired"], "advisory": True, "rules": gen_state["rules"],
                                 "note": "advisory only: nested closed parts are still protected under keep; pass "
                                         "--inner-parts drop to remove them"
                                 if gen_state["fired"] else None} if gen_state else None),
            "outcome": ip_outcome,
            **({"interior_dropped_by_design": True} if ip_outcome == "dropped_by_design" else {}),
            **({"fallback": ip_rec["fallback"]} if "fallback" in ip_rec else {}),
            "checked": ip_rec["checked"], "seconds": round(t_ip[0], 3), "commands": ip_cmds},
        "winner": None,
        # FYM-RT3 (GLM-R8 F5): true when the routed mesh is the plain-decimation comparator itself (no tree pick won)
        "winner_is_comparator": False,
        "notes": notes,
        "commands": {"properties": prop_cmds},
        "purpose": {
            "names": list(pplan["names"]), "rule_files": list(pplan["rule_files"]), "screen_px": pplan["screen_px"],
            "families_allowed": pplan["families_allowed"], "families_skipped": sorted(purpose_skip),
            "guard_changes": dict(pplan["guard_changes"]), "sil_contour_tol_frame_px": ctol,
            "select_from": pplan["select_from"], "m2": "on" if m2 else "off", "select": sel_trace,
        },
    }
    if w is not None:
        rw = rows[w]
        cand_p = Path(rw["candidate_path"])
        dest = out_r / ("routed" + cand_p.suffix)
        _atomic_copy(cand_p, dest)
        _warn_dropped_attributes(mesh_r, dest)
        winner_doc: dict[str, Any] = {
            "arm": rw["arm"], "rank": rw["rank"], "role": rw["role"], "mesh": str(dest),
            "mean_vis": rw["metrics"].get("mean_vis"), "haus_vis": rw["metrics"].get("haus_vis"),
            "tris_out": rw["metrics"].get("tris_out"),
            "inner_parts": ip_outcome,
        }
        if want == "quads":
            q_obj, q_meta = _read_quad_meta(cand_p)
            if q_obj is not None:
                q_dest = out_r / "routed_quads.obj"
                _atomic_copy(q_obj, q_dest)
                winner_doc["quad_mesh"] = str(q_dest)
            if q_meta is not None:
                winner_doc["quad_report"] = q_meta
        doc["winner"] = winner_doc
        doc["winner_is_comparator"] = rw["arm"] == COMPARATOR_ARM
        doc["status"] = "ok"
    else:
        doc["status"] = "no_candidate_passed"
        bf = best_failing(rows)
        if bf is not None:
            rb = rows[bf]
            cand_p = Path(rb["candidate_path"])
            dest = out_r / ("routed_best_failing" + cand_p.suffix)
            _atomic_copy(cand_p, dest)
            _warn_dropped_attributes(mesh_r, dest)
            doc["best_failing"] = {
                "arm": rb["arm"], "rank": rb["rank"], "role": rb["role"], "mesh": str(dest),
                "mean_vis": rb["metrics"].get("mean_vis"), "tris_out": rb["metrics"].get("tris_out"),
                "guard_reasons": list(rb["guard_reasons"]),
            }
    # FYM-KL2: the --source hint (recorded only when given: auto keeps route.json byte-identical) and the advice
    looks_gen = bool(gen_state.get("fired")) or bool(cons.get("rule_fired"))
    if not looks_gen and input_layers is not None:
        looks_gen = bool(consolidation_fires(input_layers, GENERATED_SHELL_RULES)[0])
    if source != DEFAULT_SOURCE:
        doc["source"] = {"hint": source, "consolidate": consolidate, "consolidate_origin": cons_origin,
                         "inner_parts": ip_pol["policy"], "inner_parts_origin": ip_pol["source"],
                         "generated_signal": looks_gen if input_layers is not None else None}
    elif input_layers is not None and consolidation_fires(input_layers, LAYERS_RULES)[0]:
        print(f"route: {SOURCE_ADVICE}", file=sys.stderr)
    doc["seconds_total"] = time.monotonic() - t_start
    _atomic_write_text(out_r / "route.json", json.dumps(doc, indent=2, sort_keys=True, default=str) + "\n")
    return doc


def list_pool_text(tree_path: Path = DEFAULT_TREE) -> str:
    """The family table (module -> family) and every pool arm of the tree with its family and where it came from."""
    tree = json.loads(Path(tree_path).read_text(encoding="utf-8"))
    pool = list(tree.get("fit", {}).get("pool") or [])
    lines = ["# family table (route.FAMILY_BY_MODULE: first step of the recipe file whose module is listed)"]
    lines += [f"{m:24s} -> {f:10s} {t}" for m, f, t in FAMILY_BY_MODULE]
    lines += [f"{c:24s} -> {f:10s} {t}" for c, (f, t) in FAMILY_BY_COMMAND.items()]
    shown = Path(tree_path).resolve()
    shown_s = str(shown.relative_to(REPO)) if shown.is_relative_to(REPO) else str(tree_path)
    lines.append(f"# pool of {shown_s} ({len(pool)} arms): family | arm | derived from")
    for a in pool:
        lines.append(f"{family_of(a):10s} {a:55s} {family_source(a)}")
    lines.append("# pre-filter rules (--pick diverse): family skipped when the rule holds")
    ev = {r.get("family"): r for r in tree.get("fit", {}).get("prefilter") or []}
    for r in PREFILTER_RULES:
        e = ev.get(r["family"], {})
        lines.append(f"{r['family']:10s} {r['prop']} {r['op']} {r['value']}: {r['text']}"
                     + (f" [evidence: {e.get('evidence_text')}]" if e else ""))
    return "\n".join(lines)


# LEAD DECISION 2026-12-14 (FYM-FSL): the function-search family is OPT-IN (`--families +structure`), not in the default
# pool: FS1bv, 16 held-out routes with vs without the arm: 0 W / 16 T / 0 L, winners byte-identical, +60..+230 s per route.
# `--families -structure` stays accepted (a no-op on the empty default). route() itself keeps families_extra=().
DEFAULT_FAMILIES: tuple[str, ...] = ()


def parse_families(s: str, base: Sequence[str] = ()) -> list[str]:
    """'+structure' / '+structure,+x' adds, '-structure' removes, starting from `base` (order kept, no duplicates)."""
    out: list[str] = list(dict.fromkeys(base))
    for tok in (t.strip() for t in s.split(",")):
        if not tok:
            continue
        if tok[:1] not in "+-" or len(tok) < 2:
            raise Refused(f"--families: write +<family> or -<family> (got {tok!r})")
        if tok[0] == "+" and tok[1:] not in out:
            out.append(tok[1:])
        elif tok[0] == "-":
            if tok[1:] not in OPT_IN_FAMILIES:
                raise Refused(f"--families: unknown family {tok[1:]!r} (known: {', '.join(sorted(OPT_IN_FAMILIES))})")
            out = [f for f in out if f != tok[1:]]
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True, type=Path)
    ap.add_argument("--budget", required=True, type=int)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--tree", type=Path, default=DEFAULT_TREE)
    ap.add_argument("--no-arbiter", action="store_true", help="static pick: the leaf's rank-1 candidate, nothing else is run")
    ap.add_argument("--want", choices=("tris", "quads"), default=None,
                    help="output kind (default: the purpose's rule file; tris for static_prop and low_poly)")
    ap.add_argument("--time-cap-s", type=float, default=600.0)
    ap.add_argument("--widen-m", type=int, default=DEFAULT_WIDEN_M,
                    help="size of the ONE widening wave when all k fail the guards (untried families first under default "
                         "--pick diverse; next m by global rank under --pick rank)")
    ap.add_argument("--pick", choices=PICK_MODES, default=DEFAULT_PICK,
                    help="diverse: k leaf candidates round-robin over recipe families + family-diverse widening (FYM-RT4); "
                         "rank: the old top-k by leaf rank + widening by global rank")
    ap.add_argument("--second-try", choices=SECOND_TRY_MODES, default=DEFAULT_SECOND_TRY,
                    help="FYM-RT5: after the widening wave, if nothing passed, run at most 2 next-ranked arms of "
                         "eligible tried families (near_miss: one guard failed within 20 %% of its limit; closest: a "
                         "usable on-budget failing mesh); off = RT4 behaviour")
    ap.add_argument("--purpose", action="append", default=None, metavar="NAME",
                    help="FYM-RT6: target use, repeatable; a rule file recipes/tree/purpose/<NAME>.json (available: "
                         + ", ".join(purpose_mod.available()) + "). Default static_prop = the router before RT6")
    ap.add_argument("--screen-px", type=int, default=purpose_mod.DEFAULT_SCREEN_PX,
                    help="object size on screen in px (default %(default)s): low_poly takes the contour guard and "
                         "ranking at this size (a deviation below 1 px is free) and runs M2 at this resolution")
    ap.add_argument("--exact-slivers", action="store_true",
                    help="Allow plain decimation with long triangles if surface scores match the input "
                         "to round-off (static_prop triangle arbiter only).")
    ap.add_argument("--m2", choices=("on", "off"), default="on",
                    help="low_poly: compute M2 (silhouette-free triangle share, python, ~60 s per 1,280 tris) for rows "
                         "still tied after the cheap keys (default on)")
    ap.add_argument("--list-pool", action="store_true", help="print the pool arms with their family and exit")
    ap.add_argument("--families", default="",
                    help="extra arm families on top of the leaf picks: default "
                         "none (opt-in: '+structure' adds the function search arm, +60..+230 s per route); "
                         "'-structure' is accepted and does nothing by default")
    ap.add_argument("--structure-timeout-s", type=float, default=DEFAULT_STRUCTURE_TIMEOUT_S,
                    help="per-route timeout in seconds for the additive structure arm (default %(default)s)")
    ap.add_argument("--consolidate", choices=CONSOLIDATE_MODES, default=None,
                    help="FYM-R5 / FYM-R6 / FYM-R7v: auto = add the generated-mesh consolidation arm (family "
                         "consolidate) when --consolidate-rule fires on the input (watertight preference governed by "
                         "--wt-preference); off = no consolidation arm (default off); on = add the arm on "
                         "every input (forced; FYM-R6: the inner-parts safety net still applies); unset = the --source hint "
                         "(generated: on, authored: off), else off")
    ap.add_argument("--consolidate-rule", choices=CONSOLIDATE_RULE_NAMES, default=DEFAULT_CONSOLIDATE_RULE,
                    help="FYM-R6: the rule behind --consolidate auto: layers = `fymesher diagnose` route_signals "
                         "(inner_parts == 0 and (double_shell_area_share >= 0.5 or cavities >= 3), FYM-DG2; one "
                         "diagnose call per route); r5 = FYM-R5's rules (info --weld + visibility) "
                         "(default %(default)s)")
    ap.add_argument("--wt-preference", choices=WT_PREFERENCE_MODES, default=DEFAULT_WT_PREFERENCE,
                    help="FYM-R7 / FYM-R7v: absolute = a watertight passing candidate always beats an open one "
                         "whenever the input has no open boundary (boundary_edges == 0) or consolidation fired/was "
                         "forced, and skips open non-generated inputs so deliberate openings stay open (default "
                         "%(default)s); banded = only when consolidation fired and within +1 dB (pre-R7v); wide = on "
                         "every route within +3 dB. On a closed manifold input 'watertight lost' already rejects open "
                         "candidates")
    ap.add_argument("--inner-parts", choices=INNER_PARTS_MODES, default=None,
                    help="FYM-K1: keep = a candidate that keeps less than %s of the input's deliberate inner-part "
                         "volume (`fymesher diagnose`: closed parts nested in another, e.g. a bulb, a liquid, screws) "
                         "cannot win while another can; when none keeps them all, the one keeping the largest share "
                         "wins (inner_parts_partially_kept), else the best one with a warning (inner_parts_lost); "
                         "drop = the aggressive result: no protection, no check (the router before FYM-K1; a purpose "
                         "that drops by design checks the winner and labels it interior_dropped_by_design). "
                         "Default: the --purpose rule file's inner_parts policy (static_prop keep, low_poly drop), "
                         "else keep. Generated-shell layers evidence is recorded as advisory in route.json"
                         % INNER_KEEP_ALL_SHARE)
    ap.add_argument("--source", choices=SOURCE_MODES, default=DEFAULT_SOURCE,
                    help="FYM-KL2: where the mesh came from. generated = handle it aggressively: inner parts drop and "
                         "the consolidation arm forced (weld, outer skin, closed); authored = the conservative line "
                         "(inner parts keep, no consolidation arm) even when diagnose's generated signal fires; auto "
                         "(default) = unchanged, prints '%s' when that signal fires. An explicit --inner-parts / "
                         "--consolidate wins over the hint; the hint wins over --purpose" % SOURCE_ADVICE)
    ap.add_argument("--keep-inner-parts", choices=KEEP_INNER_PARTS_MODES, default=None,
                    help="FYM-R7 alias of --inner-parts: on = keep, off = drop")
    ap.add_argument("--fymesher", default=os.environ.get("FYMESHER_BIN", ""), help="CLI binary (default $FYMESHER_BIN)")
    ap.add_argument("--progress", default=None, metavar="stderr|fd:N|PATH",
                    help="FYM-P1: progress events (JSON lines, docs/API.md, FYM-P1 additions): one stage per arm, the CLI calls' "
                         "events forwarded as the stage fraction")
    if argv is None:
        argv = sys.argv[1:]
    if "--list-pool" in argv:
        print(list_pool_text(Path(next((argv[i + 1] for i, x in enumerate(argv[:-1]) if x == "--tree"), DEFAULT_TREE))))
        return EXIT_OK
    norm_argv: list[str] = []
    i = 0
    argv_list = list(argv)
    while i < len(argv_list):
        if (argv_list[i] == "--families" and i + 1 < len(argv_list)
                and argv_list[i + 1][:1] in "+-"
                and not argv_list[i + 1].startswith("--")
                and argv_list[i + 1] != "-h"):
            norm_argv.append(f"--families={argv_list[i + 1]}")
            i += 2
        else:
            norm_argv.append(argv_list[i])
            i += 1
    a = ap.parse_args(norm_argv)
    global _PROGRESS
    pmod = _progress_mod()
    fw = pmod.Forwarder("route.py", a.progress)
    _PROGRESS = fw if fw.enabled else None
    try:
        with fw, pmod.CancelScope():
            rc = _main_parsed(a)
            fw.finish(rc, None if rc in (EXIT_OK, EXIT_NONE) else f"exit {rc}")
    except KeyboardInterrupt:
        print("route: cancelled", file=sys.stderr)
        rc = pmod.EXIT_CANCELLED
    finally:
        _PROGRESS = None
    return rc


def _main_parsed(a: argparse.Namespace) -> int:
    if not a.fymesher or not Path(a.fymesher).is_file():
        print("route: set --fymesher or $FYMESHER_BIN to the fymesher CLI binary", file=sys.stderr)
        return EXIT_REFUSED
    try:
        pplan = purpose_mod.plan(a.purpose, a.screen_px)
        want = a.want or pplan["want"]
        tree = json.loads(a.tree.read_text(encoding="utf-8"))
        out_r = Path(a.out).expanduser()
        if out_r.resolve() == Path(a.inp).resolve():
            raise Refused(f"output path is the input file: {a.out}")
        backend_dir = out_r.resolve() / "work"
        # bench helpers refuse output dirs inside a git work tree (_safety.check_output_dir); that is the intended rule
        from _safety import check_output_dir, UnsafeDest
        try:
            check_output_dir(out_r, "--out")
        except UnsafeDest as e:
            raise Refused(str(e))
        if not (isinstance(a.structure_timeout_s, (int, float)) and math.isfinite(a.structure_timeout_s)
                and a.structure_timeout_s > 0):
            raise Refused(f"--structure-timeout-s must be > 0 (got {a.structure_timeout_s})")
        # --out is created by route() only after every argument check passed (FYM-RT3 / GLM-R8 F6)
        be = CliBackend(a.fymesher, backend_dir, structure_timeout_s=a.structure_timeout_s)
        doc = route(a.inp, a.budget, out_r, backend=be, tree=tree, k=a.k, arbiter=not a.no_arbiter, want=want,
                    time_cap_s=a.time_cap_s, tree_path=str(a.tree), widen_m=a.widen_m, pick=a.pick,
                    second_try=a.second_try, purpose_plan=pplan, m2=a.m2 == "on",
                    families_extra=parse_families(a.families, DEFAULT_FAMILIES), consolidate=a.consolidate,
                    consolidate_rule=a.consolidate_rule, wt_preference=a.wt_preference,
                    keep_inner_parts=a.keep_inner_parts, inner_parts=a.inner_parts, source=a.source,
                    exact_slivers=a.exact_slivers)
    except Refused as e:
        print(f"route: {e}", file=sys.stderr)
        return EXIT_REFUSED
    except (OSError, ValueError, KeyError, RuntimeError) as e:
        print(f"route: {e}", file=sys.stderr)
        return EXIT_REFUSED
    w = doc["winner"]
    print(json.dumps({"status": doc["status"], "winner": w and w["arm"], "mesh": w and w["mesh"],
                      "widened": doc["widening"]["triggered"], "seconds": round(doc["seconds_total"], 2),
                      **({"best_failing": doc["best_failing"]["arm"], "best_failing_mesh": doc["best_failing"]["mesh"],
                          "guard_reasons": doc["best_failing"]["guard_reasons"]} if doc.get("best_failing") else {})}))
    return EXIT_OK if doc["status"] == "ok" else EXIT_NONE


if __name__ == "__main__":
    sys.exit(main())
