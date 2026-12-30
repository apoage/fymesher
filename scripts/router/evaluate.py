#!/usr/bin/env python3
"""FYM-RT1 / FYM-RT1v evaluation: live cells rebuild + leave-one-MODEL-out & in-sample evaluation over 10 models x 3 budgets.

    evaluate.py build-cells --csv <scores.csv> --out scripts/router/data/cells_v1.json
    evaluate.py build-cells-live --csv <scores.csv> --out scripts/router/data/cells_v1.json --work DIR [--jobs 2]
    evaluate.py run --cells scripts/router/data/cells_v1.json --out DIR [--models ...] [--budget-idx 0,1,2] [--live-pool FILE]
    evaluate.py rescore-baseline --cells scripts/router/data/cells_v1.json --meshes DIR --out NEW.json --report R.json --work DIR
    evaluate.py replay-pick --work DIR [--cells-v2 out/router_v3/cells_v2_34arms.json] [--k 3,5] [--json OUT]   # FYM-RT4

Arms evaluated per cell (in BOTH held-out leave-one-model-out and in-sample modes):
  (a) a_decimate          builtin:decimate
  (b) b_best_single       best single recipe overall (chosen WITHOUT M in held-out mode: tree.fit.global_ranking[0])
  (c) c_routed_static     route.route(arbiter=False): the leaf's rank-1 arm, guarded exactly as `route.py --no-arbiter`
                          (the comparator is not run there, so only the input-anchored guards apply; FYM-RT3 / GLM-R8 F1)
  (d3) d_routed_arbiter_k3 route.route() with k=3 (real router code path, incl. widening fallback)
  (d5) d_routed_arbiter_k5 route.route() with k=5 (real router code path, incl. widening fallback)
  (e) e_oracle            best guard-passing arm of the whole 29-arm live pool
  (f) f_blender_stored    stored Blender 5.3.0 numbers (best usable bl_* row; unchanged from BEAT_BLENDER.md)
Win / tie / loss: mean_vis with a 3 % tie band; an arm that is unusable or fails a guard is a loss.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fit_tree  # noqa: E402
import route  # noqa: E402

CACHE = Path.home() / ".cache" / "fymesher-bench"
# public models of docs/BEAT_BLENDER.md section 2 (paths under the read-only bench cache)
MODELS = {
    "ph-portable-generator": "raw/ph-portable-generator/portable_generator_1k.gltf",
    "crane-sdcc-building": "raw/crane-sdcc-building/building.obj",
    "ph-rusted-wheel-rim-01": "raw/ph-rusted-wheel-rim-01/rusted_wheel_rim_01_1k.gltf",
    "ph-dead-tree-trunk": "raw/ph-dead-tree-trunk/dead_tree_trunk_1k.gltf",
    "si-helen-keller-bust": "raw/si-helen-keller-bust/HK_NPG_75_16-150k-4096.glb",
    "crane-blub": "raw/crane-blub/blub_triangulated.obj",
    "arena-trellis-sweatshirt": "raw/arena-trellis-sweatshirt/a_sweatshirt.glb",
    "ph-anthurium-botany-01": "raw/ph-anthurium-botany-01/anthurium_botany_01_1k.gltf",
    "khr-flight-helmet": "raw/khr-flight-helmet/FlightHelmet.gltf",
    "t10k-1483721-gopro-longboard-clamp": "converted/t10k-1483721-gopro-longboard-clamp.obj",
}
# FYM-RT2 set v2: 10 more public models (CC0 / CC-BY per scripts/bench/models.json), none of the 10 above. The 25
# recipes/game recipes were written looking at set v1; the tree is fitted on v1 ONLY and routes v2 (out-of-family).
MODELS_V2 = {
    "ph-camera-01": "raw/ph-camera-01/Camera_01_1k.gltf",
    "ph-cashregister-01": "raw/ph-cashregister-01/CashRegister_01_1k.gltf",
    "ph-drill-press-01": "raw/ph-drill-press-01/drill_press_01_1k.gltf",
    "ph-wine-barrel-01": "raw/ph-wine-barrel-01/wine_barrel_01_1k.gltf",
    "ph-modular-metal-gutter": "raw/ph-modular-metal-gutter/modular_metal_gutter_1k.gltf",
    "ph-metal-office-desk": "raw/ph-metal-office-desk/metal_office_desk_1k.gltf",
    "khr-sunglasses": "raw/khr-sunglasses/SunglassesKhronos.glb",
    "khr-chair-damask": "raw/khr-chair-damask/ChairDamaskPurplegold.glb",
    "khr-toy-car": "raw/khr-toy-car/ToyCar.glb",
    "crane-snakeboard": "raw/crane-snakeboard/snakeboard_triangulated.obj",
}
ALL_MODELS = {**MODELS, **MODELS_V2}
BUDGET_FRACS = (0.25, 0.05, 0.01)
MIN_BUDGET = 300  # docs/BEAT_BLENDER.md: ~25 %, 5 %, 1 % of the input tris, at least 300


def budgets_for(tris: int) -> list[int]:
    """The three budgets of a model as in docs/BEAT_BLENDER.md (descending, distinct, below the input)."""
    out: list[int] = []
    for f in BUDGET_FRACS:
        b = max(MIN_BUDGET, round(tris * f))
        if b < tris and b not in out:
            out.append(b)
    return out


TIE = 0.03
ARM_KEYS = (
    "a_decimate",
    "b_best_single",
    "c_routed_static",
    "d_routed_arbiter_k3",
    "d_routed_arbiter_k5",
    "e_oracle",
    "f_blender_stored",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(l for l in f if not l.startswith("#")))


def _typed(row: Mapping[str, str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in route.SCORE_COLS:
        v = row.get(k, "")
        if k == "status":
            out[k] = v
        elif k in ("manifold", "watertight"):
            out[k] = True if v == "true" else False if v == "false" else None
        elif v == "":
            out[k] = None
        else:
            f = float(v)
            out[k] = int(f) if k in ("tris_out", "pinch_vertices", "components_out", "boundary_edges") else f
    return out


def pool_arms_from_repo() -> list[str]:
    """The tris-output pool arms: POOL_BUILTIN (5 builtins/voxel) + all recipes/game/*.json (29 game recipes = 34 arms)."""
    game = sorted(
        f"recipe:recipes/game/{p.name}"
        for p in (route.REPO / "recipes" / "game").glob("*.json")
        if p.name != "routing_v0.json"
    )
    return sorted(list(fit_tree.POOL_BUILTIN) + game)


def build_cells(csv_path: Path, backend: route.CliBackend) -> dict[str, Any]:
    """Legacy builder: stored benchmark rows + freshly measured input properties."""
    rows = read_csv(csv_path)
    by_cell: dict[tuple[str, int], dict[str, Any]] = {}
    for r in rows:
        key = (r["item"], int(r["budget"]))
        c = by_cell.setdefault(key, {"model": r["item"], "budget": int(r["budget"]), "arms": {}})
        c["arms"][r["arm"]] = _typed(r)
    per_model: dict[str, tuple[Any, Any]] = {}
    for m in sorted({k[0] for k in by_cell}):
        mesh = CACHE / ALL_MODELS[m]
        props, selfrow, _ = backend.measure(mesh, 1)
        per_model[m] = (props, selfrow)
    cells = []
    for (m, b), c in sorted(by_cell.items()):
        props0, selfrow = per_model[m]
        props = dict(props0)
        props["budget"] = b
        props["budget_ratio"] = b / props["tris"]
        props["tris_per_component"] = b / max(props["components"], 1)
        c["props"], c["input_metrics"] = props, selfrow
        cells.append(c)
    return {
        "schema": fit_tree.CELLS_SCHEMA,
        "provenance": "stored rows of docs/BEAT_BLENDER.md (scores.csv, samples 200000 seed 1, Blender 5.3.0 + fymesher "
                      "at lane FYM-B1) + input properties measured by scripts/router/route.py measure(); public models only",
        "cells": cells,
    }


def _run_one_cell_live_worker(args: tuple[str, list[int], str, str, list[str]]) -> dict[str, Any]:
    """Worker process: measure model once, then run & score every pool arm across its budgets."""
    model, budgets, fymesher_bin, work_root, pool = args
    try:
        os.nice(10)
    except OSError:
        pass
    mesh = CACHE / ALL_MODELS[model]
    model_work = Path(work_root) / model
    be = route.CliBackend(fymesher_bin, model_work, samples=200_000, seed=1, timeout_s=900)
    t_m = time.monotonic()
    props0, selfrow, _ = be.measure(mesh, budgets[0] if budgets else 1)
    measure_s = time.monotonic() - t_m
    if not budgets:
        budgets = budgets_for(int(props0["tris"]))
    per_budget: dict[int, dict[str, Any]] = {}
    for b in budgets:
        t0 = time.monotonic()
        arms_metrics: dict[str, dict[str, Any]] = {}
        arms_detail: dict[str, dict[str, Any]] = {}
        for a in pool:
            safe = a.replace(":", "_").replace("/", "_").replace(".", "_").replace("+", "_")
            name = f"b{b}_{safe}"
            res = be.run(a, mesh, b, name)
            run_s = res.get("wall_s")
            if res.get("rc") in (0, 4) and res.get("candidate"):  # FYM-BH1: 4 = written over budget
                m, score_s, cmd = be.score(mesh, Path(res["candidate"]), name)
                arms_metrics[a] = m
                arms_detail[a] = {
                    "rc": res.get("rc"),
                    "status": m.get("status") or res.get("status"),
                    "candidate": res["candidate"],
                    "wall_s": run_s,
                    "score_s": score_s,
                    "seconds": (run_s or 0.0) + score_s,
                    "command": res.get("command"),
                    "score_command": cmd,
                    "metrics": m,
                }
            else:
                st = res.get("status") or "run_failed"
                m = {k: None for k in route.SCORE_COLS}
                m["status"] = st
                arms_metrics[a] = m
                arms_detail[a] = {
                    "rc": res.get("rc"),
                    "status": st,
                    "candidate": None,
                    "wall_s": run_s,
                    "score_s": 0.0,
                    "seconds": run_s or 0.0,
                    "command": res.get("command"),
                    "score_command": None,
                    "metrics": m,
                }
        per_budget[b] = {
            "arms": arms_metrics,
            "detail": arms_detail,
            "cell_wall_s": time.monotonic() - t0,
        }
        print(f"[live] {model} @ {b}: {len(pool)} arms in {per_budget[b]['cell_wall_s']:.1f}s", flush=True)
    return {
        "model": model,
        "budgets": list(budgets),
        "props0": props0,
        "selfrow": selfrow,
        "measure_s": measure_s,
        "per_budget": per_budget,
    }


def build_cells_live(
    csv_path: Path | None, fymesher_bin: str, work_root: Path, *, jobs: int = 2, cli_sha: str = "",
    model_set: str = "v1", only_models: Sequence[str] = (),
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Rebuild cells LIVE with the current CLI (29 pool arms x 3 budgets per model).
    v1: budgets and stored Blender bl_* rows come from `csv_path` (kept verbatim). v2 (FYM-RT2): budgets derived
    from the measured tris (budgets_for), no Blender rows (the validation lane adds them)."""
    bl_by_cell: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}
    budgets_by_model: dict[str, set[int]] = {}
    if model_set == "v1":
        if csv_path is None:
            raise ValueError("set v1 needs --csv (stored budgets and Blender rows)")
        for r in read_csv(csv_path):
            m, b = r["item"], int(r["budget"])
            budgets_by_model.setdefault(m, set()).add(b)
            if r["arm"].startswith("bl_"):
                bl_by_cell.setdefault((m, b), {})[r["arm"]] = _typed(r)
    elif model_set == "v2":
        budgets_by_model = {m: set() for m in MODELS_V2}
    else:
        raise ValueError(f"unknown model set {model_set!r} (v1 | v2)")
    if only_models:
        unknown = [m for m in only_models if m not in budgets_by_model]
        if unknown:
            raise ValueError(f"models not in set {model_set}: {unknown}")
        budgets_by_model = {m: budgets_by_model[m] for m in only_models}

    pool = pool_arms_from_repo()
    jobs = max(1, min(int(jobs), 2))  # brief cap: at most 2 in parallel
    tasks = [
        (m, sorted(budgets_by_model[m], reverse=True), fymesher_bin, str(work_root), pool)
        for m in sorted(budgets_by_model)
    ]
    model_results: dict[str, dict[str, Any]] = {}
    if jobs == 1:
        for t in tasks:
            r = _run_one_cell_live_worker(t)
            model_results[r["model"]] = r
    else:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            futs = {ex.submit(_run_one_cell_live_worker, t): t[0] for t in tasks}
            for fut in as_completed(futs):
                r = fut.result()
                model_results[r["model"]] = r

    cells: list[dict[str, Any]] = []
    live_pool_cells: dict[str, dict[str, Any]] = {}
    for m in sorted(budgets_by_model):
        mr = model_results[m]
        props0 = mr["props0"]
        selfrow = mr["selfrow"]
        for b in sorted(mr["budgets"]):
            pb = mr["per_budget"][b]
            arms = dict(bl_by_cell.get((m, b), {}))
            arms.update(pb["arms"])
            props = dict(props0)
            props["budget"] = b
            props["budget_ratio"] = b / props["tris"]
            props["tris_per_component"] = b / max(props["components"], 1)
            cells.append({
                "model": m,
                "budget": b,
                "props": props,
                "input_metrics": selfrow,
                "arms": arms,
            })
            live_pool_cells[f"{m}@{b}"] = {
                "model": m,
                "budget": b,
                "props": props,
                "input_metrics": selfrow,
                "measure_s": mr["measure_s"],
                "arms": pb["detail"],
            }

    sha_note = f" git {cli_sha}" if cli_sha else ""
    cells_doc = {
        "schema": fit_tree.CELLS_SCHEMA,
        "provenance": (
            f"29 fymesher pool arms + input properties rebuilt LIVE by the FYM-RT2 CLI ({sha_note.strip() or 'release'}, "
            "samples 200000 seed 1, input self-score samples 50000 seed 1); "
            + ("stored Blender 5.3.0 bl_* rows kept verbatim from docs/BEAT_BLENDER.md (out/beat_blender_v01/scores.csv); "
               if model_set == "v1" else "set v2: NO Blender rows yet (validation lane); ")
            + "public models only"
        ),
        "cells": cells,
    }
    live_doc = {
        "schema": "fymesher.router_live_pool/1",
        "model_set": model_set,
        "cli_sha": cli_sha,
        "pool": pool,
        "cells": live_pool_cells,
    }
    return cells_doc, live_doc


# ---------------------------------------------------------------- backends (live cache & replay)
class CachedBackend:
    """Wraps a CliBackend: each (arm, mesh, budget) is run and scored once; repeated asks return the same result."""

    def __init__(self, inner: route.CliBackend):
        self.inner, self.runs, self.scores, self.measures, self.n = inner, {}, {}, {}, 0

    def measure(self, mesh, budget):
        k = str(mesh)
        if k not in self.measures:
            t0 = time.monotonic()
            props0, selfrow, cmds = self.inner.measure(mesh, budget)
            self.measures[k] = (props0, selfrow, cmds, time.monotonic() - t0)
        props0, selfrow, cmds, _ = self.measures[k]
        props = dict(props0)
        props["budget"] = int(budget)
        props["budget_ratio"] = budget / props["tris"] if props.get("tris") else None
        props["tris_per_component"] = budget / max(props["components"], 1)
        return props, dict(selfrow), list(cmds)

    def run(self, arm, mesh, budget, name, extra_set=()):
        k = (arm, tuple(extra_set), str(mesh), int(budget))
        if k not in self.runs:
            self.n += 1
            self.runs[k] = self.inner.run(arm, mesh, budget, f"c{self.n:03d}_{budget}_{name}", extra_set=extra_set)
        return self.runs[k]

    def score(self, ref, cand, name, samples=None):
        k = (str(ref), str(cand), samples)
        if k not in self.scores:
            self.scores[k] = self.inner.score(ref, cand, name, samples)
        return self.scores[k]


class ReplayBackend:
    """Serves recorded live CLI runs (exact candidate paths, metrics, timings) to route.route() for reproducible eval."""

    def __init__(self, live_doc: Mapping[str, Any], mesh_to_model: Mapping[str, str]):
        self.cells = live_doc["cells"]
        self.mesh_to_model = {str(Path(k).resolve()): v for k, v in mesh_to_model.items()}
        self._cand_to_entry: dict[tuple[str, str], dict[str, Any]] = {}
        for c in self.cells.values():
            m = c["model"]
            for d in c["arms"].values():
                if d.get("candidate"):
                    self._cand_to_entry[(m, str(d["candidate"]))] = d

    def measure(self, mesh, budget):
        m = self.mesh_to_model[str(Path(mesh).resolve())]
        cell = self.cells[f"{m}@{int(budget)}"]
        return dict(cell["props"]), dict(cell["input_metrics"]), [["fymesher", "info", str(mesh)]]

    def run(self, arm, mesh, budget, name, extra_set=()):
        m = self.mesh_to_model[str(Path(mesh).resolve())]
        cell = self.cells[f"{m}@{int(budget)}"]
        d = cell["arms"][arm]
        return {
            "arm": arm,
            "rc": d["rc"],
            "status": d["status"],
            "candidate": d["candidate"],
            "wall_s": d["wall_s"],
            "command": d["command"],
        }

    def score(self, ref, cand, name, samples=None):
        m = self.mesh_to_model[str(Path(ref).resolve())]
        d = self._cand_to_entry[(m, str(cand))]
        return dict(d["metrics"]), float(d["score_s"]), list(d.get("score_command") or ["fymesher", "bench-score"])


# ---------------------------------------------------------------- evaluation
def verdict(row: Mapping[str, Any] | None, ref_mv: float | None, ok_guard: bool) -> str:
    if row is None or not ok_guard or row.get("mean_vis") is None:
        return "L"
    if ref_mv is None:
        return "W"
    if row["mean_vis"] < (1 - TIE) * ref_mv:
        return "W"
    if row["mean_vis"] > (1 + TIE) * ref_mv:
        return "L"
    return "T"


def _evaluate_cell_with_tree(
    cell: Mapping[str, Any],
    model: str,
    budget: int,
    mesh: Path,
    tree: Mapping[str, Any],
    tree_path: Path,
    backend: Any,
    live: Mapping[str, Mapping[str, Any]],
    comp: Mapping[str, Any] | None,
    dec: Mapping[str, Any] | None,
    props: Mapping[str, Any],
    selfrow: Mapping[str, Any],
    measure_s: float | None,
    outdir: Path,
    tag: str,
) -> dict[str, Any]:
    passing = {a: v for a, v in live.items() if not v["guard_reasons"]}
    oracle = min(passing, key=lambda a: (passing[a]["metrics"]["mean_vis"], a)) if passing else None
    b_arm = tree["fit"]["global_ranking"][0]
    path, leaf = route.walk_tree(tree, dict(props, want="tris"))

    # (c) static = the real `route.py --no-arbiter` code path (one code path: the table is the tool's behaviour)
    static_doc = route.route(mesh, budget, outdir / f"route_{tag}_static_{model}_{budget}", backend=backend, tree=tree,
                             k=1, arbiter=False, tree_path=str(tree_path))
    # Real route.route() code path for k=3 and k=5 (including widening fallback)
    arb_docs: dict[int, dict[str, Any]] = {}
    for k_val in (3, 5):
        d_out = outdir / f"route_{tag}_k{k_val}_{model}_{budget}"
        arb_docs[k_val] = route.route(
            mesh, budget, d_out, backend=backend, tree=tree, k=k_val, arbiter=True, tree_path=str(tree_path)
        )

    # (f) stored Blender: best usable bl_* row (kept verbatim from BEAT_BLENDER.md)
    bl_rows = {a: r for a, r in cell["arms"].items() if a.startswith("bl_") and not route.usable_row(r, budget)}
    bl_arm = min(bl_rows, key=lambda a: (bl_rows[a]["mean_vis"], a)) if bl_rows else None
    bl_mv = bl_rows[bl_arm]["mean_vis"] if bl_arm else None
    bl_hv = bl_rows[bl_arm].get("haus_vis") if bl_arm else None
    bl_guard_reasons = route.guard_reasons(bl_rows[bl_arm], selfrow, budget, None) if bl_arm else ["no_usable_blender"]
    has_bl = any(a.startswith("bl_") for a in cell["arms"])  # set v2 has no Blender rows until the validation lane

    def entry(arm: str | None, secs: float | None = None, *, widened: bool = False,
              tried: int | None = None, routed: bool = False) -> dict[str, Any]:
        if arm is None:
            return {
                "arm": None, "mean_vis": None, "haus_vis": None, "tris_out": None,
                "guard_ok": False, "guard_reasons": ["no_candidate_passed"],
                "seconds": secs, "widened": widened, "tried": tried,
                "vs_blender": "L" if has_bl else "n/a", "vs_decimate": "L",
            }
        v = live[arm]
        mv = v["metrics"].get("mean_vis")
        hv = v["metrics"].get("haus_vis")
        # a route.route() winner passed the guards of the run that picked it (static mode runs no comparator)
        ok = True if routed else not v["guard_reasons"]
        dm = dec["metrics"].get("mean_vis") if comp else None
        return {
            "arm": arm, "mean_vis": mv, "haus_vis": hv, "tris_out": v["metrics"].get("tris_out"),
            "guard_ok": ok, "guard_reasons": [] if routed else list(v["guard_reasons"]),
            "seconds": secs if secs is not None else v["seconds"],
            "widened": widened, "tried": tried,
            "vs_blender": verdict(v["metrics"], bl_mv, ok) if has_bl else "n/a",
            "vs_decimate": verdict(v["metrics"], dm, ok),
        }

    def route_entry(doc: Mapping[str, Any]) -> dict[str, Any]:
        arm = doc["winner"]["arm"] if doc["winner"] else None
        secs = sum(sum(v for v in c["seconds"].values() if v) for c in doc["candidates"])
        return entry(arm, secs, widened=bool(doc["widening"]["triggered"]), tried=len(doc["candidates"]), routed=True)

    arms = {
        "a_decimate": entry(route.COMPARATOR_ARM, tried=1),
        "b_best_single": entry(b_arm, tried=1),
        "c_routed_static": route_entry(static_doc),
        "d_routed_arbiter_k3": route_entry(arb_docs[3]),
        "d_routed_arbiter_k5": route_entry(arb_docs[5]),
        "e_oracle": entry(oracle, sum(v["seconds"] for v in live.values()), tried=len(live)),
        "f_blender_stored": {
            "arm": bl_arm, "mean_vis": bl_mv, "haus_vis": bl_hv,
            "tris_out": bl_rows[bl_arm]["tris_out"] if bl_arm else None,
            "guard_ok": bl_arm is not None,
            "abs_guard_ok": not bl_guard_reasons,
            "guard_reasons": bl_guard_reasons,
            "seconds": None, "widened": False, "tried": len(bl_rows),
            "vs_blender": "-", "vs_decimate": "-",
        },
    }
    return {
        "mode": tag,
        "model": model,
        "budget": budget,
        "leaf_id": leaf.get("id"),
        "leaf_path": [p["when_text"] for p in path],
        "properties": dict(props),
        "measure_seconds": measure_s,
        "comparator_used": comp is not None,
        "pool_passing_count": len(passing),
        "arms": arms,
    }


def _live_pool(backend: Any, mesh: Path, b: int, pool: Sequence[str], selfrow: Mapping[str, Any]
               ) -> tuple[dict[str, dict[str, Any]], dict[str, Any] | None, Mapping[str, Any] | None]:
    """Run / fetch every pool arm once on this cell and apply the shared guards (comparator = builtin:decimate)."""
    live: dict[str, dict[str, Any]] = {}
    for a in pool:
        safe = a.replace(":", "_").replace("/", "_").replace(".", "_").replace("+", "_")
        res = backend.run(a, mesh, b, safe)
        if res.get("rc") in (0, 4) and res.get("candidate"):  # FYM-BH1: 4 = written over budget
            met, secs, _ = backend.score(mesh, Path(res["candidate"]), f"s_{safe}")
            live[a] = {"metrics": met, "seconds": (res.get("wall_s") or 0.0) + secs, "candidate": res["candidate"]}
        else:
            live[a] = {
                "metrics": {"status": res.get("status") or "run_failed"},
                "seconds": res.get("wall_s") or 0.0,
                "candidate": None,
            }
    dec = live.get(route.COMPARATOR_ARM)
    comp = route.comparator_for(dec["metrics"], selfrow, b) if dec else None
    for a, v in live.items():
        v["guard_reasons"] = route.guard_reasons(v["metrics"], selfrow, b, comp if a != route.COMPARATOR_ARM else None)
    return live, dec, comp


def evaluate_transfer(
    fit_cells: Sequence[Mapping[str, Any]],
    eval_cells: Sequence[Mapping[str, Any]],
    backend: Any,
    outdir: Path,
    *,
    mesh_for_model: Mapping[str, Path] | None = None,
    measure_seconds_map: Mapping[str, float] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """FYM-RT2 out-of-family run: fit the tree on `fit_cells` ONLY (fail-closed if any eval model is among them) and
    route every cell of `eval_cells`. Returns (tree, rows)."""
    outdir.mkdir(parents=True, exist_ok=True)
    eval_models = sorted({c["model"] for c in eval_cells} | set(MODELS_V2))
    tree = fit_tree.fit(fit_cells, forbid_models=eval_models)
    tpath = outdir / "tree_fit_on_v1.json"
    tpath.write_text(json.dumps(tree, indent=1) + "\n", encoding="utf-8")
    rows: list[dict[str, Any]] = []
    for cell in sorted(eval_cells, key=lambda c: (c["model"], -int(c["budget"]))):
        m, b = cell["model"], int(cell["budget"])
        mesh = mesh_for_model[m] if mesh_for_model else (CACHE / ALL_MODELS[m])
        t0 = time.monotonic()
        props, selfrow, _ = backend.measure(mesh, b)
        meas_s = measure_seconds_map.get(f"{m}@{b}") if measure_seconds_map else None
        live, dec, comp = _live_pool(backend, mesh, b, tree["fit"]["pool"], selfrow)
        row = _evaluate_cell_with_tree(
            cell, m, b, mesh, tree, tpath, backend, live, comp, dec, props, selfrow, meas_s, outdir, "transfer"
        )
        row["cell_seconds"] = time.monotonic() - t0
        rows.append(row)
    return tree, rows


NO_GUARD_LABEL = "no inner-parts guard"


class NoInnerPartsGuard(route.Refused):
    """A stored cell lacks what the live inner-parts guard reads: the replay must not pick without it (FYM-FIX299)."""


class StoredCellBackend:
    """Serves ONE stored cell's arm rows to route.route() (no CLI): `run` writes a placeholder candidate file naming
    the arm under `work`, `score` returns that arm's stored metric row. Lets the evaluation replay the REAL router code
    path over stored cells (FYM-RT3 / GLM-R8 F1: one code path for the tool and its table)."""

    def __init__(self, cell: Mapping[str, Any], work: Path):
        self.cell, self.work, self.n, self.paths = cell, Path(work), 0, {}

    def measure(self, mesh, budget):
        return dict(self.cell["props"]), dict(self.cell["input_metrics"]), [["stored", "props"]]

    def run(self, arm, mesh, budget, name, extra_set=()):
        r = self.cell["arms"].get(arm)
        if r is None or str(r.get("status") or "") != "ok":
            return {"arm": arm, "rc": 1, "status": (r or {}).get("status") or "missing", "candidate": None,
                    "wall_s": 0.0, "command": ["stored", arm]}
        self.n += 1
        p = self.work / f"c{self.n:03d}.glb"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(arm, encoding="utf-8")
        self.paths[str(p)] = arm
        return {"arm": arm, "rc": 0, "status": "ok", "candidate": str(p), "wall_s": 0.0, "command": ["stored", arm]}

    def score(self, ref, cand, name, samples=None):
        row = self.cell["arms"][self.paths[str(cand)]]
        return {k: row.get(k) for k in route.SCORE_COLS}, 0.0, ["stored", "bench-score"]

    def measure_layers(self, mesh):
        """The stored `diagnose` signals of the input, or of the arm a placeholder candidate names (`add-guards`)."""
        arm = self.paths.get(str(mesh))
        sig = self.cell.get("input_layers") if arm is None else self.cell["arms"][arm].get("layers")
        if sig is None:
            raise NoInnerPartsGuard(f"{NO_GUARD_LABEL}: {self.cell.get('model')}@{self.cell.get('budget')} has no "
                                    f"stored diagnose signals for {arm or 'the input'}")
        return dict(sig), [["stored", "diagnose"]]


def route_on_stored_cell(cell: Mapping[str, Any], tree: Mapping[str, Any], work: Path, *, arbiter: bool,
                         k: int = 3, pick: str = "rank", **route_kw: Any) -> dict[str, Any]:
    """route.route() over one stored cell (placeholder input file + StoredCellBackend under `work`)."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    inp = work / "input.obj"
    inp.write_text("# stored-cell replay placeholder\n", encoding="utf-8")
    return route.route(inp, int(cell["budget"]), work / "out", backend=StoredCellBackend(cell, work / "cands"),
                       tree=tree, k=k, arbiter=arbiter, tree_path="stored-replay", pick=pick, **route_kw)


def static_replay(cells: Sequence[Mapping[str, Any]], work: Path | None = None, **fit_kw: Any) -> dict[str, Any]:
    """Held-out (leave-one-model-out) STATIC routing replayed on stored cells only (no CLI): per cell the REAL
    `route.route(arbiter=False)` (= `route.py --no-arbiter`) over the cell's stored arm rows, 3 % tie band as in
    `verdict`. The comparator is not run in static mode, so only the input-anchored guards apply (FYM-RT3 F1)."""
    import tempfile
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="static-replay-", dir=work) as td:
        for m in sorted({c["model"] for c in cells}):
            tree = fit_tree.fit_holdout(cells, m, **fit_kw)
            for cell in (c for c in cells if c["model"] == m):
                b = int(cell["budget"])
                try:
                    doc = route_on_stored_cell(cell, tree, Path(td) / f"{m}_{b}", arbiter=False)
                except NoInnerPartsGuard:  # fail closed
                    rows.append({"model": m, "budget": b, "arm": None, "guard_ok": False, "label": NO_GUARD_LABEL,
                                 "guard_reasons": [NO_GUARD_LABEL], "vs_blender": "L", "vs_decimate": "L"})
                    continue
                w = doc["winner"]
                ok = w is not None
                arm = w["arm"] if w else doc["candidates"][0]["arm"]
                row = cell["arms"].get(arm)
                comp = route.comparator_for(cell["arms"].get(route.COMPARATOR_ARM), cell["input_metrics"], b)
                bl_rows = {a: r for a, r in cell["arms"].items() if a.startswith("bl_") and not route.usable_row(r, b)}
                has_bl = any(a.startswith("bl_") for a in cell["arms"])
                bl_mv = min(r["mean_vis"] for r in bl_rows.values()) if bl_rows else None
                rows.append({
                    "model": m, "budget": b, "arm": arm, "guard_ok": ok,
                    "guard_reasons": list(doc["candidates"][0]["guard_reasons"]),
                    "vs_blender": verdict(row, bl_mv, ok) if has_bl else "n/a",
                    "vs_decimate": verdict(row, comp["mean_vis"] if comp else None, ok),
                })
    def wtl(key: str) -> str:
        v = [r[key] for r in rows]
        return f"{v.count('W')}W / {v.count('T')}T / {v.count('L')}L"
    return {"cells": rows, "vs_blender": wtl("vs_blender"), "vs_decimate": wtl("vs_decimate"),
            "guard_pass": sum(1 for r in rows if r["guard_ok"]), "total": len(rows)}


# ---------------------------------------------------------------- FYM-FIX299: what the live guards read, per cell
LAYERS_STORED = route.LAYERS_SIGNAL_KEYS + ("components", "source")


def _guards_worker(args: tuple[dict[str, Any], str, str, str]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """One cell: `diagnose` the input; when it has inner parts, re-run every stored-ok arm with the CLI, `diagnose` its
    output and re-score it (only to report where today's CLI differs from the stored metric row)."""
    cell, fymesher_bin, mesh_s, work = args
    import shutil
    mesh, b, w = Path(mesh_s), int(cell["budget"]), Path(work)
    be = route.CliBackend(fymesher_bin, w)
    keep = lambda s: {k: s.get(k) for k in LAYERS_STORED}
    sig, _ = be.measure_layers(mesh)
    if sig.get("errors"):
        raise RuntimeError(f"diagnose failed on {mesh.name}: {sig['errors']}")
    cell["input_layers"] = keep(sig)
    drift: list[dict[str, Any]] = []
    if not (isinstance(sig.get("inner_parts"), int) and sig["inner_parts"] >= 1):
        return cell, drift  # nothing to protect: live routing never diagnoses a candidate of this input
    for i, (arm, row) in enumerate(sorted(cell["arms"].items())):
        if arm.startswith("bl_") or str(row.get("status") or "") != "ok":
            continue
        row.pop("layers", None)
        row.pop("guard_data_missing", None)
        res = be.run(arm, mesh, b, f"a{i:02d}")
        out = None
        if res.get("rc") in (0, 4) and res.get("candidate"):
            out, _ = be.measure_layers(Path(res["candidate"]))
        if out is None or out.get("errors"):
            row["guard_data_missing"] = f"today's CLI: status={res.get('status')} rc={res.get('rc')}"
            drift.append({"arm": arm, "why": row["guard_data_missing"]})
        else:
            row["layers"] = keep(out)
            now, _, _ = be.score(mesh, Path(res["candidate"]), f"s{i:02d}")
            diff = {k: [row.get(k), now.get(k)] for k in ("mean_vis", "tris_out", "pinch_vertices", "status")
                    if row.get(k) != now.get(k)}
            if diff:
                drift.append({"arm": arm, "diff": diff})
        for d in ("cands", "score"):
            shutil.rmtree(w / d, ignore_errors=True)
    return cell, drift


def add_guards(cells_path: Path, fymesher_bin: str, work: Path, *, jobs: int = 2) -> dict[str, list[dict[str, Any]]]:
    """Write `input_layers` (every cell) and per-arm `layers` (cells with inner parts) into a stored cells file; the
    metric rows stay as they are. Returns {cell: rows where today's CLI differs from the stored metrics}."""
    from concurrent.futures import ProcessPoolExecutor
    doc = json.loads(cells_path.read_text(encoding="utf-8"))
    todo = [(c, fymesher_bin, str(CACHE / ALL_MODELS[c["model"]]), str(work / f"{c['model']}_{c['budget']}"))
            for c in doc["cells"]]
    drift: dict[str, list[dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        for i, (cell, d) in enumerate(ex.map(_guards_worker, todo)):
            doc["cells"][i] = cell
            drift[f"{cell['model']}@{cell['budget']}"] = d
            print(f"add-guards {cell['model']}@{cell['budget']}: {len(d)} drifted", file=sys.stderr, flush=True)
    text = json.dumps(doc, indent=1, sort_keys=True) + "\n"
    cells_path.write_text(text, encoding="utf-8")
    return drift


# ---------------------------------------------------------------- FYM-RT4: rank vs diverse pick, replayed
ARM_SECONDS_SCHEMA = "fymesher.router_arm_seconds/1"
DEFAULT_ARM_SECONDS = Path(__file__).resolve().parent / "data" / "arm_seconds_v1_v2.json"


def build_arm_seconds(sources: Sequence[tuple[str, Mapping[str, Any]]]) -> dict[str, Any]:
    """Merge stored per-arm seconds (run + score) into {set: {"model@budget": {arm: seconds}}}. Each source is
    (set, doc) where doc is a `fymesher.router_live_pool/1` document, a `{cells: {cell: {arm: {seconds}}}}` timing
    document, or a `{model: {budget: {detail: {arm: {seconds}}}}}` new-arms document. Later sources fill missing arms
    only (never overwrite)."""
    out: dict[str, dict[str, dict[str, float]]] = {}
    for set_name, doc in sources:
        dst = out.setdefault(set_name, {})
        if isinstance(doc.get("cells"), dict):
            for ck, c in doc["cells"].items():
                arms = c.get("arms", c) if isinstance(c, Mapping) else {}
                for a, d in arms.items():
                    if isinstance(d, Mapping) and "seconds" in d:
                        dst.setdefault(ck, {}).setdefault(a, float(d["seconds"]))
        else:
            for m, per_b in doc.items():
                for b, c in per_b.items():
                    for a, d in (c.get("detail") or {}).items():
                        dst.setdefault(f"{m}@{int(b)}", {}).setdefault(a, float(d["seconds"]))
    return {"schema": ARM_SECONDS_SCHEMA, "seconds": out}


def _replay_cell(cell: Mapping[str, Any], tree: Mapping[str, Any], work: Path, *, k: int, pick: str,
                 secs: Mapping[str, float], **route_kw: Any) -> dict[str, Any]:
    b = int(cell["budget"])
    try:
        doc = route_on_stored_cell(cell, tree, work, arbiter=True, k=k, pick=pick, **route_kw)
    except NoInnerPartsGuard:  # fail closed: no pick, a loss, labelled
        return {"model": cell["model"], "budget": b, "pick": pick, "k": k, "leaf": None, "winner": None,
                "winner_family": None, "pass": False, "vs_blender": "L", "comparator_win": False, "arm_runs": 0,
                "seconds": 0.0, "seconds_missing": [], "tried": [], "families_tried": [], "widened": False,
                "prefilter_fired": [], "label": NO_GUARD_LABEL}
    _, bl_mv = best_blender(cell["arms"], b)
    w = doc["winner"]
    row = cell["arms"][w["arm"]] if w else None
    ran = [c for c in doc["candidates"] if c["status"] != "skipped_time_cap"]
    missing = [c["arm"] for c in ran if c["arm"] not in secs]
    return {
        "model": cell["model"], "budget": b, "pick": pick, "k": k,
        "leaf": doc["leaf"]["id"], "winner": w["arm"] if w else None,
        "winner_family": route.family_of(w["arm"]) if w else None,
        "pass": w is not None, "vs_blender": verdict(row, bl_mv, w is not None),
        "comparator_win": bool(w) and w["arm"] == route.COMPARATOR_ARM,
        "arm_runs": len(ran), "seconds": sum(secs.get(c["arm"], 0.0) for c in ran), "seconds_missing": missing,
        "tried": [c["arm"] for c in ran], "families_tried": doc["families_tried"],
        "widened": doc["widening"]["triggered"], "prefilter_fired": [f["family"] for f in doc["pick"]["prefilter_fired"]],
    }


def _oracle_cell(cell: Mapping[str, Any], pool: Sequence[str], secs: Mapping[str, float]) -> dict[str, Any]:
    b, selfrow, arms = int(cell["budget"]), cell["input_metrics"], cell["arms"]
    comp = route.comparator_for(arms.get(route.COMPARATOR_ARM), selfrow, b)
    ok = [a for a in pool if a in arms
          and not route.guard_reasons(arms[a], selfrow, b, comp if a != route.COMPARATOR_ARM else None)]
    o = min(ok, key=lambda a: (arms[a]["mean_vis"], a)) if ok else None
    _, bl_mv = best_blender(arms, b)
    return {"model": cell["model"], "budget": b, "pick": "oracle", "k": len(pool), "winner": o,
            "winner_family": route.family_of(o) if o else None, "pass": o is not None,
            "vs_blender": verdict(arms[o] if o else None, bl_mv, o is not None),
            "comparator_win": o == route.COMPARATOR_ARM, "arm_runs": len([a for a in pool if a in arms]),
            "seconds": sum(secs.get(a, 0.0) for a in pool if a in arms)}


def replay_picks(cells_v1: Sequence[Mapping[str, Any]], cells_v2: Sequence[Mapping[str, Any]] | None,
                 seconds: Mapping[str, Mapping[str, Mapping[str, float]]], work: Path,
                 picks: Sequence[str] = ("rank", "diverse"), ks: Sequence[int] = (3, 5),
                 **route_kw: Any) -> dict[str, Any]:
    """FYM-RT4 replay over STORED cells (no CLI): the real route.route() per cell through StoredCellBackend.
    v1 = leave-one-model-out (the tree of each cell is fitted without its model); v2 = fitted on all of v1 (no v2
    model in the fit). Per (set, pick, k): W/T/L vs the best stored Blender row (3 % band; guard fail = L), cells
    passing, arm runs and summed stored seconds (run + score) of the arms actually run, comparator wins; plus the
    oracle over the whole pool."""
    rows: list[dict[str, Any]] = []
    sets: list[tuple[str, Sequence[Mapping[str, Any]], Any]] = [("v1", cells_v1, None)]
    if cells_v2 is not None:
        v2_models = sorted({c["model"] for c in cells_v2} | set(MODELS_V2))
        sets.append(("v2", cells_v2, fit_tree.fit(cells_v1, forbid_models=v2_models)))
    for set_name, cells, fixed_tree in sets:
        secs_set = seconds.get(set_name, {})
        trees: dict[str, Any] = {}
        for cell in sorted(cells, key=lambda c: (c["model"], -int(c["budget"]))):
            m, b = cell["model"], int(cell["budget"])
            if fixed_tree is None and m not in trees:
                trees[m] = fit_tree.fit_holdout(cells, m)
                assert m not in trees[m]["fit"]["fitted_on_models"]
            tree = fixed_tree if fixed_tree is not None else trees[m]
            secs = secs_set.get(f"{m}@{b}", {})
            for pick in picks:
                for k in ks:
                    r = _replay_cell(cell, tree, Path(work) / set_name / f"{m}_{b}_{pick}_k{k}", k=k, pick=pick,
                                     secs=secs, **route_kw)
                    r["set"] = set_name
                    rows.append(r)
            o = _oracle_cell(cell, tree["fit"]["pool"], secs)
            o["set"] = set_name
            rows.append(o)
    summary: list[dict[str, Any]] = []
    for set_name, _, _ in sets:
        for pick, k in [(p, k) for p in picks for k in ks] + [("oracle", None)]:
            rs = [r for r in rows if r["set"] == set_name and r["pick"] == pick and (k is None or r["k"] == k)]
            v = [r["vs_blender"] for r in rs]
            summary.append({
                "set": set_name, "pick": pick, "k": k if k is not None else "all",
                "W": v.count("W"), "T": v.count("T"), "L": v.count("L"), "cells": len(rs),
                "pass": sum(r["pass"] for r in rs), "arm_runs": sum(r["arm_runs"] for r in rs),
                "seconds": round(sum(r["seconds"] for r in rs), 1),
                "comparator_wins": sum(1 for r in rs if r["comparator_win"] and r["vs_blender"] == "W"),
                **({"no_guard": n} if (n := sum(r.get("label") == NO_GUARD_LABEL for r in rs)) else {}),
            })
    return {"rows": rows, "summary": summary}


def replay_table_md(summary: Sequence[Mapping[str, Any]]) -> str:
    out = ["| set | pick | k | W / T / L | pass | arm runs | seconds | comparator wins |",
           "|---|---|---|---|---:|---:|---:|---:|"]
    for s_ in summary:
        out.append(f"| {s_['set']} | {s_['pick']} | {s_['k']} | {s_['W']} / {s_['T']} / {s_['L']} | {s_['pass']}/"
                   f"{s_['cells']} | {s_['arm_runs']} | {s_['seconds']} | {s_['comparator_wins']} |"
                   + (f" {s_['no_guard']} cells L: {NO_GUARD_LABEL} |" if s_.get("no_guard") else ""))
    return "\n".join(out)


# ---------------------------------------------------------------- FYM-RT3 F2: re-score the stored Blender rows
BLENDER_ROWS_SCHEMA = "fymesher.router_blender_rows/1"
DEFAULT_RESCORED_BLENDER_ROWS = Path(__file__).resolve().parent / "data" / "blender_rows_rescored_v1.json"
HELDOUT_ARM_KEYS = ("a_decimate", "b_best_single", "c_routed_static", "d_routed_arbiter_k3", "d_routed_arbiter_k5",
                    "e_oracle")


def apply_blender_rows(cells: Sequence[Mapping[str, Any]], bl_doc: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return a copy of `cells` with `bl_*` rows overlaid from a `fymesher.router_blender_rows/1` document
    (FYM-RT3 F2 / FYM-I3). Original `cells` and `cells_v1.json` stay untouched as history."""
    if bl_doc.get("schema") != BLENDER_ROWS_SCHEMA:
        raise ValueError(f"unsupported blender rows schema: {bl_doc.get('schema')}")
    rows_by_cell = bl_doc["rows"]
    out: list[dict[str, Any]] = []
    for c in cells:
        ck = f"{c['model']}@{int(c['budget'])}"
        arms = dict(c["arms"])
        if ck in rows_by_cell:
            for a, r in rows_by_cell[ck].items():
                if a.startswith("bl_"):
                    arms[a] = dict(r)
        out.append(dict(c, arms=arms))
    return out


def best_blender(arms: Mapping[str, Mapping[str, Any]], budget: int) -> tuple[str | None, float | None]:
    """The (f) reference: best usable bl_* row by mean_vis (ties -> arm name), as in `_evaluate_cell_with_tree`."""
    bl = {a: r for a, r in arms.items() if a.startswith("bl_") and not route.usable_row(r, budget)}
    if not bl:
        return None, None
    a = min(bl, key=lambda x: (bl[x]["mean_vis"], x))
    return a, bl[a]["mean_vis"]


def heldout_stored_picks(cells: Sequence[Mapping[str, Any]], work: Path) -> dict[tuple[str, int], dict[str, Any]]:
    """Per cell, the held-out (leave-one-model-out) pick of every fymesher arm (a)..(e) over the STORED arm rows, through
    the same code paths as `run` (route.route for c / d, comparator-guarded live pool for a / b / e). Value per arm:
    the picked row's mean_vis, or None when the arm has no guard-passing pick (= L)."""
    out: dict[tuple[str, int], dict[str, Any]] = {}
    for m in sorted({c["model"] for c in cells}):
        tree = fit_tree.fit_holdout(cells, m)
        for cell in (c for c in cells if c["model"] == m):
            b, selfrow, arms = int(cell["budget"]), cell["input_metrics"], cell["arms"]
            comp = route.comparator_for(arms.get(route.COMPARATOR_ARM), selfrow, b)
            ok = {a: not route.guard_reasons(r, selfrow, b, comp if a != route.COMPARATOR_ARM else None)
                  for a, r in arms.items() if a in tree["fit"]["pool"]}
            passing = [a for a in ok if ok[a]]
            oracle = min(passing, key=lambda a: (arms[a]["mean_vis"], a)) if passing else None
            picks: dict[str, Any] = {}
            dec, single = route.COMPARATOR_ARM, tree["fit"]["global_ranking"][0]
            picks["a_decimate"] = arms[dec]["mean_vis"] if ok.get(dec) else None
            picks["b_best_single"] = arms[single]["mean_vis"] if ok.get(single) else None
            picks["e_oracle"] = arms[oracle]["mean_vis"] if oracle else None
            for key, arb, k in (("c_routed_static", False, 1), ("d_routed_arbiter_k3", True, 3),
                                ("d_routed_arbiter_k5", True, 5)):
                d = route_on_stored_cell(cell, tree, Path(work) / f"{m}_{b}_{key}", arbiter=arb, k=k)
                w = d["winner"]
                picks[key] = w["mean_vis"] if w else None
                if key == "d_routed_arbiter_k3":
                    picks["_k3_arm"] = w["arm"] if w else None
            out[(m, b)] = picks
    return out


def rescore_baseline(cells_doc: Mapping[str, Any], score_fn: Any, mesh_for: Any, *, jobs: int = 2,
                     work: Path | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Re-score every stored Blender bl_* row whose candidate mesh exists with the CURRENT scorer.
    `mesh_for(model, arm, budget)` -> (reference input mesh, Blender candidate mesh or None); `score_fn(ref, cand, name)`
    -> metric row (route.SCORE_COLS). Returns (new Blender rows doc, report). The cells doc is never modified."""
    import tempfile
    from concurrent.futures import ThreadPoolExecutor
    cells = cells_doc["cells"]
    jobs_l: list[tuple[str, int, str, Path, Path]] = []
    for c in cells:
        for a in sorted(x for x in c["arms"] if x.startswith("bl_")):
            ref, cand = mesh_for(c["model"], a, int(c["budget"]))
            if cand is not None:
                jobs_l.append((c["model"], int(c["budget"]), a, ref, cand))
    with ThreadPoolExecutor(max_workers=max(1, min(int(jobs), 2))) as ex:  # brief cap: at most 2 CLI runs at once
        new_rows = dict(zip(
            [(m, b, a) for m, b, a, _, _ in jobs_l],
            ex.map(lambda j: score_fn(j[3], j[4], f"bl_{j[0]}_{j[2]}_b{j[1]}"), jobs_l),
        ))
    rows_out: dict[str, dict[str, Any]] = {}
    row_report: list[dict[str, Any]] = []
    new_cells = []
    for c in cells:
        m, b = c["model"], int(c["budget"])
        arms_new = dict(c["arms"])
        for a in sorted(x for x in c["arms"] if x.startswith("bl_")):
            old = c["arms"][a]
            new = new_rows.get((m, b, a))
            if new is not None:
                new = {k: new.get(k) for k in route.SCORE_COLS}
                arms_new[a] = new
            rows_out.setdefault(f"{m}@{b}", {})[a] = new if new is not None else dict(old)
            omv, nmv = old.get("mean_vis"), (new or {}).get("mean_vis")
            row_report.append({
                "model": m, "budget": b, "arm": a, "rescored": new is not None,
                "old_mean_vis": omv, "new_mean_vis": nmv,
                "ratio": (nmv / omv) if (new is not None and omv and nmv is not None) else None,
                "old_status": old.get("status"), "new_status": (new or {}).get("status"),
                # identical = every column the STORED row has reproduces to the digit; columns the stored row lacks
                # (FYM-B1 predates area_ratio / component_coverage / back_facing_vis_share) are listed as filled
                "identical": new is not None and all(new.get(k) == old.get(k) for k in route.SCORE_COLS
                                                     if old.get(k) is not None),
                "filled_columns": sorted(k for k in route.SCORE_COLS
                                         if new is not None and old.get(k) is None and new.get(k) is not None),
            })
        new_cells.append(dict(c, arms=arms_new))
    with tempfile.TemporaryDirectory(prefix="rescore-", dir=work) as td:
        picks = heldout_stored_picks(cells, Path(td))
    cell_report: list[dict[str, Any]] = []
    counts = {"old": {k: [0, 0, 0] for k in HELDOUT_ARM_KEYS}, "new": {k: [0, 0, 0] for k in HELDOUT_ARM_KEYS}}
    for c_old, c_new in zip(cells, new_cells):
        m, b = c_old["model"], int(c_old["budget"])
        oa, omv = best_blender(c_old["arms"], b)
        na, nmv = best_blender(c_new["arms"], b)
        pk = picks[(m, b)]
        ent: dict[str, Any] = {"model": m, "budget": b, "old_best": [oa, omv], "new_best": [na, nmv], "verdicts": {},
                               "changed": []}
        for k in HELDOUT_ARM_KEYS:
            mv = pk[k]
            row = None if mv is None else {"mean_vis": mv}
            vo, vn = verdict(row, omv, mv is not None), verdict(row, nmv, mv is not None)
            counts["old"][k]["WTL".index(vo)] += 1
            counts["new"][k]["WTL".index(vn)] += 1
            ent["verdicts"][k] = [vo, vn]
            if vo != vn:
                ent["changed"].append(k)
        if pk["d_routed_arbiter_k3"] is not None and omv and nmv:
            ent["k3_margin_old_new"] = [omv / pk["d_routed_arbiter_k3"], nmv / pk["d_routed_arbiter_k3"]]
        cell_report.append(ent)
    summary = {side: {k: f"{v[0]}W / {v[1]}T / {v[2]}L" for k, v in d.items()} for side, d in counts.items()}
    report = {"rows": row_report, "cells": cell_report, "summary_heldout_vs_blender": summary,
              "changed_verdicts": [(e["model"], e["budget"], k, *e["verdicts"][k]) for e in cell_report for k in e["changed"]]}
    doc = {"schema": BLENDER_ROWS_SCHEMA, "rows": rows_out}
    return doc, report


def add_props(cells_doc: dict[str, Any], backend: Any, keys: Sequence[str],
              meshes: Mapping[str, str] | None = None) -> int:
    """Measure the CLI-reported properties `keys` once per model (public cache meshes) and merge them into every cell
    of that model; nothing else in the cells changes. `meshes`: cache paths of models outside sets v1 / v2 (set v3).
    Returns the number of cells touched."""
    paths = {**ALL_MODELS, **(meshes or {})}
    n = 0
    by_model: dict[str, dict[str, Any]] = {}
    for c in cells_doc["cells"]:
        m = c["model"]
        if m not in by_model:
            by_model[m] = backend.measure(CACHE / paths[m], int(c["budget"]))[0]
        for k in keys:
            c["props"][k] = by_model[m].get(k)
        n += 1
    return n


def evaluate_dataset(
    cells: Sequence[Mapping[str, Any]],
    models: Sequence[str],
    budget_idxs: Sequence[int],
    backend: Any,
    outdir: Path,
    *,
    mesh_for_model: Mapping[str, Path] | None = None,
    measure_seconds_map: Mapping[str, float] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run BOTH held-out (leave-one-model-out) and in-sample (fitted on all cells) evaluations over the same live pool."""
    outdir.mkdir(parents=True, exist_ok=True)
    full_tree = fit_tree.fit(cells)
    full_tpath = outdir / "tree_insample_all.json"
    full_tpath.write_text(json.dumps(full_tree, indent=1) + "\n", encoding="utf-8")

    heldout_trees: dict[str, tuple[dict[str, Any], Path]] = {}
    for m in models:
        t = fit_tree.fit_holdout(cells, m)
        assert m not in t["fit"]["fitted_on_models"]
        tp = outdir / f"tree_without_{m}.json"
        tp.write_text(json.dumps(t, indent=1) + "\n", encoding="utf-8")
        heldout_trees[m] = (t, tp)

    heldout_res: list[dict[str, Any]] = []
    insample_res: list[dict[str, Any]] = []

    for m in models:
        mesh = mesh_for_model[m] if mesh_for_model else (CACHE / ALL_MODELS[m])
        budgets = sorted({int(c["budget"]) for c in cells if c["model"] == m}, reverse=True)
        h_tree, h_tpath = heldout_trees[m]
        for idx in budget_idxs:
            b = budgets[idx]
            cell = next(c for c in cells if c["model"] == m and int(c["budget"]) == b)
            t0 = time.monotonic()
            props, selfrow, _ = backend.measure(mesh, b)
            meas_s = measure_seconds_map.get(f"{m}@{b}") if measure_seconds_map else None
            pool = sorted(set(h_tree["fit"]["pool"]) | set(full_tree["fit"]["pool"]))
            live, dec, comp = _live_pool(backend, mesh, b, pool, selfrow)

            h_row = _evaluate_cell_with_tree(
                cell, m, b, mesh, h_tree, h_tpath, backend, live, comp, dec, props, selfrow, meas_s, outdir, "heldout"
            )
            i_row = _evaluate_cell_with_tree(
                cell, m, b, mesh, full_tree, full_tpath, backend, live, comp, dec, props, selfrow, meas_s, outdir, "insample"
            )
            h_row["cell_seconds"] = time.monotonic() - t0
            i_row["cell_seconds"] = h_row["cell_seconds"]
            heldout_res.append(h_row)
            insample_res.append(i_row)
    return heldout_res, insample_res


# ---------------------------------------------------------------- formatting / CSV
def fmt(x: Any, digits: int = 5) -> str:
    return "-" if x is None else f"{x:.{digits}f}" if isinstance(x, float) else str(x)


def _short_arm(arm: str | None) -> str:
    if not arm:
        return "-"
    return arm.replace("recipe:recipes/game/", "").replace(".json", "")


def summary_stats(results: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for k in ARM_KEYS:
        vb = [r["arms"][k]["vs_blender"] for r in results]
        vd = [r["arms"][k]["vs_decimate"] for r in results]
        ok = sum(1 for r in results if r["arms"][k]["guard_ok"])
        secs = sum((r["arms"][k]["seconds"] or 0.0) for r in results)
        widened = sum(1 for r in results if r["arms"][k].get("widened"))
        # FYM-RT3 (GLM-R8 F5): wins vs Blender whose picked mesh is plain decimation (the comparator), not a tree pick
        comp_wins = sum(1 for r in results
                        if r["arms"][k]["vs_blender"] == "W" and r["arms"][k].get("arm") == route.COMPARATOR_ARM)
        out[k] = {
            "comparator_wins": comp_wins,
            "guard_pass": ok,
            "total": len(results),
            "vs_blender": {"W": vb.count("W"), "T": vb.count("T"), "L": vb.count("L")},
            "vs_decimate": {"W": vd.count("W"), "T": vd.count("T"), "L": vd.count("L")},
            "seconds_sum": round(secs, 2),
            "widened_cells": widened,
        }
    return out


def equal_face_summary(results: Sequence[Mapping[str, Any]], *, tol: float = 0.02) -> dict[str, dict[str, Any]]:
    """Recount W/T/L vs Blender restricted to cells where our arm's tris_out is within `tol` (2%) of Blender's."""
    out: dict[str, dict[str, Any]] = {}
    for k in ARM_KEYS[:-1]:
        eq_rows = []
        for r in results:
            e = r["arms"][k]
            bl = r["arms"]["f_blender_stored"]
            t_ours = e.get("tris_out")
            t_bl = bl.get("tris_out")
            if t_ours is None or t_bl is None or t_bl <= 0:
                continue
            if abs(t_ours - t_bl) / float(t_bl) <= tol:
                eq_rows.append(e)
        vb = [e["vs_blender"] for e in eq_rows]
        out[k] = {
            "equal_cells": len(eq_rows),
            "total": len(results),
            "guard_pass": sum(1 for e in eq_rows if e["guard_ok"]),
            "vs_blender": {"W": vb.count("W"), "T": vb.count("T"), "L": vb.count("L")},
        }
    return out


def table(results: Sequence[Mapping[str, Any]], title: str = "") -> str:
    lines: list[str] = []
    if title:
        lines.append(f"## {title}\n")
    lines.append(
        "| model | budget | leaf | "
        + " | ".join(f"{k} (arm: mv / hv / g / s / vsBL)" for k in ARM_KEYS)
        + " |"
    )
    lines.append("|---|---:|---|" + "---|" * len(ARM_KEYS))
    for r in results:
        cells = []
        for k in ARM_KEYS:
            e = r["arms"][k]
            g = "OK" if e["guard_ok"] else "FAIL"
            if e.get("widened"):
                g += "+W"
            s = "-" if e["seconds"] is None else f"{e['seconds']:.1f}s"
            cells.append(
                f"{_short_arm(e['arm'])}: {fmt(e['mean_vis'])} / {fmt(e['haus_vis'], 4)} / {g} / {s} / {e['vs_blender']}"
            )
        leaf_s = " -> ".join(r["leaf_path"][1:]) or "root"
        lines.append(f"| {r['model']} | {r['budget']} | {leaf_s} | " + " | ".join(cells) + " |")
    lines += ["", "W/T/L vs stored Blender / vs builtin:decimate (3 % tie band on mean_vis; guard failure = L; "
              "comparator wins = W cells where the picked mesh is builtin:decimate itself):", ""]
    stats = summary_stats(results)
    lines.append("| arm | guard_pass | vs Blender (W/T/L) | of the W: comparator wins | vs decimate (W/T/L) | seconds_sum | widened |")
    lines.append("|---|---:|---|---:|---|---:|---:|")
    for k in ARM_KEYS[:-1]:
        st = stats[k]
        vb, vd = st["vs_blender"], st["vs_decimate"]
        lines.append(
            f"| `{k}` | {st['guard_pass']}/{st['total']} | {vb['W']}W/{vb['T']}T/{vb['L']}L | {st['comparator_wins']} | "
            f"{vd['W']}W/{vd['T']}T/{vd['L']}L | {st['seconds_sum']:.1f} | {st['widened_cells']} |"
        )
    return "\n".join(lines) + "\n"


def write_csv(results: Sequence[Mapping[str, Any]], path: Path) -> None:
    cols = [
        "mode", "model", "budget", "leaf_id", "leaf_path", "arm_key", "arm", "mean_vis", "haus_vis",
        "tris_out", "guard_ok", "guard_reasons", "seconds", "measure_seconds", "widened", "tried",
        "vs_blender", "vs_decimate",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in results:
            lp = " -> ".join(r["leaf_path"])
            for k in ARM_KEYS:
                e = r["arms"][k]
                w.writerow({
                    "mode": r["mode"],
                    "model": r["model"],
                    "budget": r["budget"],
                    "leaf_id": r["leaf_id"],
                    "leaf_path": lp,
                    "arm_key": k,
                    "arm": e["arm"] or "",
                    "mean_vis": "" if e["mean_vis"] is None else repr(e["mean_vis"]),
                    "haus_vis": "" if e["haus_vis"] is None else repr(e["haus_vis"]),
                    "tris_out": "" if e["tris_out"] is None else e["tris_out"],
                    "guard_ok": "true" if e["guard_ok"] else "false",
                    "guard_reasons": "; ".join(e.get("guard_reasons") or []),
                    "seconds": "" if e["seconds"] is None else f"{e['seconds']:.3f}",
                    "measure_seconds": "" if r.get("measure_seconds") is None else f"{r['measure_seconds']:.3f}",
                    "widened": "true" if e.get("widened") else "false",
                    "tried": "" if e.get("tried") is None else e["tried"],
                    "vs_blender": e["vs_blender"],
                    "vs_decimate": e["vs_decimate"],
                })


def _git_short_sha() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=route.REPO, capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else ""
    except OSError:
        return ""


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build-cells")
    b.add_argument("--csv", required=True, type=Path)
    b.add_argument("--out", required=True, type=Path)

    bl = sub.add_parser("build-cells-live")
    bl.add_argument("--set", dest="model_set", choices=("v1", "v2"), default="v1")
    bl.add_argument("--models", default="", help="comma list: only these models of the set (default all)")
    bl.add_argument("--csv", type=Path, default=None, help="set v1: stored scores.csv (budgets + Blender rows)")
    bl.add_argument("--out", required=True, type=Path)
    bl.add_argument("--work", required=True, type=Path)
    bl.add_argument("--live-out", type=Path, default=None)
    bl.add_argument("--jobs", type=int, default=2)

    ap_props = sub.add_parser("add-props", help="merge CLI-reported properties into stored cells (no pool runs)")
    ap_props.add_argument("--cells", required=True, type=Path)
    ap_props.add_argument("--keys", default="crease35_length,crease15_share")
    ap_props.add_argument("--models", type=Path, default=None,
                          help="model manifest (data/models_v3.json) for cells of models outside sets v1 / v2")
    ap_props.add_argument("--work", required=True, type=Path)

    sr = sub.add_parser("static-replay", help="held-out STATIC routing replayed on stored cells (no CLI needed)")
    sr.add_argument("--cells", required=True, type=Path)
    sr.add_argument("--blender-rows", type=Path, default=None, help="optional re-scored Blender rows JSON overlay")
    sr.add_argument("--json", type=Path, default=None)

    ag = sub.add_parser("add-guards", help="store what the live guards read (diagnose signals) in a cells file")
    ag.add_argument("--cells", required=True, type=Path)
    ag.add_argument("--fymesher", required=True)
    ag.add_argument("--work", required=True, type=Path)
    ag.add_argument("--jobs", type=int, default=2)
    ag.add_argument("--report", type=Path, default=None, help="JSON: rows where today's CLI differs from the stored row")

    r2 = sub.add_parser("run-v2", help="fit on set v1 ONLY, route set v2 (out-of-family)")
    r2.add_argument("--cells-v1", required=True, type=Path)
    r2.add_argument("--cells-v2", required=True, type=Path)
    r2.add_argument("--out", required=True, type=Path)
    r2.add_argument("--live-pool", type=Path, default=None, help="replay the recorded live pool JSON of set v2")

    r = sub.add_parser("run")
    r.add_argument("--cells", required=True, type=Path)
    r.add_argument("--blender-rows", type=Path, default=None, help="optional re-scored Blender rows JSON overlay")
    r.add_argument("--models", default="")
    r.add_argument("--budget-idx", default="0,1,2", help="indices into model budgets sorted descending (0=~25%%, 1=~5%%, 2=~1%%)")
    r.add_argument("--out", required=True, type=Path)
    r.add_argument("--live-pool", type=Path, default=None, help="replay recorded live pool JSON instead of re-running CLI")

    rp = sub.add_parser("replay-pick", help="FYM-RT4: rank vs diverse pick replayed on stored cells (no CLI)")
    rp.add_argument("--cells-v1", default=Path(__file__).resolve().parent / "data" / "cells_v1.json", type=Path)
    rp.add_argument("--blender-rows", type=Path, default=DEFAULT_RESCORED_BLENDER_ROWS)
    rp.add_argument("--cells-v2", type=Path, default=None, help="stored set-v2 cells (out/router_v3/cells_v2_34arms.json)")
    rp.add_argument("--seconds", type=Path, default=DEFAULT_ARM_SECONDS)
    rp.add_argument("--k", default="3,5")
    rp.add_argument("--widen-m", type=int, default=route.DEFAULT_WIDEN_M)
    rp.add_argument("--second-try", choices=route.SECOND_TRY_MODES, default=route.DEFAULT_SECOND_TRY,
                    help="FYM-RT5 within-family second try (route.py --second-try)")
    rp.add_argument("--work", required=True, type=Path)
    rp.add_argument("--json", type=Path, default=None)

    rb = sub.add_parser("rescore-baseline", help="re-score the stored Blender bl_* rows with the current CLI (FYM-RT3 F2)")
    rb.add_argument("--cells", required=True, type=Path)
    rb.add_argument("--meshes", required=True, type=Path,
                    help="Blender candidate meshes, FYM-B1 layout <model>/<bl_arm>/b<budget>/candidate.glb")
    rb.add_argument("--out", required=True, type=Path, help="NEW data file for the re-scored rows (never --cells)")
    rb.add_argument("--report", required=True, type=Path, help="report JSON (per row and per cell old vs new)")
    rb.add_argument("--work", required=True, type=Path)
    rb.add_argument("--jobs", type=int, default=2)

    for p in (b, bl, r, r2, ap_props, rb):
        p.add_argument("--fymesher", default=os.environ.get("FYMESHER_BIN", ""))
    a = ap.parse_args(argv)

    from _safety import check_output_dir
    if a.cmd == "build-cells":
        if not a.fymesher or not Path(a.fymesher).is_file():
            print("evaluate: set --fymesher or $FYMESHER_BIN", file=sys.stderr)
            return 2
        work = Path(os.environ.get("TMPDIR", "/tmp")) / "rt1-eval-work"
        check_output_dir(work, "work dir")
        be = route.CliBackend(a.fymesher, work)
        doc = build_cells(a.csv, be)
        a.out.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"evaluate: {len(doc['cells'])} cells -> {a.out}")
        return 0

    if a.cmd == "build-cells-live":
        if not a.fymesher or not Path(a.fymesher).is_file():
            print("evaluate: set --fymesher or $FYMESHER_BIN", file=sys.stderr)
            return 2
        check_output_dir(a.work, "--work")
        a.work.mkdir(parents=True, exist_ok=True)
        cells_doc, live_doc = build_cells_live(
            a.csv, a.fymesher, a.work, jobs=a.jobs, cli_sha=_git_short_sha(), model_set=a.model_set,
            only_models=[m for m in a.models.split(",") if m],
        )
        a.out.write_text(json.dumps(cells_doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        live_out = a.live_out or (a.work / "live_pool.json")
        live_out.write_text(json.dumps(live_doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"evaluate: {len(cells_doc['cells'])} LIVE cells -> {a.out} (manifest {live_out})")
        return 0

    if a.cmd == "add-guards":
        drift = add_guards(a.cells, a.fymesher, a.work, jobs=a.jobs)
        if a.report:
            a.report.write_text(json.dumps(drift, indent=1) + "\n", encoding="utf-8")
        print(f"add-guards: {len(drift)} cells, {sum(len(v) for v in drift.values())} arm rows drifted")
        return 0

    if a.cmd == "static-replay":
        cells_sr = fit_tree.load_cells(a.cells)
        if a.blender_rows is not None:
            cells_sr = apply_blender_rows(cells_sr, json.loads(a.blender_rows.read_text(encoding="utf-8")))
        res = static_replay(cells_sr)
        print(f"static held-out vs Blender: {res['vs_blender']}; vs decimate: {res['vs_decimate']}; "
              f"guard pass {res['guard_pass']}/{res['total']}")
        if a.json:
            a.json.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
        return 0

    if a.cmd == "replay-pick":
        c1 = fit_tree.load_cells(a.cells_v1)
        if a.blender_rows is not None:
            c1 = apply_blender_rows(c1, json.loads(a.blender_rows.read_text(encoding="utf-8")))
        c2 = fit_tree.load_cells(a.cells_v2) if a.cells_v2 is not None else None
        secs = json.loads(a.seconds.read_text(encoding="utf-8"))
        if secs.get("schema") != ARM_SECONDS_SCHEMA:
            raise SystemExit(f"--seconds: schema must be {ARM_SECONDS_SCHEMA}")
        res = replay_picks(c1, c2, secs["seconds"], a.work, ks=tuple(int(x) for x in a.k.split(",")),
                           widen_m=a.widen_m, second_try=a.second_try)
        print(replay_table_md(res["summary"]))
        if a.json is not None:
            a.json.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        return 0

    if a.cmd == "rescore-baseline":
        if not a.fymesher or not Path(a.fymesher).is_file():
            print("evaluate: set --fymesher or $FYMESHER_BIN", file=sys.stderr)
            return 2
        if a.out.resolve() == a.cells.resolve() or a.out.exists():
            print(f"evaluate: --out {a.out} exists or is the cells file (history is never edited in place)",
                  file=sys.stderr)
            return 2
        check_output_dir(a.work, "--work")
        a.work.mkdir(parents=True, exist_ok=True)
        be = route.CliBackend(a.fymesher, a.work, samples=200_000, seed=1)
        cells_doc = json.loads(a.cells.read_text(encoding="utf-8"))

        def mesh_for(model: str, arm: str, budget: int) -> tuple[Path, Path | None]:
            cand = a.meshes / model / arm / f"b{budget}" / "candidate.glb"
            return CACHE / ALL_MODELS[model], (cand if cand.is_file() else None)

        doc, report = rescore_baseline(cells_doc, lambda ref, cand, name: be.score(ref, cand, name)[0], mesh_for,
                                       jobs=a.jobs, work=a.work)
        doc["provenance"] = (f"stored Blender 5.3.0 candidate meshes of FYM-B1 re-scored by `fymesher bench-score` "
                             f"(git {_git_short_sha() or 'unknown'}, samples {be.samples} seed {be.seed}) against the "
                             f"current reference meshes; rows without a candidate mesh are copied verbatim from {a.cells.name}")
        a.out.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        a.report.write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
        n = sum(1 for r in report["rows"] if r["rescored"])
        same = sum(1 for r in report["rows"] if r["identical"])
        print(f"evaluate: {n} Blender rows re-scored ({same} identical) -> {a.out}; verdict changes: "
              f"{report['changed_verdicts'] or 'none'}")
        for side in ("old", "new"):
            print(f"  {side}: {report['summary_heldout_vs_blender'][side]}")
        return 0

    if a.cmd == "add-props":
        if not a.fymesher or not Path(a.fymesher).is_file():
            print("evaluate: set --fymesher or $FYMESHER_BIN", file=sys.stderr)
            return 2
        check_output_dir(a.work, "--work")
        doc = json.loads(a.cells.read_text(encoding="utf-8"))
        meshes = None
        if a.models is not None:
            meshes = {m["id"]: m["cache_path"] for m in json.loads(a.models.read_text(encoding="utf-8"))["models"]}
        n = add_props(doc, route.CliBackend(a.fymesher, a.work), [k for k in a.keys.split(",") if k], meshes)
        a.cells.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"evaluate: {a.keys} merged into {n} cells of {a.cells}")
        return 0

    if a.cmd == "run-v2":
        check_output_dir(a.out, "--out")
        a.out.mkdir(parents=True, exist_ok=True)
        fit_cells = fit_tree.load_cells(a.cells_v1)
        eval_cells = fit_tree.load_cells(a.cells_v2)
        models = sorted({c["model"] for c in eval_cells})
        if a.live_pool is not None:
            live_doc = json.loads(a.live_pool.read_text(encoding="utf-8"))
            backend2: Any = ReplayBackend(live_doc, {str(CACHE / ALL_MODELS[m]): m for m in models})
            meas2 = {k: float(v["measure_s"]) for k, v in live_doc["cells"].items() if v.get("measure_s") is not None}
        else:
            if not a.fymesher or not Path(a.fymesher).is_file():
                print("evaluate: set --fymesher or $FYMESHER_BIN (or pass --live-pool)", file=sys.stderr)
                return 2
            work = a.out / "work"
            check_output_dir(work, "work dir")
            backend2, meas2 = CachedBackend(route.CliBackend(a.fymesher, work)), None
        _, rows = evaluate_transfer(fit_cells, eval_cells, backend2, a.out, measure_seconds_map=meas2)
        (a.out / "results_v2.json").write_text(
            json.dumps({
                "summary": summary_stats(rows),
                "summary_equal_face_2pct": equal_face_summary(rows, tol=0.02),
                "cells": rows,
            }, indent=1, default=str) + "\n",
            encoding="utf-8",
        )
        write_csv(rows, a.out / "results_v2.csv")
        (a.out / "results_v2.md").write_text(table(rows, title="SET v2 (tree fitted on set v1 only)"), encoding="utf-8")
        print(table(rows, title="SET v2 (tree fitted on set v1 only)"))
        return 0

    check_output_dir(a.out, "--out")
    a.out.mkdir(parents=True, exist_ok=True)
    cells = fit_tree.load_cells(a.cells)
    if a.blender_rows is not None:
        cells = apply_blender_rows(cells, json.loads(a.blender_rows.read_text(encoding="utf-8")))
    models = [m for m in a.models.split(",") if m] or sorted({c["model"] for c in cells})
    idxs = [int(i) for i in a.budget_idx.split(",") if i != ""]

    meas_map: dict[str, float] | None = None
    if a.live_pool is not None:
        live_doc = json.loads(a.live_pool.read_text(encoding="utf-8"))
        mesh_to_model = {str(CACHE / ALL_MODELS[m]): m for m in models}
        backend: Any = ReplayBackend(live_doc, mesh_to_model)
        meas_map = {k: float(v["measure_s"]) for k, v in live_doc["cells"].items() if v.get("measure_s") is not None}
    else:
        if not a.fymesher or not Path(a.fymesher).is_file():
            print("evaluate: set --fymesher or $FYMESHER_BIN (or pass --live-pool)", file=sys.stderr)
            return 2
        work = a.out / "work"
        check_output_dir(work, "work dir")
        backend = CachedBackend(route.CliBackend(a.fymesher, work))

    heldout_res, insample_res = evaluate_dataset(
        cells, models, idxs, backend, a.out, measure_seconds_map=meas_map
    )
    for tag, res in (("heldout", heldout_res), ("insample", insample_res)):
        (a.out / f"results_{tag}.json").write_text(
            json.dumps({"summary": summary_stats(res), "cells": res}, indent=1, default=str) + "\n",
            encoding="utf-8",
        )
        write_csv(res, a.out / f"results_{tag}.csv")
        (a.out / f"results_{tag}.md").write_text(table(res, title=tag.upper()), encoding="utf-8")
    print(table(heldout_res, title="HELD-OUT (LEAVE-ONE-MODEL-OUT)"))
    print(table(insample_res, title="IN-SAMPLE (ALL CELLS)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
