#!/usr/bin/env python3
"""Offline recipe tree-search experiment runner for FYM-M1.

Runs:
  Phase 0: Inspect CLI modules/recipes and verify plan_recipe agreement on sample candidates.
  Phase 1: Profile the 10 public FYM-B1 models and build pre-decimated proxy meshes.
  Phase 2: Evaluate anchor baselines and all compatible hand recipes (builtins + game + spec) on full & proxy.
  Phase 3: Run MCTS/UCT, Beam(4), Beam(8), and Random at equal evaluation budget (150 evals) per (model, budget).
  Phase 4: Re-evaluate top-K + stratified + suspicious candidates end-to-end on full meshes (200k samples).
  Phase 5: Leave-one-model-out (LOMO) transfer cross-evaluation across classes and nearest-property neighbours.

Safety & bounds:
  - At most 3 fymesher processes in parallel; every call under `nice -n 10 timeout -s KILL ... prlimit --as=12000000000`.
  - Read-only access to `~/.cache/fymesher-bench`; outputs only under `--out` (default `out/search_v01`).
  - Disk cache stops persisting new `.glb` files above 28 GB (< 30 GB hard cap).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

SEARCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = SEARCH_DIR.parents[1]
if str(SEARCH_DIR) not in sys.path:
    sys.path.insert(0, str(SEARCH_DIR))

from cache import (  # noqa: E402
    CliRecipeEvaluator,
    DiskPrefixCache,
    EvalRecord,
    MAX_PARALLEL_WORKERS,
    check_safe_out_dir,
    run_bounded_cli,
)
from recipe_mcts import BeamSearch, RandomSearch, SearchResult, UCTSearch  # noqa: E402
from reward import CellBaseline, evaluate_reward  # noqa: E402
from space import (  # noqa: E402
    Action,
    PriorTable,
    RecipePrefix,
    RegistryModel,
    build_fymesher_registry,
    freeze_dict,
    load_hand_priors_from_repo,
    verify_recipe_plan_with_cli,
)

BENCH_ROOT = Path.home() / ".cache" / "fymesher-bench"
DEFAULT_OUT_DIR = REPO_ROOT / "out" / "search_v01"


@dataclass(frozen=True)
class ModelEntry:
    id: str
    short: str
    cls: str
    rel_path: str
    budget_5pct: int
    budget_1pct: int
    az_deg: float = 35.0
    el_deg: float = 22.0
    rot_xyz_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def path(self, bench_root: Path = BENCH_ROOT) -> Path:
        return bench_root / self.rel_path

    def budgets(self) -> tuple[tuple[str, int], ...]:
        return (("5%", self.budget_5pct), ("1%", self.budget_1pct))


# Exact 10 public models from FYM-B1 (zero private models; all CC0 / CC-BY / CC-BY-SA / MIT)
B1_MODELS: tuple[ModelEntry, ...] = (
    ModelEntry(
        id="ph-portable-generator",
        short="generator",
        cls="hard-surface",
        rel_path="raw/ph-portable-generator/portable_generator_1k.gltf",
        budget_5pct=1321,
        budget_1pct=300,
        az_deg=38.0,
        el_deg=22.0,
    ),
    ModelEntry(
        id="crane-sdcc-building",
        short="building",
        cls="hard-surface",
        rel_path="raw/crane-sdcc-building/building.obj",
        budget_5pct=1975,
        budget_1pct=395,
        az_deg=35.0,
        el_deg=24.0,
    ),
    ModelEntry(
        id="ph-rusted-wheel-rim-01",
        short="wheel_rim",
        cls="hard-surface",
        rel_path="raw/ph-rusted-wheel-rim-01/rusted_wheel_rim_01_1k.gltf",
        budget_5pct=822,
        budget_1pct=300,
        az_deg=35.0,
        el_deg=20.0,
    ),
    ModelEntry(
        id="ph-dead-tree-trunk",
        short="tree_trunk",
        cls="photoscan",
        rel_path="raw/ph-dead-tree-trunk/dead_tree_trunk_1k.gltf",
        budget_5pct=5090,
        budget_1pct=1018,
        az_deg=32.0,
        el_deg=20.0,
    ),
    ModelEntry(
        id="si-helen-keller-bust",
        short="keller_bust",
        cls="photoscan",
        rel_path="raw/si-helen-keller-bust/HK_NPG_75_16-150k-4096.glb",
        budget_5pct=7500,
        budget_1pct=1500,
        az_deg=24.0,
        el_deg=14.0,
    ),
    ModelEntry(
        id="crane-blub",
        short="blub",
        cls="organic",
        rel_path="raw/crane-blub/blub_triangulated.obj",
        budget_5pct=710,
        budget_1pct=300,
        az_deg=42.0,
        el_deg=18.0,
    ),
    ModelEntry(
        id="arena-trellis-sweatshirt",
        short="sweatshirt",
        cls="organic",
        rel_path="raw/arena-trellis-sweatshirt/a_sweatshirt.glb",
        budget_5pct=2540,
        budget_1pct=508,
        az_deg=28.0,
        el_deg=16.0,
    ),
    ModelEntry(
        id="ph-anthurium-botany-01",
        short="anthurium",
        cls="thin-sheet",
        rel_path="raw/ph-anthurium-botany-01/anthurium_botany_01_1k.gltf",
        budget_5pct=3358,
        budget_1pct=672,
        az_deg=35.0,
        el_deg=24.0,
    ),
    ModelEntry(
        id="khr-flight-helmet",
        short="flight_helmet",
        cls="multi-part-hidden",
        rel_path="raw/khr-flight-helmet/FlightHelmet.gltf",
        budget_5pct=4736,
        budget_1pct=947,
        az_deg=32.0,
        el_deg=18.0,
    ),
    ModelEntry(
        id="t10k-1483721-gopro-longboard-clamp",
        short="gopro_clamp",
        cls="cad",
        rel_path="converted/t10k-1483721-gopro-longboard-clamp.obj",
        budget_5pct=2372,
        budget_1pct=474,
        az_deg=38.0,
        el_deg=28.0,
        rot_xyz_deg=(-90.0, 0.0, 0.0),
    ),
)


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", file=sys.stderr, flush=True)


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _proxy_target_faces(input_tris: int, max_budget: int) -> int:
    if input_tris > 45_000:
        tgt = min(35_000, max(int(round(0.35 * input_tris)), 15_000))
    elif input_tris > 20_000:
        tgt = int(round(0.50 * input_tris))
    else:
        tgt = int(round(0.60 * input_tris))
    # Always keep proxy comfortably above the largest search budget
    tgt = max(tgt, min(input_tris - 1, max(4 * max_budget, 6_000)))
    return min(tgt, max(input_tris - 1, 100))


def profile_mesh(fymesher_bin: str, mesh_path: Path) -> dict[str, Any]:
    rc_i, out_i, err_i, wi = run_bounded_cli([fymesher_bin, "info", str(mesh_path)], timeout_s=180)
    if rc_i != 0:
        raise RuntimeError(f"fymesher info failed on {mesh_path}: rc={rc_i} {err_i[-300:]}")
    info = json.loads(out_i)

    rc_v, out_v, err_v, wv = run_bounded_cli([fymesher_bin, "visibility", str(mesh_path), "--dirs", "64"], timeout_s=180)
    if rc_v != 0:
        raise RuntimeError(f"fymesher visibility failed on {mesh_path}: rc={rc_v} {err_v[-300:]}")
    vis = json.loads(out_v)

    rc_f, out_f, err_f, wf = run_bounded_cli(
        [fymesher_bin, "features", str(mesh_path), "--mode", "dihedral", "--angle", "35"], timeout_s=180
    )
    feat = json.loads(out_f) if rc_f == 0 else {}

    topo = info.get("topology") or {}
    qual = info.get("quality") or {}
    hs = vis.get("hidden_share") or {}
    hid0 = (hs.get("hidden") or [{}])[0]

    tris = int(topo.get("faces", info.get("faces", 0)))
    verts = int(topo.get("vertices", info.get("vertices", 0)))
    edges = int(topo.get("edges", max(1, (tris * 3) // 2)))
    bnd = int(topo.get("boundary_edges", 0))
    nm = int(topo.get("nonmanifold_edges", 0))
    incons = int(topo.get("inconsistent_edges", 0))
    closed = bool(topo.get("closed_manifold", False))
    diag = float(info.get("bbox_diag", qual.get("bbox_diag", 1.0)))
    area = float(info.get("area", qual.get("area", 0.0)))
    area_rel = area / max(diag * diag, 1e-12)
    f_edges = int(feat.get("feature_edges", 0))

    return {
        "mesh": str(mesh_path),
        "tris": tris,
        "verts": verts,
        "edges": edges,
        "components": int(topo.get("components", 1)),
        "boundary_edges": bnd,
        "boundary_edge_share": round(bnd / max(edges, 1), 6),
        "nonmanifold_edges": nm,
        "inconsistent_edges": incons,
        "manifold": (nm == 0 and incons == 0),
        "watertight": closed,
        "euler": topo.get("euler"),
        "bbox_diag": diag,
        "area": area,
        "area_rel": area_rel,
        "min_angle_deg": float(qual.get("min_angle_deg", 0.0)),
        "hidden_area_share": float(hid0.get("area_share", 0.0)),
        "hidden_tri_share": float(hid0.get("count_share", 0.0)),
        "crease_35_edges": f_edges,
        "crease_35_share": round(f_edges / max(edges, 1), 6),
        "profile_wall_s": round(wi + wv + wf, 3),
    }


def ensure_profile_and_proxy(
    fymesher_bin: str,
    model: ModelEntry,
    out_dir: Path,
    tmp_root: Path,
) -> dict[str, Any]:
    prof_path = out_dir / "profiles" / f"{model.id}.json"
    proxy_glb = out_dir / "proxies" / f"{model.id}.glb"
    if prof_path.is_file() and proxy_glb.is_file():
        data = json.loads(prof_path.read_text(encoding="utf-8"))
        if data.get("proxy", {}).get("tris", 0) > 0:
            return data

    mesh_path = model.path()
    if not mesh_path.is_file():
        raise FileNotFoundError(f"missing public bench mesh: {mesh_path}")

    _log(f"Phase 1: profiling {model.id} ({mesh_path.name})")
    full_prof = profile_mesh(fymesher_bin, mesh_path)

    proxy_target = _proxy_target_faces(full_prof["tris"], max(model.budget_5pct, model.budget_1pct))
    proxy_glb.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(tmp_root), prefix="fym_proxy_") as td:
        td_p = Path(td)
        rec_p = td_p / "proxy.json"
        rec_out = td_p / "out"
        rec = {
            "recipe": 1,
            "id": f"proxy-{model.short}",
            "doc": "Gentle crease-preserving QEM proxy for fast rollouts",
            "budget": {"tris": proxy_target, "tolerance": 1.05},
            "load": {"weld": {"mode": "exact"}},
            "steps": [
                {
                    "do": "run",
                    "id": "dec",
                    "module": "decimate.qem",
                    "params": {
                        "target_faces": "$budget.tris",
                        "crease_deg": 35.0,
                        "crease_weight": 25.0,
                        "max_normal_turn_deg": 60.0,
                        "min_angle_deg": 0.0,
                    },
                },
                {"do": "save", "id": "out", "path": "proxy.glb", "what": "surface"},
            ],
        }
        rec_p.write_text(json.dumps(rec), encoding="utf-8")
        rc, _so, se, wall_p = run_bounded_cli(
            [fymesher_bin, "run", str(rec_p), str(mesh_path), "-o", str(rec_out)],
            timeout_s=300,
        )
        gen_glb = rec_out / "proxy.glb"
        if rc != 0 or not gen_glb.is_file():
            raise RuntimeError(f"proxy build failed for {model.id}: rc={rc} {se[-300:]}")
        tmp_dst = proxy_glb.with_suffix(".glb.part")
        tmp_dst.write_bytes(gen_glb.read_bytes())
        os.replace(tmp_dst, proxy_glb)

    proxy_prof = profile_mesh(fymesher_bin, proxy_glb)
    proxy_prof["target_faces"] = proxy_target
    proxy_prof["build_wall_s"] = round(wall_p, 3)

    data = {
        "id": model.id,
        "short": model.short,
        "class": model.cls,
        "rel_path": model.rel_path,
        "budgets": {"5%": model.budget_5pct, "1%": model.budget_1pct},
        "full": full_prof,
        "proxy": proxy_prof,
    }
    _write_json(prof_path, data)
    _log(
        f"  {model.short}: full={full_prof['tris']:,}t (comp={full_prof['components']}, bnd={full_prof['boundary_edges']}, "
        f"hid={full_prof['hidden_area_share']:.1%}) -> proxy={proxy_prof['tris']:,}t ({wall_p:.2f}s)"
    )
    return data


def _anchor_prefixes(registry: RegistryModel) -> list[tuple[str, RecipePrefix]]:
    """Ordered default anchors used to establish deterministic CellBaseline scales & guard thresholds."""
    return [
        (
            "builtin:decimate",
            RecipePrefix(
                steps=(
                    Action(
                        kind="step",
                        module="decimate.qem",
                        params=freeze_dict(
                            {
                                "crease_deg": 35.0,
                                "crease_weight": 100.0,
                                "max_normal_turn_deg": 60.0,
                                "min_angle_deg": 0.0,
                            }
                        ),
                        target_mode="budget",
                    ),
                )
            ),
        ),
        (
            "builtin:decimate-vis",
            RecipePrefix(
                steps=(
                    Action(kind="step", module="analysis.visibility", params=freeze_dict({"dirs": 64}), target_mode="none"),
                    Action(
                        kind="step",
                        module="decimate.qem_vis",
                        params=freeze_dict(
                            {
                                "w_floor": 0.125,
                                "vis_low": 0.02,
                                "vis_high": 0.25,
                                "crease_deg": 35.0,
                                "crease_weight": 100.0,
                                "max_normal_turn_deg": 60.0,
                                "min_angle_deg": 0.0,
                            }
                        ),
                        target_mode="budget",
                    ),
                )
            ),
        ),
        (
            "game:qem_zero_crease",
            RecipePrefix(
                steps=(
                    Action(
                        kind="step",
                        module="decimate.qem",
                        params=freeze_dict(
                            {
                                "crease_deg": 60.0,
                                "crease_weight": 0.5,
                                "max_normal_turn_deg": 90.0,
                                "min_angle_deg": 0.0,
                            }
                        ),
                        target_mode="budget",
                    ),
                )
            ),
        ),
        (
            "builtin:remesh-budget",
            RecipePrefix(
                steps=(
                    Action(
                        kind="step",
                        module="remesh.tri",
                        # Same params as the CLI builtin (crates/fymesher-core/recipes/remesh_budget.json).
                        params=freeze_dict(
                            {
                                "iterations": 8,
                                "feature_angle": 40.0,
                                "features": "dihedral",
                                "budget_iterations": 5,
                                "guarded": True,
                                "smoothing": 0.5,
                                "max_normal_turn_deg": 60.0,
                                "min_angle_deg": 5.0,
                                "repair_input": True,
                                "qem_trim": True,
                            }
                        ),
                        target_mode="budget",
                    ),
                )
            ),
        ),
    ]


def _opt_float(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _opt_int(v: Any) -> int | None:
    f = _opt_float(v)
    return int(f) if f is not None and f.is_integer() else None


_ANCHOR_FINITE_GUARD_KEYS = (
    "hidden_area_share",
    "hidden_tri_share",
    "boundary_edges",
    "sliver_area_share",
    "normal_dev_vis_p95_deg",
    "back_facing_vis_share",
    "bake_wrong_share",
    "sliver_tri_share",
)


def _anchor_metrics_usable(m: Mapping[str, Any], *, budget: int) -> bool:
    """True iff an anchor's metrics are finite, within budget, and do not delete surface/components."""
    t_out = _opt_float(m.get("tris_out"))
    mv = _opt_float(m.get("mean_vis"))
    hv = _opt_float(m.get("haus_vis"))
    nd = _opt_float(m.get("normal_dev_vis_deg"))
    if t_out is None or not (0.50 * budget <= t_out <= 1.05 * budget):
        return False
    if mv is None or mv < 0.0 or hv is None or hv < 0.0 or nd is None or not (0.0 <= nd <= 180.0):
        return False
    if "area_ratio" in m and m["area_ratio"] is not None:
        ar = _opt_float(m["area_ratio"])
        if ar is None or ar < 0.40:
            return False
    if "component_coverage" in m and m["component_coverage"] is not None:
        cov = _opt_float(m["component_coverage"])
        if cov is None or cov < 0.70:
            return False
    for k in _ANCHOR_FINITE_GUARD_KEYS:
        if k in m and m[k] is not None and _opt_float(m[k]) is None:
            return False
    return True


def build_cell_baseline(
    *,
    fymesher_bin: str,
    registry: RegistryModel,
    model: ModelEntry,
    budget: int,
    prof: Mapping[str, Any],
    mesh_path: Path,
    input_id: str,
    cache: DiskPrefixCache,
    tmp_root: Path,
    score_samples: int,
    max_workers: int,
) -> tuple[CellBaseline, dict[str, EvalRecord]]:
    """Run anchor baselines to establish deterministic mv_ref, hv_ref, and guard thresholds for one (mesh, budget)."""
    # Temporary permissive baseline purely to collect raw bench-score metrics on the anchors
    probe_base = CellBaseline(
        model_id=model.id,
        budget=budget,
        input_tris=int(prof["tris"]),
        input_manifold=bool(prof["manifold"]),
        input_watertight=bool(prof["watertight"]),
        input_boundary_edges=int(prof["boundary_edges"]),
        input_components=int(prof["components"]),
        input_hidden_area_share=float(prof["hidden_area_share"]),
        input_area_rel=float(prof["area_rel"]),
        mv_ref=0.005,
        hv_ref=0.05,
        guard_hidden_area=1.0,
        guard_hidden_tri=1.0,
        guard_boundary_edges=10_000_000,
        guard_sliver_area=1.0,
        guard_normal_dev=180.0,
        guard_source="probe",
    )
    ev = CliRecipeEvaluator(
        fymesher_bin=fymesher_bin,
        registry=registry,
        baseline=probe_base,
        input_mesh=mesh_path,
        score_ref_mesh=mesh_path,
        input_id=input_id,
        cache=cache,
        tmp_root=tmp_root,
        score_samples=score_samples,
        max_workers=max_workers,
        use_prefix_cache=False,
    )
    anchors = _anchor_prefixes(registry)
    recs = ev.evaluate_batch([p for _, p in anchors])
    anchor_map = {name: rec for (name, _), rec in zip(anchors, recs)}

    # Pick first anchor that ran cleanly, hit within 1.05 * budget (and >= 0.50 * budget),
    # and did not itself catastrophically delete area or components.
    chosen_name = "input_fallback"
    chosen_m: Mapping[str, Any] | None = None
    for name, _ in anchors:
        rec = anchor_map[name]
        m = rec.metrics
        if rec.rc == 0 and rec.status == "ok" and _anchor_metrics_usable(m, budget=budget):
            chosen_name = name
            chosen_m = m
            break

    if chosen_m is not None:
        mv_ref = max(_opt_float(chosen_m.get("mean_vis")) or 0.0, 1e-5)
        hv_ref = max(_opt_float(chosen_m.get("haus_vis")) or 0.0, 1e-4)
        g_ha = _opt_float(chosen_m.get("hidden_area_share"))
        g_ha = float(prof["hidden_area_share"]) if g_ha is None else g_ha
        g_ht = _opt_float(chosen_m.get("hidden_tri_share"))
        g_ht = float(prof["hidden_tri_share"]) if g_ht is None else g_ht
        g_be = _opt_int(chosen_m.get("boundary_edges"))
        g_be = int(prof["boundary_edges"]) if g_be is None else g_be
        g_sl = _opt_float(chosen_m.get("sliver_area_share"))
        g_sl = 0.05 if g_sl is None else g_sl
        g_nd = _opt_float(chosen_m.get("normal_dev_vis_deg"))
        g_nd = 30.0 if g_nd is None else g_nd
        g_p95 = _opt_float(chosen_m.get("normal_dev_vis_p95_deg"))
        g_p95 = 60.0 if g_p95 is None else g_p95
        g_bf = _opt_float(chosen_m.get("back_facing_vis_share"))
        g_bf = 0.0 if g_bf is None else g_bf
        g_bw = _opt_float(chosen_m.get("bake_wrong_share"))
        g_bw = 0.0 if g_bw is None else g_bw
        g_slt = _opt_float(chosen_m.get("sliver_tri_share"))
        g_slt = 0.05 if g_slt is None else g_slt
        g_ar = _opt_float(chosen_m.get("area_ratio"))
        g_ar = 1.0 if g_ar is None else g_ar
        g_cov = _opt_float(chosen_m.get("component_coverage"))
        g_cov = 1.0 if g_cov is None else g_cov
        g_cmp = {
            "guard_t2c_mean_vis": _opt_float(chosen_m.get("t2c_mean_vis")),
            "guard_haus_vis": _opt_float(chosen_m.get("haus_vis")),
            "guard_sil_iou_min": _opt_float(chosen_m.get("sil_iou_min")),
            "guard_sil_contour_px_max": _opt_float(chosen_m.get("sil_contour_px_max")),
            "guard_components_out": _opt_int(chosen_m.get("components_out")),
            "guard_pinch_vertices": _opt_int(chosen_m.get("pinch_vertices")),
        }
    else:
        # Fallback if all anchors stalled or deleted surface (still deterministic from input stats)
        mv_ref = 0.005
        hv_ref = 0.05
        g_ha = float(prof["hidden_area_share"])
        g_ht = float(prof["hidden_tri_share"])
        g_be = int(prof["boundary_edges"])
        g_sl = 0.05
        g_nd = 65.0
        g_p95 = 45.0
        g_bf = 0.0
        g_bw = 0.0
        g_slt = 0.05
        g_ar = 1.0
        g_cov = 1.0
        g_cmp = {}

    # Ensure manifoldness check matches bench-score's own input check (nonmanifold_edges == 0)
    base = CellBaseline(
        model_id=model.id,
        budget=budget,
        input_tris=int(prof["tris"]),
        input_manifold=bool(prof["manifold"]),
        input_watertight=bool(prof["watertight"]),
        input_boundary_edges=int(prof["boundary_edges"]),
        input_components=int(prof["components"]),
        input_hidden_area_share=float(prof["hidden_area_share"]),
        input_area_rel=float(prof["area_rel"]),
        mv_ref=mv_ref,
        hv_ref=hv_ref,
        guard_hidden_area=g_ha,
        guard_hidden_tri=g_ht,
        guard_boundary_edges=g_be,
        guard_sliver_area=g_sl,
        guard_normal_dev=g_nd,
        guard_source=chosen_name,
        guard_normal_dev_p95=g_p95,
        guard_back_facing_vis=g_bf,
        guard_bake_wrong=g_bw,
        guard_sliver_tri=g_slt,
        guard_area_ratio=g_ar,
        guard_component_coverage=g_cov,
        **g_cmp,
    )
    # Re-score anchor records against final CellBaseline
    final_anchors: dict[str, EvalRecord] = {}
    for name, rec in anchor_map.items():
        rec.reward_result = evaluate_reward(rec.metrics, base)
        final_anchors[name] = rec
    return base, final_anchors


def _spearman_rank_corr(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    n = len(xs)
    if n < 3:
        return None

    def _ranks(vals: Sequence[float]) -> list[float]:
        order = sorted(range(n), key=lambda i: vals[i])
        ranks = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg_r = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                ranks[order[k]] = avg_r
            i = j + 1
        return ranks

    rx = _ranks(xs)
    ry = _ranks(ys)
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx <= 1e-12 or dy <= 1e-12:
        return None
    return round(num / (dx * dy), 4)


def _kendall_tau(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    n = len(xs)
    if n < 3:
        return None
    conc = 0
    disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[i] - xs[j]
            dy = ys[i] - ys[j]
            if dx == 0.0 or dy == 0.0:
                continue
            if (dx > 0 and dy > 0) or (dx < 0 and dy < 0):
                conc += 1
            else:
                disc += 1
    tot = conc + disc
    if tot == 0:
        return None
    return round((conc - disc) / tot, 4)


def run_cell(
    *,
    fymesher_bin: str,
    registry: RegistryModel,
    model: ModelEntry,
    budget_label: str,
    budget_tris: int,
    profile_data: Mapping[str, Any],
    out_dir: Path,
    cache: DiskPrefixCache,
    tmp_root: Path,
    eval_budget: int,
    max_workers: int,
    proxy_samples: int,
    full_samples: int,
    seed: int,
    resume: bool,
) -> dict[str, Any]:
    cell_id = f"{model.short}_{budget_label.replace('%', 'pct')}"
    cell_path = out_dir / "cells" / f"{cell_id}.json"
    if resume and cell_path.is_file():
        _log(f"Resume: loading completed cell {cell_id}")
        return json.loads(cell_path.read_text(encoding="utf-8"))

    t_cell0 = time.monotonic()
    full_mesh = model.path()
    proxy_mesh = out_dir / "proxies" / f"{model.id}.glb"
    full_prof = profile_data["full"]
    proxy_prof = profile_data["proxy"]

    # Skip heavy quad.route_a above 3500 tris during 150-eval proxy search (R4a timed out > 6k;
    # 17/20 cells incl. ALL 10 1% budgets and 7/10 5% budgets still search quad.route_a freely!)
    allow_quad = budget_tris <= 3500

    _log(f"=== Cell {cell_id}: {model.id} ({model.cls}) @ {budget_tris} tris ({budget_label}) ===")

    # Load hand priors (builtins + recipes/game + recipes/spec)
    priors, hand_list = load_hand_priors_from_repo(
        registry,
        repo_root=REPO_ROOT,
        include_git_branches=True,
        max_quad_budget=5500,
        budget_tris=budget_tris,
    )

    # Phase 2a: Anchor baselines on FULL and PROXY
    full_base, _full_anchors = build_cell_baseline(
        fymesher_bin=fymesher_bin,
        registry=registry,
        model=model,
        budget=budget_tris,
        prof=full_prof,
        mesh_path=full_mesh,
        input_id=f"full:{model.id}",
        cache=cache,
        tmp_root=tmp_root,
        score_samples=full_samples,
        max_workers=max_workers,
    )
    proxy_base, _proxy_anchors = build_cell_baseline(
        fymesher_bin=fymesher_bin,
        registry=registry,
        model=model,
        budget=budget_tris,
        prof=proxy_prof,
        mesh_path=proxy_mesh,
        input_id=f"proxy:{model.id}",
        cache=cache,
        tmp_root=tmp_root,
        score_samples=proxy_samples,
        max_workers=max_workers,
    )
    _log(
        f"  Baselines: full_anchor={full_base.guard_source} (mv_ref={full_base.mv_ref:.5f}, nd_lim={full_base.normal_dev_limit():.1f}deg) | "
        f"proxy_anchor={proxy_base.guard_source} (mv_ref={proxy_base.mv_ref:.5f})"
    )

    # Full-mesh end-to-end evaluator (no intermediate .glb hops; 200k samples)
    full_eval = CliRecipeEvaluator(
        fymesher_bin=fymesher_bin,
        registry=registry,
        baseline=full_base,
        input_mesh=full_mesh,
        score_ref_mesh=full_mesh,
        input_id=f"full:{model.id}",
        cache=cache,
        tmp_root=tmp_root,
        score_samples=full_samples,
        run_timeout_s=180,
        quad_timeout_s=45,
        score_timeout_s=240,
        max_workers=max_workers,
        use_prefix_cache=False,
        save_final_mesh_in_cache=True,
    )

    # Proxy evaluator (prefix caching ON; 40k samples)
    proxy_eval = CliRecipeEvaluator(
        fymesher_bin=fymesher_bin,
        registry=registry,
        baseline=proxy_base,
        input_mesh=proxy_mesh,
        score_ref_mesh=proxy_mesh,
        input_id=f"proxy:{model.id}",
        cache=cache,
        tmp_root=tmp_root,
        score_samples=proxy_samples,
        run_timeout_s=90,
        quad_timeout_s=25,
        score_timeout_s=120,
        max_workers=max_workers,
        use_prefix_cache=True,
        save_final_mesh_in_cache=True,
    )

    # Phase 2b: Evaluate ALL compatible hand recipes end-to-end on FULL mesh (and non-quad hand recipes on proxy)
    hand_prefixes = [pref for _grp, _rid, _doc, pref in hand_list]
    hand_full_recs = full_eval.evaluate_batch(hand_prefixes)
    hand_proxy_map: dict[str, EvalRecord] = {}
    proxy_hand_todo = [
        pref
        for pref in hand_prefixes
        if not any(s.module == "quad.route_a" for s in pref.steps)
    ]
    for p_rec in proxy_eval.evaluate_batch(proxy_hand_todo):
        hand_proxy_map[p_rec.prefix_hash] = p_rec
    hand_rows: list[dict[str, Any]] = []
    best_hand_rec: EvalRecord | None = None
    best_hand_id = ""
    best_hand_group = ""
    hand_by_hash: dict[str, tuple[str, str]] = {}
    for (grp, rid, _doc, pref), f_rec in zip(hand_list, hand_full_recs):
        hand_by_hash[pref.prefix_hash()] = (grp, rid)
        p_rec = hand_proxy_map.get(f_rec.prefix_hash)
        row = {
            "group": grp,
            "recipe_id": rid,
            "prefix_hash": f_rec.prefix_hash,
            "prefix_signature": pref.signature(),
            "full": f_rec.to_json_dict(),
            "proxy_reward": round(p_rec.reward_result.reward, 6) if p_rec is not None else None,
        }
        hand_rows.append(row)
        if best_hand_rec is None or f_rec.reward_result.reward > best_hand_rec.reward_result.reward:
            best_hand_rec = f_rec
            best_hand_id = rid
            best_hand_group = grp

    _log(
        f"  Hand recipes ({len(hand_rows)}): best={best_hand_id} ({best_hand_group}) "
        f"full_R={best_hand_rec.reward_result.reward:.4f} (mv={best_hand_rec.metrics.get('mean_vis')}, "
        f"pass={best_hand_rec.reward_result.passed_guards})"
        if best_hand_rec
        else "  Hand recipes: none"
    )

    # Phase 3: Run all 4 search engines on PROXY at equal evaluation budget (150 evals)
    engines: list[tuple[str, Any]] = [
        (
            "mcts_uct",
            UCTSearch(
                registry,
                priors=priors,
                max_depth=6,
                exploration_c=0.20,
                pw_k0=3,
                pw_c=1.5,
                pw_alpha=0.5,
                allow_intermediate=True,
                allow_polish=True,
                allow_quad=allow_quad,
                batch_size=max_workers,
                seed=seed,
            ),
        ),
        (
            "beam_w4",
            BeamSearch(
                registry,
                width=4,
                priors=priors,
                max_depth=6,
                allow_intermediate=True,
                allow_polish=True,
                allow_quad=allow_quad,
                batch_size=max_workers,
                seed=seed,
            ),
        ),
        (
            "beam_w8",
            BeamSearch(
                registry,
                width=8,
                priors=priors,
                max_depth=6,
                allow_intermediate=True,
                allow_polish=True,
                allow_quad=allow_quad,
                batch_size=max_workers,
                seed=seed,
            ),
        ),
        (
            "random",
            RandomSearch(
                registry,
                max_depth=6,
                allow_intermediate=True,
                allow_polish=True,
                allow_quad=allow_quad,
                batch_size=max_workers,
                seed=seed,
            ),
        ),
    ]

    engine_results: dict[str, SearchResult] = {}
    for ename, eng in engines:
        te0 = time.monotonic()
        res = eng.run(proxy_eval, budget_evals=eval_budget)
        engine_results[ename] = res
        te_wall = time.monotonic() - te0
        br = res.best_record
        _log(
            f"  Engine {ename:8s}: evals={res.n_evals:3d} proxy_R={br.reward_result.reward if br else 0:.4f} "
            f"to_best={res.evals_to_best:3d} own_wall={res.own_total_wall_s:.1f}s "
            f"saved={res.own_saved_wall_s:.1f}s ({res.own_prefix_hits} hits) [real={te_wall:.1f}s]"
        )

    # Phase 4: Promote top-K + stratified + suspicious candidates to FULL mesh (200k samples, end-to-end!)
    promo_map: dict[str, tuple[RecipePrefix, EvalRecord, list[str]]] = {}

    def _add_promo(rec: EvalRecord, tag: str) -> None:
        h = rec.prefix_hash
        if h not in promo_map:
            promo_map[h] = (rec.prefix, rec, [tag])
        elif tag not in promo_map[h][2]:
            promo_map[h][2].append(tag)

    for ename, k_top in (("mcts_uct", 12), ("beam_w4", 6), ("beam_w8", 6), ("random", 5)):
        recs_sorted = sorted(
            engine_results[ename].all_records,
            key=lambda r: (r.reward_result.reward, r.reward_result.raw_reward),
            reverse=True,
        )
        for rank_i, rec in enumerate(recs_sorted[:k_top]):
            _add_promo(rec, f"{ename}:top{rank_i + 1}")

    # Stratified samples across MCTS guard-passing proxy ranks for unbiased proxy-vs-full rank correlation
    mcts_passing = sorted(
        [r for r in engine_results["mcts_uct"].all_records if r.reward_result.passed_guards],
        key=lambda r: r.reward_result.reward,
        reverse=True,
    )
    if len(mcts_passing) > 12:
        step = max(1, (len(mcts_passing) - 12) // 6)
        for idx in range(12, len(mcts_passing), step):
            _add_promo(mcts_passing[idx], f"mcts_strat:{idx}")

    # Also promote top 4 most suspicious guard-passing proxy candidates across all engines
    all_proxy_by_hash: dict[str, EvalRecord] = {}
    for res in engine_results.values():
        for rec in res.all_records:
            all_proxy_by_hash.setdefault(rec.prefix_hash, rec)
    susp_sorted = sorted(
        [r for r in all_proxy_by_hash.values() if r.reward_result.passed_guards and r.reward_result.suspicion_score > 0.2],
        key=lambda r: r.reward_result.suspicion_score,
        reverse=True,
    )
    for idx, rec in enumerate(susp_sorted[:4]):
        _add_promo(rec, f"suspicious:{idx + 1}")

    promo_items = list(promo_map.values())
    promo_full_recs = full_eval.evaluate_batch([p for p, _pr, _tags in promo_items])
    full_by_hash: dict[str, EvalRecord] = {f_rec.prefix_hash: f_rec for f_rec in hand_full_recs}
    for (_p, _pr, _tags), f_rec in zip(promo_items, promo_full_recs):
        full_by_hash[f_rec.prefix_hash] = f_rec

    # Compute proxy-vs-full rank correlation over ALL paired (proxy, full) candidates (hand + promoted)
    paired_proxy_r: list[float] = []
    paired_full_r: list[float] = []
    paired_proxy_passing_r: list[float] = []
    paired_full_passing_r: list[float] = []
    paired_seen: set[str] = set()

    hand_pairs = [
        (hand_proxy_map[f_rec.prefix_hash], f_rec)
        for f_rec in hand_full_recs
        if f_rec.prefix_hash in hand_proxy_map
    ]
    for p_rec, f_rec in hand_pairs + [
        (pr, fr) for (_p, pr, _tags), fr in zip(promo_items, promo_full_recs)
    ]:
        if p_rec.prefix_hash in paired_seen:
            continue
        paired_seen.add(p_rec.prefix_hash)
        paired_proxy_r.append(p_rec.reward_result.reward)
        paired_full_r.append(f_rec.reward_result.reward)
        if p_rec.reward_result.passed_guards and f_rec.reward_result.passed_guards:
            paired_proxy_passing_r.append(p_rec.reward_result.reward)
            paired_full_passing_r.append(f_rec.reward_result.reward)

    spearman_all = _spearman_rank_corr(paired_proxy_r, paired_full_r)
    kendall_all = _kendall_tau(paired_proxy_r, paired_full_r)
    spearman_pass = _spearman_rank_corr(paired_proxy_passing_r, paired_full_passing_r)
    kendall_pass = _kendall_tau(paired_proxy_passing_r, paired_full_passing_r)

    # Determine each engine's best full-verified reward (among its top-K promoted candidates!)
    engine_summaries: dict[str, Any] = {}
    for ename, res in engine_results.items():
        s = res.summary_dict()
        # Top-1 proxy pick evaluated on full mesh
        top1_h = res.best_record.prefix_hash if res.best_record else ""
        top1_full = full_by_hash.get(top1_h)
        # Best among top-5 / top-K proxy picks promoted to full mesh
        ordered_unique: list[EvalRecord] = []
        seen_u: set[str] = set()
        for r in sorted(res.all_records, key=lambda x: x.reward_result.reward, reverse=True):
            if r.prefix_hash not in seen_u:
                seen_u.add(r.prefix_hash)
                ordered_unique.append(r)
        top5_full = [full_by_hash[r.prefix_hash] for r in ordered_unique[:5] if r.prefix_hash in full_by_hash]
        top_all_full = [full_by_hash[r.prefix_hash] for r in ordered_unique if r.prefix_hash in full_by_hash]
        best_top5 = max(top5_full, key=lambda r: r.reward_result.reward) if top5_full else None
        best_full = max(top_all_full, key=lambda r: r.reward_result.reward) if top_all_full else None

        s["top1_proxy_full_reward"] = round(top1_full.reward_result.reward, 6) if top1_full else 0.0
        s["top5_promoted_full_reward"] = round(best_top5.reward_result.reward, 6) if best_top5 else 0.0
        s["best_full_reward"] = round(best_full.reward_result.reward, 6) if best_full else 0.0
        s["best_full_prefix_hash"] = best_full.prefix_hash if best_full else ""
        s["best_full_signature"] = best_full.prefix.signature() if best_full else ""
        s["best_full_metrics"] = best_full.metrics if best_full else {}
        s["best_full_record"] = best_full.to_json_dict() if best_full else None
        # Save compact anytime trace (for online 60s / 10min cost model!)
        s["trace"] = [
            {
                "eval_idx": tp.eval_idx,
                "prefix_hash": tp.prefix_hash,
                "proxy_reward": round(tp.reward, 5),
                "best_proxy_reward": round(tp.best_reward, 5),
                "best_prefix_hash": tp.best_prefix_hash,
                "own_wall_s": round(tp.own_wall_s, 3),
                "unshared_wall_s": round(tp.unshared_wall_s, 3),
                "prefix_hit": tp.prefix_hit,
                "saved_wall_s": round(tp.saved_wall_s, 3),
                "full_reward": round(full_by_hash[tp.prefix_hash].reward_result.reward, 5)
                if tp.prefix_hash in full_by_hash
                else None,
            }
            for tp in res.trace
        ]
        engine_summaries[ename] = s

    # Best overall found candidate (across search engines, excluding exact hand duplicates if noted, plus overall best!)
    search_only_full = [
        f_rec
        for (_p, _pr, _tags), f_rec in zip(promo_items, promo_full_recs)
    ]
    best_found_rec = max(search_only_full, key=lambda r: r.reward_result.reward) if search_only_full else None
    novel_full = [r for r in search_only_full if r.prefix_hash not in hand_by_hash]
    best_novel_rec = max(novel_full, key=lambda r: r.reward_result.reward) if novel_full else None

    _log(
        f"  FULL verified: best_hand={best_hand_id} R={best_hand_rec.reward_result.reward if best_hand_rec else 0:.4f} | "
        f"best_found R={best_found_rec.reward_result.reward if best_found_rec else 0:.4f} "
        f"(novel={best_found_rec.prefix_hash not in hand_by_hash if best_found_rec else False}) | "
        f"proxy-full rho={spearman_all} (pass rho={spearman_pass}, n={len(paired_proxy_r)}) | "
        f"cell_wall={time.monotonic() - t_cell0:.1f}s"
    )

    cell_doc = {
        "cell_id": cell_id,
        "model_id": model.id,
        "short": model.short,
        "class": model.cls,
        "budget_label": budget_label,
        "budget_tris": budget_tris,
        "allow_quad": allow_quad,
        "eval_budget": eval_budget,
        "proxy_samples": proxy_samples,
        "full_samples": full_samples,
        "full_baseline": full_base.to_dict(),
        "proxy_baseline": proxy_base.to_dict(),
        "proxy_vs_full": {
            "n_paired": len(paired_proxy_r),
            "n_both_pass": len(paired_proxy_passing_r),
            "spearman_all": spearman_all,
            "kendall_all": kendall_all,
            "spearman_pass": spearman_pass,
            "kendall_pass": kendall_pass,
        },
        "best_hand": {
            "group": best_hand_group,
            "recipe_id": best_hand_id,
            "record": best_hand_rec.to_json_dict() if best_hand_rec else None,
        },
        "best_found": {
            "is_novel": bool(best_found_rec and best_found_rec.prefix_hash not in hand_by_hash),
            "matched_hand": hand_by_hash.get(best_found_rec.prefix_hash) if best_found_rec else None,
            "record": best_found_rec.to_json_dict() if best_found_rec else None,
        },
        "best_novel": {
            "record": best_novel_rec.to_json_dict() if best_novel_rec else None,
        },
        "hand_recipes": hand_rows,
        "engines": engine_summaries,
        "promoted_full": [
            {
                "tags": tags,
                "is_hand": f_rec.prefix_hash in hand_by_hash,
                "matched_hand": hand_by_hash.get(f_rec.prefix_hash),
                "proxy_reward": round(p_rec.reward_result.reward, 6),
                "proxy_passed": p_rec.reward_result.passed_guards,
                "full": f_rec.to_json_dict(),
            }
            for (_p, p_rec, tags), f_rec in zip(promo_items, promo_full_recs)
        ],
        "cache_bytes": cache.approx_bytes,
        "cache_limit_reached": cache.limit_reached,
        "cell_wall_s": round(time.monotonic() - t_cell0, 2),
    }
    _write_json(cell_path, cell_doc)
    return cell_doc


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


def run_lomo_transfer(
    *,
    fymesher_bin: str,
    registry: RegistryModel,
    cells: list[dict[str, Any]],
    profiles: Mapping[str, dict[str, Any]],
    out_dir: Path,
    cache: DiskPrefixCache,
    tmp_root: Path,
    full_samples: int,
    max_workers: int,
) -> dict[str, Any]:
    """Phase 5: Leave-one-model-out transfer evaluation across all 10 models x 2 budgets."""
    lomo_path = out_dir / "lomo_transfer.json"
    _log("=== Phase 5: Leave-One-Model-Out (LOMO) Transfer Evaluation ===")

    models_by_id = {m.id: m for m in B1_MODELS}
    results_rows: list[dict[str, Any]] = []

    for budget_label in ("5%", "1%"):
        b_cells = [c for c in cells if c["budget_label"] == budget_label]
        # Gather candidate pool: each model's top-2 full-verified found recipes at this budget
        pool_by_hash: dict[str, tuple[RecipePrefix, set[str]]] = {}
        for c in b_cells:
            mid = c["model_id"]
            promos = sorted(
                c["promoted_full"],
                key=lambda x: x["full"]["reward"]["reward"],
                reverse=True,
            )
            for item in promos[:2]:
                if item["full"]["reward"]["reward"] <= 0.0:
                    continue
                pref = _prefix_from_canonical(item["full"]["prefix"])
                ph = pref.prefix_hash()
                pool_by_hash.setdefault(ph, (pref, set()))[1].add(mid)

        pool_items = list(pool_by_hash.items())
        _log(f"  LOMO {budget_label}: evaluating {len(pool_items)} unique found recipes across {len(b_cells)} models")

        # Cross-evaluate every candidate in pool on every model at this budget (reusing full cache!)
        matrix: dict[tuple[str, str], EvalRecord] = {}
        for c in b_cells:
            mid = c["model_id"]
            m = models_by_id[mid]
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
                input_mesh=m.path(),
                score_ref_mesh=m.path(),
                input_id=f"full:{mid}",
                cache=cache,
                tmp_root=tmp_root,
                score_samples=full_samples,
                run_timeout_s=180,
                quad_timeout_s=90,
                score_timeout_s=240,
                max_workers=max_workers,
                use_prefix_cache=False,
                save_final_mesh_in_cache=True,
            )
            recs = ev.evaluate_batch([pref for _ph, (pref, _srcs) in pool_items])
            for (ph, _), rec in zip(pool_items, recs):
                matrix[(mid, ph)] = rec

        # Feature vector per model for nearest-property LOMO on singleton classes
        def _feat_vec(mid: str) -> list[float]:
            fp = profiles[mid]["full"]
            return [
                min(1.0, fp["boundary_edge_share"] * 10.0),
                min(1.0, fp["hidden_area_share"] * 3.0),
                min(1.0, math.log10(max(fp["components"], 1)) / 2.5),
                min(1.0, fp["crease_35_share"] * 3.0),
                1.0 if fp["watertight"] else 0.0,
            ]

        def _dist(a: list[float], b: list[float]) -> float:
            return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

        for c in b_cells:
            mid = c["model_id"]
            cls = c["class"]
            direct_r = float((c["best_found"]["record"] or {}).get("reward", {}).get("reward", 0.0))
            hand_r = float((c["best_hand"]["record"] or {}).get("reward", {}).get("reward", 0.0))
            # Default builtin:decimate full reward
            def_r = 0.0
            for hr in c["hand_recipes"]:
                if hr["recipe_id"] == "builtin:decimate":
                    def_r = float(hr["full"]["reward"]["reward"])
                    break

            # 1. Within-class LOMO (only recipes found on OTHER models in the SAME class)
            same_cls_others = [oc["model_id"] for oc in b_cells if oc["class"] == cls and oc["model_id"] != mid]
            within_best_ph = None
            within_r = None
            within_sig = ""
            if same_cls_others:
                cand_hs = [ph for ph, (_p, srcs) in pool_items if any(s in same_cls_others for s in srcs)]
                if cand_hs:
                    within_best_ph = max(
                        cand_hs,
                        key=lambda ph: sum(matrix[(om, ph)].reward_result.reward for om in same_cls_others)
                        / len(same_cls_others),
                    )
                    within_rec = matrix[(mid, within_best_ph)]
                    within_r = round(within_rec.reward_result.reward, 6)
                    within_sig = within_rec.prefix.signature()

            # 2. Nearest-2-property-neighbours LOMO (works for ALL 10 models, including singleton classes!)
            all_others = [oc["model_id"] for oc in b_cells if oc["model_id"] != mid]
            v_m = _feat_vec(mid)
            nearest2 = sorted(all_others, key=lambda om: _dist(v_m, _feat_vec(om)))[:2]
            nn_cands = [ph for ph, (_p, srcs) in pool_items if any(s in nearest2 for s in srcs)]
            nn_best_ph = max(
                nn_cands or [ph for ph, _ in pool_items],
                key=lambda ph: sum(matrix[(om, ph)].reward_result.reward for om in nearest2) / len(nearest2),
            )
            nn_rec = matrix[(mid, nn_best_ph)]

            # 3. Global leave-one-model-out (best single universal found recipe over the other 9 models)
            glob_best_ph = max(
                [ph for ph, _ in pool_items],
                key=lambda ph: sum(matrix[(om, ph)].reward_result.reward for om in all_others) / len(all_others),
            )
            glob_rec = matrix[(mid, glob_best_ph)]

            results_rows.append(
                {
                    "cell_id": c["cell_id"],
                    "model_id": mid,
                    "short": c["short"],
                    "class": cls,
                    "budget_label": budget_label,
                    "budget_tris": c["budget_tris"],
                    "default_decimate_reward": round(def_r, 6),
                    "best_hand_reward": round(hand_r, 6),
                    "direct_search_reward": round(direct_r, 6),
                    "within_class_train_models": same_cls_others,
                    "within_class_transfer_hash": within_best_ph,
                    "within_class_transfer_sig": within_sig,
                    "within_class_transfer_reward": within_r,
                    "nearest2_train_models": nearest2,
                    "nearest2_transfer_hash": nn_best_ph,
                    "nearest2_transfer_sig": nn_rec.prefix.signature(),
                    "nearest2_transfer_reward": round(nn_rec.reward_result.reward, 6),
                    "global_lomo_hash": glob_best_ph,
                    "global_lomo_sig": glob_rec.prefix.signature(),
                    "global_lomo_reward": round(glob_rec.reward_result.reward, 6),
                }
            )

    doc = {
        "schema": "fymesher.search_lomo/1",
        "rows": results_rows,
    }
    _write_json(lomo_path, doc)
    return doc


def main() -> int:
    ap = argparse.ArgumentParser(description="FYM-M1 recipe tree search runner")
    ap.add_argument("--bin", required=True, help="Path to fymesher release binary (copy in $TMPDIR)")
    ap.add_argument("--out", default=str(DEFAULT_OUT_DIR), help="Output directory for search artefacts & cache")
    ap.add_argument("--tmp", default=os.environ.get("TMPDIR", ""), help="Scratch temp directory under $TMPDIR")
    ap.add_argument("--eval-budget", type=int, default=150, help="Evaluations per (model, budget) per engine")
    ap.add_argument("--proxy-samples", type=int, default=40_000, help="bench-score samples on proxy rollouts")
    ap.add_argument("--full-samples", type=int, default=200_000, help="bench-score samples on full verification")
    ap.add_argument("--workers", type=int, default=3, help="Parallel fymesher processes (<= 3)")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic search seed")
    ap.add_argument("--models", nargs="*", default=None, help="Optional subset of model IDs or shorts")
    ap.add_argument("--budgets", nargs="*", default=["5%", "1%"], help="Budget labels to run (5%, 1%)")
    ap.add_argument("--resume", action="store_true", help="Resume from existing completed cells")
    ap.add_argument("--skip-lomo", action="store_true", help="Skip Phase 5 LOMO transfer")
    args = ap.parse_args()

    out_dir = check_safe_out_dir(Path(args.out))
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(args.tmp) if args.tmp else (out_dir / "_tmp")
    tmp_root.mkdir(parents=True, exist_ok=True)
    workers = max(1, min(int(args.workers), MAX_PARALLEL_WORKERS))

    # Phase 0: Query CLI modules & recipes, verify plan_recipe agreement
    rc_m, out_m, err_m, _ = run_bounded_cli([args.bin, "modules", "--json"], timeout_s=30)
    if rc_m != 0:
        raise RuntimeError(f"fymesher modules --json failed: {err_m}")
    modules_json = json.loads(out_m)
    _write_json(out_dir / "cli_modules.json", modules_json)

    rc_r, out_r, err_r, _ = run_bounded_cli([args.bin, "recipes", "--json"], timeout_s=30)
    if rc_r != 0:
        raise RuntimeError(f"fymesher recipes --json failed: {err_r}")
    recipes_json = json.loads(out_r)
    _write_json(out_dir / "cli_recipes.json", recipes_json)

    registry = build_fymesher_registry(modules_json)
    _log(
        f"Phase 0: loaded {modules_json.get('count')} CLI modules, {len(recipes_json.get('recipes', []))} builtin recipes"
    )

    # Verify plan_recipe via non-existent probe mesh on diverse multi-stage recipes
    probe_prefixes = [
        RecipePrefix(
            steps=(
                Action(kind="step", module="analysis.visibility", params=freeze_dict({"dirs": 64}), target_mode="none"),
                Action(
                    kind="step",
                    module="decimate.qem_vis",
                    params=freeze_dict({"w_floor": 0.05, "crease_weight": 1.0}),
                    target_mode="budget",
                ),
            )
        ),
        RecipePrefix(
            steps=(
                Action(kind="step", module="clean.t210", params=freeze_dict({"passes": 1, "seal": False}), target_mode="none"),
                Action(kind="step", module="features.dihedral", params=freeze_dict({"angle_deg": 179.0}), target_mode="none"),
                Action(kind="step", module="decimate.qem", params=freeze_dict({"crease_weight": 50.0}), target_mode="budget"),
            )
        ),
        RecipePrefix(
            steps=(
                Action(
                    kind="step",
                    module="remesh.tri",
                    params=freeze_dict({"guarded": True, "repair_input": True, "qem_trim": True}),
                    target_mode="budget",
                ),
            )
        ),
        RecipePrefix(
            steps=(
                Action(
                    kind="step",
                    module="quad.route_a",
                    params=freeze_dict({"mode": "quad-dominant", "close": {"mode": "always"}}),
                    target_mode="budget",
                ),
            )
        ),
    ]
    for idx, pp in enumerate(probe_prefixes):
        rdict, _, _ = registry.compile_recipe(pp, recipe_id=f"probe-{idx}", budget_tris=1000)
        ok, err = verify_recipe_plan_with_cli(args.bin, rdict, tmp_dir=tmp_root)
        if not ok:
            raise RuntimeError(f"CLI plan verification failed on probe {idx} ({pp.signature()}): {err}")
    _log(f"Phase 0: CLI plan_recipe verified on {len(probe_prefixes)}/{len(probe_prefixes)} multi-stage probes")

    # Select models
    if args.models:
        want = set(args.models)
        selected = [m for m in B1_MODELS if m.id in want or m.short in want]
    else:
        selected = list(B1_MODELS)

    # Phase 1: Profiles & Proxies
    profiles: dict[str, dict[str, Any]] = {}
    for m in selected:
        profiles[m.id] = ensure_profile_and_proxy(args.bin, m, out_dir, tmp_root)

    cache = DiskPrefixCache(out_dir / "cache")

    # Phases 2-4: Run all selected (model, budget) cells
    cells: list[dict[str, Any]] = []
    t0_all = time.monotonic()
    for m in selected:
        for blbl, btris in m.budgets():
            if blbl not in args.budgets:
                continue
            cell_doc = run_cell(
                fymesher_bin=args.bin,
                registry=registry,
                model=m,
                budget_label=blbl,
                budget_tris=btris,
                profile_data=profiles[m.id],
                out_dir=out_dir,
                cache=cache,
                tmp_root=tmp_root,
                eval_budget=int(args.eval_budget),
                max_workers=workers,
                proxy_samples=int(args.proxy_samples),
                full_samples=int(args.full_samples),
                seed=int(args.seed),
                resume=bool(args.resume),
            )
            cells.append(cell_doc)
            _log(
                f"Progress: {len(cells)}/{len(selected) * len(args.budgets)} cells done | "
                f"elapsed={(time.monotonic() - t0_all) / 60.0:.1f} min | "
                f"cache={cache.approx_bytes / (1024**3):.2f} GB (limit_hit={cache.limit_reached})"
            )

    # Phase 5: LOMO transfer
    lomo_doc = None
    if not args.skip_lomo and len(selected) >= 2:
        lomo_doc = run_lomo_transfer(
            fymesher_bin=args.bin,
            registry=registry,
            cells=cells,
            profiles=profiles,
            out_dir=out_dir,
            cache=cache,
            tmp_root=tmp_root,
            full_samples=int(args.full_samples),
            max_workers=workers,
        )

    master = {
        "schema": "fymesher.search_run_summary/1",
        "eval_budget": int(args.eval_budget),
        "proxy_samples": int(args.proxy_samples),
        "full_samples": int(args.full_samples),
        "workers": workers,
        "seed": int(args.seed),
        "n_cells": len(cells),
        "total_wall_s": round(time.monotonic() - t0_all, 2),
        "cache_bytes": cache.approx_bytes,
        "cache_limit_reached": cache.limit_reached,
        "cells": [c["cell_id"] for c in cells],
        "has_lomo": lomo_doc is not None,
    }
    _write_json(out_dir / "summary.json", master)
    _log(f"ALL DONE in {(time.monotonic() - t0_all) / 60.0:.1f} min -> {out_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
