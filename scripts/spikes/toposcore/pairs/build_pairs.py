"""FYM-TQ5 Design C pair builder: discover stored public candidates, audit, score A1+A2+subd, select 120 pairs.

Selects ~100 unique same-input, same-budget, different-arm candidate pairs passing the validity audit
and within a stated geometric error band (so the owner judges topology, not gross geometric error),
maximizing spread across all A1 / A2 / Design B subdivision proxy rules (>= 8 differing pairs per rule
wherever achievable), plus 20 mirrored left/right repeat pairs (total 120 pairs) arranged into two
60-pair sittings for flip-rate measurement.

Privacy invariant:
  - PUBLIC or SYNTHETIC models only; strictly rejects anything from `~/.cache/fymesher-bench/private/`
    or matching private model names.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from toposcore.mesh_io import PolyMeshData, load_poly_mesh
from toposcore.oos_priors_v11 import OOS_MODELS
from toposcore.rulecards_a2 import A2Context, build_a2_context, check_a2
from toposcore.rulecards_tq4 import check as check_a1
from toposcore.subdivision_proxy import (
    PINCH_AREA_FACTOR,
    RefSurfaceCache,
    build_ref_surface_cache,
    evaluate_subdivision_proxy,
)
from toposcore.pairs.rules_registry import RULES, RULE_NAMES, rule_pick

REPO_ROOT = Path(__file__).resolve().parents[4]
ORCH_TMP_BASE = Path.home() / ".cache/orch-tmp/fymesher"
BENCH_BASE = Path.home() / ".cache/fymesher-bench"

# Stated geometric error band so pairs compare topology, not gross geometric error
ERROR_BAND = {
    "max_mean_vis": 0.035,
    "mean_vis_ratio_max": 2.2,
    "mean_vis_abs_slack": 0.0015,
    "haus_vis_ratio_max": 3.0,
    "haus_vis_abs_slack": 0.020,
}

# Canonical model name aliases across stored benchmark suites
MODEL_ALIASES: dict[str, str] = {
    "crane-blub": "crane_blub",
    "crane-spot": "crane_spot",
    "spot": "crane_spot",
    "helen_keller_bust": "helen_bust",
    "si-helen-keller-bust": "helen_bust",
    "khr-flight-helmet": "flight_helmet",
    "t10k-1483721-gopro-longboard-clamp": "gopro_clamp",
    "stanford-armadillo": "armadillo",
    "stanford-bunny": "stanford_bunny",
    "si-lincoln-life-mask": "lincoln_mask",
    "arena-trellis-sweatshirt": "trellis_sweatshirt",
    "crane-sdcc-building": "sdcc_building",
    "ph-anthurium-botany-01": "ph_anthurium",
    "ph-dead-tree-trunk": "ph_tree_trunk",
    "ph-portable-generator": "ph_generator",
    "ph-rusted-wheel-rim-01": "ph_wheel_rim",
}

# Canonical view rotations (xyz deg) for clean upright front-facing renders
EXTRA_VIEW_ROTS: dict[str, tuple[float, float, float]] = {
    "gearbox": (90.0, 0.0, 0.0),
    "bracket_inches": (90.0, 0.0, 0.0),
    "double_shell_gear": (0.0, 0.0, 0.0),
    "flight_helmet": (90.0, 0.0, 0.0),
    "trellis_sweatshirt": (90.0, 0.0, 0.0),
    "sdcc_building": (90.0, 0.0, 0.0),
    "ph_anthurium": (90.0, 0.0, 0.0),
    "ph_tree_trunk": (90.0, 0.0, 0.0),
    "ph_generator": (90.0, 0.0, 0.0),
    "ph_wheel_rim": (90.0, 0.0, 0.0),
    "synth_animal_head": (90.0, 0.0, 0.0),
    "synth_body_02": (90.0, 0.0, 0.0),
    "synth_body_03": (90.0, 0.0, 0.0),
    "synth_capsule": (90.0, 0.0, 0.0),
    "synth_foot": (90.0, 0.0, 0.0),
    "synth_human_head": (90.0, 0.0, 0.0),
    "synth_quadruped": (90.0, 0.0, 0.0),
    "synth_rounded_box": (90.0, 0.0, 0.0),
}


def _load_private_denylist() -> set[str]:
    deny = {"private", "game_props", "game-props", "game_assets"}
    pdir = BENCH_BASE / "private"
    if pdir.exists():
        for p in pdir.iterdir():
            name = p.name.lower().strip()
            if len(name) >= 4:
                deny.add(name)
    return deny


PRIVATE_DENYLIST = _load_private_denylist()


def is_private(text: str | Path | None) -> bool:
    if text is None:
        return False
    s = str(text).lower()
    if "/private/" in s or "\\private\\" in s:
        return True
    for tok in PRIVATE_DENYLIST:
        if tok in s:
            return True
    return False


def canonical_model_id(raw: str) -> str:
    s = raw.strip().lower().replace(" ", "_")
    return MODEL_ALIASES.get(s, s.replace("-", "_"))


def view_rot_for_model(model_id: str) -> tuple[float, float, float]:
    if model_id in OOS_MODELS:
        return tuple(float(x) for x in OOS_MODELS[model_id].get("view_rot_deg", (0.0, 0.0, 0.0)))
    if model_id in EXTRA_VIEW_ROTS:
        return EXTRA_VIEW_ROTS[model_id]
    return (90.0, 0.0, 0.0)


@dataclass
class CandidateRecord:
    source: str
    model_id: str
    budget: int
    arm: str
    arm_family: str          # "quad" | "quad_dom" | "rings" | "template" | "flow" | "tri"
    mesh_path: Path
    input_path: Path
    mean_vis: float
    haus_vis: float | None
    reported_manifold: bool | None = None
    view_rot_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    scores: dict[str, float | None] = field(default_factory=dict)
    audit_ok: bool = False
    n_faces: int = 0
    quad_share: float = 0.0


def _arm_family(arm: str) -> str:
    al = arm.lower()
    if "ring" in al or al in ("k3", "k4", "k4_s1", "k4_s12"):
        return "rings"
    if "template" in al:
        return "template"
    if "quadriflow" in al or al == "oracle":
        return "quadriflow"
    if "flow" in al:
        return "flow"
    if "greedy" in al or "quad" in al or "_qd" in al or "remesh_qd" in al:
        return "quad_dom"
    return "tri"


def _resolve_b1_input(item: str) -> Path | None:
    raw_dir = BENCH_BASE / "raw" / item
    if raw_dir.exists():
        for ext in ("*.obj", "*.glb", "*.gltf"):
            hits = sorted(raw_dir.glob(ext))
            if hits:
                return hits[0]
    for ext in (".obj", ".glb", ".gltf"):
        p = BENCH_BASE / "converted" / f"{item}{ext}"
        if p.exists():
            return p
    return None


def _resolve_q1_input(model: str) -> Path | None:
    # Prefer QF3 canonical clean inputs (exact OBJ matching Q1)
    qf3_in = ORCH_TMP_BASE / "FYM-QF3-flow-stages-in-rust.1/bench_out/canon_inputs" / f"{model}.obj"
    if qf3_in.exists():
        return qf3_in
    mapping = {
        "gearbox": BENCH_BASE / "raw/quadwild300-gearbox/gearbox.obj",
        "flight_helmet": BENCH_BASE / "converted/khr-flight-helmet.gltf",
        "armadillo": BENCH_BASE / "converted/stanford-armadillo.obj",
        "helen_bust": BENCH_BASE / "raw/si-helen-keller-bust/HK_NPG_75_16-150k-4096.glb",
        "gopro_clamp": BENCH_BASE / "converted/t10k-1483721-gopro-longboard-clamp.obj",
        "double_shell_gear": ORCH_TMP_BASE / "FYM-QF3-flow-stages-in-rust.1/bench_out/canon_inputs/double_shell_gear.obj",
    }
    p = mapping.get(model)
    return p if (p is not None and p.exists()) else None


def discover_stored_candidates() -> tuple[list[CandidateRecord], list[dict[str, Any]]]:
    """Scan all local public/synthetic stored benchmark caches and return deduplicated candidates + source list."""
    records: list[CandidateRecord] = []
    sources_meta: list[dict[str, Any]] = []

    # --- Source 1: FYM-TQ3v (18 public/synthetic models, 5 arms: decimate, remesh_qd, quadriflow, rings_quad, template) ---
    tq3_dir = ORCH_TMP_BASE / "FYM-TQ3v-validate.1/oos_v12"
    tq3_res_p = tq3_dir / "results_v12.json"
    tq3_man_p = tq3_dir / "inputs_manifest.json"
    if tq3_res_p.exists() and tq3_man_p.exists():
        res = json.loads(tq3_res_p.read_text(encoding="utf-8"))
        in_man = json.loads(tq3_man_p.read_text(encoding="utf-8"))
        n_added = 0
        for c in res.get("oos_cases", []):
            raw_m = str(c["model"])
            mid = canonical_model_id(raw_m)
            if is_private(raw_m) or is_private(mid):
                continue
            in_info = in_man.get(raw_m, {})
            inp_str = in_info.get("work30k") or in_info.get("clean_obj") or in_info.get("raw")
            if not inp_str or is_private(inp_str) or not Path(inp_str).exists():
                continue
            inp_p = Path(inp_str)
            budget = int(c["budget"])
            rot = view_rot_for_model(mid)
            for a in c.get("arms", []):
                p = Path(str(a.get("path", "")))
                bs = a.get("bench_score") or {}
                if is_private(p) or not p.exists() or not bs.get("manifold"):
                    continue
                mv = bs.get("mean_vis")
                hv = bs.get("haus_vis", bs.get("hausdorff_vis"))
                if mv is None:
                    continue
                records.append(
                    CandidateRecord(
                        source="FYM-TQ3v/oos_v12",
                        model_id=mid,
                        budget=budget,
                        arm=str(a["arm"]),
                        arm_family=_arm_family(str(a["arm"])),
                        mesh_path=p,
                        input_path=inp_p,
                        mean_vis=float(mv),
                        haus_vis=float(hv) if hv is not None else None,
                        reported_manifold=True,
                        view_rot_deg=rot,
                    )
                )
                n_added += 1
        sources_meta.append({"source": "FYM-TQ3v/oos_v12", "path": str(tq3_res_p), "candidates_found": n_added})

    # --- Source 2: FYM-QF3 (11 public models, flow / flow_fast / greedy / oracle pure-quad OBJs) ---
    qf3_dir = ORCH_TMP_BASE / "FYM-QF3-flow-stages-in-rust.1/bench_out"
    if qf3_dir.exists():
        n_added = 0
        seen_qf3: set[tuple[str, int, str]] = set()
        for fn in sorted(qf3_dir.glob("summary_*.json")):
            d = json.loads(fn.read_text(encoding="utf-8"))
            if not isinstance(d, list):
                continue
            for r in d:
                if r.get("rc") != 0:
                    continue
                raw_m = str(r.get("model", ""))
                mid = canonical_model_id(raw_m)
                p = Path(str(r.get("quad_obj", "")))
                inp_p = Path(str(r.get("input", "")))
                if not inp_p.exists():
                    alt = qf3_dir / "canon_inputs" / f"{raw_m}.obj"
                    if alt.exists():
                        inp_p = alt
                if is_private(raw_m) or is_private(p) or is_private(inp_p):
                    continue
                if not p.exists() or not inp_p.exists():
                    continue
                bm = (r.get("bench") or {}).get("metrics") or {}
                qtop = (r.get("quad") or {}).get("topology") or {}
                if not (bm.get("manifold") and qtop.get("manifold", True)):
                    continue
                mv = bm.get("mean_vis")
                hv = bm.get("haus_vis")
                if mv is None:
                    continue
                budget = int(r.get("budget_tris", 0))
                arm = f"qf3_{r.get('arm')}"
                key = (mid, budget, arm)
                if key in seen_qf3:
                    continue
                seen_qf3.add(key)
                records.append(
                    CandidateRecord(
                        source="FYM-QF3/bench_out",
                        model_id=mid,
                        budget=budget,
                        arm=arm,
                        arm_family=_arm_family(arm),
                        mesh_path=p,
                        input_path=inp_p,
                        mean_vis=float(mv),
                        haus_vis=float(hv) if hv is not None else None,
                        reported_manifold=True,
                        view_rot_deg=view_rot_for_model(mid),
                    )
                )
                n_added += 1
        sources_meta.append({"source": "FYM-QF3/bench_out", "path": str(qf3_dir), "candidates_found": n_added})

    # --- Source 3: FYM-Q1 (6 public models, quad recipes: quad_default, quad_hardsurface, quad_organic, etc.) ---
    q1_p = ORCH_TMP_BASE / "FYM-Q1-quad-recipes.1/quad_runs/final_table_data.json"
    if q1_p.exists():
        q1 = json.loads(q1_p.read_text(encoding="utf-8"))
        n_added = 0
        for raw_m, bmap in q1.items():
            mid = canonical_model_id(raw_m)
            if is_private(raw_m) or is_private(mid):
                continue
            inp_p = _resolve_q1_input(raw_m)
            if inp_p is None or is_private(inp_p):
                continue
            for b_str, amap in bmap.items():
                budget = int(b_str)
                for arm, info in amap.items():
                    if not info.get("ok") or not info.get("manifold"):
                        continue
                    p = Path(str(info.get("obj") or ""))
                    if is_private(p) or not p.exists():
                        continue
                    mv = info.get("mean_vis")
                    hv = info.get("haus_vis")
                    if mv is None:
                        continue
                    records.append(
                        CandidateRecord(
                            source="FYM-Q1/quad_runs",
                            model_id=mid,
                            budget=budget,
                            arm=f"q1_{arm}",
                            arm_family=_arm_family(arm),
                            mesh_path=p,
                            input_path=inp_p,
                            mean_vis=float(mv),
                            haus_vis=float(hv) if hv is not None else None,
                            reported_manifold=True,
                            view_rot_deg=view_rot_for_model(mid),
                        )
                    )
                    n_added += 1
        sources_meta.append({"source": "FYM-Q1/quad_runs", "path": str(q1_p), "candidates_found": n_added})

    # --- Source 4: FYM-K4 (6 organic models: k3, k4, k4_s1, k4_s12, quadriflow OBJs) ---
    k4_dir = ORCH_TMP_BASE / "FYM-K4-ring-patches-conformal.1/bench_k4"
    k4_p = k4_dir / "k4_bench_state.json"
    if k4_p.exists():
        k4 = json.loads(k4_p.read_text(encoding="utf-8"))
        meta_cache = k4.get("meta_cache", {})
        n_added = 0
        for raw_m, mdata in k4.get("results", {}).get("models", {}).items():
            mid = canonical_model_id(raw_m)
            if is_private(raw_m) or is_private(mid):
                continue
            mc = meta_cache.get(raw_m, {})
            inp_str = mc.get("clean_raw")
            if not inp_str or is_private(inp_str) or not Path(inp_str).exists():
                continue
            inp_p = Path(inp_str)
            for b_str, amap in (mdata.get("budgets") or {}).items():
                if not isinstance(amap, dict):
                    continue
                budget = int(b_str)
                for arm, info in amap.items():
                    if not isinstance(info, dict) or info.get("status") != "ok":
                        continue
                    out_s = info.get("out_obj")
                    if not out_s and arm == "quadriflow":
                        cand_qf = k4_dir / "quadriflow" / f"{raw_m}_qf_{budget}.obj"
                        if cand_qf.exists():
                            out_s = str(cand_qf)
                    if not out_s:
                        continue
                    p = Path(str(out_s))
                    if is_private(p) or not p.exists():
                        continue
                    if info.get("manifold") is False:
                        continue
                    mv = info.get("mean_vis")
                    hv = info.get("haus_vis")
                    if mv is None:
                        continue
                    records.append(
                        CandidateRecord(
                            source="FYM-K4/bench_k4",
                            model_id=mid,
                            budget=budget,
                            arm=f"k4_{arm}",
                            arm_family=_arm_family(arm),
                            mesh_path=p,
                            input_path=inp_p,
                            mean_vis=float(mv),
                            haus_vis=float(hv) if hv is not None else None,
                            reported_manifold=info.get("manifold"),
                            view_rot_deg=view_rot_for_model(mid),
                        )
                    )
                    n_added += 1
        sources_meta.append({"source": "FYM-K4/bench_k4", "path": str(k4_p), "candidates_found": n_added})

    # --- Source 5: FYM-T2 (13+ public/synthetic models: template_stitched, blender_quadriflow, fymesher_decimate, builtin_remesh_budget) ---
    t2_dir = ORCH_TMP_BASE / "FYM-T2-template-library.1/bench_v02"
    t2_p = t2_dir / "bench_state.json"
    if t2_p.exists():
        t2 = json.loads(t2_p.read_text(encoding="utf-8"))
        ms = t2.get("model_state", {})
        n_added = 0
        for r in t2.get("all_rows", []):
            if r.get("status") != "ok":
                continue
            raw_m = str(r.get("short", ""))
            mid = canonical_model_id(raw_m)
            if is_private(raw_m) or is_private(mid):
                continue
            p = Path(str(r.get("out_obj") or ""))
            if is_private(p) or not p.exists():
                continue
            if r.get("manifold") is False:
                continue
            mv = r.get("mean_vis")
            hv = r.get("haus_vis")
            if mv is None:
                continue
            m_entry = ms.get(raw_m, {})
            inp_p = t2_dir / "inputs" / f"{raw_m}.obj"
            if not inp_p.exists():
                sp_path = (m_entry.get("spec") or {}).get("path")
                if sp_path and Path(sp_path).exists():
                    inp_p = Path(sp_path)
            if not inp_p.exists() or is_private(inp_p):
                continue
            rot_raw = (m_entry.get("spec") or {}).get("view_rot_deg")
            rot = tuple(float(x) for x in rot_raw) if rot_raw else view_rot_for_model(mid)
            records.append(
                CandidateRecord(
                    source="FYM-T2/bench_v02",
                    model_id=mid,
                    budget=int(r["budget_tris"]),
                    arm=f"t2_{r['arm']}",
                    arm_family=_arm_family(str(r["arm"])),
                    mesh_path=p,
                    input_path=inp_p,
                    mean_vis=float(mv),
                    haus_vis=float(hv) if hv is not None else None,
                    reported_manifold=r.get("manifold"),
                    view_rot_deg=rot,
                )
            )
            n_added += 1
        sources_meta.append({"source": "FYM-T2/bench_v02", "path": str(t2_p), "candidates_found": n_added})

    # --- Source 6: FYM-B1 (10 public models: remesh-quad-dominant OBJ vs genuine triangle arms) ---
    b1_p = ORCH_TMP_BASE / "FYM-B1-beat-blender.1/b1_runs/scores.json"
    if b1_p.exists():
        b1_rows = json.loads(b1_p.read_text(encoding="utf-8"))
        n_added = 0
        allowed_tri_arms = {
            "builtin:decimate",
            "builtin:remesh",
            "vc_ours",
            "bl_collapse",
            "bl_voxel",
            "recipe:recipes/game/qem_balanced.json",
        }
        for r in b1_rows:
            if not r.get("manifold"):
                continue
            item = str(r.get("item", ""))
            mid = canonical_model_id(item)
            cand_s = str(r.get("candidate", ""))
            if is_private(item) or is_private(mid) or is_private(cand_s) or not cand_s:
                continue
            arm = str(r.get("arm", ""))
            mv = r.get("mean_vis")
            hv = r.get("haus_vis")
            if mv is None:
                continue
            inp_p = _resolve_b1_input(item)
            if inp_p is None or is_private(inp_p):
                continue
            if arm == "builtin:remesh-quad-dominant":
                qobjs = sorted(Path(cand_s).parent.rglob("*quad*.obj"))
                if not qobjs:
                    continue
                mesh_p = qobjs[0]
                arm_clean = "b1_remesh_qd"
                fam = "quad_dom"
            elif arm in allowed_tri_arms:
                mesh_p = Path(cand_s)
                if not mesh_p.exists():
                    continue
                arm_clean = "b1_" + arm.split("/")[-1].replace(".json", "").replace(":", "_")
                fam = "tri"
            else:
                continue
            records.append(
                CandidateRecord(
                    source="FYM-B1/b1_runs",
                    model_id=mid,
                    budget=int(r["budget"]),
                    arm=arm_clean,
                    arm_family=fam,
                    mesh_path=mesh_p,
                    input_path=inp_p,
                    mean_vis=float(mv),
                    haus_vis=float(hv) if hv is not None else None,
                    reported_manifold=True,
                    view_rot_deg=view_rot_for_model(mid),
                )
            )
            n_added += 1
        sources_meta.append({"source": "FYM-B1/b1_runs", "path": str(b1_p), "candidates_found": n_added})

    return records, sources_meta


def _within_error_band(a: CandidateRecord, b: CandidateRecord) -> bool:
    """Check both candidates are accurate enough and within the stated error band of each other."""
    if a.mean_vis > ERROR_BAND["max_mean_vis"] or b.mean_vis > ERROR_BAND["max_mean_vis"]:
        return False
    lo_m = min(a.mean_vis, b.mean_vis)
    hi_m = max(a.mean_vis, b.mean_vis)
    if hi_m > max(ERROR_BAND["mean_vis_ratio_max"] * lo_m, lo_m + ERROR_BAND["mean_vis_abs_slack"]):
        return False
    if a.haus_vis is not None and b.haus_vis is not None:
        lo_h = min(a.haus_vis, b.haus_vis)
        hi_h = max(a.haus_vis, b.haus_vis)
        if hi_h > max(ERROR_BAND["haus_vis_ratio_max"] * lo_h, lo_h + ERROR_BAND["haus_vis_abs_slack"]):
            return False
    return True


def _audit_mesh(pm: PolyMeshData) -> tuple[bool, str]:
    if len(pm.V) < 12 or len(pm.faces) < 20:
        return False, "too_small"
    if not np.all(np.isfinite(pm.V)):
        return False, "non_finite_verts"
    if len(pm.nm_edges) > 0:
        return False, f"non_manifold:{len(pm.nm_edges)}"
    if float(pm.face_areas.sum()) <= 1e-12:
        return False, "zero_area"
    if float(np.mean(pm.face_areas <= 1e-12)) >= 0.05:
        return False, "degenerate_faces"
    return True, "ok"


def _canonical_arm_tag(arm: str) -> str:
    """Normalize overlapping arm names across suites for pair deduplication."""
    al = arm.lower()
    for pfx in ("qf3_", "q1_", "k4_", "t2_", "b1_"):
        if al.startswith(pfx):
            al = al[len(pfx):]
    if al in ("blender_quadriflow", "oracle"):
        return "quadriflow"
    if al in ("fymesher_decimate", "builtin_decimate"):
        return "decimate"
    if al in ("base_remesh_qd", "remesh_qd"):
        return "remesh_qd"
    if al in ("template_stitched", "template"):
        return "template"
    return al


def _matchup_kind(fa: str, fb: str) -> str:
    a, b = sorted((fa, fb))
    return f"{a}_vs_{b}"


def build_pairs_dataset(
    out_dir: Path,
    *,
    fymesher_bin: Path | None = None,
    n_unique: int = 100,
    n_repeats: int = 20,
    min_diff_per_rule: int = 8,
    seed: int = 20261212,
    skip_rings: bool = False,
    cache_json: Path | None = None,
) -> dict[str, Any]:
    """Full pipeline: discover -> audit -> score A1/A2/B -> select 100+20 pairs -> write JSONs."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    records, sources_meta = discover_stored_candidates()
    print(f"[build_pairs] Discovered {len(records)} raw candidate records across {len(sources_meta)} sources", flush=True)

    # Group into same-(source, model_id, budget) cells first so pairs compare exact same input & budget
    by_cell: dict[tuple[str, str, int], list[CandidateRecord]] = defaultdict(list)
    for rec in records:
        by_cell[(rec.source, rec.model_id, rec.budget)].append(rec)

    source_priority = {
        "FYM-TQ3v/oos_v12": 0,
        "FYM-QF3/bench_out": 1,
        "FYM-K4/bench_k4": 2,
        "FYM-Q1/quad_runs": 3,
        "FYM-T2/bench_v02": 4,
        "FYM-B1/b1_runs": 5,
    }

    # Collect cells that have >= 2 distinct arms within the error band, skipping redundant canonical pairs across sources
    eligible_cells: dict[tuple[str, str, int], list[CandidateRecord]] = {}
    pre_seen_canon: set[tuple[str, int, str, str]] = set()
    pre_pair_count = 0
    for ckey in sorted(by_cell.keys(), key=lambda k: (source_priority.get(k[0], 99), k[1], k[2])):
        source, mid, budget = ckey
        cands = by_cell[ckey]
        uniq_arms: dict[str, CandidateRecord] = {}
        for c in cands:
            if c.arm not in uniq_arms:
                uniq_arms[c.arm] = c
        clist = sorted(uniq_arms.values(), key=lambda c: c.arm)
        if len(clist) < 2:
            continue
        needed_arms: set[str] = set()
        for i in range(len(clist)):
            for j in range(i + 1, len(clist)):
                if not _within_error_band(clist[i], clist[j]):
                    continue
                ta, tb = sorted((_canonical_arm_tag(clist[i].arm), _canonical_arm_tag(clist[j].arm)))
                if ta == tb:
                    continue
                ck_p = (mid, budget, ta, tb)
                if ck_p in pre_seen_canon:
                    continue
                pre_seen_canon.add(ck_p)
                needed_arms.add(clist[i].arm)
                needed_arms.add(clist[j].arm)
                pre_pair_count += 1
        if needed_arms:
            eligible_cells[ckey] = [c for c in clist if c.arm in needed_arms]

    print(
        f"[build_pairs] Eligible cells (pre-mesh-audit, deduped): {len(eligible_cells)} "
        f"(~{pre_pair_count} unique in-band pairs across {len({k[1] for k in eligible_cells})} models)",
        flush=True,
    )

    # Deduplicate candidate files to audit & score each unique mesh ONCE
    cands_needed: list[CandidateRecord] = []
    for clist in eligible_cells.values():
        cands_needed.extend(clist)

    by_input: dict[Path, list[CandidateRecord]] = defaultdict(list)
    for c in cands_needed:
        by_input[c.input_path].append(c)

    # Load resumable per-candidate score cache if present
    score_cache: dict[str, tuple[bool, dict[str, float | None], int, float]] = {}
    input_meta_log: dict[str, dict[str, Any]] = {}
    if cache_json is not None and cache_json.exists():
        try:
            saved = json.loads(cache_json.read_text(encoding="utf-8"))
            for k, v in (saved.get("scores") or {}).items():
                score_cache[k] = (bool(v["ok"]), dict(v["scores"]), int(v["n_faces"]), float(v["quad_share"]))
            input_meta_log.update(saved.get("inputs") or {})
            print(f"[build_pairs] Loaded {len(score_cache)} cached candidate scores from {cache_json}", flush=True)
        except Exception as exc:
            print(f"[build_pairs] Cache load ignored ({exc})", flush=True)

    # Sort inputs by ascending file size so clean work30k/canon_inputs build ctx_cache before huge raw GLBs
    sorted_inputs = sorted(by_input.items(), key=lambda kv: (kv[0].stat().st_size if kv[0].exists() else 10**12, str(kv[0])))
    print(f"[build_pairs] Scoring {len(cands_needed)} candidates across {len(sorted_inputs)} distinct input files...", flush=True)

    ctx_cache: dict[tuple[str, tuple[float, ...]], tuple[A2Context, RefSurfaceCache]] = {}

    for idx_in, (inp_p, clist) in enumerate(sorted_inputs):
        t_in = time.perf_counter()
        mid_sample = clist[0].model_id
        # Fast-path if ALL candidates for this input are already in persistent score_cache!
        if all(f"{c.mesh_path}|{inp_p}" in score_cache for c in clist):
            n_ok = 0
            for c in clist:
                ok, sc, nf, qs = score_cache[f"{c.mesh_path}|{inp_p}"]
                c.audit_ok, c.scores, c.n_faces, c.quad_share = ok, sc, nf, qs
                if ok:
                    n_ok += 1
            print(f"  [{idx_in + 1:2d}/{len(sorted_inputs)}] {mid_sample:22s} ok={n_ok:2d}/{len(clist):2d} [disk_cache] 0.0s", flush=True)
            continue

        try:
            ref_pm = load_poly_mesh(inp_p, weld=True)
        except Exception as exc:
            print(f"  [skip input] {mid_sample} ({inp_p.name}): load failed ({exc})", flush=True)
            continue
        if len(ref_pm.faces) < 20:
            continue

        # Reuse A2Context across duplicate copies of the exact same model & world coordinate frame
        bbox_sig = (
            round(float(ref_pm.center[0]), 2),
            round(float(ref_pm.center[1]), 2),
            round(float(ref_pm.center[2]), 2),
            round(float(ref_pm.diag), 2),
        )
        ctx_key = (mid_sample, bbox_sig)
        if ctx_key in ctx_cache:
            ctx, ref_cache = ctx_cache[ctx_key]
            reused_tag = " [cached_ctx]"
        else:
            ctx = build_a2_context(
                ref_pm,
                fymesher_bin=fymesher_bin,
                feature_angle_deg=35.0,
                detect_rings=(not skip_rings),
            )
            ref_cache = build_ref_surface_cache(ref_pm)
            ctx_cache[ctx_key] = (ctx, ref_cache)
            reused_tag = ""
        input_meta_log[str(inp_p)] = {
            "model_id": mid_sample,
            "rings_accepted": ctx.rings_accepted,
            "n_ring_landmarks": len(ctx.rings_world),
            "feature_source": ctx.feature_source,
            "n_feature_segments": int(len(ctx.feature_segments)),
            "feature_total_length": round(ctx.feature_total_length, 5),
        }

        n_ok = 0
        for c in clist:
            ck = f"{c.mesh_path}|{inp_p}"
            if ck in score_cache:
                ok, sc, nf, qs = score_cache[ck]
                c.audit_ok, c.scores, c.n_faces, c.quad_share = ok, sc, nf, qs
                if ok:
                    n_ok += 1
                continue
            try:
                pm = load_poly_mesh(c.mesh_path, weld=True)
            except Exception:
                score_cache[ck] = (False, {}, 0, 0.0)
                continue
            ok, _reason = _audit_mesh(pm)
            if not ok:
                score_cache[ck] = (False, {}, len(pm.faces), 0.0)
                continue

            # A1 (9 mesh-only rules)
            a1_res = check_a1(pm)
            # A2 (3 structural rules)
            a2_res = check_a2(pm, ctx=ctx, fymesher_bin=fymesher_bin)
            # Design B (Catmull-Clark 1-step subdivision proxy)
            b_res = evaluate_subdivision_proxy(pm, ref_cache=ref_cache, pinch_factor=PINCH_AREA_FACTOR)

            merged: dict[str, float | None] = {}
            for rname in RULE_NAMES:
                if rname in a1_res["measured"]:
                    merged[rname] = a1_res["measured"][rname]
                elif rname in a2_res:
                    merged[rname] = a2_res[rname]
                elif rname in b_res:
                    merged[rname] = b_res[rname]
                else:
                    merged[rname] = None

            qshare = float(np.mean([len(f) == 4 for f in pm.faces])) if pm.faces else 0.0
            score_cache[ck] = (True, merged, len(pm.faces), round(qshare, 4))
            c.audit_ok, c.scores, c.n_faces, c.quad_share = True, merged, len(pm.faces), round(qshare, 4)
            n_ok += 1

        if cache_json is not None:
            cache_json.parent.mkdir(parents=True, exist_ok=True)
            tmp_c = cache_json.with_suffix(".json.part")
            tmp_c.write_text(
                json.dumps(
                    {
                        "scores": {
                            k: {"ok": v[0], "scores": v[1], "n_faces": v[2], "quad_share": v[3]}
                            for k, v in score_cache.items()
                        },
                        "inputs": input_meta_log,
                    }
                ),
                encoding="utf-8",
            )
            tmp_c.replace(cache_json)

        print(
            f"  [{idx_in + 1:2d}/{len(sorted_inputs)}] {mid_sample:22s} ok={n_ok:2d}/{len(clist):2d} "
            f"rings={len(ctx.rings_world)} feat={len(ctx.feature_segments)} ({ctx.feature_source}){reused_tag} "
            f"{time.perf_counter() - t_in:.1f}s",
            flush=True,
        )

    # Enumerate ALL valid, in-band candidate pairs across cells (deduplicating canonical (model, budget, arm_a, arm_b))
    raw_pairs: list[dict[str, Any]] = []
    seen_canon: set[tuple[str, int, str, str]] = set()

    for ckey in sorted(eligible_cells.keys(), key=lambda k: (source_priority.get(k[0], 99), k[1], k[2])):
        source, mid, budget = ckey
        valid_cands = [c for c in eligible_cells[ckey] if c.audit_ok]
        valid_cands.sort(key=lambda c: c.arm)
        for i in range(len(valid_cands)):
            for j in range(i + 1, len(valid_cands)):
                ca, cb = valid_cands[i], valid_cands[j]
                if not _within_error_band(ca, cb):
                    continue
                # Avoid near-duplicate pairs (identical meshes or canonical arm pair already present)
                if ca.mesh_path == cb.mesh_path:
                    continue
                ta, tb = sorted((_canonical_arm_tag(ca.arm), _canonical_arm_tag(cb.arm)))
                if ta == tb:
                    continue
                canon_k = (mid, budget, ta, tb)
                if canon_k in seen_canon:
                    continue
                seen_canon.add(canon_k)

                # Determine which rules differ on this pair
                diffs: list[str] = []
                n_a_wins = 0
                n_b_wins = 0
                for rname in RULE_NAMES:
                    pk = rule_pick(rname, ca.scores.get(rname), cb.scores.get(rname))
                    if pk != "tie":
                        diffs.append(rname)
                        if pk == "A":
                            n_a_wins += 1
                        else:
                            n_b_wins += 1
                if not diffs:
                    continue

                raw_pairs.append(
                    {
                        "source": source,
                        "model_id": mid,
                        "budget": budget,
                        "ca": ca,
                        "cb": cb,
                        "diffs": set(diffs),
                        "tradeoff": (n_a_wins >= 2 and n_b_wins >= 2),
                        "matchup": _matchup_kind(ca.arm_family, cb.arm_family),
                    }
                )

    pool_rule_avail = {r: sum(1 for p in raw_pairs if r in p["diffs"]) for r in RULE_NAMES}
    print(f"\n[build_pairs] Total deduplicated valid in-band pool: {len(raw_pairs)} pairs across {len({p['model_id'] for p in raw_pairs})} models", flush=True)
    print("[build_pairs] Pool differing-pair availability per rule:", flush=True)
    for r in RULE_NAMES:
        print(f"  {r:28s}: {pool_rule_avail[r]:4d}", flush=True)

    # --- Greedy spread-maximizing selection of n_unique primary pairs ---
    target_unique = min(n_unique, len(raw_pairs))
    selected: list[dict[str, Any]] = []
    remaining = list(range(len(raw_pairs)))
    rule_cnt: Counter[str] = Counter()
    model_cnt: Counter[str] = Counter()
    cell_cnt: Counter[tuple[str, int]] = Counter()
    matchup_cnt: Counter[str] = Counter()
    source_cnt: Counter[str] = Counter()

    for step in range(target_unique):
        best_idx = -1
        best_score = -1e18
        for idx in remaining:
            p = raw_pairs[idx]
            ck = (p["model_id"], p["budget"])
            # Soft/hard cap on pairs per (model, budget) cell so we spread wide
            if cell_cnt[ck] >= 3 and step < target_unique - 10:
                # Only relax if it covers an unreached (<8) scarce rule!
                helps_scarce = any(rule_cnt[r] < min_diff_per_rule for r in p["diffs"])
                if not helps_scarce:
                    continue

            sc = 0.0
            # 1. Strong priority for rules still below min_diff_per_rule (8), especially scarce ones
            for r in p["diffs"]:
                c_r = rule_cnt[r]
                if c_r < min_diff_per_rule:
                    scarcity = 4.0 if pool_rule_avail[r] <= 20 else 1.0
                    sc += scarcity * (1500.0 / (1.0 + c_r))
                elif c_r < 28:
                    sc += 25.0 / (1.0 + c_r)
                else:
                    sc += 1.0 / (1.0 + c_r)

            # 2. Genuine trade-off bonus (rules pull in opposite directions!)
            if p["tradeoff"]:
                sc += 35.0

            # 3. Prefer quad-vs-quad / quad-vs-quad_dom / rings-vs-quadriflow over redundant tri-vs-tri
            if p["matchup"] == "tri_vs_tri":
                sc -= 60.0
            elif "rings" in p["matchup"] or "flow" in p["matchup"] or "quadriflow" in p["matchup"]:
                sc += 18.0

            # 4. Model, cell, and matchup diversity penalties
            sc -= 38.0 * model_cnt[p["model_id"]]
            sc -= 55.0 * cell_cnt[ck]
            sc -= 6.0 * matchup_cnt[p["matchup"]]
            sc -= 1.5 * source_cnt[p["source"]]

            # Deterministic tie-breaker
            if sc > best_score:
                best_score = sc
                best_idx = idx

        if best_idx < 0:
            # Relax cell cap completely if needed to reach target_unique
            best_idx = remaining[0]
        p = raw_pairs[best_idx]
        selected.append(p)
        remaining.remove(best_idx)
        for r in p["diffs"]:
            rule_cnt[r] += 1
        model_cnt[p["model_id"]] += 1
        cell_cnt[(p["model_id"], p["budget"])] += 1
        matchup_cnt[p["matchup"]] += 1
        source_cnt[p["source"]] += 1

    # --- Randomize A/B sides + select 20 mirrored repeats + two-sitting layout ---
    rng = np.random.default_rng(seed)

    primary_entries: list[dict[str, Any]] = []
    for k, p in enumerate(selected):
        ca, cb = p["ca"], p["cb"]
        swap = bool(rng.integers(0, 2) == 1)
        side_a, side_b = (cb, ca) if swap else (ca, cb)
        primary_entries.append(
            {
                "_uid": f"U{k + 1:03d}",
                "is_repeat": False,
                "mirror_of_uid": None,
                "source": p["source"],
                "model_id": p["model_id"],
                "budget": p["budget"],
                "input_path": str(side_a.input_path),
                "view_rot_deg": list(side_a.view_rot_deg),
                "matchup": p["matchup"],
                "side_A": {
                    "arm": side_a.arm,
                    "arm_family": side_a.arm_family,
                    "mesh_path": str(side_a.mesh_path),
                    "mean_vis": round(side_a.mean_vis, 6),
                    "haus_vis": round(side_a.haus_vis, 6) if side_a.haus_vis is not None else None,
                    "n_faces": side_a.n_faces,
                    "quad_share": side_a.quad_share,
                },
                "side_B": {
                    "arm": side_b.arm,
                    "arm_family": side_b.arm_family,
                    "mesh_path": str(side_b.mesh_path),
                    "mean_vis": round(side_b.mean_vis, 6),
                    "haus_vis": round(side_b.haus_vis, 6) if side_b.haus_vis is not None else None,
                    "n_faces": side_b.n_faces,
                    "quad_share": side_b.quad_share,
                },
                "scores_A": dict(side_a.scores),
                "scores_B": dict(side_b.scores),
            }
        )

    # Pick n_repeats primaries stratified across models & matchups for mirrored repeats
    n_rep = min(n_repeats, len(primary_entries))
    # Sort primaries by (matchup, model_id, _uid) and take evenly spaced indices
    order_for_rep = sorted(range(len(primary_entries)), key=lambda i: (primary_entries[i]["matchup"], primary_entries[i]["model_id"], i))
    rep_pick_pos = np.linspace(0, len(order_for_rep) - 1, n_rep, dtype=int) if n_rep > 0 else []
    rep_indices = sorted({order_for_rep[int(pos)] for pos in rep_pick_pos})
    # Top up if rounding caused fewer than n_rep
    for i in order_for_rep:
        if len(rep_indices) >= n_rep:
            break
        if i not in rep_indices:
            rep_indices.append(i)
    rep_set = set(rep_indices)

    repeat_entries: list[dict[str, Any]] = []
    for idx_orig in rep_indices:
        orig = primary_entries[idx_orig]
        repeat_entries.append(
            {
                "_uid": f"R_{orig['_uid']}",
                "is_repeat": True,
                "mirror_of_uid": orig["_uid"],
                "source": orig["source"],
                "model_id": orig["model_id"],
                "budget": orig["budget"],
                "input_path": orig["input_path"],
                "view_rot_deg": list(orig["view_rot_deg"]),
                "matchup": orig["matchup"],
                # Mirrored left <-> right!
                "side_A": dict(orig["side_B"]),
                "side_B": dict(orig["side_A"]),
                "scores_A": dict(orig["scores_B"]),
                "scores_B": dict(orig["scores_A"]),
            }
        )

    # Two-sitting layout: Sitting 1 holds all repeated primaries + half of non-repeated primaries;
    # Sitting 2 holds all 20 mirrored repeats + remaining non-repeated primaries (guarantees wide separation!)
    prim_with_rep = [primary_entries[i] for i in range(len(primary_entries)) if i in rep_set]
    prim_no_rep = [primary_entries[i] for i in range(len(primary_entries)) if i not in rep_set]
    rng.shuffle(prim_no_rep)
    half_non_rep = (len(primary_entries) + len(repeat_entries)) // 2 - len(prim_with_rep)
    half_non_rep = max(0, min(half_non_rep, len(prim_no_rep)))

    sitting1 = prim_with_rep + prim_no_rep[:half_non_rep]
    sitting2 = repeat_entries + prim_no_rep[half_non_rep:]
    rng.shuffle(sitting1)
    rng.shuffle(sitting2)
    ordered = sitting1 + sitting2

    # Assign final opaque IDs P001 .. P120 and link mirror_of -> exact P-id
    uid_to_pid: dict[str, str] = {}
    for i, entry in enumerate(ordered):
        pid = f"P{i + 1:03d}"
        entry["pair_id"] = pid
        entry["sheet_rel"] = f"sheets/{pid}.jpg"
        uid_to_pid[entry["_uid"]] = pid

    for entry in ordered:
        muid = entry.pop("mirror_of_uid")
        entry.pop("_uid")
        entry["mirror_of"] = uid_to_pid[muid] if muid is not None else None

    # Final audit of differing pairs per rule on primary pairs
    final_rule_diff = {}
    unorderable = []
    for rname in RULE_NAMES:
        cnt = sum(
            1
            for e in ordered
            if not e["is_repeat"] and rule_pick(rname, e["scores_A"].get(rname), e["scores_B"].get(rname)) != "tie"
        )
        final_rule_diff[rname] = cnt
        if cnt < min_diff_per_rule:
            unorderable.append(rname)

    # Verify zero private leaks in final output
    for e in ordered:
        assert not is_private(e["model_id"]), f"PRIVATE LEAK: {e['model_id']}"
        assert not is_private(e["input_path"]), f"PRIVATE LEAK: {e['input_path']}"
        assert not is_private(e["side_A"]["mesh_path"]), f"PRIVATE LEAK: {e['side_A']['mesh_path']}"
        assert not is_private(e["side_B"]["mesh_path"]), f"PRIVATE LEAK: {e['side_B']['mesh_path']}"

    # 1. Write full manifest (audit trail + paths for rendering)
    manifest = {
        "schema": "fymesher.topo_pairs_manifest/1",
        "dataset": "topo_pairs_v01",
        "seed": seed,
        "error_band": ERROR_BAND,
        "pinch_area_factor": PINCH_AREA_FACTOR,
        "sources": sources_meta,
        "n_pairs_total": len(ordered),
        "n_primary": sum(1 for e in ordered if not e["is_repeat"]),
        "n_repeats": sum(1 for e in ordered if e["is_repeat"]),
        "models": sorted({e["model_id"] for e in ordered}),
        "model_counts": dict(sorted(Counter(e["model_id"] for e in ordered if not e["is_repeat"]).items())),
        "source_counts": dict(sorted(Counter(e["source"] for e in ordered if not e["is_repeat"]).items())),
        "matchup_counts": dict(sorted(Counter(e["matchup"] for e in ordered if not e["is_repeat"]).items())),
        "pool_total_valid_in_band": len(raw_pairs),
        "pool_rule_availability": pool_rule_avail,
        "primary_rule_diff_counts": final_rule_diff,
        "rules_below_8_diff_pairs": unorderable,
        "inputs_analysis": input_meta_log,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "pairs": ordered,
    }
    manifest_p = out_dir / "pairs_manifest.json"
    manifest_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # 2. Write compact self-contained pair_scores.json (used directly by fit_order.py with labels.json)
    scores_payload = {
        "schema": "fymesher.topo_pair_scores/1",
        "dataset": "topo_pairs_v01",
        "n_pairs_total": len(ordered),
        "n_primary": manifest["n_primary"],
        "n_repeats": manifest["n_repeats"],
        "error_band": ERROR_BAND,
        "pinch_area_factor": PINCH_AREA_FACTOR,
        "rules": [
            {"name": r.name, "group": r.group, "direction": r.direction, "diff_eps": r.diff_eps}
            for r in RULES
        ],
        "primary_rule_diff_counts": final_rule_diff,
        "rules_below_8_diff_pairs": unorderable,
        "pairs": [
            {
                "pair_id": e["pair_id"],
                "is_repeat": e["is_repeat"],
                "mirror_of": e["mirror_of"],
                "model_id": e["model_id"],
                "budget": e["budget"],
                "source": e["source"],
                "matchup": e["matchup"],
                "scores_A": e["scores_A"],
                "scores_B": e["scores_B"],
            }
            for e in ordered
        ],
    }
    scores_p = out_dir / "pair_scores.json"
    scores_p.write_text(json.dumps(scores_payload, indent=2) + "\n", encoding="utf-8")

    print(f"\n[build_pairs] DONE in {manifest['wall_seconds']}s: {manifest['n_primary']} unique + {manifest['n_repeats']} mirrors = {manifest['n_pairs_total']} pairs across {len(manifest['models'])} public/synthetic models", flush=True)
    print(f"[build_pairs] Selected primary differing-pair counts per rule (target >= {min_diff_per_rule}):", flush=True)
    for rname in RULE_NAMES:
        flag = "  <-- BELOW 8" if final_rule_diff[rname] < min_diff_per_rule else ""
        print(f"  {rname:28s}: {final_rule_diff[rname]:3d} / {manifest['n_primary']}{flag}", flush=True)
    print(f"[build_pairs] Wrote {manifest_p} and {scores_p}", flush=True)
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build 120 topology preference pairs + score A1, A2, and Catmull-Clark proxy.")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "out/topo_pairs_v01")
    ap.add_argument("--fymesher-bin", type=Path, default=None)
    ap.add_argument("--n-unique", type=int, default=100)
    ap.add_argument("--n-repeats", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261212)
    ap.add_argument("--skip-rings", action="store_true")
    ap.add_argument("--cache-json", type=Path, default=None)
    args = ap.parse_args(argv)

    build_pairs_dataset(
        args.out_dir,
        fymesher_bin=args.fymesher_bin,
        n_unique=args.n_unique,
        n_repeats=args.n_repeats,
        seed=args.seed,
        skip_rings=args.skip_rings,
        cache_json=args.cache_json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
