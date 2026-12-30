"""Full FYM-U1 benchmark runner: texture signal, structure seams, UV folding, baselines, re-bake PSNR, sheets.

Runs strictly on PUBLIC or SYNTHETIC models from ~/.cache/fymesher-bench (READ-ONLY; zero private/ files).
Outputs contact sheets (< 600 KB JPEGs) + CSV/JSON metrics to `out/uv_v02/`.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from baselines import run_blender_smart_uv_batch, run_xatlas_uv
from mesh_io import RichMesh, decimate_rich_mesh, load_rich_mesh, make_untextured_rich_mesh
from rebake_eval import rebake_texture_to_uv, run_8view_rebake_eval_batch
from render_sheets import compose_model_sheet, render_uv_layout_image
from structure_seams import analyze_structure_and_seams
from texture_landmarks import analyze_texture_signal
from unwrap_charts import unwrap_all_charts
from uv_common import (
    BENCH_ROOT,
    build_edge_topology,
    compute_face_visibility,
    import_rings_module,
    import_structure_module,
    run_bounded,
)
from uv_fold import fold_uv_charts
from uv_pack_metrics import evaluate_uv_layout, pack_folded_charts

ARRAY_EVAL_KEYS = ("seam_mask", "chart_lab", "faces_unintended_overlap", "faces_flipped_strict")
WORKER_SCRIPT = Path(__file__).resolve().parent / "blender_uv_worker.py"


def _rot_x(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_z(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


# Standard glTF is Y-up -> rotate +90 deg around X to Blender Z-up
_GLTF_UP = _rot_x(90.0)


def build_model_specs() -> list[dict[str, Any]]:
    """Return the 11 public + synthetic test models covering every brief category (0 private)."""
    raw = BENCH_ROOT / "raw"
    conv = BENCH_ROOT / "converted"
    return [
        {
            "name": "boombox",
            "role": "textured hard-surface (painted controls)",
            "kind": "gltf",
            "path": raw / "khr-boombox" / "BoomBox.glb",
            "max_tris": 25000,
            "rot_mat": _rot_z(180.0) @ _GLTF_UP,
            "cam_dir": [0.42, -1.0, 0.28],
            "smooth": False,
        },
        {
            "name": "water_bottle",
            "role": "textured cylinder/revolve (painted logo)",
            "kind": "gltf",
            "path": raw / "khr-water-bottle" / "WaterBottle.glb",
            "max_tris": 25000,
            "rot_mat": _GLTF_UP,
            "cam_dir": [0.45, -1.0, 0.25],
            "smooth": True,
        },
        {
            "name": "milk_truck",
            "role": "textured multi-part (4 wheels + logo)",
            "kind": "gltf",
            "path": raw / "khr-cesium-milk-truck" / "CesiumMilkTruck.glb",
            "max_tris": 25000,
            "rot_mat": _rot_z(35.0) @ _GLTF_UP,
            "cam_dir": [0.65, -1.0, 0.38],
            "smooth": False,
        },
        {
            "name": "gas_stove",
            "role": "textured multi-part (repeated burners/knobs)",
            "kind": "gltf",
            "path": raw / "obja-gas-stove-056ccf" / "056ccf898f9e49acb6e3e370deabf184.glb",
            "max_tris": 25000,
            "rot_mat": _GLTF_UP,
            "cam_dir": [0.55, -1.0, 0.50],
            "smooth": False,
        },
        {
            "name": "lincoln_mask",
            "role": "textured bust/mask scan (4K transfer)",
            "kind": "gltf",
            "path": raw / "si-lincoln-life-mask" / "abraham-lincoln-mills-life-mask-150k-4096.glb",
            "max_tris": 18000,
            "rot_mat": _GLTF_UP,
            "cam_dir": [0.35, -1.0, 0.18],
            "smooth": True,
            "rings_gt_key": "lincoln_mask",
        },
        {
            "name": "spar3d_fox",
            "role": "textured organic control (painted eyes/fur)",
            "kind": "gltf",
            "path": raw / "arena-spar3d-fox" / "a_fox.glb",
            "max_tris": 26000,
            "rot_mat": _rot_z(180.0) @ _GLTF_UP,
            "cam_dir": [0.45, -1.0, 0.25],
            "smooth": True,
            "rings_gt_key": "spar3d_fox",
        },
        {
            "name": "flight_helmet",
            "role": "multi-material assembly (6 mats; PNGs absent in cache)",
            "kind": "gltf",
            "path": raw / "khr-flight-helmet" / "FlightHelmet.gltf",
            "max_tris": 20000,
            "rot_mat": _GLTF_UP,
            "cam_dir": [0.50, -1.0, 0.28],
            "smooth": True,
        },
        {
            "name": "gopro_clamp",
            "role": "untextured CAD clamp (2 sym planes)",
            "kind": "obj",
            "path": conv / "t10k-1483721-gopro-longboard-clamp.obj",
            "max_tris": 18000,
            "rot_mat": np.eye(3, dtype=np.float64),
            "cam_dir": [0.65, -1.0, 0.55],
            "smooth": False,
        },
        {
            "name": "syn_box_boss",
            "role": "synthetic box + cylinder boss (S2 gen)",
            "kind": "syn_struct",
            "struct_name": "box_boss",
            "rot_mat": np.eye(3, dtype=np.float64),
            "cam_dir": [0.65, -1.0, 0.62],
            "smooth": False,
        },
        {
            "name": "syn_l_extrusion",
            "role": "synthetic L-extrusion (S2 gen)",
            "kind": "syn_struct",
            "struct_name": "l_extrusion",
            "rot_mat": np.eye(3, dtype=np.float64),
            "cam_dir": [0.65, -1.0, 0.58],
            "smooth": False,
        },
        {
            "name": "syn_face",
            "role": "synthetic ring-landmark face (K1 gen)",
            "kind": "syn_face",
            "rot_mat": _GLTF_UP,
            "cam_dir": [0.38, -1.0, 0.16],
            "smooth": True,
        },
    ]


def load_spec_mesh(
    spec: dict[str, Any],
    fymesher_bin: Path | None = None,
    work_dir: Path | None = None,
) -> tuple[RichMesh, list[dict[str, Any]] | None]:
    kind = spec["kind"]
    name = spec["name"]
    rings_lm: list[dict[str, Any]] | None = None

    if kind in ("gltf", "obj"):
        mesh = load_rich_mesh(spec["path"], name=name)
        max_tris = int(spec.get("max_tris", 25000))
        if len(mesh.F) > max_tris:
            mesh = decimate_rich_mesh(mesh, max_tris, fymesher_bin=fymesher_bin, work_dir=work_dir)
        # Optional pre-run ring landmarks from K1 landmarks_gt.py (snapped to working mesh)
        gt_key = spec.get("rings_gt_key")
        if gt_key:
            try:
                lgt = import_rings_module("landmarks_gt")
                if gt_key in lgt.PRE_RUN_LABELS:
                    center = 0.5 * (mesh.V.min(0) + mesh.V.max(0))
                    diag = max(mesh.diag, 1e-9)
                    Vn = (mesh.V - center) / diag
                    rings_lm = []
                    for lname, lkind, axyz, saxis, ssign, rnorm, pair in lgt.PRE_RUN_LABELS[gt_key]:
                        vi = lgt.snap_label_to_surface(Vn, axyz, saxis, ssign)
                        rings_lm.append({
                            "name": lname,
                            "kind": lkind,
                            "pos_world": mesh.V[vi].tolist(),
                            "pos_norm": Vn[vi].tolist(),
                            "radius_norm": rnorm,
                            "paired_with": pair,
                        })
            except Exception:
                rings_lm = None
        return mesh, rings_lm

    if kind == "syn_struct":
        gen = import_structure_module("gen_testset")
        V, F, _gt = gen.build(spec["struct_name"], rounding=0, n=73, noise=0.0)
        return make_untextured_rich_mesh(name, V, F, source_path=f"gen_testset:{spec['struct_name']}"), None

    if kind == "syn_face":
        sf = import_rings_module("synth_face")
        V, F, gt = sf.build_synthetic_face(subdivisions=5)
        return make_untextured_rich_mesh(name, V, F, source_path="rings:synth_face"), gt["landmarks"]

    raise ValueError(f"Unknown model spec kind: {kind}")


def run_ours_uv_pipeline(
    mesh: RichMesh,
    topo: dict[str, Any],
    vis: np.ndarray,
    ring_landmarks: list[dict[str, Any]] | None = None,
    fold: bool = False,
    atlas_res: int = 1024,
    padding_px: int = 4,
    packer: str = "auto",
    fold_offset_u: bool = False,
    pack_kwargs: dict[str, Any] | None = None,
    unwrap_kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the full FYM-U1 UV pipeline with opt-in folding (`fold=False` by default).

    When `fold=False`, no symmetry cuts are added for folding and no symmetric or repeated UV
    islands are stacked, producing one plain non-overlapping UV map with reuse_factor == 1.00.
    When `fold=True`, enables symmetry cuts, repeated-part stacking, symmetry stacking, and the
    CIE Lab texture-congruence refusal gate.
    """
    tex_info = analyze_texture_signal(mesh, topo)
    struct_info = analyze_structure_and_seams(
        mesh, topo, vis, tex_info, ring_landmarks=ring_landmarks, fold=fold,
    )
    pack_kwargs = dict(pack_kwargs or {})
    unwrap_kwargs = dict(unwrap_kwargs or {})
    # FYM-U4 pack-driven splitting (off by default): `pack_split_rounds` / `pack_split_frac` / `pack_split_min_gain_pct`
    split_rounds = int(pack_kwargs.pop("pack_split_rounds", 0))
    split_frac = float(pack_kwargs.pop("pack_split_frac", 0.15))
    split_gain = float(pack_kwargs.pop("pack_split_min_gain_pct", 0.5))
    from uv_pack_split import pick_charts_to_split, split_struct_info

    def unwrap_fold_pack(si: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        ui = unwrap_all_charts(mesh.V, mesh.F, topo, si, **unwrap_kwargs)
        fi = fold_uv_charts(mesh, si, ui["charts"], fold=fold)
        # folding may have split single faces out of a stacked chart: rebuild the per-face chart map
        fc = np.full(len(mesh.F), -1, dtype=np.int64)
        for i, c in enumerate(ui["charts"]):
            assert c.chart_id == i
            fc[c.face_ids] = i
        ui["face_chart"] = fc
        pi = pack_folded_charts(ui["charts"], atlas_res=atlas_res, padding_px=padding_px, F=mesh.F, packer=packer,
                                fold_offset_u=fold_offset_u, **pack_kwargs)
        return ui, fi, pi

    def pack_pct(pi: dict[str, Any]) -> float:
        d1 = pi["uv_corners"][:, 1] - pi["uv_corners"][:, 0]
        d2 = pi["uv_corners"][:, 2] - pi["uv_corners"][:, 0]
        return 100.0 * float(0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]).sum())

    unwrap_info, fold_info, pack_info = unwrap_fold_pack(struct_info)
    n_pack_split_rounds = 0
    for _ in range(split_rounds):
        idx = pick_charts_to_split(unwrap_info["charts"], frac=split_frac)
        if not idx:
            break
        si2, n_new = split_struct_info(mesh.V, mesh.F, topo, struct_info, unwrap_info["charts"], idx)
        if n_new == 0:
            break
        u2, f2, p2 = unwrap_fold_pack(si2)
        if p2.get("pack_check") and not p2["pack_check"].get("ok", True):
            break  # never accept a split round that fails overlap / padding / bounds verification
        if pack_pct(p2) < pack_pct(pack_info) + split_gain:
            break  # no worthwhile gain: keep the previous round
        struct_info, unwrap_info, fold_info, pack_info = si2, u2, f2, p2
        n_pack_split_rounds += 1
    unwrap_info["n_pack_split_rounds"] = n_pack_split_rounds
    face_group_eval = pack_info["face_group"] if fold else None
    ev = evaluate_uv_layout(
        mesh.V, mesh.F, pack_info["uv_corners"], topo, vis, tex_info["color_edge_mask"], face_group_eval,
        face_chart=unwrap_info["face_chart"],
    )
    return {
        "fold_enabled": bool(fold),
        "tex_info": tex_info,
        "struct_info": struct_info,
        "unwrap_info": unwrap_info,
        "fold_info": fold_info,
        "pack_info": pack_info,
        "eval": ev,
    }


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not serialisable: {type(o)}")


def fold_audit_for_results(fold_info: dict[str, Any], pack_info: dict[str, Any]) -> dict[str, Any]:
    """The folding block of results.json: the audit (incl. `fold_events`) plus per-face `fold_group` / `fold_mirrored`."""
    audit = {k: v for k, v in fold_info.items()}
    audit["per_face"] = {
        "fold_group": [int(x) for x in pack_info["face_group"]],
        "fold_mirrored": [bool(x) for x in pack_info["face_fold_mirrored"]],
    }
    return audit


def format_benchmark_table(all_results: dict[str, Any]) -> str:
    """Markdown benchmark table, one row per (model, arm), with PSNR and stretch columns for ALL arms (A3/A4)."""
    cols = [
        ("charts", "n_charts", "{:d}"), ("seam", "seam_len_norm", "{:.2f}"), ("vis-seam", "vis_seam_len_norm", "{:.2f}"),
        ("ang mean", "angle_dist_mean", "{:.2f}"), ("a95", "area_dist_p95", "{:.2f}"), ("pack %", "pack_eff_pct", "{:.1f}"),
        ("reuse", "reuse_factor", "{:.4f}"), ("overlap %", "unintended_overlap_pct", "{:.3f}"),
        ("flips strict", "n_flipped_faces_strict", "{:d}"), ("PSNR dB", "psnr_mean_db", "{:.2f}"),
    ]
    head = "| model | arm | " + " | ".join(c[0] for c in cols) + " |"
    sep = "|" + "---|" * (len(cols) + 2)
    lines = [head, sep]
    for name, r in all_results.items():
        for arm in ("ours", "smart_uv", "xatlas"):
            ev = r["arms"][arm]
            cells = []
            for _label, key, fmt in cols:
                v = ev.get(key)
                if v is None or v == "":
                    cells.append("n/a")
                else:
                    cells.append(fmt.format(int(v) if fmt == "{:d}" else float(v)))
            lines.append(f"| {name} | {arm} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Run FYM-U1 structure-to-UV spike benchmark and render sheets.")
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[3] / "out/uv_v02")
    ap.add_argument("--work-dir", type=Path, default=Path(os.environ.get("TMPDIR", ".")) / "uv_work")
    ap.add_argument("--fymesher-bin", type=Path, default=Path(os.environ.get("TMPDIR", ".")) / "fymesher")
    ap.add_argument("--only", type=str, default="", help="Comma-separated model subset")
    ap.add_argument(
        "--fold",
        action="store_true",
        default=False,
        help="Opt-in texture-space optimization: cut symmetry planes and stack congruent symmetric/repeated UV islands (default: off).",
    )
    ap.add_argument(
        "--reuse-baselines",
        type=Path,
        default=None,
        help="Optional stored results.json from a prior run to reuse Smart UV and xatlas baseline metrics without invoking Blender.",
    )
    ap.add_argument(
        "--fold-offset-u",
        action="store_true",
        default=False,
        help="With --fold: export mirrored copies shifted +1 in U (separate export layout; the evaluated layout is unchanged). Default off.",
    )
    ap.add_argument(
        "--packer", choices=["auto", "bitmask", "xatlas"], default="auto",
        help="auto = deterministic bitmask packer (shelf as last resort); bitmask = same, no fallback; xatlas = explicit, NOT reproducible run to run.",
    )
    ap.add_argument("--pack-split-rounds", type=int, default=0, help="FYM-U4: rounds of pack-driven chart splitting (0 = off, the old behaviour).")
    ap.add_argument("--pack-split-frac", type=float, default=0.15, help="FYM-U4: share of charts (most wasted bbox first) bisected per round.")
    ap.add_argument("--pack-grid-res", type=int, default=192, help="FYM-U4: bitmask packer grid side (192 = old).")
    ap.add_argument("--pack-rotations", type=int, choices=[2, 4], default=2, help="FYM-U4: 2 = 0/90 deg (old), 4 = 0/90/180/270.")
    ap.add_argument("--area-relax-iters", type=int, default=0, help="FYM-U4: area-correcting relaxation sweeps after the conformal unroll (0 = off).")
    ap.add_argument("--area-relax-angle-cap", type=float, default=1.35, help="FYM-U4: mean angle distortion the relaxation may not exceed.")
    ap.add_argument("--max-area-p95", type=float, default=2.6, help="Chart split bound on area stretch p95 (2.6 = old).")
    ap.add_argument("--skip-rebake", action="store_true", help="Skip 8-view Blender EEVEE re-bake PSNR evaluation.")
    ap.add_argument("--skip-render", action="store_true")
    return ap


def main() -> None:
    ap = build_arg_parser()
    args = ap.parse_args()

    fold: bool = bool(args.fold)
    out_dir: Path = args.out_dir
    work_dir: Path = args.work_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    fbin = args.fymesher_bin if args.fymesher_bin.is_file() else None
    stored_results: dict[str, Any] | None = None
    if args.reuse_baselines is not None:
        stored_results = json.loads(args.reuse_baselines.read_text())

    specs = build_model_specs()
    if args.only:
        want = set(x.strip() for x in args.only.split(",") if x.strip())
        specs = [s for s in specs if s["name"] in want]

    # 1. Load all models
    loaded_models: dict[str, dict[str, Any]] = {}
    for spec in specs:
        t0 = time.time()
        mesh, rings = load_spec_mesh(spec, fymesher_bin=fbin, work_dir=work_dir)
        topo = build_edge_topology(mesh.F)
        vis = compute_face_visibility(mesh.V, mesh.F, fymesher_bin=fbin, work_dir=work_dir)
        loaded_models[spec["name"]] = {
            "spec": spec,
            "mesh": mesh,
            "rings": rings,
            "topo": topo,
            "vis": vis,
        }
        print(f"[load] {spec['name']:16s} F={len(mesh.F):6d} V={len(mesh.V):6d} mats={mesh.n_materials} tex={mesh.has_texture} ({time.time()-t0:.1f}s)")

    # 2. Run Blender Smart UV baseline across all models in ONE leased batch (unless reusing stored baselines)
    smart_uv_map: dict[str, np.ndarray] = {}
    if stored_results is None:
        print("[baseline] Running Blender Smart UV Project batch...")
        smart_uv_map = run_blender_smart_uv_batch(
            [(name, d["mesh"].V, d["mesh"].F) for name, d in loaded_models.items()],
            work_dir / "smart_uv",
        )
    else:
        print(f"[baseline] Reusing stored Smart UV & xatlas baselines from {args.reuse_baselines}")

    # 3. Run Ours (Steps 1-4) + xatlas baseline + evaluate arms per model
    all_results: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []
    rebake_jobs: list[dict[str, Any]] = []

    for spec in specs:
        name = spec["name"]
        d = loaded_models[name]
        mesh: RichMesh = d["mesh"]
        topo = d["topo"]
        vis = d["vis"]
        rings = d["rings"]

        t0 = time.time()
        pipe = run_ours_uv_pipeline(mesh, topo, vis, ring_landmarks=rings, fold=fold, atlas_res=1024, padding_px=4,
                                    packer=args.packer, fold_offset_u=bool(args.fold_offset_u),
                                    pack_kwargs={"pack_split_rounds": args.pack_split_rounds, "pack_split_frac": args.pack_split_frac,
                                                 "pack_grid_res": args.pack_grid_res, "pack_rotations": args.pack_rotations},
                                    unwrap_kwargs={"area_relax_iters": args.area_relax_iters, "area_relax_angle_cap": args.area_relax_angle_cap,
                                                   "max_area_p95": args.max_area_p95})
        ours_time = round(time.time() - t0, 2)
        tex_info = pipe["tex_info"]
        struct_info = pipe["struct_info"]
        unwrap_info = pipe["unwrap_info"]
        fold_info = pipe["fold_info"]
        pack_info = pipe["pack_info"]
        ev_ours = pipe["eval"]

        if stored_results is not None and name in stored_results:
            xa_time = float(stored_results[name].get("xatlas_seconds", 0.0))
            ev_smart = dict(stored_results[name]["arms"]["smart_uv"])
            ev_xatlas = dict(stored_results[name]["arms"]["xatlas"])
            arm_uvs_local = {"ours": pack_info["uv_corners"]}
        else:
            t_xa = time.time()
            uv_xatlas = run_xatlas_uv(mesh.V, mesh.F, resolution=1024, padding=4)
            xa_time = round(time.time() - t_xa, 2)
            uv_smart = smart_uv_map[name]
            ev_smart = evaluate_uv_layout(mesh.V, mesh.F, uv_smart, topo, vis, tex_info["color_edge_mask"], None)
            ev_xatlas = evaluate_uv_layout(mesh.V, mesh.F, uv_xatlas, topo, vis, tex_info["color_edge_mask"], None)
            arm_uvs_local = {"ours": pack_info["uv_corners"], "smart_uv": uv_smart, "xatlas": uv_xatlas}

        d["tex_info"] = tex_info
        d["struct_info"] = struct_info
        d["unwrap_info"] = unwrap_info
        d["fold_info"] = fold_info
        d["pack_info"] = pack_info
        if fold and args.fold_offset_u:
            np.save(out_dir / f"{name}_uv_export_offset_u.npy", pack_info["uv_corners_export"].astype(np.float64))
        d["arm_uvs"] = arm_uvs_local
        d["arm_evals"] = {"ours": ev_ours, "smart_uv": ev_smart, "xatlas": ev_xatlas}

        # Re-bake 1024x1024 textures for textured models!
        if mesh.has_texture and not args.skip_rebake:
            # Canonical mask for ours: bake canonical/unique faces first so folded siblings never conflict!
            canon_mask = np.zeros(len(mesh.F), dtype=bool)
            for ch in unwrap_info["charts"]:
                if ch.fold_role in ("unique", "canonical"):
                    canon_mask[ch.face_ids] = True
            rb_dir = work_dir / "rebake_tex"
            rb_pngs = {
                "ours": rebake_texture_to_uv(mesh, pack_info["uv_corners"], rb_dir / f"{name}_ours.png", res=1024, canonical_face_mask=canon_mask),
            }
            if "smart_uv" in arm_uvs_local:
                rb_pngs["smart_uv"] = rebake_texture_to_uv(mesh, arm_uvs_local["smart_uv"], rb_dir / f"{name}_smart_uv.png", res=1024)
            if "xatlas" in arm_uvs_local:
                rb_pngs["xatlas"] = rebake_texture_to_uv(mesh, arm_uvs_local["xatlas"], rb_dir / f"{name}_xatlas.png", res=1024)
            d["rebake_pngs"] = rb_pngs
            rebake_jobs.append({
                "name": name,
                "mesh": mesh,
                "rot_mat": spec["rot_mat"],
                "rebake_pngs": rb_pngs,
                "arm_uvs": arm_uvs_local,
            })

        print(f"=== {name} (F={len(mesh.F)}, tex={mesh.has_texture}, fold={fold}, {ours_time:.1f}s, packer={pack_info['packer']}) ===")
        for arm_k in ("ours", "smart_uv", "xatlas"):
            ev = d["arm_evals"][arm_k]
            print(
                f"  {arm_k:8s}: ch={ev['n_charts']:4d} grp={ev['n_unique_groups']:4d} "
                f"seam={ev['seam_len_norm']:6.2f} vis_s={ev['vis_seam_len_norm']:6.2f} col%={ev['color_seam_share_pct']:4.1f} "
                f"ang={ev['angle_dist_mean']:.3f} a95={ev['area_dist_p95']:.2f} flip={ev['flip_pct']:.2f}% "
                f"pack={ev['pack_eff_pct']:5.1f}% ovl={ev['unintended_overlap_pct']:4.2f}% reuse={ev['reuse_factor']:.2f}x"
            )

        all_results[name] = {
            "role": spec["role"],
            "fold_enabled": fold,
            "faces": int(len(mesh.F)),
            "vertices": int(len(mesh.V)),
            "materials": int(mesh.n_materials),
            "has_texture": bool(mesh.has_texture),
            "ours_seconds": ours_time,
            "xatlas_seconds": xa_time,
            "packer": pack_info["packer"],
            "packer_requested": pack_info.get("packer_requested"),
            "texture_signal": tex_info["stats"],
            "color_landmarks_top": tex_info["color_landmarks"][:10],
            "structure": {
                "n_components": struct_info["n_components"],
                "planar_area_share": struct_info["planar_area_share"],
                "flat_dihedral_share": struct_info["flat_dihedral_share"],
                "analytic_counts": struct_info["analytic_counts"],
                "n_stretch_splits": unwrap_info["n_stretch_splits"],
                "sym_planes_checked": [
                    {"name": p.get("name"), "adj_p90": p.get("adj_p90_rel"), "texture_check": p.get("texture_check")}
                    for p in struct_info["sym_planes_checked"]
                ],
                "rep_groups_summary": [
                    {"group_id": g["group_id"], "count": g["count"], "n_accepted": g["n_accepted"], "n_refused": g["n_refused"]}
                    for g in struct_info["rep_groups_checked"]
                ],
            },
            "folding": fold_audit_for_results(fold_info, pack_info),
            "arms": {
                arm_k: {k: v for k, v in ev.items() if k not in ARRAY_EVAL_KEYS}
                for arm_k, ev in d["arm_evals"].items()
            },
        }

    # 4. Run 8-view Blender EEVEE re-bake PSNR evaluation across all textured models in ONE leased batch!
    psnr_results: dict[str, dict[str, dict[str, float]]] = {}
    if rebake_jobs:
        print(f"[rebake] Rendering 8-view PSNR evaluation for {len(rebake_jobs)} textured models...")
        psnr_results = run_8view_rebake_eval_batch(rebake_jobs, work_dir / "rebake_views", render_res=384)
        for mname, arm_map in psnr_results.items():
            for arm_k, sc in arm_map.items():
                all_results[mname]["arms"][arm_k]["psnr_mean_db"] = sc["psnr_mean_db"]
                all_results[mname]["arms"][arm_k]["psnr_worst_db"] = sc["psnr_worst_db"]
            o_ps = all_results[mname]["arms"]["ours"].get("psnr_mean_db", float("nan"))
            o_min = all_results[mname]["arms"]["ours"].get("psnr_worst_db", float("nan"))
            s_ps = all_results[mname]["arms"]["smart_uv"].get("psnr_mean_db", float("nan"))
            x_ps = all_results[mname]["arms"]["xatlas"].get("psnr_mean_db", float("nan"))
            print(
                f"  [PSNR 8-view] {mname:14s}: "
                f"ours={o_ps:.2f} (min {o_min:.2f}) | "
                f"smart={s_ps:.2f} | "
                f"xatlas={x_ps:.2f} dB"
            )

    # Assemble CSV rows
    for name, r in all_results.items():
        for arm_k in ("ours", "smart_uv", "xatlas"):
            ev = r["arms"][arm_k]
            csv_rows.append({
                "model": name,
                "role": r["role"],
                "textured": r["has_texture"],
                "faces": r["faces"],
                "arm": arm_k,
                "packer": r["packer"] if arm_k == "ours" else arm_k,
                "charts": ev["n_charts"],
                "unique_groups": ev["n_unique_groups"],
                "seam_len_norm": ev["seam_len_norm"],
                "vis_seam_len_norm": ev["vis_seam_len_norm"],
                "vis_seam_share_pct": ev["vis_seam_share_pct"],
                "color_seam_share_pct": ev["color_seam_share_pct"],
                "angle_dist_mean": ev["angle_dist_mean"],
                "angle_dist_p95": ev["angle_dist_p95"],
                "angle_dist_worst_chart": ev["angle_dist_worst_chart"],
                "area_dist_mean": ev["area_dist_mean"],
                "area_dist_p95": ev["area_dist_p95"],
                "area_dist_worst_chart": ev["area_dist_worst_chart"],
                "td_cv": ev["td_cv"],
                "flip_pct": ev["flip_pct"],
                "pack_eff_pct": ev["pack_eff_pct"],
                "unintended_overlap_pct": ev["unintended_overlap_pct"],
                "overlap_texels": ev.get("overlap_texels", ""),
                "intended_stack_texels": ev.get("intended_stack_texels", ""),
                "min_island_gap_px": ev.get("min_island_gap_px", ""),
                "reuse_factor": ev["reuse_factor"],
                "n_flipped_faces_strict": ev.get("n_flipped_faces_strict", ""),
                "effective_uv_util_pct": ev["effective_uv_util_pct"],
                "psnr_mean_db": ev.get("psnr_mean_db", ""),
                "psnr_worst_db": ev.get("psnr_worst_db", ""),
            })

    # Write CSV and JSON artifacts
    csv_path = out_dir / "metrics.csv"
    with open(csv_path, "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    table_md = format_benchmark_table(all_results)
    (out_dir / "benchmark_table.md").write_text(table_md)
    print(table_md)
    (out_dir / "results.json").write_text(json.dumps(all_results, indent=2, default=_json_default))
    print(f"[saved] {csv_path} ({len(csv_rows)} rows) and {out_dir / 'results.json'}")

    if args.skip_render or stored_results is not None:
        return

    # 5. Render 3D Seam & Colour-Landmark visuals in ONE batched headless Blender call!
    print("[render] Rendering 3D seam & colour-landmark views...")
    seam_dir = work_dir / "seam_renders"
    seam_dir.mkdir(parents=True, exist_ok=True)
    seam_manifest_items = []

    for spec in specs:
        name = spec["name"]
        d = loaded_models[name]
        mesh: RichMesh = d["mesh"]
        topo = d["topo"]
        edges = topo["edges"]
        m_npz = seam_dir / f"{name}_mesh.npz"
        np.savez(m_npz, V=mesh.V.astype(np.float64), F=mesh.F.astype(np.int64))

        # Ours: split seam edges by semantic source colour!
        ours_sm = d["arm_evals"]["ours"]["seam_mask"]
        ours_tag = d["unwrap_info"]["seam_tag"]
        col_mask = d["tex_info"]["color_edge_mask"]

        e_col_seam = edges[ours_sm & col_mask]
        e_sym_seam = edges[ours_sm & (ours_tag == "symmetry_fold") & (~col_mask)]
        e_hid_seam = edges[ours_sm & np.isin(ours_tag, ["cylinder_hidden_seam", "ring_spoke", "hidden_disk_cut", "stretch_split"]) & (~col_mask)]
        e_str_seam = edges[ours_sm & (~col_mask) & (ours_tag != "symmetry_fold") & (~np.isin(ours_tag, ["cylinder_hidden_seam", "ring_spoke", "hidden_disk_cut", "stretch_split"]))]

        def save_e(tag: str, arr: np.ndarray) -> str:
            p = seam_dir / f"{name}_{tag}.npy"
            np.save(p, arr.astype(np.int64))
            return str(p)

        # Base texture overlay on textured models so colour-edge alignment is visible right on the 3D mesh
        base_tex_kw: dict[str, Any] = {}
        if mesh.has_texture:
            ou_uv = seam_dir / f"{name}_ours_uv.npy"
            np.save(ou_uv, d["arm_uvs"]["ours"].astype(np.float64))
            base_tex_kw = {"texture_png": str(d["rebake_pngs"]["ours"]), "uv_npy": str(ou_uv)}

        seam_manifest_items.append({
            "mesh_npz": str(m_npz),
            "rot_mat": spec["rot_mat"].tolist(),
            "cam_dir": spec["cam_dir"],
            "smooth_shading": spec["smooth"],
            "out_png": str(seam_dir / f"{name}_seams_ours.png"),
            "seam_groups": [
                {"name": "struct", "edges_npy": save_e("o_str", e_str_seam), "color": [0.95, 0.22, 0.18, 1.0], "width": 1.0},
                {"name": "hidden", "edges_npy": save_e("o_hid", e_hid_seam), "color": [0.10, 0.85, 0.98, 1.0], "width": 1.25},
                {"name": "sym", "edges_npy": save_e("o_sym", e_sym_seam), "color": [0.95, 0.20, 0.85, 1.0], "width": 1.15},
                {"name": "col", "edges_npy": save_e("o_col", e_col_seam), "color": [1.00, 0.82, 0.10, 1.0], "width": 1.25},
            ],
            **base_tex_kw,
        })

        for base_arm in ("smart_uv", "xatlas"):
            sm = d["arm_evals"][base_arm]["seam_mask"]
            seam_manifest_items.append({
                "mesh_npz": str(m_npz),
                "rot_mat": spec["rot_mat"].tolist(),
                "cam_dir": spec["cam_dir"],
                "smooth_shading": spec["smooth"],
                "out_png": str(seam_dir / f"{name}_seams_{base_arm}.png"),
                "seam_groups": [
                    {"name": "base", "edges_npy": save_e(f"{base_arm}_e", edges[sm]), "color": [0.98, 0.34, 0.15, 1.0], "width": 0.95},
                ],
                **base_tex_kw,
            })

        # Extra 3D tile for textured models: Colour Signal (new colour-only curves + landmarks!)
        if mesh.has_texture:
            e_new_col = edges[d["tex_info"]["new_color_edge_mask"]]
            e_on_geom = edges[d["tex_info"]["color_edge_mask"] & (~d["tex_info"]["new_color_edge_mask"])]
            lm_spheres = [
                {"pos_world": lm["pos_world"], "color": [1.0, 0.90, 0.05, 1.0] if lm["is_color_only"] else [0.2, 0.9, 0.4, 1.0]}
                for lm in d["tex_info"]["color_landmarks"][:12]
            ]
            seam_manifest_items.append({
                "mesh_npz": str(m_npz),
                "rot_mat": spec["rot_mat"].tolist(),
                "cam_dir": spec["cam_dir"],
                "smooth_shading": spec["smooth"],
                "out_png": str(seam_dir / f"{name}_color_signal.png"),
                "seam_groups": [
                    {"name": "new_col", "edges_npy": save_e("tx_new", e_new_col), "color": [1.0, 0.86, 0.08, 1.0], "width": 1.2},
                    {"name": "geom_col", "edges_npy": save_e("tx_geom", e_on_geom), "color": [0.15, 0.90, 0.45, 1.0], "width": 1.0},
                ],
                "landmarks": lm_spheres,
                **base_tex_kw,
            })

    sm_path = seam_dir / "seams_manifest.json"
    sm_path.write_text(json.dumps({"res": 440, "items": seam_manifest_items}, indent=2))
    res = run_bounded(
        ["blender", "-b", "--factory-startup", "-P", str(WORKER_SCRIPT), "--", "render_seams_batch", str(sm_path)],
        timeout_s=900,
        use_blender_lease=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Blender 3D seam render failed (rc={res.returncode}):\n{res.stderr[-2000:]}\n{res.stdout[-1000:]}")

    # 6. Compose one contact sheet per model (< 600 KB JPEG)
    sheets_manifest = []
    for spec in specs:
        name = spec["name"]
        d = loaded_models[name]
        r = all_results[name]
        mesh: RichMesh = d["mesh"]

        ac = r["structure"]["analytic_counts"]
        fd = r["folding"]
        ts = r["texture_signal"]
        ev_o = r["arms"]["ours"]
        ev_s = r["arms"]["smart_uv"]
        ev_x = r["arms"]["xatlas"]

        fold_hdr = (
            f"Folding(--fold): {fd['n_charts']}->{fd['n_unique_groups']} grps ({fd['n_folded_charts']} folded, reuse={ev_o['reuse_factor']:.2f}x, refused={len(fd['refusal_events'])})"
            if fold
            else f"Folding: OFF (default non-overlapping, reuse={ev_o['reuse_factor']:.2f}x)"
        )
        hdr = [
            f"FYM-U1: {name}  |  {spec['role']}  |  {r['faces']:,} tris, {r['materials']} mat(s)",
            f"Structure: plane={ac['plane']} cyl={ac['cylinder']} cone={ac['cone']} rev={ac['revolve']} splits={r['structure']['n_stretch_splits']}  |  {fold_hdr}",
        ]
        if mesh.has_texture:
            hdr.append(
                f"Colour signal: {ts['n_color_regions']} regions, {ts['pct_color_new']:.0f}% colour-only edges, "
                f"{ts['n_new_color_landmarks']} new colour-only landmarks (mean dE={ts['mean_boundary_de']:.1f})"
            )

        # Row 1: 3D Seams (+ Colour signal for textured)
        r1 = [
            (
                "Ours: 3D Seams",
                f"vis_seam={ev_o['vis_seam_len_norm']:.2f} | total={ev_o['seam_len_norm']:.2f} | col={ev_o['color_seam_share_pct']:.0f}%",
                Image.open(seam_dir / f"{name}_seams_ours.png"),
            ),
            (
                "Blender Smart UV: 3D Seams",
                f"vis_seam={ev_s['vis_seam_len_norm']:.2f} | total={ev_s['seam_len_norm']:.2f} | col={ev_s['color_seam_share_pct']:.0f}%",
                Image.open(seam_dir / f"{name}_seams_smart_uv.png"),
            ),
            (
                "xatlas: 3D Seams",
                f"vis_seam={ev_x['vis_seam_len_norm']:.2f} | total={ev_x['seam_len_norm']:.2f} | col={ev_x['color_seam_share_pct']:.0f}%",
                Image.open(seam_dir / f"{name}_seams_xatlas.png"),
            ),
        ]
        if mesh.has_texture:
            r1.append((
                "Texture Signal: Landmarks",
                f"yellow=colour-only ({ts['pct_color_new']:.0f}%) | green=on-crease | {ts['n_new_color_landmarks']} LMs",
                Image.open(seam_dir / f"{name}_color_signal.png"),
            ))

        # Row 2: UV Layouts (checker + fold groups)
        true_folded_gids = {
            c.fold_group_id for c in d["unwrap_info"]["charts"] if c.fold_role.startswith("folded")
        }
        uv_im_o = render_uv_layout_image(
            d["arm_uvs"]["ours"], d["pack_info"]["face_group"], d["arm_evals"]["ours"]["chart_lab"],
            res=420, folded_group_ids=true_folded_gids,
        )
        uv_im_s = render_uv_layout_image(d["arm_uvs"]["smart_uv"], None, d["arm_evals"]["smart_uv"]["chart_lab"], res=420)
        uv_im_x = render_uv_layout_image(d["arm_uvs"]["xatlas"], None, d["arm_evals"]["xatlas"]["chart_lab"], res=420)

        ours_uv_title = (
            f"Ours UV --fold ({ev_o['n_charts']} ch -> {ev_o['n_unique_groups']} grps)"
            if fold
            else f"Ours UV ({ev_o['n_charts']} ch)"
        )
        r2 = [
            (
                ours_uv_title,
                f"ang={ev_o['angle_dist_mean']:.2f} a95={ev_o['area_dist_p95']:.2f} | pack={ev_o['pack_eff_pct']:.0f}% | reuse={ev_o['reuse_factor']:.2f}x",
                uv_im_o,
            ),
            (
                f"Smart UV ({ev_s['n_charts']} ch)",
                f"ang={ev_s['angle_dist_mean']:.2f} a95={ev_s['area_dist_p95']:.2f} | pack={ev_s['pack_eff_pct']:.0f}% | ovl={ev_s['unintended_overlap_pct']:.1f}%",
                uv_im_s,
            ),
            (
                f"xatlas UV ({ev_x['n_charts']} ch)",
                f"ang={ev_x['angle_dist_mean']:.2f} a95={ev_x['area_dist_p95']:.2f} | pack={ev_x['pack_eff_pct']:.0f}% | ovl={ev_x['unintended_overlap_pct']:.1f}%",
                uv_im_x,
            ),
        ]

        # Row 3: Re-baked renders vs Original (for textured models)
        r3 = None
        if mesh.has_texture and name in psnr_results:
            pm = psnr_results[name]
            r3 = [
                ("Original Texture (Ref)", "Source GLB / 4K baseColor", Image.open(pm["ours"]["orig_v0_png"])),
                ("Re-baked: Ours (1024^2)", f"8-view PSNR {pm['ours']['psnr_mean_db']:.2f} dB (min {pm['ours']['psnr_worst_db']:.2f})", Image.open(pm["ours"]["cand_v0_png"])),
                ("Re-baked: Smart UV (1024^2)", f"8-view PSNR {pm['smart_uv']['psnr_mean_db']:.2f} dB (min {pm['smart_uv']['psnr_worst_db']:.2f})", Image.open(pm["smart_uv"]["cand_v0_png"])),
                ("Re-baked: xatlas (1024^2)", f"8-view PSNR {pm['xatlas']['psnr_mean_db']:.2f} dB (min {pm['xatlas']['psnr_worst_db']:.2f})", Image.open(pm["xatlas"]["cand_v0_png"])),
            ]

        legend = (
            "Seams: RED=structure/crease/mat  CYAN=hidden-gen/spoke/split  MAGENTA=sym-fold  GOLD=colour-edge   |   "
            "UV Islands: SATURATED HUES=stacked fold groups (shared texels)  SLATE=unique"
        )
        out_jpg = out_dir / f"{name}_sheet.jpg"
        compose_model_sheet(out_jpg, name, hdr, r1, r2, r3, legend_text=legend, tile_sz=370)
        sz_kb = round(out_jpg.stat().st_size / 1024.0, 1)
        sheets_manifest.append({"model": name, "path": str(out_jpg), "size_kb": sz_kb})
        print(f"[sheet] {out_jpg} ({sz_kb:.1f} KB)")

    (out_dir / "sheets_manifest.json").write_text(json.dumps(sheets_manifest, indent=2))
    print(f"[DONE] All {len(sheets_manifest)} sheets saved to {out_dir}")


if __name__ == "__main__":
    main()
