#!/usr/bin/env python3
"""Bounded CLI arm (FYM-T2): template library match + partial fit + conformal seam stitching.

Usage:
  template_arm.py <in> --budget N -o out.obj [--classes c1,c2,...]
                  [--templates-root templates] [--cache-dir ~/.cache/fymesher-bench-templates]
                  [--stitch auto|always|never] [--remesh-tool auto|remesh-budget|decimate]
                  [--fymesher-bin PATH] [--report report.json]

Writes ONLY inside the output path's directory (refuses read-only bench cache and repo tracked paths).
Prints a single JSON object summarizing match ranking (with explicit gate values), emitted LOD,
stitching/weld quality (gap, T-junctions, flipped faces), and feature-loop alignment.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import assert_safe_output_path, load_input_trimesh, write_obj_polygons
from fitter import fit_template_to_mesh, load_template, pick_lod_for_budget
from library import DEFAULT_EXTERNAL_CACHE, DEFAULT_TEMPLATES_ROOT, discover_manifests
from stitch import stitch_partial_template
from template_match import match_mesh


def _pick_lod_for_stitch(lods_fitted: list[dict[str, Any]], budget_tris: int) -> dict[str, Any]:
    """Pick finest template LOD leaving at least 20% of budget for the stitched remainder (or LOD0)."""
    feasible = [lv for lv in lods_fitted if lv["tris_equiv"] <= int(0.80 * budget_tris)]
    if feasible:
        return max(feasible, key=lambda lv: lv["tris_equiv"])
    return lods_fitted[0]


def _default_fymesher_bin() -> Path | None:
    env_bin = os.environ.get("FYMESHER_BIN")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    tmp_bin = Path(os.environ.get("TMPDIR", "/tmp")) / "fymesher"
    if tmp_bin.is_file():
        return tmp_bin
    return None


def run_arm(
    in_path: Path,
    budget_tris: int,
    out_obj: Path,
    *,
    template_mode: str = "auto",
    classes: list[str] | None = None,
    templates_root: Path = DEFAULT_TEMPLATES_ROOT,
    templates_dir: Path | None = None,
    external_cache: Path = DEFAULT_EXTERNAL_CACHE,
    report_path: Path | None = None,
    trim_partial: bool = True,
    stitch_mode: str = "auto",
    remesh_tool: str = "auto",
    fymesher_bin: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    if budget_tris < 100 or budget_tris > 10_000_000:
        raise ValueError(f"--budget must be in [100, 10000000], got {budget_tris}")
    if not in_path.is_file():
        raise FileNotFoundError(f"input mesh not found: {in_path}")

    out_obj = assert_safe_output_path(out_obj)
    out_dir = out_obj.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    if report_path is not None:
        report_path = assert_safe_output_path(report_path, allowed_root=out_dir)

    V_in, F_in = load_input_trimesh(in_path)

    # Backwards-compatible legacy T1 npz directory support (for test_template_spike.py)
    if templates_dir is not None and (templates_dir / "head_ict.npz").is_file() and not (templates_dir / "index.json").is_file():
        cands = ["head", "body"] if template_mode == "auto" else [template_mode]
        attempts: dict[str, Any] = {}
        accepted_fits = []
        for kind in cands:
            npz = templates_dir / ("head_ict.npz" if kind == "head" else "body_makehuman.npz")
            tpl = load_template(npz)
            res = fit_template_to_mesh(tpl, V_in, F_in, seed=seed, trim_partial=trim_partial)
            attempts[kind] = {"accepted": res["accepted"], "decline_reasons": res["decline_reasons"], "metrics": res["metrics"]}
            if res["accepted"]:
                accepted_fits.append(res)
        if accepted_fits:
            winner = max(accepted_fits, key=lambda r: r["metrics"]["input_explained_share"] - 2.0 * r["metrics"]["final_core_med"])
            lv = pick_lod_for_budget(winner["lods_fitted"], budget_tris)
            write_obj_polygons(out_obj, lv["V"], lv["Q"], header=f"FYM-T1 {winner['template_kind']} {lv['name']}")
            payload = {
                "status": "accepted", "accepted": True, "input": str(in_path), "budget_tris": int(budget_tris),
                "template_kind": winner["template_kind"], "emitted_obj": str(out_obj),
                "emitted_lod": lv["name"], "emitted_quads": lv["quads"], "emitted_tris_equiv": lv["tris_equiv"],
                "quad_share": 1.0, "stitched": False, "metrics": winner["metrics"], "attempts": attempts,
            }
        else:
            payload = {"status": "declined", "accepted": False, "input": str(in_path), "budget_tris": int(budget_tris), "emitted_obj": None, "attempts": attempts}
        if report_path is not None:
            report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    # FYM-T2 Library mode
    eff_classes = list(classes) if classes else None
    if eff_classes is None and template_mode != "auto":
        alias = {"head": "human_head", "body": "human_body"}.get(template_mode, template_mode)
        eff_classes = [alias]

    match_res = match_mesh(
        V_in,
        F_in,
        templates_root=templates_root,
        external_cache=external_cache,
        classes=eff_classes,
        seed=seed,
        trim_partial=trim_partial,
        keep_fitted_lods=True,
    )

    if match_res["accepted"]:
        win_fit = match_res["winner_fit"]
        tid = match_res["chosen_template_id"]
        tcls = match_res["chosen_class"]
        unexp = float(win_fit["metrics"]["unexplained_input_share"])
        scale_tpl = float(win_fit["metrics"]["scale_tpl"])
        mf_by_id = {m.id: m for m in discover_manifests(templates_root)}
        supports_partial = bool(mf_by_id[tid].expects.get("supports_partial", False))

        want_stitch = (stitch_mode == "always") or (
            stitch_mode == "auto" and unexp > 0.15 and (supports_partial or any(lv["was_trimmed"] for lv in win_fit["lods_fitted"]))
        )

        stitched_info: dict[str, Any] = {"stitched": False}
        chosen_lod = pick_lod_for_budget(win_fit["lods_fitted"], budget_tris)

        if want_stitch:
            st_lod = _pick_lod_for_stitch(win_fit["lods_fitted"], budget_tris)
            fbin = fymesher_bin if fymesher_bin is not None else _default_fymesher_bin()
            st_res = stitch_partial_template(
                V_in,
                F_in,
                st_lod["V_full"],
                st_lod["Q_full"],
                scale_tpl,
                budget_tris,
                fymesher_bin=fbin,
                remesh_tool=remesh_tool,
                work_dir=out_dir,
            )
            if st_res["stitched"]:
                chosen_lod = st_lod
                wq = st_res["weld_quality"]
                header = (
                    f"FYM-T2 stitched {tid} ({win_fit['source']}, {win_fit['license']}) + {st_res['remainder_tool']}\n"
                    f"template_LOD={st_lod['name']} tpl_Q={st_res['template_quads']} rem_T={st_res['remainder_tris']} "
                    f"seam_faces={st_res['seam_face_count']} budget={budget_tris} "
                    f"t_junctions={wq.get('t_junctions')} flipped={wq.get('flipped_faces')}"
                )
                write_obj_polygons(out_obj, st_res["V"], st_res["faces"], header=header)
                stitched_info = {
                    "stitched": True,
                    "remainder_tool": st_res["remainder_tool"],
                    "template_quads": st_res["template_quads"],
                    "remainder_tris": st_res["remainder_tris"],
                    "loops_stitched": st_res["loops_stitched"],
                    "seam_face_count": st_res["seam_face_count"],
                    "weld_quality": wq,
                }
            else:
                stitched_info = {"stitched": False, "stitch_skip_reason": st_res.get("reason", "unknown")}

        if not stitched_info["stitched"]:
            header = (
                f"FYM-T2 fitted {tid} ({win_fit['source']}, {win_fit['license']})\n"
                f"LOD={chosen_lod['name']} quads={chosen_lod['quads']} tris_equiv={chosen_lod['tris_equiv']} "
                f"budget={budget_tris} trimmed={chosen_lod['was_trimmed']}"
            )
            write_obj_polygons(out_obj, chosen_lod["V"], chosen_lod["Q"], header=header)
            emitted_quads = chosen_lod["quads"]
            emitted_tris_equiv = chosen_lod["tris_equiv"]
            quad_share = 1.0
        else:
            wq = stitched_info["weld_quality"]
            emitted_quads = wq["total_quads"]
            emitted_tris_equiv = wq["total_tris_equiv"]
            quad_share = wq["quad_share"]

        payload = {
            "status": "accepted",
            "accepted": True,
            "input": str(in_path),
            "budget_tris": int(budget_tris),
            "template_id": tid,
            "template_class": tcls,
            "template_kind": tcls,
            "template_source": win_fit["source"],
            "template_license": win_fit["license"],
            "emitted_obj": str(out_obj),
            "emitted_lod": chosen_lod["name"],
            "emitted_quads": int(emitted_quads),
            "emitted_tris_equiv": int(emitted_tris_equiv),
            "quad_share": float(quad_share),
            "emitted_partial_trim": bool(chosen_lod["was_trimmed"]),
            "unexplained_input_share": unexp,
            "stitched": stitched_info["stitched"],
            "stitch_info": stitched_info,
            "metrics": win_fit["metrics"],
            "feature_loop_alignment": win_fit["feature_loop_alignment"],
            "timings_s": win_fit["timings_s"],
            "match_wall_s": match_res["wall_s"],
            "candidates_total": match_res["candidates_total"],
            "candidates_after_prefilter": match_res["candidates_after_prefilter"],
            "ranking": match_res["ranking"],
        }
    else:
        payload = {
            "status": "declined",
            "accepted": False,
            "reason": "no library template passed pre-filter and strict gate",
            "input": str(in_path),
            "budget_tris": int(budget_tris),
            "emitted_obj": None,
            "stitched": False,
            "match_wall_s": match_res["wall_s"],
            "candidates_total": match_res["candidates_total"],
            "candidates_after_prefilter": match_res["candidates_after_prefilter"],
            "input_descriptor": match_res["input_descriptor"],
            "ranking": match_res["ranking"],
        }

    if report_path is not None:
        report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description="FYM-T2 template library bounded fitting + stitching arm.")
    ap.add_argument("input", type=Path, help="Input mesh (.obj/.glb/.gltf/.stl/.ply)")
    ap.add_argument("--budget", type=int, required=True, help="Target triangle budget")
    ap.add_argument("-o", "--out", type=Path, required=True, help="Output .obj path (written only if accepted)")
    ap.add_argument("--classes", type=str, default=None, help="Comma-separated class/id subset")
    ap.add_argument("--template", type=str, default="auto", help="Legacy single-template selector (auto|head|body|<id>)")
    ap.add_argument("--templates-root", type=Path, default=DEFAULT_TEMPLATES_ROOT)
    ap.add_argument("--templates-dir", type=Path, default=None, help="Legacy T1 .npz template directory")
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_EXTERNAL_CACHE)
    ap.add_argument("--stitch", choices=("auto", "always", "never"), default="auto")
    ap.add_argument("--remesh-tool", choices=("auto", "remesh-budget", "decimate"), default="auto")
    ap.add_argument("--fymesher-bin", type=Path, default=None)
    ap.add_argument("--report", type=Path, default=None, help="Optional JSON report path inside out dir")
    ap.add_argument("--no-trim-partial", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    classes = [c.strip() for c in args.classes.split(",") if c.strip()] if args.classes else None
    try:
        payload = run_arm(
            args.input,
            args.budget,
            args.out,
            template_mode=args.template,
            classes=classes,
            templates_root=args.templates_root,
            templates_dir=args.templates_dir,
            external_cache=args.cache_dir,
            report_path=args.report,
            trim_partial=not args.no_trim_partial,
            stitch_mode=args.stitch,
            remesh_tool=args.remesh_tool,
            fymesher_bin=args.fymesher_bin,
            seed=args.seed,
        )
    except Exception as exc:
        err = {"status": "error", "accepted": False, "error": str(exc)}
        print(json.dumps(err))
        print(f"template_arm: error: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
