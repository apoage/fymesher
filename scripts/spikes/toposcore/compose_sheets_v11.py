"""Render & compose <600 KB JPEG disagreement sheets under out/toposcore_v11/.

For every (model, budget) case where the evaluated selection rule(s) disagree with the pre-run
modeller prior label, renders headless Blender wire-over-shaded tiles via ONE batched
`orch-res run blender -- timeout -s KILL 900 blender -b --factory-startup -P scripts/spikes/template/blender_render_tile.py`
lease and composes a clean side-by-side JPEG (< 580 KB) comparing Input, Prior, Rule Pick, and
strongest remaining candidate(s).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from toposcore.mesh_io import load_poly_mesh
from toposcore.oos_priors_v11 import OOS_MODELS

REPO_ROOT = Path(__file__).resolve().parents[3]
RENDER_SCRIPT = REPO_ROOT / "scripts/spikes/template/blender_render_tile.py"
MAX_JPEG_BYTES = 580_000


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    paths = (
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf")
        if bold
        else ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf")
    )
    for p in paths:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _save_jpeg_under_limit(img: Image.Image, out_path: Path, max_bytes: int = MAX_JPEG_BYTES) -> tuple[int, int]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".jpg.part")
    for q in (88, 84, 78, 72, 66, 58, 50, 42):
        img.save(tmp, "JPEG", quality=q, optimize=True, subsampling=1)
        sz = tmp.stat().st_size
        if sz <= max_bytes:
            os.replace(tmp, out_path)
            return sz, q
    for q in (48, 40, 32):
        img.save(tmp, "JPEG", quality=q, optimize=True, subsampling=2)
        sz = tmp.stat().st_size
        if sz <= max_bytes:
            os.replace(tmp, out_path)
            return sz, q
    os.replace(tmp, out_path)
    return out_path.stat().st_size, 32


def _placeholder_tile(size: int, title: str, lines: list[str]) -> Image.Image:
    im = Image.new("RGB", (size, size), (42, 46, 56))
    dr = ImageDraw.Draw(im)
    fb = _font(22, bold=True)
    fs = _font(13, bold=False)
    tw = dr.textlength(title, font=fb)
    dr.text(((size - tw) / 2, size * 0.36), title, fill=(255, 210, 210), font=fb)
    y = int(size * 0.48)
    for ln in lines:
        w = dr.textlength(ln, font=fs)
        dr.text(((size - w) / 2, y), ln, fill=(220, 224, 232), font=fs)
        y += 20
    return im


def _rotated_bbox(obj_path: Path, rot_deg: tuple[float, float, float]) -> tuple[list[float], list[float]]:
    pm = load_poly_mesh(obj_path, weld=False)
    R = Rotation.from_euler("xyz", rot_deg, degrees=True).as_matrix()
    Vr = pm.V @ R.T
    return Vr.min(axis=0).tolist(), Vr.max(axis=0).tolist()


def render_and_compose_disagreements(
    oos_json: Path,
    inputs_manifest_json: Path,
    sheets_dir: Path,
    work_dir: Path,
    *,
    variants_to_check: tuple[str, ...] = ("tq1_abs", "mixed_3x_abs", "budget_sqrt", "mixed_budget_sqrt"),
    primary_variant: str = "mixed_budget_sqrt",
    include_any_variant_disagreement: bool = True,
    tile_size: int = 380,
) -> list[dict[str, Any]]:
    data = json.loads(oos_json.read_text(encoding="utf-8"))
    in_manifest = json.loads(inputs_manifest_json.read_text(encoding="utf-8"))
    sheets_dir.mkdir(parents=True, exist_ok=True)
    tiles_dir = work_dir / "disagree_tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)

    # Identify every disagreement case
    disagree_cases: list[dict[str, Any]] = []
    for c in data["cases"]:
        if include_any_variant_disagreement:
            is_dis = any(not c["agree"][v] for v in variants_to_check)
        else:
            is_dis = not c["agree"][primary_variant]
        if is_dis:
            disagree_cases.append(c)

    print(f"[sheets] Found {len(disagree_cases)} disagreement cases across {variants_to_check}", flush=True)
    if not disagree_cases:
        return []

    # Cache rotated bbox per model
    bbox_cache: dict[str, tuple[list[float], list[float]]] = {}
    render_jobs: list[dict[str, Any]] = []
    seen_tile_ids: set[str] = set()
    case_panels: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []

    for c in disagree_cases:
        model = c["model"]
        budget = c["budget"]
        spec = OOS_MODELS[model]
        rot = tuple(spec.get("view_rot_deg", (0.0, 0.0, 0.0)))
        azim = float(spec.get("azim_deg", 24.0))
        elev = float(spec.get("elev_deg", 14.0))
        in_obj = Path(in_manifest[model]["work30k"])  # <= 30k clean welded input for crisp clay render

        if model not in bbox_cache:
            bbox_cache[model] = _rotated_bbox(in_obj, rot)
        lo, hi = bbox_cache[model]

        # Choose up to 4 panels: Input + Prior (if avail) + unique rule picks + best other arm
        arms_by_name = {a["arm"]: a for a in c["arms"]}
        chosen_arms: list[tuple[str, str]] = []  # (arm_name, role_tag)

        def _add_arm(aname: str, role: str) -> None:
            for i, (ex_n, ex_r) in enumerate(chosen_arms):
                if ex_n == aname:
                    if role not in ex_r:
                        chosen_arms[i] = (ex_n, f"{ex_r} + {role}")
                    return
            chosen_arms.append((aname, role))

        prior = c["prior_arm"]
        if prior in arms_by_name:
            _add_arm(prior, "PRIOR")
        for v in variants_to_check:
            pk = c["picks"][v]["pick"]
            if pk and pk in arms_by_name:
                short_v = {"tq1_abs": "TQ1", "mixed_3x_abs": "MIX", "budget_sqrt": "BSQ", "mixed_budget_sqrt": "HYB"}.get(v, v)
                _add_arm(pk, short_v)
        # Fill to 3 candidate panels (+ Input = 4 total) with highest-topo remaining arm
        rem = sorted(
            [a for a in c["arms"] if a["arm"] not in {x[0] for x in chosen_arms}],
            key=lambda r: float(r["v11"]["topo_score"]),
            reverse=True,
        )
        for r in rem:
            if len(chosen_arms) >= 3:
                break
            _add_arm(r["arm"], "ALT")
        # Cap at 4 candidate panels max (+ Input = 5)
        chosen_arms = chosen_arms[:4]

        panels: list[dict[str, Any]] = []
        # Panel 0: Input
        in_tid = f"in_{model}"
        in_png = tiles_dir / f"{in_tid}.png"
        panels.append({"kind": "input", "label": f"INPUT ({model})", "png": in_png, "arm_data": None})
        if in_tid not in seen_tile_ids and not in_png.exists():
            seen_tile_ids.add(in_tid)
            render_jobs.append({
                "id": in_tid,
                "mesh_obj": str(in_obj),
                "out_png": str(in_png),
                "res_x": tile_size,
                "res_y": tile_size,
                "rot_xyz_deg": list(rot),
                "bbox_lo": lo,
                "bbox_hi": hi,
                "azim_deg": azim,
                "elev_deg": elev,
                "is_quad": False,
            })

        # Candidate panels
        for aname, role in chosen_arms:
            ad = arms_by_name[aname]
            tid = f"{model}_b{budget}_{aname}"
            png = tiles_dir / f"{tid}.png"
            sq = float(ad["v11"]["whole"].get("c9_s_quad") or 0.0)
            panels.append({"kind": "arm", "arm": aname, "label": f"{aname} [{role}]", "png": png, "arm_data": ad})
            if tid not in seen_tile_ids and not png.exists():
                seen_tile_ids.add(tid)
                render_jobs.append({
                    "id": tid,
                    "mesh_obj": ad["path"],
                    "out_png": str(png),
                    "res_x": tile_size,
                    "res_y": tile_size,
                    "rot_xyz_deg": list(rot),
                    "bbox_lo": lo,
                    "bbox_hi": hi,
                    "azim_deg": azim,
                    "elev_deg": elev,
                    "is_quad": (sq >= 0.70 and not ad.get("stitched", False)),
                })

        # If prior was unavailable (e.g., QF cancelled or template declined), add placeholder panel!
        if prior not in arms_by_name:
            panels.insert(1, {
                "kind": "missing",
                "arm": prior,
                "label": f"{prior} [PRIOR: UNAVAIL]",
                "png": None,
                "arm_data": None,
            })

        case_panels.append((c, panels))

    # Render all missing tiles in clean batches of <= 40 tiles under ONE orch-res blender lease each
    chunk_sz = 40
    for ci in range(0, len(render_jobs), chunk_sz):
        chunk = render_jobs[ci : ci + chunk_sz]
        jobs_p = work_dir / f"render_jobs_{ci // chunk_sz}.json"
        rep_p = work_dir / f"render_rep_{ci // chunk_sz}.json"
        jobs_p.write_text(json.dumps(chunk, indent=2), encoding="utf-8")
        cmd = [
            "orch-res", "run", "blender", "--",
            "timeout", "-s", "KILL", "900",
            "blender", "-b", "--factory-startup",
            "-P", str(RENDER_SCRIPT), "--", str(jobs_p), str(rep_p),
        ]
        print(f"[sheets] Rendering {len(chunk)} tiles (batch {ci // chunk_sz}) via orch-res blender...", flush=True)
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=960)
        if r.returncode != 0:
            print(f"[sheets] Blender exit={r.returncode} stderr={r.stderr[-400:]}", flush=True)

    # Compose each disagreement sheet as < 600 KB JPEG
    written: list[dict[str, Any]] = []
    f_hdr = _font(19, bold=True)
    f_sub = _font(12, bold=False)
    f_col = _font(13, bold=True)
    f_ftr = _font(11, bold=False)

    for c, panels in case_panels:
        n_p = len(panels)
        pad = 10
        hdr_h = 58
        col_h = 26
        ftr_h = 68
        W = n_p * tile_size + (n_p + 1) * pad
        H = hdr_h + col_h + tile_size + ftr_h + 2 * pad

        canvas = Image.new("RGB", (W, H), (240, 243, 248))
        dr = ImageDraw.Draw(canvas)
        dr.rectangle([0, 0, W, hdr_h], fill=(24, 29, 38))

        tag = "IN-SAMPLE" if c["in_sample"] else ("OOS-NEW" if c["is_new_model"] else "OOS-BUDGET")
        title = f"FYM-TQ2 Disagreement [{tag}]: {c['model']} @ B={c['budget']:,} | Prior={c['prior_arm']}"
        dr.text((pad, 8), title, fill=(244, 247, 252), font=f_hdr)

        picks_str = " | ".join(
            f"{v}:{c['picks'][v]['pick']}" for v in variants_to_check
        )
        dr.text((pad, 34), f"Rule picks -> {picks_str}", fill=(186, 200, 218), font=f_sub)

        for idx, pn in enumerate(panels):
            x0 = pad + idx * (tile_size + pad)
            y_col = hdr_h + pad
            y_img = y_col + col_h
            y_ftr = y_img + tile_size + 4

            # Header bar
            col_bg = (36, 94, 58) if "PRIOR" in pn["label"] else ((40, 62, 108) if pn["kind"] == "arm" else (70, 76, 88))
            dr.rectangle([x0, y_col, x0 + tile_size, y_col + col_h], fill=col_bg)
            dr.text((x0 + 6, y_col + 5), pn["label"][:44], fill=(255, 255, 255), font=f_col)

            if pn["kind"] == "missing":
                im = _placeholder_tile(tile_size, "UNAVAILABLE", [f"Arm '{pn['arm']}' failed/declined", "on this input/budget"])
            elif pn["png"] is not None and Path(pn["png"]).is_file():
                im = Image.open(pn["png"]).convert("RGB").resize((tile_size, tile_size), Image.Resampling.LANCZOS)
            else:
                im = _placeholder_tile(tile_size, "RENDER ERR", [str(pn.get("png"))])
            canvas.paste(im, (x0, y_img))

            # Footer metrics
            ad = pn.get("arm_data")
            if ad is None:
                if pn["kind"] == "input":
                    lines = [
                        f"Model: {c['model']} ({OOS_MODELS[c['model']]['category']})",
                        f"Prior: {c['prior_arm']}",
                        c["rationale"][:54],
                        c["rationale"][54:108],
                    ]
                else:
                    lines = ["Arm did not emit a mesh", f"Available: {', '.join(c['available_arms'])}"]
            else:
                v11 = ad["v11"]
                bs = ad["bench_score"]
                wh = v11["whole"]
                mv = bs.get("mean_vis")
                hv = bs.get("haus_vis")
                iou = bs.get("sil_iou_min")
                mv_s = f"{mv:.5f}" if isinstance(mv, (int, float)) else "err"
                hv_s = f"{hv:.4f}" if isinstance(hv, (int, float)) else "err"
                iou_s = f"{iou:.3f}" if isinstance(iou, (int, float)) else "err"
                scope = f"reg({v11['mask_summary']['face_share']*100:.0f}%)" if v11["primary_scope"] == "region" else "whole"
                lines = [
                    f"v1.1 [{scope}]: T={v11['topo_score']:.3f} (F={v11['follows']} U={v11['usable']:.3f})",
                    f"whole: T={wh['topo_score']:.3f} U={wh['usable']:.3f} Q={wh['quads']} T={wh['tris']} ({wh['tri_equiv']}teq)",
                    f"err: mvis={mv_s} haus={hv_s} IoU={iou_s} man={bs.get('manifold')}",
                    f"C6={wh['components']['poles']:.2f} C7={wh['components']['loop_structure']:.2f} C8={wh['components']['patch_layout']:.2f} C9={wh['components']['element_quality']:.2f}",
                ]
            for li, ln in enumerate(lines[:4]):
                dr.text((x0 + 4, y_ftr + li * 16), ln[:58], fill=(28, 32, 40), font=f_ftr)

        out_jpg = sheets_dir / f"{c['model']}_b{c['budget']}_disagree.jpg"
        sz, qual = _save_jpeg_under_limit(canvas, out_jpg)
        written.append({
            "key": c["key"],
            "jpg": str(out_jpg),
            "bytes": sz,
            "quality": qual,
            "prior": c["prior_arm"],
            "picks": {v: c["picks"][v]["pick"] for v in variants_to_check},
        })
        print(f"[sheets] Wrote {out_jpg.name} ({sz/1024:.1f} KB, q={qual})", flush=True)

    (work_dir / "sheets_manifest.json").write_text(json.dumps(written, indent=2), encoding="utf-8")
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render & compose FYM-TQ2 disagreement sheets (<600 KB JPEG).")
    ap.add_argument("--oos-json", type=Path, required=True)
    ap.add_argument("--inputs-manifest", type=Path, required=True)
    ap.add_argument("--sheets-dir", type=Path, default=REPO_ROOT / "out/toposcore_v11")
    ap.add_argument("--work-dir", type=Path, required=True)
    args = ap.parse_args(argv)

    render_and_compose_disagreements(
        args.oos_json,
        args.inputs_manifest,
        args.sheets_dir,
        args.work_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
