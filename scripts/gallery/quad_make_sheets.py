#!/usr/bin/env python3
"""Generate Blender render jobs, PIL sheet specs, and index.md for FYM-Q1.

Reads merged experiment summaries under --work-dir (e.g. $TMPDIR/quad_runs),
writes render_jobs.json and sheet_specs.json, and generates out/quads_v01/index.md.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

BENCH_ROOT = Path(os.environ.get("FYMESHER_BENCH_DIR", os.path.expanduser("~/.cache/fymesher-bench")))

MODELS: dict[str, dict[str, Any]] = {
    "gearbox": {
        "title": "Gearbox (hard-surface, genus 78, 128.6k tris)",
        "input": "raw/quadwild300-gearbox/gearbox.obj",
        "swap_yz": False,
        "compare": {"azim_deg": 40.0, "elev_deg": 28.0, "zoom": 1.15},
        "closeup": {"azim_deg": 40.0, "elev_deg": 24.0, "zoom": 2.4, "focus_rel": [0.12, 0.08, -0.04]},
        "closeup_desc": "bolt-hole flange, cutaway port & intersecting ribs (2.4x zoom)",
        "best_arm": {20000: "quad_default", 5000: "quad_default", 1500: "quad_default"},
        "extra_compare_col": None,
    },
    "flight_helmet": {
        "title": "Flight Helmet (multi-part, 85 comps, 94.7k tris)",
        "input": "raw/khr-flight-helmet/FlightHelmet.gltf",
        "swap_yz": True,
        "compare": {"azim_deg": -55.0, "elev_deg": 18.0, "zoom": 1.12},
        "closeup": {"azim_deg": -55.0, "elev_deg": 14.0, "zoom": 2.4, "focus_rel": [0.0, -0.05, 0.18]},
        "closeup_desc": "goggles, oxygen mask & upper hose junction (2.4x zoom)",
        "best_arm": {20000: "quad_default", 5000: "quad_default", 1500: "quad_hardsurface"},
        "extra_compare_col": None,
    },
    "armadillo": {
        "title": "Stanford Armadillo (organic character, 345.9k tris)",
        "input": "converted/stanford-armadillo.obj",
        "swap_yz": True,
        "compare": {"azim_deg": 115.0, "elev_deg": 16.0, "zoom": 1.15},
        "closeup": {"azim_deg": 110.0, "elev_deg": 14.0, "zoom": 2.5, "focus_rel": [-0.02, 0.06, 0.24]},
        "closeup_desc": "head, snout, ears & shoulder armor (2.5x zoom)",
        "best_arm": {20000: "quad_default", 5000: "quad_organic", 1500: "quad_default"},
        "extra_compare_col": None,
    },
    "helen_bust": {
        "title": "Helen Keller Bust (open photoscan, 150.0k tris, 529 bnd)",
        "input": "raw/si-helen-keller-bust/HK_NPG_75_16-150k-4096.glb",
        "swap_yz": True,
        "compare": {"azim_deg": -65.0, "elev_deg": 14.0, "zoom": 1.12},
        "closeup": {"azim_deg": -65.0, "elev_deg": 12.0, "zoom": 2.4, "focus_rel": [-0.03, 0.02, 0.24]},
        "closeup_desc": "face mask, eyes/lips & open back rim (2.4x zoom)",
        "best_arm": {20000: "quad_scan_open", 5000: "quad_scan_open", 1500: "quad_scan_open"},
        "extra_compare_col": "quad_scan_open",
    },
    "gopro_clamp": {
        "title": "GoPro Clamp (CAD sharp creases, genus 5, 47.4k tris)",
        "input": "converted/t10k-1483721-gopro-longboard-clamp.obj",
        "swap_yz": False,
        "compare": {"azim_deg": -55.0, "elev_deg": 26.0, "zoom": 1.15},
        "closeup": {"azim_deg": -52.0, "elev_deg": 24.0, "zoom": 2.6, "focus_rel": [-0.04, 0.0, 0.12]},
        "closeup_desc": "3-prong GoPro mount, sharp chamfers & bolt bore (2.6x zoom)",
        "best_arm": {20000: "quad_hardsurface", 5000: "quad_default", 1500: "quad_default"},
        "extra_compare_col": None,
    },
    "double_shell_gear": {
        "title": "Double-Shell Gear (synthetic 2-shell, 178.4k tris, 48.5% hid)",
        "input": "synthetic/meshes/double_shell_24__gen.glb",
        "swap_yz": False,
        "compare": {"azim_deg": 35.0, "elev_deg": 38.0, "zoom": 1.15},
        "closeup": {"azim_deg": 35.0, "elev_deg": 30.0, "zoom": 2.3, "focus_rel": [0.16, 0.08, 0.04]},
        "closeup_desc": "gear tooth tips, root fillets & planar cap (2.3x zoom)",
        "best_arm": {20000: "quad_default", 5000: "quad_default", 1500: "quad_default"},
        "extra_compare_col": None,
    },
}

BUDGETS = [20000, 5000, 1500]


def _obj_bbox(path: str, swap_yz: bool) -> list[list[float]]:
    xs, ys, zs = [], [], []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("v "):
                p = line.split()
                if len(p) >= 4:
                    x, y, z = float(p[1]), float(p[2]), float(p[3])
                    if swap_yz:
                        x, y, z = x, -z, y
                    xs.append(x)
                    ys.append(y)
                    zs.append(z)
    return [[min(xs), min(ys), min(zs)], [max(xs), max(ys), max(zs)]]


def _load_merged(work_dir: Path) -> dict[tuple[str, str, int], dict[str, Any]]:
    merged: dict[tuple[str, str, int], dict[str, Any]] = {}
    for fn in [
        "summary_spec_baseline.json",
        "summary_spec_base_retry3.json",
        "summary_spec_stage2_final.json",
        "summary_spec_stage2_retry4.json",
    ]:
        p = work_dir / fn
        if not p.exists():
            continue
        for r in json.loads(p.read_text(encoding="utf-8")):
            merged[(r["arm"], r["model"], int(r["budget"]))] = r
    return merged


def _cell_sub(r: dict[str, Any], compact: bool = False) -> str:
    m = r["metrics"]
    qq = m["quad_quality"]
    sg = m["singularities"]
    bs = m.get("bench_score") or {}
    mv = bs.get("mean_vis")
    iou = bs.get("sil_iou_min")
    hid = bs.get("hidden_area_share")
    if compact:
        mv_s = f"mv={mv:.4f}" if mv is not None else "mv=-"
        hid_s = f" hid={hid*100:.0f}%" if hid is not None and hid >= 0.05 else ""
        return (
            f"{m['n_quads']}Q+{m['n_tris']}T ({m['quad_share']*100:.0f}%) "
            f"SJ={qq['scaled_jacobian_mean']:.2f} {mv_s}{hid_s}"
        )
    mv_s = f"mv={mv:.5f}" if mv is not None else "mv=-"
    iou_s = f"IoU={iou:.3f}" if iou is not None else ""
    hid_s = f" hid={hid*100:.0f}%" if hid is not None and hid >= 0.05 else ""
    return (
        f"{m['n_quads']}Q+{m['n_tris']}T ({m['quad_share']*100:.1f}%) "
        f"SJ={qq['scaled_jacobian_mean']:.2f} irr={sg['irregular_interior_share']*100:.0f}% "
        f"{mv_s} {iou_s}{hid_s}"
    )


def _arm_label(arm: str, budget: int, compact: bool = False) -> str:
    if compact:
        pretty = {
            "base_remesh_qd": "Old Builtin",
            "quad_default": "quad_default",
            "quad_hardsurface": "quad_hardsurface",
            "quad_organic": "quad_organic",
            "quad_scan_open": "quad_scan_open",
        }.get(arm, arm)
        return f"{pretty} [B={budget}]"
    pretty = {
        "base_remesh_qd": "Old Builtin (remesh-quad-dominant)",
        "quad_default": "New Default (quad_default)",
        "quad_hardsurface": "New Variant (quad_hardsurface)",
        "quad_organic": "New Variant (quad_organic)",
        "quad_scan_open": "New Variant (quad_scan_open)",
    }.get(arm, arm)
    return f"{pretty}  [B={budget}]"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work-dir", type=Path, required=True, help="Experiment work dir ($TMPDIR/quad_runs)")
    ap.add_argument("--frames-dir", type=Path, required=True, help="Rendered frame PNG directory ($TMPDIR/sheet_frames)")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output sheets directory (e.g. out/quads_v01)")
    ap.add_argument("--jobs-out", type=Path, required=True, help="Output JSON for quad_render_sheets.py --render-frames")
    ap.add_argument("--sheets-out", type=Path, required=True, help="Output JSON for quad_render_sheets.py --compose-sheets")
    ap.add_argument("--max-bytes", type=int, default=300_000, help="Per-JPEG byte cap (default 300 KB so 12 sheets < 4 MB)")
    args = ap.parse_args()

    merged = _load_merged(args.work_dir)
    jobs: list[dict[str, Any]] = []
    seen_png: set[str] = set()
    sheets: list[dict[str, Any]] = []

    def add_job(png: Path, mesh: str, swap_yz: bool, ref_bbox: list[list[float]], cam: dict[str, Any], *, is_input: bool, width: int, height: int) -> str:
        spng = str(png)
        if spng not in seen_png:
            seen_png.add(spng)
            jobs.append({
                "mesh": mesh,
                "out_png": spng,
                "width": width,
                "height": height,
                "swap_yz": swap_yz,
                "ref_bbox": ref_bbox,
                "wireframe": not is_input,
                "tint_tris": not is_input,
                "azim_deg": cam["azim_deg"],
                "elev_deg": cam["elev_deg"],
                "zoom": cam["zoom"],
                "focus_rel": cam.get("focus_rel", [0.0, 0.0, 0.0]),
            })
        return spng

    index_lines = [
        "# FYM-Q1 Quad Remeshing Visual Sheets (`quads_v01`)",
        "",
        "All renders use headless Blender Workbench (Studio + Cavity + Material: cool clay = quads, coral orange = leftover triangles, dark ink = exact polygon edges). Budgets count triangle-equivalents (`1 quad = 2 tris`): **20,000 / 5,000 / 1,500** (`~10k / 2.5k / 750` quads).",
        "",
        "| Model | Comparison Sheet (3 budgets) | Close-up Sheet (5k & 1.5k) | Key Finding |",
        "|---|---|---|---|",
    ]

    key_notes = {
        "gearbox": "Old builtin times out >600s at 20k; `quad_default` finishes in 171s (`88.7%` quads, `SJ=0.762`, `IoU=0.984`) and adds `+15 pts` quads at 5k/1.5k.",
        "flight_helmet": "`quad_default` keeps all 85 parts (`strip=false`), lifts 5k quads `77% -> 90%`, cuts `mean_vis` 2.6× (`0.00265 -> 0.00102`), `1.5k` quads `60% -> 85%` (`quad_hardsurface`).",
        "armadillo": "`quad_default` runs 3× faster at 20k (`149s` vs `444s`), lifts quads `93.2% -> 96.6%`, cuts `haus_vis` 2.2× and singularities `-29%`.",
        "helen_bust": "Exposes S1c voxel-close open-shell slab bug (`hid=18.5%`, `ndev=76°`); `quad_scan_open` (`close=off`) cuts `mean_vis` **22×**, `haus_vis` **7.2×**, `hid=0%`, `SJ=0.883`.",
        "gopro_clamp": "Fixes sparse-CAD collapse (`45%` quads / `SJ=0.339` / 28% budget -> `95.8%` quads / `SJ=0.906` / 100% budget; `quad_hardsurface` at 20k hits `97.0%` quads, `SJ=0.931`, `irr=10.2%`).",
        "double_shell_gear": "Old builtin times out >600s at 20k and wastes `49.5%` area on inner shell; `quad_default` strips inner shell (`hid=0.0%`), finishes 20k (`96.8%` quads, `SJ=0.882`).",
    }

    for mod_id, cfg in MODELS.items():
        swap_yz = bool(cfg["swap_yz"])
        in_mesh = str(BENCH_ROOT / cfg["input"])
        ref_r = merged[("quad_default", mod_id, 5000)]
        ref_bbox = _obj_bbox(ref_r["metrics"]["obj"], swap_yz)

        extra_col = cfg["extra_compare_col"]
        n_cols = 4 if extra_col else 3
        cell_w = 400 if n_cols == 4 else 520
        cell_h = 350 if n_cols == 4 else 430

        # ---- Comparison sheet (3 budgets x 3 or 4 cols) ----
        in_png = add_job(
            args.frames_dir / mod_id / "cmp_input.png",
            in_mesh, swap_yz, ref_bbox, cfg["compare"],
            is_input=True, width=cell_w, height=cell_h,
        )
        cmp_rows = []
        for bud in BUDGETS:
            row_cells = [{
                "png": in_png,
                "label": f"Input Reference  [target B={bud}]",
                "sub": f"~{bud//2} quads target ({bud} tri-equiv)",
            }]
            arms_to_show = ["base_remesh_qd", "quad_default"] if extra_col else ["base_remesh_qd", cfg["best_arm"][bud]]
            if extra_col:
                arms_to_show.append(extra_col)
            for ci, arm in enumerate(arms_to_show):
                r = merged.get((arm, mod_id, bud))
                is_winner = (arm == cfg["best_arm"][bud])
                if r and r.get("ok"):
                    png = add_job(
                        args.frames_dir / mod_id / f"cmp_{arm}_b{bud}.png",
                        r["metrics"]["obj"], swap_yz, ref_bbox, cfg["compare"],
                        is_input=False, width=cell_w, height=cell_h,
                    )
                    row_cells.append({
                        "png": png,
                        "label": _arm_label(arm, bud, compact=(n_cols == 4)),
                        "sub": _cell_sub(r, compact=(n_cols == 4)),
                        "highlight": is_winner,
                    })
                else:
                    err = r.get("error", "FAILED") if r else "MISSING"
                    row_cells.append({
                        "png": None,
                        "label": _arm_label(arm, bud, compact=(n_cols == 4)),
                        "sub": f"FAILED: {err}",
                        "fail": f"TIMEOUT ({int(r.get('wall_s') or 600)}s)" if "timeout" in str(err).lower() else str(err),
                    })
            cmp_rows.append(row_cells)

        sheets.append({
            "out_jpg": str(args.out_dir / f"{mod_id}_compare.jpg"),
            "title": f"FYM-Q1 Comparison — {cfg['title']}",
            "subtitle": "Cool clay = quads | Coral orange = leftover triangles | Dark ink = exact polygon edges | Budgets = 20k / 5k / 1.5k tri-equiv",
            "width": 1600,
            "max_bytes": args.max_bytes,
            "rows": cmp_rows,
        })

        # ---- Close-up sheet (2 budgets: 5k & 1.5k x 3 cols) ----
        cu_in_png = add_job(
            args.frames_dir / mod_id / "cu_input.png",
            in_mesh, swap_yz, ref_bbox, cfg["closeup"],
            is_input=True, width=520, height=430,
        )
        cu_rows = []
        for bud in (5000, 1500):
            row_cells = [{
                "png": cu_in_png,
                "label": f"Input Close-up  [B={bud}]",
                "sub": cfg["closeup_desc"],
            }]
            for arm in ("base_remesh_qd", cfg["best_arm"][bud]):
                r = merged.get((arm, mod_id, bud))
                is_winner = (arm == cfg["best_arm"][bud])
                if r and r.get("ok"):
                    png = add_job(
                        args.frames_dir / mod_id / f"cu_{arm}_b{bud}.png",
                        r["metrics"]["obj"], swap_yz, ref_bbox, cfg["closeup"],
                        is_input=False, width=520, height=430,
                    )
                    row_cells.append({
                        "png": png,
                        "label": _arm_label(arm, bud),
                        "sub": _cell_sub(r),
                        "highlight": is_winner,
                    })
                else:
                    err = r.get("error", "FAILED") if r else "MISSING"
                    row_cells.append({
                        "png": None,
                        "label": _arm_label(arm, bud),
                        "sub": f"FAILED: {err}",
                        "fail": str(err),
                    })
            cu_rows.append(row_cells)

        sheets.append({
            "out_jpg": str(args.out_dir / f"{mod_id}_closeup.jpg"),
            "title": f"FYM-Q1 Close-up — {cfg['title']}",
            "subtitle": f"Hardest region: {cfg['closeup_desc']} | Rows: 5,000 (~2.5k quads) and 1,500 (~750 quads)",
            "width": 1600,
            "max_bytes": args.max_bytes,
            "rows": cu_rows,
        })

        index_lines.append(
            f"| **{mod_id}** | [{mod_id}_compare.jpg]({mod_id}_compare.jpg) | "
            f"[{mod_id}_closeup.jpg]({mod_id}_closeup.jpg) | {key_notes[mod_id]} |"
        )

    args.jobs_out.parent.mkdir(parents=True, exist_ok=True)
    args.jobs_out.write_text(json.dumps(jobs, indent=2), encoding="utf-8")
    args.sheets_out.write_text(json.dumps(sheets, indent=2), encoding="utf-8")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "index.md").write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(jobs)} render jobs -> {args.jobs_out}")
    print(f"Wrote {len(sheets)} sheet specs -> {args.sheets_out}")
    print(f"Wrote {args.out_dir / 'index.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
