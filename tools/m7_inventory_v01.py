#!/usr/bin/env python3
"""Inventory out/m7_v01 per prop x LOD x arm (read-only, no mesh runs).

Walks --root (e.g. out/m7_v01) and reports, per prop x LOD x arm:
  - candidate mesh present (out.glb)
  - run exit code and wall-clock seconds (from arm.time /usr/bin/time -v, fallback _meta.json)
  - tris / budget / at_budget
  - scored status and which gate metrics exist (B, K, IoU, Rake, F1, Col)
Plus a per-prop completeness summary table.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

FY_ROOT = Path(__file__).resolve().parents[1]
if str(FY_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(FY_ROOT / "tools"))

import m6_game_props_eval_v01 as EV  # noqa: E402
import m7_run_v01 as M7  # noqa: E402

PROP_ORDER = ("barrel", "crate", "cooler", "shotgun", "shambler")
ROUTER_SLUGS = ["route_k3", "route_k5"]
EXTRA_SLUGS = ["builtin_game_multipart", "protect_feat_cli", "protect_feat_qem85", "quad_flow"]
CORE_ARMS_M7B = ("route_k3", "builtin_decimate", "builtin_game_multipart", "game_qem_balanced")

_ELAPSED_RE = re.compile(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\):\s*([0-9:.]+)")
_EXIT_RE = re.compile(r"Exit status:\s*(-?\d+)")
_RSS_RE = re.compile(r"Maximum resident set size \(kbytes\):\s*(\d+)")


def parse_elapsed_seconds(s: str) -> float | None:
    parts = s.strip().split(":")
    try:
        if len(parts) == 2:
            return round(int(parts[0]) * 60 + float(parts[1]), 2)
        if len(parts) == 3:
            return round(int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2]), 2)
        if len(parts) == 1:
            return round(float(parts[0]), 2)
    except ValueError:
        return None
    return None


def parse_time_log(time_path: Path) -> dict[str, Any]:
    """Parse /usr/bin/time -v output into {rc, wall_s, peak_kb}."""
    out: dict[str, Any] = {"rc": None, "wall_s": None, "peak_kb": None, "time_log_present": False}
    if not time_path.is_file():
        return out
    try:
        txt = time_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return out
    out["time_log_present"] = True
    m_rc = _EXIT_RE.search(txt)
    if m_rc:
        out["rc"] = int(m_rc.group(1))
    m_el = _ELAPSED_RE.search(txt)
    if m_el:
        out["wall_s"] = parse_elapsed_seconds(m_el.group(1))
    m_rss = _RSS_RE.search(txt)
    if m_rss:
        out["peak_kb"] = int(m_rss.group(1))
    return out


def jload(p: Path) -> Any:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def expected_slugs() -> list[str]:
    pool_slugs = [M7.arm_slug(a) for a in M7.load_router_pool()]
    return ROUTER_SLUGS + EXTRA_SLUGS + pool_slugs


def collect_inventory(root: Path, slugs: list[str] | None = None) -> dict[str, Any]:
    """Walk `root` and return structured inventory across all 5 props x 3 LODs x slugs."""
    if slugs is None:
        slugs = expected_slugs()
    slug_list = list(slugs)

    cells: list[dict[str, Any]] = []
    prop_summaries: dict[str, dict[str, Any]] = {}

    for short in PROP_ORDER:
        cfg = EV.PROPS[short]
        gdir = root / "geo" / short
        canon_map = jload(gdir / "_canon_map.json") or {}
        score_items = (jload(root / "score" / short / "score_merged.json") or {}).get("items", {})

        # Include any extra slug directories found on disk beyond expected list
        disk_slugs = sorted(d.name for d in gdir.iterdir() if d.is_dir()) if gdir.is_dir() else []
        prop_slugs = list(slug_list)
        for ds in disk_slugs:
            if ds not in prop_slugs:
                prop_slugs.append(ds)

        counts = {
            "prop": cfg["id"],
            "short": short,
            "total": 0,
            "mesh_present": 0,
            "meta_present": 0,
            "run_ok": 0,
            "at_budget": 0,
            "gated": 0,
            "scored": 0,
            "baked": 0,
            "measured": 0,
            "all_gate_metrics": 0,
            "missing_mesh": 0,
            "missing_score": 0,
            "core4_total": 0,
            "core4_mesh": 0,
            "core4_scored": 0,
            "core4_measured": 0,
        }

        for slug in prop_slugs:
            for L in (0, 1, 2):
                ldir = gdir / slug / f"L{L}"
                glb_p = ldir / "out.glb"
                meta_p = ldir / "_meta.json"
                time_p = ldir / "arm.time"

                mesh_present = glb_p.is_file() and glb_p.stat().st_size > 0
                meta = jload(meta_p)
                tinfo = parse_time_log(time_p)

                rc = tinfo["rc"] if tinfo["rc"] is not None else (meta.get("rc") if meta else None)
                wall_s = tinfo["wall_s"] if tinfo["wall_s"] is not None else (meta.get("wall_s") if meta else None)
                status = meta.get("status") if meta else ("incomplete_no_meta" if ldir.is_dir() else "missing")
                tris = meta.get("tris") if meta else None
                at_budget = bool(meta.get("at_budget")) if meta else False
                budget = int(cfg["budgets"][L])

                item_key = f"m7_{slug}_L{L}"
                ckey = canon_map.get(item_key, item_key)
                sc = score_items.get(ckey)
                kg = jload(root / "gate" / short / f"kgate_{ckey}" / "gate.json")
                brec = jload(root / "bake_out" / short / f"{ckey}_record.json")
                meas = jload(root / "measure" / short / f"{ckey}_measure.json")
                ml = (meas.get("lods") or [None])[0] if meas else None

                has_b = tris is not None
                has_k = kg is not None and "ok" in kg
                has_iou = sc is not None and sc.get("s1_iou_mean") is not None
                has_rake = sc is not None and sc.get("c_mad_flt") is not None
                has_f1 = sc is not None and sc.get("b_f1") is not None
                has_col = ml is not None and ml.get("colour_mad_ratio") is not None

                metrics_present: list[str] = []
                if has_b:
                    metrics_present.append("B")
                if has_k:
                    metrics_present.append("K")
                if has_iou:
                    metrics_present.append("IoU")
                if has_rake:
                    metrics_present.append("Rake")
                if has_f1:
                    metrics_present.append("F1")
                if has_col:
                    metrics_present.append("Col")

                scored = bool(has_iou and has_rake and has_f1)
                baked = brec is not None
                measured = has_col
                all_gm = bool(has_b and has_iou and has_rake and has_f1 and has_col)

                cell = {
                    "prop": cfg["id"],
                    "short": short,
                    "lod": L,
                    "budget": budget,
                    "slug": slug,
                    "item_key": item_key,
                    "canon_key": ckey,
                    "mesh_present": mesh_present,
                    "meta_present": meta is not None,
                    "time_log_present": tinfo["time_log_present"],
                    "rc": rc,
                    "wall_s": wall_s,
                    "status": status,
                    "tris": tris,
                    "at_budget": at_budget,
                    "gated": has_k,
                    "scored": scored,
                    "baked": baked,
                    "measured": measured,
                    "all_gate_metrics": all_gm,
                    "metrics": metrics_present,
                }
                cells.append(cell)

                counts["total"] += 1
                if mesh_present:
                    counts["mesh_present"] += 1
                else:
                    counts["missing_mesh"] += 1
                if meta is not None:
                    counts["meta_present"] += 1
                if rc == 0 and status == "ok":
                    counts["run_ok"] += 1
                if at_budget:
                    counts["at_budget"] += 1
                if has_k:
                    counts["gated"] += 1
                if scored:
                    counts["scored"] += 1
                else:
                    counts["missing_score"] += 1
                if baked:
                    counts["baked"] += 1
                if measured:
                    counts["measured"] += 1
                if all_gm:
                    counts["all_gate_metrics"] += 1

                if slug in CORE_ARMS_M7B:
                    counts["core4_total"] += 1
                    if mesh_present:
                        counts["core4_mesh"] += 1
                    if scored:
                        counts["core4_scored"] += 1
                    if measured:
                        counts["core4_measured"] += 1

        prop_summaries[short] = counts

    return {
        "root": str(root),
        "expected_slugs": slug_list,
        "prop_summaries": prop_summaries,
        "cells": cells,
    }


def format_summary_markdown(inv: dict[str, Any]) -> str:
    lines = [
        "| prop | total cells | mesh present | meta ok | at budget | game gate | scored (IoU/Rake/F1) | measured (Col) | missing mesh | core-4 (mesh/scored/meas of 12) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for short in PROP_ORDER:
        c = inv["prop_summaries"][short]
        lines.append(
            f"| `{c['prop']}` (`{short}`) | {c['total']} | {c['mesh_present']} | {c['run_ok']} | {c['at_budget']} | "
            f"{c['gated']} | {c['scored']} | {c['measured']} | {c['missing_mesh']} | "
            f"{c['core4_mesh']}/{c['core4_scored']}/{c['core4_measured']} |"
        )
    return "\n".join(lines)


def format_detail_table(inv: dict[str, Any], *, prop_filter: str | None = None, only_missing: bool = False) -> str:
    lines = [
        "| prop | LOD | arm | mesh | rc | wall_s | status | tris/budget | scored | metrics |",
        "|---|---:|---|---|---:|---:|---|---|---|---|",
    ]
    for c in inv["cells"]:
        if prop_filter and c["short"] != prop_filter:
            continue
        if only_missing and c["mesh_present"] and c["all_gate_metrics"]:
            continue
        rc_s = "-" if c["rc"] is None else str(c["rc"])
        ws_s = "-" if c["wall_s"] is None else f"{c['wall_s']:.2f}"
        tb = f"{c['tris']}/{c['budget']}" if c["tris"] is not None else f"-/{c['budget']}"
        if c["tris"] is not None and not c["at_budget"]:
            tb += " OVER"
        lines.append(
            f"| {c['short']} | L{c['lod']} | `{c['slug']}` | {'Y' if c['mesh_present'] else 'N'} | "
            f"{rc_s} | {ws_s} | {c['status']} | {tb} | {'Y' if c['scored'] else 'N'} | "
            f"{','.join(c['metrics']) or '-'} |"
        )
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Inventory out/m7_v01 per prop x LOD x arm (read-only)")
    p.add_argument("--root", default=str(FY_ROOT / "out/m7_v01"))
    p.add_argument("--prop", default=None, help="Filter detail table to one prop short name")
    p.add_argument("--summary-only", action="store_true")
    p.add_argument("--only-missing", action="store_true")
    p.add_argument("--json-out", default=None)
    args = p.parse_args()

    inv = collect_inventory(Path(args.root))
    print("## Per-Prop Completeness Summary")
    print(format_summary_markdown(inv))
    if not args.summary_only:
        print("\n## Per Prop x LOD x Arm Inventory")
        print(format_detail_table(inv, prop_filter=args.prop, only_missing=args.only_missing))
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(inv, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
