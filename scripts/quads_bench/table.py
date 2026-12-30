#!/usr/bin/env python3
"""FYM-Q2 tables: rows.json (run_bench.py collect) -> markdown table + W/T/L per family / Blender arm / class.

  table.py rows.json --md out.md --json summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qb  # noqa: E402

CSV_COLS = ("model", "class", "budget_q", "arm", "ok", "error", "budget_tris_run", "faces", "quads", "tris", "tri_equiv",
            "budget_ratio", "budget_flag", "quad_share", "sj_mean", "sj_le0", "ang_mean", "irr_share", "mean_vis",
            "haus_vis", "iou_min", "hidden_area", "manifold", "watertight", "components", "seconds", "peak_rss_mb")
FAMS = ("SHAPE", "QUAD", "ROBUST", "TIME")
ARM_ORDER = ("ours_default", "ours_pick", "ours_flow", "ours_matched", "bl_qf_default", "bl_qf_sharp", "bl_voxel")
OURS_BEST_FROM = ("ours_default", "ours_pick", "ours_flow")


def index(rows: list[dict[str, Any]]) -> dict[tuple[str, int], dict[str, dict[str, Any]]]:
    cells: dict[tuple[str, int], dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in rows:
        cells[(r["model"], int(r["budget_q"]))][r["arm"]] = r
    return cells


def input_single(cell: dict[str, dict[str, Any]], all_cells: dict, model: str) -> bool:
    for (m, _), arms in all_cells.items():
        rt = arms.get("bl_roundtrip")
        if m == model and rt and rt.get("ok"):
            return rt.get("components") == 1
    return True


def _f(x: Any, fmt: str) -> str:
    return "-" if x is None else format(x, fmt)


def row_md(m: str, bq: int, r: dict[str, Any], best: bool) -> str:
    arm = f"**{r['arm']}**" if best else r["arm"]
    if not r.get("ok"):
        return f"| {m} | {bq} | {arm} | FAIL: {str(r.get('error'))[:70].replace('|', '/')} |" + " |" * 10
    flag = " !" if r.get("budget_flag") else ""
    man = ("M" if r.get("manifold") else "nonM") + f"/{r.get('components')}c"
    return (f"| {m} | {bq} | {arm} | {r['quads']}Q+{r['tris']}T ({_f(r.get('budget_ratio'), '.2f')}{flag}) | "
            f"{_f(r['quad_share'] * 100 if r.get('quad_share') is not None else None, '.1f')} | "
            f"{_f(r.get('sj_mean'), '.3f')} ({r.get('sj_le0')}) | {_f(r['irr_share'] * 100 if r.get('irr_share') is not None else None, '.1f')} | "
            f"{_f(r.get('mean_vis'), '.5f')} | {_f(r.get('haus_vis'), '.4f')} | {_f(r.get('iou_min'), '.3f')} | "
            f"{_f(r['hidden_area'] * 100 if r.get('hidden_area') is not None else None, '.1f')} | {man} | "
            f"{_f(r.get('seconds'), '.1f')} | {_f(r.get('peak_rss_mb'), '.0f')} |")


def build(rows: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    cells = index(rows)
    out = ["| Model | Q | Arm | Q+T (ratio) | Quad% | SJ (<=0) | Irr% | mean_vis | haus_vis | IoU | Hid% | topo | s | MB |",
           "|---|---:|---|---|---:|---|---:|---:|---:|---:|---:|---|---:|---:|"]
    per_arm: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    per_cls: dict[tuple[str, str], dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    per_budget: dict[tuple[str, int], dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    pick_per_arm: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    pick_per_cls: dict[tuple[str, str], dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    pick_per_budget: dict[tuple[str, int], dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    matched: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    per_pair: dict[tuple[str, str], dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    cell_verdicts: list[dict[str, Any]] = []
    order = list(qb.MODELS)
    for (m, bq) in sorted(cells, key=lambda k: (order.index(k[0]) if k[0] in order else 99, -k[1])):
        arms = cells[(m, bq)]
        ours = [arms[a] for a in OURS_BEST_FROM if a in arms]
        if not ours:
            continue
        best = qb.best_ours(ours)
        pick_row = arms.get("ours_pick") or (arms.get("ours_default") if qb.pick_is_default(m) else None)
        for a in ARM_ORDER:
            if a in arms:
                out.append(row_md(m, bq, arms[a], arms[a] is best))
        single = input_single(arms, cells, m)
        cls = qb.MODELS.get(m, {}).get("cls", "?")
        cv: dict[str, Any] = {"model": m, "budget_q": bq, "cls": cls, "best_ours": best.get("arm"),
                              "pick_arm": pick_row.get("arm") if pick_row else None, "vs": {}, "pick_vs": {}}
        for bl in qb.BLENDER_ARMS:
            if bl not in arms:
                continue
            for oa in OURS_BEST_FROM:
                row_oa = pick_row if oa == "ours_pick" else arms.get(oa)
                if row_oa is not None:
                    pf = qb.families(row_oa, arms[bl], single)
                    for f in FAMS:
                        per_pair[(oa, bl)][f].append(pf[f])
            if pick_row is not None:
                pkf = qb.families(pick_row, arms[bl], single)
                cv["pick_vs"][bl] = pkf
                for f in FAMS:
                    pick_per_arm[bl][f].append(pkf[f])
                    pick_per_cls[(cls, bl)][f].append(pkf[f])
                    pick_per_budget[(bl, bq)][f].append(pkf[f])
            fam = qb.families(best, arms[bl], single)
            cv["vs"][bl] = fam
            for f in FAMS:
                per_arm[bl][f].append(fam[f])
                per_cls[(cls, bl)][f].append(fam[f])
                per_budget[(bl, bq)][f].append(fam[f])
            if bl.startswith("bl_qf") and arms[bl].get("ok") and arms[bl].get("budget_flag") and "ours_matched" in arms:
                mf = qb.families(arms["ours_matched"], arms[bl], single)
                cv.setdefault("matched", {})[bl] = mf
                for f in FAMS:
                    matched[bl][f].append(mf[f])
        cell_verdicts.append(cv)

    def wtl_table(title: str, groups: dict, label) -> list[str]:
        lines = [f"\n**{title}** (W/T/L)\n", "| group | " + " | ".join(FAMS) + " |",
                 "|---|" + "---|" * len(FAMS)]
        for k in sorted(groups, key=str):
            lines.append(f"| {label(k)} | " + " | ".join(qb.tally(groups[k][f]) for f in FAMS) + " |")
        return lines

    md = "\n".join(out)
    if pick_per_arm:
        md += "\n" + "\n".join(wtl_table("Pre-declared arm (ours_pick) vs each Blender arm", pick_per_arm, str))
        md += "\n" + "\n".join(wtl_table("Pre-declared arm (ours_pick), per class x Blender arm", pick_per_cls,
                                         lambda k: f"{qb.CLASS_LABEL.get(k[0], k[0])} vs {k[1]}"))
        md += "\n" + "\n".join(wtl_table("Pre-declared arm (ours_pick), per budget x Blender arm", pick_per_budget,
                                         lambda k: f"{k[1]} quads vs {k[0]}"))
    md += "\n" + "\n".join(wtl_table("Ours best arm per cell vs each Blender arm", per_arm, str))
    md += "\n" + "\n".join(wtl_table("Each of our arms vs each Blender arm", per_pair, lambda k: f"{k[0]} vs {k[1]}"))
    md += "\n" + "\n".join(wtl_table("Ours best arm, per class x Blender arm", per_cls, lambda k: f"{qb.CLASS_LABEL.get(k[0], k[0])} vs {k[1]}"))
    md += "\n" + "\n".join(wtl_table("Ours best arm, per budget x Blender arm", per_budget, lambda k: f"{k[1]} quads vs {k[0]}"))
    if matched:
        md += "\n" + "\n".join(wtl_table("At QuadriFlow's reached count (ours_matched vs QuadriFlow, cells where it missed > 5 %)",
                                         matched, str))
    summary = {
        "pick_per_arm": {k: {f: qb.tally(v[f]) for f in FAMS} for k, v in pick_per_arm.items()},
        "pick_per_class": {f"{k[0]}|{k[1]}": {f: qb.tally(v[f]) for f in FAMS} for k, v in pick_per_cls.items()},
        "pick_per_budget": {f"{k[0]}|{k[1]}": {f: qb.tally(v[f]) for f in FAMS} for k, v in pick_per_budget.items()},
        "per_arm": {k: {f: qb.tally(v[f]) for f in FAMS} for k, v in per_arm.items()},
        "per_class": {f"{k[0]}|{k[1]}": {f: qb.tally(v[f]) for f in FAMS} for k, v in per_cls.items()},
        "per_budget": {f"{k[0]}|{k[1]}": {f: qb.tally(v[f]) for f in FAMS} for k, v in per_budget.items()},
        "per_pair": {f"{k[0]}|{k[1]}": {f: qb.tally(v[f]) for f in FAMS} for k, v in per_pair.items()},
        "matched": {k: {f: qb.tally(v[f]) for f in FAMS} for k, v in matched.items()},
        "cells": cell_verdicts,
    }
    return md, summary


def write_csv(rows: list[dict[str, Any]], path: Path, provenance: list[str]) -> None:
    import csv
    with open(path, "w", newline="", encoding="utf-8") as f:
        for line in provenance:
            f.write("# " + line + "\n")
        w = csv.writer(f)
        w.writerow(CSV_COLS)
        order = list(qb.MODELS)
        for r in sorted(rows, key=lambda r: (order.index(r["model"]) if r["model"] in order else 99, -int(r["budget_q"]), r["arm"])):
            if r["arm"] == "bl_roundtrip":
                continue
            rr = dict(r, **{"class": qb.MODELS.get(r["model"], {}).get("cls")})
            rr["error"] = (str(r.get("error"))[:80] if r.get("error") else "")
            w.writerow([("" if rr.get(c) is None else rr.get(c)) for c in CSV_COLS])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("rows")
    ap.add_argument("--md", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--csv")
    ap.add_argument("--provenance", action="append", default=[])
    a = ap.parse_args()
    rows = json.loads(Path(a.rows).read_text())
    md, summary = build(rows)
    Path(a.md).write_text(md + "\n", encoding="utf-8")
    Path(a.json).write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    if a.csv:
        write_csv(rows, Path(a.csv), a.provenance)
    print(json.dumps(summary["per_arm"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
