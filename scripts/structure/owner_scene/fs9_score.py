#!/usr/bin/env python3
"""FYM-FS9 scorer: FS8's scorer (fs8_score.py, which runs FS6's) + the FS9 progress row per run.

    python fs9_score.py <variant dir> <run dir> --cli BIN [--budgets 300,1500,6000] [--reuse]

Writes <run dir>/fs9_score.json and prints one markdown row: head IoU, loops eye L / R, mouth and the strokes (nose /
jaw / brow / nasolabial) by level, head triangles (output triangles nearest the TRUE head part, FS6's
tris_nearest_part) and their share of the budget, the head cage drawn, double-wall faces (all / in the head region),
silhouette IoU and the budget hit, per level; plus the per-part triangles (before / after tables).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def summarise(run: Path, budgets: list[str]) -> dict:
    s6 = json.loads((run / "fs6_score.json").read_text())
    s8 = json.loads((run / "fs8_score.json").read_text())
    prog = json.loads((run / "program.json").read_text())
    lv_doc = {str(lv.get("level")): lv for lv in prog.get("levels", [])}
    head = s6["parts"]["parts"].get("head", {})
    out = {"head_iou": head.get("iou") if head.get("found") else None, "levels": {}}
    for b in budgets:
        l6 = s6["levels"].get(b)
        l8 = s8["levels"].get(b, {})
        lv = lv_doc.get(b, {})
        if not l6:
            out["levels"][b] = None
            continue
        face = (lv.get("face") or {}).get("loops_measured") or {}
        loops = face.get("loops", {})
        st = face.get("strokes_on_edges", {})

        def grp(prefix):
            v = [x for k, x in st.items() if k.startswith(prefix)]
            return round(min(v), 2) if v else None
        nh = (l6.get("tris_nearest_part") or {}).get("head", 0)
        out["levels"][b] = {
            "tris": l6.get("tris"), "budget_ok": l6.get("budget_within_2pct"),
            "sil_iou": round(l6["bench"]["sil_iou_mean"], 4) if l6.get("bench", {}).get("sil_iou_mean") else None,
            "double_walls": (l6.get("double_walls") or {}).get("faces"),
            "double_walls_head": (l8.get("double_walls_by_part") or {}).get("head", 0),
            "head_tris": nh, "head_share": round(nh / max(int(b), 1), 3),
            "head_drawn": (lv.get("head") or {}).get("cage") or (lv.get("head") or {}).get("drawn")
            or ("fs8 patch" if (lv.get("face") or {}).get("drawn") else "residual"),
            "patch_quads": (lv.get("head") or {}).get("quads") or ((lv.get("face") or {}).get("join") or {}).get(
                "patch_quads"),
            "eye_L": loops.get("eye_L"), "eye_R": loops.get("eye_R"),
            "mouth": loops.get("mouth", loops.get("mouth_outer")),
            "nose": grp("nose"), "jaw": grp("jaw"), "brow": grp("brow"), "nasolabial": grp("nasolabial"),
            "tris_per_part": l6.get("tris_nearest_part"), "watertight": l6.get("watertight"),
            "components": l6.get("components"), "need_budget": lv.get("need_budget"), "fit": (lv.get("head") or {}).get("fit")}
    return out


def row(name: str, s: dict, budgets: list[str]) -> str:
    L = [s["levels"].get(b) or {} for b in budgets]

    def j(k, fmt="{}"):
        return "/".join(fmt.format(x.get(k)) if x.get(k) is not None else "-" for x in L)
    loops = "; ".join(f"{b}: {x.get('eye_L', '-')}/{x.get('eye_R', '-')}/{x.get('mouth', '-')}, n {x.get('nose', '-')}"
                      f" j {x.get('jaw', '-')} b {x.get('brow', '-')} nl {x.get('nasolabial', '-')}"
                      for b, x in zip(budgets, L))
    heads = "/".join(f"{x.get('head_tris', '-')} ({x.get('head_share', '-')})" for x in L)
    return (f"| {name} | {s['head_iou']} | {loops} | {heads} | {j('head_drawn')} | {j('patch_quads')} | "
            f"{j('double_walls')} (head {j('double_walls_head')}) | {j('sil_iou')} | {j('tris')} {j('budget_ok')} |")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("vdir", type=Path)
    ap.add_argument("run", type=Path)
    ap.add_argument("--cli", required=True)
    ap.add_argument("--budgets", default="300,1500,6000")
    ap.add_argument("--reuse", action="store_true", help="fs8_score.json exists: only summarise")
    ap.add_argument("--name", default=None)
    a = ap.parse_args(argv)
    if not (a.reuse and (a.run / "fs8_score.json").is_file()):
        import fs8_score as F8
        F8.main([str(a.vdir), str(a.run), "--cli", a.cli, "--budgets", a.budgets])
    bs = a.budgets.split(",")
    s = summarise(a.run, bs)
    (a.run / "fs9_score.json").write_text(json.dumps(s, indent=1, sort_keys=True))
    print(row(a.name or a.run.name, s, bs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
