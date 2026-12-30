#!/usr/bin/env python3
"""FYM-A12: arm P1 of the game 5-prop attribute bench (extends tools/m7_attr_arm_v03.py by import, no copy).

P1 = `fymesher run recipes/attrs/game_multipart_attrs.json <bakeref> --attributes --set budget.tris=<LOD budget>`
(clean.t210 weld only + hidden-piece cull + crumb drop + per-piece keep-UV QEM with hull / box stand-ins). Same cell
layout as the M7 arms (geo/<prop>/attr_p1_multipart/L<lod>/: _meta.json with the welded geometry for prep-eval,
out_attr.glb, report.json), plus the welded open-edge count and the stage table of the run report.

FYM-A13 arms (`--arm`): `p1` (default, the A12 cell above), `s2` = P1 + `--set clean.cut_sheets=true` (slug
attr_a13_sheets), `s2u` = s2 + `--set decimate.stall_guard={"until_budget":true}` (slug attr_a13_sheets_ub).
FYM-A14 arm `o1` = recipes/attrs/game_outer_skin_attrs.json (S2 + skin.outer of the closed parts after the hidden cull,
attributes carried) with `--set skin.diagnose_floor=true` (slug attr_a14_outer_skin); `o2` = the same with
recipes/attrs/game_outer_skin_crumbs_first_attrs.json (crumb cull before the skin; slug attr_a14_outer_skin_cf).

Usage: a12_multipart_arm.py run --root R --prop P --lod L --bin CLI [--arm p1|s2|s2u|o1|o2] [--force]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

FY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FY_ROOT / "tools"))
import glb_np  # noqa: E402
import m6_game_props_eval_v01 as EV  # noqa: E402
import m7_attr_arm_v03 as M7  # noqa: E402
import m7_run_v01 as R  # noqa: E402

SLUG = "attr_p1_multipart"
# FYM-A13: arm -> (cell slug, label, extra --set args)
ARMS = {
    "p1": (SLUG, "attr:P1", []),
    "s2": ("attr_a13_sheets", "attr:S2", ["--set", "clean.cut_sheets=true"]),
    "s2u": ("attr_a13_sheets_ub", "attr:S2u",
            ["--set", "clean.cut_sheets=true", "--set", 'decimate.stall_guard={"until_budget":true}']),
    "o1": ("attr_a14_outer_skin", "attr:O1", ["--set", "skin.diagnose_floor=true"]),
    "o2": ("attr_a14_outer_skin_cf", "attr:O2", ["--set", "skin.diagnose_floor=true"]),
}
RECIPE = FY_ROOT / "recipes" / "attrs" / "game_multipart_attrs.json"
# FYM-A14: arms with their own recipe
RECIPE_OF = {"o1": FY_ROOT / "recipes" / "attrs" / "game_outer_skin_attrs.json",
             "o2": FY_ROOT / "recipes" / "attrs" / "game_outer_skin_crumbs_first_attrs.json"}


def welded_open_edges(glb: Path) -> int:
    import numpy as np
    V, F = glb_np.load(str(glb))
    _, Fw = M7.weld_positions(V, F)
    Fw = Fw[(Fw[:, 0] != Fw[:, 1]) & (Fw[:, 1] != Fw[:, 2]) & (Fw[:, 0] != Fw[:, 2])]
    if len(Fw) == 0:
        return 0
    E = np.sort(np.concatenate([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]]), axis=1)
    _, cnt = np.unique(E, axis=0, return_counts=True)
    return int((cnt == 1).sum())


def cmd_run(a: argparse.Namespace) -> int:
    root, short, lod = Path(a.root), a.prop, int(a.lod)
    budget = int(EV.PROPS[short]["budgets"][lod])
    slug, label, extra_set = ARMS[getattr(a, "arm", "p1")]
    out_dir = root / "geo" / short / slug / f"L{lod}"
    if (out_dir / "_meta.json").is_file() and not a.force:
        print(f"[{slug}] {short} L{lod}: cached", flush=True)
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    run_dir = out_dir / "run"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    recipe = RECIPE_OF.get(getattr(a, "arm", "p1"), RECIPE)
    cmd = [a.bin, "run", str(recipe), str(M7.bakeref_of(short)), "-o", str(run_dir), "--attributes",
           "--set", f"budget.tris={budget}"] + extra_set
    # FYM-A14: o1 / o2 reports (skin + floor statistics) are longer than the 8,000 stdout chars run_fym_bounded keeps:
    # the full report goes to a file (exec: the time / prlimit wrappers still measure fymesher itself)
    arm = getattr(a, "arm", "p1")
    full = out_dir / "stdout.json"
    if arm in RECIPE_OF:
        cmd = ["bash", "-c", 'out="$1"; shift; exec "$@" > "$out"', "bash", str(full), *cmd]
    res = R.run_fym_bounded(cmd, out_dir / "arm.time")
    if arm in RECIPE_OF and full.is_file():
        res["stdout"] = full.read_text(encoding="utf-8")
    extra: dict[str, Any] = {}
    attr_glb = None
    if res["rc"] == 0:
        try:
            rep = json.loads(res["stdout"])
            (out_dir / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
            by = {m["module"]: m for m in rep.get("multipart", [])}
            at = by.get("decimate.qem_multipart", {}).get("attributes", {})
            extra = {
                "faces_in": rep.get("faces_in"), "faces_out": rep.get("faces"),
                "stages": rep.get("stages"),
                "stop": "budget reached" if at.get("budget_reached") else
                        f"{at.get('components_budget_missed')} of {at.get('components_decimated')} parts above share",
                "attr_report": {k: at.get(k) for k in (
                    "budget_reached", "components_decimated", "components_budget_missed", "faces_over_share",
                    "components_stopped_error_bound", "uv_flips_out", "opened_seams", "stretch_p95_max", "proxies",
                    "proxy_uv", "parts_dropped")},
                "hidden_dropped": by.get("cull.hidden_components", {}).get("dropped"),
                "crumbs_dropped": by.get("cull.crumbs", {}).get("dropped"),
                "sheet_cut": (rep.get("clean") or [{}])[0].get("sheet_cut"),
            }
            # FYM-A14: the skin report (attributes block + floor before / after)
            if rep.get("skin_outer"):
                sk = rep["skin_outer"][0]
                extra["skin_outer"] = {k: sk.get(k) for k in (
                    "components_in", "components_out", "closed_components", "open_components", "merged",
                    "buried_dropped", "failed_pairs", "failed_reasons", "perturbed_pairs", "faces_cut", "faces_dropped",
                    "watertight_out", "boundary_edges_out", "nonmanifold_edges_out", "attributes")}
                for side in ("floor_in", "floor_out"):
                    f = sk.get(side) or {}
                    extra["skin_outer"][side] = {k: f.get(k) for k in (
                        "faces", "sheets", "sheets_closed", "sheet_genus_sum", "sheet_floor_faces", "nonmanifold_edges",
                        "welded_nonmanifold_edges", "components", "closed_components")}
        except (ValueError, KeyError, IndexError) as e:
            extra = {"report_error": f"{type(e).__name__}: {e}"}
        cand = run_dir / "out.glb"
        if cand.is_file():
            attr_glb = out_dir / "out_attr.glb"
            shutil.copyfile(cand, attr_glb)
            extra["open_edges_welded"] = welded_open_edges(attr_glb)
            shutil.rmtree(run_dir, ignore_errors=True)
    M7.write_cell(out_dir, short, slug, label, lod, attr_glb, res, extra)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run")
    s.add_argument("--root", required=True)
    s.add_argument("--prop", required=True, choices=sorted(EV.PROPS))
    s.add_argument("--lod", required=True, type=int, choices=(0, 1, 2))
    s.add_argument("--bin", required=True)
    s.add_argument("--arm", default="p1", choices=sorted(ARMS))
    s.add_argument("--force", action="store_true")
    a = ap.parse_args()
    return cmd_run(a)


if __name__ == "__main__":
    sys.exit(main())
