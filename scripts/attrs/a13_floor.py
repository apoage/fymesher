#!/usr/bin/env python3
"""FYM-A13: name the floor of a keep-UV decimation run (one run per input x budget x arm, one at a time).

The recipe is A12's `recipes/attrs/game_multipart_attrs.json` chain up to the crumb cull (clean.t210 weld only with the
non-manifold cut, visibility, hidden-piece cull, crumbs at the budget), then ONE `decimate.qem` step on what is left
(after the culls the game bake references are one piece, so this is the per-piece engine of decimate.qem_multipart)
with `attributes.seam_mode: free` and `attributes.diagnose_floor: true` (floor_in / floor_out topology report).

Arms (`--arm`, repeatable): `guard` (default error bound), `noguard` (`stall_guard: false`: the true floor), or
`name=JSON` with extra decimate.qem params merged in (for example `pairs={"attributes":{"pair_contract":...}}`).
Per run one JSON line: rc, seconds, faces, stop reason, floor_in / floor_out, the stall histogram (live edges at the
stop by first blocking core rule), the attribute refusals, the clean step's cut counts, the cull drops.
Every fymesher call: `timeout -s KILL 900 prlimit --as=12000000000`.

Usage: a13_floor.py --bin CLI --work DIR --out OUT.jsonl [--arm A ...] [--label L] INPUT:BUDGET ...
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

LIMIT = ["timeout", "-s", "KILL", "900", "prlimit", "--as=12000000000"]
CLEAN = {"weld": 1e-7, "min_escapes": 0, "strip": False, "strip_after_seal": False, "repair_k3": False,
         "repair_partner": False, "repair_patches": False, "fix_nonmanifold": False, "fix_orientation": False,
         "seal": False, "passes": 1}


def merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def recipe(budget: int, extra: dict, culls: bool = True) -> dict:
    dec = merge({"target_faces": int(budget), "attributes": {"seam_mode": "free", "diagnose_floor": True}}, extra)
    steps = [{"do": "run", "id": "clean", "module": "clean.t210", "params": dict(CLEAN)}]
    if culls:
        steps += [
            {"do": "run", "id": "vis", "module": "analysis.visibility"},
            {"do": "run", "id": "cull_hidden", "module": "cull.hidden_components",
             "params": {"face_vis_threshold": 0.0, "min_vis_area_share": 1e-9}, "inputs": {"vis": "vis"}},
            {"do": "run", "id": "cull_crumbs", "module": "cull.crumbs",
             "params": {"target_faces": int(budget), "min_component_tris": 6}, "inputs": {"vis": "cull_hidden"}},
        ]
    steps += [{"do": "run", "id": "decimate", "module": "decimate.qem", "params": dec},
              {"do": "save", "id": "out", "path": "out.glb"}]
    return {"recipe": 1, "id": "a13-floor", "load": {"weld": {"mode": "raw"}}, "steps": steps}


def arm_extra(arm: str) -> tuple[str, dict]:
    if arm == "guard":
        return arm, {}
    if arm == "noguard":
        return arm, {"stall_guard": False}
    name, _, js = arm.partition("=")
    return name, json.loads(js)


def run_one(cli: str, inp: str, budget: int, arm: str, work: Path, label: str, culls: bool) -> dict:
    name, extra = arm_extra(arm)
    tag = f"{label or Path(inp).stem}_{budget}_{name}"
    d = work / tag
    subprocess.run(["rm", "-rf", str(d)], check=False)
    d.mkdir(parents=True)
    rp = d / "recipe.json"
    rp.write_text(json.dumps(recipe(budget, extra, culls), indent=1), encoding="utf-8")
    t0 = time.time()
    r = subprocess.run(LIMIT + [cli, "run", str(rp), inp, "-o", str(d / "o"), "--attributes"],
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    row: dict = {"label": label or Path(inp).stem, "budget": budget, "arm": name, "rc": r.returncode,
                 "seconds": round(time.time() - t0, 1)}
    (d / "stderr.txt").write_text(r.stderr[-20000:], encoding="utf-8")
    if r.returncode not in (0, 4) or not r.stdout.strip():  # FYM-BH1v: 4 = written over budget
        row["error"] = r.stderr.strip().splitlines()[-1:] if r.stderr.strip() else []
        return row
    j = json.loads(r.stdout)
    (d / "report.json").write_text(json.dumps(j, indent=1), encoding="utf-8")
    dec = (j.get("decimate") or [{}])[-1]
    at = dec.get("attributes", {})
    row.update({
        "faces_in": j.get("faces_in"), "faces": j.get("faces"), "reached": dec.get("budget_reached"),
        "stopped": dec.get("stopped"), "faces_decimate_in": dec.get("faces_in"),
        "cut": (j.get("clean") or [{}])[0].get("nonmanifold_cut"),
        "drops": {m.get("module"): m.get("dropped") for m in j.get("multipart", [])},
        "floor_in": at.get("floor_in"), "floor_out": at.get("floor_out"),
        "stall_edges": at.get("stall_edges"), "stall_edges_core_legal": at.get("stall_edges_core_legal"),
        "stall_edges_live": at.get("stall_edges_live"), "stall_refusals": at.get("stall_refusals"),
        "refused_uv_flip": at.get("refused_uv_flip"), "refused_uv_stretch": at.get("refused_uv_stretch"),
        "refused_normal_flip": at.get("refused_normal_flip"), "refused_junction": at.get("refused_junction", 0),
        "refused_seam_place": at.get("refused_seam_place", 0), "uv_flips_out": at.get("uv_flips_out"),
        "opened_seams": at.get("opened_seams"), "watertight": j.get("watertight_check"),
        "pairs": at.get("pair_contract"),
    })
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", action="append", default=[])
    ap.add_argument("--label", default="")
    ap.add_argument("--no-culls", action="store_true", help="clean + decimate only (single-piece synthetic inputs)")
    ap.add_argument("cells", nargs="+", help="INPUT:BUDGET[,BUDGET...]")
    a = ap.parse_args()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    arms = a.arm or ["guard"]
    n = 0
    with open(a.out, "a", encoding="utf-8") as fo:
        for cell in a.cells[:50]:
            inp, _, bs = cell.rpartition(":")
            for b in [int(x) for x in bs.split(",")][:10]:
                for arm in arms[:10]:
                    row = run_one(a.bin, inp, b, arm, work, a.label, not a.no_culls)
                    fo.write(json.dumps(row) + "\n")
                    fo.flush()
                    n += 1
                    fl = row.get("floor_out") or {}
                    print(f"{row['label']} @{b} {row['arm']}: rc {row['rc']} faces {row.get('faces')} {row.get('stopped')} "
                          f"genus_out {fl.get('genus_sum')} floor {fl.get('topo_floor_faces')} {row['seconds']} s", flush=True)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("RAYON_NUM_THREADS", "4")
    sys.exit(main())
