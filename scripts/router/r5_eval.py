#!/usr/bin/env python3
"""FYM-R5: routed result before / after the consolidation arm on the pre-registered split (one route at a time).

    python3 scripts/router/r5_eval.py --bin FYMESHER --bench ~/.cache/fymesher-bench --work DIR --out ROWS.json
                                      [--split-name held_out] [--only ID ...] [--want tris|quads]

Each cell (model, budget = min(5000, faces // 4)) is routed twice with scripts/router/route.py (defaults otherwise):
`--consolidate off` (= the router before FYM-R5) and `--consolidate auto`. Per side: status, winner arm + family,
mean_vis of the winner against the input (the router's own row), watertight, components_out, seconds of the route,
seconds of the signal, sha256 of routed.<ext>, and the double-wall area share of the routed mesh by the repo's measure
(scripts/structure/owner_scene/scene_score.py double_walls on `fymesher visibility -o` of the routed mesh).
W / T / L (after vs before): mean_vis with the router's 3 % tie band; loss in dB = 20 log10(after / before).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BAND = 0.03
DW = ("import sys, json; sys.path.insert(0, sys.argv[1]); import scene_score as S; from scene_common import read_obj; "
      "V, F = read_obj(sys.argv[2]); print(json.dumps(S.double_walls(V, F)))")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def faces_of(bin_: str, mesh: Path) -> int:
    p = subprocess.run(["timeout", "-s", "KILL", "900", "prlimit", "--as=12000000000", bin_, "info", str(mesh)],
                       capture_output=True, text=True, stdin=subprocess.DEVNULL, check=True)
    return int(json.loads(p.stdout)["topology"]["faces"])


def double_wall_share(bin_: str, mesh: Path, work: Path) -> float | str:
    obj = work / "dw.obj"
    p = subprocess.run(["timeout", "-s", "KILL", "900", "prlimit", "--as=12000000000", bin_, "visibility", str(mesh),
                        "-o", str(obj)], capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if p.returncode != 0:
        return f"visibility rc={p.returncode}"
    q = subprocess.run(["timeout", "-s", "KILL", "900", "prlimit", "--as=8000000000", sys.executable, "-c", DW,
                        str(REPO / "scripts" / "structure" / "owner_scene"), str(obj)],
                       capture_output=True, text=True, stdin=subprocess.DEVNULL)
    obj.unlink(missing_ok=True)
    return json.loads(q.stdout)["area_share"] if q.returncode == 0 else f"double_walls rc={q.returncode}"


def route_once(bin_: str, mesh: Path, budget: int, out: Path, mode: str, want: str) -> dict:
    t0 = time.monotonic()
    cmd = ["timeout", "-s", "KILL", "3600", sys.executable, str(HERE / "route.py"), "--in", str(mesh), "--budget",
           str(budget), "--out", str(out), "--consolidate", mode, "--want", want, "--fymesher", bin_]
    p = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    wall = time.monotonic() - t0
    row: dict = {"rc": p.returncode, "wall_s": wall}
    rj = out / "route.json"
    if not rj.is_file():
        row["error"] = p.stderr.strip()[-400:]
        return row
    doc = json.loads(rj.read_text())
    w = doc.get("winner") or {}
    wrow = next((r for r in doc["candidates"] if w and r["arm"] == w.get("arm")), None)
    m = (wrow or {}).get("metrics") or {}
    routed = next((p for p in sorted(out.glob("routed.*"))), None)
    cons = doc.get("consolidate") or {}
    row.update(
        status=doc["status"], winner=w.get("arm"), family=(wrow or {}).get("family"), mean_vis=m.get("mean_vis"),
        watertight=m.get("watertight"), components_out=m.get("components_out"), tris_out=m.get("tris_out"),
        seconds_route=doc.get("seconds_total"), seconds_signal=cons.get("seconds_signal"), fired=cons.get("fired"),
        rules=[r["rule"] for r in cons.get("rules") or [] if r.get("holds")],
        arms_run=[r["arm"] for r in doc["candidates"]],
        routed_sha256=sha(routed) if routed else None, routed=str(routed) if routed else None,
        best_failing=(doc.get("best_failing") or {}).get("arm"),
    )
    if not routed and doc.get("best_failing"):
        bf = Path(doc["best_failing"]["mesh"])
        row["routed_sha256"] = sha(bf)
    return row


def verdict(before: dict, after: dict) -> tuple[str, float | None]:
    a, b = after.get("mean_vis"), before.get("mean_vis")
    if a is None or b is None:
        return ("T" if a is None and b is None else ("L" if a is None else "W")), None
    db = 20 * math.log10(a / b) if a > 0 and b > 0 else 0.0
    if a < b * (1 - BAND):
        return "W", db
    if a > b * (1 + BAND):
        return "L", db
    return "T", db


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--bench", required=True, type=Path)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--split", type=Path, default=HERE / "data" / "r5_split.json")
    ap.add_argument("--split-name", default="held_out")
    ap.add_argument("--want", default="tris", choices=("tris", "quads"))
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--no-dw", action="store_true")
    a = ap.parse_args(argv)
    split = json.loads(a.split.read_text())
    res = json.loads(a.out.read_text()) if a.out.is_file() else {}
    for cls, rows in split["classes"].items():
        for r in rows:
            if r["split"] != a.split_name or (a.only and r["id"] not in a.only):
                continue
            mesh = a.bench / r["mesh"]
            budget = min(5000, faces_of(a.bin, mesh) // 4)
            cell = {"class": cls, "budget": budget, "want": a.want}
            for mode in ("off", "auto"):
                out = a.work / f"{r['id']}_{a.want}_{mode}"
                cell[mode] = route_once(a.bin, mesh, budget, out, mode, a.want)
                if not a.no_dw and cell[mode].get("routed"):
                    cell[mode]["double_wall_area_share"] = double_wall_share(a.bin, Path(cell[mode]["routed"]), a.work)
            v, db = verdict(cell["off"], cell["auto"])
            cell.update(wtl=v, db=db, identical=cell["off"].get("routed_sha256") == cell["auto"].get("routed_sha256"))
            res[f"{r['id']}@{a.want}"] = cell
            print(r["id"], v, db, cell["identical"], cell["off"].get("winner"), "->", cell["auto"].get("winner"),
                  file=sys.stderr)
            a.out.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
