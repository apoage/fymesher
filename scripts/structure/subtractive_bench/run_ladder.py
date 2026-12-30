"""FYM-FS7: the level ladder of the function search on the GT shapes: `run.py --levels min,300,3000 --no-csg-hint`,
then per level `fymesher info` (boundary edges, Euler characteristic -> genus = holes kept) and `fymesher dist`
against the input (two-sided mean). Checks: triangles and error monotone over the ladder, watertight at every level.

    python run_ladder.py --shapes DIR --variant clean|noise|voxel --cli FYMESHER --out OUTDIR [--only a,b] [--rows f]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE.parent / "run.py"
LEVELS = "min,300,3000"


def _json(cmd: list[str], timeout: int) -> dict:
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if p.returncode != 0:
        return {"_rc": p.returncode, "_err": p.stderr[-300:]}
    return json.loads(p.stdout)


def ladder(mesh: Path, out: Path, cli: str, py: str, timeout: int = 900) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    t = time.time()
    p = subprocess.run([py, str(RUN), "--in", str(mesh), "--out", str(out), "--levels", LEVELS, "--engine", "terms",
                        "--no-csg-hint", "--fymesher", cli, "--timeout", str(timeout)],
                       capture_output=True, text=True, timeout=timeout + 60)
    row: dict = {"rc": p.returncode, "seconds": round(time.time() - t, 1)}
    pj = out / "program.json"
    if not pj.is_file():
        row["err"] = p.stderr[-300:]
        return row
    prog = json.loads(pj.read_text())
    levels = []
    for lv in prog.get("levels", []):
        r = {"level": lv["level"], "status": lv["status"], "tris": lv["tris"], "budget_reached": lv["budget_reached"],
             "program_tris": lv.get("program_tris"), "residual_tris": lv.get("residual_tris"),
             "families": sorted({f for pr in lv.get("per_region", []) if pr.get("emitted") for f in pr["families"]})}
        obj = out / (lv.get("obj") or "missing.obj")
        if obj.is_file():
            info = _json([cli, "info", str(obj)], 300)
            topo = info.get("topology", {})
            r.update(boundary_edges=topo.get("boundary_edges"), components=topo.get("components"),
                     genus=(2 * topo.get("components", 1) - topo.get("euler", 2)) // 2 if "euler" in topo else None)
            dist = _json([cli, "dist", str(mesh), str(obj), "--samples", "100000"], 600).get("distance", {})
            if dist:
                r["mean_dist"] = 0.5 * (dist["cand_to_ref"]["mean"] + dist["ref_to_cand"]["mean"])
        levels.append(r)
    row["levels"] = levels
    ok = [lv for lv in levels if lv.get("mean_dist") is not None]
    row["all_ok"] = len(ok) == len(levels) == 3 and all(lv["status"] == "ok" for lv in levels)
    row["watertight_all"] = row["all_ok"] and all(lv.get("boundary_edges") == 0 for lv in levels)
    row["tris_monotone"] = row["all_ok"] and all(a["tris"] <= b["tris"] for a, b in zip(levels, levels[1:]))
    row["error_monotone"] = row["all_ok"] and all(a["mean_dist"] >= b["mean_dist"] - 1e-12
                                                  for a, b in zip(levels, levels[1:]))
    row["explained_visible_share"] = (prog.get("decision") or {}).get("explained_visible_share")
    row["math"] = [t.get("math") for t in prog.get("terms", [])][:4]
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", type=Path, required=True)
    ap.add_argument("--variant", default="clean")
    ap.add_argument("--cli", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--rows", type=Path)
    a = ap.parse_args()
    gt = json.loads((a.shapes / "gt.json").read_text())
    names = [n for n in sorted(gt) if not a.only or n in a.only.split(",")]
    for name in names[:40]:
        row = {"shape": name, "variant": a.variant, "genus_gt": gt[name]["genus"],
               **ladder(a.shapes / f"{name}_{a.variant}.obj", a.out / f"{name}_{a.variant}", a.cli, sys.executable)}
        line = json.dumps(row, sort_keys=True)
        print(line, flush=True)
        if a.rows:
            with open(a.rows, "a") as f:
                f.write(line + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
