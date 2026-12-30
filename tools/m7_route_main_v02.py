#!/usr/bin/env python3
"""FYM-M7c: run the ROUTER arm of CURRENT main on ONE prop-LOD cell (one fymesher top-level run per call).

Uses main's scripts/router/route.py + recipes/tree/router_v1.json from a clean checkout of main (--main-tree) and
main's release CLI (--bin). Defaults of route.py are kept (k=3, --pick diverse, --second-try closest); only
--time-cap-s is set (route.py default 600 s; the old M7 runner passed 1800 s; here 1200 s so route.py stops starting
candidates and writes route.json before the outer `timeout -s KILL 1500`).

Outputs: <v02>/geo/<short>/route_k3_main/L<lod>/{out.glb (winner only), routed_best_failing.glb, route.json, run.log,
_meta.json}; and a mirror _meta.json under <v01>/geo/<short>/route_k3_main/L<lod>/ so the v01 dedup / score /
bake-measure pipeline (tools/m7_run_v01.py) scores the winner mesh with the project's scorer unchanged.
A cell whose _meta.json exists is never re-run (a timeout is a recorded result).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

FY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FY_ROOT / "tools"))
import glb_np  # noqa: E402
import m6_game_props_eval_v01 as EV  # noqa: E402

SLUG = "route_k3_main"
PY_VENV = (
    str(FY_ROOT / ".venv/bin/python")
    if (FY_ROOT / ".venv/bin/python").exists()
    else (
        os.path.expanduser("~/fymesher/.venv/bin/python")
        if os.path.exists(os.path.expanduser("~/fymesher/.venv/bin/python"))
        else sys.executable
    )
)


def mesh_sha(p: Path) -> tuple[int, str]:
    V, F = glb_np.load(str(p))
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(V, np.float32).tobytes())
    h.update(np.ascontiguousarray(F, np.uint32).tobytes())
    return int(len(F)), h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v02", required=True)
    ap.add_argument("--v01", required=True)
    ap.add_argument("--main-tree", required=True, help="clean checkout of main (route.py + router tree)")
    ap.add_argument("--bin", required=True)
    ap.add_argument("--prop", required=True)
    ap.add_argument("--lod", type=int, required=True)
    ap.add_argument("--kill-s", type=int, default=1500)
    ap.add_argument("--time-cap-s", type=int, default=1200)
    a = ap.parse_args()

    cfg = EV.PROPS[a.prop]
    budget = int(cfg["budgets"][a.lod])
    out_dir = Path(a.v02) / "geo" / a.prop / SLUG / f"L{a.lod}"
    meta_p = out_dir / "_meta.json"
    if meta_p.is_file():
        print(f"[skip] {a.prop} L{a.lod}: {meta_p} exists", flush=True)
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_out = Path(os.environ["TMPDIR"]) / "m7c_route" / f"{a.prop}_L{a.lod}"
    if tmp_out.exists():
        shutil.rmtree(tmp_out)
    mt = Path(a.main_tree)
    route_cmd = [
        PY_VENV, "-B", str(mt / "scripts/router/route.py"),
        "--in", cfg["clean_high"], "--budget", str(budget), "--out", str(tmp_out),
        "--k", "3", "--tree", str(mt / "recipes/tree/router_v1.json"),
        "--fymesher", a.bin, "--time-cap-s", str(a.time_cap_s),
    ]
    cmd = ["timeout", "-s", "KILL", str(a.kill_s), "prlimit", "--as=12000000000",
           "/usr/bin/time", "-v", "-o", str(out_dir / "time.txt"), *route_cmd]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1")
    t0 = time.monotonic()
    with open(out_dir / "run.log", "w", encoding="utf-8") as lf:
        r = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(mt))
    wall = round(time.monotonic() - t0, 1)

    route_doc = None
    if (tmp_out / "route.json").is_file():
        shutil.copyfile(tmp_out / "route.json", out_dir / "route.json")
        route_doc = json.loads((tmp_out / "route.json").read_text(encoding="utf-8"))
    tris = sha = winner = None
    glb = None
    win = (route_doc or {}).get("winner") or {}
    if win.get("mesh") and Path(win["mesh"]).is_file():
        winner = win.get("arm")
        shutil.copyfile(win["mesh"], out_dir / "out.glb")
        glb = str(out_dir / "out.glb")
        tris, sha = mesh_sha(out_dir / "out.glb")
    bf_tris = bf_arm = None
    for cand in sorted(tmp_out.glob("routed_best_failing.*")) if tmp_out.is_dir() else []:
        shutil.copyfile(cand, out_dir / cand.name)
        if cand.suffix == ".glb":
            bf_tris, _ = mesh_sha(out_dir / cand.name)
    bf = (route_doc or {}).get("best_failing") or {}
    bf_arm = bf.get("arm")
    status = (route_doc or {}).get("status") or ("timeout_killed" if r.returncode in (-9, 137) else f"rc_{r.returncode}")
    doc = {
        "prop": cfg["id"], "short": a.prop, "arm": SLUG, "slug": SLUG, "lod": a.lod, "budget": budget,
        "rc": r.returncode, "status": status, "winner_arm": winner,
        "leaf_id": ((route_doc or {}).get("leaf") or {}).get("id"),
        "widening": (route_doc or {}).get("widening"), "second_try": (route_doc or {}).get("second_try"),
        "best_failing_arm": bf_arm, "best_failing_tris": bf_tris,
        "best_failing_guards": bf.get("guard_reasons") or bf.get("failing_guards"),
        "wall_s": wall, "tris": tris,
        "at_budget": bool(tris is not None and 0 < tris <= 1.02 * budget),
        "mesh_sha256": sha, "glb": glb, "cmd": cmd,
    }
    meta_p.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    mirror = Path(a.v01) / "geo" / a.prop / SLUG / f"L{a.lod}"
    mirror.mkdir(parents=True, exist_ok=True)
    (mirror / "_meta.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    shutil.rmtree(tmp_out, ignore_errors=True)
    print(f"[route-main] {a.prop} L{a.lod}: rc={r.returncode} status={status} winner={winner} "
          f"tris={tris}/{budget} best_failing={bf_arm} wall={wall}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
