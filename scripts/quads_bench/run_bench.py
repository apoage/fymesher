#!/usr/bin/env python3
"""FYM-Q2 driver. Every run is resumable (record.json per run dir) and bounded.

  run_bench.py ours    --bin CLI --work DIR [--models a,b] [--budgets 10000,2500,750] [--arms ...] [--workers 2]
  run_bench.py blender --bin CLI --work DIR [--models ...] [--budgets ...] [--arms ...]   (one Blender at a time)
  run_bench.py matched --bin CLI --work DIR    (ours_pick at QuadriFlow's reached count where it missed by > 5 %)
  run_bench.py collect --work DIR --out rows.json

fymesher: `timeout -s KILL 900 prlimit --as=12000000000 CLI run <recipe> <input> -o <dir> --set budget.tris=2Q`.
Blender:  `orch-res run blender -- timeout -s KILL 900 blender -b --factory-startup -P _blender_arm.py -- ...`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qb  # noqa: E402

BLENDER_SCRIPT = Path(__file__).resolve().parent / "_blender_arm.py"
BL_ARM = {"bl_roundtrip": "roundtrip", "bl_qf_default": "qf_default", "bl_qf_sharp": "qf_sharp", "bl_voxel": "voxel_quads"}


def run_dir(work: Path, arm: str, mid: str, bq: int) -> Path:
    return work / arm / mid / f"q{bq}"


def _write(d: Path, rec: dict[str, Any]) -> dict[str, Any]:
    (d / "record.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    return rec


def run_ours(fym: str, work: Path, arm: str, mid: str, bq: int, tris: int | None = None) -> dict[str, Any]:
    d = run_dir(work, arm, mid, bq)
    if (d / "record.json").exists():
        return json.loads((d / "record.json").read_text())
    d.mkdir(parents=True, exist_ok=True)
    recipe, sets = qb.ours_recipe(mid, arm)
    tris = tris if tris is not None else 2 * bq
    out = d / "out"
    cmd = [fym, "run", recipe, str(qb.model_path(mid)), "-o", str(out), "--set", f"budget.tris={tris}"]
    for s in sets:
        cmd += ["--set", s]
    rc, so, se, wall = qb.bounded(cmd)
    rec: dict[str, Any] = {"arm": arm, "model": mid, "budget_q": bq, "budget_tris_run": tris, "cmd": cmd,
                           "rc": rc, "wall_s": round(wall, 2), "ok": False}
    obj = out / "quad" / "lod0_quads_v01.obj"
    if rc != 0 or not obj.exists():
        rec["error"] = ("TIMEOUT 900 s" if rc in (137, -9, 124) else f"rc={rc}") + ": " + se.strip()[-300:]
        return _write(d, rec)
    rj = out / "run.json"
    if rj.exists():
        j = json.loads(rj.read_text())
        rec["seconds"] = j.get("seconds")
        rec["peak_rss_mb"] = j.get("peak_rss_mb")
    rec.setdefault("seconds", round(wall, 2))
    rec["obj"] = str(obj)
    rec.update(qb.score_obj(fym, qb.model_path(mid), obj, bq, d))
    rec["ok"] = True
    return _write(d, rec)


def run_blender(fym: str, work: Path, arm: str, mid: str, bq: int) -> dict[str, Any]:
    d = run_dir(work, arm, mid, bq)
    if (d / "record.json").exists():
        return json.loads((d / "record.json").read_text())
    d.mkdir(parents=True, exist_ok=True)
    obj, rj = d / "out.obj", d / "blender.json"
    cmd = ["orch-res", "run", "blender", "--", "timeout", "-s", "KILL", str(qb.TIMEOUT_S), "blender", "-b",
           "--factory-startup", "-P", str(BLENDER_SCRIPT), "--", str(qb.model_path(mid)), str(obj),
           BL_ARM[arm], str(bq), str(rj)]
    rc, so, se, wall = qb.bounded(cmd, timeout_s=qb.TIMEOUT_S + 600, mem=False)
    (d / "blender.log").write_text((so + "\n" + se)[-20000:], encoding="utf-8")
    rec: dict[str, Any] = {"arm": arm, "model": mid, "budget_q": bq, "rc": rc, "wall_s": round(wall, 2), "ok": False}
    bj = json.loads(rj.read_text()) if rj.exists() else {}
    rec["blender"] = {k: bj.get(k) for k in ("blender", "input", "output", "op_result", "voxel_size", "voxel_log",
                                            "seconds_total", "rss_after_import_mb")}
    if not bj.get("ok") or not obj.exists():
        rec["error"] = bj.get("error") or ("TIMEOUT 900 s" if rc in (137, -9, 124) else f"rc={rc}")
        return _write(d, rec)
    rec["seconds"] = bj.get("op_seconds")
    rec["peak_rss_mb"] = bj.get("peak_rss_mb")
    rec["obj"] = str(obj)
    rec.update(qb.score_obj(fym, qb.model_path(mid), obj, bq, d))
    rec["ok"] = True
    return _write(d, rec)


def fmt(r: dict[str, Any]) -> str:
    if not r.get("ok"):
        return f"{r['arm']:14s} {r['model']:17s} Q={r['budget_q']:5d} FAIL {str(r.get('error'))[:90]}"
    return (f"{r['arm']:14s} {r['model']:17s} Q={r['budget_q']:5d} teq={r['tri_equiv']}({r['budget_ratio']:.2f})"
            f" qs={r['quad_share']:.3f} sj={r['sj_mean'] or 0:.3f} irr={r['irr_share'] or 0:.3f}"
            f" mv={r['mean_vis']} iou={r['iou_min']} man={r['manifold']} comp={r['components']} t={r['seconds']}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ours", "blender", "matched", "collect"])
    ap.add_argument("--bin")
    ap.add_argument("--work", required=True)
    ap.add_argument("--models", default=",".join(qb.MODELS))
    ap.add_argument("--budgets", default=",".join(str(b) for b in qb.BUDGETS_Q))
    ap.add_argument("--arms", default="")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out")
    a = ap.parse_args()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    models = [m for m in a.models.split(",") if m]
    budgets = [int(b) for b in a.budgets.split(",") if b]
    log = open(work / "log.txt", "a", encoding="utf-8")

    def emit(r: dict[str, Any]) -> None:
        line = fmt(r)
        print(line, flush=True)
        log.write(time.strftime("%H:%M:%S ") + line + "\n")
        log.flush()

    if a.cmd == "ours":
        arms = [x for x in (a.arms.split(",") if a.arms else qb.OURS_ARMS) if x]
        jobs = [(arm, m, b) for m in models for b in budgets for arm in arms
                if not (arm == "ours_pick" and qb.pick_is_default(m))]
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(2, a.workers))) as ex:
            futs = [ex.submit(run_ours, a.bin, work, arm, m, b) for arm, m, b in jobs]
            for f in concurrent.futures.as_completed(futs):
                emit(f.result())
    elif a.cmd == "blender":
        arms = [x for x in (a.arms.split(",") if a.arms else qb.BLENDER_ARMS) if x]
        for m in models:
            for b in budgets:
                for arm in arms:
                    emit(run_blender(a.bin, work, arm, m, b))
    elif a.cmd == "matched":
        jobs = []
        for m in models:
            for b in budgets:
                reached = []
                for arm in ("bl_qf_default", "bl_qf_sharp"):
                    p = run_dir(work, arm, m, b) / "record.json"
                    if p.exists():
                        r = json.loads(p.read_text())
                        if r.get("ok") and r.get("budget_flag"):
                            reached.append(int(r["tri_equiv"]))
                if reached:
                    jobs.append((m, b, reached[0]))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(2, a.workers))) as ex:
            futs = [ex.submit(run_ours, a.bin, work, "ours_matched", m, b, t) for m, b, t in jobs]
            for f in concurrent.futures.as_completed(futs):
                emit(f.result())
    elif a.cmd == "collect":
        rows = [json.loads(p.read_text()) for p in sorted(work.glob("*/*/q*/record.json"))]
        Path(a.out).write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
        print(f"{len(rows)} rows -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
