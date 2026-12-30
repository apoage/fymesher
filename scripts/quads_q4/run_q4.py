#!/usr/bin/env python3
"""FYM-Q4 measurement driver (stdlib only): quad arm at given budgets, per arm, one process at a time.

Usage: run_q4.py <cli> <out_dir> <sets.txt> <syn_dir> --sets dev,held --sides raw,con --budgets 2500,5000,20000
                 --arms old,forced,k2 [--consolidate-cli <cli>]
Arms: old = '{}' with close.noise_quad_edges 0 (main's default), forced = close.tris_per_handle 0 (lane GM2's recipe),
kX = close.noise_quad_edges X (the size rule; X may be fractional, e.g. k1.5).
Writes <out>/<set>/<model>/<side>/b<budget>/<arm>/{quad/, quad.json, quad.err, time.txt, score.json, info.json} and
one JSON line per cell to <out>/rows.jsonl. Arms whose output is the old arm's by construction are not run but
recorded as `same_as: old` (forced: input open or <= 3 handles; kX: input open, or the rule kept every handle,
checked from the kX run's own report, so kX is always run once the old run shows a closed input with handles).
Bounded: one loop over a fixed list; every process under timeout -s KILL and prlimit.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

RAW = Path.home() / ".cache/fymesher-bench/raw"
REC = Path(__file__).resolve().parents[2] / "recipes/gallery/generated_consolidate.json"
LIM = ["prlimit", "--as=12000000000"]


def run(cmd, out, err, secs=1800):
    t = time.time()
    with open(out, "w") as o, open(err, "w") as e:
        rc = subprocess.call(["timeout", "-s", "KILL", str(secs), *LIM, *map(str, cmd)], stdout=o, stderr=e, stdin=subprocess.DEVNULL)
    return rc, time.time() - t


def load(p: Path):
    try:
        return json.loads(p.read_text())
    except Exception:
        return None


def params(arm: str) -> str:
    if arm == "old":
        return json.dumps({"close": {"noise_quad_edges": 0}})
    if arm == "forced":
        return json.dumps({"close": {"tris_per_handle": 0, "noise_quad_edges": 0}})
    if arm.startswith("k"):
        return json.dumps({"close": {"noise_quad_edges": float(arm[1:])}})
    raise SystemExit(f"unknown arm {arm}")


def genus_of(info: dict | None):
    if not info:
        return None
    t = info.get("topology", info)
    try:
        c, chi, b = t["components"], t["euler"], t["boundary_edges"]
    except (KeyError, TypeError):
        return None
    return {"components": c, "euler": chi, "boundary_edges": b, "genus_sum": (2 * c - chi) // 2 if b == 0 else None}


def arm_row(cli, inp, d: Path, arm: str, budget: int):
    d.mkdir(parents=True, exist_ok=True)
    rep = load(d / "quad" / "quad_report.json")
    rc = None
    secs = None
    if rep is None:
        rc, secs = run([cli, "quad", inp, "--out", d / "quad", "--budgets", budget, "--params", params(arm)], d / "quad.json", d / "quad.err")
        (d / "time.txt").write_text(f"{rc} {secs:.2f}\n")
        rep = load(d / "quad" / "quad_report.json")
    else:
        rc, secs = (lambda t: (int(t[0]), float(t[1])))((d / "time.txt").read_text().split())
    row = {"arm": arm, "rc": rc, "seconds": round(secs, 2)}
    if rep is None:
        row["fail"] = (d / "quad.err").read_text()[-300:]
        return row
    r = rep["report"]
    l0 = r["lods"][0]
    cl = r.get("close") or {}
    lod = sorted((d / "quad").glob("lod0*.glb"))
    if lod:
        if not (d / "score.json").exists():
            run([cli, "bench-score", inp, lod[0], "--samples", 100000], d / "score.json", d / "score.err", 900)
        if not (d / "info.json").exists():
            run([cli, "info", lod[0], "--weld", "1e-6"], d / "info.json", d / "info.err", 300)
    sc = load(d / "score.json") or {}
    excess = abs(cl.get("chi_in", 0) - 2 * cl.get("components_in", 0))
    row.update({
        "quad": l0.get("quad_share"), "irr": l0.get("irregular_share"), "tris": l0.get("tris"),
        "mean_vis": (sc["metrics"]["mean_vis"] / sc["d"]) if sc.get("metrics") and sc.get("d") else None,
        "close_triggered": cl.get("triggered"), "chi_in": cl.get("chi_in"), "comps_in": cl.get("components_in"),
        "bnd_in": cl.get("boundary_edges_in"), "handles_in": excess // 2, "chi_out_close": cl.get("chi_out"),
        "close_radius": cl.get("radius"), "close_seconds": cl.get("seconds"), "size_rule": cl.get("size_rule"),
        "out": genus_of(load(d / "info.json")),
    })
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cli")
    ap.add_argument("out")
    ap.add_argument("sets")
    ap.add_argument("syn")
    ap.add_argument("--sets", dest="which", default="dev")
    ap.add_argument("--sides", default="raw,con")
    ap.add_argument("--budgets", default="2500,5000,20000")
    ap.add_argument("--arms", default="old,forced,k2")
    ap.add_argument("--consolidate-cli", default=None)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    which = a.which.split(",")
    models = []
    for line in Path(a.sets).read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            s, p = line.split()
            if s in which:
                models.append((s, p))
    rows = open(out / "rows.jsonl", "a")
    for s, p in models[:64]:
        inp = Path(a.syn) / p[4:] if p.startswith("SYN/") else RAW / p
        name = p.split("/")[0] if not p.startswith("SYN/") else Path(p).stem
        if (Path(a.syn) / f"{name}.obj").exists():  # geometry-only copy (geometry_only.py: trellis2 webp GLBs)
            inp = Path(a.syn) / f"{name}.obj"
        sides = a.sides.split(",") if s in ("dev", "held") else ["raw"]
        for side in sides[:2]:
            f = inp
            if side == "con":
                cdir = out / s / name / "con_input"
                f = cdir / "consolidated.glb"
                if not f.exists():
                    cdir.mkdir(parents=True, exist_ok=True)
                    rc, secs = run([a.consolidate_cli or a.cli, "run", REC, inp, "-o", cdir], cdir / "run.json", cdir / "run.err", 1800)
                    print(f"{name} consolidate rc={rc} {secs:.0f}s", flush=True)
                    if not f.exists():
                        continue
            for b in [int(x) for x in a.budgets.split(",")][:4]:
                base = out / s / name / side / f"b{b}"
                cell = {}
                for arm in a.arms.split(",")[:8]:
                    old = cell.get("old")
                    if arm != "old" and old and "fail" not in old:
                        closed_in = old.get("bnd_in") == 0 and not old.get("close_triggered")
                        if arm == "forced" and not (closed_in and old["handles_in"] > 3):
                            cell[arm] = {"arm": arm, "same_as": "old"}
                            continue
                        if arm.startswith("k") and not (closed_in and old["handles_in"] >= 1):
                            cell[arm] = {"arm": arm, "same_as": "old"}
                            continue
                    cell[arm] = arm_row(a.cli, f, base / arm, arm, b)
                    r = cell[arm]
                    print(f"{s} {name} {side} {b} {arm} rc={r.get('rc')} q={r.get('quad')} irr={r.get('irr')} "
                          f"vis={r.get('mean_vis')} t={r.get('seconds')} sr={json.dumps(r.get('size_rule'))}", flush=True)
                rows.write(json.dumps({"set": s, "model": name, "side": side, "budget": b, "arms": cell}) + "\n")
                rows.flush()


if __name__ == "__main__":
    main()
