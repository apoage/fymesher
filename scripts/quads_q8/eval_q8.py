#!/usr/bin/env python3
"""FYM-Q8 measurement driver: main vs branch `fymesher quad` on the pre-registered cells (preregistered_q8.json).

    python eval_q8.py run   --cli-main M --cli-branch B --work DIR [--models a,b] [--arms main,branch] [--seeds 0,17,42]
    python eval_q8.py table --work DIR [--blender ROWS_QUAD_JSONL]
    python eval_q8.py vase  --cli-main M --cli-branch B --work DIR

`run` appends one JSON row per (model, pct, seed, arm) to DIR/rows.jsonl (resumable). Every fymesher run:
`timeout -s KILL 900 prlimit --as=12000000000`, one at a time; every loop has a fixed bound (models x pcts x seeds x arms).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "quads_q7bv"))
from eval_q7bv import load_raw_exact_dedup, permute_mesh, write_ascii_ply_f64  # noqa: E402

BENCH = Path(os.path.expanduser("~/.cache/fymesher-bench"))
DEFAULT_PREREG = HERE / "preregistered_q8.json"


def load_prereg(path: str | None) -> dict:
    return json.loads((Path(path) if path else DEFAULT_PREREG).read_text())


def models(prereg: dict) -> list[tuple[str, str, str, str]]:
    out = [(m[0], m[1], m[2], "pg9") for m in prereg.get("pg9_cells", {}).get("models", [])]
    out += [(m[0], m[1], m[2], "held_out") for m in prereg.get("held_out", {}).get("models", [])]
    return out


def run(cmd: list[str], timeout: int = 900) -> tuple[int, str, str, float]:
    env = dict(os.environ, RAYON_NUM_THREADS="4", OMP_NUM_THREADS="4")
    full = ["timeout", "-s", "KILL", str(timeout), "prlimit", "--as=12000000000", *cmd]
    t0 = time.monotonic()
    p = subprocess.run(full, capture_output=True, text=True, stdin=subprocess.DEVNULL, env=env)
    return p.returncode, p.stdout, p.stderr, time.monotonic() - t0


def signed_volume(V: np.ndarray, F: np.ndarray) -> float:
    if len(F) == 0 or len(V) == 0:
        return 0.0
    o = 0.5 * (V.min(axis=0) + V.max(axis=0))
    Vo = V - o
    a, b, c = Vo[F[:, 0]], Vo[F[:, 1]], Vo[F[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def component_volumes(V: np.ndarray, F: np.ndarray) -> list[dict]:
    """Edge-connected face components and their individual signed volumes, boundary edges, and areas."""
    if len(F) == 0 or len(V) == 0:
        return []
    o = 0.5 * (V.min(axis=0) + V.max(axis=0))
    Vo = V - o
    ef: dict[tuple[int, int], list[int]] = defaultdict(list)
    for fi in range(min(len(F), 5_000_000)):
        a, b, c = int(F[fi, 0]), int(F[fi, 1]), int(F[fi, 2])
        for u, v in ((a, b), (b, c), (c, a)):
            ef[(u, v) if u < v else (v, u)].append(fi)
    seen = [False] * len(F)
    comps: list[dict] = []
    for i in range(min(len(F), 5_000_000)):
        if seen[i]:
            continue
        q: deque[int] = deque([i])
        seen[i] = True
        cf: list[int] = []
        while q:
            f = q.popleft()
            cf.append(f)
            a, b, c = int(F[f, 0]), int(F[f, 1]), int(F[f, 2])
            for u, v in ((a, b), (b, c), (c, a)):
                for g in ef[(u, v) if u < v else (v, u)]:
                    if not seen[g]:
                        seen[g] = True
                        q.append(g)
        Fc = F[cf]
        va, vb, vc = Vo[Fc[:, 0]], Vo[Fc[:, 1]], Vo[Fc[:, 2]]
        cr = np.cross(vb - va, vc - va)
        area = float(0.5 * np.linalg.norm(cr, axis=1).sum())
        vol = float(np.einsum("ij,ij->i", va, np.cross(vb, vc)).sum() / 6.0)
        cbnd = 0
        for f in cf:
            a, b, c = int(F[f, 0]), int(F[f, 1]), int(F[f, 2])
            for u, v in ((a, b), (b, c), (c, a)):
                if len(ef[(u, v) if u < v else (v, u)]) == 1:
                    cbnd += 1
        comps.append({"faces": len(cf), "bnd_edges": cbnd, "area": area, "volume": vol})
    comps.sort(key=lambda d: d["faces"], reverse=True)
    return comps


def score(cli: str, ref: Path, cand: Path) -> dict | None:
    rc, out, _, _ = run([cli, "bench-score", str(ref), str(cand), "--samples", "200000", "--seed", "1", "--json"], 600)
    if rc != 0:
        return None
    m = json.loads(out)["metrics"]
    return {"mean_vis": m.get("mean_vis"), "mean_all": m.get("mean_all"), "sil_iou": m.get("sil_iou_mean")}


def input_for(work: Path, mid: str, rel: str, seed: int) -> Path:
    raw = BENCH / rel
    if seed == 0:
        return raw
    p = work / "inputs" / f"{mid}__s{seed}.ply"
    if not p.exists():
        V, F = load_raw_exact_dedup(raw)
        Vp, Fp = permute_mesh(V, F, seed)
        write_ascii_ply_f64(p, Vp, Fp)
    return p


def n_input_tris(rel: str) -> int:
    _, F = load_raw_exact_dedup(BENCH / rel)
    return int(len(F))


def cell(cli: str, scorer: str, inp: Path, ref: Path, out: Path, budget: int, params_json: str | None = None) -> dict:
    cmd = [cli, "quad", str(inp), "--out", str(out), "--budgets", str(budget)]
    if params_json:
        cmd += ["--params", params_json]
    rc, _, err, wall = run(cmd)
    row: dict = {"rc": rc, "seconds": round(wall, 2), "stderr_tail": err.strip().splitlines()[-3:]}
    rep_p, glb, qobj = out / "quad_report.json", out / "lod0_v01.glb", out / "lod0_quads_v01.obj"
    if rep_p.exists():
        r = json.loads(rep_p.read_text())["report"]
        c = r.get("close") or {}
        l0 = (r.get("lods") or [{}])[0]
        row.update({"close_triggered": c.get("triggered"), "skin_area_ratio": c.get("skin_area_ratio"),
                    "oriented_auto": r.get("oriented_auto", False), "extract_inverted": r.get("extract_inverted", False),
                    "tris": l0.get("tris"), "quad_share": l0.get("quad_share")})
    if glb.exists():
        V, F = load_raw_exact_dedup(glb)
        row["volume_out"] = signed_volume(V, F)
        row["components_out"] = component_volumes(V, F)
    if qobj.exists():
        row["score"] = score(scorer, ref, qobj)
    return row


def cmd_run(a: argparse.Namespace) -> int:
    prereg = load_prereg(a.prereg)
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    rows_p = work / "rows.jsonl"
    done = set()
    if rows_p.exists():
        for line in rows_p.read_text().splitlines():
            r = json.loads(line)
            done.add((r["model"], r["pct"], r["seed"], r["arm"]))
    clis = {"main": a.cli_main, "branch": a.cli_branch}
    arm_params = {"main": None, "branch": a.branch_params}
    if a.arm_name and a.cli_branch:
        clis[a.arm_name] = a.cli_branch
        arm_params[a.arm_name] = a.branch_params
    sel = a.models.split(",") if a.models else None
    seeds = [int(s) for s in a.seeds.split(",")]
    for mid, cls, rel, group in models(prereg)[:32]:
        if sel and mid not in sel:
            continue
        n_in = n_input_tris(rel)
        V, F = load_raw_exact_dedup(BENCH / rel)
        vol_in = signed_volume(V, F)
        comps_in = component_volumes(V, F)
        for pct in (5, 1):
            budget = int(round(n_in * pct / 100.0))
            for seed in seeds[:3]:
                inp = input_for(work, mid, rel, seed)
                for arm in a.arms.split(",")[:4]:
                    if (mid, pct, seed, arm) in done:
                        continue
                    out = work / "runs" / mid / f"p{pct}" / f"s{seed}" / arm
                    row = cell(clis[arm], a.cli_main, inp, BENCH / rel, out, budget, arm_params.get(arm))
                    row.update({"model": mid, "class": cls, "group": group, "pct": pct, "budget": budget, "seed": seed,
                                "arm": arm, "volume_in": vol_in, "components_in": comps_in, "n_in": n_in})
                    with rows_p.open("a") as f:
                        f.write(json.dumps(row) + "\n")
                    s = (row.get("score") or {}).get("mean_vis")
                    neg_out = sum(1 for c in (row.get("components_out") or []) if c["bnd_edges"] == 0 and c["volume"] < 0)
                    print(f"{mid} p{pct} s{seed} {arm}: rc {row['rc']} mean_vis {s} vol {row.get('volume_out')} neg_comp {neg_out} "
                          f"close {row.get('close_triggered')} skin {row.get('skin_area_ratio')} orient {row.get('oriented_auto')} {row['seconds']} s", flush=True)
    return 0


def db(x: float, y: float) -> float:
    return 20.0 * math.log10(max(x, 1e-12) / max(y, 1e-12))


def cmd_table(a: argparse.Namespace) -> int:
    rows = [json.loads(l) for l in (Path(a.work) / "rows.jsonl").read_text().splitlines()]
    bl = {}
    if a.blender and Path(a.blender).exists():
        for l in Path(a.blender).read_text().splitlines():
            r = json.loads(l)
            if r.get("arm", "").startswith("blender") and (r.get("score_quads_obj") or {}).get("mean_vis"):
                key = (r.get("model"), int(round(float(r.get("budget_pct") or 0))))
                bl[key] = min(bl.get(key, 1e9), r["score_quads_obj"]["mean_vis"])
    cells: dict = {}
    for r in rows:
        k = (r["model"], r["pct"])
        cells.setdefault(k, {"class": r["class"], "group": r["group"], "main": {}, "branch": {}})[r["arm"]][r["seed"]] = r
    out = []
    print("| model | class | % | main mean_vis (s0/s17/s42) | branch | dB (median) | swing dB | main/branch exits | vol sign in/main/branch (s0) | branch: close / skin / oriented | vs Blender main -> branch (s0) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for (mid, pct), c in sorted(cells.items(), key=lambda kv: (kv[1]["group"], kv[1]["class"], kv[0])):
        mv = {arm: [((c[arm].get(s) or {}).get("score") or {}).get("mean_vis") for s in (0, 17, 42)] for arm in ("main", "branch")}
        mm = [x for x in mv["main"] if x]
        bm = [x for x in mv["branch"] if x]
        if not mm or not bm:
            continue
        d = db(float(np.median(bm)), float(np.median(mm)))
        swing = max(0.2, db(max(mm), min(mm)))
        ex = "/".join(str((c[arm].get(s) or {}).get("rc")) for arm in ("main", "branch") for s in (0, 17, 42))
        r0m, r0b = c["main"].get(0, {}), c["branch"].get(0, {})
        sg = lambda v: "?" if v is None else ("+" if v > 0 else "-")
        vs = f"{sg(r0m.get('volume_in'))}/{sg(r0m.get('volume_out'))}/{sg(r0b.get('volume_out'))}"
        br = f"{r0b.get('close_triggered')} / {r0b.get('skin_area_ratio') and round(r0b['skin_area_ratio'], 2)} / {r0b.get('oriented_auto')}"
        b = bl.get((mid, pct))
        vb = "-" if not b or not mv["main"][0] or not mv["branch"][0] else f"{mv['main'][0] / b:.2f}x -> {mv['branch'][0] / b:.2f}x"
        f3 = lambda xs: "/".join("-" if x is None else f"{x:.3g}" for x in xs)
        print(f"| {mid} | {c['class']} | {pct} | {f3(mv['main'])} | {f3(mv['branch'])} | {d:+.2f} | {swing:.2f} | {ex} | {vs} | {br} | {vb} |")
        out.append({"model": mid, "class": c["class"], "group": c["group"], "pct": pct, "db": d, "swing": swing,
                    "main": mv["main"], "branch": mv["branch"], "blender": b})
    print()
    worse_classes = []
    for cls in sorted({o["class"] for o in out}):
        cs = [o for o in out if o["class"] == cls]
        med = float(np.median([o["db"] for o in cs]))
        bad = [f"{o['model']}@{o['pct']}" for o in cs if o["db"] > o["swing"]]
        wins = sum(1 for o in cs if o["db"] < -o["swing"])
        verdict = "WORSE" if med > 0.2 or bad else "ok"
        if verdict == "WORSE":
            worse_classes.append(cls)
        print(f"class {cls}: cells {len(cs)}, median {med:+.2f} dB, wins beyond swing {wins}, losses beyond swing {len(bad)} {bad} -> {verdict}")
    print("DEFAULT RULE:", "PASS" if not worse_classes else f"FAIL ({worse_classes})")
    if a.json_out:
        Path(a.json_out).write_text(json.dumps({"cells": out, "worse_classes": worse_classes}, indent=1))
    return 0


def cmd_vase(a: argparse.Namespace) -> int:
    prereg = load_prereg(a.prereg)
    rel = prereg["defect_cells"]["A"][1]
    ref = BENCH / rel
    V, F = load_raw_exact_dedup(ref)
    vin = signed_volume(V, F)
    work = Path(a.work)
    for arm, cli in (("main", a.cli_main), ("branch", a.cli_branch)):
        for b in (400, 150, 60):
            out = work / "vase" / arm / str(b)
            row = cell(cli, a.cli_main, ref, ref, out, b)
            print(f"vase {arm} @ {b}: rc {row['rc']} volume in {vin:.1f} out {row.get('volume_out')} oriented_auto {row.get('oriented_auto')} "
                  f"mean_vis {(row.get('score') or {}).get('mean_vis')}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--cli-main", required=True)
    r.add_argument("--cli-branch", required=True)
    r.add_argument("--work", required=True)
    r.add_argument("--prereg")
    r.add_argument("--models")
    r.add_argument("--arms", default="main,branch")
    r.add_argument("--seeds", default="0,17,42")
    r.add_argument("--branch-params")
    r.add_argument("--arm-name")
    t = sp.add_parser("table")
    t.add_argument("--work", required=True)
    t.add_argument("--blender")
    t.add_argument("--json-out")
    v = sp.add_parser("vase")
    v.add_argument("--cli-main", required=True)
    v.add_argument("--cli-branch", required=True)
    v.add_argument("--work", required=True)
    v.add_argument("--prereg")
    a = ap.parse_args()
    return {"run": cmd_run, "table": cmd_table, "vase": cmd_vase}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
