#!/usr/bin/env python3
"""FYM-BK3v: second-model parity check of `fymesher bake` against the Blender reference (scripts/bake/bake.py) on a
set the implementing lane did not use, rendered with the FYM-RD1 renderer (12 views x 3 light rigs).

One model and one size at a time; every subprocess under `timeout -s KILL` + `prlimit`; Blender only through
`orch-res run blender` (bake.py does this itself; the renders here do it explicitly). Resumable: results go to
<work>/parity_bk3v.json, one key per model@size.

    python3 scripts/bake/parity_bk3v.py --cli <fymesher> --work $TMPDIR/parity --csv docs/perf/bk3v_parity_v01.csv \
        [--only id,id] [--sizes 1024,2048] [--variants survey,auto]

Variants: `default` = the CLI's default flags (no --cage; `auto` since FYM-BK3v), `survey` = `--cage survey`,
`auto` = `--cage auto`; see VARIANTS. The first variant is the one the per-map PSNRs are taken from.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "study"))
import parity_bk3 as pb  # noqa: E402  (low-mesh prep, UV mask, map PSNRs, isolated Blender env)

RAW = Path.home() / ".cache" / "fymesher-bench" / "raw"
# Pre-registered 2026-12-16 (hand-back FYM-BK3v section 1) before the first run.
MODELS = [
    ("khr-traffic-cone", "pbr", "khr-traffic-cone/TrafficCone.glb", 0.10),
    ("khr-toy-car", "pbr", "khr-toy-car/ToyCar.glb", 0.10),
    ("khr-chair-damask", "pbr", "khr-chair-damask/ChairDamaskPurplegold.glb", 0.10),
    ("si-helen-keller-bust", "scan", "si-helen-keller-bust/HK_NPG_75_16-150k-4096.glb", 0.06),
    ("si-shuttle-discovery", "scan", "si-shuttle-discovery/Orbiter_Space_Shuttle_OV-103_Discovery-150k-4096.glb", 0.06),
    ("rocker-arm", "cad", "rocker-arm/rocker-arm.obj", 0.10),
    ("quadwild300-gearbox", "cad", "quadwild300-gearbox/gearbox.obj", 0.10),
    ("arena-trellis2-bowl", "generated", "arena-trellis2-bowl/a_bowl.glb", 0.05),
    ("step1x3d-texture-example-000", "generated", "step1x3d-texture-example-000/000.glb", 0.08),
    ("arena-instantmesh-nerdy-bear", "character", "arena-instantmesh-nerdy-bear/a_nerdy_bear_wearing_glasses_and_a_bowtie.glb", 0.08),
]
# Not pre-registered: the implementing lane's admitted failure, re-run to decide the cage default (--repro).
REPRO = [("arena-trellis2-baseball-hat", "generated", "arena-trellis2-baseball-hat/a_black_baseball_hat.glb", 12000)]
MAPS = "basecolor,normal,ao,metalrough,emission"
# Variants: extra CLI flags and extra environment. Default flags = `auto` since FYM-BK3v; the survey-cage experiments
# (`inw*` bounded inward reach, `g*` welded-direction guard) ran on temporary hooks that were removed after they failed
# to fix the hat / shuttle losses (results in the FYM-BK3v hand-back).
VARIANTS = {
    "default": ([], {}),
    "survey": (["--cage", "survey"], {}),
    "auto": (["--cage", "auto"], {}),
    # survey with --max-distance = F x the high's bounding-box diagonal (filled in per model)
    "md5": (["--cage", "survey", "--max-distance", "{d:0.05}"], {}),
    "md3": (["--cage", "survey", "--max-distance", "{d:0.03}"], {}),
    "md2": (["--cage", "survey", "--max-distance", "{d:0.02}"], {}),
    "fx1": (["--cage", "{d:0.009}"], {}),
    "fx2": (["--cage", "{d:0.02}"], {}),
    "nocf": (["--cage", "survey", "--no-closest-fallback"], {}),
    # FYM-BK5: survey with its per-vertex offset floored at 0.5 % of the high diagonal (study hook, not a CLI flag)
    "floor05": (["--cage", "survey"], {"FYMESHER_BAKE_SURVEY_FLOOR": "0.005"}),
}
N_RIGS, N_VIEWS = 3, 12


def run(argv, env, label):
    return pb.run_checked(argv, env=env, label=label)


def high_info(cli: Path, path: Path, env) -> tuple[int, float]:
    cp = run(["timeout", "-s", "KILL", "300", "prlimit", "--as=12000000000", str(cli), "info", str(path)], env, "info")
    j = json.loads(cp.stdout)
    return int(j["quality"]["faces"]), float(j["bbox_diag"])


def render(high: Path, cands: list[dict], out: Path, env) -> None:
    out.mkdir(parents=True, exist_ok=True)
    job = out / "job.json"
    job.write_text(json.dumps({"source": str(high), "res": 512, "samples": 16, "out": str(out), "cands": cands}))
    run(["orch-res", "run", "blender", "--", "timeout", "-s", "KILL", "1500", "prlimit", "--as=10000000000",
         "blender", "-b", "--factory-startup", "-P", str(REPO / "scripts" / "rd" / "_blender_rd_render.py"), "--",
         str(job)], env, f"render {high.name}")


def score(ref_dir: Path, cand_dir: Path) -> dict:
    import metrics as sm  # scripts/bake/study/metrics.py
    ps, fl = [], []
    try:
        import flip_evaluator as fe
    except ImportError:
        fe = None
    for r in range(N_RIGS):
        for v in range(N_VIEWS):
            a8 = sm.load_rgba(ref_dir / f"r{r}_v{v}.png")
            b8 = sm.load_rgba(cand_dir / f"r{r}_v{v}.png")
            ps.append(sm.psnr(a8, b8))
            a, b = a8.astype(np.float32) / 255.0, b8.astype(np.float32) / 255.0
            if fe is not None:
                m = (a[..., 3] > 0) | (b[..., 3] > 0)
                if m.any():
                    fm, _, _ = fe.evaluate(np.ascontiguousarray(a[..., :3]), np.ascontiguousarray(b[..., :3]), "LDR")
                    fl.append(float(np.asarray(fm)[m].mean()))
    out = {"psnr": round(float(np.mean(ps)), 3), "psnr_worst": round(float(np.min(ps)), 3)}
    if fl:
        out["flip"] = round(float(np.mean(fl)), 5)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--sizes", default="1024,2048")
    ap.add_argument("--variants", default="survey,auto")
    ap.add_argument("--prep-only", action="store_true")
    ap.add_argument("--repro", action="store_true", help="run the REPRO list instead of the pre-registered set")
    ap.add_argument("--blender-only", action="store_true", help="Blender bakes + renders of the high and the Blender bake only")
    ap.add_argument("--keep", action="store_true", help="keep the internal bakes and their renders")
    a = ap.parse_args()
    cli = Path(a.cli).resolve()
    work = Path(a.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    env = pb.isolated_blender_env(work)
    only = {x for x in a.only.split(",") if x}
    sizes = [int(x) for x in a.sizes.split(",") if x]
    variants = [x for x in a.variants.split(",") if x]
    state = work / "parity_bk3v.json"
    saved = json.loads(state.read_text()) if state.is_file() else {}
    for mid, cat, rel, frac in (REPRO if a.repro else MODELS):
        if only and mid not in only:
            continue
        raw = RAW / rel
        mdir = work / "models" / mid
        mdir.mkdir(parents=True, exist_ok=True)
        high = pb.stage_fandisk_textured(cli, raw, mdir / "clay_src", env) if cat == "cad" else raw
        hf, diag = high_info(cli, high, env)
        target = frac if frac > 1 else max(800, int(hf * frac))
        low = pb.prepare_low_mesh(cli, high, target, mdir, env)
        print(f"[prep] {mid}: high {hf} faces, low target {target}: {low}", flush=True)
        if a.prep_only:
            continue
        for sz in sizes:
            key = f"{mid}@{sz}"
            if key in saved and all(f"lit_{v}" in saved[key] for v in variants):
                print(f"[cached] {key}", flush=True)
                continue
            rd = mdir / f"s{sz}"
            row = dict(saved.get(key, {}))
            row.update({"model_id": mid, "category": cat, "size": sz, "high_faces": hf})
            if row.get("error"):
                print(f"[skip] {key}: {row['error'][:200]}", flush=True)
                continue
            if not (rd / "blender" / "low_baked.glb").is_file():
                shutil.rmtree(rd / "blender", ignore_errors=True)
                t0 = time.perf_counter()
                try:
                    run(["timeout", "-s", "KILL", "1500", "prlimit", "--as=10000000000", sys.executable,
                         str(HERE / "bake.py"), "--high", str(high), "--low", str(low), "--out", str(rd / "blender"),
                         "--size", str(sz), "--maps", MAPS, "--margin-px", "8", "--samples", "16"], env, f"bake.py {key}")
                except RuntimeError as e:  # the reference refuses some inputs: a row with the reason, not a crash
                    row["error"] = "blender reference: " + str(e).strip().splitlines()[-1][:300]
                    saved[key] = row
                    state.write_text(json.dumps(saved, indent=2))
                    print(f"[error] {key}: {row['error']}", flush=True)
                    continue
                row["blender_s"] = round(time.perf_counter() - t0, 2)
                saved[key] = row
                state.write_text(json.dumps(saved, indent=2))
            cands = [{"name": "ref"}, {"name": "blender", "path": str(rd / "blender" / "low_baked.glb")}]
            if a.blender_only:
                render(high, cands, rd / "renders", env)
                print(f"[blender-only] {key} {row.get('blender_s')}", flush=True)
                continue
            for v in variants:
                if (rd / v / "low_baked.glb").is_file():
                    cands.append({"name": v, "path": str(rd / v / "low_baked.glb")})
                    continue
                extra, xenv = VARIANTS[v]
                extra = [f"{diag * float(x[3:-1]):.6g}" if x.startswith("{d:") else x for x in extra]
                t1 = time.perf_counter()
                run(["timeout", "-s", "KILL", "900", "prlimit", "--as=12000000000", str(cli), "bake", "--high", str(high),
                     "--low", str(low), "-o", str(rd / v), "--size", str(sz), "--maps", MAPS, "--margin-px", "8",
                     "--rays", "64", "--backend", "cpu", *extra], {**env, **xenv}, f"bake {v} {key}")
                row[f"{v}_s"] = round(time.perf_counter() - t1, 2)
                cands.append({"name": v, "path": str(rd / v / "low_baked.glb")})
            # per-map PSNR vs Blender on interior UV texels (first variant)
            uvm = pb.glb_uv_interior_mask(low, sz)
            for m in ("basecolor", "normal", "ao"):
                pa, pbp = rd / "blender" / f"{m}.png", rd / variants[0] / f"{m}.png"
                if pa.is_file() and pbp.is_file():
                    row[f"{m}_psnr"] = round(pb.map_psnr_u8(pb.load_rgb(pa), pb.load_rgb(pbp), uvm), 2)
            na, nb = rd / "blender" / "normal.png", rd / variants[0] / "normal.png"
            if na.is_file() and nb.is_file():
                mean_deg, p95 = pb.normal_angle_stats(pb.load_rgb(na), pb.load_rgb(nb), uvm)
                row["normal_mean_deg"], row["normal_p95_deg"] = round(mean_deg, 2), round(p95, 2)
            render(high, cands, rd / "renders", env)
            ren = rd / "renders"
            b = score(ren / "ref", ren / "blender")
            row["lit_blender"], row["flip_blender"] = b["psnr"], b.get("flip")
            for v in variants:
                s = score(ren / "ref", ren / v)
                row[f"lit_{v}"], row[f"flip_{v}"] = s["psnr"], s.get("flip")
                row[f"delta_{v}"] = round(s["psnr"] - b["psnr"], 3)
            saved[key] = {**saved.get(key, {}), **row}
            state.write_text(json.dumps(saved, indent=2))
            print(f"[row] {json.dumps(row)}", flush=True)
            if not a.keep:
                for v in variants:
                    shutil.rmtree(rd / v, ignore_errors=True)
                    shutil.rmtree(rd / "renders" / v, ignore_errors=True)
    rows = [saved[k] for k in sorted(saved)]
    cols = sorted({c for r in rows for c in r}, key=lambda c: (c not in ("model_id", "category", "size"), c))
    Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
    with open(a.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"[done] {len(rows)} rows -> {a.csv}")


if __name__ == "__main__":
    main()
