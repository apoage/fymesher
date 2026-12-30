#!/usr/bin/env python3
"""FYM-BK5bv: seams of the default gutter in a RENDER. Three bakes of one model at 1024 px with the branch CLI
(`old` = --margin-px 8, `new` = default 16, `ref` = --margin-px 64, maps basecolor,normal,ao,metalrough,emission),
rendered with the FYM-RD1 EEVEE scene (12 views x 3 rigs, scripts/rd/_blender_rd_render.py) at three camera distances
(`dist_mult` 1 / 8 / 16: the object covers fewer and fewer pixels, so the sampler reads coarser mips). Score = PSNR of
each candidate's renders against the wide-gutter `ref` renders (higher = closer to a seam-free reference).

    python3 scripts/bake/bk5bv_render.py --cli <branch cli> --work $TMPDIR/render --only khr-traffic-cone,khr-toy-car
Blender only through `orch-res run blender`; one Blender at a time; every subprocess under `timeout -s KILL`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "study"))
import parity_bk3 as pb  # noqa: E402
import parity_bk3v as pv  # noqa: E402  (render(), score(), isolated Blender env)

RAW = Path.home() / ".cache" / "fymesher-bench" / "raw"
MODELS = [("khr-traffic-cone", "khr-traffic-cone/TrafficCone.glb", 0.10),
          ("khr-toy-car", "khr-toy-car/ToyCar.glb", 0.10),
          ("si-helen-keller-bust", "si-helen-keller-bust/HK_NPG_75_16-150k-4096.glb", 0.06),
          ("si-shuttle-discovery", "si-shuttle-discovery/Orbiter_Space_Shuttle_OV-103_Discovery-150k-4096.glb", 0.06),
          ("khr-potted-plant", "khr-potted-plant/DiffuseTransmissionPlant.glb", 0.06)]
MAPS = "basecolor,normal,ao,metalrough,emission"
DIST_MULTS = [1, 8, 16]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cli", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    cli = Path(a.cli).resolve()
    work = Path(a.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    env = pb.isolated_blender_env(work)
    only = {x for x in a.only.split(",") if x}
    state = work / "render.json"
    saved = json.loads(state.read_text()) if state.is_file() else {}
    for mid, rel, frac in MODELS:
        if only and mid not in only:
            continue
        high = RAW / rel
        mdir = work / mid
        low = mdir / "low_uv.glb"
        if not low.is_file():
            hf, _ = pv.high_info(cli, high, env)
            low = pb.prepare_low_mesh(cli, high, max(800, int(hf * frac)), mdir, env)
        rd = mdir / "s1024"
        for v, extra in (("old", ["--margin-px", "8"]), ("new", []), ("ref", ["--margin-px", "64"])):
            if not (rd / v / "low_baked.glb").is_file():
                pv.run(["timeout", "-s", "KILL", "900", "prlimit", "--as=12000000000", str(cli), "bake", "--high", str(high),
                        "--low", str(low), "-o", str(rd / v), "--size", "1024", "--maps", MAPS, "--rays", "64", "--backend", "cpu",
                        "--allow-open"] + extra, env, f"bake {v} {mid}")
        cands = [{"name": "refg", "path": str(rd / "ref" / "low_baked.glb")},
                 {"name": "old", "path": str(rd / "old" / "low_baked.glb")},
                 {"name": "new", "path": str(rd / "new" / "low_baked.glb")}]
        for dm in DIST_MULTS:
            key = f"{mid}@dist{dm}"
            if key in saved:
                print(f"[cached] {key}", flush=True)
                continue
            out = rd / f"render_d{dm}"
            out.mkdir(parents=True, exist_ok=True)
            job = out / "job.json"
            job.write_text(json.dumps({"source": str(high), "res": 512, "samples": 16, "out": str(out), "cands": cands, "dist_mult": dm}))
            t0 = time.perf_counter()
            pv.run(["orch-res", "run", "blender", "--", "timeout", "-s", "KILL", "1500", "prlimit", "--as=10000000000",
                    "blender", "-b", "--factory-startup", "-P", str(REPO / "scripts" / "rd" / "_blender_rd_render.py"), "--", str(job)],
                   env, f"render {mid} d{dm}")
            row = {"model": mid, "dist_mult": dm, "seconds": round(time.perf_counter() - t0, 1)}
            # object size on screen: share of non-transparent pixels of the refg render, view 0 rig 0
            import metrics as sm  # scripts/bake/study/metrics.py
            a8 = sm.load_rgba(out / "refg" / "r0_v0.png")
            row["coverage_pct_r0v0"] = round(100.0 * float((a8[..., 3] > 0).mean()), 3)
            s_old = pv.score(out / "refg", out / "old")
            s_new = pv.score(out / "refg", out / "new")
            # Raw unclamped object-pixel error across all 36 renders (3 rigs x 12 views)
            se_old = se_new = n_px = diff_old = diff_new = 0
            max_old = max_new = 0.0
            for r_i in range(pv.N_RIGS):
                for v_i in range(pv.N_VIEWS):
                    rr_img = sm.load_rgba(out / "refg" / f"r{r_i}_v{v_i}.png")
                    oo_img = sm.load_rgba(out / "old" / f"r{r_i}_v{v_i}.png")
                    nn_img = sm.load_rgba(out / "new" / f"r{r_i}_v{v_i}.png")
                    m = sm.union_mask(rr_img, oo_img) | sm.union_mask(rr_img, nn_img)
                    cr = sm.composite(rr_img)[m]
                    co = sm.composite(oo_img)[m]
                    cn = sm.composite(nn_img)[m]
                    do = np.abs(co - cr)
                    dn = np.abs(cn - cr)
                    se_old += float(np.sum(do * do))
                    se_new += float(np.sum(dn * dn))
                    n_px += int(cr.size)
                    diff_old += int(np.any(oo_img != rr_img, axis=2).sum())
                    diff_new += int(np.any(nn_img != rr_img, axis=2).sum())
                    if do.size:
                        max_old = max(max_old, float(do.max()))
                        max_new = max(max_new, float(dn.max()))
            rmse_old = (se_old / max(1, n_px)) ** 0.5
            rmse_new = (se_new / max(1, n_px)) ** 0.5
            row.update({"psnr_old_vs_ref": s_old["psnr"], "psnr_new_vs_ref": s_new["psnr"],
                        "psnr_worst_old": s_old["psnr_worst"], "psnr_worst_new": s_new["psnr_worst"],
                        "flip_old": s_old.get("flip"), "flip_new": s_new.get("flip"),
                        "delta_new_minus_old": round(s_new["psnr"] - s_old["psnr"], 3),
                        "rmse_lsb_old_vs_ref": round(rmse_old, 5), "rmse_lsb_new_vs_ref": round(rmse_new, 5),
                        "max_lsb_old_vs_ref": round(max_old, 3), "max_lsb_new_vs_ref": round(max_new, 3),
                        "diff_pixels_36views_old_new": [diff_old, diff_new]})
            saved[key] = row
            state.write_text(json.dumps(saved, indent=1) + "\n")
            print(json.dumps(row), flush=True)
            # keep disk small: renders are not needed after scoring
            import shutil
            shutil.rmtree(out, ignore_errors=True)
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
