#!/usr/bin/env python3
"""FYM-BK3 Stage S6 evaluation: fast in-process residual probe (`fymesher bake --probe-only`) vs full-bake 6-view
768 px `lit_PSNR` across 3 textured public models (`khr-water-bottle`, `khr-lantern`, `arena-spar3d-fox`) at 3 face
budgets (`25%`, `10%`, `4%` of high faces = 9 candidate low meshes).

Computes within-model and pooled Spearman rank correlations between `composite_residual` / `height_rms_rel` /
`normal_energy_mean` and full-bake `lit_PSNR`, plus probe wall-clock latency (`ms`) vs full-bake latency (`s`).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

REPO_ROOT = Path.cwd()
sys.path.insert(0, str(REPO_ROOT / "scripts" / "bake" / "study"))
import metrics as study_metrics  # noqa: E402

BENCH_RAW = Path.home() / ".cache" / "fymesher-bench" / "raw"

MODELS = [
    ("khr-water-bottle", "khr-water-bottle/WaterBottle.glb"),
    ("khr-lantern", "khr-lantern/Lantern.glb"),
    ("arena-spar3d-fox", "arena-spar3d-fox/a_fox.glb"),
]
BUDGET_PCTS = [25, 10, 4]


def isolated_env(tmp_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    buser = tmp_root / "blender_user"
    for sub in ("config", "scripts", "datafiles", "xdg_config", "xdg_cache"):
        (buser / sub).mkdir(parents=True, exist_ok=True)
    env["BLENDER_USER_CONFIG"] = str(buser / "config")
    env["BLENDER_USER_SCRIPTS"] = str(buser / "scripts")
    env["BLENDER_USER_DATAFILES"] = str(buser / "datafiles")
    env["XDG_CONFIG_HOME"] = str(buser / "xdg_config")
    env["XDG_CACHE_HOME"] = str(buser / "xdg_cache")
    env["TMPDIR"] = str(tmp_root)
    return env


def run_cmd(argv: list[str], env: dict[str, str], label: str) -> subprocess.CompletedProcess:
    cp = subprocess.run(argv, env=env, capture_output=True, text=True)
    if cp.returncode != 0:
        raise RuntimeError(
            f"{label} failed (exit {cp.returncode}):\nSTDOUT:\n{cp.stdout[-1200:]}\nSTDERR:\n{cp.stderr[-1200:]}"
        )
    return cp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True)
    ap.add_argument("--tmp-dir", required=True)
    ap.add_argument("--csv-out", required=True)
    args = ap.parse_args()

    cli = Path(args.cli).resolve()
    tmp = Path(args.tmp_dir).resolve() / "s6_probe"
    tmp.mkdir(parents=True, exist_ok=True)
    env = isolated_env(tmp)
    study_script = REPO_ROOT / "scripts" / "bake" / "study" / "_blender_study.py"

    rows = []
    within_rhos = []

    for model_id, rel in MODELS:
        high = BENCH_RAW / rel
        info_cp = run_cmd(
            ["timeout", "-s", "KILL", "120", "prlimit", "--as=18000000000", str(cli), "info", str(high)],
            env,
            f"info {model_id}",
        )
        high_faces = int(json.loads(info_cp.stdout)["topology"]["faces"])
        m_dir = tmp / model_id
        m_dir.mkdir(parents=True, exist_ok=True)
        # Pre-clean open/non-manifold generator surfaces once if needed so decimate + uv always succeeds cleanly
        geom_src = high
        if model_id.startswith("arena-"):
            cleaned = m_dir / "high_clean.glb"
            run_cmd(
                ["timeout", "-s", "KILL", "300", "prlimit", "--as=18000000000", str(cli), "clean", str(high), "-o", str(cleaned), "--allow-open"],
                env,
                f"clean {model_id}",
            )
            geom_src = cleaned

        m_rows = []
        for pct in BUDGET_PCTS:
            target = max(120, int(round(high_faces * (pct / 100.0))))
            cand_raw = m_dir / f"cand_{pct}pct.glb"
            cand_uv = m_dir / f"cand_{pct}pct_uv.glb"
            bake_dir = m_dir / f"bake_{pct}pct"
            shutil.rmtree(bake_dir, ignore_errors=True)

            run_cmd(
                [
                    "timeout", "-s", "KILL", "300", "prlimit", "--as=18000000000",
                    str(cli), "decimate", str(geom_src), "-o", str(cand_raw),
                    "--target-faces", str(target), "--allow-open",
                ],
                env,
                f"decimate {model_id} {pct}%",
            )

            # 1. Fast residual probe directly on `cand_raw` (NO UVs needed, NO PNGs written!)
            t_p0 = time.perf_counter()
            probe_cp = run_cmd(
                [
                    "timeout", "-s", "KILL", "120", "prlimit", "--as=18000000000",
                    str(cli), "bake", "--high", str(high), "--low", str(cand_raw),
                    "--probe-only",
                ],
                env,
                f"probe {model_id} {pct}%",
            )
            probe_wall_ms = round((time.perf_counter() - t_p0) * 1000.0, 2)
            pdoc = json.loads(probe_cp.stdout)
            probe_inproc_ms = round(float(pdoc["probe_seconds"]) * 1000.0, 2)

            # 2. Full UV unwrap + 1024 full PBR bake for ground-truth lit_PSNR comparison
            t_b0 = time.perf_counter()
            run_cmd(
                [
                    "timeout", "-s", "KILL", "300", "prlimit", "--as=18000000000",
                    str(cli), "uv", str(cand_raw), "-o", str(cand_uv),
                    "--texture-size", "1024", "--margin-px", "6", "--allow-open",
                ],
                env,
                f"uv {model_id} {pct}%",
            )
            run_cmd(
                [
                    "timeout", "-s", "KILL", "600", "prlimit", "--as=18000000000",
                    str(cli), "bake", "--high", str(high), "--low", str(cand_uv),
                    "-o", str(bake_dir), "--size", "1024",
                    "--maps", "basecolor,normal,ao,metalrough,emission",
                    "--margin-px", "6", "--rays", "32", "--backend", "cpu",
                ],
                env,
                f"full bake {model_id} {pct}%",
            )
            full_bake_s = round(time.perf_counter() - t_b0, 3)

            # Render ONE model and ONE budget setting per Blender process (per _IMPL_RULES.md line 1)
            arm_name = f"b_{pct}"
            ren_dir = m_dir / f"renders_{pct}pct"
            shutil.rmtree(ren_dir, ignore_errors=True)
            ren_dir.mkdir(parents=True, exist_ok=True)
            job_file = ren_dir / "job.json"
            job_file.write_text(
                json.dumps({
                    "mode": "render",
                    "input": str(high),
                    "res": 768,
                    "samples": 16,
                    "render_dir": str(ren_dir),
                    "out_json": str(ren_dir / "info.json"),
                    "arms": [{"name": arm_name, "path": str(bake_dir / "low_baked.glb"), "materials": "own"}],
                }, indent=2),
                encoding="utf-8",
            )
            run_cmd(
                [
                    "orch-res", "run", "blender", "--",
                    "timeout", "-s", "KILL", "900", "prlimit", "--as=10000000000",
                    "blender", "-b", "--factory-startup", "-P", str(study_script), "--", str(job_file),
                ],
                env,
                f"render {model_id} {pct}%",
            )
            lit = study_metrics.compare_dirs(ren_dir / "lit" / "input", ren_dir / "lit" / arm_name)
            shutil.rmtree(ren_dir, ignore_errors=True)
            shutil.rmtree(bake_dir, ignore_errors=True)

            row = {
                "model_id": model_id,
                "budget_pct": pct,
                "high_faces": high_faces,
                "low_faces": pdoc["low_faces"],
                "height_rms_rel": round(float(pdoc["height_rms_rel"]), 6),
                "height_p95_rel": round(float(pdoc["height_p95_rel"]), 6),
                "normal_energy_mean": round(float(pdoc["normal_energy_mean"]), 6),
                "normal_deg_mean": round(float(pdoc["normal_deg_mean"]), 3),
                "color_energy_mean": round(float(pdoc["color_energy_mean"]), 6),
                "composite_residual": round(float(pdoc["composite_residual"]), 6),
                "probe_inproc_ms": probe_inproc_ms,
                "probe_cli_ms": probe_wall_ms,
                "full_bake_s": full_bake_s,
                "lit_psnr_db": lit["psnr"],
                "lit_ssim": lit["ssim"],
            }
            m_rows.append(row)
            rows.append(row)

        comp_vals = [-r["composite_residual"] for r in m_rows]
        psnr_vals = [r["lit_psnr_db"] for r in m_rows]
        rho_m = float(spearmanr(comp_vals, psnr_vals).statistic)
        within_rhos.append((model_id, round(rho_m, 4)))
        print(f"=== [S6 {model_id}] within-model Spearman(-composite_residual, lit_PSNR) = {rho_m:.4f} ===", flush=True)
        for r in m_rows:
            print(
                f"  {r['budget_pct']:>2}% ({r['low_faces']:>5} f): composite={r['composite_residual']:.5f} "
                f"(h_rms={r['height_rms_rel']:.5f}, n_deg={r['normal_deg_mean']:.2f}°, col_var={r['color_energy_mean']:.5f}) "
                f"-> lit_PSNR={r['lit_psnr_db']:.2f} dB | probe={r['probe_inproc_ms']:.1f} ms vs bake={r['full_bake_s']:.2f} s",
                flush=True,
            )
        shutil.rmtree(m_dir, ignore_errors=True)

    pooled_comp = [-r["composite_residual"] for r in rows]
    pooled_h = [-r["height_rms_rel"] for r in rows]
    pooled_psnr = [r["lit_psnr_db"] for r in rows]
    rho_pooled_comp = round(float(spearmanr(pooled_comp, pooled_psnr).statistic), 4)
    rho_pooled_h = round(float(spearmanr(pooled_h, pooled_psnr).statistic), 4)

    csv_path = Path(args.csv_out)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = {
        "rows": rows,
        "within_model_spearman": dict(within_rhos),
        "pooled_spearman_neg_composite_vs_lit_psnr": rho_pooled_comp,
        "pooled_spearman_neg_height_rms_vs_lit_psnr": rho_pooled_h,
    }
    (tmp / "probe_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"=== [S6 DONE] Pooled Spearman(-composite, lit_PSNR) = {rho_pooled_comp}, "
        f"(-height_rms, lit_PSNR) = {rho_pooled_h}; within-model = {within_rhos} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
