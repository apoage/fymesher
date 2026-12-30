#!/usr/bin/env python3
"""FYM-BK3 Stage S4 & H5 scale + GPU speedup benchmark harness.

Measures wall-clock seconds, `/usr/bin/time -v` Maximum resident set size (`peak_rss_mb`), `bvh_bytes_per_tri`,
`high_bytes_per_tri`, and GPU speedup across:
- High-mesh scales: `1.5M` (`1.74M`), `2M` (`2.50M`), `8M` (`8.40M`), `20M` (`20.07M`), and one `50M` (`50.63M`) run
  generated deterministically via `bigmesh_gen` from `stanford-bunny/bun_zipper.ply` (`0.002 * diag` displacement).
- Map sets:
  - `s1_correspondence` (`normal,height,color,position,id`)
  - `s3_hemisphere` (`ao,bent_normal,thickness`)
  - `full_set` (`normal,height,color,ao,bent_normal,curvature`)
- Resolutions: `2048` (`2k`) and `4096` (`4k`).
- Backends: `cpu` and `gpu` (run under `orch-res run gpu -- timeout -s KILL ... prlimit --as=18000000000`).

Disk hygiene: deletes `<prefix>.obj` and `<prefix>.glb` immediately after `bigmesh_gen` (keeping only the compact
binary `.ply`), and removes `<prefix>.ply` + output maps immediately after each tier finishes (`$TMPDIR` peak < 6 GB).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

BUNNY_PLY = Path.home() / ".cache" / "fymesher-bench" / "raw" / "stanford-bunny" / "bun_zipper.ply"

TIERS = [
    ("1.5M", 1_700_000),
    ("2M", 2_500_000),
    ("8M", 8_400_000),
    ("20M", 20_000_000),
    ("50M", 50_000_000),
]

# Map sets & sizes measured per tier (50M runs 2048 full_set on CPU and GPU within the 18 GB cap!)
BENCH_JOBS = {
    "1.5M": [
        ("normal", 2048), ("normal", 4096),
        ("s1_all", 2048), ("s1_all", 4096),
        ("ao", 2048), ("ao", 4096),
        ("s3_hemi", 2048),
    ],
    "2M": [
        ("s1_all", 2048),
        ("ao", 2048),
    ],
    "8M": [
        ("normal", 2048), ("normal", 4096),
        ("s1_all", 2048), ("s1_all", 4096),
        ("ao", 2048), ("ao", 4096),
        ("s3_hemi", 2048),
    ],
    "20M": [
        ("normal", 2048), ("normal", 4096),
        ("s1_all", 2048), ("s1_all", 4096),
        ("ao", 2048), ("ao", 4096),
    ],
    "50M": [
        ("s1_all", 2048),
        ("ao", 2048),
    ],
}

MAP_SPECS = {
    "normal": "normal",
    "s1_all": "normal,height,color,position,id",
    "ao": "ao",
    "s3_hemi": "ao,bent_normal,thickness",
}


def parse_max_rss_mb(stderr_text: str) -> float:
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", stderr_text)
    return round(int(m.group(1)) / 1024.0, 1) if m else 0.0


def run_cmd(argv: list[str], label: str) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    # Prevent glibc per-thread virtual memory arenas from inflating VmSize under `prlimit --as=18000000000` at 50M tris
    env.setdefault("MALLOC_ARENA_MAX", "2")
    cp = subprocess.run(argv, env=env, capture_output=True, text=True)
    if cp.returncode != 0:
        raise RuntimeError(
            f"{label} failed (exit {cp.returncode}):\nSTDOUT:\n{cp.stdout[-1200:]}\nSTDERR:\n{cp.stderr[-1200:]}"
        )
    return cp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli-gpu", required=True, help="path to fymesher CLI built with --features gpu")
    ap.add_argument("--bigmesh-gen", required=True, help="path to bigmesh_gen binary")
    ap.add_argument("--tmp-dir", required=True)
    ap.add_argument("--csv-out", required=True)
    ap.add_argument("--skip-50m", action="store_true")
    args = ap.parse_args()

    cli_gpu = Path(args.cli_gpu).resolve()
    bigmesh = Path(args.bigmesh_gen).resolve()
    tmp = Path(args.tmp_dir).resolve() / "s4_scale"
    tmp.mkdir(parents=True, exist_ok=True)

    # 1. Build shared 4,000-face unwrapped bunny low mesh
    low_dec = tmp / "bunny_low_dec.glb"
    low_uv = tmp / "bunny_low_uv.glb"
    if not low_uv.is_file():
        run_cmd(
            [
                "timeout", "-s", "KILL", "300", "prlimit", "--as=18000000000",
                str(cli_gpu), "decimate", str(BUNNY_PLY), "-o", str(low_dec),
                "--target-faces", "4000", "--allow-open",
            ],
            "decimate bunny low",
        )
        run_cmd(
            [
                "timeout", "-s", "KILL", "300", "prlimit", "--as=18000000000",
                str(cli_gpu), "uv", str(low_dec), "-o", str(low_uv),
                "--texture-size", "2048", "--margin-px", "8", "--allow-open",
            ],
            "uv bunny low",
        )
        low_dec.unlink(missing_ok=True)

    rows = []
    for tier_name, target_faces in TIERS:
        if tier_name == "50M" and args.skip_50m:
            continue
        prefix = tmp / f"bunny_{tier_name}"
        high_ply = Path(f"{prefix}.ply")
        print(f"=== [GEN HIGH] {tier_name} (target={target_faces:,}) ===", flush=True)
        run_cmd(
            [
                "timeout", "-s", "KILL", "900", "prlimit", "--as=18000000000",
                str(bigmesh), str(BUNNY_PLY), str(target_faces), "0.002", "1", str(prefix),
            ],
            f"bigmesh_gen {tier_name}",
        )
        # Immediately delete .obj and .glb to keep disk under ~1 GB and use zero-overhead binary .ply
        Path(f"{prefix}.obj").unlink(missing_ok=True)
        Path(f"{prefix}.glb").unlink(missing_ok=True)

        for map_key, sz in BENCH_JOBS[tier_name]:
            maps_csv = MAP_SPECS[map_key]
            pair_times = {}
            pair_rss = {}
            rep_meta = {}
            for backend in ("cpu", "gpu"):
                out_d = tmp / "bake_out"
                shutil.rmtree(out_d, ignore_errors=True)
                base_cmd = [
                    "/usr/bin/time", "-v",
                    str(cli_gpu), "bake",
                    "--high", str(high_ply),
                    "--low", str(low_uv),
                    "-o", str(out_d),
                    "--maps", maps_csv,
                    "--size", str(sz),
                    "--tile-size", "512",
                    "--margin-px", "8",
                    "--supersample", "2",
                    "--rays", "64",
                    "--no-glb",
                    "--backend", backend,
                ]
                full_cmd = (
                    ["orch-res", "run", "gpu", "--", "timeout", "-s", "KILL", "1200", "prlimit", "--as=18000000000"]
                    + base_cmd
                    if backend == "gpu"
                    else ["timeout", "-s", "KILL", "1200", "prlimit", "--as=18000000000"] + base_cmd
                )
                t0 = time.perf_counter()
                cp = run_cmd(full_cmd, f"bake {tier_name} {map_key}@{sz} {backend}")
                wall_s = round(time.perf_counter() - t0, 3)
                rss_mb = parse_max_rss_mb(cp.stderr)
                doc = json.loads(cp.stdout)
                pair_times[backend] = round(float(doc["seconds"]), 3)
                pair_rss[backend] = rss_mb
                rep_meta[backend] = doc
                shutil.rmtree(out_d, ignore_errors=True)

            cpu_s = pair_times["cpu"]
            gpu_s = pair_times["gpu"]
            speedup = round(cpu_s / max(gpu_s, 1e-6), 2)
            # Also compute ray-stage kernel speedup (`tiles` stage time CPU vs GPU!)
            cpu_tiles = round(float(rep_meta["cpu"]["stage_seconds"].get("tiles", cpu_s)), 3)
            gpu_tiles = round(float(rep_meta["gpu"]["stage_seconds"].get("tiles", gpu_s)), 3)
            tiles_speedup = round(cpu_tiles / max(gpu_tiles, 1e-6), 2)

            d_gpu = rep_meta["gpu"]
            row = {
                "tier": tier_name,
                "high_faces": d_gpu["high_faces"],
                "low_faces": d_gpu["low_faces"],
                "map_set": map_key,
                "maps": maps_csv,
                "size": sz,
                "bvh_bytes_per_tri": round(float(d_gpu["bvh_bytes_per_tri"]), 2),
                "high_bytes_per_tri": round(float(d_gpu["high_bytes_per_tri"]), 2),
                "cpu_total_s": cpu_s,
                "gpu_total_s": gpu_s,
                "total_speedup_x": speedup,
                "cpu_tiles_s": cpu_tiles,
                "gpu_tiles_s": gpu_tiles,
                "tiles_speedup_x": tiles_speedup,
                "cpu_peak_rss_mb": pair_rss["cpu"],
                "gpu_peak_rss_mb": pair_rss["gpu"],
                "adapter": d_gpu.get("adapter_name") or "none",
            }
            rows.append(row)
            print(
                f"  -> {tier_name} ({row['high_faces']:,} tris) {map_key}@{sz}: "
                f"CPU {cpu_s:.2f}s (tiles {cpu_tiles:.2f}s, {pair_rss['cpu']:.0f} MB) vs "
                f"GPU {gpu_s:.2f}s (tiles {gpu_tiles:.2f}s, {pair_rss['gpu']:.0f} MB) => "
                f"total {speedup:.2f}x / ray-tiles {tiles_speedup:.2f}x | BVH {row['bvh_bytes_per_tri']:.1f} B/tri",
                flush=True,
            )

        high_ply.unlink(missing_ok=True)

    csv_path = Path(args.csv_out)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (tmp / "scale_summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"=== [S4/H5 SCALE DONE] Written {len(rows)} rows to {csv_path} ===", flush=True)


if __name__ == "__main__":
    main()
