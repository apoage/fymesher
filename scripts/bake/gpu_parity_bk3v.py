#!/usr/bin/env python3
"""FYM-BK3v: CPU vs GPU map comparison on real models, every map type, on the hardware adapter and on the software
Vulkan adapter (lavapipe), plus run-to-run determinism per adapter. Own script (the lane's bounds are tested on one
synthetic fixture only).

    python3 scripts/bake/gpu_parity_bk3v.py --cli <fymesher built with --features gpu> --work $TMPDIR/gpu --out <json>

Per (model, adapter, map): share of texels whose every channel is within 1 LSB (8-bit) / 2 LSB (16-bit) of the CPU,
p99.9 / max absolute difference in LSB, texels differing at all, and whether two GPU runs gave identical bytes.
GPU runs go through `orch-res run gpu`, one at a time.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

MAPS = "color,normal,height,position,id,ao,bent_normal,thickness,curvature,metalrough,emission"


def bake(cli, high, low, out, backend, adapter=None, size=1024, rays=32):
    shutil.rmtree(out, ignore_errors=True)
    cmd = ["timeout", "-s", "KILL", "1200", "prlimit", "--as=16000000000", str(cli), "bake", "--high", str(high), "--low", str(low),
           "-o", str(out), "--maps", MAPS, "--size", str(size), "--rays", str(rays), "--no-glb", "--backend", backend]
    env = None
    if backend == "gpu":
        import os
        env = dict(os.environ, FYMESHER_GPU_ADAPTER=adapter)
        cmd = ["orch-res", "run", "gpu", "--"] + cmd
    cp = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if cp.returncode != 0:
        raise RuntimeError(f"bake {backend} {adapter} failed {cp.returncode}: {cp.stderr[-500:]}")
    rep = json.loads((out / "bake_report.json").read_text())
    return rep


def load(p):
    im = Image.open(p)
    a = np.asarray(im)
    return a.astype(np.int64), (16 if a.dtype == np.uint16 else 8)


def compare(cpu_dir, gpu_dir):
    res = {}
    for p in sorted(cpu_dir.glob("*.png")):
        a, bits = load(p)
        b, _ = load(gpu_dir / p.name)
        d = np.abs(a - b)
        if d.ndim == 3:
            d = d.max(axis=2)
        tol = 1 if bits == 8 else 2
        res[p.stem] = {"bits": bits, "within_tol_share": round(float((d <= tol).mean()), 6),
                       "differ_texels": int((d > 0).sum()), "p999_lsb": float(np.percentile(d, 99.9)), "max_lsb": int(d.max())}
    return res


def same_bytes(d1, d2):
    return all((d1 / p.name).read_bytes() == (d2 / p.name).read_bytes() for p in d1.glob("*.png"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", required=True, help="id=high_path:low_path,...")
    ap.add_argument("--adapters", default="hardware,software")
    a = ap.parse_args()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    out = {}
    for spec in a.models.split(","):
        mid, paths = spec.split("=")
        high, low = paths.split(":")
        cpu = work / mid / "cpu"
        rep_c = bake(a.cli, high, low, cpu, "cpu")
        out[mid] = {"cpu_seconds": rep_c.get("seconds")}
        for ad in a.adapters.split(","):
            g1, g2 = work / mid / f"{ad}_1", work / mid / f"{ad}_2"
            rep1 = bake(a.cli, high, low, g1, "gpu", ad)
            rep2 = bake(a.cli, high, low, g2, "gpu", ad)
            out[mid][ad] = {"backend_used": rep1.get("backend_used"), "adapter": rep1.get("gpu_adapter") or rep1.get("adapter"),
                            "seconds": rep1.get("seconds"), "run_to_run_identical": same_bytes(g1, g2),
                            "maps": compare(cpu, g1)}
            shutil.rmtree(g2, ignore_errors=True)
        if "hardware" in out[mid] and "software" in out[mid]:
            out[mid]["hardware_vs_software"] = compare(work / mid / "hardware_1", work / mid / "software_1")
        Path(a.out).write_text(json.dumps(out, indent=1))
        print(f"[model] {mid} done", flush=True)
    print(json.dumps(out)[:3000])


if __name__ == "__main__":
    main()
