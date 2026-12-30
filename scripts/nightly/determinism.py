#!/usr/bin/env python3
"""G5: per command, one thread against four on a mesh of >= 1 M triangles; every written byte must be the same.

usage: determinism.py <fymesher> <work dir> <mesh of >= 1 M triangles>     exit 0 = all commands the same.
Files are compared byte for byte; JSON (stdout and *.json) with the values of timing / memory keys masked."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# name -> (argv, per-run timeout). {m} = the big mesh, {d} = a mesh decimated from it (made once, 1 thread).
COMMANDS = {
    "info": ("info {m}", 300),
    "features": ("features {m} --dump feature_edges.json", 300),
    "diagnose": ("diagnose {m}", 600),
    "clean": ("clean {m} -o out.glb --report report.json", 900),
    "decimate": ("decimate {m} -o out.glb --target-faces 100000", 600),
    "remesh": ("remesh {m} -o out.glb --target-faces 100000", 900),
    "voxel": ("voxel {m} -o out.glb --faces 100000", 900),
    "quad": ("quad {m} --out quads --budgets 8000", 1200),
    "visibility": ("visibility {m} --scores scores.bin", 900),
    "field": ("field {m} --out field --predecimate 100000", 600),
    "dist": ("dist {m} {d}", 600),
    "score": ("score {m} {d}", 600),
    "mirror-asym": ("mirror-asym {m}", 600),
    "run": ("run builtin:decimate {m} --out run", 900),
    "uv": ("uv {m} -o out.glb", 1500),
}


def mask(o):
    if isinstance(o, dict):
        return {k: "<V>" if "seconds" in k or k == "peak_rss_mb" else mask(v) for k, v in o.items()}
    return [mask(v) for v in o] if isinstance(o, list) else o


def canon(path: Path) -> bytes:
    data = path.read_bytes()
    if path.suffix == ".json" or path.name == "stdout":
        try:
            return json.dumps(mask(json.loads(data))).encode()
        except ValueError:
            pass
    return data


def one(binary: Path, argv: list[str], d: Path, threads: int, timeout: int) -> int | str:
    d.mkdir(parents=True)
    env = dict(os.environ, RAYON_NUM_THREADS=str(threads))
    with (d / "stdout").open("wb") as out, (d.parent / f"stderr{threads}").open("wb") as err:
        try:
            return subprocess.run([binary, *argv], cwd=d, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                                  timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            return f"timeout > {timeout} s"


def compare(a: Path, b: Path) -> str | None:
    fa = {p.relative_to(a).as_posix() for p in a.rglob("*") if p.is_file()}
    fb = {p.relative_to(b).as_posix() for p in b.rglob("*") if p.is_file()}
    if fa != fb:
        return f"different files: {sorted(fa ^ fb)}"
    diff = [n for n in sorted(fa) if canon(a / n) != canon(b / n)]
    return f"differ: {diff}" if diff else None


def main(argv: list[str]) -> int:
    binary, work, mesh = (Path(a).resolve() for a in argv[:3])
    only = argv[3].split(",") if len(argv) > 3 else list(COMMANDS)
    work.mkdir(parents=True, exist_ok=True)
    half = work / "half.glb"
    subprocess.run([binary, "decimate", mesh, "-o", half, "--target-faces", "200000"], check=True, capture_output=True,
                   timeout=600, env=dict(os.environ, RAYON_NUM_THREADS="1"))
    bad = 0
    for name in only:
        cmd, timeout = COMMANDS[name]
        args = [t.format(m=mesh, d=half) for t in cmd.split()]
        d = work / name
        t0 = time.monotonic()
        rcs = [one(binary, args, d / f"t{n}", n, timeout) for n in (1, 4)]
        if rcs[0] != rcs[1] or rcs[0] != 0:
            err = (d / "stderr1").read_text(errors="replace").strip().splitlines()
            why = f"exit {rcs[0]} at 1 thread, {rcs[1]} at 4 {err[-1][:160] if err else ''}"
        else:
            why = compare(d / "t1", d / "t4")
        bad += bool(why)
        print(f"{'FAIL' if why else 'PASS'} {name} ({time.monotonic() - t0:.0f} s){': ' + why if why else ''}", flush=True)
        if not why:
            shutil.rmtree(d)
    print(f"determinism: {len(only)} commands, {bad} not byte-identical or not exit 0")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
