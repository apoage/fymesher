#!/usr/bin/env python3
"""FYM-GM2: the upstream QuadriFlow executable (out-of-tree build, $FYMESHER_QUADRIFLOW) on raw vs consolidated meshes.

Usage: qf_arm.py <quadriflow exe> <out_dir> name=<mesh> ...   (numpy + trimesh for the OBJ export; meshes <= 400k faces)
Per mesh: geometry-only OBJ (vertices welded at 1e-6), `quadriflow -i in.obj -o out.obj -f 2500` (2,500 quads = 5,000
triangles), then quad share / irregular share (tables.poly_stats) and wall time. One process at a time.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tables import poly_stats  # noqa: E402

exe, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
for kv in sys.argv[3:]:
    name, mesh = kv.split("=", 1)
    s = trimesh.load(mesh, force="mesh", process=False)
    m = trimesh.Trimesh(s.vertices, s.faces, process=False)
    m.merge_vertices(digits_vertex=6)
    src = out / f"{name}_in.obj"
    m.export(src)
    dst = out / f"{name}_qf.obj"
    t = time.time()
    p = subprocess.run(["timeout", "-s", "KILL", "900", "prlimit", "--as=8000000000", exe, "-i", str(src), "-o", str(dst), "-f", "2500"],
                       capture_output=True, text=True)
    row = {"name": name, "rc": p.returncode, "s": round(time.time() - t, 1)}
    if p.returncode == 0 and dst.exists():
        row.update(poly_stats(dst) or {})
    print(json.dumps(row), flush=True)
    src.unlink()
