#!/usr/bin/env python3
"""FYM-G1q synthetic guide cases with exact expectations, and the UV-sphere reference for the loop counter.

Cases (each: a rough closed triangle shape; `prepare` remeshes it isotropically with the fymesher CLI so the input
triangulation carries no loop structure of its own, then writes guides.json with keep=exact loops on the surface):
- sphere: unit sphere, one guide circle at latitude 30 deg.
- capsule ('limb'): radius 0.3, axis x, cylinder length 2; three cross-section rings at x = -0.5, 0, 0.5.
- puck ('eye'): disc radius 1, height 0.2 (closed); two concentric rings r = 0.3 and 0.45 on the flat top.
Usage: synth.py <out-dir> --cli <fymesher>
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np


def uv_sphere(n_lat: int, n_lon: int) -> tuple[np.ndarray, list[list[int]]]:
    """Quad UV sphere (triangle fans at the poles): n_lat - 1 latitude rings, exact latitude loops."""
    V = [[0.0, 0.0, 1.0]]
    for i in range(1, n_lat):
        th = math.pi * i / n_lat
        for j in range(n_lon):
            ph = 2 * math.pi * j / n_lon
            V.append([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)])
    V.append([0.0, 0.0, -1.0])
    F = []
    ring = lambda i, j: 1 + (i - 1) * n_lon + (j % n_lon)  # noqa: E731
    for j in range(n_lon):
        F.append([0, ring(1, j), ring(1, j + 1)])
    for i in range(1, n_lat - 1):
        for j in range(n_lon):
            F.append([ring(i, j), ring(i + 1, j), ring(i + 1, j + 1), ring(i, j + 1)])
    s = len(V) - 1
    for j in range(n_lon):
        F.append([ring(n_lat - 1, j + 1), ring(n_lat - 1, j), s])
    return np.asarray(V), F


def circle(c, r, axis, n=128):
    c = np.asarray(c, float)
    a = np.zeros(3)
    a[axis] = 1.0
    u = np.array([1.0, 0, 0]) if axis != 0 else np.array([0, 1.0, 0])
    u -= a * np.dot(u, a)
    u /= np.linalg.norm(u)
    w = np.cross(a, u)
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    return c + r * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * w)


def shape(name: str):
    import trimesh
    if name == "sphere":
        m = trimesh.creation.icosphere(subdivisions=4)
        rings = [circle([0, 0, math.sin(math.radians(30))], math.cos(math.radians(30)), 2)]
    elif name == "capsule":
        m = trimesh.creation.capsule(height=2.0, radius=0.3, count=[48, 48])
        m.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [0, 1, 0]))
        rings = [circle([x, 0, 0], 0.3, 0) for x in (-0.5, 0.0, 0.5)]
    elif name == "puck":
        m = trimesh.creation.cylinder(radius=1.0, height=0.2, sections=128)
        rings = [circle([0, 0, 0.1], r, 2) for r in (0.3, 0.45)]
    else:
        raise ValueError(name)
    return m, rings


def write_obj(path: Path, V, F):
    with open(path, "w") as f:
        f.write("".join(f"v {x:.9g} {y:.9g} {z:.9g}\n" for x, y, z in V))
        f.write("".join("f " + " ".join(str(i + 1) for i in fc) + "\n" for fc in F))


def prepare(out: Path, cli: Path, names=("sphere", "capsule", "puck")) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for n in names:
        m, rings = shape(n)
        raw = out / f"{n}_raw.obj"
        write_obj(raw, m.vertices, m.faces.tolist())
        inp = out / f"{n}.obj"
        r = subprocess.run([str(cli), "remesh", str(raw), "-o", str(inp), "--target-faces", "20000"],
                           capture_output=True, text=True, timeout=900)
        if r.returncode not in (0, 4):  # FYM-BH1 / BH1v: 4 = remesh written over budget (still a usable input)
            raise SystemExit(f"remesh {n}: rc {r.returncode}: {r.stderr[-400:]}")
        g = {"version": 1, "loops": [{"id": f"{n}_ring{k}", "points": np.round(p, 7).tolist(), "keep": "exact",
                                      "extra_loops": 0} for k, p in enumerate(rings)]}
        (out / f"{n}_guides.json").write_text(json.dumps(g))
    V, F = uv_sphere(24, 32)
    write_obj(out / "ref_uv_sphere.obj", V, F)
    lat = [{"id": f"lat{i}", "points": (np.array([[math.sin(math.pi * i / 24) * math.cos(t),
                                                   math.sin(math.pi * i / 24) * math.sin(t),
                                                   math.cos(math.pi * i / 24)] for t in np.linspace(0, 2 * math.pi, 200, endpoint=False)])).round(9).tolist(),
            "keep": "exact"} for i in (4, 8, 12)]
    off = [{"id": "between", "points": (np.array([[math.sin(math.pi * 8.5 / 24) * math.cos(t), math.sin(math.pi * 8.5 / 24) * math.sin(t),
                                                   math.cos(math.pi * 8.5 / 24)] for t in np.linspace(0, 2 * math.pi, 200, endpoint=False)])).round(9).tolist(),
            "keep": "exact"}]
    (out / "ref_uv_sphere_guides.json").write_text(json.dumps({"version": 1, "loops": lat + off}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--cli", type=Path, required=True)
    a = ap.parse_args()
    prepare(a.out, a.cli)
