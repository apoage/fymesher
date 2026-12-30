#!/usr/bin/env python3
"""FYM-X1b: build the 16 input meshes of the unwrapper comparison (geometry only, no UVs needed).

12 = 6 public models x 2 game budgets (500 and 2,000 triangles), decimated by the fymesher CLI
(`clean.t210` + `decimate.qem`, the recipe of out/attrs_v09/scripts/bench_a9.py without --attributes);
4 = synthetic primitives (box, cylinder, bevelled box, L-shaped pipe).

Usage: make_inputs.py <fymesher-cli> <out-dir>     (bench models from ~/.cache/fymesher-bench/raw, read-only)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import trimesh

RAW = Path(os.path.expanduser("~/.cache/fymesher-bench/raw"))
MODELS = [  # (name, kind, file under RAW)
    ("khr-boombox", "hard-surface", "khr-boombox/BoomBox.glb"),
    ("khr-lantern", "hard-surface", "khr-lantern/Lantern.glb"),
    ("arena-spar3d-fox", "organic", "arena-spar3d-fox/a_fox.glb"),
    ("obja-diane-iv", "organic", "obja-diane-iv-louvre-museum-84dbfc/84dbfc59f41a4ceaa71be6cce3bc3899.glb"),
    ("khr-chair-damask", "multi-part", "khr-chair-damask/ChairDamaskPurplegold.glb"),
    ("khr-traffic-cone", "multi-part", "khr-traffic-cone/TrafficCone.glb"),
]
BUDGETS = [500, 2000]
CLEAN = {
    "weld": 1e-7, "min_escapes": 0, "strip": False, "strip_after_seal": False, "repair_k3": False,
    "repair_partner": False, "repair_patches": False, "fix_nonmanifold": False, "fix_orientation": False,
    "seal": False, "passes": 1,
}


def bevelled_box(size=(1.0, 0.6, 0.4), bevel=0.08) -> trimesh.Trimesh:
    """Chamfered box = convex hull of the 24 corner points pulled in by `bevel` along each axis."""
    h = np.asarray(size) / 2.0
    pts = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                c = np.array([sx, sy, sz]) * h
                for ax in range(3):
                    p = c.copy()
                    p[ax] -= np.sign(c[ax]) * bevel
                    pts.append(p)
    return trimesh.convex.convex_hull(np.array(pts))


def l_pipe(radius=0.12, leg=1.0, sections=16, rings_per_leg=6) -> trimesh.Trimesh:
    """Closed tube swept along an L (x leg then y leg) with a mitred 90-degree bend and flat end caps."""
    path = [np.array([-leg, 0.0, 0.0]) + np.array([t * leg, 0, 0]) for t in np.linspace(0, 1, rings_per_leg + 1)]
    path += [np.array([0.0, t * leg, 0.0]) for t in np.linspace(0, 1, rings_per_leg + 1)[1:]]
    ang = np.linspace(0, 2 * np.pi, sections, endpoint=False)
    rings = []
    bend = rings_per_leg
    for i, p in enumerate(path):
        circ_a = np.cos(ang)  # component in the plane of the bend
        circ_z = np.sin(ang)
        if i < bend:      # along +x: cross-section in (y, z)
            r = np.stack([np.zeros_like(ang), circ_a * radius, circ_z * radius], 1)
        elif i > bend:    # along +y: cross-section in (x, z)
            r = np.stack([-circ_a * radius, np.zeros_like(ang), circ_z * radius], 1)
        else:             # mitre plane x = -y: stretch the in-plane axis by sqrt(2)
            r = np.stack([-circ_a * radius, circ_a * radius, circ_z * radius], 1)
        rings.append(p + r)
    V = np.concatenate(rings)
    n = len(rings)
    F = []
    for i in range(n - 1):
        for k in range(sections):
            a, b = i * sections + k, i * sections + (k + 1) % sections
            c, d = a + sections, b + sections
            F += [[a, b, d], [a, d, c]]
    c0 = len(V)
    c1 = c0 + 1
    V = np.vstack([V, path[0], path[-1]])
    for k in range(sections):
        F.append([c0, (k + 1) % sections, k])
        F.append([c1, (n - 1) * sections + k, (n - 1) * sections + (k + 1) % sections])
    m = trimesh.Trimesh(V, np.array(F), process=True)
    trimesh.repair.fix_normals(m)
    return m


def primitives() -> dict[str, trimesh.Trimesh]:
    return {
        "syn-box": trimesh.creation.box(extents=(1.0, 0.7, 0.5)),
        "syn-cylinder": trimesh.creation.cylinder(radius=0.3, height=1.0, sections=24),
        "syn-bevel-box": bevelled_box(),
        "syn-l-pipe": l_pipe(),
    }


def run_cli(cli: str, src: Path, target: int, out_dir: Path) -> dict:
    rec = out_dir / "recipe.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    rec.write_text(json.dumps({"recipe": 1, "id": "x1b", "load": {"weld": {"mode": "raw"}}, "steps": [
        {"do": "run", "id": "c", "module": "clean.t210", "params": CLEAN},
        {"do": "run", "id": "d", "module": "decimate.qem", "params": {"target_faces": target}},
        {"do": "save", "id": "o", "path": "out.glb"},
    ]}))
    cmd = ["timeout", "-s", "KILL", "900", "prlimit", "--as=12000000000", cli, "run", str(rec), str(src),
           "-o", str(out_dir)]
    p = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    # FYM-BH1 / BH1v: exit 4 = out.glb written over `target` (still a usable comparison input; the report says so)
    if p.returncode not in (0, 4):
        raise RuntimeError(f"rc={p.returncode}: {p.stderr[-1500:]}")
    return json.loads(p.stdout)


def main() -> int:
    cli, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name, kind, rel in MODELS:
        for b in BUDGETS:
            tag = f"{name}_{b}"
            work = out / "work" / tag
            js = run_cli(cli, RAW / rel, b, work)
            m = trimesh.load(work / "out.glb", force="mesh", process=False)
            dst = out / f"{tag}.glb"
            m.export(dst)
            manifest.append({"name": tag, "kind": kind, "source": rel, "budget": b, "faces": int(len(m.faces))})
            print(tag, len(m.faces), flush=True)
    for name, m in primitives().items():
        dst = out / f"{name}.glb"
        m.export(dst)
        manifest.append({"name": name, "kind": "synthetic", "source": "make_inputs.py", "budget": None,
                         "faces": int(len(m.faces))})
        print(name, len(m.faces), m.is_watertight, flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
