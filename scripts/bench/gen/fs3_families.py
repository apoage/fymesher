#!/usr/bin/env python3
"""FYM-FS3 ground-truth objects for the term-library families (scripts/structure/terms/<family>.py): exact programs
(the family's own parameter dict), a clean mesh and three degradation levels, so a family's fit can be scored by
parameter recovery.

    deg  n0  clean: the family's own emission at a very fine resolution (res = 3e-4 x diag)
         n1  rounded + noisy: midpoint-subdivided clean mesh to >= 40k triangles, then Gaussian displacement along
             vertex normals, sigma 0.15 % diag (seeded)
         n2  voxelised: surface nets of the family's signed distance on a grid of diag / 80 cells, staircase 0.3
             (geom.surface_nets: the vertices pulled toward cell centres, a quantised look)

Usage: fs3_families.py <out_dir> [--family deformed|horn|...]   writes <out>/<family>/<name>_<deg>.obj + <name>.json
Deterministic (fixed seeds). numpy + scipy only.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "structure" / "terms"))

import geom  # noqa: E402
import _fs3_core as core  # noqa: E402

DEGS = ("n0", "n1", "n2")


def _rot(seed):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=3)
    return list(v / np.linalg.norm(v) * rng.uniform(0.2, 2.5))


def deformed_objects():
    import deformed as D

    def mk(kind, half, r, taper=(0, 0), twist=0.0, bend=0.0, seed=0):
        p = D._default(kind)
        p.update(c=[0.05 * seed, -0.03 * seed, 0.02 * seed], rot=_rot(100 + seed), half=list(half), r=r,
                 taper=list(taper), twist=twist, bend=bend)
        return p
    return {
        "bevel_crate": mk("rbox", (0.5, 0.4, 0.35), 0.06, seed=1),
        "draft_box": mk("rbox", (0.4, 0.3, 0.5), 0.02, taper=(-0.2, -0.25), seed=2),
        "bent_pipe": mk("rcyl", (0.15, 0.15, 0.7), 0.01, bend=1.0, seed=3),
        "twist_prism": mk("rbox", (0.25, 0.15, 0.6), 0.0, twist=0.8, seed=4),
        "cone_handle": mk("rcyl", (0.2, 0.2, 0.6), 0.04, taper=(-0.4, -0.4), seed=5),
    }


def horn_objects():
    def mk(ctrl, radius, seed):
        R = core.rotvec_to_matrix(_rot(200 + seed))
        c = (np.asarray(ctrl, float) @ R.T).tolist()
        return {"family": "horn", "kind": "horn", "ctrl": c, "radius": list(radius), "caps": [True, True]}
    return {
        "horn": mk([[0, 0, 0], [0.3, 0, 0.2], [0.6, 0.1, 0.6], [0.5, 0.3, 1.0], [0.2, 0.5, 1.1]], [0.15, -0.1, -0.02], 1),
        "elbow_pipe": mk([[0, 0, 0], [0, 0, 0.5], [0, 0, 0.8], [0.3, 0, 0.8], [0.8, 0, 0.8]], [0.1, 0.0, 0.0], 2),
        "s_tube": mk([[0, 0, 0], [0.4, 0, 0.1], [0.4, 0.4, 0.5], [0.0, 0.4, 0.7], [0.0, 0.8, 1.0], [0.4, 0.8, 1.2]],
                     [0.07, 0.02, -0.02], 3),
        "tusk": mk([[0, 0, 0], [0.2, 0, 0.4], [0.2, 0, 0.8], [-0.1, 0, 1.0]], [0.12, -0.11, 0.0], 4),
        "handle_arc": mk([[0, 0, 0], [0, 0.0, 0.4], [0.5, 0, 0.6], [1.0, 0, 0.4], [1.0, 0, 0.0]], [0.06, 0.0, 0.0], 5),
    }


def curves_objects():
    """Sharp solids (bevel 0): the truth curves are the solid's feature edges (deformed.guides)."""
    import deformed as D

    def mk(kind, half, taper=(0, 0), twist=0.0, bend=0.0, seed=0):
        p = D._default(kind)
        p.update(c=[0.02 * seed, 0.01 * seed, -0.02 * seed], rot=_rot(300 + seed), half=list(half), r=0.0,
                 taper=list(taper), twist=twist, bend=bend)
        return {"family": "curves", "solid": p}
    return {
        "sharp_box": mk("rbox", (0.5, 0.3, 0.2), seed=1),
        "draft_block": mk("rbox", (0.4, 0.3, 0.3), taper=(-0.3, -0.2), seed=2),
        "bent_bar": mk("rbox", (0.12, 0.08, 0.6), bend=0.9, seed=3),
        "twist_bar": mk("rbox", (0.2, 0.12, 0.6), twist=0.6, seed=4),
        "cylinder": mk("rcyl", (0.3, 0.3, 0.4), seed=5),
    }


def repeat_objects():
    """Patterns of family-1 generators (axis-aligned programs: no global rotation in this first set)."""
    import deformed as D

    def term(kind, c, half, r=0.0, taper=(0, 0), rot=(0, 0, 0), bend=0.0):
        p = D._default(kind)
        p.update(c=list(c), rot=list(rot), half=list(half), r=r, taper=list(taper), bend=bend)
        return p
    plate = term("rbox", (0, 0, 0), (0.6, 0.6, 0.05), r=0.01)
    stud = term("rcyl", (0.4, 0, 0.09), (0.06, 0.06, 0.04), r=0.008)
    radial = {"family": "repeat", "kind": "pattern", "generator": stud, "extras": [plate],
              "pattern": {"type": "radial", "centre": [0, 0, 0], "axis": [0, 0, 1], "n": 8, "slots": list(range(8)),
                          "radius": 0.4}}
    bar = term("rbox", (0, 0, 0), (0.8, 0.1, 0.1), r=0.01)
    tooth = term("rbox", (-0.6, 0, 0.2), (0.04, 0.08, 0.1), r=0.01)
    linear = {"family": "repeat", "kind": "pattern", "generator": tooth, "extras": [bar],
              "pattern": {"type": "linear", "origin": [-0.6, 0, 0.2], "step": [0.2, 0, 0], "slots": list(range(7)), "n": 7}}
    plate2 = term("rbox", (0, 0, 0), (0.5, 0.4, 0.05), r=0.01)
    stud2 = term("rcyl", (-0.33, -0.22, 0.08), (0.05, 0.05, 0.03), r=0.005)
    lattice = {"family": "repeat", "kind": "pattern", "generator": stud2, "extras": [plate2],
               "pattern": {"type": "lattice", "origin": [-0.33, -0.22, 0.08], "step1": [0.22, 0, 0], "step2": [0, 0.22, 0],
                           "slots": [[i, j] for i in range(4) for j in range(3)], "n": [4, 3]}}
    root = term("rcyl", (0, 0, 0.5), (0.12, 0.12, 0.5), r=0.0, taper=(-0.8, -0.8))
    maps = []
    s = 0.45
    for j in range(3):
        ph = 2 * math.pi * j / 3
        R = core.rotvec_to_matrix([0, 0, ph]) @ core.rotvec_to_matrix([0, math.radians(55), 0])
        attach = np.array([0.12 * math.cos(ph), 0.12 * math.sin(ph), 0.3])
        M = np.eye(4)
        M[:3, :3] = s * R
        M[:3, 3] = attach
        maps.append(M.tolist())
    fractal = {"family": "repeat", "kind": "fractal", "generator": root, "maps": maps, "depth": 2, "scale": s}
    pipe = term("rcyl", (0.45, 0.0, 0.0), (0.08, 0.08, 0.4), r=0.01, bend=0.9, rot=(0.3, 0.2, 0.0))
    mirror = {"family": "repeat", "kind": "mirror_pair", "generator": pipe, "normal": [1, 0, 0], "offset": 0.15}
    return {"radial_studs": radial, "linear_teeth": linear, "lattice_studs": lattice, "fractal_spikes": fractal,
            "mirror_pipes": mirror}


FAMILIES = {"deformed": deformed_objects, "horn": horn_objects, "curves": curves_objects, "repeat": repeat_objects}


class _Adapter:
    """emit / sdf / term_diag / describe of a GT program whose family is not itself a solid term."""

    def __init__(self, emit, sdf, term_diag, describe):
        self.emit, self.sdf, self.term_diag, self.describe = emit, sdf, term_diag, describe


def family_module(name):
    import importlib
    if name == "curves":
        D = importlib.import_module("deformed")
        return _Adapter(lambda p, level, res=None: D.emit(p["solid"], level, res=res),
                        lambda P, p: D.sdf(P, p["solid"]), lambda p: D.term_diag(p["solid"]),
                        lambda p: "feature edges of " + D.describe(p["solid"]))
    if name == "repeat":
        R = importlib.import_module("repeat")
        return _Adapter(R.gt_emit, R.gt_sdf, R.gt_term_diag, R.gt_describe)
    return importlib.import_module(name)


def clean_mesh(mod, p):
    (V, F), _ = mod.emit(p, 0, res=3e-4 * mod.term_diag(p))
    return V, F


def vertex_normals(V, F):
    n = np.zeros_like(V)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)


def degrade(mod, p, deg, seed=0):
    V, F = clean_mesh(mod, p)
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    if deg == "n0":
        return V, F
    if deg == "n1":
        lev = 0
        while len(F) * 4 ** lev < 40000 and lev < 6:
            lev += 1
        V2, F2 = geom.subdivide(V, F, lev)
        V2, F2 = core.merge_vertices(V2, F2, 1e-9 * diag)
        rng = np.random.default_rng(seed + 17)
        return V2 + vertex_normals(V2, F2) * rng.normal(0, 0.0015 * diag, size=(len(V2), 1)), F2
    if deg == "n2":
        h = diag / 80
        lo, hi = V.min(0) - 3 * h, V.max(0) + 3 * h
        n = np.ceil((hi - lo) / h).astype(int) + 1
        axes = [lo[k] + h * np.arange(n[k]) for k in range(3)]
        G = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        f = mod.sdf(G, p).reshape(n)
        Vi, Fi = geom.surface_nets(f, staircase=0.3)
        return lo + Vi * h, Fi
    raise ValueError(deg)


def build(out, families):
    out = Path(out)
    rows = []
    for fam in families:
        mod = family_module(fam)
        objs = FAMILIES[fam]()
        d = out / fam
        d.mkdir(parents=True, exist_ok=True)
        for name, p in objs.items():
            (d / f"{name}.json").write_text(json.dumps({"family": fam, "name": name, "program": p,
                                                       "describe": mod.describe(p)}, indent=1))
            for i, deg in enumerate(DEGS):
                V, F = degrade(mod, p, deg, seed=i)
                core.save_obj(d / f"{name}_{deg}.obj", V, F)
                rows.append((fam, name, deg, len(F)))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--family", action="append", choices=sorted(FAMILIES))
    a = ap.parse_args(argv)
    for r in build(a.out, a.family or sorted(FAMILIES)):
        print(*r, sep="\t")
    return 0


if __name__ == "__main__":
    sys.exit(main())
