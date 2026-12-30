#!/usr/bin/env python3
"""FYM-R6: the FYM-R5v hostile inputs that FYM-DG2 did not rebuild, rebuilt from the R5v hand-back's descriptions
(R5v did not keep its fixtures). DG2's scripts/diagnose/dg2_fixtures.py already rebuilds h3a (synth-bottle-liquid),
h3b (synth-lamp-bulb) and p2b (synth-barrel-hoops).

    python3 scripts/router/r6_fixtures.py OUT_DIR

Writes OBJ files (one `o` per part; numpy only, deterministic):
  h1b_weld_collapse_1comp    one tiny closed icosahedron (20 faces, 1e-9 across); 1 component: the router makes no
                             extra weld call for it (R5v h1b)
  h1c_weld_collapse_2comp    2 tiny icosahedra (40 faces) 1 unit apart, each 1e-9 across: under `--weld 1e-5 x diag`
                             each collapses to 0 faces
  h2a_10k_uniform_crumbs     10,000 equal tiny tetrahedra on a 22 x 22 x 21 grid (40,000 faces; no main body)
  h2b_sphere_plus_9999_crumbs   1 main sphere + 9,999 tiny tetrahedra, 500 of them buried inside the sphere
  p3b_open_vessel_pedestal   an open bowl (one-sided wall, open mouth) on a stem and a foot (3 parts)
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "diagnose"))
from dg2_fixtures import cylinder, ellipsoid, orient, revolve, write_obj  # noqa: E402


def icosahedron(c, s):
    t = (1 + 5 ** 0.5) / 2
    V = np.array([(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
                  (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)], float)
    F = np.array([(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
                  (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11),
                  (6, 2, 10), (8, 6, 7), (9, 8, 1)])
    return orient(V * s + np.asarray(c, float), F, +1)


def tetra(c, s):
    V = np.array([(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)], float) * s + np.asarray(c, float)
    return orient(V, np.array([(0, 1, 2), (0, 3, 1), (0, 2, 3), (1, 3, 2)]), +1)


def build(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    made = {}
    made["h1b_weld_collapse_1comp"] = [("ico", icosahedron((0, 0, 0), 1e-9))]
    made["h1c_weld_collapse_2comp"] = [("ico_a", icosahedron((0, 0, 0), 1e-9)), ("ico_b", icosahedron((1, 0, 0), 1e-9))]
    g = [(i, j, k) for i in range(22) for j in range(22) for k in range(21)][:10_000]
    made["h2a_10k_uniform_crumbs"] = [(f"t{n}", tetra(np.array(p, float) * 0.1, 0.01)) for n, p in enumerate(g)]
    # sphere radius 1 at the origin; 500 crumbs inside (radius <= 0.8), 9,499 outside on a shell of radius 1.5-2.5
    rng = np.random.default_rng(6)
    inside = rng.normal(size=(500, 3))
    inside = inside / np.linalg.norm(inside, axis=1, keepdims=True) * rng.uniform(0.1, 0.8, size=(500, 1))
    outside = rng.normal(size=(9_499, 3))
    outside = outside / np.linalg.norm(outside, axis=1, keepdims=True) * rng.uniform(1.5, 2.5, size=(9_499, 1))
    made["h2b_sphere_plus_9999_crumbs"] = [("sphere", ellipsoid((0, 0, 0), (1, 1, 1), 32, 64))] + [
        (f"c{n}", tetra(p, 0.01)) for n, p in enumerate(np.vstack([inside, outside]))]
    # open bowl: one-sided wall from the pole (bottom, z 1.0) to the rim (r 1.0, z 1.8); no lid -> boundary loop
    prof = [(0.0, 1.0)] + [(np.sin(t), 1.8 - 0.8 * np.cos(t)) for t in np.linspace(0, np.pi / 2, 17)[1:]]
    V, F = revolve_open(prof, 64)
    made["p3b_open_vessel_pedestal"] = [("bowl", (V, F)), ("stem", cylinder((0, 0, 0.15), 0.08, 0.86, 24, 6)),
                                        ("foot", cylinder((0, 0, 0.0), 0.6, 0.15, 64, 2))]
    for name, parts in made.items():
        write_obj(out / f"{name}.obj", parts)
        print(name, sum(len(F) for _, (V, F) in parts), "faces", len(parts), "parts")


def revolve_open(profile, slices):
    """revolve() for a profile that starts at a pole and ends on an open rim (r > 0): the rim stays a boundary loop.
    Winding: normals point out of the bowl (away from the axis on the outside wall)."""
    prof = np.asarray(profile, float)
    ph = np.linspace(0, 2 * np.pi, slices, endpoint=False)
    V = [(0.0, 0.0, prof[0][1])]
    rings = [[0]]
    for r, z in prof[1:]:
        rings.append(list(range(len(V), len(V) + slices)))
        V.extend((r * np.cos(p), r * np.sin(p), z) for p in ph)
    F = []
    for a, b in zip(rings[:-1], rings[1:]):
        for j in range(slices):
            j1 = (j + 1) % slices
            if len(a) == 1:
                F.append((a[0], b[j1], b[j]))
            else:
                F.append((a[j], a[j1], b[j1]))
                F.append((a[j], b[j1], b[j]))
    V, F = np.asarray(V), np.asarray(F)
    # outward = normal of the bottom fan points down (-z)
    n0 = np.cross(V[F[0][1]] - V[F[0][0]], V[F[0][2]] - V[F[0][0]])
    if n0[2] > 0:
        F = F[:, [0, 2, 1]]
    return V, F


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    build(sys.argv[1])
