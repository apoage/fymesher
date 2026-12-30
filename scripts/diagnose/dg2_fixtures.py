#!/usr/bin/env python3
"""FYM-DG2: synthetic multi-part props with DELIBERATE inner parts, rebuilt from the FYM-R5v hand-back's descriptions
(its fixtures were not kept): the negatives of the double-shell-vs-inner-part evaluation (scripts/diagnose/dg2_eval.py).

    python3 scripts/diagnose/dg2_fixtures.py OUT_DIR

Writes OBJ files (one `o` per part; numpy only, deterministic):
  synth-cad-housing-screws   hollow housing (outer box + inward-facing cavity) with 4 enclosed screws
  synth-prop-head-eyeballs   head (ellipsoid) with 2 eyeballs fully inside, behind the lid surface
  synth-prop-stacked-crates  2 stacked crates + an enclosed inner metal box inside the lower one
  synth-bottle-liquid        bottle (revolved, closed) with the liquid (closed, filled to ~45 %) inside
  synth-lamp-bulb            glass globe + bulb + filament (3 closed parts, nested)
  synth-barrel-hoops         barrel (revolved, bulged) + 2 lids sunk into the ends + 3 hoops around the staves
"""

import sys
from pathlib import Path

import numpy as np


def revolve(profile, slices=64, loop=False):
    """Surface of revolution about z of a (r, z) polyline. Open profile: both ends must have r = 0 (poles).
    loop: the profile is a closed loop (a ring). Returns (V, F) with outward winding (fixed by the volume sign)."""
    prof = np.asarray(profile, float)
    ph = np.linspace(0, 2 * np.pi, slices, endpoint=False)
    rings, V = [], []
    for r, z in prof:
        if r == 0 and not loop:
            rings.append([len(V)])
            V.append((0.0, 0.0, z))
        else:
            idx = list(range(len(V), len(V) + slices))
            V.extend((r * np.cos(p), r * np.sin(p), z) for p in ph)
            rings.append(idx)
    F = []
    n = len(rings)
    pairs = [(i, (i + 1) % n) for i in range(n)] if loop else [(i, i + 1) for i in range(n - 1)]
    for a, b in pairs:
        ra, rb = rings[a], rings[b]
        for j in range(slices):
            j1 = (j + 1) % slices
            if len(ra) == 1:
                F.append((ra[0], rb[j1], rb[j]))
            elif len(rb) == 1:
                F.append((ra[j], ra[j1], rb[0]))
            else:
                F.append((ra[j], ra[j1], rb[j1]))
                F.append((ra[j], rb[j1], rb[j]))
    V, F = np.asarray(V), np.asarray(F)
    return orient(V, F, +1)


def volume(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def orient(V, F, sign):
    if np.sign(volume(V, F)) != sign:
        F = F[:, [0, 2, 1]]
    return V, F


def box(lo, hi, n=4):
    """Closed box, each side split into n x n quads, outward."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    V, F = [], []
    for ax in range(3):
        for side in (0, 1):
            u, v = [k for k in range(3) if k != ax]
            base = len(V)
            for i in range(n + 1):
                for j in range(n + 1):
                    p = np.empty(3)
                    p[ax] = hi[ax] if side else lo[ax]
                    p[u] = lo[u] + (hi[u] - lo[u]) * i / n
                    p[v] = lo[v] + (hi[v] - lo[v]) * j / n
                    V.append(p)
            for i in range(n):
                for j in range(n):
                    a = base + i * (n + 1) + j
                    F.append((a, a + n + 1, a + n + 2))
                    F.append((a, a + n + 2, a + 1))
    V, F = np.asarray(V), np.asarray(F)
    # per-face outward fix: each side's winding against its axis direction
    c = V[F].mean(axis=1)
    nrm = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    mid = (lo + hi) / 2
    bad = np.einsum("ij,ij->i", nrm, c - mid) < 0
    F[bad] = F[bad][:, [0, 2, 1]]
    return V, F


def ellipsoid(c, r, stacks=32, slices=64):
    prof = [(0.0, -1.0)] + [(np.sin(t), -np.cos(t)) for t in np.linspace(0, np.pi, stacks + 1)[1:-1]] + [(0.0, 1.0)]
    V, F = revolve(prof, slices)
    return V * np.asarray(r) + np.asarray(c), F


def cylinder(c, r, h, slices=32, n=8):
    z0, z1 = c[2], c[2] + h
    prof = [(0.0, z0)] + [(r, z0 + (z1 - z0) * i / n) for i in range(n + 1)] + [(0.0, z1)]
    V, F = revolve(prof, slices)
    return V + np.array([c[0], c[1], 0.0]), F


def move(part, d):
    V, F = part
    return V + np.asarray(d, float), F


def inward(part):
    V, F = part
    return orient(V, F, -1)


def write_obj(path, parts):
    lines, off = [], 0
    for name, (V, F) in parts:
        lines.append(f"o {name}")
        lines += [f"v {x:.9g} {y:.9g} {z:.9g}" for x, y, z in V]
        lines += [f"f {a + 1 + off} {b + 1 + off} {c + 1 + off}" for a, b, c in F]
        off += len(V)
    Path(path).write_text("\n".join(lines) + "\n")


def screw(x, y):
    """One closed part: shaft r 0.05 from z 0.2 to 0.7, head r 0.1 up to 0.78."""
    return [("screw", move(revolve([(0, 0.2), (0.05, 0.2), (0.05, 0.45), (0.05, 0.7), (0.1, 0.7), (0.1, 0.78), (0, 0.78)], 24), (x, y, 0)))]


def build(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    made = {}
    # housing: 2 x 1.4 x 1 box, wall 0.1 (inward cavity), 4 screws standing in the cavity
    parts = [("housing", box((0, 0, 0), (2, 1.4, 1), 8)), ("cavity", inward(box((0.1, 0.1, 0.1), (1.9, 1.3, 0.9), 8)))]
    for x, y in ((0.3, 0.3), (1.7, 0.3), (0.3, 1.1), (1.7, 1.1)):
        parts += screw(x, y)
    made["synth-cad-housing-screws"] = parts
    head = ellipsoid((0, 0, 0), (0.8, 0.9, 1.0), 48, 96)
    eyes = [ellipsoid((sx * 0.3, 0.62, 0.25), (0.16, 0.16, 0.16), 16, 32) for sx in (-1, 1)]
    made["synth-prop-head-eyeballs"] = [("head", head), ("eye_l", eyes[0]), ("eye_r", eyes[1])]
    made["synth-prop-stacked-crates"] = [("crate_low", box((0, 0, 0), (1, 1, 1), 10)), ("crate_top", box((0.1, 0.05, 1.0), (0.95, 0.9, 1.8), 10)),
                                         ("metal_box", box((0.3, 0.3, 0.25), (0.7, 0.7, 0.6), 4))]
    bottle = revolve([(0, 0)] + [(1.0, z) for z in np.linspace(0, 2.4, 13)] + [(0.8, 2.75), (0.4, 3.0), (0.35, 3.2), (0.35, 3.6), (0, 3.6)], 64)
    liquid = revolve([(0, 0.06)] + [(0.94, z) for z in np.linspace(0.06, 1.6, 9)] + [(0, 1.6)], 64)
    made["synth-bottle-liquid"] = [("bottle", bottle), ("liquid", liquid)]
    globe = ellipsoid((0, 0, 1.0), (1.0, 1.0, 1.0), 32, 64)
    bulb = revolve([(0, 0.35)] + [(0.12, 0.35), (0.12, 0.6)] + [(0.35 * np.sin(t), 0.95 - 0.35 * np.cos(t)) for t in np.linspace(0.35, np.pi, 14)[:-1]] + [(0, 1.3)], 48)
    filament = cylinder((0, 0, 0.75), 0.03, 0.35, 16, 4)
    made["synth-lamp-bulb"] = [("globe", globe), ("bulb", bulb), ("filament", filament)]
    R = lambda z: 0.8 + 0.15 * np.sin(np.pi * z / 2.0)  # noqa: E731  bulged staves, z in [0, 2]
    zs = np.linspace(0, 2, 25)
    barrel = revolve([(0, 0)] + [(R(z), z) for z in zs] + [(0, 2)], 64)
    lids = [revolve([(0, z0), (R(z0) - 0.01, z0), (R(z0) - 0.01, z0 + 0.05), (0, z0 + 0.05)], 64) for z0 in (0.04, 1.91)]
    hoops = []
    for zc in (0.2, 1.0, 1.8):
        r0 = R(zc)
        hoops.append(revolve([(r0 - 0.01, zc - 0.04), (r0 + 0.025, zc - 0.04), (r0 + 0.025, zc + 0.04), (r0 - 0.01, zc + 0.04)], 64, loop=True))
    made["synth-barrel-hoops"] = [("barrel", barrel), ("lid_a", lids[0]), ("lid_b", lids[1])] + [(f"hoop{i}", h) for i, h in enumerate(hoops)]
    for name, parts in made.items():
        write_obj(out / f"{name}.obj", parts)
        print(name, sum(len(F) for _, (V, F) in parts), "faces", len(parts), "parts")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    build(sys.argv[1])
