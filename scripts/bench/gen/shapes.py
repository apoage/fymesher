#!/usr/bin/env python3
"""Parametric shape families with ground truth for the synthetic benchmark (FYM-L3).

Every family is a function of a variant (a dict of parameters on a fixed lattice: distinct variants differ in program
structure or in clearly different proportions, never only in a noise seed). It returns the PROGRAM (terms, see
program.py), the CONSTRUCTION of the clean mesh, the RELATIONS that hold by construction, extra junction curves and
the declared overlap volumes. `finalize` poses the shape (seeded yaw 10-35 deg + tilt 0-8 deg + offset, like the S1
spike's `rotation()`), builds the clean ('artist') mesh by exact construction, filters the feature curves to those on
the final surface, computes the volume (analytic / quadrature / Monte Carlo) and checks every relation (< 1e-6).

usage:
  python3 scripts/bench/gen/shapes.py --list                       families, classes, variant counts
  python3 scripts/bench/gen/shapes.py box_03 --out box.glb [--truth box.truth.json]
Deterministic: a shape id fully determines its bytes. numpy + scipy only.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geom import (TAU, arc, circle_loop, dumps, edge_use_counts, face_areas, jsonable, line, merge, poly_loop,  # noqa: E402
                  rng_of, rotation_about, signed_volume, subdivide, write_mesh)
from design import classes_from_shares, features, is_thin, signature  # noqa: E402
from surface import surface_shares  # noqa: E402
from topology import face_parts_from_counts, interpenetrating_pairs, measure, topology_defects  # noqa: E402
from program import (circle_curve, construction_mesh, term_volume, program_sdf, relation_residual, residual_max,  # noqa: E402
                     shell_curves, shell_volume, term, term_center, term_sdf, term_world_bbox, transform_curve,
                     transform_relation, transform_term)

FORMAT = "fymesher-synthetic-truth/1"
CLASSES = ("planar_hard", "extrusion", "revolution", "assembly", "organic", "thin_shell", "double_shell", "mixed",
           "oov_control")
FAMILIES: dict = {}


def family(name, intent, variants, noise=()):
    """intent: the classes the family was written for (docs only: item labels come from the measured visible surface,
    design.classes_from_shares);
    noise: variant parameters that are noise / rounding / hidden-extras settings (excluded from the design key)."""
    def deco(fn):
        FAMILIES[name] = {"fn": fn, "intent": list(intent), "variants": list(variants), "noise": tuple(noise)}
        return fn
    return deco


def S(terms, cons=None, relations=(), curves=(), overlaps=(), exact=True, note="", seg=64, extras=(), **kw):
    if cons is None:
        cons = [{"shell": "term", "term": i} for i, t in enumerate(terms) if t["op"] == "add"]
    d = {"terms": terms, "cons": cons, "relations": list(relations), "curves": list(curves),
         "overlaps": list(overlaps), "exact": exact, "note": note, "seg": seg, "extras": list(extras)}
    d.update(kw)
    return d


def rect(a, b, cx=0.0, cy=0.0):
    return poly_loop([(cx - a, cy - b), (cx + a, cy - b), (cx + a, cy + b), (cx - a, cy + b)])


def ngon(n, R, phase=0.0):
    a = phase + TAU * np.arange(n) / n
    return poly_loop(np.stack([R * np.cos(a), R * np.sin(a)], 1))


def extr(loops, z0, z1, op="add", o=(0, 0, 0), w=(0, 0, 1), u=(1, 0, 0), taper=1.0, role="body"):
    return term("extrude", op=op, o=o, w=w, u=u, role=role, loops=loops, z0=float(z0), z1=float(z1),
                taper=float(taper), pivot=[0.0, 0.0])


def side(w):
    """Frame for a profile drawn in (x, z): profile x -> world x, profile y -> world z, extruded along -y."""
    return dict(w=(0, -1, 0), u=(1, 0, 0))


def sym_profile(half):
    """Closed profile of revolution from the upper-half outline [(r, z>=0)...] mirrored about z=0 (both ends on the
    axis). half: points from (0, ztop) outward/down to (r, 0)."""
    pts = [(0.0, -half[0][1])] + [(r, -z) for r, z in half[1:]][::-1][:-1]
    up = [(r, z) for r, z in half[::-1]]
    allp = pts + up
    out = []
    for i in range(len(allp)):
        a, b = allp[i], allp[(i + 1) % len(allp)]
        if a != b:
            out.append(line(a, b))
    return out


# ================================================================ planar_hard

@family("box", ["planar_hard"], [{"d": d} for d in
        [(1, 1, 1), (1.6, 1, 0.6), (2, 0.5, 0.5), (1.2, 1.2, 0.3), (0.4, 0.4, 1.6), (1.8, 1.0, 1.0), (1, 0.7, 0.4),
         (2.2, 1.2, 0.2)]])
def f_box(v):
    a, b, c = (x / 2 for x in v["d"])
    return S([term("box", half=[a, b, c])])


def _bracket(kind, a, b, t):
    if kind == "L":
        return [(0, 0), (a, 0), (a, t), (t, t), (t, b), (0, b)], None
    if kind == "T":
        return [(-t / 2, 0), (t / 2, 0), (t / 2, b - t), (a / 2, b - t), (a / 2, b), (-a / 2, b), (-a / 2, b - t),
                (-t / 2, b - t)], 0.0
    return [(-a / 2, 0), (a / 2, 0), (a / 2, b), (a / 2 - t, b), (a / 2 - t, t), (-a / 2 + t, t), (-a / 2 + t, b),
            (-a / 2, b)], 0.0


@family("bracket", ["planar_hard", "extrusion"], [{"kind": k, "a": a, "b": b, "t": t, "d": d}
        for k in "LTU" for (a, b, t, d) in [(1.0, 1.0, 0.15, 0.6), (1.4, 0.6, 0.2, 0.4), (0.8, 1.2, 0.1, 1.0),
                                             (1.2, 0.8, 0.3, 0.3)]])
def f_bracket(v):
    pts, mx = _bracket(v["kind"], v["a"], v["b"], v["t"])
    rel = []
    if mx is not None:
        rel.append({"type": "profile_mirror", "term": 0, "line": {"p": [mx, 0.0], "d": [0.0, 1.0]}})
    return S([extr([poly_loop(pts)], -v["d"] / 2, v["d"] / 2, **side(0))], relations=rel, thin=v["t"])


def _pocket(cx, cy, a, b, top, depth, rot=0.0):
    m = 0.5 * depth
    return term("box", op="sub", o=(cx, cy, top - depth + (depth + m) / 2), u=(np.cos(rot), np.sin(rot), 0),
                half=[a, b, (depth + m) / 2], role="pocket")


@family("plate_pockets", ["planar_hard", "assembly"], [{"pat": p, "A": A, "B": B, "T": T}
        for p, A, B, T in [("one", 1.2, 0.8, 0.2), ("two", 1.6, 0.8, 0.25), ("grid", 1.4, 1.4, 0.2),
                           ("row3", 2.0, 0.6, 0.3), ("one", 0.8, 0.8, 0.5), ("two", 1.0, 1.4, 0.15),
                           ("grid", 2.0, 1.2, 0.35), ("row3", 1.2, 0.5, 0.18)]])
def f_plate_pockets(v):
    A, B, T = v["A"] / 2, v["B"] / 2, v["T"]
    plate = term("box", half=[A, B, T / 2])
    top, dep = T / 2, 0.55 * T
    if v["pat"] == "one":
        C, pa, pb = [(0, 0)], 0.5 * A, 0.5 * B
    elif v["pat"] == "two":
        C, pa, pb = [(-A / 2, 0), (A / 2, 0)], 0.3 * A, 0.6 * B
    elif v["pat"] == "grid":
        C, pa, pb = [(x, y) for y in (-B / 2, B / 2) for x in (-A / 2, A / 2)], 0.3 * A, 0.3 * B
    else:
        C, pa, pb = [(-2 * A / 3, 0), (0, 0), (2 * A / 3, 0)], 0.22 * A, 0.6 * B
    pk = [_pocket(cx, cy, pa, pb, top, dep) for cx, cy in C]
    terms = [plate] + pk
    idx = list(range(1, len(terms)))
    rel = [{"type": "parallel", "terms": [0, i], "dirs": ["w", "w"]} for i in idx]
    if len(idx) > 1:
        rel.append({"type": "equal", "terms": idx, "param": "half.0"})
        rel.append({"type": "symmetric", "plane": {"p": [0, 0, 0], "n": [1, 0, 0]},
                    "pairs": [[idx[i], idx[-1 - i]] for i in range(len(idx) // 2)] if v["pat"] != "grid" else
                    [[1, 2], [3, 4]]})
    if v["pat"] == "row3":
        rel.append({"type": "pattern_linear", "terms": idx, "step": [2 * A / 3, 0, 0]})
    return S(terms, cons=[{"shell": "cut", "term": 0, "cuts": idx}], relations=rel)


@family("chamfer_block", ["planar_hard", "extrusion"], [{"a": a, "b": b, "c": c, "d": d, "corners": k}
        for a, b, c, d, k in [(1.0, 0.6, 0.1, 0.8, 4), (1.4, 0.8, 0.25, 0.5, 4), (0.8, 0.8, 0.15, 1.2, 4),
                              (1.2, 0.6, 0.2, 0.6, 2), (1.6, 1.0, 0.35, 0.4, 2), (0.9, 0.5, 0.08, 1.4, 4)]])
def f_chamfer(v):
    a, b, c = v["a"] / 2, v["b"] / 2, v["c"]
    if v["corners"] == 4:
        pts = [(-a + c, -b), (a - c, -b), (a, -b + c), (a, b - c), (a - c, b), (-a + c, b), (-a, b - c), (-a, -b + c)]
        rel = [{"type": "profile_mirror", "term": 0, "line": {"p": [0, 0], "d": [0, 1]}},
               {"type": "profile_mirror", "term": 0, "line": {"p": [0, 0], "d": [1, 0]}}]
    else:
        pts = [(-a, -b), (a, -b), (a, b - c), (a - c, b), (-a + c, b), (-a, b - c)]
        rel = [{"type": "profile_mirror", "term": 0, "line": {"p": [0, 0], "d": [0, 1]}}]
    return S([extr([poly_loop(pts)], -v["d"] / 2, v["d"] / 2, **side(0))], relations=rel)


@family("stepped_block", ["planar_hard", "extrusion"], [{"n": n, "w": w, "h": h, "d": d}
        for n, w, h, d in [(2, 1.2, 0.8, 0.6), (3, 1.5, 0.9, 0.5), (4, 1.6, 1.2, 0.8), (3, 0.9, 1.5, 0.4),
                           (2, 2.0, 0.5, 1.0)]])
def f_stepped(v):
    n, W, H = v["n"], v["w"], v["h"]
    pts = [(0, 0), (W, 0)]
    for k in range(n):
        x = W * (n - k - 1) / n
        pts += [(W * (n - k) / n, H * (k + 1) / n), (x, H * (k + 1) / n)] if x > 0 else [(W * (n - k) / n, H)]
    pts = [p for i, p in enumerate(pts) if i == 0 or p != pts[i - 1]]
    if pts[-1] != (0, H):
        pts.append((0, H))
    return S([extr([poly_loop(pts)], -v["d"] / 2, v["d"] / 2, **side(0))])


@family("wedge", ["planar_hard", "extrusion"], [{"pts": p, "d": d} for p, d in
        [([(0, 0), (1.4, 0), (0, 0.7)], 0.8), ([(0, 0), (1.6, 0), (1.6, 0.2), (0.4, 0.8), (0, 0.8)], 0.6),
         ([(0, 0), (1.0, 0), (1.0, 0.3), (0, 1.0)], 1.0), ([(0, 0), (2.0, 0), (1.5, 0.5), (0.5, 0.5)], 0.7)]])
def f_wedge(v):
    return S([extr([poly_loop(v["pts"])], -v["d"] / 2, v["d"] / 2, **side(0))])


@family("stacked_boxes", ["planar_hard", "assembly"], [{"lo": lo, "hi": hi, "off": off, "rot": rot, "sink": s}
        for lo, hi, off, rot, s in [((1.6, 1.2, 0.6), (0.8, 0.6, 0.6), (0.2, 0.1), 0.0, 0.0),
                                    ((1.2, 1.2, 0.3), (0.6, 0.6, 1.0), (0.0, 0.0), 0.0, 0.0),
                                    ((1.4, 1.0, 0.5), (0.7, 0.5, 0.5), (0.0, 0.0), 30.0, 0.0),
                                    ((1.6, 1.2, 0.6), (0.8, 0.6, 0.6), (0.3, 0.1), 0.0, 0.2)]])
def f_stacked(v):
    (A, B, C), (a, b, c) = [x / 2 for x in v["lo"]], [x / 2 for x in v["hi"]]
    s = v["sink"]
    lo = term("box", o=(0, 0, C), half=[A, B, C])
    r = np.radians(v["rot"])
    hi = term("box", o=(v["off"][0], v["off"][1], 2 * C + c - s), u=(np.cos(r), np.sin(r), 0), half=[a, b, c])
    rel = [{"type": "parallel", "terms": [0, 1], "dirs": ["w", "w"]}]
    ov = []
    if v["rot"] == 0:
        rel.append({"type": "parallel", "terms": [0, 1], "dirs": ["u", "u"]})
    if s > 0:
        ov.append({"terms": [0, 1], "volume": 8 * a * b * (s / 2), "how": "aligned box-box: interval product"})
    return S([lo, hi], relations=rel, overlaps=ov)


@family("blind_pocket_box", ["planar_hard", "assembly"], [{"d": d, "p": p, "c": c, "depth": dp}
        for d, p, c, dp in [((1.6, 1.2, 0.8), (0.3, 0.2), (0.15, 0.05), 0.5),  # = the S1b spike's blind_pocket
                            ((1.0, 1.0, 1.0), (0.3, 0.3), (0.05, 0.025), 0.7),
                            ((2.0, 0.8, 0.6), (0.7, 0.2), (0.1, 0.02), 0.3),
                            ((1.2, 1.2, 0.5), (0.45, 0.2), (0.06, 0.03), 0.25)]])
def f_blind_pocket(v):
    A, B, C = (x / 2 for x in v["d"])
    base = term("box", half=[A, B, C])
    pk = _pocket(v["c"][0], v["c"][1], v["p"][0], v["p"][1], C, v["depth"] * 2 * C)
    return S([base, pk], cons=[{"shell": "cut", "term": 0, "cuts": [1]}],
             relations=[{"type": "parallel", "terms": [0, 1], "dirs": ["u", "u"]}])


@family("occluded_cyl", ["assembly"], [{"r": r, "cz": cz, "L": L} for r, cz, L in
        [(0.35, -0.15, 1.2), (0.25, -0.1, 1.4), (0.3, 0.0, 0.8)]])
def f_occluded_cyl(v):
    """The S1b spike's occluded_cyl (variant 0): a horizontal cylinder sunk into a slab (its lower part hidden)."""
    cs, bs = (0.0, 0.0, -0.45), (0.85, 0.6, 0.2)  # slab z -0.65..-0.25
    r, cz, L = v["r"], v["cz"], v["L"]
    slab = term("box", o=cs, half=list(bs))
    cyl = term("cylinder", o=(0, 0, cz), w=(1, 0, 0), u=(0, 1, 0), r=r, z0=-L / 2, z1=L / 2)
    d = cz - (cs[2] + bs[2])  # axis height above the slab top
    seg = r * r * np.arccos(d / r) - d * np.sqrt(r * r - d * d)  # circular segment below the slab top
    return S([slab, cyl], overlaps=[{"terms": [0, 1], "volume": seg * L,
                                     "how": "cylinder segment below the slab top (chord at distance d)"}],
             relations=[{"type": "orthogonal", "terms": [0, 1], "dirs": ["w", "w"]},
                        {"type": "parallel", "terms": [0, 1], "dirs": ["u", "w"]}])


# ================================================================ extrusion

@family("prism", ["extrusion"], [{"n": n, "h": h} for n, h in
        [(3, 0.4), (3, 1.5), (5, 0.5), (5, 1.6), (6, 0.3), (6, 1.2), (7, 0.8), (8, 0.4), (10, 1.0), (12, 0.6)]])
def f_prism(v):
    return S([extr([ngon(v["n"], 0.6)], -v["h"] / 2, v["h"] / 2)],
             relations=[{"type": "profile_rotational", "term": 0, "center": [0, 0], "order": v["n"]}])


@family("star", ["extrusion"], [{"n": n, "ri": ri, "h": h} for n, ri, h in
        [(4, 0.45, 0.4), (4, 0.7, 0.8), (5, 0.45, 0.3), (5, 0.7, 1.0), (6, 0.45, 0.6), (6, 0.7, 0.25),
         (8, 0.45, 0.5), (8, 0.7, 1.2)]])
def f_star(v):
    n = v["n"]
    a = np.pi * np.arange(2 * n) / n
    R = np.where(np.arange(2 * n) % 2 == 0, 0.7, 0.7 * v["ri"])
    return S([extr([poly_loop(np.stack([R * np.cos(a), R * np.sin(a)], 1))], -v["h"] / 2, v["h"] / 2)],
             relations=[{"type": "profile_rotational", "term": 0, "center": [0, 0], "order": n}])


def gear_loop(n, Rr, Rt):
    """n teeth: root arcs, straight flanks, tip arcs (exact arcs: tests the arc handling)."""
    p = TAU / n
    segs = []
    for k in range(n):
        a = k * p
        r0, r1 = a, a + 0.45 * p  # root arc
        f0 = a + 0.55 * p  # tip start
        f1 = a + 0.85 * p  # tip end
        segs.append(arc((0, 0), Rr, r0, r1))
        segs.append(line((Rr * np.cos(r1), Rr * np.sin(r1)), (Rt * np.cos(f0), Rt * np.sin(f0))))
        segs.append(arc((0, 0), Rt, f0, f1))
        segs.append(line((Rt * np.cos(f1), Rt * np.sin(f1)), (Rr * np.cos(a + p), Rr * np.sin(a + p))))
    return segs


@family("gear", ["extrusion"], [{"n": n, "bore": b, "h": h} for n, b, h in
        [(8, False, 0.3), (8, True, 0.5), (12, False, 0.25), (12, True, 0.6), (16, False, 0.4), (16, True, 0.2),
         (24, False, 0.15), (24, True, 0.35)]])
def f_gear(v):
    n = v["n"]
    Rr, Rt = 0.7, 0.7 + 1.6 / n
    body = extr([gear_loop(n, Rr, Rt)], -v["h"] / 2, v["h"] / 2)
    rel = [{"type": "profile_rotational", "term": 0, "center": [0, 0], "order": n}]
    if v["bore"]:
        bore = term("cylinder", op="sub", r=0.2, z0=-v["h"], z1=v["h"], role="hole")
        rel.append({"type": "coaxial", "terms": [0, 1]})
        return S([body, bore], cons=[{"shell": "cut", "term": 0, "cuts": [1]}], relations=rel, seg=96)
    return S([body], relations=rel, seg=96)


def beam_profile(kind, H, W, t):
    h, w = H / 2, W / 2
    if kind == "I":
        return [poly_loop([(-w, -h), (w, -h), (w, -h + t), (t / 2, -h + t), (t / 2, h - t), (w, h - t), (w, h),
                           (-w, h), (-w, h - t), (-t / 2, h - t), (-t / 2, -h + t), (-w, -h + t)])]
    if kind == "C":
        return [poly_loop([(-w, -h), (w, -h), (w, -h + t), (-w + t, -h + t), (-w + t, h - t), (w, h - t), (w, h),
                           (-w, h)])]
    if kind == "Z":
        return [poly_loop([(-t / 2, -h), (w, -h), (w, -h + t), (t / 2, -h + t), (t / 2, h), (-w, h), (-w, h - t),
                           (-t / 2, h - t)])]
    if kind == "T":
        return [poly_loop([(-t / 2, -h), (t / 2, -h), (t / 2, h - t), (w, h - t), (w, h), (-w, h), (-w, h - t),
                           (-t / 2, h - t)])]
    if kind == "angle":
        return [poly_loop([(-w, -h), (w, -h), (w, -h + t), (-w + t, -h + t), (-w + t, h), (-w, h)])]
    if kind == "box":
        return [rect(w, h), poly_loop([(-w + t, -h + t), (-w + t, h - t), (w - t, h - t), (w - t, -h + t)])]
    if kind == "rtube":  # rounded rectangular tube: arcs at the outer corners
        r = 1.5 * t
        o = [line((-w + r, -h), (w - r, -h)), arc((w - r, -h + r), r, -np.pi / 2, 0), line((w, -h + r), (w, h - r)),
             arc((w - r, h - r), r, 0, np.pi / 2), line((w - r, h), (-w + r, h)),
             arc((-w + r, h - r), r, np.pi / 2, np.pi), line((-w, h - r), (-w, -h + r)),
             arc((-w + r, -h + r), r, np.pi, 1.5 * np.pi)]
        return [o, poly_loop([(-w + t, -h + t), (-w + t, h - t), (w - t, h - t), (w - t, -h + t)])]
    raise ValueError(kind)


@family("beam", ["extrusion"], [{"kind": k, "H": H, "W": W, "t": t, "L": L} for k, H, W, t, L in
        [("I", 0.6, 0.4, 0.06, 2.0), ("I", 0.4, 0.4, 0.08, 1.4), ("C", 0.5, 0.25, 0.06, 1.8),
         ("Z", 0.5, 0.25, 0.05, 1.6), ("T", 0.4, 0.5, 0.07, 1.5), ("angle", 0.4, 0.4, 0.06, 1.8),
         ("box", 0.4, 0.3, 0.04, 2.0), ("rtube", 0.5, 0.35, 0.05, 1.6)]])
def f_beam(v):
    loops = beam_profile(v["kind"], v["H"], v["W"], v["t"])
    rel = []
    if v["kind"] in ("I", "box", "rtube"):
        rel = [{"type": "profile_mirror", "term": 0, "line": {"p": [0, 0], "d": [0, 1]}},
               {"type": "profile_mirror", "term": 0, "line": {"p": [0, 0], "d": [1, 0]}}]
    elif v["kind"] in ("C",):
        rel = [{"type": "profile_mirror", "term": 0, "line": {"p": [0, 0], "d": [1, 0]}}]
    elif v["kind"] in ("T",):
        rel = [{"type": "profile_mirror", "term": 0, "line": {"p": [0, 0], "d": [0, 1]}}]
    elif v["kind"] == "Z":
        rel = [{"type": "profile_rotational", "term": 0, "center": [0, 0], "order": 2}]
    return S([extr(loops, -v["L"] / 2, v["L"] / 2, w=(1, 0, 0), u=(0, 1, 0))], relations=rel, thin=v["t"])


@family("drafted", ["extrusion"], [{"n": n, "taper": tp, "h": h} for n, tp, h in
        [(4, 0.9, 0.6), (4, 0.75, 0.9), (6, 0.9, 1.0), (6, 0.75, 0.5), (8, 0.9, 0.4), (8, 0.75, 1.2)]])
def f_drafted(v):
    return S([extr([ngon(v["n"], 0.6, np.pi / v["n"])], -v["h"] / 2, v["h"] / 2, taper=v["taper"])],
             relations=[{"type": "profile_rotational", "term": 0, "center": [0, 0], "order": v["n"]}],
             note=f"draft: top scaled x{v['taper']} (a taper is not an extrusion for a strict extrusion vocabulary)")


def arc_profile(kind):
    if kind == "slot":
        return [line((-0.5, -0.25), (0.5, -0.25)), arc((0.5, 0), 0.25, -np.pi / 2, np.pi / 2),
                line((0.5, 0.25), (-0.5, 0.25)), arc((-0.5, 0), 0.25, np.pi / 2, 1.5 * np.pi)]
    if kind == "D":
        return [arc((0, 0), 0.5, -np.pi / 2, np.pi / 2), line((0, 0.5), (0, -0.5))]
    if kind == "rrect":
        r, w, h = 0.15, 0.6, 0.4
        return [line((-w + r, -h), (w - r, -h)), arc((w - r, -h + r), r, -np.pi / 2, 0), line((w, -h + r), (w, h - r)),
                arc((w - r, h - r), r, 0, np.pi / 2), line((w - r, h), (-w + r, h)),
                arc((-w + r, h - r), r, np.pi / 2, np.pi), line((-w, h - r), (-w, -h + r)),
                arc((-w + r, -h + r), r, np.pi, 1.5 * np.pi)]
    if kind == "keyhole":
        a = np.arcsin(0.15 / 0.35)
        return [arc((0, 0.2), 0.35, -np.pi / 2 + a, 1.5 * np.pi - a), line((-0.15, 0.2 - 0.35 * np.cos(a)), (-0.15, -0.6)),
                line((-0.15, -0.6), (0.15, -0.6)), line((0.15, -0.6), (0.15, 0.2 - 0.35 * np.cos(a)))]
    if kind == "halfmoon":
        return [arc((0, 0), 0.6, 0, np.pi), line((-0.6, 0), (0.6, 0))]
    if kind == "lens":
        a = np.arccos(0.3 / 0.6)
        return [arc((0, -0.3), 0.6, np.pi / 2 - a, np.pi / 2 + a), arc((0, 0.3), 0.6, 1.5 * np.pi - a, 1.5 * np.pi + a)]
    raise ValueError(kind)


@family("arc_profile", ["extrusion"], [{"kind": k, "h": h} for k, h in
        [("slot", 0.3), ("D", 0.6), ("rrect", 0.25), ("keyhole", 0.4), ("halfmoon", 0.5), ("lens", 0.35)]])
def f_arc_profile(v):
    return S([extr([arc_profile(v["kind"])], -v["h"] / 2, v["h"] / 2)], seg=96)


# ================================================================ revolution

def rev(profile_pts=None, segs=None, **kw):
    return term("revolve", profile=segs if segs is not None else poly_loop(profile_pts), **kw)


@family("cylinder", ["revolution"], [{"r": r, "h": h} for r, h in
        [(0.5, 1.4), (0.6, 0.3), (0.25, 1.8), (0.7, 0.9), (0.4, 0.6)]])
def f_cylinder(v):
    return S([term("cylinder", r=v["r"], z0=-v["h"] / 2, z1=v["h"] / 2)])


@family("cone", ["revolution"], [{"r0": a, "r1": b, "h": h} for a, b, h in
        [(0.6, 0.0, 1.2), (0.6, 0.3, 0.8), (0.4, 0.35, 1.6), (0.7, 0.15, 0.5), (0.3, 0.6, 1.0)]])
def f_cone(v):
    return S([term("cone", r0=v["r0"], r1=v["r1"], z0=-v["h"] / 2, z1=v["h"] / 2)])


@family("capsule", ["revolution"], [{"r": r, "L": L} for r, L in [(0.3, 1.0), (0.5, 0.3), (0.15, 1.6), (0.4, 0.8)]])
def f_capsule(v):
    return S([term("capsule", r=v["r"], z0=-v["L"] / 2, z1=v["L"] / 2)])


@family("sphere", ["revolution"], [{"kind": "full"}, {"kind": "dome"}])
def f_sphere(v):
    if v["kind"] == "full":
        return S([term("sphere", r=0.7)])
    return S([rev(segs=[line((0, 0), (0.8, 0)), arc((0, 0), 0.8, 0, np.pi / 2), line((0, 0.8), (0, 0))])])


@family("torus", ["revolution"], [{"R": R, "r": r} for R, r in [(0.6, 0.3), (0.6, 0.2), (0.7, 0.14), (0.8, 0.1)]])
def f_torus(v):
    return S([term("torus", R=v["R"], r=v["r"])], seg=96)


def bottle_profile(Rb, H, Rn, Ln, sh, fil):
    """Base fillet `fil`, body to shoulder height H - Ln - sh, shoulder (arc), neck, lip."""
    zs = H - Ln - sh
    segs = [line((0, 0), (Rb - fil, 0)), arc((Rb - fil, fil), fil, -np.pi / 2, 0), line((Rb, fil), (Rb, zs))]
    # shoulder: quarter-ish ellipse approximated by an arc through (Rb, zs) tangent vertical, ending at the neck
    c = ((Rb * Rb - Rn * Rn - sh * sh) / (2 * (Rb - Rn)), zs)  # circle centre on z = zs through both points
    rr = Rb - c[0]
    a1 = np.arctan2(zs + sh - c[1], Rn - c[0])
    segs.append(arc(c, rr, 0.0, a1))
    lip = 0.15 * Ln
    segs += [line((Rn, zs + sh), (Rn, H - lip)), line((Rn, H - lip), (Rn * 1.15, H - lip)),
             line((Rn * 1.15, H - lip), (Rn * 1.15, H)), line((Rn * 1.15, H), (0, H)), line((0, H), (0, 0))]
    return segs


@family("bottle", ["revolution"], [{"Rb": a, "H": b, "Rn": c, "Ln": d, "sh": e, "fil": f} for a, b, c, d, e, f in
        [(0.35, 1.6, 0.12, 0.35, 0.3, 0.05), (0.45, 1.2, 0.15, 0.2, 0.25, 0.08), (0.25, 1.8, 0.08, 0.5, 0.2, 0.03),
         (0.5, 1.0, 0.2, 0.15, 0.2, 0.1), (0.3, 1.4, 0.1, 0.4, 0.4, 0.06), (0.4, 1.8, 0.12, 0.6, 0.35, 0.04)]])
def f_bottle(v):
    return S([rev(segs=bottle_profile(v["Rb"], v["H"], v["Rn"], v["Ln"], v["sh"], v["fil"]))], seg=96)


def barrel_profile(Re, Rm, H, hoops, e, hw):
    """Bulging side = one circle through (Re, 0), (Rm, H/2), (Re, H); hoops = raised bands of height hw, offset e."""
    c = (Rm - ((Rm - Re) ** 2 + (H / 2) ** 2) / (2 * (Rm - Re)), H / 2)
    R = Rm - c[0]

    def ang(z):
        return np.arcsin((z - c[1]) / R)

    def rad(z):
        return c[0] + np.sqrt(R * R - (z - c[1]) ** 2)
    zs = [H * (k + 1) / (hoops + 1) for k in range(hoops)]
    segs = [line((0, 0), (Re, 0))]
    z = 0.0
    for zc in zs:
        za, zb = zc - hw / 2, zc + hw / 2
        segs.append(arc(c, R, ang(z), ang(za)))
        segs += [line((rad(za), za), (rad(za) + e, za)), line((rad(za) + e, za), (rad(zb) + e, zb)),
                 line((rad(zb) + e, zb), (rad(zb), zb))]
        z = zb
    segs.append(arc(c, R, ang(z), ang(H)))
    segs += [line((Re, H), (0, H)), line((0, H), (0, 0))]
    return segs


@family("barrel", ["revolution"], [{"Re": a, "Rm": b, "H": c, "hoops": d} for a, b, c, d in
        [(0.4, 0.5, 1.2, 2), (0.4, 0.5, 1.2, 4), (0.5, 0.56, 0.8, 2), (0.3, 0.42, 1.4, 3), (0.45, 0.6, 1.5, 0),
         (0.35, 0.45, 1.0, 3)]])
def f_barrel(v):
    segs = barrel_profile(v["Re"], v["Rm"], v["H"], v["hoops"], 0.02, 0.06)
    rel = [{"type": "profile_mirror", "term": 0, "line": {"p": [0, v["H"] / 2], "d": [1, 0]}}] if v["hoops"] != 3 \
        else []
    return S([rev(segs=segs)], relations=rel, seg=96)


@family("wheel", ["revolution"], [{"R": a, "wt": b, "rr": c, "wd": d, "rh": e, "wh": f} for a, b, c, d, e, f in
        [(0.6, 0.25, 0.45, 0.06, 0.12, 0.3), (0.5, 0.4, 0.38, 0.1, 0.15, 0.4), (0.7, 0.15, 0.6, 0.04, 0.1, 0.2),
         (0.55, 0.3, 0.3, 0.3, 0.12, 0.3), (0.65, 0.2, 0.5, 0.08, 0.2, 0.35), (0.45, 0.5, 0.35, 0.12, 0.1, 0.5)]])
def f_wheel(v):
    R, wt, rr, wd, rh, wh = v["R"], v["wt"] / 2, v["rr"], v["wd"] / 2, v["rh"], v["wh"] / 2
    f = min(0.35 * wt, 0.3 * (R - rr))  # tyre shoulder fillet
    segs = [line((0, -wh), (rh, -wh)), line((rh, -wh), (rh, -wd)), line((rh, -wd), (rr, -wd)), line((rr, -wd), (rr, -wt)),
            line((rr, -wt), (R - f, -wt)), arc((R - f, -wt + f), f, -np.pi / 2, 0), line((R, -wt + f), (R, wt - f)),
            arc((R - f, wt - f), f, 0, np.pi / 2), line((R - f, wt), (rr, wt)), line((rr, wt), (rr, wd)),
            line((rr, wd), (rh, wd)), line((rh, wd), (rh, wh)), line((rh, wh), (0, wh)), line((0, wh), (0, -wh))]
    if wd >= wt or wd >= wh:
        segs = [s for s in segs if not (s["type"] == "line" and s["a"] == s["b"])]
    return S([rev(segs=segs, w=(1, 0, 0), u=(0, 1, 0))],
             relations=[{"type": "profile_mirror", "term": 0, "line": {"p": [0, 0], "d": [1, 0]}}], seg=96)


@family("lathe", ["revolution"], [{"kind": k} for k in ("vase", "goblet", "pawn", "spindle", "knob")])
def f_lathe(v):
    k = v["kind"]
    if k == "vase":
        a = np.arcsin(0.5 / 0.56)
        x = 0.05 + 0.56 * np.cos(a)
        segs = [line((0, 0), (x, 0)), arc((0.05, 0.5), 0.56, -a, a), line((x, 1.0), (0.18, 1.2)),
                line((0.18, 1.2), (0.22, 1.3)), line((0.22, 1.3), (0, 1.3)), line((0, 1.3), (0, 0))]
    elif k == "goblet":
        segs = [line((0, 0), (0.35, 0)), line((0.35, 0), (0.35, 0.04)), line((0.35, 0.04), (0.05, 0.12)),
                line((0.05, 0.12), (0.05, 0.6)), arc((0.05, 0.95), 0.35, -np.pi / 2, 0), line((0.4, 0.95), (0.4, 1.1)),
                line((0.4, 1.1), (0, 1.1)), line((0, 1.1), (0, 0))]
    elif k == "pawn":
        zc = 0.72 + np.sqrt(0.22 ** 2 - 0.1 ** 2)
        segs = [line((0, 0), (0.4, 0)), line((0.4, 0), (0.4, 0.12)), line((0.4, 0.12), (0.12, 0.3)),
                line((0.12, 0.3), (0.12, 0.6)), line((0.12, 0.6), (0.25, 0.64)), line((0.25, 0.64), (0.25, 0.68)),
                line((0.25, 0.68), (0.1, 0.72)), arc((0, zc), 0.22, np.arctan2(0.72 - zc, 0.1), np.pi / 2),
                line((0, zc + 0.22), (0, 0))]
    elif k == "spindle":
        segs = poly_loop([(0, 0), (0.12, 0), (0.3, 0.7), (0.12, 1.4), (0, 1.4)])
    else:
        x = np.sqrt(0.29 ** 2 - 0.25 ** 2)
        segs = [line((0, 0), (0.15, 0)), line((0.15, 0), (x, 0.3)), arc((0, 0.55), 0.29, np.arctan2(-0.25, x), np.pi / 2),
                line((0, 0.84), (0, 0))]
    return S([rev(segs=segs)], seg=96)


@family("spool", ["revolution"], [{"Rf": a, "Rc": b, "H": c, "tf": d, "groove": g} for a, b, c, d, g in
        [(0.6, 0.25, 0.8, 0.08, False), (0.5, 0.35, 1.2, 0.12, False), (0.6, 0.45, 0.4, 0.15, True),
         (0.7, 0.3, 0.3, 0.1, True)]])
def f_spool(v):
    Rf, Rc, H, tf = v["Rf"], v["Rc"], v["H"], v["tf"]
    if not v["groove"]:
        pts = [(0, 0), (Rf, 0), (Rf, tf), (Rc, tf), (Rc, H - tf), (Rf, H - tf), (Rf, H), (0, H)]
    else:  # pulley with a V groove
        pts = [(0, 0), (Rf, 0), (Rf, tf), (Rc, H / 2), (Rf, H - tf), (Rf, H), (0, H)]
    return S([rev(pts)], relations=[{"type": "profile_mirror", "term": 0, "line": {"p": [0, H / 2], "d": [1, 0]}}],
             seg=96)


# ================================================================ assembly

@family("box_bosses", ["assembly"], [{"n": n, "r": r, "sink": s, "bh": bh} for n, r, s, bh in
        [(1, 0.25, 0.0, 0.4), (1, 0.3, 0.2, 0.6), (2, 0.15, 0.0, 0.3), (2, 0.2, 0.15, 0.5), (3, 0.12, 0.0, 0.25),
         (3, 0.1, 0.1, 0.6), (4, 0.12, 0.0, 0.2), (4, 0.15, 0.2, 0.35)]])
def f_box_bosses(v):
    A, B, C = 0.8, 0.5, 0.25
    base = term("box", o=(0, 0, 0), half=[A, B, C])
    n, r, s = v["n"], v["r"], v["sink"]
    if n == 4:
        P = [(x, y) for y in (-B / 2, B / 2) for x in (-A / 2, A / 2)]
    else:
        P = [(-A * 0.6 + 1.2 * A * (k + 0.5) / n, 0.0) for k in range(n)]
    bosses = [term("cylinder", o=(x, y, C), r=r, z0=-s, z1=v["bh"], role="boss") for x, y in P]
    terms = [base] + bosses
    idx = list(range(1, n + 1))
    rel = [{"type": "parallel", "terms": [0, i], "dirs": ["w", "w"]} for i in idx]
    if n > 1:
        rel.append({"type": "equal", "terms": idx, "param": "r"})
        if n in (2, 3):
            rel.append({"type": "pattern_linear", "terms": idx, "step": [1.2 * A / n, 0, 0]})
        else:
            rel.append({"type": "symmetric", "plane": {"p": [0, 0, 0], "n": [1, 0, 0]}, "pairs": [[1, 2], [3, 4]]})
    ov = [{"terms": [0, i], "volume": np.pi * r * r * s, "how": "cylinder sunk into the box top, footprint inside"}
          for i in idx if s > 0]
    cur = [circle_curve((x, y, C), (0, 0, 1), r, junction=True) for x, y in P] if s > 0 else []
    return S(terms, relations=rel, overlaps=ov, curves=cur)


@family("plate_holes", ["assembly"], [{"pat": p, "n": n, "r": r} for p, n, r in
        [("row", 2, 0.12), ("row", 3, 0.08), ("row", 5, 0.06), ("grid", 4, 0.1), ("grid", 6, 0.07),
         ("circ", 4, 0.1), ("circ", 6, 0.08), ("circ", 8, 0.06)]])
def f_plate_holes(v):
    T = 0.12
    if v["pat"] == "circ":
        plate = extr([circle_loop((0, 0), 0.7)], -T / 2, T / 2)
        ang = TAU * np.arange(v["n"]) / v["n"]
        P = [(0.45 * np.cos(a), 0.45 * np.sin(a)) for a in ang]
    else:
        plate = term("box", half=[0.8, 0.5, T / 2])
        if v["pat"] == "row":
            P = [(-0.6 + 1.2 * k / (v["n"] - 1), 0.0) for k in range(v["n"])]
        else:
            cols = v["n"] // 2
            P = [(-0.5 + 1.0 * k / (cols - 1), y) for y in (-0.25, 0.25) for k in range(cols)]
    holes = [term("cylinder", op="sub", o=(x, y, 0), r=v["r"], z0=-T, z1=T, role="hole") for x, y in P]
    terms = [plate] + holes
    idx = list(range(1, len(terms)))
    rel = [{"type": "equal", "terms": idx, "param": "r"}]
    rel += [{"type": "parallel", "terms": [0, i], "dirs": ["w", "w"]} for i in idx]
    if v["pat"] == "row":
        rel.append({"type": "pattern_linear", "terms": idx, "step": [1.2 / (v["n"] - 1), 0, 0]})
    elif v["pat"] == "circ":
        rel.append({"type": "pattern_circular", "terms": idx, "axis": {"p": [0, 0, 0], "d": [0, 0, 1]},
                    "angle_deg": 360.0 / v["n"]})
    else:
        cols = v["n"] // 2
        rel.append({"type": "pattern_linear", "terms": idx[:cols], "step": [1.0 / (cols - 1), 0, 0]})
        rel.append({"type": "symmetric", "plane": {"p": [0, 0, 0], "n": [0, 1, 0]},
                    "pairs": [[idx[k], idx[k + cols]] for k in range(cols)]})
    return S(terms, cons=[{"shell": "cut", "term": 0, "cuts": idx}], relations=rel, seg=48, thin=T)


@family("crate", ["assembly", "planar_hard"], [{"n": n, "sides": s, "d": d} for n, s, d in
        [(1, 4, (1.0, 1.0, 1.0)), (2, 4, (1.0, 1.0, 1.0)), (3, 4, (1.2, 0.8, 0.9)), (2, 2, (1.4, 0.8, 0.8)),
         (3, 2, (1.0, 0.6, 1.2)), (1, 2, (1.6, 1.0, 0.6))]])
def f_crate(v):
    A, B, C = (x / 2 for x in v["d"])
    terms = [term("box", half=[A, B, C])]
    n, t = v["n"], 0.04
    sh = C / (n + 0.5) * 0.4  # slat half height
    zs = [-C + 2 * C * (k + 0.5) / n for k in range(n)]
    faces = [(1, 0), (-1, 0), (0, 1), (0, -1)][:v["sides"]]
    rel, groups = [], {}
    for fx, fy in faces:
        g = []
        for z in zs:
            if fx:
                tt = term("box", o=(fx * (A + t), 0, z), half=[t, B * 0.92, sh], role="slat")
            else:
                tt = term("box", o=(0, fy * (B + t), z), half=[A * 0.92, t, sh], role="slat")
            g.append(len(terms))
            terms.append(tt)
        groups[(fx, fy)] = g
    slats = [i for g in groups.values() for i in g]
    rel.append({"type": "equal", "terms": slats, "param": "half.2"})
    rel += [{"type": "parallel", "terms": [0, i], "dirs": ["u", "u"]} for i in slats]
    for g in groups.values():
        if len(g) > 1:
            rel.append({"type": "pattern_linear", "terms": g, "step": [0, 0, 2 * C / n]})
    rel.append({"type": "symmetric", "plane": {"p": [0, 0, 0], "n": [1, 0, 0]},
                "pairs": [[a, b] for a, b in zip(groups[(1, 0)], groups[(-1, 0)])]})
    return S(terms, relations=rel, thin=2 * t)


@family("pipe_junction", ["assembly"], [{"kind": k} for k in
        ("tee", "tee_flanged", "cross", "cross_flanged", "elbow", "tee_reducer")])
def f_pipe(v):
    k, r, L = v["kind"], 0.18, 0.8
    main = term("cylinder", o=(0, 0, 0), w=(1, 0, 0), u=(0, 1, 0), r=r, z0=-L, z1=L)
    rb = 0.12 if k == "tee_reducer" else r
    if k.startswith("cross"):
        br = term("cylinder", o=(0, 0, 0), r=rb, z0=-L, z1=L, role="branch")
    elif k == "elbow":  # rotated by half a tessellation step (FYM-L3r N5): its end-cap ring met the main cap's ring
        br = term("cylinder", o=(0, 0, 0), r=rb, z0=0.0, z1=L, role="branch", u=(np.cos(np.pi / 64), np.sin(np.pi / 64), 0))
    else:
        br = term("cylinder", o=(0, 0, 0), r=rb, z0=0.0, z1=L, role="branch")
    terms = [main, br]
    rel = [{"type": "orthogonal", "terms": [0, 1], "dirs": ["w", "w"]}]
    ov, method = [], None
    if k == "elbow":
        main = term("cylinder", o=(0, 0, 0), w=(1, 0, 0), u=(0, 1, 0), r=r, z0=0.0, z1=L)
        # the joint sphere is rotated by a quarter tessellation step (FYM-L3r N5): its meridian x = 0 met the main
        # pipe's end-cap ring vertex for vertex
        terms = [main, br, term("sphere", r=r, role="joint", u=(np.cos(np.pi / 128), np.sin(np.pi / 128), 0))]
        rel.append({"type": "equal", "terms": [0, 1], "param": "r"})
        method = "numeric"
    elif k == "tee_reducer":
        method = "numeric"
    else:
        rel.append({"type": "equal", "terms": [0, 1], "param": "r"})
        ov.append({"terms": [0, 1], "volume": (16 if k.startswith("cross") else 8) * r ** 3 / 3,
                   "how": "Steinmetz bicylinder (equal radii, perpendicular axes)" + ("" if k.startswith("cross")
                                                                                       else ", half")})
    if k.endswith("flanged"):
        rf, tf = r * 1.6, 0.06
        ends = [(0, L), (0, -L), (1, L)] + ([(1, -L)] if k.startswith("cross") else [])
        fl = []
        for pi, z in ends:
            p = terms[pi]
            zz0, zz1 = (z - tf, z) if z > 0 else (z, z + tf)
            fl.append(len(terms))
            terms.append(term("cylinder", o=p["o"], w=p["w"], u=p["u"], r=rf, z0=zz0, z1=zz1, role="flange"))
            ov.append({"terms": [pi, fl[-1]], "volume": np.pi * r * r * tf, "how": "coaxial cylinders"})
            rel.append({"type": "coaxial", "terms": [pi, fl[-1]]})
        rel.append({"type": "equal", "terms": fl, "param": "r"})
    return S(terms, relations=rel, overlaps=ov, volume_method=method, seg=64)


@family("cavity_block", ["assembly"], [{"kind": k} for k in ("sphere", "box", "cyl", "two_spheres")])
def f_cavity(v):
    base = term("box", half=[0.7, 0.55, 0.45])
    k = v["kind"]
    if k == "sphere":
        cav = [term("sphere", op="sub", o=(0.1, 0.05, 0), r=0.28, role="cavity")]
    elif k == "box":
        cav = [term("box", op="sub", o=(-0.1, 0, 0.05), half=[0.35, 0.25, 0.2], role="cavity")]
    elif k == "cyl":
        cav = [term("cylinder", op="sub", o=(0, 0, 0), w=(1, 0, 0), u=(0, 1, 0), r=0.2, z0=-0.45, z1=0.45,
                    role="cavity")]
    else:
        cav = [term("sphere", op="sub", o=(x, 0, 0), r=0.2, role="cavity") for x in (-0.3, 0.3)]
    terms = [base] + cav
    cons = [{"shell": "term", "term": 0}] + [{"shell": "cavity", "term": i} for i in range(1, len(terms))]
    rel = []
    if k == "two_spheres":
        rel = [{"type": "equal", "terms": [1, 2], "param": "r"},
               {"type": "symmetric", "plane": {"p": [0, 0, 0], "n": [1, 0, 0]}, "pairs": [[1, 2]]}]
    return S(terms, cons=cons, relations=rel, note="hidden cavity: an inward-facing closed shell inside the body")


@family("table", ["assembly"], [{"top": t, "leg": l, "round": rd} for t, l, rd in
        [((1.6, 0.9, 0.06), 0.06, False), ((1.0, 1.0, 0.08), 0.05, True), ((1.2, 0.6, 0.1), 0.1, False),
         ((0.8, 0.8, 0.05), 0.04, True)]])
def f_table(v):
    A, B, T = v["top"][0] / 2, v["top"][1] / 2, v["top"][2] / 2
    H, l = 0.9, v["leg"]
    terms = [term("box", o=(0, 0, H + T), half=[A, B, T])]
    # legs inset by 2 l; where two legs would touch (inset <= l: table_02) by 1.5 l (FYM-L3r N5: touching legs shared
    # edges after an exact-position weld)
    ix = 2 * l if A - 2 * l > 1.05 * l else 1.5 * l
    iy = 2 * l if B - 2 * l > 1.05 * l else 1.5 * l
    P = [(sx * (A - ix), sy * (B - iy)) for sy in (-1, 1) for sx in (-1, 1)]
    ov, cur = [], []
    # box legs reach SINK x the top thickness into the top (FYM-L3r N5): a leg whose top face lay on the top's bottom
    # face shared edges with it after an exact-position weld (non-manifold); the union is unchanged, the leg-top
    # outline is declared as a junction curve
    sink = 0.37 * 2 * T
    for x, y in P:
        if v["round"]:
            terms.append(term("cylinder", o=(x, y, 0), r=l, z0=0.0, z1=H, role="leg"))
        else:
            terms.append(term("box", o=(x, y, (H + sink) / 2), half=[l, l, (H + sink) / 2], role="leg"))
            ov.append({"terms": [0, len(terms) - 1], "volume": 4 * l * l * sink, "how": "box leg sunk into the top"})
            C = [(x - l, y - l, H), (x + l, y - l, H), (x + l, y + l, H), (x - l, y + l, H)]
            cur += [{"type": "line", "a": list(C[i]), "b": list(C[(i + 1) % 4]), "points": [list(C[i]), list(C[(i + 1) % 4])],
                     "sharp": True, "junction": True, "term": len(terms) - 1} for i in range(4)]
    rel = [{"type": "equal", "terms": [1, 2, 3, 4], "param": "r" if v["round"] else "half.2"},
           {"type": "symmetric", "plane": {"p": [0, 0, 0], "n": [1, 0, 0]}, "pairs": [[1, 2], [3, 4]]},
           {"type": "symmetric", "plane": {"p": [0, 0, 0], "n": [0, 1, 0]}, "pairs": [[1, 3], [2, 4]]}]
    rel += [{"type": "parallel", "terms": [0, i], "dirs": ["w", "w"]} for i in (1, 2, 3, 4)]
    return S(terms, relations=rel, thin=min(2 * T, 2 * l), overlaps=ov, curves=cur,
             clip_terms=[i for i in range(1, 5) if not v["round"]])


@family("flange", ["assembly", "revolution"], [{"n": n, "hub": h} for n, h in [(4, 0.3), (6, 0.25), (8, 0.35),
                                                                                (6, 0.0)]])
def f_flange(v):
    T = 0.12
    disc = extr([circle_loop((0, 0), 0.7)], 0.0, T)
    n = v["n"]
    ang = TAU * np.arange(n) / n
    holes = [term("cylinder", op="sub", o=(0.5 * np.cos(a), 0.5 * np.sin(a), 0), r=0.06, z0=-T, z1=2 * T, role="hole")
             for a in ang]
    bore = term("cylinder", op="sub", o=(0, 0, 0), r=0.15, z0=-T, z1=2 * T, role="bore")
    terms = [disc] + holes + [bore]
    idx = list(range(1, n + 1))
    rel = [{"type": "equal", "terms": idx, "param": "r"},
           {"type": "pattern_circular", "terms": idx, "axis": {"p": [0, 0, 0], "d": [0, 0, 1]},
            "angle_deg": 360.0 / n}, {"type": "coaxial", "terms": [0, n + 1]}]
    cons = [{"shell": "cut", "term": 0, "cuts": idx + [n + 1]}]
    if v["hub"] > 0:
        # rotated by half a tessellation step (FYM-L3r N5): its inner ring coincided with the disc's bore ring
        hub = extr([circle_loop((0, 0), 0.3), _rev_circle(0.15)], T, T + v["hub"], role="hub",
                   u=(np.cos(np.pi / 64), np.sin(np.pi / 64), 0.0))
        terms.append(hub)
        cons.append({"shell": "term", "term": len(terms) - 1})
        rel.append({"type": "coaxial", "terms": [0, len(terms) - 1]})
    return S(terms, cons=cons, relations=rel, seg=64, thin=T,
             note="the hub is an annular prism sitting on the disc (touching, no overlap)")


def _rev_circle(r):
    return [arc((0, 0), r, TAU, 0.0)]


@family("angle_bracket_holes", ["assembly", "planar_hard"], [{"n": n, "L": L} for n, L in
        [(1, 0.6), (2, 1.0), (3, 1.4), (2, 0.6)]])
def f_angle_bracket(v):
    t, L, W = 0.08, v["L"], 0.6
    # the base reaches 0.37 t under the wall (FYM-L3r N5): with the base's side face ON the wall's face the two shells
    # shared edges after an exact-position weld; the union is unchanged, the inner corner line is declared
    e = 0.37 * t
    base = term("box", o=(0, -e / 2, t / 2), half=[L / 2, W / 2 + e / 2, t / 2])
    wall = term("box", o=(0, -W / 2 - t / 2, W / 2), w=(0, 1, 0), u=(1, 0, 0), half=[L / 2, W / 2, t / 2])
    n = v["n"]
    xs = [-L / 2 + L * (k + 0.5) / n for k in range(n)]
    hb = [term("cylinder", op="sub", o=(x, 0.05, 0), r=0.06, z0=-t, z1=2 * t, role="hole") for x in xs]
    hw = [term("cylinder", op="sub", o=(x, -W / 2 - t, W / 2 + 0.05), w=(0, 1, 0), u=(1, 0, 0), r=0.06, z0=-t, z1=2 * t,
               role="hole") for x in xs]
    terms = [base, wall] + hb + hw
    ib = list(range(2, 2 + n))
    iw = list(range(2 + n, 2 + 2 * n))
    rel = [{"type": "orthogonal", "terms": [0, 1], "dirs": ["w", "w"]},
           {"type": "equal", "terms": ib + iw, "param": "r"}]
    if n > 1:
        rel += [{"type": "pattern_linear", "terms": ib, "step": [L / n, 0, 0]},
                {"type": "pattern_linear", "terms": iw, "step": [L / n, 0, 0]}]
    a, b = (-L / 2, -W / 2, t), (L / 2, -W / 2, t)
    cur = [{"type": "line", "a": list(a), "b": list(b), "points": [list(a), list(b)], "sharp": True, "junction": True,
            "term": 1}]
    return S(terms, cons=[{"shell": "cut", "term": 0, "cuts": ib}, {"shell": "cut", "term": 1, "cuts": iw}],
             relations=rel, seg=48, thin=t, curves=cur,
             overlaps=[{"terms": [0, 1], "volume": L * e * t, "how": "base reaches under the wall (aligned boxes)"}],
             clip_terms=[0],
             note="two plates meeting along an edge (the base reaches under the wall)")


# ================================================================ organic

def stone_term(rng, r0, stretch, freq, amp, n=6, **kw):
    K = rng.normal(size=(n, 3)) * freq
    ph = rng.uniform(0, TAU, n)
    am = rng.uniform(0.6, 1.4, n) * amp
    return term("stone", r0=r0, stretch=list(map(float, stretch)), K=K.tolist(), ph=ph.tolist(), amp=am.tolist(), **kw)


@family("stone", ["organic"], [{"st": s, "freq": f, "amp": a} for s in
        [(1, 0.8, 0.6), (1, 1, 0.9), (1, 0.6, 0.4), (1, 0.9, 0.5)] for f in (1.2, 2.4) for a in (0.04, 0.09)],
        noise=("freq", "amp"))
def f_stone(v, rng):
    return S([stone_term(rng, 0.7, v["st"], v["freq"], v["amp"])], exact=False, note="no structure: amorphous SDF")


@family("lumpy_sphere", ["organic"], [{"freq": f, "amp": a} for f, a in
        [(3.5, 0.03), (3.5, 0.06), (3.5, 0.1), (5.0, 0.03), (5.0, 0.06), (5.0, 0.1)]], noise=("freq", "amp"))
def f_lumpy(v, rng):
    return S([stone_term(rng, 0.6, (1, 1, 1), v["freq"], v["amp"], n=10)], exact=False,
             note="no structure: noise-displaced sphere")


@family("metaballs", ["organic"], [{"n": n, "arr": a, "k": k} for n, a, k in
        [(2, "line", 0.1), (2, "line", 0.25), (3, "line", 0.15), (3, "tri", 0.2), (4, "tri", 0.1), (4, "tet", 0.2),
         (5, "ring", 0.15), (5, "cluster", 0.25), (6, "ring", 0.1), (6, "cluster", 0.2), (3, "cluster", 0.3),
         (4, "line", 0.15)]], noise=("k",))
def f_metaballs(v, rng):
    n, a = v["n"], v["arr"]
    if a == "line":
        C = [(-0.5 + k / (n - 1), 0, 0) for k in range(n)]
    elif a == "tri":
        C = [(0.4 * np.cos(TAU * k / n), 0.4 * np.sin(TAU * k / n), 0.0) for k in range(n)]
    elif a == "ring":
        C = [(0.5 * np.cos(TAU * k / n), 0.5 * np.sin(TAU * k / n), 0.1 * (k % 2)) for k in range(n)]
    elif a == "tet":
        C = [(0.3, 0.3, 0.3), (-0.3, -0.3, 0.3), (-0.3, 0.3, -0.3), (0.3, -0.3, -0.3)]
    else:
        C = (rng.normal(size=(n, 3)) * 0.25).tolist()
    r = rng.uniform(0.22, 0.38, n)
    return S([term("metaballs", c=[list(map(float, c)) for c in C], r=r.tolist(), k=v["k"])], exact=False,
             note="smooth union of spheres: no term in the vocabulary", volume_method="numeric")


@family("bent_tube", ["organic"], [{"deg": d, "ratio": q} for d in (60, 120, 180, 270) for q in (0.12, 0.3)])
def f_tube(v):
    return S([term("tube", R=0.6, r=0.6 * v["ratio"], angle=float(np.radians(v["deg"])))],
             note="torus section with spherical ends (a curved sweep)")


# ================================================================ thin_shell

def bowl_profile(Ro, t, rim):
    """Spherical shell from the pole to the rim angle `rim` (radians above the equator; negative = shallow)."""
    Ri = Ro - t
    ao = rim
    zo = Ro * np.sin(ao)
    ri_rim = np.sqrt(max(Ri * Ri - zo * zo, 0.0))
    ai = np.arcsin(zo / Ri)
    c = (0.0, Ro)
    return [arc(c, Ro, -np.pi / 2, ao),
            line((Ro * np.cos(ao), Ro + zo), (ri_rim, Ro + zo)),
            arc(c, Ri, ai, -np.pi / 2), line((0, Ro - Ri), (0, 0))]


@family("bowl", ["thin_shell", "revolution"], [{"Ro": a, "t": b, "rim": c} for a, b, c in
        [(0.7, 0.03, 0.0), (0.7, 0.06, 0.0), (0.6, 0.03, -0.5), (0.6, 0.05, -0.3), (0.5, 0.02, 0.3),
         (0.8, 0.04, -0.7), (0.5, 0.05, 0.15), (0.7, 0.02, -0.15)]])
def f_bowl(v):
    return S([rev(segs=bowl_profile(v["Ro"], v["t"], v["rim"]))], seg=96, thin=v["t"])


@family("panel", ["thin_shell", "planar_hard"], [{"W": W, "H": H, "t": t} for W, H, t in
        [(1.6, 1.0, 0.02), (1.6, 1.0, 0.05), (1.0, 1.0, 0.015), (2.0, 0.5, 0.03), (1.2, 0.8, 0.08), (1.8, 1.2, 0.01)]])
def f_panel(v):
    return S([term("box", half=[v["W"] / 2, v["H"] / 2, v["t"] / 2])], thin=v["t"])


@family("curved_panel", ["thin_shell", "extrusion"], [{"R": R, "deg": d, "t": t, "D": D} for R, d, t, D in
        [(0.8, 90, 0.03, 1.0), (0.8, 160, 0.03, 0.6), (1.2, 60, 0.05, 1.2), (0.6, 200, 0.02, 0.8),
         (1.0, 120, 0.06, 0.5), (1.5, 45, 0.02, 1.4)]])
def f_curved_panel(v):
    R, t = v["R"], v["t"]
    a = np.radians(v["deg"])
    a0, a1 = np.pi / 2 - a / 2, np.pi / 2 + a / 2
    segs = [arc((0, 0), R, a0, a1), line((R * np.cos(a1), R * np.sin(a1)), ((R - t) * np.cos(a1), (R - t) * np.sin(a1))),
            arc((0, 0), R - t, a1, a0), line(((R - t) * np.cos(a0), (R - t) * np.sin(a0)), (R * np.cos(a0), R * np.sin(a0)))]
    return S([extr([segs], -v["D"] / 2, v["D"] / 2, **side(0))], seg=128, thin=t,
             relations=[{"type": "profile_mirror", "term": 0, "line": {"p": [0, 0], "d": [0, 1]}}])


@family("open_box", ["thin_shell", "planar_hard"], [{"d": d, "t": t} for d, t in
        [((1.0, 1.0, 1.0), 0.04), ((1.4, 0.8, 0.6), 0.03), ((1.0, 0.6, 1.2), 0.06), ((1.6, 1.2, 0.5), 0.02),
         ((0.8, 0.8, 0.8), 0.08), ((1.2, 1.2, 0.3), 0.04), ((2.0, 0.6, 0.6), 0.05), ((1.0, 0.5, 0.5), 0.025)]])
def f_open_box(v):
    A, B, C = (x / 2 for x in v["d"])
    t = v["t"]
    base = term("box", half=[A, B, C])
    pk = _pocket(0, 0, A - t, B - t, C, 2 * C - t)
    return S([base, pk], cons=[{"shell": "cut", "term": 0, "cuts": [1]}], thin=t,
             relations=[{"type": "parallel", "terms": [0, 1], "dirs": ["u", "u"]},
                        {"type": "coaxial", "terms": [0, 1]}])


@family("cup", ["thin_shell", "revolution"], [{"R": R, "H": H, "t": t, "foot": f} for R, H, t, f in
        [(0.4, 0.9, 0.03, False), (0.5, 0.6, 0.05, False), (0.3, 1.2, 0.02, True), (0.45, 0.5, 0.04, True),
         (0.35, 0.8, 0.06, False), (0.5, 1.0, 0.025, True)]])
def f_cup(v):
    R, H, t = v["R"], v["H"], v["t"]
    if v["foot"]:
        pts = [(0, 0), (R * 0.8, 0), (R * 0.8, t), (R, 2 * t), (R, H), (R - t, H), (R - t, 3 * t), (0, 3 * t)]
    else:
        pts = [(0, 0), (R, 0), (R, H), (R - t, H), (R - t, t), (0, t)]
    return S([rev(pts)], seg=96, thin=t)


@family("tray", ["thin_shell", "planar_hard"], [{"d": d, "t": t} for d, t in
        [((1.6, 1.0, 0.12), 0.02), ((1.2, 1.2, 0.08), 0.015), ((2.0, 0.8, 0.15), 0.03), ((1.0, 0.7, 0.1), 0.01)]])
def f_tray(v):
    return f_open_box(v)


@family("pipe", ["thin_shell", "revolution"], [{"R": R, "t": t, "L": L} for R, t, L in
        [(0.3, 0.02, 1.6), (0.5, 0.03, 1.0), (0.2, 0.01, 2.0), (0.4, 0.05, 0.6)]])
def f_pipe_thin(v):
    R, t, L = v["R"], v["t"], v["L"]
    return S([rev([(R - t, -L / 2), (R, -L / 2), (R, L / 2), (R - t, L / 2)])], seg=96, thin=t)


# ================================================================ thin_shell, new topologies (FYM-L3s, review S2)

def shell_profile(pts, t):
    """Closed profile of a wall of thickness t along an open polyline (r, z) / (x, z): the polyline plus its offset
    by t along the left normal (mitred joints, square ends). Bottom-to-top revolve profiles offset toward the axis."""
    P = np.asarray(pts, float)
    D = np.diff(P, axis=0)
    D = D / np.linalg.norm(D, axis=1)[:, None]
    N = np.stack([-D[:, 1], D[:, 0]], 1)
    off = []
    for i in range(len(P)):
        if i == 0:
            q = P[0] + t * N[0]
        elif i == len(P) - 1:
            q = P[-1] + t * N[-1]
        else:
            m = N[i - 1] + N[i]
            m = m / np.linalg.norm(m)
            q = P[i] + t * m / float(np.dot(m, N[i]))
        off.append(q)
    off = np.asarray(off)
    off[np.abs(P[:, 0]) < 1e-12, 0] = 0.0  # a point on the axis stays on it
    return [tuple(map(float, p)) for p in P] + [tuple(map(float, q)) for q in off[::-1]]


@family("funnel", ["thin_shell", "revolution"], [{"Rt": a, "H": b, "rs": c, "hs": d, "t": e} for a, b, c, d, e in
        [(0.5, 0.8, 0.08, 0.35, 0.02), (0.65, 0.6, 0.1, 0.22, 0.025), (0.4, 1.0, 0.06, 0.55, 0.015),
         (0.75, 0.5, 0.14, 0.15, 0.03), (0.45, 0.75, 0.12, 0.45, 0.02)]])
def f_funnel(v):
    pts = [(v["rs"], 0.0), (v["rs"], v["hs"]), (v["Rt"], v["H"])]
    return S([rev(shell_profile(pts, v["t"]))], seg=96, thin=v["t"], note="open funnel: cone + spout, both ends open")


@family("lampshade", ["thin_shell", "revolution"], [{"R0": a, "R1": b, "H": c, "t": d} for a, b, c, d in
        [(0.6, 0.35, 0.7, 0.02), (0.75, 0.3, 0.45, 0.025), (0.4, 0.25, 0.95, 0.015), (0.8, 0.55, 0.35, 0.03),
         (0.55, 0.15, 0.6, 0.02)]])
def f_lampshade(v):
    return S([rev(shell_profile([(v["R0"], 0.0), (v["R1"], v["H"])], v["t"]))], seg=96, thin=v["t"],
             note="open frustum shell (no top, no bottom)")


@family("saucer", ["thin_shell", "revolution"], [{"Rb": a, "Rr": b, "hr": c, "t": d} for a, b, c, d in
        [(0.4, 0.7, 0.12, 0.02), (0.3, 0.6, 0.22, 0.025), (0.55, 0.8, 0.07, 0.015), (0.2, 0.5, 0.3, 0.02),
         (0.45, 0.62, 0.16, 0.03)]])
def f_saucer(v):
    pts = [(0.0, 0.0), (v["Rb"], 0.0), (v["Rr"], v["hr"])]
    return S([rev(shell_profile(pts, v["t"]))], seg=96, thin=v["t"], note="flat plate with a raised conical rim")


@family("vase", ["thin_shell", "revolution"], [{"Rb": a, "Rm": b, "Rn": c, "Rl": d, "H": e, "t": f}
                                                 for a, b, c, d, e, f in
        [(0.25, 0.4, 0.15, 0.22, 1.2, 0.02), (0.3, 0.45, 0.25, 0.3, 0.8, 0.025), (0.2, 0.3, 0.08, 0.15, 1.5, 0.015),
         (0.35, 0.5, 0.3, 0.42, 0.7, 0.03), (0.15, 0.35, 0.12, 0.12, 1.0, 0.02)]])
def f_vase(v):
    H = v["H"]
    pts = [(0.0, 0.0), (v["Rb"], 0.0), (v["Rm"], 0.4 * H), (v["Rn"], 0.85 * H), (v["Rl"], H)]
    return S([rev(shell_profile(pts, v["t"]))], seg=96, thin=v["t"], note="closed bottom, bulge, neck, open lip")


@family("washer", ["thin_shell", "extrusion"], [{"R": a, "r": b, "t": c} for a, b, c in
        [(0.6, 0.3, 0.03), (0.5, 0.4, 0.02), (0.7, 0.15, 0.04), (0.4, 0.28, 0.015), (0.65, 0.5, 0.025)]])
def f_washer(v):
    return S([extr([circle_loop((0, 0), v["R"]), _rev_circle(v["r"])], -v["t"] / 2, v["t"] / 2)], seg=128,
             thin=v["t"], note="flat ring (extruded annulus)")


@family("perforated_panel", ["thin_shell", "planar_hard"], [{"W": a, "H": b, "t": c, "nx": d, "ny": e, "r": f}
                                                             for a, b, c, d, e, f in
        [(1.6, 1.0, 0.03, 4, 2, 0.08), (1.2, 1.2, 0.025, 3, 3, 0.12), (2.0, 0.6, 0.04, 6, 1, 0.1),
         (1.4, 0.9, 0.02, 5, 3, 0.05), (1.0, 1.0, 0.03, 2, 2, 0.2)]])
def f_perforated_panel(v):
    W, H, t = v["W"], v["H"], v["t"]
    plate = term("box", half=[W / 2, H / 2, t / 2])
    xs = [W * (i + 0.5) / v["nx"] - W / 2 for i in range(v["nx"])]
    ys = [H * (j + 0.5) / v["ny"] - H / 2 for j in range(v["ny"])]
    holes = [term("cylinder", op="sub", o=(x, y, 0), r=v["r"], z0=-t, z1=t, role="hole") for y in ys for x in xs]
    idx = list(range(1, len(holes) + 1))
    return S([plate] + holes, cons=[{"shell": "cut", "term": 0, "cuts": idx}], seg=48, thin=t,
             relations=[{"type": "equal", "terms": idx, "param": "r"}])


@family("corrugated", ["thin_shell", "extrusion"], [{"n": a, "p": b, "a": c, "t": d, "D": e} for a, b, c, d, e in
        [(4, 0.4, 0.12, 0.02, 1.0), (6, 0.25, 0.08, 0.015, 1.4), (3, 0.5, 0.2, 0.025, 0.8), (5, 0.35, 0.05, 0.02, 1.2),
         (8, 0.2, 0.1, 0.015, 0.6)]])
def f_corrugated(v):
    p, a = v["p"], v["a"]
    pts = []
    for k in range(v["n"]):  # trapezoidal wave: flat bottom, rising flank, flat top, falling flank
        x = k * p
        pts += [(x, 0.0), (x + 0.2 * p, 0.0), (x + 0.4 * p, a), (x + 0.6 * p, a), (x + 0.8 * p, a * 0.0)]
    pts.append((v["n"] * p, 0.0))
    clean = [pts[0]]
    for q in pts[1:]:
        if np.hypot(q[0] - clean[-1][0], q[1] - clean[-1][1]) > 1e-12:
            clean.append(q)
    w0 = v["n"] * p / 2
    prof = [(x - w0, z) for x, z in shell_profile(clean, v["t"])]
    return S([extr([poly_loop(prof)], -v["D"] / 2, v["D"] / 2, **side(0))], thin=v["t"],
             note="corrugated (trapezoidal) sheet")


@family("folded_sheet", ["thin_shell", "extrusion"], [{"kind": a, "L": b, "t": c, "D": d} for a, b, c, d in
        [("V", 0.6, 0.02, 1.2), ("hat", 0.4, 0.025, 1.0), ("Z", 0.5, 0.02, 0.8), ("W", 0.35, 0.015, 1.4),
         ("step", 0.45, 0.03, 1.0)]])
def f_folded(v):
    L = v["L"]
    c, s = np.cos(np.radians(35)), np.sin(np.radians(35))
    pts = {"V": [(-L * c, L * s), (0, 0), (L * c, L * s)],
           "hat": [(-1.5 * L, 0), (-0.5 * L, 0), (-0.35 * L, 0.6 * L), (0.35 * L, 0.6 * L), (0.5 * L, 0), (1.5 * L, 0)],
           "Z": [(-L, 0.8 * L), (-0.2 * L, 0.8 * L), (0.2 * L, 0), (L, 0)],
           "W": [(-2 * L * c, L * s), (-L * c, 0), (0, L * s), (L * c, 0), (2 * L * c, L * s)],
           "step": [(-L, 0), (0, 0), (0.15 * L, 0.5 * L), (L, 0.5 * L), (1.15 * L, L), (2 * L, L)]}[v["kind"]]
    return S([extr([poly_loop(shell_profile(pts, v["t"]))], -v["D"] / 2, v["D"] / 2, **side(0))], thin=v["t"],
             note="bent sheet (" + v["kind"] + " fold)")


@family("traffic_cone", ["thin_shell", "assembly"], [{"R0": a, "R1": b, "H": c, "t": d, "B": e} for a, b, c, d, e in
        [(0.3, 0.05, 0.9, 0.02, 0.75), (0.35, 0.08, 0.7, 0.025, 0.9), (0.25, 0.04, 1.2, 0.015, 0.6),
         (0.4, 0.12, 0.6, 0.03, 1.0), (0.28, 0.06, 1.0, 0.02, 0.65)]])
def f_traffic_cone(v):
    t = v["t"]
    cone = rev(shell_profile([(v["R0"], 0.5 * t), (v["R1"], v["H"])], t))
    base = term("box", o=(0, 0, 0.0), half=[v["B"] / 2, v["B"] / 2, t], role="base")
    return S([base, cone], seg=96, thin=t, relations=[{"type": "parallel", "terms": [0, 1], "dirs": ["w", "w"]}],
             volume_method="numeric",
             note="open cone shell standing on a thin square plate (interpenetrating shells)")


@family("drawer", ["thin_shell", "assembly"], [{"d": a, "t": b, "f": c} for a, b, c in
        [((0.8, 1.0, 0.3), 0.02, 0.06), ((1.2, 0.8, 0.25), 0.025, 0.08), ((0.6, 0.6, 0.4), 0.02, 0.05),
         ((1.0, 1.4, 0.2), 0.015, 0.1), ((0.9, 0.7, 0.35), 0.03, 0.07)]])
def f_drawer(v):
    A, B, C = (x / 2 for x in v["d"])
    t, f = v["t"], v["f"]
    base = term("box", half=[A, B, C])
    pk = _pocket(0, 0, A - t, B - t, C, 2 * C - t)
    front = term("box", o=(0, -B - 0.25 * t, 0.15 * C), half=[A + f, 0.75 * t, C + f], role="front")
    return S([base, pk, front], cons=[{"shell": "cut", "term": 0, "cuts": [1]}, {"shell": "term", "term": 2}], thin=t,
             relations=[{"type": "parallel", "terms": [0, 2], "dirs": ["u", "u"]}], volume_method="numeric",
             note="open box with a larger front panel (interpenetrating shells)")


# ================================================================ mixed (hard-surface + organic)

@family("stone_plinth", ["mixed"], [{"b": b, "st": s} for b, s in
        [((1.0, 1.0, 0.3), (1, 0.8, 0.6)), ((1.4, 0.8, 0.2), (1, 0.6, 0.5)), ((0.8, 0.8, 0.6), (1, 1, 0.8)),
         ((1.2, 1.2, 0.15), (1, 0.9, 0.4)), ((0.7, 0.7, 0.9), (1, 0.7, 0.7))]])
def f_stone_plinth(v, rng):
    A, B, C = (x / 2 for x in v["b"])
    st = stone_term(rng, 0.42, v["st"], 1.6, 0.06, o=(0, 0, 2 * C + 0.42 * v["st"][2] * 0.85))
    return S([term("box", o=(0, 0, C), half=[A, B, C]), st], exact=False, volume_method="numeric",
             note="box (in vocabulary) + stone (not): the stone sits sunk 15 % into the plinth")


@family("mace", ["mixed"], [{"L": L, "hr": h, "rr": r} for L, h, r in
        [(1.2, 0.3, 0.05), (1.6, 0.25, 0.04), (0.9, 0.35, 0.07), (1.4, 0.2, 0.06), (1.0, 0.4, 0.05)]])
def f_mace(v, rng):
    L, hr, rr = v["L"], v["hr"], v["rr"]
    handle = term("cylinder", r=rr, z0=0.0, z1=L)
    head = stone_term(rng, hr, (1, 1, 1.1), 3.0, 0.08, o=(0, 0, L + 0.6 * hr))
    pommel = term("sphere", o=(0, 0, 0), r=1.6 * rr, role="pommel")
    return S([handle, head, pommel], exact=False, volume_method="numeric",
             relations=[{"type": "coaxial", "terms": [0, 2]}])


@family("mushroom", ["mixed"], [{"sr": a, "sh": b, "cap": c} for a, b, c in
        [(0.1, 0.5, 0.35), (0.15, 0.35, 0.5), (0.07, 0.7, 0.25), (0.12, 0.4, 0.45), (0.2, 0.3, 0.6)]])
def f_mushroom(v, rng):
    sr, sh, cr = v["sr"], v["sh"], v["cap"]
    base = term("box", o=(0, 0, 0.05), half=[0.5, 0.5, 0.05])
    stem = term("cylinder", o=(0, 0, 0.1), r=sr, z0=0.0, z1=sh)
    cap = term("metaballs", o=(0, 0, 0.1 + sh), c=[[0, 0, 0], [0.4 * cr, 0, -0.1 * cr], [-0.4 * cr, 0.1 * cr, -0.1 * cr]],
               r=[cr * 0.8, cr * 0.55, cr * 0.55], k=0.15)
    return S([base, stem, cap], exact=False, volume_method="numeric",
             relations=[{"type": "parallel", "terms": [0, 1], "dirs": ["w", "w"]}])


@family("blob_box", ["mixed"], [{"d": d, "n": n} for d, n in
        [((1.0, 1.0, 0.6), 2), ((1.4, 0.8, 0.8), 3), ((0.8, 0.8, 0.8), 4), ((1.6, 1.0, 0.4), 3), ((1.2, 0.6, 1.0), 2)]])
def f_blob_box(v, rng):
    A, B, C = (x / 2 for x in v["d"])
    n = v["n"]
    c = [[float(rng.uniform(-0.6 * A, 0.6 * A)), float(rng.uniform(-0.6 * B, 0.6 * B)), 0.0] for _ in range(n)]
    blob = term("metaballs", o=(0, 0, 2 * C), c=c, r=rng.uniform(0.15, 0.3, n).tolist(), k=0.2)
    return S([term("box", o=(0, 0, C), half=[A, B, C]), blob], exact=False, volume_method="numeric")


@family("banded_rock", ["mixed"], [{"st": s, "z": z} for s, z in
        [((1, 0.9, 1.1), 0.0), ((1, 0.8, 0.7), 0.1), ((1, 1, 1.3), -0.15), ((1, 0.7, 0.9), 0.05),
         ((1, 0.9, 0.8), -0.05)]])
def f_banded_rock(v, rng):
    st = stone_term(rng, 0.55, v["st"], 1.4, 0.05)
    band = term("torus", o=(0, 0, v["z"]), R=0.55 * 0.95, r=0.05, role="band")
    return S([st, band], exact=False, volume_method="numeric", seg=96)


@family("stump", ["mixed"], [{"h": h, "r": r} for h, r in [(0.8, 0.3), (0.5, 0.4), (1.2, 0.25), (0.6, 0.5),
                                                              (1.0, 0.35)]])
def f_stump(v, rng):
    plate = term("box", o=(0, 0, 0.04), half=[0.7, 0.7, 0.04])
    st = stone_term(rng, 1.0, (v["r"], v["r"], v["h"] / 2), 2.5, 0.05, o=(0, 0, v["h"] / 2 + 0.04))
    return S([plate, st], exact=False, volume_method="numeric")


@family("sack_crate", ["mixed"], [{"d": d, "s": s} for d, s in
        [((1.0, 0.8, 0.6), 0.35), ((1.4, 1.0, 0.5), 0.45), ((0.8, 0.8, 0.8), 0.3), ((1.2, 0.6, 0.4), 0.28),
         ((1.0, 1.0, 1.0), 0.4)]])
def f_sack_crate(v, rng):
    A, B, C = (x / 2 for x in v["d"])
    s = v["s"]
    sack = stone_term(rng, s, (1, 0.8, 0.6), 1.8, 0.07, o=(0.1 * A, 0, 2 * C + 0.6 * s * 0.8))
    return S([term("box", o=(0, 0, C), half=[A, B, C]), sack], exact=False, volume_method="numeric")


@family("pillar_rubble", ["mixed"], [{"n": n, "h": h} for n, h in [(3, 1.2), (4, 0.8), (5, 1.6), (3, 0.6), (4, 1.4)]])
def f_pillar(v, rng):
    base = term("box", o=(0, 0, 0.08), half=[0.6, 0.6, 0.08])
    col = term("cylinder", o=(0, 0, 0.16), r=0.22, z0=0.0, z1=v["h"])
    terms = [base, col]
    for k in range(v["n"]):
        a = TAU * k / v["n"] + 0.3
        terms.append(stone_term(rng, 0.11, (1, 0.8, 0.6), 2.0, 0.08, o=(0.42 * np.cos(a), 0.42 * np.sin(a), 0.2)))
    return S(terms, exact=False, volume_method="numeric",
             relations=[{"type": "parallel", "terms": [0, 1], "dirs": ["w", "w"]}])



# ================================================================ organic, structurally distinct families (FYM-L3r)
# single free-form terms (out of the structure vocabulary): ellipsoid blends, round-cone sweeps (branching, tapered,
# coiled tubes, bones), noise-displaced tori, flat-sided pebbles. Distinct = different structure (number and layout
# of the blended primitives) or clearly different proportions; noise settings are never a design of their own.

def _rot_to(d, up=(0.0, 0.0, 1.0)):
    """3x3 rows = an orthonormal frame whose first axis is d."""
    d = np.asarray(d, float)
    d = d / np.linalg.norm(d)
    a = np.asarray(up, float)
    if abs(np.dot(a, d)) > 0.9:
        a = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    b = np.cross(d, a)
    b /= np.linalg.norm(b)
    return [d.tolist(), b.tolist(), np.cross(d, b).tolist()]


def blobs_term(parts, k, **kw):
    """parts: [(centre, first-axis direction, (r0, r1, r2))]."""
    return term("blobs", c=[list(map(float, c)) for c, _, _ in parts], ax=[_rot_to(d) for _, d, _ in parts],
                r=[list(map(float, r)) for _, _, r in parts], k=float(k), **kw)


@family("lobed", ["organic"], [{"n": n, "L": L, "lr": lr, "flat": fl} for n, L, lr, fl in
        [(2, 1.0, 0.7, 1.0), (3, 1.0, 0.65, 0.75), (4, 1.05, 0.6, 0.55), (5, 1.1, 0.55, 1.0), (6, 1.1, 0.5, 0.45),
         (3, 1.35, 0.5, 1.3)]])
def f_lobed(v):
    R0, n = 0.45, v["n"]
    parts = [((0, 0, 0), (1, 0, 0), (R0, R0, R0 * v["flat"]))]
    for k in range(n):
        a = TAU * k / n
        d = (np.cos(a), np.sin(a), 0.0)
        parts.append(((v["L"] * R0 * d[0], v["L"] * R0 * d[1], 0.0), d,
                      (v["lr"] * R0, 0.9 * v["lr"] * R0, v["lr"] * R0 * v["flat"])))
    return S([blobs_term(parts, 0.12)], exact=False, volume_method="numeric",
             note="multi-lobe: a core ellipsoid with n lobes (smooth union of ellipsoids)")


@family("ellipsoid_blend", ["organic"], [{"kind": k} for k in
        ("cross", "stacked_discs", "tee", "jack", "disc_ball", "chain")])
def f_ellipsoid_blend(v):
    k = v["kind"]
    if k == "cross":
        parts = [((0, 0, 0), (1, 0, 0), (0.7, 0.18, 0.18)), ((0, 0, 0), (0, 1, 0), (0.45, 0.16, 0.16))]
    elif k == "stacked_discs":
        parts = [((0, 0, -0.12), (1, 0, 0), (0.6, 0.5, 0.14)), ((0.12, 0.05, 0.12), (1, 1, 0), (0.42, 0.36, 0.12))]
    elif k == "tee":
        parts = [((0, 0, 0), (1, 0, 0), (0.6, 0.15, 0.15)), ((0, 0, -0.35), (0, 0, 1), (0.4, 0.13, 0.13))]
    elif k == "jack":
        parts = [((0, 0, 0), (1, 0, 0), (0.55, 0.13, 0.13)), ((0, 0, 0), (0, 1, 0), (0.55, 0.13, 0.13)),
                 ((0, 0, 0), (0, 0, 1), (0.55, 0.13, 0.13))]
    elif k == "disc_ball":
        parts = [((0, 0, 0), (1, 0, 0), (0.7, 0.62, 0.1)), ((0.1, 0, 0.22), (1, 0, 0), (0.28, 0.28, 0.25))]
    else:
        parts = [((-0.5, 0, 0), (1, 0.3, 0), (0.32, 0.17, 0.14)), ((0, 0, 0.05), (1, -0.3, 0.2), (0.3, 0.16, 0.13)),
                 ((0.5, 0, 0), (1, 0.3, -0.2), (0.32, 0.17, 0.14))]
    return S([blobs_term(parts, 0.1)], exact=False, volume_method="numeric",
             note="blend of flattened / elongated ellipsoids")


def sweep_term(segs, k, **kw):
    return term("sweep", segs=[[float(x) for x in s] for s in segs], k=float(k), **kw)


def _seg(a, b, ra, rb):
    return list(a) + list(b) + [ra, rb]


@family("bone", ["organic"], [{"kind": k, "L": L, "rs": rs, "rk": rk, "d": d} for k, L, rs, rk, d in
        [("bone", 1.4, 0.08, 0.13, 0.1), ("bone", 0.9, 0.11, 0.17, 0.13), ("bone", 1.8, 0.06, 0.12, 0.07),
         ("dumbbell", 1.2, 0.07, 0.24, 0.0), ("dumbbell", 0.7, 0.1, 0.3, 0.0)]])
def f_bone(v):
    L, rs, rk, d = v["L"] / 2, v["rs"], v["rk"], v["d"]
    segs = [_seg((-L, 0, 0), (L, 0, 0), rs, rs)]
    if v["kind"] == "bone":  # two condyles across each end
        segs += [_seg((x, -d, 0), (x, d, 0), rk, rk) for x in (-L, L)]
    else:  # dumbbell: a near-spherical knob at each end
        segs += [_seg((x - 0.01, 0, 0), (x + 0.01, 0, 0), rk, rk) for x in (-L, L)]
    return S([sweep_term(segs, 0.05)], exact=False, volume_method="numeric",
             note="bone / dumbbell: a shaft with knobs (smooth union of round cones)")


@family("branch", ["organic"], [{"kind": k} for k in ("Y", "Y3", "T", "antler", "coral", "fork2")])
def f_branch(v):
    k = v["kind"]
    if k == "Y":
        segs = [_seg((0, 0, 0), (0, 0, 0.6), 0.11, 0.08), _seg((0, 0, 0.6), (0.4, 0, 1.05), 0.08, 0.05),
                _seg((0, 0, 0.6), (-0.4, 0, 1.05), 0.08, 0.05)]
    elif k == "Y3":
        segs = [_seg((0, 0, 0), (0, 0, 0.5), 0.12, 0.09)]
        segs += [_seg((0, 0, 0.5), (0.4 * np.cos(a), 0.4 * np.sin(a), 0.95), 0.09, 0.05) for a in TAU * np.arange(3) / 3]
    elif k == "T":
        segs = [_seg((0, 0, 0), (0, 0, 0.8), 0.1, 0.08), _seg((0, 0, 0.8), (0.55, 0, 0.85), 0.08, 0.05),
                _seg((0, 0, 0.8), (-0.55, 0, 0.85), 0.08, 0.05)]
    elif k == "antler":
        segs = [_seg((0, 0, 0), (0.25, 0, 0.5), 0.07, 0.06), _seg((0.25, 0, 0.5), (0.2, 0, 1.0), 0.06, 0.04),
                _seg((0.25, 0, 0.5), (0.55, 0.05, 0.75), 0.05, 0.03), _seg((0.21, 0, 0.8), (-0.1, 0.05, 1.0), 0.045, 0.03)]
    elif k == "coral":
        segs = [_seg((0, 0, 0), (0, 0, 0.35), 0.12, 0.1)]
        for a, el, ln in [(0.0, 0.9, 0.5), (1.4, 0.6, 0.45), (2.7, 1.1, 0.55), (4.2, 0.7, 0.4)]:
            d = np.array([np.cos(a) * np.cos(el), np.sin(a) * np.cos(el), np.sin(el)])
            segs.append(_seg((0, 0, 0.35), np.array([0, 0, 0.35]) + ln * d, 0.08, 0.04))
    else:  # fork2: two levels of binary branching
        segs = [_seg((0, 0, 0), (0, 0, 0.4), 0.1, 0.08)]
        for sx in (-1, 1):
            m = (0.3 * sx, 0, 0.75)
            segs.append(_seg((0, 0, 0.4), m, 0.07, 0.055))
            for sy in (-1, 1):
                segs.append(_seg(m, (0.42 * sx, 0.25 * sy, 1.05), 0.05, 0.03))
    return S([sweep_term(segs, 0.06)], exact=False, volume_method="numeric",
             note="branching tube (smooth union of tapered round cones)")


def _arc_poly(R, deg, n, z_rise=0.0):
    a = np.radians(deg) * np.arange(n + 1) / n
    return np.stack([R * np.cos(a), R * np.sin(a), z_rise * np.arange(n + 1) / n], 1)


@family("tapered_tube", ["organic"], [{"kind": k} for k in ("horn", "tusk", "s_curve", "carrot", "claw")])
def f_tapered_tube(v):
    k = v["kind"]
    if k == "horn":
        P, r0, r1 = _arc_poly(0.6, 120, 8, 0.25), 0.16, 0.03
    elif k == "tusk":
        P, r0, r1 = _arc_poly(1.0, 60, 6), 0.11, 0.02
    elif k == "s_curve":
        a = np.linspace(0, 1, 11)
        P, r0, r1 = np.stack([1.2 * a - 0.6, 0.18 * np.sin(TAU * a), 0.0 * a], 1), 0.1, 0.045
    elif k == "carrot":
        P, r0, r1 = np.array([[0.0, 0, 0], [0, 0, 1.1]]), 0.16, 0.03
    else:
        P, r0, r1 = _arc_poly(0.45, 170, 8), 0.12, 0.02
    n = len(P) - 1
    rad = r0 + (r1 - r0) * np.arange(n + 1) / n
    segs = [_seg(P[i], P[i + 1], rad[i], rad[i + 1]) for i in range(n)]
    return S([sweep_term(segs, 0.0)], exact=False, volume_method="numeric",
             note="tapered tube along a curve (round cones, radius falling linearly)")


@family("twisted_tube", ["organic"], [{"Rh": a, "pitch": b, "turns": c, "r0": d, "r1": e} for a, b, c, d, e in
        [(0.4, 0.25, 1.5, 0.08, 0.08), (0.28, 0.4, 2.5, 0.07, 0.07), (0.5, 0.18, 1.0, 0.11, 0.05),
         (0.22, 0.3, 2.0, 0.06, 0.04)]])
def f_twisted_tube(v):
    n = int(np.ceil(12 * v["turns"]))
    a = TAU * v["turns"] * np.arange(n + 1) / n
    P = np.stack([v["Rh"] * np.cos(a), v["Rh"] * np.sin(a), v["pitch"] * a / TAU], 1)
    rad = v["r0"] + (v["r1"] - v["r0"]) * np.arange(n + 1) / n
    segs = [_seg(P[i], P[i + 1], rad[i], rad[i + 1]) for i in range(n)]
    return S([sweep_term(segs, 0.0)], exact=False, volume_method="numeric", note="coiled (helical) tube")


@family("torus_blob", ["organic"], [{"R": R, "r": r, "st": st, "freq": 3.0, "amp": 0.08} for R, r, st in
        [(0.5, 0.2, (1, 1, 1)), (0.45, 0.3, (1, 0.8, 1)), (0.6, 0.14, (1, 1, 0.6)), (0.4, 0.24, (1.25, 1, 1.5)),
         (0.55, 0.22, (1, 0.6, 1))]], noise=("freq", "amp"))
def f_torus_blob(v, rng):
    n = 6
    return S([term("ntorus", R=v["R"], r=v["r"], stretch=list(map(float, v["st"])),
                   K=(rng.normal(size=(n, 3)) * v["freq"]).tolist(), ph=rng.uniform(0, TAU, n).tolist(),
                   amp=(rng.uniform(0.6, 1.4, n) * v["amp"]).tolist())],
             exact=False, volume_method="numeric", note="torus-like blob (noise-displaced tube radius)")


@family("pebble", ["organic"], [{"st": st, "zf": zf, "freq": 1.4, "amp": 0.05} for st, zf in
        [((1, 0.8, 0.5), -0.35), ((1, 0.7, 0.6), 0.0), ((1, 1, 0.7), -0.55), ((1, 0.55, 0.45), -0.2),
         ((1, 0.95, 0.95), 0.25)]], noise=("freq", "amp"))
def f_pebble(v, rng):
    st = stone_term(rng, 0.7, v["st"], v["freq"], v["amp"])
    st["type"] = "pebble"
    st["p"]["zf"] = float(v["zf"] * 0.7)
    return S([st], exact=False, volume_method="numeric", note="stone cut flat on one side")


# ================================================================ mixed, more families (FYM-L3r)

@family("tree", ["mixed"], [{"h": h, "r": r, "n": n, "cw": cw} for h, r, n, cw in
        [(0.6, 0.08, 3, 0.5), (0.9, 0.06, 4, 0.4), (0.4, 0.12, 5, 0.65), (1.1, 0.07, 3, 0.3), (0.7, 0.1, 4, 0.55)]])
def f_tree(v, rng):
    h, cw = v["h"], v["cw"]
    trunk = term("cylinder", r=v["r"], z0=0.0, z1=h)
    parts = [((0, 0, h + 0.5 * cw), (1, 0, 0), (cw, cw, 0.8 * cw))]
    for k in range(v["n"] - 1):
        a = TAU * k / (v["n"] - 1) + float(rng.uniform(0, 0.5))
        d = (np.cos(a), np.sin(a), 0.0)
        parts.append(((0.7 * cw * d[0], 0.7 * cw * d[1], h + 0.4 * cw), d, (0.55 * cw, 0.5 * cw, 0.45 * cw)))
    return S([trunk, blobs_term(parts, 0.1, role="canopy")], exact=False, volume_method="numeric",
             note="cylinder trunk (in vocabulary) + ellipsoid-blend canopy (not)")


@family("potted_plant", ["mixed"], [{"r0": a, "r1": b, "ph": c, "n": n} for a, b, c, n in
        [(0.25, 0.35, 0.4, 3), (0.3, 0.3, 0.3, 4), (0.2, 0.4, 0.6, 5), (0.35, 0.45, 0.25, 6), (0.18, 0.26, 0.5, 4)]])
def f_potted_plant(v, rng):
    pot = term("cone", r0=v["r0"], r1=v["r1"], z0=0.0, z1=v["ph"])
    C = [(float(x), float(y), float(z)) for x, y, z in
         zip(rng.uniform(-0.6, 0.6, v["n"]) * v["r1"], rng.uniform(-0.6, 0.6, v["n"]) * v["r1"],
             v["ph"] + rng.uniform(0.1, 0.45, v["n"]))]
    r = (rng.uniform(0.18, 0.28, v["n"]) * (1 + v["r1"])).tolist()
    return S([pot, term("metaballs", c=[list(c) for c in C], r=r, k=0.15, role="foliage")], exact=False,
             volume_method="numeric", note="truncated-cone pot (in vocabulary) + metaball foliage (not)")


@family("bolted_rock", ["mixed"], [{"st": st, "n": n, "pr": pr} for st, n, pr in
        [((1, 0.8, 0.6), 2, 0.05), ((1, 0.7, 0.7), 3, 0.04), ((1, 1, 0.5), 4, 0.06), ((1, 0.6, 0.5), 2, 0.07),
         ((1, 0.9, 0.8), 3, 0.05)]])
def f_bolted_rock(v, rng):
    st = stone_term(rng, 0.55, v["st"], 1.5, 0.06)
    terms = [st]
    for k in range(v["n"]):
        a = TAU * k / v["n"] + 0.4
        d = np.array([np.cos(a) * 0.85, np.sin(a) * 0.85, 0.55])
        terms.append(term("cylinder", o=(0, 0, 0), w=d, r=v["pr"], z0=0.2, z1=0.75, role="pin"))
    idx = list(range(1, len(terms)))
    rel = [{"type": "equal", "terms": idx, "param": "r"}]
    return S(terms, exact=False, volume_method="numeric", relations=rel,
             note="stone (not in vocabulary) with metal pins (cylinders) driven in")

# ================================================================ mixed, more families (FYM-L3s top-up)

@family("lamp", ["mixed"], [{"h": a, "pr": b, "sr": c, "n": d} for a, b, c, d in
        [(1.0, 0.04, 0.3, 3), (0.7, 0.06, 0.4, 2), (1.4, 0.035, 0.25, 4), (0.9, 0.05, 0.35, 3), (1.2, 0.08, 0.45, 2)]])
def f_lamp(v, rng):
    base = term("box", o=(0, 0, 0.03), half=[0.3, 0.3, 0.03], role="base")
    pole = term("cylinder", o=(0, 0, 0.06), r=v["pr"], z0=0.0, z1=v["h"])
    sr = v["sr"]
    C = [[float(x), float(y), float(z)] for x, y, z in zip(rng.uniform(-0.3, 0.3, v["n"]) * sr,
                                                          rng.uniform(-0.3, 0.3, v["n"]) * sr,
                                                          rng.uniform(-0.2, 0.2, v["n"]) * sr)]
    shade = term("metaballs", o=(0, 0, 0.06 + v["h"]), c=C, r=(sr * rng.uniform(0.7, 1.0, v["n"])).tolist(), k=0.12,
                 role="shade")
    return S([base, pole, shade], exact=False, volume_method="numeric",
             relations=[{"type": "parallel", "terms": [0, 1], "dirs": ["w", "w"]}],
             note="box base + cylinder pole (in vocabulary) + metaball shade (not)")


@family("sword_stone", ["mixed"], [{"sr": a, "bl": b, "bw": c} for a, b, c in
        [(0.5, 1.0, 0.1), (0.4, 1.3, 0.08), (0.6, 0.8, 0.14), (0.45, 1.1, 0.12), (0.55, 1.4, 0.07)]])
def f_sword_stone(v, rng):
    sr, bl, bw = v["sr"], v["bl"], v["bw"]
    st = stone_term(rng, sr, (1, 0.85, 0.6), 1.8, 0.06)
    zb = 0.3 * sr
    blade = term("box", o=(0, 0, zb + bl / 2), half=[bw / 2, 0.015 + 0.1 * bw, bl / 2], role="blade")
    guard = term("box", o=(0, 0, zb + bl + 0.02), half=[2.2 * bw, 0.04, 0.02], role="guard")
    grip = term("cylinder", o=(0, 0, zb + bl + 0.04), r=0.03, z0=0.0, z1=0.25, role="grip")
    return S([st, blade, guard, grip], exact=False, volume_method="numeric",
             relations=[{"type": "orthogonal", "terms": [1, 2], "dirs": ["w", "u"]}],
             note="stone (not in vocabulary) + box blade, guard and cylinder grip")


@family("mossy_barrel", ["mixed"], [{"Re": a, "Rm": b, "H": c, "n": d} for a, b, c, d in
        [(0.4, 0.5, 1.0, 3), (0.35, 0.45, 1.3, 4), (0.5, 0.58, 0.8, 5), (0.3, 0.4, 0.9, 2), (0.45, 0.55, 1.2, 6)]])
def f_mossy_barrel(v, rng):
    body = rev(segs=barrel_profile(v["Re"], v["Rm"], v["H"], 0, 0.02, 0.06))
    n = v["n"]
    a = rng.uniform(0, TAU, n)
    rr = rng.uniform(0.2, 0.75, n) * v["Re"]
    C = [[float(r * np.cos(x)), float(r * np.sin(x)), 0.0] for r, x in zip(rr, a)]
    moss = term("metaballs", o=(0, 0, v["H"]), c=C, r=rng.uniform(0.12, 0.22, n).tolist(), k=0.15, role="moss")
    return S([body, moss], exact=False, volume_method="numeric", seg=96,
             note="barrel of revolution (in vocabulary) + metaball moss on the lid (not)")


@family("signpost", ["mixed"], [{"sr": a, "h": b, "sw": c, "sh": d} for a, b, c, d in
        [(0.35, 1.2, 0.6, 0.3), (0.45, 0.9, 0.8, 0.25), (0.3, 1.5, 0.5, 0.35), (0.4, 1.0, 0.9, 0.4),
         (0.5, 1.3, 0.7, 0.2)]])
def f_signpost(v, rng):
    st = stone_term(rng, v["sr"], (1, 0.9, 0.55), 1.6, 0.06)
    post = term("cylinder", o=(0, 0, 0.0), r=0.05, z0=0.0, z1=v["h"], role="post")
    sign = term("box", o=(0, 0.08, v["h"] - v["sh"] / 2 - 0.05), half=[v["sw"] / 2, 0.025, v["sh"] / 2], role="sign")
    return S([st, post, sign], exact=False, volume_method="numeric",
             note="stone base (not in vocabulary) + cylinder post + box sign")


# ================================================================ out-of-vocabulary controls

@family("fillet_block", ["oov_control"], [{"d": d, "rr": r} for d, r in
        [((1.6, 1.0, 0.8), 0.15), ((1.0, 1.0, 1.0), 0.3), ((2.0, 0.6, 0.6), 0.1), ((1.2, 1.2, 0.4), 0.08),
         ((1.4, 0.8, 1.0), 0.25), ((0.8, 0.8, 1.6), 0.2)]], noise=("rr",))
def f_fillet(v):
    return S([term("rbox", half=[x / 2 for x in v["d"]], rr=v["rr"])], exact=False,
             note="rounded box (fillet radius rr): no fillet term in the vocabulary")


# ================================================================ double_shell / hidden junk variants of the above

# NEW parameter sets drawn from the other classes' families (never an exact parameter set of another item's design:
# pytest checks it). Each base is ONE design shown with two hidden extras (inner copy, internal debris); the extras
# are not part of the program, so both items share the base's design_id.
DS_BASES = [
    ("box", {"d": (1.3, 0.9, 0.5)}), ("box", {"d": (0.7, 0.6, 1.3)}), ("box", {"d": (1.5, 1.4, 0.9)}),
    ("chamfer_block", {"a": 1.1, "b": 0.7, "c": 0.18, "d": 0.9, "corners": 4}),
    ("chamfer_block", {"a": 1.5, "b": 0.9, "c": 0.3, "d": 0.7, "corners": 2}),
    ("wedge", {"pts": [(0, 0), (1.4, 0), (1.4, 0.45), (0, 0.85)], "d": 0.8}),
    ("wedge", {"pts": [(0, 0), (1.8, 0), (1.3, 0.6), (0.3, 0.6)], "d": 1.0}),
    ("prism", {"n": 4, "h": 0.9}), ("prism", {"n": 9, "h": 0.5}), ("prism", {"n": 6, "h": 2.0}),
    ("star", {"n": 5, "ri": 0.6, "h": 0.6}), ("star", {"n": 7, "ri": 0.55, "h": 0.4}),
    ("gear", {"n": 10, "bore": False, "h": 0.45}), ("gear", {"n": 20, "bore": False, "h": 0.9}),
    ("drafted", {"n": 5, "taper": 0.8, "h": 0.7}), ("drafted", {"n": 3, "taper": 0.6, "h": 0.9}),
    ("arc_profile", {"kind": "slot", "h": 0.5}), ("arc_profile", {"kind": "lens", "h": 0.6}),
    ("arc_profile", {"kind": "D", "h": 0.25}),
    ("cylinder", {"r": 0.45, "h": 1.1}), ("cylinder", {"r": 0.6, "h": 0.5}), ("cylinder", {"r": 0.25, "h": 0.9}),
    ("cone", {"r0": 0.5, "r1": 0.2, "h": 1.1}), ("cone", {"r0": 0.6, "r1": 0.0, "h": 0.7}),
    ("cone", {"r0": 0.3, "r1": 0.45, "h": 0.8}),
    ("capsule", {"r": 0.35, "L": 0.6}), ("capsule", {"r": 0.2, "L": 1.2}),
    ("bottle", {"Rb": 0.38, "H": 1.4, "Rn": 0.14, "Ln": 0.3, "sh": 0.3, "fil": 0.05}),
    ("barrel", {"Re": 0.42, "Rm": 0.55, "H": 1.3, "hoops": 0}), ("barrel", {"Re": 0.4, "Rm": 0.48, "H": 0.75, "hoops": 0}),
    ("stone", {"st": (1, 0.75, 0.7), "freq": 1.6, "amp": 0.06}), ("stone", {"st": (1, 0.5, 0.45), "freq": 1.6, "amp": 0.06}),
    ("metaballs", {"n": 3, "arr": "tri", "k": 0.3}),
    ("lobed", {"n": 4, "L": 0.9, "lr": 0.7, "flat": 0.8}),
    ("lobed", {"n": 5, "L": 0.95, "lr": 0.75, "flat": 0.6}),  # off-lattice (was ellipsoid_blend disc_ball: exact reuse)
    ("pebble", {"st": (1, 0.85, 0.6), "zf": -0.3, "freq": 1.4, "amp": 0.05}),
    ("fillet_block", {"d": (1.3, 0.9, 0.7), "rr": 0.12}), ("fillet_block", {"d": (0.9, 0.9, 0.9), "rr": 0.3}),
    ("crate", {"n": 2, "sides": 2, "d": (1.2, 0.9, 0.9)}),
    ("arc_profile", {"kind": "rrect", "h": 0.55}),
    ("panel", {"W": 1.4, "H": 0.9, "t": 0.06}),
    ("lumpy_sphere", {"freq": 4.2, "amp": 0.07}),
    ("lobed", {"n": 3, "L": 0.8, "lr": 0.8, "flat": 0.7}),
    ("pebble", {"st": (1, 0.65, 0.55), "zf": -0.45, "freq": 1.4, "amp": 0.05}),
]
DS_KINDS = ("inner_copy", "debris")
ROD_BASES = (0, 3, 7, 10, 12, 14, 16, 19, 21, 25, 27, 28, 30, 36, 38)


def base_local(fam, params, key):
    """A family evaluated on a parameter set that is not on its lattice (double_shell / rod_through bases)."""
    fn = FAMILIES[fam]["fn"]
    v = copy.deepcopy(params)
    if fn.__code__.co_argcount == 2:
        return fn(v, rng_of("shape", key))
    return fn(v)


@family("double_shell", ["double_shell"], [{"base": [f, p], "b": j, "kind": kind} for j, (f, p) in enumerate(DS_BASES)
                                           for kind in DS_KINDS], noise=("kind",))
def f_double_shell(v, rng):
    fam, prm = v["base"]
    base = base_local(fam, prm, ("double_shell_base", v["b"]))
    kind = v["kind"]
    if kind == "inner_copy":
        base["extras"] = [{"kind": "inner_copy", "scale": 0.97}]
        base["note"] = (base["note"] + "; " if base["note"] else "") + \
            "clean mesh has an inner copy (hidden shell); the program is the outer design only"
    else:
        base["extras"] = [{"kind": "debris", "count": int(rng.integers(5, 12)), "seed": int(rng.integers(1 << 30))}]
        base["note"] = (base["note"] + "; " if base["note"] else "") + "clean mesh has internal debris shells"
    return base


@family("rod_through", ["assembly"], [{"base": list(DS_BASES[j]), "b": j} for j in ROD_BASES])
def f_rod_through(v):
    """A double_shell base with a rod pushed through it (interpenetrating shells; the program is their union)."""
    fam, prm = v["base"]
    base = base_local(fam, prm, ("double_shell_base", v["b"]))
    lo = np.min([term_world_bbox(t)[0] for t in base["terms"] if t["op"] == "add"], axis=0)
    hi = np.max([term_world_bbox(t)[1] for t in base["terms"] if t["op"] == "add"], axis=0)
    c = 0.5 * (lo + hi)
    ext = hi - lo
    ax = int(np.argmax(ext))
    w = np.eye(3)[(ax + 1) % 3]
    L = 0.75 * ext[(ax + 1) % 3]
    r = 0.08 * min(ext)
    rod = term("cylinder", o=c + 0.15 * ext[ax] * np.eye(3)[ax], w=w, r=float(r), z0=-L, z1=L, role="rod")
    base["terms"] = base["terms"] + [rod]
    base["cons"] = base["cons"] + [{"shell": "term", "term": len(base["terms"]) - 1}]
    base["volume_method"] = "numeric"
    base["note"] = (base["note"] + "; " if base["note"] else "") + \
        "a rod passes through the body (interpenetrating shells; the program is their union)"
    return base


# ================================================================ build

def variant(fam, k):
    return FAMILIES[fam]["variants"][k]


def build_local(fam, k):
    F = FAMILIES[fam]
    fn = F["fn"]
    v = F["variants"][k]
    if fn.__code__.co_argcount == 2:
        return fn(v, rng_of("shape", fam, k))
    return fn(v)


def shape_ids():
    return [f"{fam}_{k:02d}" for fam in FAMILIES for k in range(len(FAMILIES[fam]["variants"]))]


def parse_id(sid):
    fam, k = sid.rsplit("_", 1)
    return fam, int(k)


def pose(sid):
    """Seeded rigid pose: yaw 10-35 deg, tilt 0-8 deg about a horizontal axis, offset up to 0.3 (S1 spike style)."""
    rng = rng_of("pose", sid)
    yaw, tilt, tdir = np.radians(rng.uniform(10, 35)), np.radians(rng.uniform(0, 8)), rng.uniform(0, TAU)
    R = rotation_about((np.cos(tdir), np.sin(tdir), 0), tilt) @ rotation_about((0, 0, 1), yaw)
    return R, rng.uniform(-0.3, 0.3, 3)


def mc_volume(terms, lo, hi, n=1 << 21, seed=0, chunk=1 << 18):
    """Monte Carlo program volume: (value, standard error)."""
    rng = np.random.default_rng(seed)
    hits = 0
    for s in range(0, n, chunk):
        P = lo + (hi - lo) * rng.random((min(chunk, n - s), 3))
        hits += int((program_sdf(terms, P) < 0).sum())
    vb = float(np.prod(hi - lo))
    p = hits / n
    return vb * p, vb * np.sqrt(p * (1 - p) / n)


def strat_volume(terms, lo, hi, m=128, seed=1):
    """Stratified (jittered-grid) program volume: one uniform point per cell of an m^3 grid over [lo, hi]. Unbiased like
    mc_volume, but only the cells the surface crosses contribute variance (~10x tighter at the same cost)."""
    rng = np.random.default_rng(seed)
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    d = (hi - lo) / m
    ij = np.stack(np.meshgrid(np.arange(m), np.arange(m), indexing="ij"), -1).reshape(-1, 2)
    hits = 0
    for k in range(m):
        P = lo + d * (np.column_stack([ij, np.full(len(ij), k)]) + rng.random((len(ij), 3)))
        hits += int((program_sdf(terms, P) < 0).sum())
    return float(np.prod(hi - lo)) * hits / m ** 3


def program_bbox(terms):
    adds = [term_world_bbox(t) for t in terms if t["op"] == "add"]
    return np.min([a for a, _ in adds], axis=0), np.max([b for _, b in adds], axis=0)


def extras_meshes(shape, terms, clean_shells, seg):
    """Hidden extras of the double_shell class (not part of the program): inner copies and debris shells."""
    out = []
    info = []
    names = []
    lo, hi = program_bbox(terms)
    for ex in shape.get("extras", []):
        if ex["kind"] == "inner_copy":
            c = 0.5 * (lo + hi)
            V, F = merge([(V, F) for V, F, _ in clean_shells])
            for s in (ex["scale"], 0.93, 0.88, 0.8, 0.7):
                W = c + s * (V - c)
                if (program_sdf(terms, W) < -1e-4 * np.linalg.norm(hi - lo)).all():
                    break
            else:
                raise RuntimeError("inner copy does not fit inside the outer shell")
            out.append((W, F))
            names.append("inner_copy")
            info.append({"kind": "inner_copy", "center": c.tolist(), "scale": s, "volume_factor": s ** 3})
        elif ex["kind"] == "debris":
            rng = np.random.default_rng(ex["seed"])
            diag = float(np.linalg.norm(hi - lo))
            from degrade import interior_candidates, place_inside
            P, depth = interior_candidates(terms, lo, hi, rng)
            parts = []
            for _ in range(ex["count"]):
                r = place_inside(P, depth, rng, diag * rng.uniform(0.015, 0.04))
                if r is None:
                    continue
                p, sz = r
                if rng.random() < 0.5:
                    t = term("box", o=p, w=rng.normal(size=3), u=rng.normal(size=3),
                             half=(sz * rng.uniform(0.4, 1, 3)).tolist(), role="debris")
                else:
                    t = term("sphere", o=p, r=float(sz * rng.uniform(0.5, 1)), role="debris")
                parts.append(t)
            for t in parts:
                (V, F, _), = construction_mesh([t], [{"shell": "term", "term": 0}], 16, 0.0)
                out.append((V, F))
                names.append("debris")
            info.append({"kind": "debris", "terms": parts, "volume": float(sum(term_volume(t)[0] for t in parts))})
    return out, info, names


def design_key(fam, k) -> str:
    """Explicit design identity: the family + its variant parameters without the noise / rounding / hidden-extras ones
    (design.py joins this with the proportion clustering)."""
    v = {kk: vv for kk, vv in variant(fam, k).items() if kk not in FAMILIES[fam]["noise"]}
    return fam + ":" + json.dumps(jsonable(v), sort_keys=True)


COMMITTED = Path(__file__).resolve().parents[1] / "manifest" / "synthetic_v3.json"
_COMMITTED_CLASSES = None


def local_diag(shape) -> float:
    lo, hi = program_bbox(shape["terms"])
    return float(np.linalg.norm(hi - lo))


def labels_of(shape, terms, shares) -> list:
    """Geometry classes of a shape: the design.py rule on its measured visible-surface shares."""
    return classes_from_shares(shares, terms, shape.get("thin"), local_diag(shape),
                               [e["kind"] for e in shape.get("extras", [])])


def measure_design(sid):
    """-> (local shape, posed terms, construction shells [(V, F, si)], posed diag, surface shares): what the labels
    need (no volume, no extras, no subdivision)."""
    fam, k = parse_id(sid)
    shape = build_local(fam, k)
    R, tr = pose(sid)
    terms = [transform_term(t, R, tr) for t in shape["terms"]]
    lo, hi = program_bbox(terms)
    diag = float(np.linalg.norm(hi - lo))
    shells = construction_mesh(terms, shape["cons"], shape["seg"], diag / 110.0)
    shares = surface_shares(design_key(fam, k), terms, shape["cons"], shells, diag)
    return shape, terms, shells, diag, shares


def committed_classes() -> dict:
    """{shape_id: classes} of the committed manifest (the plan's labels without measuring every shape)."""
    global _COMMITTED_CLASSES
    if _COMMITTED_CLASSES is None:
        _COMMITTED_CLASSES = {}
        if COMMITTED.exists():
            for it in json.loads(COMMITTED.read_text())["items"]:
                _COMMITTED_CLASSES[it["shape_id"]] = list(it["labels"]["classes"])
    return _COMMITTED_CLASSES


def shape_classes(sid, fresh=False) -> list:
    """Class labels of a shape: the committed manifest's (measured by the last full build), or measured now (fresh, or
    when the shape is not in the manifest). A build always measures; pytest checks both agree."""
    if not fresh:
        c = committed_classes().get(sid)
        if c is not None:
            return list(c)
    shape, terms, _, _, shares = measure_design(sid)
    return labels_of(shape, terms, shares)


def _clip_line(cv, terms, ti):
    """A straight feature curve of term ti, clipped to the part not inside or on another add term (the visible part
    of a leg edge sunk into a table top). None when nothing is visible."""
    a, b = np.asarray(cv["a"]), np.asarray(cv["b"])
    others = [t for j, t in enumerate(terms) if j != ti and t["op"] == "add"]

    def hidden(P):
        P = np.atleast_2d(P)
        return np.min([term_sdf(t, P) for t in others], axis=0) <= 1e-12 if others else np.zeros(len(P), bool)
    s = np.linspace(0, 1, 257)
    hid = hidden(a + s[:, None] * (b - a))
    if not hid.any():
        return cv
    if hid.all():
        return None
    vis = np.nonzero(~hid)[0]
    if not (np.diff(vis) == 1).all():
        return cv  # several visible runs: keep the curve as it is
    lo_i, hi_i = vis[0], vis[-1]

    def bisect(s_in, s_out):
        for _ in range(80):
            m = 0.5 * (s_in + s_out)
            if hidden(a + m * (b - a))[0]:
                s_out = m
            else:
                s_in = m
        return s_in
    s0 = s[lo_i] if lo_i == 0 else bisect(s[lo_i], s[lo_i - 1])
    s1 = s[hi_i] if hi_i == len(s) - 1 else bisect(s[hi_i], s[hi_i + 1])
    pa, pb = a + s0 * (b - a), a + s1 * (b - a)
    cv = dict(cv, a=pa.tolist(), b=pb.tolist(), points=[pa.tolist(), pb.tolist()])
    return cv


def finalize(sid, check=True):
    """-> (truth dict, V, F) of the clean ('artist') mesh in world coordinates (float64)."""
    fam, k = parse_id(sid)
    shape, terms, shells, diag, shares = measure_design(sid)
    classes = labels_of(shape, terms, shares)
    R, tr = pose(sid)
    rels = [transform_relation(r, R, tr) for r in shape["relations"]]
    lo, hi = program_bbox(terms)
    seg = shape["seg"]
    extra_meshes, extras_info, extra_names = extras_meshes(shape, terms, shells, seg)
    V, F = merge([(V, F) for V, F, _ in shells] + extra_meshes)
    level = 0
    while len(F) * 4 ** level < 2000 and level < 6:
        level += 1
    if level:
        V, F = subdivide(V, F, level)
    # feature curves: every shell's sharp loops + declared junctions, kept where they lie on the final surface
    curves = []
    for c in shape["cons"]:
        curves += shell_curves(terms, c, seg)
    curves += [transform_curve(cv, R, tr) for cv in shape["curves"]]
    clip = set(shape.get("clip_terms", []))
    if clip:
        curves = [cv if (cv.get("junction") or cv["type"] != "line" or cv["term"] not in clip)
                  else _clip_line(cv, terms, cv["term"]) for cv in curves]
        curves = [cv for cv in curves if cv is not None]
    tol = 1e-3 * diag
    kept = []
    for cv in curves:
        P = np.array(cv["points"])
        on = np.abs(program_sdf(terms, P)) <= tol
        if on.any():
            cv["on_surface"] = float(on.mean())
            kept.append(cv)
    # volume
    vs = []
    for c in shape["cons"]:
        v, m = shell_volume(terms, c)
        if v is None:  # no closed form (metaballs, blobs, sweeps): stratified sampling of that term alone (plain
            # Monte Carlo over a loose bbox was +-0.8 %, too coarse for the 1 % clean-mesh volume check)
            tl, th = term_world_bbox(terms[c["term"]])
            v, m = strat_volume([terms[c["term"]]], tl, th), "numeric"
        vs.append((v, m))
    methods = {m for _, m in vs}
    method = shape.get("volume_method") or ("numeric" if "numeric" in methods else
                                            "quadrature" if "quadrature" in methods else "analytic")
    shell_sum = float(sum(v for v, _ in vs))
    ov = sum(o["volume"] for o in shape["overlaps"])
    mc, mc_se = mc_volume(terms, lo, hi, n=(1 << 21) if method == "numeric" else (1 << 18), seed=0)
    volume = (shell_sum - ov) if method != "numeric" else mc
    extras_vol = sum(e.get("volume", 0.0) + e.get("volume_factor", 0.0) * shell_sum for e in extras_info)
    res = [relation_residual(r, terms, diag) for r in rels]
    if check:
        bad = [(r["type"], x) for r, x in zip(rels, res) if residual_max(x) > 1e-6]
        if bad:
            raise AssertionError(f"{sid}: relations do not hold on the clean design: {bad}")
    # design identity inputs (hidden extras excluded) and the measured topology of the clean mesh
    thin_mid = shape.get("thin") if is_thin(shape.get("thin"), local_diag(shape)) else None
    feats = features([(Vs, Fs) for Vs, Fs, _ in shells], volume, thin_mid)
    names = ["main"] * len(shells) + extra_names
    counts = [len(Fs) for _, Fs, _ in shells] + [len(Fx) for _, Fx in extra_meshes]
    fpart, pnames = face_parts_from_counts(counts, names, level)
    topo = measure(V, F, fpart, pnames, None)
    topo["interpenetrating_pairs"] = interpenetrating_pairs(
        terms, [(c["term"], Vs, Fs) for (Vs, Fs, _), c in zip(shells, shape["cons"])], term_sdf, 1e-7 * diag)
    truth = {
        "format": FORMAT, "shape_id": sid, "family": fam, "variant": k, "params": variant(fam, k),
        "classes": classes, "surface_shares": shares, "defects": topology_defects(topo),
        "design": {"key": design_key(fam, k), "signature": signature(terms), "features": feats,
                   "doc": "design.py: design_id = join of the key and the proportion clustering (10 %; rotation-"
                          "invariant moments; thin shells on the mid-surface)"},
        "pose": {"R": R.tolist(), "t": tr.tolist()},
        "program": {"terms": terms, "exact": shape["exact"], "note": shape["note"],
                    "semantics": "ordered CSG on occupancy: add = union, sub = subtract (left to right)"},
        "construction": shape["cons"], "seg": seg, "subdiv": level,
        "thin": shape.get("thin"),  # thinnest declared wall (None = not thin-walled): bounds the remesh spacing
        "extras": extras_info,
        "relations": rels,
        "curves": kept,
        "volume": {"value": volume, "method": method, "shells": [v for v, _ in vs], "shell_sum": shell_sum,
                   "overlaps": shape["overlaps"], "mc": mc, "mc_se": mc_se,
                   "clean_mesh_expected": shell_sum + extras_vol,
                   "doc": "value = volume of the program (union); shell_sum = sum of the clean shells' volumes "
                          "(cavities negative; overlapping shells count twice); clean_mesh_expected = shell_sum + "
                          "hidden extras (what the clean mesh's signed volume is, up to tessellation); mc = Monte "
                          "Carlo of the program SDF (independent check), mc_se its standard error"},
        "bbox": [lo.tolist(), hi.tolist()], "diag": diag,
        "clean": {"faces": int(len(F)), "vertices": int(len(V)), "area": float(face_areas(V, F).sum()),
                  "signed_volume": signed_volume(V, F), "part_names": names, "part_faces": counts,
                  "topology": topo},
    }
    return truth, V, F


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shape", nargs="?", help="shape id <family>_<variant>, e.g. box_03 (see --list)")
    ap.add_argument("--list", action="store_true", help="list families, classes and variant counts")
    ap.add_argument("--out", help="clean mesh path (.glb or .obj)")
    ap.add_argument("--truth", help="ground-truth JSON path")
    a = ap.parse_args(argv)
    if a.list or not a.shape:
        for fam, F in FAMILIES.items():
            cl = sorted({c for k in range(len(F["variants"])) for c in shape_classes(f"{fam}_{k:02d}")})  # committed
            print(f"{fam:22s} {len(F['variants']):3d}  {','.join(cl)}")
        print(f"{len(shape_ids())} shapes")
        return 0
    if a.shape not in shape_ids():
        ap.error(f"unknown shape {a.shape} (see --list)")
    truth, V, F = finalize(a.shape)
    if a.out:
        write_mesh(a.out, V, F)
    if a.truth:
        Path(a.truth).write_text(dumps(truth))
    print(f"{a.shape}: {len(F)} tris, volume {truth['volume']['value']:.6g} ({truth['volume']['method']}), "
          f"{len(truth['curves'])} curves, {len(truth['relations'])} relations")
    return 0


if __name__ == "__main__":
    sys.exit(main())
