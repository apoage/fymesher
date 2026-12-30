"""FYM-S1 step 1: procedural, seeded test set with ground truth.

Each object = an SDF in a local frame (+ a seeded rigid rotation so faces are not grid-aligned), sampled on a
161^3 grid over [-1.1, 1.1]^3 (voxel h = 0.01375), Gaussian-blurred by `rounding` voxels (mimics voxel-remeshed AI
props: creases rounded over 1-3 voxels), extracted with surface nets, then 0.2 % (of bbox diagonal) Gaussian vertex
noise. Ground truth = the generating parameters: sharp loops (planar profile loops), creases, primitives (full and
visible extent), extrusions (axis, depth visible / full) and solid specs for IoU.

usage: python scripts/spikes/structure/gen_testset.py [--rounding 0,1,2,3,4] [--only name,...] [--n 161]
output: $TMPDIR/structure/meshes/<name>_r<k>.obj + .gt.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "structure"))  # FYM-FS1: library modules promoted to scripts/structure/
from common import out_dir, save_obj, signed_volume, surface_nets, edge_faces  # noqa: E402

LO, HI = -1.1, 1.1


# ---------------------------------------------------------------- SDF building blocks (local frame, P (...,3))

def sd_box(P, c, b):
    q = np.abs(P - c) - b
    return np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0)


def sd_round_box(P, c, b, r):
    return sd_box(P, c, np.asarray(b) - r) - r


def sd_extrude(d2, z, h):
    """Exact extrusion of a 2D SDF d2 over |z| <= h."""
    w = np.stack([d2, np.abs(z) - h], -1)
    return np.linalg.norm(np.maximum(w, 0), axis=-1) + np.minimum(w.max(-1), 0)


def sd_poly2(px, py, poly):
    """Exact 2D polygon SDF (negative inside)."""
    d = (px - poly[0, 0]) ** 2 + (py - poly[0, 1]) ** 2
    s = np.ones_like(px)
    k = len(poly)
    for i in range(k):
        j = i - 1
        ex, ey = poly[j, 0] - poly[i, 0], poly[j, 1] - poly[i, 1]
        wx, wy = px - poly[i, 0], py - poly[i, 1]
        t = np.clip((wx * ex + wy * ey) / (ex * ex + ey * ey), 0, 1)
        bx, by = wx - ex * t, wy - ey * t
        d = np.minimum(d, bx * bx + by * by)
        c1 = py >= poly[i, 1]
        c2 = py < poly[j, 1]
        c3 = ex * wy > ey * wx
        flip = (c1 & c2 & c3) | (~c1 & ~c2 & ~c3)
        s = np.where(flip, -s, s)
    return s * np.sqrt(d)


def sd_cyl_z(P, cx, cy, r, z0, z1):
    d2 = np.hypot(P[..., 0] - cx, P[..., 1] - cy) - r
    return sd_extrude(d2, P[..., 2] - 0.5 * (z0 + z1), 0.5 * (z1 - z0))


def sd_cyl_x(P, cy, cz, r, x0, x1):
    d2 = np.hypot(P[..., 1] - cy, P[..., 2] - cz) - r
    return sd_extrude(d2, P[..., 0] - 0.5 * (x0 + x1), 0.5 * (x1 - x0))


def regular_poly(k, R, phase=0.0):
    a = phase + 2 * np.pi * np.arange(k) / k
    return np.stack([R * np.cos(a), R * np.sin(a)], 1)


L_POLY = np.array([[-0.6, -0.5], [0.6, -0.5], [0.6, -0.15], [-0.25, -0.15], [-0.25, 0.5], [-0.6, 0.5]])
HEX = regular_poly(6, 0.6)


# ---------------------------------------------------------------- GT helpers (local frame)

def loop_rect(c, ax_u, ax_v, hu, hv, n_out, sharp=True):
    c, u, v = (np.asarray(x, float) for x in (c, ax_u, ax_v))
    pts = np.array([c - hu * u - hv * v, c + hu * u - hv * v, c + hu * u + hv * v, c - hu * u + hv * v])
    return {"pts": pts.tolist(), "normal": list(map(float, n_out)), "sharp": sharp, "kind": "rect"}


def box_loops(c, b, sharp=True, skip=()):
    c, b = np.asarray(c, float), np.asarray(b, float)
    E = np.eye(3)
    out = []
    for ax in range(3):
        o1, o2 = (ax + 1) % 3, (ax + 2) % 3
        for s in (-1, 1):
            if (ax, s) in skip:
                continue
            out.append(loop_rect(c + s * b[ax] * E[ax], E[o1], E[o2], b[o1], b[o2], s * E[ax], sharp))
    return out


def loop_poly_z(poly, z, n_out, sharp=True, kind="poly"):
    pts = np.c_[poly, np.full(len(poly), z)]
    return {"pts": pts.tolist(), "normal": [0, 0, float(n_out)], "sharp": sharp, "kind": kind}


def circle(c, axis, r, n=96):
    axis = np.asarray(axis, float)
    a = np.array([1.0, 0, 0]) if abs(axis[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(axis, a)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    t = 2 * np.pi * np.arange(n) / n
    return np.asarray(c, float) + r * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * v)


def prism_side_loops(poly, z0, z1, sharp=True):
    out = []
    k = len(poly)
    for i in range(k):
        a, b = poly[i], poly[(i + 1) % k]
        e = b - a
        nrm = np.array([e[1], -e[0], 0.0])
        nrm /= np.linalg.norm(nrm)
        pts = np.array([[a[0], a[1], z0], [b[0], b[1], z0], [b[0], b[1], z1], [a[0], a[1], z1]])
        out.append({"pts": pts.tolist(), "normal": nrm.tolist(), "sharp": sharp, "kind": "rect"})
    return out


def box_solid(c, b):
    return {"type": "box", "c": list(map(float, c)), "half": list(map(float, b)), "R": np.eye(3).tolist()}


def extr(poly2, z0, z1, depth_full=None, origin_xy=(0, 0)):
    """GT extrusion along local z of a polygon (in xy) from z0 to z1."""
    d = z1 - z0
    return {"axis": [0, 0, 1], "depth": d, "depth_full": depth_full or d,
            "solid": {"type": "extrusion", "origin": [origin_xy[0], origin_xy[1], z0], "u": [1, 0, 0], "v": [0, 1, 0],
                      "w": [0, 0, 1], "poly": np.asarray(poly2).tolist(), "depth": d}}


def box_extrusions(c, b, full_b=None):
    """A box is an extrusion along each of its 3 axes. full_b: hidden full extent (if partly buried)."""
    out = []
    for ax in range(3):
        fb = full_b if full_b is not None else b
        out.append({"axis": np.eye(3)[ax].tolist(), "depth": 2 * b[ax], "depth_full": 2 * fb[ax], "solid": box_solid(c, b)})
    return out


# ---------------------------------------------------------------- objects

def obj_box():
    c, b = np.zeros(3), np.array([0.8, 0.5, 0.4])
    return dict(sdf=lambda P: sd_box(P, c, b), loops=box_loops(c, b), n_creases=12,
                prims=[{"type": "box", "solid": box_solid(c, b), "solid_full": box_solid(c, b)}],
                extrusions=box_extrusions(c, b))


def obj_cylinder():
    r, h = 0.5, 0.7
    top = {"pts": circle([0, 0, h], [0, 0, 1], r).tolist(), "normal": [0, 0, 1], "sharp": True, "kind": "circle"}
    bot = {"pts": circle([0, 0, -h], [0, 0, 1], r).tolist(), "normal": [0, 0, -1], "sharp": True, "kind": "circle"}
    cyl = {"type": "cyl", "c": [0, 0, 0], "axis": [0, 0, 1], "r": r, "h0": -h, "h1": h}
    return dict(sdf=lambda P: sd_cyl_z(P, 0, 0, r, -h, h), loops=[top, bot], n_creases=2,
                prims=[{"type": "cyl", "solid": cyl, "solid_full": cyl}],
                extrusions=[{"axis": [0, 0, 1], "depth": 2 * h, "depth_full": 2 * h, "solid": cyl}])


def obj_box_boss():
    cb, bb = np.array([0.0, 0.0, -0.2]), np.array([0.8, 0.6, 0.3])
    bx, r, zb0, ztop = 0.2, 0.3, -0.2, 0.6  # boss starts inside the box (hidden 0.3)
    zj = cb[2] + bb[2]  # 0.1 junction
    sdf = lambda P: np.minimum(sd_box(P, cb, bb), sd_cyl_z(P, bx, 0, r, zb0, ztop))
    loops = box_loops(cb, bb) + [
        {"pts": circle([bx, 0, ztop], [0, 0, 1], r).tolist(), "normal": [0, 0, 1], "sharp": True, "kind": "circle"},
        {"pts": circle([bx, 0, zj], [0, 0, 1], r).tolist(), "normal": [0, 0, 1], "sharp": True, "kind": "circle", "junction": True}]
    cyl_vis = {"type": "cyl", "c": [bx, 0, 0], "axis": [0, 0, 1], "r": r, "h0": zj, "h1": ztop}
    cyl_full = dict(cyl_vis, h0=zb0)
    return dict(sdf=sdf, loops=loops, n_creases=14,
                prims=[{"type": "box", "solid": box_solid(cb, bb), "solid_full": box_solid(cb, bb)},
                       {"type": "cyl", "solid": cyl_vis, "solid_full": cyl_full}],
                extrusions=box_extrusions(cb, bb) + [{"axis": [0, 0, 1], "depth": ztop - zj, "depth_full": ztop - zb0, "solid": cyl_vis}])


def obj_two_boxes():
    c1, b1 = np.array([0.0, 0.0, -0.3]), np.array([0.8, 0.6, 0.3])  # z -0.6..0
    c2, b2 = np.array([0.15, 0.05, 0.2]), np.array([0.4, 0.3, 0.4])  # z -0.2..0.6 : bottom 0.2 hidden
    c2v, b2v = np.array([0.15, 0.05, 0.3]), np.array([0.4, 0.3, 0.3])  # visible part z 0..0.6
    sdf = lambda P: np.minimum(sd_box(P, c1, b1), sd_box(P, c2, b2))
    loops = box_loops(c1, b1) + box_loops(c2v, b2v, skip=[(2, -1)])
    jl = loop_rect(c2v - [0, 0, b2v[2]], [1, 0, 0], [0, 1, 0], b2v[0], b2v[1], [0, 0, 1])
    jl["junction"] = True
    loops.append(jl)
    return dict(sdf=sdf, loops=loops, n_creases=24,
                prims=[{"type": "box", "solid": box_solid(c1, b1), "solid_full": box_solid(c1, b1)},
                       {"type": "box", "solid": box_solid(c2v, b2v), "solid_full": box_solid(c2, b2)}],
                extrusions=box_extrusions(c1, b1) + box_extrusions(c2v, b2v, full_b=b2))


def obj_hex_prism():
    h = 0.5
    loops = [loop_poly_z(HEX, h, 1, kind="hex"), loop_poly_z(HEX, -h, -1, kind="hex")] + prism_side_loops(HEX, -h, h)
    return dict(sdf=lambda P: sd_extrude(sd_poly2(P[..., 0], P[..., 1], HEX), P[..., 2], h), loops=loops, n_creases=18,
                prims=[], extrusions=[extr(HEX, -h, h)])


def obj_sphere():
    r = 0.7
    s = {"type": "sphere", "c": [0, 0, 0], "r": r}
    return dict(sdf=lambda P: np.linalg.norm(P, axis=-1) - r, loops=[], n_creases=0,
                prims=[{"type": "sphere", "solid": s, "solid_full": s}], extrusions=[])


def obj_stone(seed=7):
    rng = np.random.default_rng(seed)
    K = rng.normal(size=(6, 3)) * 1.6
    ph = rng.uniform(0, 2 * np.pi, 6)
    amp = rng.uniform(0.03, 0.07, 6)
    stretch = np.array([1.0, 0.8, 0.6])
    r0 = 0.75

    def sdf(P):
        Q = P / stretch
        rr = np.linalg.norm(Q, axis=-1)
        u = Q / np.maximum(rr, 1e-9)[..., None]
        m = 1 + sum(a * np.cos(u @ k + p) for a, k, p in zip(amp, K, ph))
        return (rr - r0 * m) * stretch.min()
    s = {"type": "sphere", "c": [0, 0, 0], "r": float(r0 * np.prod(stretch) ** (1 / 3))}
    return dict(sdf=sdf, loops=[], n_creases=0, prims=[{"type": "sphere", "solid": s, "solid_full": s, "approx": True}],
                extrusions=[])


def obj_l_extrusion():
    h = 0.4
    loops = [loop_poly_z(L_POLY, h, 1, kind="L"), loop_poly_z(L_POLY, -h, -1, kind="L")] + prism_side_loops(L_POLY, -h, h)
    return dict(sdf=lambda P: sd_extrude(sd_poly2(P[..., 0], P[..., 1], L_POLY), P[..., 2], h), loops=loops,
                n_creases=18, prims=[], extrusions=[extr(L_POLY, -h, h)])


def obj_double_shell():
    bo, bi = np.full(3, 0.7), np.full(3, 0.45)
    c = np.zeros(3)
    return dict(sdf=lambda P: sd_box(P, c, bo), shells=[lambda P: sd_box(P, c, bo), lambda P: sd_box(P, c, bi)],
                loops=box_loops(c, bo) + box_loops(c, bi), n_creases=24,
                prims=[{"type": "box", "solid": box_solid(c, bo), "solid_full": box_solid(c, bo)},
                       {"type": "box", "solid": box_solid(c, bi), "solid_full": box_solid(c, bi), "hidden": True}],
                extrusions=box_extrusions(c, bo) + box_extrusions(c, bi))


# ---- failure cases

def obj_taper_hex():
    h, r_bot, r_top = 0.5, 0.6, 0.54  # ~3.4 deg draft: a near-extrusion that is NOT one

    def sdf(P):
        s = (r_bot + (P[..., 2] + h) / (2 * h) * (r_top - r_bot)) / r_bot
        return sd_extrude(sd_poly2(P[..., 0] / s, P[..., 1] / s, HEX) * s, P[..., 2], h)
    top = regular_poly(6, r_top)
    loops = [loop_poly_z(top, h, 1, kind="hex"), loop_poly_z(HEX, -h, -1, kind="hex")]
    for i in range(6):  # trapezoid side faces
        a0, b0, a1, b1 = HEX[i], HEX[(i + 1) % 6], top[i], top[(i + 1) % 6]
        pts = np.array([[*a0, -h], [*b0, -h], [*b1, h], [*a1, h]])
        e = b0 - a0
        nrm = np.array([e[1], -e[0], (r_bot - r_top) / (2 * h) * np.linalg.norm(e)])
        loops.append({"pts": pts.tolist(), "normal": (nrm / np.linalg.norm(nrm)).tolist(), "sharp": True, "kind": "trapezoid"})
    return dict(sdf=sdf, loops=loops, n_creases=18, prims=[], extrusions=[], taper=True)


def obj_fillet_box():
    c, b, r = np.zeros(3), np.array([0.8, 0.5, 0.4]), 0.15
    loops = []
    for L in box_loops(c, b, sharp=False):  # flat-face boundaries (inset by the fillet radius), not creases
        P = np.array(L["pts"])
        n = np.array(L["normal"])
        cc = P.mean(0)
        loops.append(dict(L, pts=(cc + (P - cc) * (1 - (r / np.maximum(np.abs(P - cc), 1e-9)) * (np.abs(P - cc) > 1e-9)) * 1.0 + 0 * n).tolist()))
    return dict(sdf=lambda P: sd_round_box(P, c, b, r), loops=loops, n_creases=0,
                prims=[{"type": "box", "solid": box_solid(c, b), "solid_full": box_solid(c, b)}],
                extrusions=box_extrusions(c, b))


def obj_occluded_cyl():
    cs, bs = np.array([0.0, 0.0, -0.45]), np.array([0.85, 0.6, 0.2])  # slab z -0.65..-0.25
    r, cz, x0, x1 = 0.35, -0.15, -0.6, 0.6  # cylinder axis x, sunk: bottom at -0.5 (0.25 below slab top)
    sdf = lambda P: np.minimum(sd_box(P, cs, bs), sd_cyl_x(P, 0, cz, r, x0, x1))
    ztop = cs[2] + bs[2]
    # D-shaped end loops (arc above the slab + chord on the slab top)
    th = np.arccos((ztop - cz) / r)  # angle from -z
    ang = np.linspace(-np.pi + th, np.pi - th, 80)  # measured from -z axis... build explicitly
    arc = np.stack([np.sin(ang) * r, -np.cos(ang) * r], 1)  # (y, z-cz)
    arc = arc[arc[:, 1] + cz >= ztop - 1e-9]
    D = np.vstack([arc, [[arc[-1, 0], ztop - cz], [arc[0, 0], ztop - cz]]])
    loops = box_loops(cs, bs)
    for x, s in ((x1, 1), (x0, -1)):
        pts = np.c_[np.full(len(D), x), D[:, 0], D[:, 1] + cz]
        loops.append({"pts": pts.tolist(), "normal": [s, 0, 0], "sharp": True, "kind": "D"})
    half_w = np.sqrt(r ** 2 - (ztop - cz) ** 2)
    fp = loop_rect([0, 0, ztop], [1, 0, 0], [0, 1, 0], x1, half_w, [0, 0, 1])
    fp["junction"] = True
    loops.append(fp)
    cyl_full = {"type": "cyl", "c": [0, 0, cz], "axis": [1, 0, 0], "r": r, "h0": x0, "h1": x1}
    # visible cylinder part = D profile extruded along x
    dpoly = np.c_[D[:, 0], D[:, 1] + cz]  # (y, z)
    vis = {"type": "extrusion", "origin": [x0, 0, 0], "u": [0, 1, 0], "v": [0, 0, 1], "w": [1, 0, 0], "poly": dpoly.tolist(), "depth": x1 - x0}
    return dict(sdf=sdf, loops=loops, n_creases=12 + 6,
                prims=[{"type": "box", "solid": box_solid(cs, bs), "solid_full": box_solid(cs, bs)},
                       {"type": "cyl", "solid": vis, "solid_full": cyl_full}],
                extrusions=box_extrusions(cs, bs) + [{"axis": [1, 0, 0], "depth": x1 - x0, "depth_full": x1 - x0, "solid": vis}])


# ---- FYM-S1b: objects that need a SUBTRACT term, and a second structureless object

def obj_cavity_sphere():
    """Box with a fully enclosed spherical cavity (hidden from outside; the mesh has an inward-facing inner shell)."""
    c, b = np.zeros(3), np.array([0.7, 0.55, 0.45])
    cs, rs = np.array([0.1, 0.05, 0.0]), 0.28
    s = {"type": "sphere", "c": cs.tolist(), "r": rs}
    return dict(sdf=lambda P: np.maximum(sd_box(P, c, b), -(np.linalg.norm(P - cs, axis=-1) - rs)), loops=box_loops(c, b),
                n_creases=12, prims=[{"type": "box", "solid": box_solid(c, b), "solid_full": box_solid(c, b)}],
                extrusions=[], program=[{"op": "add", "solid": box_solid(c, b)}, {"op": "sub", "solid": s}])


def obj_blind_pocket():
    """Box with a rectangular blind pocket cut 0.4 deep from the top face (half the height)."""
    c, b = np.zeros(3), np.array([0.8, 0.6, 0.4])  # z -0.4..0.4
    pc, pb = np.array([0.15, 0.05, 0.2]), np.array([0.3, 0.2, 0.2])  # visible pocket z 0..0.4
    cut = (pc + [0, 0, 0.05], pb + [0, 0, 0.05])  # the SDF cut pokes above the top face so the rim is clean
    sdf = lambda P: np.maximum(sd_box(P, c, b), -sd_box(P, *cut))
    E = np.eye(3)
    loops = box_loops(c, b)
    loops.append(dict(loop_rect(pc + [0, 0, pb[2]], E[0], E[1], pb[0], pb[1], [0, 0, 1]), kind="rim"))
    loops.append(dict(loop_rect(pc - [0, 0, pb[2]], E[0], E[1], pb[0], pb[1], [0, 0, 1]), kind="floor"))
    for ax in (0, 1):  # pocket walls, normals point into the pocket
        o = 1 - ax
        for sg in (-1, 1):
            loops.append(loop_rect(pc + sg * pb[ax] * E[ax], E[o], E[2], pb[o], pb[2], -sg * E[ax]))
    return dict(sdf=sdf, loops=loops, n_creases=24,
                prims=[{"type": "box", "solid": box_solid(c, b), "solid_full": box_solid(c, b)}], extrusions=[],
                program=[{"op": "add", "solid": box_solid(c, b)}, {"op": "sub", "solid": box_solid(pc, pb)}])


def obj_stone2():
    o = obj_stone(seed=11)
    o["program"], o["program_exact"] = [], False
    return o


# ---- FYM-S1b ground-truth PROGRAMS (local frame; world transform in build()). A program = ordered (op, solid) list,
# evaluated left to right on occupancy. program_exact False = the generating shape is not in the term vocabulary.

def _gt_program(name, obj):
    if "program" in obj:
        return obj["program"], obj.get("program_exact", True), obj.get("program_note", "")
    P = [p for p in obj["prims"] if not p.get("hidden")]
    if name in ("hex_prism", "l_extrusion"):
        return [{"op": "add", "solid": obj["extrusions"][0]["solid"]}], True, ""
    if name == "stone":
        return [], False, "no structure: amorphous SDF"
    if name == "taper_hex":
        return [], False, "3.4 deg tapered hex prism: no taper term in the vocabulary"
    if name == "fillet_box":
        return [{"op": "add", "solid": P[0]["solid_full"]}], False, "rounded box r=0.15 (11 vox): no fillet term"
    if name == "double_shell":
        return [{"op": "add", "solid": P[0]["solid_full"]}], True, "inner shell lies inside the outer box: volumetrically redundant"
    return [{"op": "add", "solid": p["solid_full"]} for p in P], True, ""


OBJECTS = {
    "box": obj_box, "cylinder": obj_cylinder, "box_boss": obj_box_boss, "two_boxes": obj_two_boxes,
    "hex_prism": obj_hex_prism, "sphere": obj_sphere, "stone": obj_stone, "l_extrusion": obj_l_extrusion,
    "double_shell": obj_double_shell,
    # failure cases (brief step 5)
    "taper_hex": obj_taper_hex, "fillet_box": obj_fillet_box, "occluded_cyl": obj_occluded_cyl,
    # FYM-S1b additions (subtract terms; second structureless object)
    "cavity_sphere": obj_cavity_sphere, "blind_pocket": obj_blind_pocket, "stone2": obj_stone2,
}


def rotation(name):
    """Seeded rigid rotation per object: yaw 10-35 deg, tilt 0-8 deg (props are upright but not grid-aligned)."""
    rng = np.random.default_rng(abs(hash_name(name)) % (2 ** 32))
    yaw, tilt, tdir = np.radians(rng.uniform(10, 35)), np.radians(rng.uniform(0, 8)), rng.uniform(0, 2 * np.pi)
    cz, sz = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    ax = np.array([np.cos(tdir), np.sin(tdir), 0])
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    Rt = np.eye(3) + np.sin(tilt) * K + (1 - np.cos(tilt)) * K @ K
    return Rt @ Rz


def hash_name(s):
    h = 2166136261
    for ch in s.encode():
        h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
    return h


def world_spec(spec, R):
    s = dict(spec)
    if s["type"] == "box":
        s["c"] = (R @ np.array(s["c"])).tolist()
        s["R"] = (R @ np.array(s["R"])).tolist()
    elif s["type"] in ("cyl", "cone"):
        s["c"] = (R @ np.array(s["c"])).tolist()
        s["axis"] = (R @ np.array(s["axis"])).tolist()
    elif s["type"] == "sphere":
        s["c"] = (R @ np.array(s["c"])).tolist()
    elif s["type"] == "extrusion":
        for k in ("origin", "u", "v", "w"):
            s[k] = (R @ np.array(s[k])).tolist()
    return s


def local_sdf_world(obj, R):
    return lambda P: obj["sdf"](P @ R)  # P_local = R^T p  (row vectors: p @ R)


def build(name, rounding, n=161, noise=0.002, seed=0):
    obj = OBJECTS[name]()
    R = rotation(name)
    h = (HI - LO) / (n - 1)
    x = np.linspace(LO, HI, n)
    G = np.stack(np.meshgrid(x, x, x, indexing="ij"), -1)
    shells = obj.get("shells", [obj["sdf"]])
    Vs, Fs = [], []
    for sd in shells:
        f = sd(G @ R).astype(np.float64)
        if rounding > 0:
            f = gaussian_filter(f, sigma=rounding)
        V, F = surface_nets(f, np.array([LO] * 3), h)
        Fs.append(F + sum(len(v) for v in Vs))
        Vs.append(V)
    V, F = np.concatenate(Vs), np.concatenate(Fs)
    if signed_volume(V, F) < 0:
        F = F[:, ::-1]
    rng = np.random.default_rng(seed + hash_name(name) % 1000 + 1000 * rounding)
    diag = np.linalg.norm(V.max(0) - V.min(0))
    V = V + rng.normal(scale=noise * diag / np.sqrt(3), size=V.shape)
    # GT to world
    gt = {"name": name, "rounding_vox": rounding, "voxel": h, "noise_rel": noise, "R": R.tolist(), "n_creases": obj["n_creases"],
          "taper": obj.get("taper", False),
          "loops": [dict(L, pts=(np.array(L["pts"]) @ R.T).tolist(), normal=(R @ np.array(L["normal"])).tolist()) for L in obj["loops"]],
          "prims": [dict(p, solid=world_spec(p["solid"], R), solid_full=world_spec(p["solid_full"], R)) for p in obj["prims"]],
          "extrusions": [dict(e, axis=(R @ np.array(e["axis"])).tolist(), solid=world_spec(e["solid"], R)) for e in obj["extrusions"]]}
    prog, exact, note = _gt_program(name, obj)
    gt["program"] = [dict(t, solid=world_spec(t["solid"], R)) for t in prog]
    gt["program_exact"], gt["program_note"] = exact, note
    return V, F, gt


def check_closed(F):
    E, inv, _ = edge_faces(F)
    cnt = np.bincount(inv, minlength=len(E))
    return int((cnt != 2).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounding", default="2")
    ap.add_argument("--only", default="")
    ap.add_argument("--n", type=int, default=161)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--noise", type=float, default=0.002)
    a = ap.parse_args()
    od = out_dir("meshes")
    names = a.only.split(",") if a.only else list(OBJECTS)
    for r in [int(x) for x in a.rounding.split(",")]:
        for nm in names:
            t0 = time.time()
            V, F, gt = build(nm, r, n=a.n, noise=a.noise)
            stem = f"{nm}_r{r}{a.suffix}"
            save_obj(od / f"{stem}.obj", V, F)
            gt["grid_n"] = a.n
            (od / f"{stem}.gt.json").write_text(json.dumps(gt))
            print(f"{stem}: V={len(V)} F={len(F)} nonmanifold_edges={check_closed(F)} vol={signed_volume(V, F):.4f} {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
