"""FYM-FS13 synthetic one-piece props with known ground truth (needs manifold3d: scripts/spikes/requirements.txt).

Each prop is a boolean union (one closed shell), refined to a uniform edge length (manifold3d refine_to_length), every
face labelled with the primitive surface it lies on (analytic distance < 1e-5 x diag before the noise), then the
vertices are moved along their normals by Gaussian noise of sigma 0.3 h (h = median edge).

    python3 synth_props.py --out DIR [--names signpost,...] [--edge-div 110]

writes DIR/<name>.obj and DIR/<name>.truth.json:
{"name", "h", "noise_sigma_h", "primitives": [{"id", "kind", "params", "faces", "area_share"}], "face_label": [...]}
(face_label = primitive id per face, -1 = free-form surface such as the blob or the mug handle).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

NAMES = ("signpost", "lamp_post", "table", "mug", "bottle", "blob_with_rod")
SEG = 96
EDGE = None   # set by make(): circles get about one segment per target edge (uniform triangles, like generated meshes)


def _segs(r: float) -> int:
    return SEG if EDGE is None else max(16, 4 * int(math.ceil(2 * math.pi * r / EDGE / 4)))
NOISE_SIGMA_H = 0.3
SEED = 7


def _m3d():
    import manifold3d as m3d
    m3d.set_circular_segments(SEG) if hasattr(m3d, "set_circular_segments") else None
    return m3d


def cyl(m3d, r, z0, z1, x=0.0, y=0.0, r1=None):
    c = m3d.Manifold.cylinder(z1 - z0, r, r if r1 is None else r1, _segs(max(r, r1 or 0)))
    return c.translate([x, y, z0])


def box(m3d, lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return m3d.Manifold.cube((hi - lo).tolist()).translate(lo.tolist())


def sphere(m3d, c, r):
    return m3d.Manifold.sphere(r, _segs(r)).translate(list(c))


def P_plane(point, normal):
    n = np.asarray(normal, float)
    return {"kind": "plane", "params": {"point": list(map(float, point)), "normal": (n / np.linalg.norm(n)).tolist()}}


def P_cyl(x, y, r):
    return {"kind": "cylinder", "params": {"point": [x, y, 0.0], "axis": [0, 0, 1.0], "radius": r}}


def P_cone(z0, r0, z1, r1, x=0.0, y=0.0):
    th = math.atan((r0 - r1) / (z1 - z0))     # narrowing upward: apex above
    zap = z0 + r0 / math.tan(th) if th > 0 else None
    return {"kind": "cone", "params": {"apex": [x, y, zap], "axis": [0, 0, -1.0], "half_angle": th}}


def P_sph(c, r):
    return {"kind": "sphere", "params": {"center": list(map(float, c)), "radius": r}}


def box_planes(lo, hi):
    out = []
    for ax in range(3):
        for s, v in ((-1, lo[ax]), (1, hi[ax])):
            n = [0.0, 0.0, 0.0]
            n[ax] = float(s)
            p = [0.0, 0.0, 0.0]
            p[ax] = float(v)
            out.append(P_plane(p, n))
    return out


def build(name: str, m3d):
    """(manifold, primitives) in metres."""
    if name == "signpost":
        lo, hi = [-0.35, -0.07, 1.5], [0.35, 0.07, 1.85]
        m = cyl(m3d, 0.05, 0.0, 1.8) + box(m3d, lo, hi)
        prims = [P_cyl(0, 0, 0.05), P_plane([0, 0, 0], [0, 0, -1])] + box_planes(lo, hi)
    elif name == "lamp_post":
        m = cyl(m3d, 0.22, 0.0, 0.3, r1=0.08) + cyl(m3d, 0.06, 0.25, 3.0) + sphere(m3d, (0, 0, 3.1), 0.25)
        prims = [P_cone(0.0, 0.22, 0.3, 0.08), P_cyl(0, 0, 0.06), P_sph((0, 0, 3.1), 0.25),
                 P_plane([0, 0, 0], [0, 0, -1])]
    elif name == "table":
        lo, hi = [-0.6, -0.4, 0.72], [0.6, 0.4, 0.78]
        m = box(m3d, lo, hi)
        prims = box_planes(lo, hi)
        for x in (-0.5, 0.5):
            for y in (-0.3, 0.3):
                m = m + cyl(m3d, 0.04, 0.0, 0.74, x, y)
                prims.append(P_cyl(x, y, 0.04))
        prims.append(P_plane([0, 0, 0], [0, 0, -1]))
    elif name == "mug":
        body = cyl(m3d, 0.4, 0.0, 0.9) - cyl(m3d, 0.35, 0.08, 1.0)
        cs = m3d.CrossSection.circle(0.045, _segs(0.045)).translate([0.25, 0.0])
        tor = m3d.Manifold.revolve(cs, _segs(0.3)).rotate([90, 0, 0]).translate([0.45, 0, 0.45])
        handle = tor - cyl(m3d, 0.399, -0.1, 1.1)
        m = body + handle
        prims = [P_cyl(0, 0, 0.4), P_cyl(0, 0, 0.35), P_plane([0, 0, 0], [0, 0, -1]),
                 P_plane([0, 0, 0.9], [0, 0, 1]), P_plane([0, 0, 0.08], [0, 0, 1])]
    elif name == "bottle":
        m = cyl(m3d, 0.35, 0.0, 1.0) + cyl(m3d, 0.35, 1.0, 1.3, r1=0.12) + cyl(m3d, 0.12, 1.3, 1.6)
        prims = [P_cyl(0, 0, 0.35), P_cone(1.0, 0.35, 1.3, 0.12), P_cyl(0, 0, 0.12),
                 P_plane([0, 0, 0], [0, 0, -1]), P_plane([0, 0, 1.6], [0, 0, 1])]
    elif name == "blob_with_rod":
        s = m3d.Manifold.sphere(0.5, _segs(0.5))
        s = s.refine_to_length(0.03)
        s = s.warp(lambda v: [v[0] * (1 + 0.18 * math.sin(3 * v[1] + 1) + 0.1 * math.cos(5 * v[2])),
                              v[1] * (1 + 0.15 * math.sin(4 * v[2] + 0.3)),
                              v[2] * (1 + 0.12 * math.cos(3 * v[0]))])
        rod = cyl(m3d, 0.07, -0.9, 0.9).rotate([0, 90, 0])
        m = s + rod
        prims = [{"kind": "cylinder", "params": {"point": [0, 0, 0], "axis": [1.0, 0, 0], "radius": 0.07}},
                 P_plane([0.9, 0, 0], [1, 0, 0]), P_plane([-0.9, 0, 0], [-1, 0, 0])]
    else:
        raise ValueError(name)
    return m, prims


def _surface_dist(pr, C):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import region_partial as RP
    return RP.surface_eval(pr["kind"], {k: (np.asarray(v) if isinstance(v, list) else v)
                                        for k, v in pr["params"].items()}, C)


def make(name: str, edge_div: float, seed: int = SEED):
    global EDGE
    m3d = _m3d()
    EDGE = None
    m, prims = build(name, m3d)
    bb = m.bounding_box()
    EDGE = float(np.linalg.norm(np.asarray(bb[3:]) - np.asarray(bb[:3]))) / edge_div
    m, prims = build(name, m3d)
    lo, hi = [np.asarray(x) for x in m.bounding_box()[:3]], None
    bb = m.bounding_box()
    diag = float(np.linalg.norm(np.asarray(bb[3:]) - np.asarray(bb[:3])))
    m = m.refine_to_length(diag / edge_div)
    mm = m.to_mesh()
    V = np.asarray(mm.vert_properties, float)[:, :3]
    F = np.asarray(mm.tri_verts, np.int64)
    C = V[F].mean(1)
    cr = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    A = 0.5 * np.linalg.norm(cr, axis=1)
    Nf = cr / np.maximum(2 * A, 1e-30)[:, None]
    tol = 1e-5 * diag + 0.002 * diag * 0  # the refined mesh is exact on planes; chords on curved surfaces:
    lab = np.full(len(F), -1)
    best = np.full(len(F), np.inf)
    for i, pr in enumerate(prims):
        d, sn = _surface_dist(pr, C)
        dv = np.abs(_surface_dist(pr, V[F].reshape(-1, 3))[0]).reshape(-1, 3).max(1)
        chord = 2e-3 * diag if pr["kind"] != "plane" else 1e-5 * diag
        ok = (dv <= chord) & (np.abs((Nf * sn).sum(1)) > 0.95)
        if pr["kind"] == "plane":   # a plane primitive is bounded by its box / cap: the face must be near the shape
            ok &= np.abs(d) <= tol + chord
        better = ok & (np.abs(d) < best)
        lab[better] = i
        best[better] = np.abs(d)[better]
    e = np.linalg.norm(V[F[:, [1, 2, 0]]] - V[F], axis=2)
    h = float(np.median(e))
    # vertex normals (area weighted) and Gaussian noise along them
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], cr)
    vn /= np.maximum(np.linalg.norm(vn, axis=1), 1e-30)[:, None]
    rng = np.random.default_rng(seed)
    Vn = V + vn * rng.normal(0.0, NOISE_SIGMA_H * h, len(V))[:, None]
    atot = float(A.sum())
    prow = []
    for i, pr in enumerate(prims):
        fa = np.nonzero(lab == i)[0]
        prow.append({"id": i, **pr, "faces": int(len(fa)), "area_share": float(A[fa].sum() / atot)})
    truth = {"name": name, "h": h, "diag": diag, "noise_sigma_h": NOISE_SIGMA_H, "faces": int(len(F)),
             "primitives": prow, "face_label": lab.tolist()}
    return Vn, F, truth


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--names", default=",".join(NAMES))
    ap.add_argument("--edge-div", type=float, default=110.0)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    for n in a.names.split(","):
        V, F, truth = make(n, a.edge_div)
        with open(a.out / f"{n}.obj", "w") as f:
            f.write("".join(f"v {x:.9g} {y:.9g} {z:.9g}\n" for x, y, z in V))
            f.write("".join(f"f {i + 1} {j + 1} {k + 1}\n" for i, j, k in F))
        (a.out / f"{n}.truth.json").write_text(json.dumps(truth))
        print(n, len(F), "faces", [(p["kind"], p["faces"]) for p in truth["primitives"]])
    return 0


if __name__ == "__main__":
    sys.exit(main())
