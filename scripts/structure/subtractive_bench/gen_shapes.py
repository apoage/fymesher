"""FYM-FS7 ground truth: 20 parts with SUBTRACTIVE features, built with manifold3d (exact booleans) WITHOUT any term code.

Each shape = a host solid minus cut solids; the ground truth (host + list of cuts with their parameters) is written next
to the mesh. Three variants per shape: clean (exact boolean, refined to edge <= diag / REFINE_DIV), noise (clean +
0.2 % of the diagonal Gaussian displacement along the vertex normal, seeded), voxel (`fymesher voxel` of clean, made by
run_bench.py with the CLI).

    python gen_shapes.py OUT_DIR            (needs manifold3d + numpy; writes OUT_DIR/<name>_{clean,noise}.obj + gt.json)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REFINE_DIV = 60.0
NOISE_FRAC = 0.002
SEG = 128          # circular segments of the GT cylinders / spheres (a CAD-like tessellation)


def _m3d():
    import manifold3d as m
    return m


def box(c, size):
    m = _m3d()
    return m.Manifold.cube(list(map(float, size)), True).translate(list(map(float, c)))


def cyl_z(cx, cy, r, z0, z1):
    m = _m3d()
    return m.Manifold.cylinder(float(z1 - z0), float(r), -1.0, SEG, False).translate([float(cx), float(cy), float(z0)])


def cyl_x(cy, cz, r, x0, x1):
    m = _m3d()
    c = m.Manifold.cylinder(float(x1 - x0), float(r), -1.0, SEG, False)   # along +z from 0
    return c.rotate([0.0, 90.0, 0.0]).translate([float(x0), float(cy), float(cz)])   # +z -> +x


def sphere(c, r):
    m = _m3d()
    return m.Manifold.sphere(float(r), SEG).translate(list(map(float, c)))


def hull(points):
    m = _m3d()
    return m.Manifold.hull_points([list(map(float, p)) for p in points])


def _hole(c, axis, r, depth=None):
    return {"kind": "hole", "center": list(map(float, c)), "axis": list(map(float, axis)), "r": float(r),
            "through": depth is None, "depth": None if depth is None else float(depth)}


def shapes() -> dict[str, tuple]:
    """name -> (manifold, gt dict). GT 'center' of a hole / pocket = the centre of its rim on the host surface."""
    S: dict[str, tuple] = {}
    Z = [0, 0, 1]
    # ---- plates with through holes (host box 2 x 1 x 0.2)
    plate = box([0, 0, 0], [2, 1, 0.2])
    hp = {"family": "box", "size": [2, 1, 0.2]}

    def plate_with(cs, r):
        acc = plate
        for x, y in cs:
            acc = acc - cyl_z(x, y, r, -0.3, 0.3)
        return acc, {"host": hp, "cuts": [_hole([x, y, 0.1], Z, r) for x, y in cs]}
    S["plate_h1"] = plate_with([(0, 0)], 0.15)
    S["plate_h4"] = plate_with([(sx * 0.6, sy * 0.25) for sx in (-1, 1) for sy in (-1, 1)], 0.1)
    S["plate_h9"] = plate_with([(x, y) for x in (-0.6, 0, 0.6) for y in (-0.28, 0, 0.28)], 0.07)
    # ---- blind holes (plate 2 x 1 x 0.3, depth 0.15)
    pl3 = box([0, 0, 0], [2, 1, 0.3])
    acc = pl3
    cs = [(sx * 0.55, sy * 0.25) for sx in (-1, 1) for sy in (-1, 1)]
    for x, y in cs:
        acc = acc - cyl_z(x, y, 0.1, 0.0, 0.3)
    S["plate_blind4"] = (acc, {"host": {"family": "box", "size": [2, 1, 0.3]},
                               "cuts": [_hole([x, y, 0.15], Z, 0.1, 0.15) for x, y in cs]})
    # ---- pockets and slots
    blk = box([0, 0, 0], [1.2, 0.8, 0.5])
    S["block_pocket"] = (blk - box([0, 0, 0.25], [0.6, 0.4, 0.5]),
                         {"host": {"family": "box", "size": [1.2, 0.8, 0.5]},
                          "cuts": [{"kind": "pocket", "center": [0, 0, 0.25], "size": [0.6, 0.4], "depth": 0.25,
                                    "through": False, "axis": Z}]})
    rot = 30.0
    S["block_pocket_rot"] = ((blk - box([0, 0, 0.25], [0.6, 0.4, 0.5])).rotate([0.0, 0.0, rot]),
                             {"host": {"family": "box", "size": [1.2, 0.8, 0.5], "rot_z_deg": rot},
                              "cuts": [{"kind": "pocket", "center": [0, 0, 0.25], "size": [0.6, 0.4], "depth": 0.25,
                                        "through": False, "axis": Z}]})
    S["slot_through"] = (plate - box([0, 0, 0], [1.0, 0.2, 0.6]),
                         {"host": hp, "cuts": [{"kind": "pocket", "center": [0, 0, 0.1], "size": [1.0, 0.2],
                                                "depth": None, "through": True, "axis": Z}]})
    b2 = box([0, 0, 0], [1.6, 0.8, 0.4])
    S["slot_blind"] = (b2 - box([0, 0, 0.2], [1.2, 0.16, 0.4]),
                       {"host": {"family": "box", "size": [1.6, 0.8, 0.4]},
                        "cuts": [{"kind": "pocket", "center": [0, 0, 0.2], "size": [1.2, 0.16], "depth": 0.2,
                                  "through": False, "axis": Z}]})
    # ---- counterbores
    b3 = box([0, 0, 0], [1, 1, 0.5])
    S["counterbore"] = (b3 - cyl_z(0, 0, 0.1, -0.4, 0.4) - cyl_z(0, 0, 0.2, 0.1, 0.4),
                        {"host": {"family": "box", "size": [1, 1, 0.5]},
                         "cuts": [{"kind": "counterbore", "center": [0, 0, 0.25], "axis": Z, "r": 0.1, "r_bore": 0.2,
                                   "bore_depth": 0.15, "through": True, "depth": None}]})
    pl4 = box([0, 0, 0], [2, 1, 0.4])
    acc = pl4
    for x in (-0.5, 0.5):
        acc = acc - cyl_z(x, 0, 0.08, -0.4, 0.4) - cyl_z(x, 0, 0.16, 0.08, 0.4)
    S["counterbore2"] = (acc, {"host": {"family": "box", "size": [2, 1, 0.4]},
                               "cuts": [{"kind": "counterbore", "center": [x, 0, 0.2], "axis": Z, "r": 0.08,
                                         "r_bore": 0.16, "bore_depth": 0.12, "through": True, "depth": None}
                                        for x in (-0.5, 0.5)]})
    # ---- dimples (sphere centre above the top face)
    S["dimple1"] = (b3 - sphere([0, 0, 0.35], 0.25),
                    {"host": {"family": "box", "size": [1, 1, 0.5]},
                     "cuts": [{"kind": "dimple", "center": [0, 0, 0.35], "r": 0.25, "depth": 0.15}]})
    pl5 = box([0, 0, 0], [1.6, 1.6, 0.4])
    acc = pl5
    ds = [(x, y) for x in (-0.5, 0, 0.5) for y in (-0.5, 0, 0.5)]
    for x, y in ds:
        acc = acc - sphere([x, y, 0.25], 0.15)
    S["dimple_array"] = (acc, {"host": {"family": "box", "size": [1.6, 1.6, 0.4]},
                               "cuts": [{"kind": "dimple", "center": [x, y, 0.25], "r": 0.15, "depth": 0.1}
                                        for x, y in ds]})
    # ---- L bracket with holes in both legs (host = union of two boxes: an L extrusion along y)
    base = box([0, 0, 0.075], [1.2, 0.8, 0.15])
    wall = box([-0.525, 0, 0.475], [0.15, 0.8, 0.65])
    acc = base + wall
    for y in (-0.2, 0.2):
        acc = acc - cyl_z(0.25, y, 0.07, -0.2, 0.4)
        acc = acc - cyl_x(y, 0.5, 0.07, -0.8, -0.2)
    S["lbracket_h"] = (acc, {"host": {"family": "extrusion", "note": "L of base 1.2x0.8x0.15 + wall 0.15x0.8x0.8"},
                             "cuts": [_hole([0.25, y, 0.15], Z, 0.07) for y in (-0.2, 0.2)]
                             + [_hole([-0.45, y, 0.5], [1, 0, 0], 0.07) for y in (-0.2, 0.2)]})
    # ---- flange: disc minus a centre bore and a ring of 6 bolt holes
    acc = cyl_z(0, 0, 0.8, -0.1, 0.1) - cyl_z(0, 0, 0.25, -0.3, 0.3)
    hs = [(0.55 * math.cos(k * math.pi / 3), 0.55 * math.sin(k * math.pi / 3)) for k in range(6)]
    for x, y in hs:
        acc = acc - cyl_z(x, y, 0.08, -0.3, 0.3)
    S["flange6"] = (acc, {"host": {"family": "cylinder", "r": 0.8, "length": 0.2},
                          "cuts": [_hole([0, 0, 0.1], Z, 0.25)] + [_hole([x, y, 0.1], Z, 0.08) for x, y in hs]})
    # ---- tubes
    S["tube"] = (cyl_z(0, 0, 0.5, -0.75, 0.75) - cyl_z(0, 0, 0.35, -1, 1),
                 {"host": {"family": "cylinder", "r": 0.5, "length": 1.5}, "cuts": [_hole([0, 0, 0.75], Z, 0.35)]})
    S["tube_thick"] = (cyl_z(0, 0, 0.5, -0.3, 0.3) - cyl_z(0, 0, 0.2, -1, 1),
                       {"host": {"family": "cylinder", "r": 0.5, "length": 0.6}, "cuts": [_hole([0, 0, 0.3], Z, 0.2)]})
    # ---- wedge cuts: chamfer (one plane) and V-groove (two planes)
    b4 = box([0, 0, 0], [1, 0.8, 0.6])
    ch = 0.2   # 45 deg chamfer of the +x +z edge (along y), leg 0.2
    wedge = hull([[0.5 - ch, y, 0.3 + 1e-3] for y in (-0.5, 0.5)] + [[0.5 + 1e-3, y, 0.3 - ch] for y in (-0.5, 0.5)]
                 + [[0.6, y, 0.4] for y in (-0.5, 0.5)])
    S["chamfer_block"] = (b4 - wedge, {"host": {"family": "box", "size": [1, 0.8, 0.6]},
                                       "cuts": [{"kind": "wedge", "planes": 1, "leg": ch, "axis": [0, 1, 0],
                                                 "center": [0.5 - ch / 2, 0, 0.3 - ch / 2]}]})
    b5 = box([0, 0, 0], [1, 1, 0.6])
    c4 = 0.15
    acc = b5
    cs4 = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            w = hull([[sx * (0.5 - c4), sy * 0.5 + sy * 1e-3, z] for z in (-0.4, 0.4)]
                     + [[sx * 0.5 + sx * 1e-3, sy * (0.5 - c4), z] for z in (-0.4, 0.4)]
                     + [[sx * 0.6, sy * 0.6, z] for z in (-0.4, 0.4)])
            acc = acc - w
            cs4.append({"kind": "wedge", "planes": 1, "leg": c4, "axis": [0, 0, 1],
                        "center": [sx * (0.5 - c4 / 2), sy * (0.5 - c4 / 2), 0]})
    S["chamfer4"] = (acc, {"host": {"family": "box", "size": [1, 1, 0.6]}, "cuts": cs4})
    b6 = box([0, 0, 0], [1.2, 1, 0.5])
    gw, gd = 0.3, 0.15   # V-groove along y across the top: width 0.3 at the top, depth 0.15
    wedge = hull([[-gw / 2, y, 0.25] for y in (-0.6, 0.6)] + [[gw / 2, y, 0.25] for y in (-0.6, 0.6)]
                 + [[0, y, 0.25 - gd] for y in (-0.6, 0.6)] + [[-gw, y, 0.25 + gd] for y in (-0.6, 0.6)]
                 + [[gw, y, 0.25 + gd] for y in (-0.6, 0.6)])
    S["vgroove"] = (b6 - wedge, {"host": {"family": "box", "size": [1.2, 1, 0.5]},
                                 "cuts": [{"kind": "wedge", "planes": 2, "width": gw, "depth": gd, "axis": [0, 1, 0],
                                           "center": [0, 0, 0.25 - gd / 2]}]})
    # ---- holes on two axes of one block
    b7 = box([0, 0, 0], [1.2, 0.6, 0.6])
    S["cross_holes"] = (b7 - cyl_x(0, 0, 0.12, -1, -0.1) - cyl_z(0.35, 0, 0.1, -0.5, 0.5),
                        {"host": {"family": "box", "size": [1.2, 0.6, 0.6]},
                         "cuts": [_hole([-0.6, 0, 0], [1, 0, 0], 0.12, 0.5), _hole([0.35, 0, 0.3], Z, 0.1)]})
    assert len(S) == 20, len(S)
    return S


def mesh_of(man) -> tuple[np.ndarray, np.ndarray]:
    mm = man.to_mesh()
    return np.asarray(mm.vert_properties, float)[:, :3], np.asarray(mm.tri_verts, np.int64)


def vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], n)
    return vn / np.maximum(np.linalg.norm(vn, axis=1), 1e-30)[:, None]


def save_obj(path: Path, V: np.ndarray, F: np.ndarray) -> None:
    with open(path, "w") as f:
        f.write("".join(f"v {x:.7f} {y:.7f} {z:.7f}\n" for x, y, z in V))
        f.write("".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in F))


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    gt = {}
    for name, (man, g) in shapes().items():
        V, F = mesh_of(man)
        diag = float(np.linalg.norm(V.max(0) - V.min(0)))
        man = man.refine_to_length(diag / REFINE_DIV)
        V, F = mesh_of(man)
        save_obj(out / f"{name}_clean.obj", V, F)
        rng = np.random.default_rng(sum(map(ord, name)))
        Vn = V + vertex_normals(V, F) * rng.normal(0.0, NOISE_FRAC * diag, (len(V), 1))
        save_obj(out / f"{name}_noise.obj", Vn, F)
        gt[name] = {**g, "tris_clean": int(len(F)), "genus": int(man.genus()), "diag": diag}
    (out / "gt.json").write_text(json.dumps(gt, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
