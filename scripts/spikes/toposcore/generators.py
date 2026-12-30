"""Synthetic good/bad by-construction meshes and single-defect perturbations for Part C(a) & C(b)."""
from __future__ import annotations

import json
import math
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from skimage.measure import marching_cubes
import trimesh

from .mesh_io import PolyMeshData, make_poly_mesh, save_poly_obj


# ----------------------------------------------------------------------------
# Clean analytic quad meshes
# ----------------------------------------------------------------------------


def make_quad_cube(k: int = 8) -> PolyMeshData:
    """Subdivided pure-quad cube (6*k*k quads, 8 v3 corners, 6 base-complex patches)."""
    verts: list[list[float]] = []
    vmap: dict[tuple[int, int, int], int] = {}
    faces: list[list[int]] = []

    def gid(x: float, y: float, z: float) -> int:
        key = (int(round(x * 1e6)), int(round(y * 1e6)), int(round(z * 1e6)))
        if key not in vmap:
            vmap[key] = len(verts)
            verts.append([x, y, z])
        return vmap[key]

    def add_side(fn) -> None:
        for i in range(k):
            for j in range(k):
                u0, u1 = -1.0 + 2.0 * i / k, -1.0 + 2.0 * (i + 1) / k
                v0, v1 = -1.0 + 2.0 * j / k, -1.0 + 2.0 * (j + 1) / k
                faces.append([gid(*fn(u0, v0)), gid(*fn(u1, v0)), gid(*fn(u1, v1)), gid(*fn(u0, v1))])

    add_side(lambda u, v: (u, v, 1.0))
    add_side(lambda u, v: (u, -v, -1.0))
    add_side(lambda u, v: (1.0, u, v))
    add_side(lambda u, v: (-1.0, -u, v))
    add_side(lambda u, v: (u, 1.0, -v))
    add_side(lambda u, v: (u, -1.0, v))
    return make_poly_mesh(np.asarray(verts, dtype=np.float64), faces, weld=False)


def make_quadsphere(k: int = 10, radius: float = 1.0) -> PolyMeshData:
    """Equal-angle cube-projected quadsphere (6*k*k quads, 8 v3 poles, zero high-valence stars)."""
    cube = make_quad_cube(k=k)
    # Equal-angle cube-to-sphere projection (avoids corner compression)
    V = np.tan(cube.V * (math.pi / 4.0))
    V = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12) * radius
    return make_poly_mesh(V, cube.faces, weld=False)


def make_uv_sphere(n_u: int = 32, n_v: int = 18, radius: float = 1.0) -> PolyMeshData:
    """UV sphere with two valence-n_u pole stars (classic bad-by-construction star topology)."""
    verts: list[list[float]] = [[0.0, 0.0, radius], [0.0, 0.0, -radius]]  # 0=north, 1=south
    for j in range(1, n_v):
        phi = math.pi * j / n_v
        sp, cp = math.sin(phi), math.cos(phi)
        for i in range(n_u):
            th = 2.0 * math.pi * i / n_u
            verts.append([radius * sp * math.cos(th), radius * sp * math.sin(th), radius * cp])

    def ring_v(j: int, i: int) -> int:
        return 2 + (j - 1) * n_u + (i % n_u)

    faces: list[list[int]] = []
    # North pole triangle fan (star of valence n_u)
    for i in range(n_u):
        faces.append([0, ring_v(1, i), ring_v(1, i + 1)])
    # Middle quad bands
    for j in range(1, n_v - 1):
        for i in range(n_u):
            faces.append([ring_v(j, i), ring_v(j + 1, i), ring_v(j + 1, i + 1), ring_v(j, i + 1)])
    # South pole triangle fan (star of valence n_u)
    for i in range(n_u):
        faces.append([1, ring_v(n_v - 1, i + 1), ring_v(n_v - 1, i)])
    return make_poly_mesh(np.asarray(verts, dtype=np.float64), faces, weld=False)


def make_quad_torus(
    n_u: int = 32,
    n_v: int = 16,
    R: float = 1.0,
    r: float = 0.32,
    dehn_twist: int = 0,
    twist_axis: str = "major",
) -> PolyMeshData:
    """Pure-quad torus (0 poles, 1 patch); dehn_twist != 0 wraps loops into a seamless global spiral.

    twist_axis='major': twists u-loops into a spiral (minor v-cross-sections stay closed).
    twist_axis='minor': twists minor v-cross-section rings into a spiral around the tube!
    """
    verts: list[list[float]] = []
    for i in range(n_u):
        for j in range(n_v):
            if twist_axis == "minor":
                u = 2.0 * math.pi * (i + dehn_twist * (j / n_v)) / n_u
                v = 2.0 * math.pi * j / n_v
            else:
                u = 2.0 * math.pi * i / n_u
                v = 2.0 * math.pi * (j + dehn_twist * (i / n_u)) / n_v
            cu, su = math.cos(u), math.sin(u)
            cv, sv = math.cos(v), math.sin(v)
            verts.append([(R + r * cv) * cu, (R + r * cv) * su, r * sv])

    faces: list[list[int]] = []
    for i in range(n_u):
        i_next = (i + 1) % n_u
        for j in range(n_v):
            j_next = (j + 1) % n_v
            if twist_axis == "minor":
                if j < n_v - 1:
                    a = i * n_v + j
                    b = i_next * n_v + j
                    c = i_next * n_v + j_next
                    d = i * n_v + j_next
                else:
                    i_w = (i + dehn_twist) % n_u
                    i_wn = (i_next + dehn_twist) % n_u
                    a = i * n_v + j
                    b = i_next * n_v + j
                    c = i_wn * n_v + 0
                    d = i_w * n_v + 0
            else:
                if i < n_u - 1:
                    a = i * n_v + j
                    b = i_next * n_v + j
                    c = i_next * n_v + j_next
                    d = i * n_v + j_next
                else:
                    j_wrap = (j + dehn_twist) % n_v
                    j_wrap_next = (j_next + dehn_twist) % n_v
                    a = i * n_v + j
                    b = 0 * n_v + j_wrap
                    c = 0 * n_v + j_wrap_next
                    d = i * n_v + j_next
            faces.append([a, b, c, d])
    return make_poly_mesh(np.asarray(verts, dtype=np.float64), faces, weld=False)


def make_capped_cylinder(
    m: int = 4,
    n_h: int = 10,
    radius: float = 0.4,
    height: float = 1.4,
    inset_cap: bool = True,
    polar_fan: bool = False,
) -> PolyMeshData:
    """Closed 3D cylinder comparing 3 classic cap topologies (TOPOLOGY_RULES_v01):
      - inset_cap=True : FILL_CYL_CAP_INSET_GRID (4 v3 poles inset 1 ring onto flat cap, rim all v4!)
      - inset_cap=False: FILL_CYL_CAP_GRID       (4 v3 poles sit directly ON the sharp 90-deg rim!)
      - polar_fan=True : FILL_CYL_CAP_POLAR_WARNING (1 valence-4m star on each cap center!)
    All 3 share the exact same 4m-edge circular cylinder wall and sharp 90-deg rims!
    """
    n_u = 4 * m
    verts: list[list[float]] = []
    faces: list[list[int]] = []

    def add_v(x: float, y: float, z: float) -> int:
        idx = len(verts)
        verts.append([x, y, z])
        return idx

    # Wall rings: j = 0 (bottom, -H/2) .. n_h (top, +H/2)
    # Parameterize square perimeter cleanly so rim vertex i maps around the circle
    ring_ids: list[list[int]] = []
    for j in range(n_h + 1):
        z = -0.5 * height + height * (j / n_h)
        row = []
        for i in range(n_u):
            # Map square perimeter index i -> angle matching corners at i = 0, m, 2m, 3m
            side = i // m
            t = (i % m) / m
            sx, sy = (
                (-1.0 + 2.0 * t, -1.0) if side == 0 else
                (1.0, -1.0 + 2.0 * t) if side == 1 else
                (1.0 - 2.0 * t, 1.0) if side == 2 else
                (-1.0, 1.0 - 2.0 * t)
            )
            r_sq = math.hypot(sx, sy)
            row.append(add_v(radius * sx / r_sq, radius * sy / r_sq, z))
        ring_ids.append(row)

    for j in range(n_h):
        for i in range(n_u):
            i2 = (i + 1) % n_u
            faces.append([ring_ids[j][i], ring_ids[j][i2], ring_ids[j + 1][i2], ring_ids[j + 1][i]])

    def _cap_grid(rim: list[int], z_val: float, flip: bool) -> None:
        if polar_fan:
            c_idx = add_v(0.0, 0.0, z_val)
            for i in range(n_u):
                i2 = (i + 1) % n_u
                tri = [rim[i], rim[i2], c_idx]
                faces.append(list(reversed(tri)) if flip else tri)
            return

        # Optional 1 concentric inset ring (moves all 4 v3 corners off the sharp rim onto the flat cap!)
        outer = rim
        if inset_cap:
            inner_rim = []
            for vi in rim:
                px, py, _ = verts[vi]
                inner_rim.append(add_v(0.75 * px, 0.75 * py, z_val))
            for i in range(n_u):
                i2 = (i + 1) % n_u
                q = [outer[i], outer[i2], inner_rim[i2], inner_rim[i]]
                faces.append(list(reversed(q)) if flip else q)
            outer = inner_rim
            cap_scale = 0.75
        else:
            cap_scale = 1.0

        # Build (m+1) x (m+1) interior grid attached to `outer` (length 4m)
        grid = [[-1] * (m + 1) for _ in range(m + 1)]
        for t in range(m):
            grid[0][t] = outer[t]  # bottom: y=-1, x: -1->1
            grid[t][m] = outer[m + t]  # right: x=1, y: -1->1
            grid[m][m - t] = outer[2 * m + t]  # top: y=1, x: 1->-1
            grid[m - t][0] = outer[3 * m + t]  # left: x=-1, y: 1->-1
        for gy in range(1, m):
            for gx in range(1, m):
                sx = -1.0 + 2.0 * gx / m
                sy = -1.0 + 2.0 * gy / m
                # Smooth elliptical-disk mapping of [-1, 1]^2 -> unit disk
                dx = sx * math.sqrt(max(0.0, 1.0 - 0.5 * sy * sy))
                dy = sy * math.sqrt(max(0.0, 1.0 - 0.5 * sx * sx))
                grid[gy][gx] = add_v(radius * cap_scale * dx, radius * cap_scale * dy, z_val)
        for gy in range(m):
            for gx in range(m):
                q = [grid[gy][gx], grid[gy][gx + 1], grid[gy + 1][gx + 1], grid[gy + 1][gx]]
                faces.append(list(reversed(q)) if flip else q)

    _cap_grid(ring_ids[-1], 0.5 * height, flip=False)
    _cap_grid(ring_ids[0], -0.5 * height, flip=True)
    return make_poly_mesh(np.asarray(verts, dtype=np.float64), faces, weld=False)


def make_open_cylinder_rotated(n_u: int = 24, n_v: int = 16, rotate_45: bool = False) -> PolyMeshData:
    """Smooth open quad cylinder: either curvature-aligned (0 deg) or 45-deg diagonal diamond grid."""
    R = 0.4
    H = 2.0
    if not rotate_45:
        verts = []
        for j in range(n_v + 1):
            z = -0.5 * H + H * j / n_v
            for i in range(n_u):
                th = 2.0 * math.pi * i / n_u
                verts.append([R * math.cos(th), R * math.sin(th), z])
        faces = []
        for j in range(n_v):
            for i in range(n_u):
                i2 = (i + 1) % n_u
                faces.append([j * n_u + i, j * n_u + i2, (j + 1) * n_u + i2, (j + 1) * n_u + i])
        return make_poly_mesh(np.asarray(verts, dtype=np.float64), faces, weld=False)

    # 45-deg diamond grid on cylinder: staggered vertices at (u + 0.5*j), faces connect (j,i)-(j+1,i)-(j+2,i)-(j+1,i-1)
    # Zero interior poles, pure quads, every edge runs at ~45 deg to principal curvature!
    n_rings = 2 * n_v + 1
    verts = []
    for j in range(n_rings):
        z = -0.5 * H + H * j / (n_rings - 1)
        shift = 0.5 if (j % 2 == 1) else 0.0
        for i in range(n_u):
            th = 2.0 * math.pi * (i + shift) / n_u
            verts.append([R * math.cos(th), R * math.sin(th), z])
    faces = []
    for j in range(0, n_rings - 2):
        even = (j % 2 == 0)
        for i in range(n_u):
            if even:
                # bottom=(j, i), right=(j+1, i), top=(j+2, i), left=(j+1, (i-1)%n_u)
                a = j * n_u + i
                b = (j + 1) * n_u + i
                c = (j + 2) * n_u + i
                d = (j + 1) * n_u + ((i - 1) % n_u)
            else:
                # bottom=(j, i), right=(j+1, (i+1)%n_u), top=(j+2, i), left=(j+1, i)
                a = j * n_u + i
                b = (j + 1) * n_u + ((i + 1) % n_u)
                c = (j + 2) * n_u + i
                d = (j + 1) * n_u + i
            faces.append([a, b, c, d])
    return make_poly_mesh(np.asarray(verts, dtype=np.float64), faces, weld=False)


# ----------------------------------------------------------------------------
# Bad-by-construction degradations of ANY input/reference mesh
# ----------------------------------------------------------------------------


def degrade_triangulate_and_decimate(
    ref_mesh: PolyMeshData,
    fymesher_bin: str | Path,
    target_tris: int | None = None,
) -> PolyMeshData:
    """Triangulate a good mesh and QEM-decimate to equal (or 90%) triangle-equivalent budget."""
    V, T = ref_mesh.to_tri_arrays()
    if target_tris is None:
        target_tris = max(20, int(0.90 * len(T)))
    with tempfile.TemporaryDirectory(prefix="topo_dec_") as td:
        in_p = Path(td) / "in.obj"
        out_p = Path(td) / "out.obj"
        save_poly_obj(in_p, V, T)
        r = subprocess.run(
            [str(fymesher_bin), "decimate", str(in_p), "-o", str(out_p), "--target-faces", str(target_tris)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if r.returncode != 0 or not out_p.exists():
            # Fallback to raw triangulated mesh if tiny
            return make_poly_mesh(V, T, weld=True)
        from .mesh_io import load_poly_mesh
        return load_poly_mesh(out_p, weld=True)


def degrade_marching_cubes_quad(
    ref_mesh: PolyMeshData,
    grid_res: int = 36,
) -> PolyMeshData:
    """Voxelize closed mesh via signed distance -> Marching Cubes -> greedy adjacent-tri quad pairing."""
    V, T = ref_mesh.to_tri_arrays()
    tm = trimesh.Trimesh(vertices=V, faces=T, process=False)
    bmin = V.min(axis=0)
    bmax = V.max(axis=0)
    span = bmax - bmin
    pad = 0.12 * float(np.max(span))
    lo = bmin - pad
    hi = bmax + pad
    size = hi - lo
    step = float(np.max(size)) / grid_res
    nx = max(6, int(math.ceil(size[0] / step)) + 1)
    ny = max(6, int(math.ceil(size[1] / step)) + 1)
    nz = max(6, int(math.ceil(size[2] / step)) + 1)

    xs = lo[0] + np.arange(nx) * step
    ys = lo[1] + np.arange(ny) * step
    zs = lo[2] + np.arange(nz) * step
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    # Fast signed distance via libigl winding number + point-mesh distance
    import igl
    wn = igl.fast_winding_number(V, T.astype(np.int64), pts)
    inside = wn > 0.5
    d_surf, _, _ = igl.point_mesh_squared_distance(pts, V, T.astype(np.int64))
    sdf = np.sqrt(np.maximum(d_surf, 0.0)) * np.where(inside, -1.0, 1.0)
    vol = sdf.reshape(nx, ny, nz)

    mc_v, mc_f, _, _ = marching_cubes(vol, level=0.0, spacing=(step, step, step))
    mc_v = mc_v + lo[None, :]

    # Greedy adjacent-triangle quad pairing (mimics naive MC quadrangulation)
    edge_tris: dict[tuple[int, int], list[int]] = {}
    for ti, f in enumerate(mc_f):
        a, b, c = int(f[0]), int(f[1]), int(f[2])
        for u, v in ((a, b), (b, c), (c, a)):
            ek = (u, v) if u < v else (v, u)
            edge_tris.setdefault(ek, []).append(ti)

    # Compute face normals
    v0, v1, v2 = mc_v[mc_f[:, 0]], mc_v[mc_f[:, 1]], mc_v[mc_f[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-15)

    # Candidate pairs sorted by coplanarity + quad orthogonality
    cands: list[tuple[float, int, int, list[int]]] = []
    for (u, v), fl in edge_tris.items():
        if len(fl) != 2:
            continue
        t1, t2 = fl[0], fl[1]
        ndot = float(np.dot(fn[t1], fn[t2]))
        if ndot < 0.5:
            continue
        f1 = [int(x) for x in mc_f[t1]]
        f2 = [int(x) for x in mc_f[t2]]
        # Find opposite vertices w1, w2 and preserve CCW winding of t1
        idx_u = f1.index(u)
        if f1[(idx_u + 1) % 3] == v:
            w1 = f1[(idx_u + 2) % 3]
            w2 = [x for x in f2 if x != u and x != v][0]
            quad = [u, w2, v, w1]
        else:
            w1 = f1[(idx_u + 1) % 3]
            w2 = [x for x in f2 if x != u and x != v][0]
            quad = [v, w2, u, w1]
        # Score by normal agreement + diagonal length ratio
        d_uv = float(np.linalg.norm(mc_v[u] - mc_v[v]))
        d_w = float(np.linalg.norm(mc_v[w1] - mc_v[w2]))
        if min(d_uv, d_w) < 1e-12:
            continue
        ratio = min(d_uv, d_w) / max(d_uv, d_w)
        cands.append((ndot * ratio, t1, t2, quad))

    cands.sort(key=lambda x: x[0], reverse=True)
    used = np.zeros(len(mc_f), dtype=bool)
    out_faces: list[list[int]] = []
    for _, t1, t2, quad in cands:
        if used[t1] or used[t2]:
            continue
        used[t1] = True
        used[t2] = True
        out_faces.append(quad)
    for ti in range(len(mc_f)):
        if not used[ti]:
            out_faces.append([int(x) for x in mc_f[ti]])
    return make_poly_mesh(mc_v, out_faces, weld=True)


def degrade_random_edge_flips(
    ref_mesh: PolyMeshData,
    flip_fraction: float = 0.25,
    seed: int = 7,
) -> PolyMeshData:
    """Randomly apply local quad edge-rotations / diagonal re-pairings on a pure-quad mesh.

    For each selected interior edge shared by two quads [a, b, c, d] and [b, a, e, f]:
    rotates the shared edge (a, b) inside the 6-gon [a, f, e, b, c, d] to (f, c) or (e, d),
    preserving pure-quad manifoldness while breaking loops, creating 3-5 pole pairs, and skewing flow!
    """
    rng = np.random.default_rng(seed)
    faces = [list(f) for f in ref_mesh.faces]
    V = ref_mesh.V.copy()

    # Build mutable edge -> [f1, f2]
    n_target = max(1, int(flip_fraction * len(faces)))
    # Collect interior quad-quad edges in shuffled order
    edge_map: dict[tuple[int, int], list[int]] = {}
    for fi, f in enumerate(faces):
        if len(f) != 4:
            continue
        for i in range(4):
            a, b = f[i], f[(i + 1) % 4]
            ek = (a, b) if a < b else (b, a)
            edge_map.setdefault(ek, []).append(fi)

    interior_edges = [ek for ek, fl in edge_map.items() if len(fl) == 2]
    rng.shuffle(interior_edges)

    touched_faces: set[int] = set()
    used_edges = set(edge_map.keys())
    flipped = 0

    for a, b in interior_edges:
        if flipped >= n_target:
            break
        fl = edge_map[(a, b)]
        f1_i, f2_i = fl[0], fl[1]
        if f1_i in touched_faces or f2_i in touched_faces:
            continue
        f1, f2 = faces[f1_i], faces[f2_i]
        # Align f1 so directed edge (a -> b) is at (0 -> 1): f1 = [a, b, c, d]
        ia = f1.index(a)
        if f1[(ia + 1) % 4] == b:
            c, d = f1[(ia + 2) % 4], f1[(ia + 3) % 4]
            # f2 must contain (b -> a): f2 = [b, a, e, g]
            ib2 = f2.index(b)
            if f2[(ib2 + 1) % 4] != a:
                continue
            e, g = f2[(ib2 + 2) % 4], f2[(ib2 + 3) % 4]
        else:
            # f1 has (b -> a); swap roles
            ib = f1.index(b)
            if f1[(ib + 1) % 4] != a:
                continue
            c, d = f1[(ib + 2) % 4], f1[(ib + 3) % 4]
            ia2 = f2.index(a)
            if f2[(ia2 + 1) % 4] != b:
                continue
            e, g = f2[(ia2 + 2) % 4], f2[(ia2 + 3) % 4]
            a, b = b, a

        # 6-gon boundary is [a, e, g, b, c, d]; ensure 6 distinct vertices
        hex_v = [a, e, g, b, c, d]
        if len(set(hex_v)) != 6:
            continue
        # Rotate diagonal from (a, b) -> (e, c) (CW) or (g, d) (CCW)
        if rng.random() < 0.5:
            new_e = (e, c) if e < c else (c, e)
            q1, q2 = [a, e, c, d], [e, g, b, c]
        else:
            new_e = (g, d) if g < d else (d, g)
            q1, q2 = [a, e, g, d], [g, b, c, d]
        if new_e in used_edges:
            continue
        faces[f1_i] = q1
        faces[f2_i] = q2
        touched_faces.add(f1_i)
        touched_faces.add(f2_i)
        used_edges.add(new_e)
        flipped += 1

    return make_poly_mesh(V, faces, weld=False)


# ----------------------------------------------------------------------------
# Part C(b) Single-Defect Perturbations
# ----------------------------------------------------------------------------


def perturb_break_loops(mesh: PolyMeshData, n_breaks: int = 8, seed: int = 11) -> PolyMeshData:
    """Break closed loops on a clean quad mesh by splitting a few scattered quads into 2 triangles."""
    rng = np.random.default_rng(seed)
    faces = list(mesh.faces)
    quad_idx = [i for i, f in enumerate(faces) if len(f) == 4]
    pick = set(int(x) for x in rng.choice(quad_idx, size=min(n_breaks, len(quad_idx)), replace=False))
    new_faces: list[list[int]] = []
    for i, f in enumerate(faces):
        if i in pick:
            new_faces.append([f[0], f[1], f[2]])
            new_faces.append([f[0], f[2], f[3]])
        else:
            new_faces.append(list(f))
    return make_poly_mesh(mesh.V.copy(), new_faces, weld=False)


def perturb_skew_quads(mesh: PolyMeshData, strength: float = 0.42, seed: int = 13) -> PolyMeshData:
    """Pull alternating interior vertices diagonally toward an opposite quad corner (same connectivity, worse SJ/aspect)."""
    V = mesh.V.copy()
    for vi in range(len(V)):
        if vi in mesh.bnd_verts or len(mesh.vert_adj[vi]) != 4:
            continue
        if (vi % 2) == 0:
            # Find opposite vertex inside the first incident quad
            opp = None
            for fi in mesh.vert_faces[vi]:
                f = mesh.faces[fi]
                if len(f) == 4:
                    idx = f.index(vi)
                    opp = f[(idx + 2) % 4]
                    break
            if opp is not None:
                V[vi] = V[vi] + strength * (mesh.V[opp] - mesh.V[vi])
    return make_poly_mesh(V, mesh.faces, weld=False)


def perturb_break_symmetry(
    mesh: PolyMeshData,
    shift_frac: float = 0.48,
    plane_normal: np.ndarray | None = None,
) -> PolyMeshData:
    """Break bilateral symmetry on the positive side of plane_normal by sliding vertices tangentially."""
    V = mesh.V.copy()
    n = np.array([1.0, 0.0, 0.0], dtype=np.float64) if plane_normal is None else np.asarray(plane_normal, dtype=np.float64)
    n = n / max(float(np.linalg.norm(n)), 1e-12)
    h = mesh.median_edge_len
    d0 = float(mesh.center @ n)
    # Deterministic tangential direction orthogonal to plane_normal (e.g. shift along tangent perp to n)
    for vi in range(len(V)):
        if float(V[vi] @ n) - d0 > 0.03 * mesh.diag:
            # Find a neighbor with smallest component along n (lies in same mirror slice)
            best_nb = None
            best_dn = float("inf")
            for nb in mesh.vert_adj[vi]:
                dn = abs(float((V[nb] - V[vi]) @ n))
                if dn < best_dn:
                    best_dn = dn
                    best_nb = nb
            if best_nb is not None:
                d = V[best_nb] - V[vi]
                dl = float(np.linalg.norm(d))
                if dl > 1e-12:
                    V[vi] = V[vi] + min(shift_frac * dl, 0.90 * h) * (d / dl)
    return make_poly_mesh(V, mesh.faces, weld=False)


def perturb_zigzag_creases(cube: PolyMeshData, amp_frac: float = 0.32) -> PolyMeshData:
    """Zig-zag edges along sharp cube creases (same connectivity & poles, destroys feature capture)."""
    V = cube.V.copy()
    h = cube.median_edge_len
    # Find non-corner crease vertices (exactly 2 coords near +/-1)
    for vi in range(len(V)):
        p = V[vi]
        on_wall = np.abs(np.abs(p) - 1.0) < 1e-4
        if int(np.sum(on_wall)) == 2:
            # Move alternately onto one adjacent face or the other
            wall_axes = np.where(on_wall)[0]
            ax_move = wall_axes[vi % 2]
            V[vi, ax_move] -= np.sign(p[ax_move]) * amp_frac * h
    return make_poly_mesh(V, cube.faces, weld=False)


def load_topology_rule_pattern(rule_id: str) -> PolyMeshData:
    """Load an exact combinatorial pattern from recipes/tree/topology_rules.json."""
    repo_root = Path(__file__).resolve().parents[3]
    data = json.loads((repo_root / "recipes/tree/topology_rules.json").read_text(encoding="utf-8"))
    for rule in data["rules"]:
        if rule["id"] == rule_id:
            pat = rule["exact_pattern"]
            return make_poly_mesh(np.asarray(pat["vertices"], dtype=np.float64), pat["faces"], weld=False)
    raise KeyError(f"Unknown rule_id: {rule_id}")
