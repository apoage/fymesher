#!/usr/bin/env python3
"""FYM-FS5 step 1: the owner's acceptance scene, parts with KNOWN parameters (ground truth) + their exact union.

    python build_parts.py --variant v1|v2|v3 --head-obj <ICT-FaceKit identity OBJ> --out <dir>/<variant>

Writes into the out dir:
  parts/<part>.obj      each part as placed (world coordinates), the ground-truth surfaces
  union_clean.obj       exact boolean union (manifold3d) of cube, bevel_cube, sphere, canister, head
  soup.obj              the random polygon-soup blob (NOT unioned: real soup cannot be; the voxel remesh fuses it)
  pre_remesh.obj        union_clean + soup concatenated: the input of the Blender step (build_blender.py)
  gt.json               every parameter, transform, seed, licence and the build settings of the later steps

Deterministic: every random draw comes from numpy.random.default_rng(seed of the variant).
Needs numpy, scipy, manifold3d (own venv; see README.md).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scene_common import read_obj, triangulate, weld, write_obj  # noqa: E402

ICT_HEAD_VERTS = 11144  # ICT-FaceKit: vertices [0, 11144) are the head + face + neck (the template spike's slice)

# Variant settings. v1 clean, v2 as the owner describes, v3 harder (more overlap, stronger sculpt).
VARIANTS = {
    "v1": {"seed": 1501, "overlap": 1.0, "sculpt_rel": 0.0, "soup_noise": 0.02},
    "v2": {"seed": 1502, "overlap": 1.0, "sculpt_rel": 0.003, "soup_noise": 0.03},
    "v3": {"seed": 1503, "overlap": 2.0, "sculpt_rel": 0.01, "soup_noise": 0.05},
}
# Build settings of the Blender step (recorded in gt.json; build_blender.py reads them from there).
SUBSURF = {"levels": 2, "type": "SIMPLE"}
REMESH_TARGET_TRIS = 600_000   # voxel size chosen from the surface area to land near this (brief: 400k to 800k)
UNSUBDIV_ITERATIONS = 1        # Blender Decimate 'Un-Subdivide' (the owner's 'undubdivaded')
INPUT_MAX_TRIS = 200_000       # brief: the input has 100k to 200k triangles; above this the Blender step finishes
INPUT_TARGET_TRIS = 150_000    # with a collapse decimate to this count


def rot(axis: str, deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def box_mesh(half: np.ndarray) -> tuple[np.ndarray, list[list[int]]]:
    hx, hy, hz = half
    V = np.array([[sx * hx, sy * hy, sz * hz] for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)], float)
    F = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]]
    return V, F


def rounded_prism(half: np.ndarray, r: float, seg: int) -> tuple[np.ndarray, list[list[int]]]:
    """Box with its 4 vertical (z-parallel) edges bevelled by a circular arc of radius r (seg segments per corner);
    the 8 horizontal edges stay sharp. Caps are fans from the cap centre (convex outline)."""
    hx, hy, hz = half
    outline = []
    corners = [(hx - r, hy - r, 0.0), (-(hx - r), hy - r, 90.0), (-(hx - r), -(hy - r), 180.0), (hx - r, -(hy - r), 270.0)]
    for cx, cy, a0 in corners:
        for k in range(seg + 1):
            a = math.radians(a0 + 90.0 * k / seg)
            outline.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    n = len(outline)
    V = [(x, y, -hz) for x, y in outline] + [(x, y, hz) for x, y in outline] + [(0, 0, -hz), (0, 0, hz)]
    F = []
    for i in range(n):
        j = (i + 1) % n
        F.append([i, j, n + j, n + i])
        F.append([2 * n, j, i])
        F.append([2 * n + 1, n + i, n + j])
    return np.asarray(V, float), F


def uv_sphere(R: float, seg: int = 32, rings: int = 16) -> tuple[np.ndarray, list[list[int]]]:
    V = [(0, 0, R)]
    for i in range(1, rings):
        th = math.pi * i / rings
        for j in range(seg):
            ph = 2 * math.pi * j / seg
            V.append((R * math.sin(th) * math.cos(ph), R * math.sin(th) * math.sin(ph), R * math.cos(th)))
    V.append((0, 0, -R))
    F = []
    for j in range(seg):
        F.append([0, 1 + j, 1 + (j + 1) % seg])
    for i in range(rings - 2):
        a, b = 1 + i * seg, 1 + (i + 1) * seg
        for j in range(seg):
            k = (j + 1) % seg
            F.append([a + j, b + j, b + k, a + k])
    last = len(V) - 1
    a = 1 + (rings - 2) * seg
    for j in range(seg):
        F.append([a + j, last, a + (j + 1) % seg])
    return np.asarray(V, float), F


def canister(r: float, h: float, seg: int = 48, rings: int = 24) -> tuple[np.ndarray, list[list[int]]]:
    """Capped cylinder along z, centred at the origin, with rings for the later deformers."""
    V = []
    for i in range(rings + 1):
        z = -h / 2 + h * i / rings
        for j in range(seg):
            a = 2 * math.pi * j / seg
            V.append((r * math.cos(a), r * math.sin(a), z))
    c0, c1 = len(V), len(V) + 1
    V += [(0, 0, -h / 2), (0, 0, h / 2)]
    F = []
    for i in range(rings):
        for j in range(seg):
            k = (j + 1) % seg
            F.append([i * seg + j, i * seg + k, (i + 1) * seg + k, (i + 1) * seg + j])
    for j in range(seg):
        k = (j + 1) % seg
        F.append([c0, k, j])
        F.append([c1, rings * seg + j, rings * seg + k])
    return np.asarray(V, float), F


def deform_canister(V: np.ndarray, p: dict) -> np.ndarray:
    """squash (non-uniform scale) -> dent (Gaussian push along -radial at one azimuth) -> bend about y (Barr 1984,
    arc of the z axis with total angle bend_deg over the height)."""
    P = V * np.asarray(p["squash_scale"], float)
    d = p["dent"]
    az = math.radians(d["azimuth_deg"])
    u = np.array([math.cos(az), math.sin(az), 0.0])
    radial = P[:, :2]
    rn = np.linalg.norm(radial, axis=1, keepdims=True)
    dirr = np.where(rn > 1e-12, radial / np.maximum(rn, 1e-12), 0.0)
    ang = np.arccos(np.clip(dirr @ u[:2], -1, 1))
    w = np.exp(-(ang / d["angular_sigma"]) ** 2 - ((P[:, 2] - d["z"]) / d["z_sigma"]) ** 2) * (rn[:, 0] > 1e-9)
    P[:, :2] -= (d["depth"] * w)[:, None] * dirr
    b = math.radians(p["bend_deg"])
    hz = float(np.max(np.abs(V[:, 2]))) * p["squash_scale"][2]
    if abs(b) > 1e-12:
        k = b / (2 * hz)  # curvature
        Rk = 1.0 / k
        th = P[:, 2] * k
        x = P[:, 0]
        P = np.c_[Rk - (Rk - x) * np.cos(th), P[:, 1], (Rk - x) * np.sin(th)]
    return P


def load_head(path: Path) -> tuple[np.ndarray, list[list[int]], dict]:
    """ICT-FaceKit head (vertices [0, 11144)), largest connected body, every boundary loop closed by a centroid fan."""
    V, F = read_obj(path)
    F = [f for f in F if max(f) < ICT_HEAD_VERTS]
    V = V[:ICT_HEAD_VERTS]
    V, F = weld(V, F, 1e-6)
    # largest body by face count
    parent = list(range(len(V)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for f in F:
        for i in f[1:]:
            ra, rb = find(f[0]), find(i)
            if ra != rb:
                parent[ra] = rb
    roots = [find(f[0]) for f in F]
    vals, cnt = np.unique(roots, return_counts=True)
    keep = vals[np.argmax(cnt)]
    dropped = int(len(F) - cnt.max())
    F = [f for f, r in zip(F, roots) if r == keep]
    used = np.unique(np.concatenate([np.asarray(f) for f in F]))
    remap = -np.ones(len(V), np.int64)
    remap[used] = np.arange(len(used))
    V = V[used]
    F = [[int(remap[i]) for i in f] for f in F]
    # close holes: directed boundary half-edges -> loops -> fans
    he = {}
    for f in F:
        for i in range(len(f)):
            he[(f[i], f[(i + 1) % len(f)])] = 1
    nxt = {}
    for (a, b) in he:
        if (b, a) not in he:
            nxt[b] = a  # walk the boundary opposite to the face winding, so the fan gets the outward winding
    loops = []
    seen = set()
    for s in sorted(nxt):
        if s in seen:
            continue
        loop, x = [], s
        while x not in seen and x in nxt:
            seen.add(x)
            loop.append(x)
            x = nxt[x]
        if len(loop) >= 3:
            loops.append(loop)
    Vl = [V]
    nv = len(V)
    for loop in loops:
        c = V[loop].mean(0)
        Vl.append(c[None])
        for i in range(len(loop)):
            F.append([loop[i], loop[(i + 1) % len(loop)], nv])
        nv += 1
    V = np.vstack(Vl)
    info = {"source_faces_kept": len(F) - sum(len(lp) for lp in loops), "small_bodies_dropped_faces": dropped,
            "holes_closed": len(loops), "hole_sizes": sorted(len(lp) for lp in loops)}
    return V, F, info


def blob_soup(rng: np.random.Generator, centre: np.ndarray, size: float, noise: float) -> tuple[np.ndarray, list, dict]:
    """A real polygon soup: interpenetrating noisy blobs (icosphere-like), open scraps, flipped and duplicate faces and
    a non-manifold fin. No function behind it."""
    Vs, Fs = [], []
    nv = 0
    info = {"blobs": [], "scraps": 0, "flipped_faces": 0, "duplicate_faces": 0, "fin_faces": 0}
    for b in range(4):
        R = size * rng.uniform(0.45, 0.8)
        c = centre + rng.normal(0, size * 0.35, 3)
        V, F = uv_sphere(R, 14, 8)
        # smooth noise: a few random Fourier modes along the radial direction
        dirs = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
        disp = np.zeros(len(V))
        for _ in range(6):
            w = rng.normal(0, 3.0, 3) / size
            disp += rng.uniform(0.3, 1.0) * np.sin(V @ w + rng.uniform(0, 2 * math.pi))
        V = c + V + (noise * 6 * size) * disp[:, None] * dirs
        T = triangulate(F)
        # open it: drop a random patch of faces
        drop = rng.random(len(T)) < 0.06
        T = T[~drop]
        flip = rng.random(len(T)) < 0.08
        T[flip] = T[flip][:, ::-1]
        info["flipped_faces"] += int(flip.sum())
        dup = T[rng.random(len(T)) < 0.05]
        info["duplicate_faces"] += int(len(dup))
        T = np.vstack([T, dup])
        Vs.append(V)
        Fs += (T + nv).tolist()
        nv += len(V)
        info["blobs"].append({"centre": c.round(6).tolist(), "radius": round(float(R), 6)})
    # open scraps: crumpled triangle strips
    for s in range(3):
        o = centre + rng.normal(0, size * 0.5, 3)
        pts = o + np.cumsum(rng.normal(0, size * 0.18, (10, 3)), axis=0)
        Vs.append(pts)
        Fs += [[nv + i, nv + i + 1, nv + i + 2] for i in range(8)]
        nv += len(pts)
        info["scraps"] += 1
    # non-manifold fin: three triangles sharing one edge
    a, b = centre + np.array([0, 0, size * 0.9]), centre + np.array([size * 0.4, 0, size * 0.9])
    fin = np.array([a, b] + [a + (b - a) / 2 + size * 0.3 * np.array([0, math.cos(t), math.sin(t)]) for t in (0.3, 2.3, 4.3)])
    Vs.append(fin)
    Fs += [[nv, nv + 1, nv + 2], [nv, nv + 1, nv + 3], [nv, nv + 1, nv + 4]]
    nv += 5
    info["fin_faces"] = 3
    return np.vstack(Vs), Fs, info


def to_manifold(V: np.ndarray, F) -> "object":
    import manifold3d as m3
    T = triangulate(F) if not isinstance(F, np.ndarray) else F
    mesh = m3.Mesh(vert_properties=np.asarray(V, np.float32), tri_verts=np.asarray(T, np.uint32))
    M = m3.Manifold(mesh)
    st = M.status()
    if st != m3.Error.NoError:
        raise RuntimeError(f"manifold3d rejected the part: {st}")
    return M


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    ap.add_argument("--head-obj", type=Path, required=True,
                    help="ICT-FaceKit identity OBJ (scripts/spikes/template/fetch_templates.py caches it)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    vs = VARIANTS[a.variant]
    rng = np.random.default_rng(vs["seed"])
    ov = vs["overlap"]
    out = a.out
    (out / "parts").mkdir(parents=True, exist_ok=True)
    parts: dict[str, tuple[np.ndarray, list]] = {}
    gt: dict = {"schema": "fymesher.owner_scene_gt/1", "variant": a.variant, "seed": vs["seed"], "units": "scene units",
                "settings": {**vs, "subsurf": SUBSURF, "remesh_target_tris": REMESH_TARGET_TRIS,
                             "unsubdiv_iterations": UNSUBDIV_ITERATIONS,
                             "input_max_tris": INPUT_MAX_TRIS, "input_target_tris": INPUT_TARGET_TRIS}, "parts": {}}

    # 1. cube: sharp, axis aligned, sits on z = 0
    half = np.array([0.5, 0.5, 0.5])
    c = np.array([0.0, 0.0, 0.5])
    V, F = box_mesh(half)
    parts["cube"] = (V + c, F)
    gt["parts"]["cube"] = {"family": "box", "centre": c.tolist(), "half_extents": half.tolist(), "rotation_deg_z": 0.0,
                           "bevel": None}
    # 2. bevelled cube: 4 vertical edges bevelled, horizontal edges sharp; rotated 20 deg about z
    half_b = np.array([0.42, 0.42, 0.42])
    r_b = 0.12
    cb = np.array([0.5 + half_b[0] - 0.08 * ov, 0.05, 0.42])
    Rb = rot("z", 20.0)
    V, F = rounded_prism(half_b, r_b, 8)
    parts["bevel_cube"] = (V @ Rb.T + cb, F)
    gt["parts"]["bevel_cube"] = {"family": "box_with_bevel", "centre": cb.round(6).tolist(),
                                 "half_extents": half_b.tolist(), "rotation_deg_z": 20.0,
                                 "bevel": {"radius": r_b, "edges": "the 4 edges parallel to the local z axis",
                                           "sharp_edges": "the 8 horizontal edges", "segments": 8}}
    # 3. ball: UV sphere on top of the cube
    R_s = 0.36
    cs = np.array([-0.05, 0.05, 1.0 + R_s - 0.10 * ov])
    V, F = uv_sphere(R_s, 48, 24)
    parts["sphere"] = (V + cs, F)
    gt["parts"]["sphere"] = {"family": "sphere", "centre": cs.round(6).tolist(), "radius": R_s}
    # 4. squashed canister on the -x side, axis z before deformation
    cp = {"radius": 0.34, "height": 0.9, "squash_scale": [1.3, 0.75, 0.85], "bend_deg": 14.0,
          "dent": {"azimuth_deg": 200.0, "z": 0.05, "depth": 0.05, "angular_sigma": 0.5, "z_sigma": 0.15}}
    V, F = canister(cp["radius"], cp["height"])
    V = deform_canister(V, cp)
    cc = np.array([-0.5 - 0.34 * 1.3 + 0.10 * ov, -0.05, 0.40])
    parts["canister"] = (V + cc, F)
    gt["parts"]["canister"] = {"family": "cylinder_under_deformers", **cp, "centre": cc.round(6).tolist(),
                               "deformer_order": "squash (scale) -> dent -> bend about y over the height",
                               "elliptic_section_semi_axes": [cp["radius"] * 1.3, cp["radius"] * 0.75],
                               "height_after_squash": cp["height"] * 0.85}
    # 5. head: ICT-FaceKit identity, face towards -y, back of the skull inside the cube's front face
    Vh, Fh, hinfo = load_head(a.head_obj)
    lo, hi = Vh.min(0), Vh.max(0)
    s_h = 0.8 / float(hi[1] - lo[1])  # ICT: y is up; head + neck height -> 0.8
    Rh = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)  # ICT +z (face front) -> world -y, ICT +y (up) -> world +z
    Vh = (Vh - (lo + hi) / 2) * s_h @ Rh.T
    depth = float(Vh[:, 1].max() - Vh[:, 1].min())
    ch = np.array([0.0, -0.5 - depth / 2 + 0.10 * ov, 0.50])
    parts["head"] = (Vh + ch, Fh)
    gt["parts"]["head"] = {"family": "template:human_head", "source": "USC-ICT ICT-FaceKit " + a.head_obj.name,
                           "source_url": "https://github.com/USC-ICT/ICT-FaceKit", "licence": "MIT",
                           "vertex_slice": [0, ICT_HEAD_VERTS], "scale": round(s_h, 8), "centre": ch.round(6).tolist(),
                           "rotation": "ICT +z (front) -> world -y, ICT +y (up) -> world +z", **hinfo}
    # 6. soup: no function behind it, on the +x / +y rear corner, touching the bevelled cube and the cube
    csoup = np.array([0.55, 0.55, 0.95])
    Vq, Fq, qinfo = blob_soup(rng, csoup, 0.22 * (1.0 + 0.25 * (ov - 1)), vs["soup_noise"])
    parts["soup"] = (Vq, Fq)
    gt["parts"]["soup"] = {"family": "soup", "expected": "no term accepted; voxel-remeshed", "centre": csoup.tolist(),
                           **qinfo}

    for name, (V, F) in parts.items():
        write_obj(out / "parts" / f"{name}.obj", V, F, f"FYM-FS5 owner scene {a.variant}: ground-truth part {name}")
    # exact union of the clean parts (manifold3d: exact predicates, Lévy-free)
    import manifold3d as m3
    U = None
    for name in ("cube", "bevel_cube", "sphere", "canister", "head"):
        V, F = parts[name]
        M = to_manifold(V, F)
        U = M if U is None else U + M
    um = U.to_mesh()
    Vu = np.asarray(um.vert_properties)[:, :3].astype(float)
    Tu = np.asarray(um.tri_verts).astype(np.int64)
    write_obj(out / "union_clean.obj", Vu, Tu.tolist(), "exact union (manifold3d) of cube, bevel_cube, sphere, canister, head")
    gt["union_clean"] = {"tool": f"manifold3d {m3.__version__ if hasattr(m3, '__version__') else '4.0.0'} (Manifold.__add__)",
                         "vertices": int(len(Vu)), "triangles": int(len(Tu)), "genus": int(U.genus()),
                         "components": int(len(U.decompose()))}
    Vq, Fq = parts["soup"]
    Vp = np.vstack([Vu, Vq])
    Fp = Tu.tolist() + [[i + len(Vu) for i in f] for f in Fq]
    write_obj(out / "soup.obj", Vq, Fq)
    write_obj(out / "pre_remesh.obj", Vp, Fp, "union_clean + soup (concatenated): input of build_blender.py")
    allV = np.vstack([p[0] for p in parts.values()])
    gt["scene_diag"] = round(float(np.linalg.norm(allV.max(0) - allV.min(0))), 6)
    gt["sculpt"] = {"kind": "smooth noise along the vertex normal: sum of 8 random Fourier modes (build_blender.py)",
                    "amplitude": round(vs["sculpt_rel"] * gt["scene_diag"], 6), "amplitude_rel_diag": vs["sculpt_rel"],
                    "seed": vs["seed"] + 7}
    gt["head_source_sha256"] = hashlib.sha256(a.head_obj.read_bytes()).hexdigest()
    (out / "gt.json").write_text(json.dumps(gt, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"variant": a.variant, "union_tris": len(Tu), "union_components": gt["union_clean"]["components"],
                      "genus": gt["union_clean"]["genus"], "soup_faces": len(Fq), "diag": gt["scene_diag"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
