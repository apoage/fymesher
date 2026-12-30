#!/usr/bin/env python3
"""FYM-R7v deterministic fixture builder and public-archive resolver.

Builds into --out DIR:
1. 16 generated-like models (`POS_R7V`, NOT from synthetic_v3) from 8 public closed manifold models in
   ~/.cache/fymesher-bench (`<base>__r7v_ds_patches.obj` and `<base>__r7v_buried_debris.obj`), implementing
   the three defects named by the owner (double-walled offset shells, unwelded colour-patch seams, buried
   bubbles/debris).
2. Extracted unmodified CC0 multi-part models from ~/.cache/fymesher-bench/archives/ (`kenney-*.glb` / `.obj`)
   for `NEG_R7V`.
3. The 3 surgical deliberate-opening public models of `ATK_OPEN` (`atk4_garment_open_sleeve.obj`,
   `atk5_open_vase_mouth.obj`, `atk6_housing_open_window.obj`; `atk1..atk3` resolve directly to unmodified
   public cache files).
4. Rebuilds `synth-lamp-bulb.obj` and `synth-cad-housing-screws.obj` via `scripts/diagnose/dg2_fixtures.py`
   for Item 5 verification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for _p in (HERE, HERE.parent / "diagnose", REPO / "blender_addon"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from dg2_eval import resolve as dg2_resolve  # noqa: E402
import dg2_fixtures  # noqa: E402
from fymesher_blender import fast_io  # noqa: E402

POS_BASES: tuple[str, ...] = (
    "t10k-70922-atari-cartridge-housing",
    "t10k-44950-mk7-extruder-part",
    "t10k-40583-caliper-roller-hook",
    "t10k-136023-violin-bracket",
    "t10k-34785-spiral-bevel-gear",
    "gso-schleich-lion-action-figure",
    "t10k-1483721-gopro-longboard-clamp",
    "gso-squirrel",
)

POS_IDS: tuple[str, ...] = tuple(
    f"{b}__{kind}" for b in POS_BASES for kind in ("r7v_ds_patches", "r7v_buried_debris")
)

KENNEY_ARCHIVE_MEMBERS: dict[str, tuple[str, str]] = {
    "kenney-ambulance": ("330f7b3797_kenney_car-kit_3.1.zip", "Models/GLB format/ambulance.glb"),
    "kenney-van": ("330f7b3797_kenney_car-kit_3.1.zip", "Models/GLB format/van.glb"),
    "kenney-suv-luxury": ("330f7b3797_kenney_car-kit_3.1.zip", "Models/GLB format/suv-luxury.glb"),
    "kenney-police": ("330f7b3797_kenney_car-kit_3.1.zip", "Models/GLB format/police.glb"),
    "kenney-tractor-police": ("330f7b3797_kenney_car-kit_3.1.zip", "Models/GLB format/tractor-police.glb"),
    "kenney-delivery": ("330f7b3797_kenney_car-kit_3.1.zip", "Models/GLB format/delivery.glb"),
    "kenney-sedan-sports": ("330f7b3797_kenney_car-kit_3.1.zip", "Models/GLB format/sedan-sports.glb"),
    "kenney-race-future": ("330f7b3797_kenney_car-kit_3.1.zip", "Models/GLB format/race-future.glb"),
    "kenney-washer": ("a7a986b4ca_kenney_furniturePack.zip", "Models/washer.obj"),
    "kenney-cabinet-television-doors": ("a7a986b4ca_kenney_furniturePack.zip", "Models/cabinetTelevisionDoors.obj"),
    "kenney-dryer": ("a7a986b4ca_kenney_furniturePack.zip", "Models/dryer.obj"),
}

NEG_KINDS: dict[str, tuple[str, ...]] = {
    "glass_windows": (
        "ph-cashregister-01",
        "kenney-ambulance",
        "kenney-van",
        "kenney-suv-luxury",
        "kenney-washer",
        "kenney-cabinet-television-doors",
    ),
    "lenses_assemblies": (
        "kenney-police",
        "kenney-tractor-police",
        "kenney-delivery",
        "kenney-sedan-sports",
        "kenney-race-future",
        "abc-00000050",
    ),
    "thin_vessels": (
        "obja-abandoned-washed-up-boat-a806f2",
        "khr-potted-plant",
        "ph-modular-metal-gutter",
        "obja-modular-pipes-f43677",
        "ph-steel-frame-shelves-01",
        "ph-barrel-03",
    ),
    "characters_nested": (
        "crane-inigo-dragon",
        "obja-bull-sculpin-head-enophrys-7b56f2",
        "obja-hangers-w-clothes-6df08e",
        "khr-a-beautiful-game",
        "crane-chiba-city",
        "kenney-dryer",
    ),
}

NEG_IDS: tuple[str, ...] = tuple(mid for grp in NEG_KINDS.values() for mid in grp)

ATK_RAW_MAP: dict[str, str] = {
    "atk1_scan_bust_helen": "si-helen-keller-bust",
    "atk2_scan_statue_diane": "obja-diane-iv-louvre-museum-84dbfc",
    "atk3_garment_unilat_tshirt": "arena-unilat3d-tshirt",
}

ATK_IDS: tuple[str, ...] = (
    "atk1_scan_bust_helen",
    "atk2_scan_statue_diane",
    "atk3_garment_unilat_tshirt",
    "atk4_garment_open_sleeve",
    "atk5_open_vase_mouth",
    "atk6_housing_open_window",
)


def read_welded_tris(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if path.suffix.lower() == ".glb":
        g = fast_io.read_glb_full(str(path), weld=True, zup=False)
        pos = g.positions.astype(np.float64)
        tris = g.tris.astype(np.int64)
    else:
        vs: list[tuple[float, float, float]] = []
        fs: list[tuple[int, int, int]] = []
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith("v "):
                    toks = line.split()
                    vs.append((float(toks[1]), float(toks[2]), float(toks[3])))
                elif line.startswith("f "):
                    idx = [int(t.split("/")[0]) - 1 for t in line.split()[1:]]
                    for k in range(1, len(idx) - 1):
                        fs.append((idx[0], idx[k], idx[k + 1]))
        pos = np.asarray(vs, dtype=np.float64)
        tris = np.asarray(fs, dtype=np.int64)
    uniq, inv = np.unique(pos, axis=0, return_inverse=True)
    t_w = inv[tris]
    keep = (t_w[:, 0] != t_w[:, 1]) & (t_w[:, 1] != t_w[:, 2]) & (t_w[:, 0] != t_w[:, 2])
    return uniq, t_w[keep]


def write_obj(path: Path, verts: np.ndarray, tris: np.ndarray) -> None:
    lines = [f"v {v[0]:.9g} {v[1]:.9g} {v[2]:.9g}\n" for v in verts]
    lines += [f"f {int(t[0]) + 1} {int(t[1]) + 1} {int(t[2]) + 1}\n" for t in tris]
    path.write_text("".join(lines), encoding="utf-8")


def largest_component(verts: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(tris) == 0:
        return verts, tris
    parent = list(range(len(verts)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, c in tris.tolist():
        ra, rb, rc = find(a), find(b), find(c)
        parent[rb] = ra
        parent[rc] = ra
    roots = np.array([find(int(t[0])) for t in tris], dtype=np.int64)
    vals, counts = np.unique(roots, return_counts=True)
    best_r = vals[int(np.argmax(counts))]
    sub_t = tris[roots == best_r]
    used, inv = np.unique(sub_t, return_inverse=True)
    return verts[used], inv.reshape(-1, 3)


def vertex_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    e1 = verts[tris[:, 1]] - verts[tris[:, 0]]
    e2 = verts[tris[:, 2]] - verts[tris[:, 0]]
    fn = np.cross(e1, e2)
    vn = np.zeros_like(verts)
    np.add.at(vn, tris[:, 0], fn)
    np.add.at(vn, tris[:, 1], fn)
    np.add.at(vn, tris[:, 2], fn)
    nrm = np.linalg.norm(vn, axis=1, keepdims=True)
    return vn / np.maximum(nrm, 1e-15)


def split_into_unwelded_patches(verts: np.ndarray, tris: np.ndarray, labels: np.ndarray,
                                seam_eps: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Un-share vertices across patch boundaries; seam_eps > 0 shifts each patch slightly (<= 2e-6 * diag) so exact-weld
    loaders see unwelded submesh seams while weld.components / 1e-5 * diag zips them."""
    v_parts: list[np.ndarray] = []
    t_parts: list[np.ndarray] = []
    center_all = verts.mean(axis=0)
    offset = 0
    for pid in sorted(set(int(x) for x in labels.tolist())):
        sub = tris[labels == pid]
        if len(sub) == 0:
            continue
        used, inv = np.unique(sub, return_inverse=True)
        vp = verts[used].copy()
        if seam_eps > 0.0:
            d = vp.mean(axis=0) - center_all
            dn = float(np.linalg.norm(d))
            shift = (d / dn if dn > 1e-12 else np.array([1.0, 0.0, 0.0])) * seam_eps
            vp = vp + shift[None, :]
        v_parts.append(vp)
        t_parts.append(inv.reshape(-1, 3) + offset)
        offset += len(used)
    return np.vstack(v_parts), np.vstack(t_parts)


def build_ds_patches(verts: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Variant A: 4 unwelded colour patches on the outer shell + inward-facing second offset shell (-0.005 * D)."""
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    diag = float(np.linalg.norm(hi - lo))
    vn = vertex_normals(verts, tris)
    step = np.full(len(verts), 0.005 * diag, dtype=np.float64)

    # Clamp step locally where sharp corners would invert face normals (> 60 deg turn, cos < 0.5)
    e1 = verts[tris[:, 1]] - verts[tris[:, 0]]
    e2 = verts[tris[:, 2]] - verts[tris[:, 0]]
    fn0 = np.cross(e1, e2)
    fn0 /= np.maximum(np.linalg.norm(fn0, axis=1, keepdims=True), 1e-15)
    for _ in range(6):
        v_in = verts - step[:, None] * vn
        fn1 = np.cross(v_in[tris[:, 1]] - v_in[tris[:, 0]], v_in[tris[:, 2]] - v_in[tris[:, 0]])
        fn1_len = np.linalg.norm(fn1, axis=1, keepdims=True)
        fn1_u = fn1 / np.maximum(fn1_len, 1e-15)
        bad = (np.sum(fn0 * fn1_u, axis=1) < 0.5) | (fn1_len[:, 0] < 1e-14)
        if not np.any(bad):
            break
        bad_v = np.unique(tris[bad])
        step[bad_v] *= 0.5
    v_inner = verts - step[:, None] * vn
    t_inner = tris[:, [0, 2, 1]]  # reversed winding: faces inward into the double-walled shell

    cent = verts[tris].mean(axis=1)
    mid = 0.5 * (lo + hi)
    labels = ((cent[:, 0] >= mid[0]).astype(np.int64) * 2) + (cent[:, 1] >= mid[1]).astype(np.int64)
    v_outer_p, t_outer_p = split_into_unwelded_patches(verts, tris, labels, seam_eps=0.0)

    v_all = np.vstack([v_outer_p, v_inner])
    t_all = np.vstack([t_outer_p, t_inner + len(v_outer_p)])
    return v_all, t_all, {"diag": diag, "mean_offset_rel": float(step.mean() / diag), "outer_patches": 4}


def _icosahedron(center: np.ndarray, radius: float, inward: bool) -> tuple[np.ndarray, np.ndarray]:
    phi = (1.0 + math.sqrt(5.0)) * 0.5
    raw = np.array([
        (-1, phi, 0), (1, phi, 0), (-1, -phi, 0), (1, -phi, 0),
        (0, -1, phi), (0, 1, phi), (0, -1, -phi), (0, 1, -phi),
        (phi, 0, -1), (phi, 0, 1), (-phi, 0, -1), (-phi, 0, 1),
    ], dtype=np.float64)
    raw /= np.linalg.norm(raw[0])
    v = center[None, :] + radius * raw
    f = np.array([
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ], dtype=np.int64)
    if inward:
        f = f[:, [0, 2, 1]]
    return v, f


def _tetrahedron(center: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    raw = np.array([
        (1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1),
    ], dtype=np.float64) / math.sqrt(3.0)
    v = center[None, :] + radius * raw
    f = np.array([(0, 1, 2), (0, 3, 1), (0, 2, 3), (1, 3, 2)], dtype=np.int64)
    return v, f


def _point_inside_closed_mesh(pt: np.ndarray, v0: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> bool:
    """3-axis ray-cast majority vote (+X, +Y, +Z) with tiny deterministic irrational perturbation to avoid edge hits."""
    p = pt + np.array([1.234567e-9, -2.345678e-9, 3.456789e-9])
    inside_votes = 0
    for ax in (0, 1, 2):
        u = (ax + 1) % 3
        w = (ax + 2) % 3
        # Bounding check in (u, w) plane and +ax half-line
        hi_ax = np.maximum(np.maximum(v0[:, ax], v1[:, ax]), v2[:, ax])
        lo_u = np.minimum(np.minimum(v0[:, u], v1[:, u]), v2[:, u])
        hi_u = np.maximum(np.maximum(v0[:, u], v1[:, u]), v2[:, u])
        lo_w = np.minimum(np.minimum(v0[:, w], v1[:, w]), v2[:, w])
        hi_w = np.maximum(np.maximum(v0[:, w], v1[:, w]), v2[:, w])
        mask = (hi_ax >= p[ax]) & (lo_u <= p[u]) & (hi_u >= p[u]) & (lo_w <= p[w]) & (hi_w >= p[w])
        if not np.any(mask):
            continue
        a = v0[mask]
        b = v1[mask]
        c = v2[mask]
        # Barycentric in (u, w)
        e1u, e1w = b[:, u] - a[:, u], b[:, w] - a[:, w]
        e2u, e2w = c[:, u] - a[:, u], c[:, w] - a[:, w]
        du, dw = p[u] - a[:, u], p[w] - a[:, w]
        det = e1u * e2w - e1w * e2u
        ok = np.abs(det) > 1e-18
        if not np.any(ok):
            continue
        inv_d = 1.0 / det[ok]
        s = (du[ok] * e2w[ok] - dw[ok] * e2u[ok]) * inv_d
        t = (e1u[ok] * dw[ok] - e1w[ok] * du[ok]) * inv_d
        hit = (s >= 0.0) & (t >= 0.0) & (s + t <= 1.0)
        if not np.any(hit):
            continue
        t_ax = a[ok][hit, ax] + s[hit] * (b[ok][hit, ax] - a[ok][hit, ax]) + t[hit] * (c[ok][hit, ax] - a[ok][hit, ax])
        crossings = int(np.sum(t_ax > p[ax]))
        if crossings % 2 == 1:
            inside_votes += 1
    return inside_votes >= 2


def build_buried_debris(base_id: str, verts: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Variant B: 2 unwelded patch halves + 5 inward-facing buried cavities + 4 buried debris tetrahedra."""
    lo, hi = verts.min(axis=0), verts.max(axis=0)
    diag = float(np.linalg.norm(hi - lo))
    seed = int.from_bytes(hashlib.sha256(base_id.encode("utf-8")).digest()[:8], "little")
    rng = np.random.default_rng(seed)

    v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
    cent = (v0 + v1 + v2) / 3.0
    # Dense surface sample for clearance checks (vertices + face centroids, capped deterministically at 40k points)
    surf_pts = np.vstack([verts, cent])
    if len(surf_pts) > 40_000:
        idx = np.linspace(0, len(surf_pts) - 1, 40_000, dtype=np.int64)
        surf_pts = surf_pts[idx]

    vn = vertex_normals(verts, tris)
    chosen: list[np.ndarray] = []
    clear_rel, cav_rel, deb_rel = 0.018, 0.008, 0.0015
    for scale in (1.0, 0.5, 0.25):
        cl = clear_rel * scale * diag
        cr = cav_rel * scale * diag
        dr = deb_rel * scale * diag
        chosen = []
        # Candidate interior points: inward normal offsets from random vertices + uniform bbox draws
        v_idx = rng.integers(0, len(verts), size=800)
        depths = rng.uniform(1.2 * cl, 4.0 * cl, size=800)
        cands_n = verts[v_idx] - depths[:, None] * vn[v_idx]
        cands_b = rng.uniform(lo + cl, np.maximum(hi - cl, lo + cl * 1.01), size=(400, 3))
        cands = np.vstack([cands_n, cands_b])
        for pt in cands:
            if len(chosen) >= 9:
                break
            d2 = float(np.min(np.sum((surf_pts - pt[None, :]) ** 2, axis=1)))
            if d2 < cl * cl:
                continue
            if any(float(np.linalg.norm(pt - prev)) < 2.4 * cr for prev in chosen):
                continue
            if _point_inside_closed_mesh(pt, v0, v1, v2):
                chosen.append(pt)
        if len(chosen) >= 9:
            break

    mid_x = 0.5 * (lo[0] + hi[0])
    labels = (cent[:, 0] >= mid_x).astype(np.int64)
    v_parts = []
    t_parts = []
    vo, to = split_into_unwelded_patches(verts, tris, labels, seam_eps=0.0)
    v_parts.append(vo)
    t_parts.append(to)
    off = len(vo)
    n_cav = min(5, len(chosen))
    n_deb = max(0, len(chosen) - n_cav)
    for pt in chosen[:n_cav]:
        vc, tc = _icosahedron(pt, cr, inward=True)
        v_parts.append(vc)
        t_parts.append(tc + off)
        off += len(vc)
    for pt in chosen[n_cav:n_cav + 4]:
        vd, td = _tetrahedron(pt, dr)
        v_parts.append(vd)
        t_parts.append(td + off)
        off += len(vd)
    return np.vstack(v_parts), np.vstack(t_parts), {
        "diag": diag, "cavities_added": n_cav, "debris_added": min(4, n_deb),
        "cavity_radius_rel": round(cr / diag, 5),
    }


def build_open_attacks(bench: Path, out: Path) -> dict[str, dict]:
    meta: dict[str, dict] = {}
    # atk4: arena-sf3d-tshirt with extreme +X 8% sleeve tip sliced open
    p_ts = dg2_resolve("arena-sf3d-tshirt", bench, bench)
    assert p_ts is not None
    v, t = read_welded_tris(p_ts)
    lo, hi = v.min(axis=0), v.max(axis=0)
    span = hi - lo
    cent = v[t].mean(axis=1)
    keep = cent[:, 0] <= (hi[0] - 0.08 * span[0])
    v4, t4 = largest_component(v, t[keep])
    p4 = out / "atk4_garment_open_sleeve.obj"
    write_obj(p4, v4, t4)
    meta["atk4_garment_open_sleeve"] = {"source": "arena-sf3d-tshirt", "cut": "cent.x > hi.x - 0.08*span.x",
                                        "faces": int(len(t4))}

    # atk5: t10k-53858-vase with top 8% along height (+Z) sliced open (vase mouth)
    p_va = dg2_resolve("t10k-53858-vase", bench, bench)
    assert p_va is not None
    v, t = read_welded_tris(p_va)
    lo, hi = v.min(axis=0), v.max(axis=0)
    span = hi - lo
    cent = v[t].mean(axis=1)
    keep = cent[:, 2] <= (hi[2] - 0.08 * span[2])
    v5, t5 = largest_component(v, t[keep])
    p5 = out / "atk5_open_vase_mouth.obj"
    write_obj(p5, v5, t5)
    meta["atk5_open_vase_mouth"] = {"source": "t10k-53858-vase", "cut": "cent.z > hi.z - 0.08*span.z",
                                    "faces": int(len(t5))}

    # atk6: t10k-70922-atari-cartridge-housing with central 30% x 30% rectangular window on +Z broad face
    # Coarse CAD triangles span the flat +Z wall, so uniformly midpoint-subdivide the whole mesh twice (manifold-preserving)
    # before cutting the rectangular window opening.
    p_ho = dg2_resolve("t10k-70922-atari-cartridge-housing", bench, bench)
    assert p_ho is not None
    v, t = read_welded_tris(p_ho)
    for _ in range(2):
        v_list = v.tolist()
        edge_mid: dict[tuple[int, int], int] = {}

        def mid_idx(a: int, b: int) -> int:
            k = (a, b) if a < b else (b, a)
            m = edge_mid.get(k)
            if m is None:
                m = len(v_list)
                v_list.append(((v_list[a][0] + v_list[b][0]) * 0.5,
                               (v_list[a][1] + v_list[b][1]) * 0.5,
                               (v_list[a][2] + v_list[b][2]) * 0.5))
                edge_mid[k] = m
            return m

        t_sub = []
        for a, b, c in t.tolist():
            ab, bc, ca = mid_idx(a, b), mid_idx(b, c), mid_idx(c, a)
            t_sub.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])
        v = np.asarray(v_list, dtype=np.float64)
        t = np.asarray(t_sub, dtype=np.int64)
    lo, hi = v.min(axis=0), v.max(axis=0)
    span = hi - lo
    mid = 0.5 * (lo + hi)
    cent = v[t].mean(axis=1)
    in_win = (((cent[:, 2] < lo[2] + 0.15 * span[2]) | (cent[:, 2] > hi[2] - 0.15 * span[2]))
              & (np.abs(cent[:, 0] - mid[0]) < 0.15 * span[0])
              & (np.abs(cent[:, 1] - mid[1]) < 0.15 * span[1]))
    v6, t6 = largest_component(v, t[~in_win])
    p6 = out / "atk6_housing_open_window.obj"
    write_obj(p6, v6, t6)
    meta["atk6_housing_open_window"] = {"source": "t10k-70922-atari-cartridge-housing",
                                        "cut": "2x midpoint-subdivided + central 30%x30% window on +Z wall",
                                        "faces": int(len(t6))}
    return meta


def resolve_model(mid: str, bench: Path, fixtures: Path) -> Path | None:
    if mid in ATK_RAW_MAP:
        return dg2_resolve(ATK_RAW_MAP[mid], bench, fixtures)
    for ext in (".obj", ".glb"):
        fp = fixtures / f"{mid}{ext}"
        if fp.is_file():
            return fp
    return dg2_resolve(mid, bench, fixtures)


def build_all(bench: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    dg2_fixtures.build(out)
    manifest: dict = {"pos": {}, "kenney": {}, "atk": {}}

    for z_id, (z_file, member) in KENNEY_ARCHIVE_MEMBERS.items():
        ext = Path(member).suffix.lower()
        dst = out / f"{z_id}{ext}"
        with zipfile.ZipFile(bench / "archives" / z_file) as zf:
            dst.write_bytes(zf.read(member))
        manifest["kenney"][z_id] = {"archive": z_file, "member": member, "path": str(dst)}

    for base in POS_BASES:
        src = dg2_resolve(base, bench, bench)
        if src is None:
            raise FileNotFoundError(f"missing base model {base}")
        v, t = read_welded_tris(src)
        va, ta, ma = build_ds_patches(v, t)
        ida = f"{base}__r7v_ds_patches"
        write_obj(out / f"{ida}.obj", va, ta)
        manifest["pos"][ida] = {"base": base, "variant": "ds_patches", "faces": int(len(ta)), **ma}

        vb, tb, mb = build_buried_debris(base, v, t)
        idb = f"{base}__r7v_buried_debris"
        write_obj(out / f"{idb}.obj", vb, tb)
        manifest["pos"][idb] = {"base": base, "variant": "buried_debris", "faces": int(len(tb)), **mb}

    manifest["atk"] = build_open_attacks(bench, out)
    (out / "r7v_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench", type=Path, default=Path.home() / ".cache" / "fymesher-bench")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    m = build_all(a.bench, a.out)
    print(json.dumps({"pos": len(m["pos"]), "kenney": len(m["kenney"]), "atk_built": len(m["atk"])}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
