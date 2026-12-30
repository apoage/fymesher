#!/usr/bin/env python3
"""FYM-FS5 scorer for the owner acceptance scene.

    python scene_scene_score.py label <variant dir>            per input triangle: nearest ground-truth part -> labels.npz + labels.json
    python scene_score.py stats <mesh.obj> [--ref <variant dir>]
                                                   topology facts (components, watertight, quad share, irregular vertices,
                                                   T-junctions, double walls) and, with --ref, per-part coverage: the
                                                   output's triangles nearest each true part (the soup's share included)

Library functions (tested in test_owner_scene_score.py on the tiny fixture, no Blender):
  nearest_part_labels, region_iou, best_iou_per_part, param_errors, t_junctions, double_walls, mesh_stats (scene_common)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scene_common import PART_ID, PARTS, face_areas, mesh_stats, read_obj, triangulate, weld  # noqa: E402


def sample_surface(V: np.ndarray, T: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    a = face_areas(V, T)
    rng = np.random.default_rng(seed)
    fi = rng.choice(len(T), size=n, p=a / a.sum())
    u, v = rng.random(n), rng.random(n)
    m = u + v > 1
    u[m], v[m] = 1 - u[m], 1 - v[m]
    A, B, C = V[T[fi, 0]], V[T[fi, 1]], V[T[fi, 2]]
    return A + u[:, None] * (B - A) + v[:, None] * (C - A)


def nearest_part_labels(Q: np.ndarray, parts: dict[str, tuple[np.ndarray, np.ndarray]], n_per_part: int = 60000,
                        seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Label = index (scene_common.PARTS) of the part whose surface is nearest each query point; distance too.
    Surfaces are represented by area-uniform samples (n_per_part each; resolution ~ sqrt(area / n))."""
    D = np.full((len(Q), len(PARTS)), np.inf)
    for name, (V, T) in parts.items():
        P = sample_surface(np.asarray(V, float), np.asarray(T, np.int64), n_per_part, seed + PART_ID[name])
        D[:, PART_ID[name]] = cKDTree(P).query(Q, k=1)[0]
    lab = np.argmin(D, axis=1)
    return lab.astype(np.int64), D[np.arange(len(Q)), lab]


def region_iou(pred: np.ndarray, true: np.ndarray, w: np.ndarray | None = None) -> dict[tuple[int, int], float]:
    """Area-weighted IoU of every (predicted region id, true part id) pair present. pred < 0 = unclaimed."""
    w = np.ones(len(true)) if w is None else np.asarray(w, float)
    out = {}
    for p in sorted(set(pred.tolist()) - {-1}):
        mp = pred == p
        for t in sorted(set(true.tolist())):
            mt = true == t
            inter = float(w[mp & mt].sum())
            if inter == 0:
                continue
            out[(int(p), int(t))] = inter / float(w[mp | mt].sum())
    return out


def best_iou_per_part(pred: np.ndarray, true: np.ndarray, w: np.ndarray | None = None) -> dict[str, dict]:
    """For every true part: the predicted region with the highest IoU (or none)."""
    ious = region_iou(pred, true, w)
    res = {}
    for t in sorted(set(true.tolist())):
        best = max(((v, p) for (p, tt), v in ious.items() if tt == t), default=(0.0, None))
        res[PARTS[t]] = {"iou": round(best[0], 4), "region": best[1]}
    return res


def _rel(a, b, scale):
    return abs(float(a) - float(b)) / max(abs(float(scale)), 1e-12)


def param_errors(family: str, found: dict, gt: dict) -> dict[str, float]:
    """Relative parameter errors of a found term against a ground-truth part (gt.json 'parts' entry).
    Scale for centres = the part's largest half extent / radius. Families: box (half extents sorted, so any axis
    order matches), sphere, cylinder (radius vs the elliptic section's mean semi-axis, height)."""
    e: dict[str, float] = {}
    if family in ("box", "box_with_bevel"):
        h_t = np.sort(np.asarray(gt["half_extents"], float))
        h_f = np.sort(np.asarray(found["half_extents"], float))
        s = float(h_t.max())
        e["half_extents_max_rel"] = float(np.max(np.abs(h_f - h_t)) / s)
        e["centre_rel"] = float(np.linalg.norm(np.asarray(found["centre"]) - np.asarray(gt["centre"])) / s)
        if gt.get("bevel"):
            e["bevel_r_rel"] = _rel(found.get("bevel_r", 0.0), gt["bevel"]["radius"], gt["bevel"]["radius"])
    elif family == "sphere":
        s = float(gt["radius"])
        e["radius_rel"] = _rel(found["radius"], gt["radius"], s)
        e["centre_rel"] = float(np.linalg.norm(np.asarray(found["centre"]) - np.asarray(gt["centre"])) / s)
    elif family == "cylinder":
        ax = gt["elliptic_section_semi_axes"]
        r_t = 0.5 * (ax[0] + ax[1])
        e["radius_rel"] = _rel(found["radius"], r_t, r_t)
        e["section_ellipticity_true"] = round(max(ax) / min(ax), 4)
        e["height_rel"] = _rel(found["height"], gt["height_after_squash"], gt["height_after_squash"])
        e["centre_rel"] = float(np.linalg.norm(np.asarray(found["centre"]) - np.asarray(gt["centre"])) / max(ax))
    else:
        raise ValueError(f"no parameter rule for family {family}")
    return {k: round(v, 4) for k, v in e.items()}


def t_junctions(V: np.ndarray, F: list[list[int]], rel_eps: float = 1e-5) -> int:
    """Vertices lying on the interior of a boundary edge they do not belong to (cracks a weld cannot close)."""
    V, F = weld(np.asarray(V, float), F)
    cnt: dict[tuple[int, int], int] = {}
    for f in F:
        for i in range(len(f)):
            a, b = f[i], f[(i + 1) % len(f)]
            k = (a, b) if a < b else (b, a)
            cnt[k] = cnt.get(k, 0) + 1
    bnd = np.asarray([k for k, c in cnt.items() if c == 1], np.int64).reshape(-1, 2)
    if len(bnd) == 0:
        return 0
    eps = rel_eps * float(np.linalg.norm(V.max(0) - V.min(0)))
    bv = np.unique(bnd)
    tree = cKDTree(V[bv])
    hits = set()
    for a, b in bnd:
        A, B = V[a], V[b]
        L = float(np.linalg.norm(B - A))
        if L <= 2 * eps:
            continue
        mid = (A + B) / 2
        for j in tree.query_ball_point(mid, L / 2 + eps):
            v = int(bv[j])
            if v in (a, b):
                continue
            t = float(np.dot(V[v] - A, B - A) / (L * L))
            if eps / L < t < 1 - eps / L and np.linalg.norm(A + t * (B - A) - V[v]) <= eps:
                hits.add(v)
    return len(hits)


def double_walls(V: np.ndarray, F: list[list[int]], rel_gap: float = 0.004, k: int = 16,
                 return_mask: bool = False) -> dict:
    """Faces with an opposite-facing face (normal dot < -0.9) within rel_gap x diag that shares no vertex with it: two
    skins lying back to back (a 'double wall'). Each face's centroid is tested against area-uniform samples of all
    faces (k nearest), so walls triangulated differently are found too. Returns the count and the area share."""
    V, F = weld(np.asarray(V, float), F)
    T = triangulate(F)
    if len(T) == 0:
        return {"faces": 0, "area_share": 0.0}
    C = V[T].mean(1)
    n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    a = 0.5 * np.linalg.norm(n, axis=1)
    n = n / np.maximum(2 * a, 1e-30)[:, None]
    gap = rel_gap * float(np.linalg.norm(V.max(0) - V.min(0)))
    ns = max(8 * len(T), 20000)
    rng = np.random.default_rng(0)
    fi = np.r_[np.arange(len(T)), rng.choice(len(T), size=ns, p=a / max(a.sum(), 1e-30))]
    u, v = rng.random(len(fi)), rng.random(len(fi))
    m = u + v > 1
    u[m], v[m] = 1 - u[m], 1 - v[m]
    u[:len(T)], v[:len(T)] = 1 / 3, 1 / 3
    P = V[T[fi, 0]] + u[:, None] * (V[T[fi, 1]] - V[T[fi, 0]]) + v[:, None] * (V[T[fi, 2]] - V[T[fi, 0]])
    d, j = cKDTree(P).query(C, k=min(k, len(P)))
    d, j = np.atleast_2d(d), np.atleast_2d(j)
    g = fi[j]                                                     # candidate faces
    near = (d <= gap) & (np.einsum("ij,ikj->ik", n, n[g]) < -0.9)
    bad = np.zeros(len(T), bool)
    for i in np.nonzero(near.any(1))[0]:
        for gg in np.unique(g[i][near[i]]):
            if not set(T[i]) & set(T[gg]):
                bad[i] = bad[gg] = True
                break
    out = {"faces": int(bad.sum()), "area_share": round(float(a[bad].sum() / a.sum()), 5)}
    if return_mask:        # FYM-FS8: where they are (triangle centroids of the welded mesh + the flag)
        out.update(tri_centroids=C, tri_bad=bad)
    return out


def load_parts(vdir: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out = {}
    for p in PARTS:
        f = vdir / "parts" / f"{p}.obj"
        if f.is_file():
            V, F = read_obj(f)
            out[p] = (V, triangulate(F))
    return out


def cmd_label(vdir: Path) -> dict:
    V, F = read_obj(vdir / "input.obj")
    T = triangulate(F)
    lab, dist = nearest_part_labels(V[T].mean(1), load_parts(vdir))
    a = face_areas(V, T)
    np.savez_compressed(vdir / "labels.npz", labels=lab.astype(np.int8), dist=dist.astype(np.float32))
    gt = json.loads((vdir / "gt.json").read_text())
    rep = {"input_triangles": int(len(T)), "parts": list(PARTS),
           "triangles_per_part": {PARTS[i]: int((lab == i).sum()) for i in range(len(PARTS))},
           "area_share_per_part": {PARTS[i]: round(float(a[lab == i].sum() / a.sum()), 4) for i in range(len(PARTS))},
           "dist_p95_rel_diag": round(float(np.percentile(dist, 95) / gt["scene_diag"]), 5),
           "rule": "nearest part surface (60k area-uniform samples per part) to the triangle centroid"}
    (vdir / "labels.json").write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n")
    return rep


def cmd_stats(mesh: Path, ref: Path | None) -> dict:
    V, F = read_obj(mesh)
    st = mesh_stats(V, F)
    st["t_junctions"] = t_junctions(V, F)
    st["double_walls"] = double_walls(V, F)
    if ref is not None:
        T = triangulate(F)
        lab, _ = nearest_part_labels(V[T].mean(1), load_parts(ref), n_per_part=20000)
        st["tris_nearest_part"] = {PARTS[i]: int((lab == i).sum()) for i in range(len(PARTS))}
    return st


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s1 = sub.add_parser("label")
    s1.add_argument("vdir", type=Path)
    s2 = sub.add_parser("stats")
    s2.add_argument("mesh", type=Path)
    s2.add_argument("--ref", type=Path, default=None)
    a = ap.parse_args(argv)
    rep = cmd_label(a.vdir) if a.cmd == "label" else cmd_stats(a.mesh, a.ref)
    print(json.dumps(rep, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
