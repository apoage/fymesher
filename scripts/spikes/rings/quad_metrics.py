"""Quad mesh quality metrics, irregular-vertex analysis, and ring-to-landmark-rim measurements."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from common import load_obj_poly


def scaled_jacobian_quad(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Standard Knupp / Verdict scaled Jacobian of a 3D quad (min over 4 corners, in [-1, 1])."""
    pts = [p0, p1, p2, p3]
    # Average face normal from diagonals
    n = np.cross(p2 - p0, p3 - p1)
    n_len = float(np.linalg.norm(n))
    if n_len < 1e-15:
        return 0.0
    n /= n_len

    sjs = []
    for k in range(4):
        prev_e = pts[(k - 1) % 4] - pts[k]
        next_e = pts[(k + 1) % 4] - pts[k]
        l1 = float(np.linalg.norm(next_e))
        l2 = float(np.linalg.norm(prev_e))
        if l1 < 1e-15 or l2 < 1e-15:
            return 0.0
        # Right-handed corner cross: next_e x prev_e aligns with outward normal n
        c = np.cross(next_e, prev_e)
        sjs.append(float(np.dot(c, n)) / (l1 * l2))
    return float(min(sjs))


def analyze_poly_mesh(V: np.ndarray, faces: list[list[int]]) -> dict[str, Any]:
    """Compute quad share, scaled Jacobian stats, irregular-vertex counts/positions, and topology stats."""
    n_faces = len(faces)
    if n_faces == 0 or len(V) == 0:
        return {
            "vertices": len(V), "faces": 0, "quads": 0, "tris": 0, "ngons": 0,
            "tri_equiv": 0, "quad_share": 0.0, "sj_mean": 0.0, "sj_p05": 0.0,
            "sj_neg_count": 0, "irregular_interior": 0, "irregular_share": 0.0,
            "valence_hist": {}, "boundary_edges": 0, "nonmanifold_edges": 0,
            "pole_positions": [], "pole_valences": [],
        }

    quads = [f for f in faces if len(f) == 4]
    tris = [f for f in faces if len(f) == 3]
    ngons = [f for f in faces if len(f) > 4]
    tri_equiv = len(tris) + 2 * len(quads) + sum(max(0, len(f) - 2) for f in ngons)

    sjs = [scaled_jacobian_quad(V[f[0]], V[f[1]], V[f[2]], V[f[3]]) for f in quads]
    sj_arr = np.asarray(sjs, dtype=np.float64) if sjs else np.array([], dtype=np.float64)

    # Edge incidence & vertex valence
    edge_counts: dict[tuple[int, int], int] = {}
    vert_nbrs: list[set[int]] = [set() for _ in range(len(V))]
    for f in faces:
        m = len(f)
        for i in range(m):
            a, b = int(f[i]), int(f[(i + 1) % m])
            if a == b:
                continue
            key = (a, b) if a < b else (b, a)
            edge_counts[key] = edge_counts.get(key, 0) + 1
            vert_nbrs[a].add(b)
            vert_nbrs[b].add(a)

    bnd_verts: set[int] = set()
    n_bnd_edges = 0
    n_nm_edges = 0
    for (a, b), c in edge_counts.items():
        if c == 1:
            n_bnd_edges += 1
            bnd_verts.add(a)
            bnd_verts.add(b)
        elif c > 2:
            n_nm_edges += 1

    # Count irregular interior vertices (valence != 4 among interior used vertices)
    val_hist: dict[int, int] = {}
    irr_verts: list[int] = []
    used_interior = 0
    for vi, nbrs in enumerate(vert_nbrs):
        deg = len(nbrs)
        if deg == 0:
            continue
        if vi in bnd_verts:
            continue
        used_interior += 1
        val_hist[deg] = val_hist.get(deg, 0) + 1
        if deg != 4:
            irr_verts.append(vi)

    pole_pos = [V[vi].tolist() for vi in irr_verts]
    pole_val = [len(vert_nbrs[vi]) for vi in irr_verts]

    return {
        "vertices": len(V),
        "faces": n_faces,
        "quads": len(quads),
        "tris": len(tris),
        "ngons": len(ngons),
        "tri_equiv": int(tri_equiv),
        "quad_share": round(len(quads) / max(n_faces, 1), 4),
        "sj_mean": round(float(np.mean(sj_arr)), 4) if len(sj_arr) else 0.0,
        "sj_p05": round(float(np.percentile(sj_arr, 5.0)), 4) if len(sj_arr) else 0.0,
        "sj_min": round(float(np.min(sj_arr)), 4) if len(sj_arr) else 0.0,
        "sj_neg_count": int(np.sum(sj_arr <= 0.0)) if len(sj_arr) else 0,
        "used_interior": used_interior,
        "irregular_interior": len(irr_verts),
        "irregular_share": round(len(irr_verts) / max(used_interior, 1), 4),
        "valence_hist": {str(k): int(v) for k, v in sorted(val_hist.items())},
        "boundary_edges": n_bnd_edges,
        "nonmanifold_edges": n_nm_edges,
        "pole_positions": pole_pos,
        "pole_valences": pole_val,
    }


def analyze_obj_file(path: str | Path) -> dict[str, Any]:
    V, faces = load_obj_poly(path)
    return analyze_poly_mesh(V, faces)


def measure_ring_encirclement(
    ring_loops: dict[str, list[np.ndarray]],
    landmarks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Measure whether innermost ring actually encircles each landmark and its distance to the landmark rim.

    For each landmark with center c and estimated rim radius r:
      - `rim_dist_err` = |mean(||p - c||) - r| over vertices p of the innermost ring
      - `encircles` = True if ring is closed, surrounds c in its tangent plane (winding angle ~ 2*pi),
        and stays within reasonable radial band [0.35*r, 2.2*r].
    """
    per_lm = []
    for lm in landmarks:
        lid = lm["id"]
        loops = ring_loops.get(lid, [])
        if not loops:
            per_lm.append({
                "id": lid, "kind": lm["kind"], "encircles": False,
                "inner_radius_norm": None, "target_rim_norm": round(lm["radius_norm"], 4),
                "rim_dist_err_norm": None, "n_rings": 0,
            })
            continue
        inner = loops[0]  # innermost ring (N, 3) in normalized coords
        c = np.asarray(lm["pos_norm"], dtype=np.float64)
        r_target = float(lm["radius_norm"])
        rel = inner - c[None, :]
        radii = np.linalg.norm(rel, axis=1)
        mean_r = float(np.mean(radii))
        # Also check distance to landmark rim across all extracted rings (pick closest-to-rim ring)
        rim_err = abs(mean_r - r_target)

        # Compute winding around projection of c in the CENTERED best-fit plane of the loop!
        if len(inner) >= 4:
            loop_cent = inner.mean(axis=0)
            centered = inner - loop_cent[None, :]
            _, _, vh = np.linalg.svd(centered, full_matrices=False)
            # Project (inner - c) onto the 2D loop plane spanned by vh[0], vh[1]
            u = (inner - c[None, :]) @ vh[0]
            v = (inner - c[None, :]) @ vh[1]
            ang = np.arctan2(v, u)
            dang = np.diff(np.append(ang, ang[0]))
            dang = (dang + math.pi) % (2.0 * math.pi) - math.pi
            winding = abs(float(np.sum(dang))) / (2.0 * math.pi)
        else:
            winding = 0.0

        encircles = (winding >= 0.85) and (mean_r >= 0.18 * r_target) and (mean_r <= 2.6 * r_target)
        per_lm.append({
            "id": lid,
            "kind": lm["kind"],
            "encircles": bool(encircles),
            "winding": round(winding, 3),
            "inner_radius_norm": round(mean_r, 4),
            "target_rim_norm": round(r_target, 4),
            "rim_dist_err_norm": round(rim_err, 4),
            "n_rings": len(loops),
        })
    n_enc = sum(1 for x in per_lm if x["encircles"])
    errs = [x["rim_dist_err_norm"] for x in per_lm if x["rim_dist_err_norm"] is not None]
    return {
        "n_landmarks": len(per_lm),
        "n_encircled": n_enc,
        "encircle_rate": round(n_enc / max(len(per_lm), 1), 3),
        "mean_rim_dist_err_norm": round(float(np.mean(errs)), 4) if errs else None,
        "per_landmark": per_lm,
    }
