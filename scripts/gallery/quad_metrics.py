#!/usr/bin/env python3
"""Quad mesh quality, singularity placement, and report aggregator for FYM-Q1.

Computes metrics that `fymesher` CLI does not emit directly on polygon OBJ outputs:
- quad share (by face count and by surface area), face/tri counts vs budget
- topology check (manifold, watertight, boundary/nonmanifold edges, components, Euler)
- irregular vertices (singularities): valence histogram + placement breakdown
  (near leftover triangles, on sharp creases, in smooth quad interior)
- quad quality: scaled Jacobian (min / p05 / mean / median / <0 / <0.5),
  corner angle deviation from 90 deg (mean / p95 / max),
  quad warp / non-planarity angle (mean / p95 / max),
  edge aspect ratio (mean / p95 / max + histogram)
- pulls field_report alignment & singularity stats from quad_report.json,
  and optionally merges bench-score and run.json timings/RSS.

Usage:
    python3 scripts/gallery/quad_metrics.py <lod_quads.obj> \
        [--budget N] [--quad-report quad_report.json --lod 0] \
        [--bench-score bench_score.json] [--run-json run.json] \
        [--crease-deg 35.0] [--out metrics.json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def load_poly_obj(path: str | Path) -> tuple[np.ndarray, list[list[int]]]:
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("f "):
                parts = line.split()[1:]
                idx: list[int] = []
                n = len(verts)
                for tok in parts:
                    raw = int(tok.split("/")[0])
                    idx.append(raw - 1 if raw > 0 else n + raw)
                if len(idx) >= 3:
                    faces.append(idx)
    v_arr = np.asarray(verts, dtype=np.float64) if verts else np.zeros((0, 3), dtype=np.float64)
    return v_arr, faces


def _unit(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = np.linalg.norm(v, axis=-1)
    safe = np.where(n > 1e-30, n, 1.0)
    return v / safe[..., None], n


def _face_normal_and_area(V: np.ndarray, face: list[int]) -> tuple[np.ndarray, float]:
    if len(face) == 3:
        a, b, c = V[face[0]], V[face[1]], V[face[2]]
        cr = np.cross(b - a, c - a)
        ln = float(np.linalg.norm(cr))
        return (cr / ln if ln > 1e-30 else np.zeros(3)), 0.5 * ln
    if len(face) == 4:
        p0, p1, p2, p3 = V[face[0]], V[face[1]], V[face[2]], V[face[3]]
        c1 = np.cross(p1 - p0, p2 - p0)
        c2 = np.cross(p2 - p0, p3 - p0)
        cr = c1 + c2
        ln = float(np.linalg.norm(cr))
        area = 0.5 * (float(np.linalg.norm(c1)) + float(np.linalg.norm(c2)))
        return (cr / ln if ln > 1e-30 else np.zeros(3)), area
    # General polygon fan from vertex 0
    p0 = V[face[0]]
    cr = np.zeros(3, dtype=np.float64)
    area = 0.0
    for k in range(1, len(face) - 1):
        c = np.cross(V[face[k]] - p0, V[face[k + 1]] - p0)
        cr += c
        area += 0.5 * float(np.linalg.norm(c))
    ln = float(np.linalg.norm(cr))
    return (cr / ln if ln > 1e-30 else np.zeros(3)), area


def compute_quad_metrics(
    V: np.ndarray,
    faces: list[list[int]],
    crease_deg: float = 35.0,
    budget_tris: int | None = None,
) -> dict[str, Any]:
    n_verts = int(len(V))
    n_faces = len(faces)
    quads = [f for f in faces if len(f) == 4]
    tris = [f for f in faces if len(f) == 3]
    ngons = [f for f in faces if len(f) > 4]
    n_quads = len(quads)
    n_tris = len(tris)
    n_ngons = len(ngons)
    tri_equiv = 2 * n_quads + n_tris + sum(len(f) - 2 for f in ngons)

    if n_faces == 0 or n_verts == 0:
        return {
            "empty": True,
            "n_verts": n_verts,
            "n_faces": n_faces,
            "n_quads": 0,
            "n_tris": 0,
            "tri_equiv": 0,
            "quad_share": 0.0,
            "quad_area_share": 0.0,
        }

    # Per-face normals, areas, edge incidences
    f_normals = np.zeros((n_faces, 3), dtype=np.float64)
    f_areas = np.zeros(n_faces, dtype=np.float64)
    edge_faces: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    used_verts: set[int] = set()
    vert_has_tri = np.zeros(n_verts, dtype=bool)
    vert_faces: list[list[int]] = [[] for _ in range(n_verts)]

    for fi, face in enumerate(faces):
        nrm, area = _face_normal_and_area(V, face)
        f_normals[fi] = nrm
        f_areas[fi] = area
        is_non_quad = len(face) != 4
        m = len(face)
        for k in range(m):
            a, b = face[k], face[(k + 1) % m]
            used_verts.add(a)
            vert_faces[a].append(fi)
            if is_non_quad:
                vert_has_tri[a] = True
            if a < b:
                edge_faces[(a, b)].append((fi, 1))
            else:
                edge_faces[(b, a)].append((fi, -1))

    total_area = float(f_areas.sum())
    quad_area = float(sum(f_areas[i] for i, f in enumerate(faces) if len(f) == 4))
    quad_share = n_quads / max(n_faces, 1)
    quad_area_share = quad_area / total_area if total_area > 1e-30 else 0.0

    # Topology & edge classification
    n_edges = len(edge_faces)
    boundary_edges = 0
    nonmanifold_edges = 0
    inconsistent_edges = 0
    valence = np.zeros(n_verts, dtype=np.int32)
    is_boundary_v = np.zeros(n_verts, dtype=bool)
    is_crease_v = np.zeros(n_verts, dtype=bool)
    cos_crease = math.cos(math.radians(crease_deg))
    crease_edges = 0

    for (a, b), inc in edge_faces.items():
        valence[a] += 1
        valence[b] += 1
        k = len(inc)
        if k == 1:
            boundary_edges += 1
            is_boundary_v[a] = True
            is_boundary_v[b] = True
        elif k > 2:
            nonmanifold_edges += 1
            is_crease_v[a] = True
            is_crease_v[b] = True
        else:
            (f0, d0), (f1, d1) = inc[0], inc[1]
            if d0 == d1:
                inconsistent_edges += 1
            dot_n = float(np.dot(f_normals[f0], f_normals[f1]))
            if dot_n < cos_crease:
                crease_edges += 1
                is_crease_v[a] = True
                is_crease_v[b] = True

    # Connected components (edge-adjacent faces)
    parent = list(range(n_faces))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry

    for inc in edge_faces.values():
        if len(inc) >= 2:
            f0 = inc[0][0]
            for fj, _ in inc[1:]:
                union(f0, fj)
    components = len({find(i) for i in range(n_faces)})

    # Pinch vertex check (vertex whose incident faces form >1 edge-connected fan)
    pinch_vertices = 0
    for v in used_verts:
        fs = vert_faces[v]
        if len(fs) <= 1:
            continue
        fset = set(fs)
        adj: dict[int, list[int]] = {fi: [] for fi in fs}
        for fi in fs:
            face = faces[fi]
            m = len(face)
            pos = face.index(v)
            for nb in (face[(pos - 1) % m], face[(pos + 1) % m]):
                key = (v, nb) if v < nb else (nb, v)
                for fj, _ in edge_faces[key]:
                    if fj != fi and fj in fset:
                        adj[fi].append(fj)
        seen: set[int] = set()
        fans = 0
        for fi in fs:
            if fi in seen:
                continue
            fans += 1
            stack = [fi]
            seen.add(fi)
            while stack:
                cur = stack.pop()
                for nxt in adj[cur]:
                    if nxt not in seen:
                        seen.add(nxt)
                        stack.append(nxt)
        if fans > 1:
            pinch_vertices += 1

    euler = len(used_verts) - n_edges + n_faces
    manifold = (nonmanifold_edges == 0) and (pinch_vertices == 0)
    watertight = manifold and (boundary_edges == 0) and (inconsistent_edges == 0)

    # Singularity / irregular vertex stats and placement
    val_hist: Counter[int] = Counter()
    interior_verts = 0
    boundary_verts = 0
    irr_interior = 0
    irr_boundary = 0
    irr_val3 = 0
    irr_val5 = 0
    irr_val6p = 0
    irr_other = 0
    irr_loc_near_tri = 0
    irr_loc_on_crease = 0
    irr_loc_smooth_quad = 0

    for v in used_verts:
        val = int(valence[v])
        if is_boundary_v[v]:
            boundary_verts += 1
            if val != 3:
                irr_boundary += 1
        else:
            interior_verts += 1
            val_hist[val] += 1
            if val != 4:
                irr_interior += 1
                if val == 3:
                    irr_val3 += 1
                elif val == 5:
                    irr_val5 += 1
                elif val >= 6:
                    irr_val6p += 1
                else:
                    irr_other += 1
                if vert_has_tri[v]:
                    irr_loc_near_tri += 1
                elif is_crease_v[v]:
                    irr_loc_on_crease += 1
                else:
                    irr_loc_smooth_quad += 1

    irr_share = irr_interior / max(interior_verts, 1)

    # Quad geometric quality (vectorized)
    if n_quads > 0:
        Q = np.asarray(quads, dtype=np.int64)
        P = V[Q]  # (nq, 4, 3)
        p0, p1, p2, p3 = P[:, 0], P[:, 1], P[:, 2], P[:, 3]
        # Edges around perimeter: e0=p1-p0, e1=p2-p1, e2=p3-p2, e3=p0-p3
        E = np.stack([p1 - p0, p2 - p1, p3 - p2, p0 - p3], axis=1)  # (nq, 4, 3)
        E_u, E_len = _unit(E)  # (nq, 4, 3), (nq, 4)

        # Quad reference normal from diagonals (p2 - p0) x (p3 - p1)
        nq_raw = np.cross(p2 - p0, p3 - p1)
        nq_u, _ = _unit(nq_raw)  # (nq, 3)

        # Scaled Jacobian per corner i: next = E_u[:, i], prev = -E_u[:, i-1]
        # sin(signed_angle_i) = dot(cross(next, prev), nq_u)
        # Note: with CCW order p0,p1,p2,p3, at p0: next = p1-p0, prev = p3-p0 = -E[:,3]
        # cross(p1-p0, p3-p0) points along +n_q
        sj_corners = np.zeros((n_quads, 4), dtype=np.float64)
        ang_corners = np.zeros((n_quads, 4), dtype=np.float64)
        for i in range(4):
            u_next = E_u[:, i]
            u_prev = -E_u[:, (i - 1) % 4]
            cr = np.cross(u_next, u_prev)
            s = np.einsum("ij,ij->i", cr, nq_u)
            c = np.clip(np.einsum("ij,ij->i", u_next, u_prev), -1.0, 1.0)
            sj_corners[:, i] = np.clip(s, -1.0, 1.0)
            # Reflex corners have s < 0 -> angle > 180 deg (360 - acos(c))
            raw_ang = np.degrees(np.arccos(c))
            ang_corners[:, i] = np.where(s >= 0.0, raw_ang, 360.0 - raw_ang)

        sj_quad = sj_corners.min(axis=1)
        ang_dev = np.abs(ang_corners - 90.0)

        # Aspect ratio: max_edge / min_edge
        e_min = np.maximum(E_len.min(axis=1), 1e-30)
        e_max = E_len.max(axis=1)
        ar = e_max / e_min

        # Aspect ratio histogram
        ar_bins = [1.0, 1.2, 1.5, 2.0, 3.0, 5.0, float("inf")]
        ar_labels = ["1.0-1.2", "1.2-1.5", "1.5-2.0", "2.0-3.0", "3.0-5.0", ">5.0"]
        ar_hist: dict[str, int] = {}
        for lo, hi, lbl in zip(ar_bins[:-1], ar_bins[1:], ar_labels):
            if math.isinf(hi):
                cnt = int(np.sum(ar >= lo))
            else:
                cnt = int(np.sum((ar >= lo) & (ar < hi)))
            ar_hist[lbl] = cnt

        # Warp / non-planarity: min diagonal fold angle
        n0a, _ = _unit(np.cross(p1 - p0, p2 - p0))
        n0b, _ = _unit(np.cross(p2 - p0, p3 - p0))
        d0 = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", n0a, n0b), -1.0, 1.0)))
        n1a, _ = _unit(np.cross(p1 - p0, p3 - p0))
        n1b, _ = _unit(np.cross(p2 - p1, p3 - p1))
        d1 = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", n1a, n1b), -1.0, 1.0)))
        warp = np.minimum(d0, d1)

        quad_quality = {
            "scaled_jacobian_min": float(sj_quad.min()),
            "scaled_jacobian_p05": float(np.percentile(sj_quad, 5)),
            "scaled_jacobian_median": float(np.median(sj_quad)),
            "scaled_jacobian_mean": float(sj_quad.mean()),
            "scaled_jacobian_lt_0_count": int(np.sum(sj_quad <= 0.0)),
            "scaled_jacobian_lt_05_share": float(np.mean(sj_quad < 0.5)),
            "angle_dev_mean_deg": float(ang_dev.mean()),
            "angle_dev_p95_deg": float(np.percentile(ang_dev, 95)),
            "angle_dev_max_deg": float(ang_dev.max()),
            "aspect_ratio_mean": float(ar.mean()),
            "aspect_ratio_median": float(np.median(ar)),
            "aspect_ratio_p95": float(np.percentile(ar, 95)),
            "aspect_ratio_max": float(ar.max()),
            "aspect_ratio_hist": ar_hist,
            "warp_mean_deg": float(warp.mean()),
            "warp_p95_deg": float(np.percentile(warp, 95)),
            "warp_max_deg": float(warp.max()),
        }
    else:
        quad_quality = {
            "scaled_jacobian_min": None,
            "scaled_jacobian_p05": None,
            "scaled_jacobian_median": None,
            "scaled_jacobian_mean": None,
            "scaled_jacobian_lt_0_count": 0,
            "scaled_jacobian_lt_05_share": None,
            "angle_dev_mean_deg": None,
            "angle_dev_p95_deg": None,
            "angle_dev_max_deg": None,
            "aspect_ratio_mean": None,
            "aspect_ratio_median": None,
            "aspect_ratio_p95": None,
            "aspect_ratio_max": None,
            "aspect_ratio_hist": {},
            "warp_mean_deg": None,
            "warp_p95_deg": None,
            "warp_max_deg": None,
        }

    out: dict[str, Any] = {
        "empty": False,
        "n_verts": n_verts,
        "used_verts": len(used_verts),
        "n_faces": n_faces,
        "n_quads": n_quads,
        "n_tris": n_tris,
        "n_ngons": n_ngons,
        "tri_equiv": tri_equiv,
        "budget_tris": budget_tris,
        "budget_ratio": (tri_equiv / budget_tris) if budget_tris else None,
        "quad_share": quad_share,
        "quad_area_share": quad_area_share,
        "topology": {
            "manifold": manifold,
            "watertight": watertight,
            "boundary_edges": boundary_edges,
            "nonmanifold_edges": nonmanifold_edges,
            "inconsistent_edges": inconsistent_edges,
            "pinch_vertices": pinch_vertices,
            "components": components,
            "euler": euler,
            "genus_if_closed_single": (1 - euler // 2) if (watertight and components == 1) else None,
            "crease_edges": crease_edges,
        },
        "singularities": {
            "interior_verts": interior_verts,
            "boundary_verts": boundary_verts,
            "irregular_interior_count": irr_interior,
            "irregular_interior_share": irr_share,
            "irregular_boundary_count": irr_boundary,
            "valence_3": irr_val3,
            "valence_5": irr_val5,
            "valence_6plus": irr_val6p,
            "valence_other": irr_other,
            "valence_hist": {str(k): int(v) for k, v in sorted(val_hist.items())},
            "placement": {
                "near_leftover_tri": irr_loc_near_tri,
                "on_crease": irr_loc_on_crease,
                "smooth_quad_interior": irr_loc_smooth_quad,
            },
        },
        "quad_quality": quad_quality,
    }
    return out


def extract_field_report(
    quad_report: dict[str, Any], lod: int = 0, run_json: dict[str, Any] | None = None
) -> dict[str, Any]:
    rep = quad_report.get("report", quad_report)
    fld = rep.get("field") or {}
    if not fld and run_json:
        for st in run_json.get("steps") or []:
            if st.get("module") == "field.cross":
                det = (st.get("report") or {}).get("detail") or {}
                fld = det.get("report") or {}
                break
    lods = rep.get("lods") or []
    lod_rep = lods[lod] if lod < len(lods) else {}
    return {
        "field_singularities": fld.get("singularities"),
        "field_euler": fld.get("euler"),
        "field_euler_min": fld.get("euler_min_singularities"),
        "field_align_raw_mean_deg": (fld.get("align_raw") or {}).get("mean_deg"),
        "field_align_raw_p95_deg": (fld.get("align_raw") or {}).get("p95_deg"),
        "field_align_chord_mean_deg": (fld.get("align_chord") or {}).get("mean_deg"),
        "field_align_chord_p95_deg": (fld.get("align_chord") or {}).get("p95_deg"),
        "field_chain_edges": fld.get("chain_edges"),
        "field_cluster_edges": fld.get("cluster_edges"),
        "work_faces": rep.get("work_faces"),
        "close_triggered": (rep.get("close") or {}).get("triggered"),
        "close_chi_in": (rep.get("close") or {}).get("chi_in"),
        "close_radius": (rep.get("close") or {}).get("radius"),
        "tri_fallback": lod_rep.get("tri_fallback"),
        "flipped_vs_high": lod_rep.get("flipped_vs_high"),
        "walk_pairs": lod_rep.get("walk_pairs"),
        "walk_failed": lod_rep.get("walk_failed"),
        "seconds_total": quad_report.get("seconds", rep.get("seconds_total")),
        "peak_rss_mb": quad_report.get("peak_rss_mb"),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Compute quad mesh quality & singularity metrics.")
    ap.add_argument("obj", help="Path to polygon OBJ (e.g. lod0_quads_v01.obj)")
    ap.add_argument("--budget", type=int, default=None, help="Target triangle budget (a quad = 2 tris)")
    ap.add_argument("--quad-report", default=None, help="Path to quad_report.json")
    ap.add_argument("--lod", type=int, default=0, help="LOD index inside quad_report.json")
    ap.add_argument("--bench-score", default=None, help="Path to fymesher bench-score JSON")
    ap.add_argument("--run-json", default=None, help="Path to fymesher run run.json")
    ap.add_argument("--crease-deg", type=float, default=35.0, help="Dihedral threshold for crease vertices")
    ap.add_argument("--out", default=None, help="Write JSON output to file (default: stdout)")
    args = ap.parse_args()

    V, faces = load_poly_obj(args.obj)
    res = compute_quad_metrics(V, faces, crease_deg=args.crease_deg, budget_tris=args.budget)
    res["obj"] = str(args.obj)

    rj_data = None
    if args.run_json:
        with open(args.run_json, "r", encoding="utf-8") as f:
            rj_data = json.load(f)
        res["run"] = {
            "recipe": rj_data.get("recipe"),
            "seconds": rj_data.get("seconds"),
            "peak_rss_mb": rj_data.get("peak_rss_mb"),
            "faces_in": rj_data.get("faces_in"),
            "faces_out": rj_data.get("faces_out"),
        }

    if args.quad_report:
        with open(args.quad_report, "r", encoding="utf-8") as f:
            qr = json.load(f)
        res["pipeline"] = extract_field_report(qr, lod=args.lod, run_json=rj_data)

    if args.bench_score:
        with open(args.bench_score, "r", encoding="utf-8") as f:
            bs = json.load(f)
        m = bs.get("metrics") or {}
        res["bench_score"] = {
            "status": bs.get("status"),
            "mean_vis": m.get("mean_vis"),
            "p99_vis": m.get("p99_vis"),
            "haus_vis": m.get("haus_vis"),
            "mean_all": m.get("mean_all"),
            "haus_all": m.get("haus_all"),
            "normal_dev_vis_deg": m.get("normal_dev_vis_deg"),
            "sil_iou_mean": m.get("sil_iou_mean"),
            "sil_iou_min": m.get("sil_iou_min"),
            "sil_contour_px_mean": m.get("sil_contour_px_mean"),
            "hidden_tri_share": m.get("hidden_tri_share"),
            "hidden_area_share": m.get("hidden_area_share"),
            "sliver_area_share": m.get("sliver_area_share"),
            "manifold": m.get("manifold"),
            "watertight": m.get("watertight"),
            "components_out": m.get("components_out"),
            "boundary_edges": m.get("boundary_edges"),
        }

    text = json.dumps(res, indent=2) + "\n"
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
