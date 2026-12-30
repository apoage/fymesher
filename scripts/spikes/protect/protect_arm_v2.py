#!/usr/bin/env python3
"""FYM-X2v: Native-controls structure-protected decimation arm (`--controls` schema v1).

Emits a native FYM-X2 controls JSON document instead of steering through face weights:
  - Rims, strict plane boundaries, and cylinder/cone/revolve rings as `protected_curves`
    (graph-decomposed into maximal non-branching chains/cycles so shared seams coarsen along
    themselves instead of locking every shared vertex as a crossing)
  - Sharp 3-plane and planar-loop corners as `locked_vertices` / curve `corners`
  - Planar interior edges as low `edge_cost` multipliers (collapsing wasted flat triangles first)
  - A STRICTER planar gate that never labels smooth organic / photoscan regions as planar:
      * Clean meshes (`not is_noisy`): keep a planar patch iff
            bnd_sharp18_or_open >= 0.55  AND  flat_ratio <= 0.015
            AND  res_p95_rel <= 0.0016   AND  raw_ang_mean <= 2.5 deg
      * Noisy meshes (`is_noisy`): keep a planar patch iff
            bnd_sharp18_or_open >= 0.50  AND  flat_ratio <= 0.029
            AND  res_p95_rel <= 0.0032
        AND total surviving planar area share >= 0.15 across the mesh.

Usage:
  protect_arm_v2.py <in> --budget N -o out.obj [--fymesher-bin PATH]
                    [--engine qem90|cli] [--controls-out FILE] [--report FILE]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import shutil
import sys
import tempfile
import time
import types
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

# `detect.py` imports 4 pure-numpy 2D polygon helpers from `emit_mesh.py`, which has a top-level
# `import manifold3d` unused by structure detection; stub only if absent so `.venv` works directly.
if "manifold3d" not in sys.modules and importlib.util.find_spec("manifold3d") is None:
    sys.modules["manifold3d"] = types.ModuleType("manifold3d")

PROTECT_DIR = Path(__file__).resolve().parent
REPO_ROOT = PROTECT_DIR.parents[2]
STRUCT_DIR = REPO_ROOT / "scripts/spikes/structure"
for _d in (str(PROTECT_DIR), str(STRUCT_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

from detect import detect_structure, summary_json_safe  # noqa: E402
from mesh_io import (  # noqa: E402
    build_edge_adjacency,
    face_normals_areas,
    find_fymesher_bin,
    load_mesh_and_visibility,
    parse_obj_fast,
    run_bounded,
    weld_exact_ordered,
    write_obj_fast,
)
from pipeline import directed_boundary_loops  # noqa: E402

# ---------------------------------------------------------------- Stricter planar gate (explicit constants)

STRICT_PLANAR_GATE = {
    "clean_min_bnd_sharp18_or_open": 0.55,
    "clean_max_flat_ratio": 0.015,
    "clean_max_res_p95_rel": 0.0016,
    "clean_max_raw_ang_mean_deg": 2.5,
    "noisy_min_bnd_sharp18_or_open": 0.50,
    "noisy_max_flat_ratio": 0.029,
    "noisy_max_res_p95_rel": 0.0032,
    "noisy_min_total_planar_share": 0.15,
    "sharp_dihedral_deg": 18.0,
}


def filter_planes_strict(
    V: np.ndarray,
    F: np.ndarray,
    det: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Apply the stricter planar gate so smooth organic / photoscan regions are never labeled planar."""
    planes_in = det.get("planes", [])
    if not planes_in or len(F) == 0:
        return [], {
            "gate": STRICT_PLANAR_GATE,
            "is_noisy": bool(det.get("is_noisy", False)),
            "planes_in": len(planes_in),
            "planes_kept": 0,
            "planar_area_share_kept": 0.0,
            "rejected_mesh_level": False,
        }

    is_noisy = bool(det.get("is_noisy", False))
    fn, area = face_normals_areas(V, F)
    tot_area = max(float(area.sum()), 1e-18)
    _, fa, fb, ie, bnd = build_edge_adjacency(F)

    edge_dots = np.clip(np.einsum("ij,ij->i", fn[fa], fn[fb]), -1.0, 1.0) if len(fa) > 0 else np.zeros(0)
    edge_lens = np.linalg.norm(V[ie[:, 1]] - V[ie[:, 0]], axis=1) if len(ie) > 0 else np.zeros(0)
    f_adj: list[list[tuple[int, float, float]]] = [[] for _ in range(len(F))]
    for ei, (a_i, b_i) in enumerate(zip(fa, fb)):
        ia, ib = int(a_i), int(b_i)
        dt, ln = float(edge_dots[ei]), float(edge_lens[ei])
        f_adj[ia].append((ib, dt, ln))
        f_adj[ib].append((ia, dt, ln))
    bnd_set = {(min(int(a), int(b)), max(int(a), int(b))) for a, b in bnd}
    cos_sharp = math.cos(math.radians(STRICT_PLANAR_GATE["sharp_dihedral_deg"]))

    kept: list[dict[str, Any]] = []
    for pl in planes_in:
        fids = pl["fids"]
        fset = set(int(x) for x in fids)
        n_p = np.asarray(pl["n"], dtype=np.float64)
        raw_dots = np.clip(np.abs(fn[fids] @ n_p), 0.0, 1.0)
        raw_ang_mean = float(np.degrees(np.arccos(raw_dots)).mean())

        tot_bl = 0.0
        sharp_or_open_bl = 0.0
        for fi in fids:
            tri = F[int(fi)]
            for k in range(3):
                u, v = int(tri[k]), int(tri[(k + 1) % 3])
                ek = (u, v) if u < v else (v, u)
                if ek in bnd_set:
                    el = float(np.linalg.norm(V[v] - V[u]))
                    tot_bl += el
                    sharp_or_open_bl += el
            for nb, dt, el in f_adj[int(fi)]:
                if nb not in fset:
                    tot_bl += el
                    if dt < cos_sharp:
                        sharp_or_open_bl += el

        bnd_sh = sharp_or_open_bl / max(tot_bl, 1e-12)
        flat_r = float(pl["flat_ratio"])
        res95 = float(pl["res_p95_rel"])

        if is_noisy:
            ok = (
                bnd_sh >= STRICT_PLANAR_GATE["noisy_min_bnd_sharp18_or_open"]
                and flat_r <= STRICT_PLANAR_GATE["noisy_max_flat_ratio"]
                and res95 <= STRICT_PLANAR_GATE["noisy_max_res_p95_rel"]
            )
        else:
            ok = (
                bnd_sh >= STRICT_PLANAR_GATE["clean_min_bnd_sharp18_or_open"]
                and flat_r <= STRICT_PLANAR_GATE["clean_max_flat_ratio"]
                and res95 <= STRICT_PLANAR_GATE["clean_max_res_p95_rel"]
                and raw_ang_mean <= STRICT_PLANAR_GATE["clean_max_raw_ang_mean_deg"]
            )
        if ok:
            pl_copy = dict(pl)
            pl_copy["bnd_sharp18_or_open"] = round(bnd_sh, 4)
            pl_copy["raw_ang_mean_deg"] = round(raw_ang_mean, 3)
            kept.append(pl_copy)

    kept_area = sum(float(area[pl["fids"]].sum()) for pl in kept)
    kept_share = kept_area / tot_area
    rejected_mesh_level = False
    if is_noisy and kept and kept_share < STRICT_PLANAR_GATE["noisy_min_total_planar_share"]:
        kept = []
        kept_share = 0.0
        rejected_mesh_level = True

    return kept, {
        "gate": STRICT_PLANAR_GATE,
        "is_noisy": is_noisy,
        "planes_in": len(planes_in),
        "planes_kept": len(kept),
        "planar_area_share_kept": round(kept_share, 4),
        "rejected_mesh_level": rejected_mesh_level,
    }


# ---------------------------------------------------------------- Graph decomposition into valid ProtectedCurves

def _mesh_edge_set(F: np.ndarray) -> set[tuple[int, int]]:
    edges: set[tuple[int, int]] = set()
    for a, b, c in F:
        ia, ib, ic = int(a), int(b), int(c)
        for u, v in ((ia, ib), (ib, ic), (ic, ia)):
            if u != v:
                edges.add((u, v) if u < v else (v, u))
    return edges


def decompose_edges_to_curves(
    edge_set: set[tuple[int, int]],
    corner_set: set[int],
) -> tuple[list[dict[str, Any]], int]:
    """Decompose an undirected set of mesh edges into valid non-branching `protected_curves`.

    Shared plane-plane edges appear once as a single open chain between junctions, so interior
    vertices along a straight shared seam are NOT locked as crossings and coarsen cleanly.
    Returns `(curves, implied_locked_count)`.
    """
    if not edge_set:
        return [], 0

    adj: dict[int, list[int]] = defaultdict(list)
    for u, v in sorted(edge_set):
        if u == v:
            continue
        adj[u].append(v)
        adj[v].append(u)
    for v in adj:
        adj[v].sort()

    visited_edges: set[tuple[int, int]] = set()
    curves: list[dict[str, Any]] = []

    def ekey(a: int, b: int) -> tuple[int, int]:
        return (a, b) if a < b else (b, a)

    # 1. Open chains starting from every junction vertex (degree != 2)
    junctions = sorted(v for v, nbs in adj.items() if len(nbs) != 2)
    jset = set(junctions)

    for start in junctions:
        for nb in adj[start]:
            ek = ekey(start, nb)
            if ek in visited_edges:
                continue
            chain = [start, nb]
            visited_edges.add(ek)
            prev, cur = start, nb
            while cur not in jset:
                nbs = adj[cur]
                nxt = nbs[0] if nbs[1] == prev else nbs[1]
                ek2 = ekey(cur, nxt)
                if ek2 in visited_edges:
                    break
                visited_edges.add(ek2)
                chain.append(nxt)
                prev, cur = cur, nxt
                if cur == start:
                    break

            # Handle tear-drop loop starting and ending at the same junction `start`:
            # split at its midpoint into two simple open chains (open curves may not repeat a vertex).
            if len(chain) >= 3 and chain[0] == chain[-1]:
                mid_i = len(chain) // 2
                c1 = chain[: mid_i + 1]
                c2 = chain[mid_i:]
                for sub in (c1, c2):
                    if len(sub) >= 2 and len(set(sub)) == len(sub):
                        sub_corners = sorted(v for v in sub[1:-1] if v in corner_set)
                        curves.append({"vertices": sub, "closed": False, "corners": sub_corners})
            elif len(chain) >= 2 and len(set(chain)) == len(chain):
                c_corners = sorted(v for v in chain[1:-1] if v in corner_set)
                curves.append({"vertices": chain, "closed": False, "corners": c_corners})

    # 2. Remaining degree-2 components are simple closed cycles
    for v0 in sorted(adj.keys()):
        for nb in adj[v0]:
            ek = ekey(v0, nb)
            if ek in visited_edges:
                continue
            cyc = [v0]
            visited_edges.add(ek)
            prev, cur = v0, nb
            while cur != v0:
                cyc.append(cur)
                nbs = adj[cur]
                if len(nbs) != 2:
                    break
                nxt = nbs[0] if nbs[1] == prev else nbs[1]
                ek2 = ekey(cur, nxt)
                if ek2 in visited_edges:
                    if nxt == v0:
                        cur = v0
                    break
                visited_edges.add(ek2)
                prev, cur = cur, nxt
            if cur == v0 and len(cyc) >= 3 and len(set(cyc)) == len(cyc):
                c_corners = sorted(v for v in cyc if v in corner_set)
                curves.append({"vertices": cyc, "closed": True, "corners": c_corners})
            elif len(cyc) >= 2 and len(set(cyc)) == len(cyc):
                c_corners = sorted(v for v in cyc[1:-1] if v in corner_set)
                curves.append({"vertices": cyc, "closed": False, "corners": c_corners})

    # Count vertices implicitly locked by these curves (open ends, corners, crossings)
    seen: set[int] = set()
    imp_locked: set[int] = set()
    for c in curves:
        vs = c["vertices"]
        if not c["closed"]:
            imp_locked.add(vs[0])
            imp_locked.add(vs[-1])
        imp_locked.update(c["corners"])
        for v in vs:
            if v in seen:
                imp_locked.add(v)
            seen.add(v)
    return curves, len(imp_locked)


# ---------------------------------------------------------------- Build FYM-X2 `--controls` JSON

def _extract_cylinder_rings(
    V: np.ndarray,
    F: np.ndarray,
    det: dict[str, Any],
    mesh_edges: set[tuple[int, int]],
) -> list[dict[str, Any]]:
    """Extract near-planar end/profile rings from detected cylinders, cones, and revolves."""
    nf = len(F)
    diag = max(float(det["diag"]), 1e-9)
    rings: list[dict[str, Any]] = []

    def _collect_from(prim_list: list[dict[str, Any]], kind: str, z_tol_rel: float) -> None:
        for pr in prim_list:
            fids = pr["fids"]
            c0 = np.asarray(pr["c"], dtype=np.float64)
            ax = np.asarray(pr["axis"], dtype=np.float64)
            rlab = np.zeros(nf, dtype=np.int8)
            rlab[fids] = 1
            for cyc, closed in directed_boundary_loops(F, rlab, 1):
                if len(cyc) < 6:
                    continue
                z_ring = (V[cyc] - c0) @ ax
                if float(np.std(z_ring)) >= z_tol_rel * diag:
                    continue
                n = len(cyc)
                segs = n if closed else n - 1
                edges = []
                valid = True
                for i in range(segs):
                    u, v = int(cyc[i]), int(cyc[(i + 1) % n])
                    ek = (u, v) if u < v else (v, u)
                    if ek not in mesh_edges:
                        valid = False
                        break
                    edges.append(ek)
                if valid and edges:
                    r_est = float(pr.get("r", 0.05 * diag))
                    rings.append({
                        "kind": kind,
                        "priority": 35.0 + 15.0 * float(pr.get("area_share", 0.0)) + 10.0 * (r_est / diag),
                        "edges": edges,
                        "closed": bool(closed),
                        "n_verts": n,
                    })

    _collect_from(det.get("cylinders", []), "cylinder_ring", 0.03)
    _collect_from(det.get("cones", []), "cone_ring", 0.03)
    _collect_from(det.get("revolves", []), "revolve_ring", 0.04)
    return rings


def build_controls_v2(
    V: np.ndarray,
    F: np.ndarray,
    det: dict[str, Any],
    budget: int,
    vis_scores: np.ndarray | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Convert strict partial structure into a valid FYM-X2 `--controls` JSON document (schema version 1)."""
    nf = len(F)
    nv = len(V)
    diag = max(float(det["diag"]), 1e-9)
    is_noisy = bool(det.get("is_noisy", False))
    budget = max(4, int(budget))
    budget_ratio = float(budget) / max(float(nf), 1.0)

    strict_planes, planar_gate_info = filter_planes_strict(V, F, det)
    strict_plane_ids = {pl["id"] for pl in strict_planes}
    mesh_edges = _mesh_edge_set(F)

    # Gather rims and cylinder/cone/revolve rings
    rims_raw = det.get("curves", {}).get("rim_circles", [])
    cyl_rings = _extract_cylinder_rings(V, F, det, mesh_edges)

    has_planes = len(strict_planes) > 0
    has_rims = len(rims_raw) > 0
    has_rings = len(cyl_rings) > 0

    if not (has_planes or has_rims or has_rings):
        return {"version": 1}, {
            "mode": "unstructured_passthrough",
            "planar_gate": planar_gate_info,
            "n_locked_explicit": 0,
            "n_curves": 0,
            "n_curve_edges": 0,
            "n_edge_cost": 0,
            "curve_tol": None,
            "strict_planes_used": 0,
            "rims_used": 0,
            "rings_used": 0,
        }

    # Target triangle edge length at `budget` faces: sub-resolution features (< 2.5 * L_target perimeter)
    # should not be protected as curves at this budget or they lock up triangles needed by macro geometry.
    tot_area = max(float(det.get("total_area", 0.0)), 1e-18)
    l_target = math.sqrt(4.0 * tot_area / (math.sqrt(3.0) * max(budget, 4)))

    # Conservative budget-aware lock/curve ceilings so controls guide QEM without stalling or starving curved shells.
    max_curve_locks = max(0, int(round(0.04 * budget)))
    max_explicit_corners = max(0, int(round(0.025 * budget)))
    max_curve_groups = max(6, int(budget // 35))

    # 1. Prioritized candidate curve feature groups: (priority, tag, edge_list, corner_list)
    feature_groups: list[tuple[float, str, list[tuple[int, int]], list[int]]] = []

    def _edge_chain_len(edges: list[tuple[int, int]]) -> float:
        return float(sum(np.linalg.norm(V[v] - V[u]) for u, v in edges))

    # (a) Rim circles (highest visual salience on hard-surface / CAD / wheel-rim / helmet)
    for rm in rims_raw:
        edges = []
        for u, v in rm["edges"]:
            ek = (int(u), int(v)) if int(u) < int(v) else (int(v), int(u))
            if ek in mesh_edges:
                edges.append(ek)
        if len(edges) >= (3 if rm.get("closed", True) else 1):
            perim = _edge_chain_len(edges)
            if perim < 2.5 * l_target:
                continue
            prio = 60.0 + 30.0 * (float(rm["r"]) / diag) + 5.0 * min(4.0, perim / max(l_target, 1e-9))
            feature_groups.append((prio, "rim", edges, []))

    # (b) Cylinder / cone / revolve rings
    for rg in cyl_rings:
        perim = _edge_chain_len(rg["edges"])
        if perim < 3.0 * l_target:
            continue
        feature_groups.append((float(rg["priority"]), rg["kind"], rg["edges"], []))

    # (c) Strict plane boundaries (and sharp corners on clean meshes)
    for pl in strict_planes:
        ar = float(pl["area_share"])
        for idx_l, li in enumerate(pl["loops"]):
            if idx_l > 0 and not li.get("is_hole", False):
                continue  # skip tiny noise pinholes
            vs = li["vids"]
            if len(vs) < 3:
                continue
            edges = []
            valid = True
            for i in range(len(vs)):
                u, v = int(vs[i]), int(vs[(i + 1) % len(vs)])
                ek = (u, v) if u < v else (v, u)
                if ek not in mesh_edges:
                    valid = False
                    break
                edges.append(ek)
            if not valid or len(edges) < 3:
                continue
            perim = _edge_chain_len(edges)
            if perim < 3.5 * l_target:
                continue
            corners_l: list[int] = []
            if not is_noisy and ar >= 0.005 and li.get("circle") is None and len(li.get("corner_vids", [])) <= 12:
                corners_l = [int(cv) for cv in li["corner_vids"]]
            base_prio = 22.0 if is_noisy else 42.0
            feature_groups.append((base_prio + 50.0 * ar, "plane_bnd", edges, corners_l))

    # Add 3-plane corners belonging to surviving strict planes
    explicit_corner_cands: list[tuple[float, int]] = []
    for cn in det.get("curves", {}).get("corners_3plane", []):
        pids = set(cn.get("planes", []))
        if not pids or pids.issubset(strict_plane_ids):
            explicit_corner_cands.append((100.0, int(cn["vid"])))

    # Select feature groups greedily while keeping implied locks (junctions + open ends + corners) <= max_curve_locks
    feature_groups.sort(key=lambda x: (-x[0], x[1], len(x[2])))
    selected_edges: set[tuple[int, int]] = set()
    selected_corners: set[int] = set()
    counts_by_tag: dict[str, int] = defaultdict(int)

    # Track per-vertex degree incrementally to keep the lock budget check fast
    v_deg: dict[int, int] = defaultdict(int)
    n_junctions = 0
    n_groups_added = 0

    for prio, tag, edges, c_vids in feature_groups:
        if n_groups_added >= max_curve_groups:
            break
        new_edges = [e for e in edges if e not in selected_edges]
        if not new_edges:
            counts_by_tag[tag] += 1
            continue
        # Estimate delta in junction vertices (degree != 2) if we add `new_edges`
        touched: dict[int, int] = defaultdict(int)
        for u, v in new_edges:
            touched[u] += 1
            touched[v] += 1
        delta_j = 0
        for v, add_d in touched.items():
            old_d = v_deg.get(v, 0)
            new_d = old_d + add_d
            was_j = old_d > 0 and old_d != 2
            now_j = new_d != 2
            if now_j and not was_j:
                delta_j += 1
            elif was_j and not now_j:
                delta_j -= 1

        # On noisy voxelized meshes, avoid merging pinched staircase plane-boundary loops that touch rims or
        # other noisy loops at many spurious degree-3 junctions (each junction becomes a hard locked vertex).
        if is_noisy and tag == "plane_bnd" and delta_j > 4:
            continue

        # On tight budgets, skip small features that would push junctions over budget
        if n_junctions + delta_j > max_curve_locks and (selected_edges or delta_j > max_curve_locks):
            continue

        for u, v in new_edges:
            selected_edges.add((u, v))
            v_deg[u] += 1
            v_deg[v] += 1
        n_junctions += delta_j
        n_groups_added += 1
        for cv in c_vids:
            explicit_corner_cands.append((prio, cv))
        counts_by_tag[tag] += 1

    # Select explicit corners up to cap (spatial deduplication prevents locking clustered vertices)
    explicit_corner_cands.sort(key=lambda x: (-x[0], x[1]))
    locked_explicit: list[int] = []
    locked_set: set[int] = set()
    chosen_pts: list[np.ndarray] = []
    min_sep = 0.012 * diag if budget_ratio < 0.03 else 0.006 * diag

    for _, vi in explicit_corner_cands:
        if len(locked_explicit) >= max_explicit_corners:
            break
        if vi in locked_set or vi < 0 or vi >= nv:
            continue
        p = V[vi]
        if chosen_pts and min(float(np.linalg.norm(p - q)) for q in chosen_pts) < min_sep:
            continue
        locked_set.add(vi)
        locked_explicit.append(vi)
        chosen_pts.append(p)
        selected_corners.add(vi)

    # Decompose selected curve edges into valid non-branching ProtectedCurves
    curves, n_curve_locks = decompose_edges_to_curves(selected_edges, selected_corners)

    # If the final decomposition has too many locks for the budget (e.g. > 0.25 * budget), trim lowest-priority
    # plane boundaries while keeping rims and rings first (only fires on tiny budgets with dense patches).
    if n_curve_locks > max(8, int(0.25 * budget)) and curves:
        # Keep only rims + rings + top-area plane boundaries
        rim_ring_edges: set[tuple[int, int]] = set()
        for prio, tag, edges, _ in feature_groups:
            if tag != "plane_bnd":
                rim_ring_edges.update(edges)
        curves, n_curve_locks = decompose_edges_to_curves(rim_ring_edges, selected_corners)
        selected_edges = rim_ring_edges

    # 2. Planar interiors as LOW `edge_cost` multipliers (< 1.0)
    # Never scale down any edge that lies on a protected curve!
    edge_mult_map: dict[tuple[int, int], float] = {}
    int_mult = 0.05 if is_noisy else 0.10
    spoke_mult = 0.25 if is_noisy else 0.35

    for pl in strict_planes:
        int_vset = set(int(v) for v in pl["interior_vids"])
        if not int_vset:
            continue
        bnd_vset = set(int(v) for v in pl["boundary_vids"])
        for fi in pl["fids"]:
            a, b, c = F[int(fi)]
            for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
                if u == v:
                    continue
                ek = (u, v) if u < v else (v, u)
                if ek in selected_edges or ek not in mesh_edges:
                    continue
                u_in, v_in = (u in int_vset), (v in int_vset)
                if u_in and v_in:
                    # Strictly planar interior edge: collapse first!
                    prev_m = edge_mult_map.get(ek)
                    edge_mult_map[ek] = int_mult if prev_m is None else min(prev_m, int_mult)
                elif (u_in and v in bnd_vset) or (v_in and u in bnd_vset):
                    # Interior-to-boundary spoke edge: collapses interior vertex onto fixed boundary curve
                    prev_m = edge_mult_map.get(ek)
                    edge_mult_map[ek] = spoke_mult if prev_m is None else min(prev_m, spoke_mult)

    edge_cost_list = [[u, v, m] for (u, v), m in sorted(edge_mult_map.items())]

    # 3. Budget-calibrated curve tolerance (relative to mesh bbox diagonal).
    # Estimate surviving vertices across all selected curves via polyline chord simplification and bisect
    # `curve_tol` upward if needed so protected curves consume at most ~14% of the triangle budget (preventing
    # over-constrained curve stalls like dense concentric rings on tight budgets).
    base_tol = (
        (0.004 if budget_ratio >= 0.15 else (0.008 if budget_ratio >= 0.03 else 0.015))
        if is_noisy
        else (0.0008 if budget_ratio >= 0.15 else (0.0025 if budget_ratio >= 0.03 else 0.008))
    )
    curve_tol = base_tol
    if curves:
        def _pt_seg_max_dist(pts: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
            if len(pts) == 0:
                return 0.0
            ab = b - a
            l2 = float(np.dot(ab, ab))
            if l2 <= 1e-24:
                return float(np.linalg.norm(pts - a, axis=1).max())
            t = np.clip(((pts - a) @ ab) / l2, 0.0, 1.0)
            proj = a + t[:, None] * ab[None, :]
            return float(np.linalg.norm(pts - proj, axis=1).max())

        def _min_verts_for_tol(tol_abs: float) -> int:
            tot_v = 0
            for c in curves:
                vs = c["vertices"]
                n = len(vs)
                if n <= (3 if c["closed"] else 2):
                    tot_v += n
                    continue
                P = V[vs]
                c_corners = set(c["corners"])
                # Greedy forward chord march matching FYM-X2's chord-deviation bound
                if c["closed"]:
                    kept = 0
                    i = 0
                    while i < n:
                        kept += 1
                        j = i + 2
                        while j < n and vs[j - 1] not in c_corners:
                            if _pt_seg_max_dist(P[i + 1 : j], P[i], P[j]) > tol_abs:
                                break
                            j += 1
                        i = j - 1
                        if i >= n - 1:
                            break
                    tot_v += max(3, kept)
                else:
                    kept = 1
                    i = 0
                    while i < n - 1:
                        j = i + 2
                        while j < n and vs[j - 1] not in c_corners:
                            if _pt_seg_max_dist(P[i + 1 : j], P[i], P[j]) > tol_abs:
                                break
                            j += 1
                        i = min(j - 1, n - 1)
                        kept += 1
                    tot_v += max(2, kept)
            return tot_v

        # Each surviving curve vertex needs ~2 triangles on average; keep total curve vertices <= 0.14 * budget
        max_curve_verts = max(12, int(round(0.14 * budget)))
        if _min_verts_for_tol(base_tol * diag) > max_curve_verts:
            lo_t, hi_t = base_tol, 0.08
            for _ in range(16):
                mid_t = 0.5 * (lo_t + hi_t)
                if _min_verts_for_tol(mid_t * diag) > max_curve_verts:
                    lo_t = mid_t
                else:
                    hi_t = mid_t
            curve_tol = round(hi_t, 5)

    # Only include explicit locked vertices not already covered by curves (still safe if repeated)
    locked_out = sorted(locked_explicit)
    controls: dict[str, Any] = {"version": 1}
    if locked_out:
        controls["locked_vertices"] = locked_out
    if edge_cost_list:
        controls["edge_cost"] = edge_cost_list
    if curves:
        controls["protected_curves"] = curves
        controls["curve_tol"] = curve_tol

    meta = {
        "mode": "native_controls_v2",
        "planar_gate": planar_gate_info,
        "n_locked_explicit": len(locked_out),
        "n_curve_implied_locks": n_curve_locks,
        "n_curves": len(curves),
        "n_curve_edges": len(selected_edges),
        "n_edge_cost": len(edge_cost_list),
        "curve_tol": curve_tol if curves else None,
        "strict_planes_used": counts_by_tag.get("plane_bnd", 0),
        "rims_used": counts_by_tag.get("rim", 0),
        "rings_used": (
            counts_by_tag.get("cylinder_ring", 0)
            + counts_by_tag.get("cone_ring", 0)
            + counts_by_tag.get("revolve_ring", 0)
        ),
    }
    return controls, meta


# ---------------------------------------------------------------- Execute via `fymesher`

def run_protected_v2(
    cli: Path,
    V: np.ndarray,
    F: np.ndarray,
    budget: int,
    work_dir: Path,
    *,
    vis_scores: np.ndarray | None = None,
    det: dict[str, Any] | None = None,
    engine: str = "cli",
    crease_deg: float = 60.0,
    crease_weight: float = 0.5,
    controls_out: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run v2 native-controls protected decimation on `(V, F)` and return `(V_out, F_out, report)`.

    Equal-parameter rule (review R5 finding e-1): the engine is NEVER switched based on the size
    of `controls.json`. Default `engine="cli"` invokes `fymesher decimate` uniformly across all
    cells (`crease_deg=60.0, crease_weight=0.5, max_normal_turn_deg=60.0, min_angle_deg=0.0,
    stall_recovery=false`, 64 MiB `--controls` cap).
    """
    t0 = time.monotonic()
    work_dir.mkdir(parents=True, exist_ok=True)
    nf = len(F)
    budget = max(4, int(budget))
    if nf <= budget:
        return V.copy(), F.copy(), {"mode": "under_budget", "faces_in": nf, "faces_out": nf, "wall_s": 0.0}

    if det is None:
        det = detect_structure(
            V, F, vis_scores=vis_scores,
            enable_symmetry=False, enable_repeat=False, enable_rings=False,
        )

    controls, ctl_meta = build_controls_v2(V, F, det, budget, vis_scores=vis_scores)

    # Always emit the standalone `--controls` JSON document (valid for `fymesher decimate --controls`)
    ctl_path = controls_out if controls_out is not None else (work_dir / "controls.json")
    ctl_path.parent.mkdir(parents=True, exist_ok=True)
    ctl_path.write_text(json.dumps(controls), encoding="utf-8")

    # Input OBJ in exact welded vertex order so `controls.json` works identically with CLI and router module
    in_obj = work_dir / "in_welded.obj"
    write_obj_fast(in_obj, V, F)

    has_controls = any(k in controls for k in ("locked_vertices", "edge_cost", "protected_curves"))
    ctl_report: dict[str, Any] | None = None
    # Never switch engine by controls document size (review R5 finding e-1): every cell using a given
    # engine runs with identical decimator parameters.
    effective_engine = engine
    decimator_params: dict[str, Any]

    if effective_engine == "cli":
        decimator_params = {
            "engine": "cli",
            "crease_deg": float(crease_deg),
            "crease_weight": float(crease_weight),
            "max_normal_turn_deg": 60.0,
            "min_angle_deg": 0.0,
            "stall_recovery": False,
        }
        out_obj = work_dir / "out_v2.obj"
        cmd = [
            str(cli), "decimate", str(in_obj), "-o", str(out_obj),
            "--target-faces", str(budget),
            "--crease-deg", str(crease_deg),
            "--crease-weight", str(crease_weight),
        ]
        if has_controls:
            cmd += ["--controls", str(ctl_path)]
        res = run_bounded(cmd)
        if res["rc"] != 0 or not out_obj.is_file():
            raise RuntimeError(f"fymesher decimate --controls failed rc={res['rc']}: {res['stderr'][-400:]}")
        try:
            j = json.loads(res["stdout"])
            ctl_report = j.get("controls")
        except Exception:
            j = {}
        Vo, Fo = parse_obj_fast(out_obj)
    elif effective_engine == "qem90":
        # Router module `decimate.qem` (1 MiB recipe cap; fails cleanly if exceeded, never silently switches engine).
        step_params: dict[str, Any] = {
            "target_faces": int(budget),
            "crease_deg": float(crease_deg),
            "crease_weight": float(crease_weight),
            "min_angle_deg": 0.0,
            "max_normal_turn_deg": 90.0,
        }
        decimator_params = {
            "engine": "qem90",
            "crease_deg": float(crease_deg),
            "crease_weight": float(crease_weight),
            "max_normal_turn_deg": 90.0,
            "min_angle_deg": 0.0,
            "stall_recovery": False,
        }
        if has_controls:
            step_params["controls"] = controls
        recipe = {
            "recipe": 1,
            "id": "protect-v2-qem90",
            "doc": "FYM-X2v native controls on decimate.qem matching qem_zero_crease turn guard",
            "load": {"weld": {"mode": "exact"}},
            "steps": [
                {"do": "run", "id": "dec", "module": "decimate.qem", "params": step_params},
                {"do": "save", "id": "out", "path": "out.obj"},
            ],
        }
        rec_path = work_dir / "recipe_v2.json"
        rec_out = work_dir / "run_out"
        rec_path.write_text(json.dumps(recipe), encoding="utf-8")
        res = run_bounded([str(cli), "run", str(rec_path), str(in_obj), "-o", str(rec_out)])
        out_obj = rec_out / "out.obj"
        if res["rc"] != 0 or not out_obj.is_file():
            raise RuntimeError(f"fymesher run protect-v2 failed rc={res['rc']}: {res['stderr'][-400:]}")
        run_json = rec_out / "run.json"
        if run_json.is_file():
            rj = json.loads(run_json.read_text(encoding="utf-8"))
            for st in rj.get("steps", []):
                if st.get("step") == "dec" or st.get("id") == "dec":
                    det_obj = st.get("report", {}).get("detail") or st.get("detail") or {}
                    ctl_report = det_obj.get("controls")
        Vo, Fo = parse_obj_fast(out_obj)
    else:
        raise ValueError(f"unknown engine {engine!r} (expected 'cli' or 'qem90')")

    report = {
        **ctl_meta,
        "engine": effective_engine,
        "decimator_params": decimator_params,
        "faces_in": nf,
        "faces_out": len(Fo),
        "budget": budget,
        "controls_path": str(ctl_path),
        "controls_report": ctl_report,
        "wall_s": round(time.monotonic() - t0, 3),
        "structure": summary_json_safe(det),
    }
    return Vo, Fo, report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="FYM-X2v native-controls structure-protected decimation arm.")
    ap.add_argument("input", type=Path, help="Input mesh (.obj, .glb, .gltf)")
    ap.add_argument("--budget", type=int, required=True, help="Target triangle count")
    ap.add_argument("-o", "--output", type=Path, required=True, help="Output .obj path")
    ap.add_argument("--engine", choices=("cli", "qem90"), default="cli",
                    help="Decimator backend: cli (`decimate --controls`, 60 deg turn guard, default, uniform across all sizes) or qem90 (router module, 90 deg turn guard, 1 MiB cap)")
    ap.add_argument("--controls-out", type=Path, default=None, help="Optional path to keep the emitted --controls JSON")
    ap.add_argument("--fymesher-bin", type=Path, default=None, help="Path to fymesher CLI binary")
    ap.add_argument("--vis-dirs", type=int, default=32, help="Visibility directions (default: 32)")
    ap.add_argument("--report", type=Path, default=None, help="Optional path to write JSON report")
    a = ap.parse_args(argv)

    cli = find_fymesher_bin(a.fymesher_bin)
    tmp_root = Path(os.environ.get("TMPDIR", str(a.output.parent)))
    tmp_root.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="protect_arm_v2_", dir=str(tmp_root)))
    try:
        V, F, vis, _ = load_mesh_and_visibility(cli, a.input, work_dir / "load", vis_dirs=a.vis_dirs)
        V_out, F_out, report = run_protected_v2(
            cli, V, F, a.budget, work_dir / "run",
            vis_scores=vis, engine=a.engine, controls_out=a.controls_out,
        )
        a.output.parent.mkdir(parents=True, exist_ok=True)
        write_obj_fast(a.output, V_out, F_out)
        report["input"] = str(a.input)
        report["output"] = str(a.output)
        if a.report is not None:
            a.report.parent.mkdir(parents=True, exist_ok=True)
            a.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({
            "ok": True,
            "mode": report.get("mode"),
            "engine": report.get("engine"),
            "decimator_params": report.get("decimator_params"),
            "faces_in": report.get("faces_in"),
            "faces_out": report.get("faces_out"),
            "budget": a.budget,
            "n_curves": report.get("n_curves"),
            "n_edge_cost": report.get("n_edge_cost"),
            "n_locked_explicit": report.get("n_locked_explicit"),
            "curve_tol": report.get("curve_tol"),
            "budget_reached": (report.get("controls_report") or {}).get("budget_reached", len(F_out) <= a.budget),
            "wall_s": report.get("wall_s"),
        }))
        return 0
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
