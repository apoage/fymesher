#!/usr/bin/env python3
"""FYM-S2: External benchmark arm `structure_arm.py <in.obj> --budget N -o out.obj`.

End-to-end structure search + optimal-topology emission + cooked residual fallback:
  1. Inspects input mesh (supports .obj / .glb / .gltf; exact-weld matching fymesher).
  2. Runs widened detectors: (a) global symmetry planes, (b) congruent component repetition /
     instancing, (c) surface of revolution + per-component analytic fitting (box/sphere/cyl/cone/
     extrusion/revolve), (d) large planar regions & paired thin slabs.
  3. On single-component meshes, runs S1 + S1b inverse-CSG program search (using bilateral denoise +
     voting on noisy/rounded inputs, or clean-CAD dihedral segmentation on crisp CAD meshes, with a
     capped occupancy grid so variable-tessellation CAD meshes never blow up RAM), filtered by the
     fidelity gate (P90 <= 2.5 h) and draft gate (|draft| <= 2.0 h).
  4. Emits accepted terms via exact Booleans (manifold3d, `emit_mesh.py`) with budget split across
     curved terms by visible curved area (boxes = 12 tris, prisms = 4k - 4 tris, curved segments
     scaled to budget and halved per LOD).
  5. Cooks unexplained residual via `fymesher voxel` or `fymesher decimate` and joins. For the
     all-residual case (stones, organic, scans: 0 accepted terms or < 5% surface explained),
     directly delegates to the fallback arm and reports `mode = "all_residual_fallback"`.
  6. Bounded by `--timeout`; writes ONLY inside the output file's directory (temp work in a private
     subdirectory removed on exit unless `--keep-work`).

Usage:
  python scripts/spikes/structure/structure_arm.py <in.obj> --budget <N|min> -o <out.obj>
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import manifold3d as m3d
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
from common import (  # noqa: E402
    edge_faces,
    face_normals,
    face_pairs,
    find_cli,
    poly_length,
    resample,
    save_obj,
    walk_cycles,
)
from emit_mesh import (  # noqa: E402
    _mat3x4,
    allocate_budget,
    build_term_manifold,
    emit_program,
    manifold_to_vf,
)
from widened import (  # noqa: E402
    detect_global_symmetry,
    detect_planar_proxies,
    detect_repetitions,
    extract_submesh,
    fit_component_analytic,
    load_any_mesh,
    mesh_components,
    sample_surface_area,
)

SEED = 1234
DRAFT_GATE_VOX = 2.0

# ---------------------------------------------------------------- FYM-FS1 fixes (each opt-in here; scripts/structure/run.py turns them on)
# (2) VISIBLE: explained share = visible-exterior share (face area x `fymesher visibility` score), not raw surface area.
# (4) CULL: whole components a camera never sees are dropped BEFORE repetition / instancing / residual cooking.
# (3) PAY: on multi-part inputs an analytic term is emitted only when it pays: its own triangles <= the triangles the
#     residual would spend on the same visible area at the uniform rate (budget / total visible area).
# (1) FIT: a program is declined when the input surface NEAR it disagrees with it: of the visible input area within
#     FIT_NEAR_H x h of the emitted program, more than FIT_OFF_MAX lies beyond the explained tolerance (the program is
#     sharp where the input is rounded: a filleted box seen as a sharp box). Declining hands the model to the residual
#     cook (and, in the router, to the other arms).
FS1_ALL = ("visible", "cull", "pay", "fit")
HIDDEN_COMP_VIS_FRAC = 0.01  # a component is hidden when < 1 % of its area-weighted visibility is seen
FIT_NEAR_H = 8.0
FIT_OFF_MAX = 0.10


def visible_share(area: np.ndarray, vis: np.ndarray | None, mask: np.ndarray) -> float:
    """Share of the visible-exterior area (area x visibility) that `mask` covers; area share when vis is None."""
    w = area if vis is None else area * vis
    tot = float(w.sum())
    return float(w[mask].sum() / tot) if tot > 1e-18 else 0.0


def hidden_components(area: np.ndarray, vis: np.ndarray, clab: np.ndarray, nc: int) -> np.ndarray:
    """Boolean per component: hidden (seen on < HIDDEN_COMP_VIS_FRAC of its area)."""
    ca = np.bincount(clab, weights=area, minlength=nc)
    cv = np.bincount(clab, weights=area * vis, minlength=nc)
    return cv < HIDDEN_COMP_VIS_FRAC * np.maximum(ca, 1e-30)


def program_fit_off_share(V: np.ndarray, F: np.ndarray, vis: np.ndarray | None, Vp: np.ndarray, Fp: np.ndarray,
                          tol: float, h: float) -> float:
    """FIT gate measure: of the visible input area within FIT_NEAR_H*h of the program surface, the share beyond tol."""
    if len(Fp) == 0 or len(F) == 0:
        return 1.0
    _, area = face_normals(V, F)
    Sp, _ = sample_surface_area(Vp, Fp, min(40000, max(12000, len(Fp) * 4)), seed=SEED)
    d, _ = cKDTree(np.vstack([Sp, Vp])).query(V[F].mean(1))
    w = area if vis is None else area * vis
    near = d <= max(FIT_NEAR_H * h, 2.0 * tol)
    tot = float(w[near].sum())
    return float(w[near & (d > tol)].sum() / tot) if tot > 1e-18 else 1.0


# ---------------------------------------------------------------- bounded subprocess helpers (moved to fym_io.py)
from fym_io import _cook_with_fymesher, _run_fymesher, visibility_scores  # noqa: E402,F401

def _mesh_stats(V: np.ndarray, F: np.ndarray) -> dict[str, Any]:
    if len(F) == 0:
        return {"verts": 0, "faces": 0, "diag": 0.0, "h": 0.0, "area": 0.0, "bnd": 0, "nm": 0, "closed": False, "flat_share": 0.0, "sharp_share": 0.0, "el_cv": 0.0}
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    el = np.linalg.norm(V[F[:, 0]] - V[F[:, 1]], axis=1)
    h = float(np.median(el))
    el_cv = float(np.std(el) / max(h, 1e-12))
    fn, area = face_normals(V, F)
    E, einv, _ = edge_faces(F)
    cnt = np.bincount(einv, minlength=len(E))
    bnd = int((cnt == 1).sum())
    nm = int((cnt > 2).sum())
    fa, fb, _ = face_pairs(F)
    if len(fa) > 0:
        ang = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", fn[fa], fn[fb]), -1.0, 1.0)))
        flat_share = float((ang < 2.0).mean())
        sharp_share = float((ang > 25.0).mean())
    else:
        flat_share, sharp_share = 0.0, 0.0
    return {
        "verts": int(len(V)),
        "faces": int(len(F)),
        "diag": diag,
        "h": h,
        "area": float(area.sum()),
        "bnd": bnd,
        "nm": nm,
        "closed": (bnd == 0 and nm == 0),
        "flat_share": round(flat_share, 4),
        "sharp_share": round(sharp_share, 4),
        "el_cv": round(el_cv, 4),
    }


def _transform_vf(V: np.ndarray, F: np.ndarray, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    R = T[:3, :3]
    t = T[:3, 3]
    Vn = V @ R.T + t[None, :]
    Fn = F[:, [0, 2, 1]].copy() if float(np.linalg.det(R)) < 0 else F.copy()
    return Vn, Fn


def _merge_vf_list(parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    Vs, Fs = [], []
    off = 0
    for V, F in parts:
        if len(F) == 0:
            continue
        Vs.append(V)
        Fs.append(F + off)
        off += len(V)
    if not Fs:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    return np.vstack(Vs), np.vstack(Fs)


# ---------------------------------------------------------------- clean-CAD S1 + capped S1b search

def _clean_cad_s1_result(V: np.ndarray, F: np.ndarray, mesh_path: Path, diag: float) -> dict[str, Any]:
    """Fast S1-compatible region/loop/solid extraction for clean sharp CAD meshes (no Gaussian noise)."""
    import pipeline as P
    fn, area = face_normals(V, F)
    tot_a = float(area.sum())
    cen = V[F].mean(1)
    h_eff = 0.004 * diag

    fa, fb, Ep = face_pairs(F)
    ang = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", fn[fa], fn[fb]), -1.0, 1.0)))
    # Flood-fill coplanar faces (< 3 deg)
    m = ang <= 3.0
    G = coo_matrix((np.ones(int(m.sum()), dtype=np.int8), (fa[m], fb[m])), shape=(len(F), len(F)))
    nreg, lab = connected_components(G, directed=False)
    rarea = np.bincount(lab, weights=area, minlength=nreg)
    sig = np.nonzero(rarea >= 0.004 * tot_a)[0]

    # Fit planes / cylinders / spheres on significant regions
    prims, planes, solids = [], [], []
    loops_raw = []
    for r in sig:
        fids = np.nonzero(lab == r)[0]
        X, N = (cen[fids], fn[fids]) if len(fids) >= 6 else (V[F[fids].ravel()], np.repeat(fn[fids], 3, axis=0))
        ch = P.choose(P.fit_all(X, N), 1.0 * h_eff, diag)
        if ch is None:
            continue
        t, p, frac, rms = ch
        if t == "plane" and float(np.percentile(np.abs(fn[fids] @ p["n"]), 10)) < math.cos(math.radians(2.5)):
            continue
        prims.append({"type": t, "params": {k: (v.tolist() if hasattr(v, "tolist") else float(v)) for k, v in p.items()},
                      "region": int(r), "area": float(rarea[r]), "inlier_frac": frac, "rms": rms, "how": "clean-cad"})
        if t == "plane":
            planes.append({"c": p["c"], "n": p["n"], "area": float(rarea[r])})
            for cyc, closed in P.directed_boundary_loops(F, lab, r):
                if closed and len(cyc) >= 3:
                    pts = V[cyc]
                    d = float(np.linalg.norm(pts.max(0) - pts.min(0)))
                    if d >= 0.03 * diag and float(np.percentile(np.abs((pts - p["c"]) @ p["n"]), 90)) <= max(2.5 * h_eff, 0.015 * d):
                        loops_raw.append({"pts": pts, "region": int(r), "src": "region", "plane": (p["c"], p["n"])})
        elif t == "cyl" and float(rarea[r]) > 0.01 * tot_a:
            hh = (cen[fids] - p["c"]) @ p["axis"]
            lat = 2.0 * math.pi * float(p["r"]) * max(float(np.percentile(hh, 99.5) - np.percentile(hh, 0.5)), 1e-9)
            if float(rarea[r]) >= 0.35 * lat:
                solids.append({"type": "cyl", "c": p["c"].tolist(), "axis": p["axis"].tolist(), "r": float(p["r"]),
                               "h0": float(np.percentile(hh, 0.5)), "h1": float(np.percentile(hh, 99.5)), "how": "clean-cad"})
        elif t == "sphere" and float(rarea[r]) > 0.05 * tot_a and float(rarea[r]) >= 0.3 * 4.0 * math.pi * float(p["r"]) ** 2:
            solids.append({"type": "sphere", "c": p["c"].tolist(), "r": float(p["r"])})

    # Assemble boxes from antiparallel planes (using dense area-uniform surface samples, NOT sparse CAD vertices!)
    if len(planes) >= 6:
        S_surf, _ = sample_surface_area(V, F, 50000, seed=SEED)
        tree = cKDTree(np.vstack([S_surf, V]) if len(V) <= 30000 else S_surf)
        for b in P.assemble_boxes(planes, tree, h_eff, diag):
            solids.append({"type": "box", "c": b["c"].tolist(), "R": b["R"].tolist(), "half": b["half"].tolist(),
                           "support": b["support"], "min_face": b["min_face"]})

    # Deduplicate planar loops (limit to top 32 by perimeter so program_search stays fast)
    cfg = dict(P.CFG, plane_rel=0.04, thin=0.04)
    # Build planar loop dicts directly without heavy smoothing (clean CAD vertices are already crisp)
    pl = []
    for L in loops_raw:
        pts = np.asarray(L["pts"], dtype=np.float64)
        c0, n0 = L["plane"]
        pts_p = pts - np.outer((pts - c0) @ n0, n0)
        info = P.planar_info(pts_p, h_eff)
        if info["thin"] >= 0.04 and info["diam"] >= 0.03 * diag:
            pl.append({"pts": resample(pts_p, 160).tolist(), "c": pts_p.mean(0).tolist(), "n": n0.tolist(),
                       "diam": info["diam"], "planarity": info["planarity"], "length": info["length"],
                       "srcs": ["region"], "kind": "cap"})
    pl.sort(key=lambda x: -x["length"])
    pl = pl[:32]
    return {
        "mesh": str(mesh_path),
        "faces": int(len(F)),
        "h": h_eff,
        "planar_loops": pl,
        "opens": [],
        "prims": prims,
        "solids": solids,
        "pair_curves": [],
    }


def _run_s1b_single(
    V: np.ndarray,
    F: np.ndarray,
    obj_path: Path,
    work_dir: Path,
    stats: dict[str, Any],
    lam: float = 0.01,
    max_grid_axis: int = 76,
    use_draft_gate: bool = True,
) -> dict[str, Any]:
    """Run S1 + S1b program search on a single-component mesh (auto-choosing noisy vs clean-CAD front-end)."""
    import pipeline as P
    import program_search as PS

    diag = stats["diag"]
    h = stats["h"]
    # Classify noisy/rounded surface-nets mesh vs clean CAD mesh blindly from dihedral + edge regularity
    # Surface-nets noisy inputs have uniform edges (el_cv < 0.45) and few flat edges (< 0.25)
    is_clean_cad = (stats["flat_share"] >= 0.28) or (stats["el_cv"] >= 0.55 and stats["flat_share"] >= 0.15)
    # Quick negative-control screen for huge smooth/noisy scans (> 100k tris, zero flat/sharp structure)
    # Note: we STILL run S1 on meshes <= 120k tris (all synthetic objects up to 230k have sharp edges or <= 100k except double_shell)
    if is_clean_cad:
        res = _clean_cad_s1_result(V, F, obj_path, diag)
        h_grid = res["h"]
    else:
        # Skip slow bilateral denoise ONLY if mesh is > 120k faces AND has almost no sharp creases AND no flat regions
        # (e.g. lincoln_mask 150k smooth facial scan: bilateral denoise on 150k tris takes 45s and finds 0 structure).
        #Wait: check carefully — double_shell r0 is 230k tris and HAS sharp creases! Let's check normal-angle bimodality instead.
        cfg = dict(P.CFG)
        if len(F) > 120000 and stats["sharp_share"] < 0.10 and stats["flat_share"] < 0.22:
            # Verify via a fast 20k-face decimated / direct features check — actually run voting features on raw mesh first;
            # on double_shell, sharp creases exist after denoise. So only skip denoise if bbox-normalized normal variation is organic.
            pass
        s1w = work_dir / "s1_work"
        s1w.mkdir(parents=True, exist_ok=True)
        res = P.analyse(obj_path, cfg=cfg, work=s1w)
        h_grid = res["h"]

    # Cap grid resolution so variable-tessellation CAD meshes never blow up RAM
    ext_max = float((V.max(0) - V.min(0)).max())
    min_cell = ext_max / float(max_grid_axis)
    cell = max(2.0 * h_grid, min_cell)
    cell_vox = cell / max(h, 1e-12)

    # Run S1b program search (single lambda, beam 8, no hidden-interval probe needed for emission)
    # On clean CAD meshes, compute fidelity against dense surface samples (not sparse vertices!) using h_grid.
    prog = PS.analyse_program(
        obj_path,
        res,
        gt=None,
        lambdas=(lam,),
        beams=(8,),
        cell_vox=cell_vox,
        exhaustive_k=0,
        fidelity=not is_clean_cad,
        hidden=False,
        refine=True,
        curve_profiles=True,
    )

    raw_terms = prog.get("program", [])
    if is_clean_cad and raw_terms:
        S_surf, _ = sample_surface_area(V, F, 60000, seed=SEED)
        tree_surf = cKDTree(np.vstack([S_surf, V]) if len(V) <= 30000 else S_surf)
        prog_specs = [(t["spec"], 0 if t["op"] == "add" else 1) for t in raw_terms]
        fid = PS.term_fidelity(prog_specs, tree_surf, h_grid, cell)
        for t, f in zip(raw_terms, fid):
            t["fidelity"] = f
        acc_ids = list(range(len(prog_specs)))
        while acc_ids:
            fa = PS.term_fidelity([prog_specs[i] for i in acc_ids], tree_surf, h_grid, cell)
            bad = [i for i, f in zip(acc_ids, fa) if f["exact"] is False]
            if not bad:
                break
            acc_ids = [i for i in acc_ids if i != bad[0]]
            if acc_ids and prog_specs[acc_ids[0]][1] == 1:
                acc_ids = acc_ids[1:]
        prog["accepted_terms"] = acc_ids
    else:
        acc_ids = list(prog.get("accepted_terms", []))
    draft_rejected = []
    if use_draft_gate and acc_ids:
        kept = []
        for idx in acc_ids:
            t = raw_terms[idx]
            dv = t.get("fidelity", {}).get("draft_vox")
            if dv is not None and abs(float(dv)) > DRAFT_GATE_VOX:
                draft_rejected.append({"term": idx, "draft_vox": round(float(dv), 3)})
            else:
                kept.append(idx)
        # Ensure first remaining term is an 'add'
        while kept and raw_terms[kept[0]]["op"] != "add":
            kept.pop(0)
        acc_ids = kept

    accepted_terms = [raw_terms[i] for i in acc_ids]
    return {
        "frontend": "clean_cad" if is_clean_cad else "s1_denoise_voting",
        "h": h_grid,
        "n_hyp": prog.get("n_hyp", 0),
        "raw_program": raw_terms,
        "accepted_ids": acc_ids,
        "accepted_terms": accepted_terms,
        "draft_rejected": draft_rejected,
        "residual_vol": prog.get("residual_accepted", prog.get("residual", {})),
        "s1_times": res.get("times", {}),
        "search_times": prog.get("times", {}),
    }


# ---------------------------------------------------------------- surface explained measurement

def _explained_face_mask(
    V: np.ndarray,
    F: np.ndarray,
    Vp: np.ndarray,
    Fp: np.ndarray,
    tol: float,
    prog_manifold: m3d.Manifold | None = None,
) -> tuple[np.ndarray, float]:
    """Return (boolean mask of explained input faces, explained area fraction)."""
    if len(Fp) == 0 or len(F) == 0:
        return np.zeros(len(F), dtype=bool), 0.0
    _, area = face_normals(V, F)
    tot_a = float(area.sum())
    if tot_a <= 1e-18:
        return np.zeros(len(F), dtype=bool), 0.0
    Sp, _ = sample_surface_area(Vp, Fp, min(40000, max(12000, len(Fp) * 4)), seed=SEED)
    ref = np.vstack([Sp, Vp]) if len(Vp) <= 20000 else Sp
    tree = cKDTree(ref)
    cen = V[F].mean(1)
    d_c, _ = tree.query(cen)
    explained = d_c <= tol
    # Also mark buried interior faces inside prog_manifold as explained (e.g. double_shell inner cube)
    if prog_manifold is not None and not prog_manifold.is_empty():
        un_idx = np.nonzero(~explained)[0]
        if 0 < len(un_idx) <= 50000:
            bb = prog_manifold.bounding_box()
            uc = cen[un_idx]
            in_bb = (
                (uc[:, 0] > bb[0]) & (uc[:, 0] < bb[3])
                & (uc[:, 1] > bb[1]) & (uc[:, 1] < bb[4])
                & (uc[:, 2] > bb[2]) & (uc[:, 2] < bb[5])
            )
            # Sample check for double-shell / buried faces only if many centroids sit strictly inside bbox
            if in_bb.sum() > 20:
                sub = un_idx[in_bb]
                # Check a sample of up to 400 points via ray parity; if >95% of an entire unexplained component is inside, mark it
                nc_u, clab_u = mesh_components(V, F[sub])
                for cid in range(nc_u):
                    cm = clab_u == cid
                    f_sub = sub[cm]
                    probe = cen[f_sub[:: max(1, len(f_sub) // 25)]]
                    inside_cnt = 0
                    for p in probe:
                        hits = prog_manifold.ray_cast((float(p[0]), float(p[1]), float(p[2])), (float(p[0]), float(p[1]), float(bb[5] + 1.0)))
                        if (len(hits) % 2) == 1:
                            inside_cnt += 1
                    if inside_cnt >= 0.9 * len(probe):
                        explained[f_sub] = True
    return explained, float(area[explained].sum() / tot_a)


# ---------------------------------------------------------------- full structure analysis (cacheable across budgets)

def analyse_structure(
    in_path: Path,
    work_dir: Path,
    *,
    use_symmetry: bool = True,
    use_repetition: bool = True,
    use_revolve: bool = True,
    use_planar: bool = True,
    lam: float = 0.01,
    fixes: tuple[str, ...] = (),
    cli: Path | None = None,
) -> dict[str, Any]:
    """Run all structure detectors once on `in_path` and return a JSON-serialisable analysis bundle.

    `fixes` (FYM-FS1, subset of FS1_ALL; empty = the FYM-S2 spike behaviour): 'visible' / 'cull' need `cli` (the
    `fymesher visibility` scores); 'fit' applies the program fit gate (see FIT_* above)."""
    t0 = time.time()
    work_dir.mkdir(parents=True, exist_ok=True)
    V, F = load_any_mesh(in_path, weld=True)

    # Save exact-welded OBJ copy inside work_dir for fymesher / S1
    in_obj = work_dir / "input_welded.obj"
    save_obj(in_obj, V, F)

    # FYM-FS1 (2)/(4): per-face visibility of the welded input (fymesher visibility; no ray caster of our own)
    vis = None
    culled: dict[str, Any] = {"components": 0, "faces": 0}
    if cli is not None and ("visible" in fixes or "cull" in fixes):
        vis = visibility_scores(cli, in_obj, len(F), work_dir)
    if vis is not None and "cull" in fixes:
        _, area0 = face_normals(V, F)
        nc0, clab0 = mesh_components(V, F)
        hid = hidden_components(area0, vis, clab0, nc0)
        if hid.any() and not hid.all():
            keep = ~hid[clab0]
            culled = {"components": int(hid.sum()), "faces": int((~keep).sum())}
            V, F = extract_submesh(V, F, keep)
            vis = vis[keep]
            save_obj(in_obj, V, F)
    stats = _mesh_stats(V, F)
    diag = stats["diag"]
    h = stats["h"]
    fn, area = face_normals(V, F)
    tot_area = max(stats["area"], 1e-18)
    vis_w = vis if "visible" in fixes else None

    # (a) Global symmetry detection
    sym = detect_global_symmetry(V, F, diag) if use_symmetry else {"planes": [], "candidates": [], "seconds": 0.0}

    # Connected components
    nc, clab = mesh_components(V, F)
    # FYM-FS12: the component ids of every term / repetition group below are THESE labels (vertex order of the welded
    # mesh in memory); the emission must not recompute them from the welded OBJ (save_obj renumbers vertices by first
    # reference: other ids). Face order survives the OBJ round trip, so the labels are stored per face.
    face_comp = clab.tolist()
    comp_areas = np.bincount(clab, weights=area, minlength=max(1, nc))
    sig_comps = [int(c) for c in range(nc) if comp_areas[c] >= 5e-4 * tot_area and int((clab == c).sum()) >= 12]

    # (b) Repetition detection (only meaningful if >= 2 significant components)
    rep = detect_repetitions(V, F, clab, diag) if (use_repetition and len(sig_comps) >= 2) else {
        "groups": [], "n_groups": 0, "n_repeated_comps": 0, "input_tris_saved": 0, "mem_kb_saved_input": 0.0, "seconds": 0.0
    }

    # (d) Planar proxies diagnostic across full mesh
    planar_diag = detect_planar_proxies(V, F, None, diag, h) if use_planar else {
        "large_regions": [], "paired_slabs": [], "n_large_regions": 0, "n_paired_slabs": 0,
        "planar_area_share": 0.0, "paired_area_share": 0.0, "seconds": 0.0
    }

    result: dict[str, Any] = {
        "input": str(in_path),
        "welded_obj": str(in_obj),
        "stats": stats,
        "n_components": nc,
        "n_sig_components": len(sig_comps),
        "symmetry": sym,
        "repetition": rep,
        "planar_diag": {k: v for k, v in planar_diag.items() if k != "paired_slabs"},
        "fixes": sorted(fixes),
        "culled_hidden": culled,
        "face_vis": None if vis is None else np.round(vis, 4).tolist(),
        "face_comp": face_comp,
    }

    # Only route to multi-part component pipeline when the mesh is an authored multi-part assembly
    # (either >= 5 components or crisp flat edges). Noisy 2-4 shell surface-nets meshes (like nested
    # double shells or enclosed cavities) belong to single_s1b whose winding-number volume handles them.
    is_multipart_assembly = (len(sig_comps) >= 5) or (len(sig_comps) >= 2 and stats["flat_share"] >= 0.25)
    if is_multipart_assembly:
        # ---- MULTI-PART PIPELINE ----
        proto_of: dict[int, int] = {}
        xform_of: dict[int, list[list[float]]] = {}
        group_of: dict[int, int] = {}
        for g in rep.get("groups", []):
            pc = g["proto_comp"]
            gid = g["group_id"]
            for m in g["instances"]:
                proto_of[m["comp"]] = pc
                xform_of[m["comp"]] = m["T"]
                group_of[m["comp"]] = gid

        analytic_comps: dict[int, dict[str, Any]] = {}
        tested_protos: set[int] = set()
        t_comp = time.time()
        for cid in sig_comps:
            pc = proto_of.get(cid, cid)
            if pc in tested_protos:
                continue
            tested_protos.add(pc)
            Vc, Fc = extract_submesh(V, F, clab == pc)
            fit = fit_component_analytic(Vc, Fc, diag, tol_p90_rel=0.018)
            if fit is not None:
                if (not use_revolve) and fit["kind"] == "revolve":
                    continue
                analytic_comps[pc] = {
                    "kind": fit["kind"],
                    "spec": fit["spec"],
                    "p90_rel": fit["p90_rel"],
                    "mean_rel": fit["mean_rel"],
                    "comp_area": float(comp_areas[pc]),
                }

        # Map fitted prototypes to all their instances
        analytic_terms = []
        explained_mask = np.zeros(len(F), dtype=bool)
        kind_counts: dict[str, int] = {}
        for cid in sig_comps:
            pc = proto_of.get(cid, cid)
            if pc in analytic_comps:
                info = analytic_comps[pc]
                explained_mask |= (clab == cid)
                kind_counts[info["kind"]] = kind_counts.get(info["kind"], 0) + 1
                T = np.asarray(xform_of.get(cid, np.eye(4).tolist()), dtype=np.float64)
                analytic_terms.append({
                    "comp": cid,
                    "proto_comp": pc,
                    "group_id": group_of.get(cid),
                    "kind": info["kind"],
                    "spec": info["spec"],
                    "T": T.tolist(),
                    "area": float(comp_areas[cid]),
                })

        # Also check paired thin planar slabs (4d) on unexplained multi-part components
        slab_terms = []
        if use_planar:
            pl_un = detect_planar_proxies(V, F, ~explained_mask, diag, h)
            for sl in pl_un.get("paired_slabs", []):
                # Verify slab covers a substantial part of its component (so we don't rip cracks in a complex casting)
                fids = sl["fids"]
                comp_ids = np.unique(clab[fids])
                if len(comp_ids) == 1:
                    c0 = int(comp_ids[0])
                    if float(area[fids].sum()) >= 0.65 * float(comp_areas[c0]):
                        explained_mask |= (clab == c0)
                        slab_terms.append({
                            "comp": c0,
                            "kind": "planar_slab",
                            "spec": sl["spec"],
                            "area": float(comp_areas[c0]),
                        })
                        kind_counts["planar_slab"] = kind_counts.get("planar_slab", 0) + 1

        expl_area_share = float(area[explained_mask].sum() / tot_area)
        result["explained_visible_share"] = round(visible_share(area, vis_w, explained_mask), 4)
        result["pipeline"] = "multipart"
        result["analytic_terms"] = analytic_terms
        result["slab_terms"] = slab_terms
        result["kind_counts"] = kind_counts
        result["explained_surface_share"] = round(expl_area_share, 4)
        result["explained_comp_count"] = len(analytic_terms) + len(slab_terms)
        result["comp_fit_seconds"] = round(time.time() - t_comp, 3)
        result["analysis_seconds"] = round(time.time() - t0, 3)
        return result

    # ---- SINGLE-COMPONENT PIPELINE ----
    # First test fast whole-object analytic fit (single box / sphere / cyl / cone / extrusion / revolve)
    # Only on clean CAD meshes (on noisy synthetic meshes, run full S1+S1b so we test the real S1b pipeline!)
    single_fit = None
    if stats["flat_share"] >= 0.28 or stats["el_cv"] >= 0.55:
        single_fit = fit_component_analytic(V, F, diag, tol_p90_rel=0.015)
        if single_fit is not None and (not use_revolve) and single_fit["kind"] == "revolve":
            single_fit = None

    if single_fit is not None:
        terms = [{"term": 0, "op": "add", "src": f"analytic:{single_fit['kind']}", "spec": single_fit["spec"]}]
        result["pipeline"] = "single_analytic"
        result["accepted_terms"] = terms
        result["explained_surface_share"] = 1.0
        result["explained_visible_share"] = 1.0
        result["kind_counts"] = {single_fit["kind"]: 1}
        result["analysis_seconds"] = round(time.time() - t0, 3)
        return result

    # Run S1 + S1b program search
    s1b = _run_s1b_single(V, F, in_obj, work_dir, stats, lam=lam)
    accepted_terms = s1b["accepted_terms"]

    # Measure surface area explained by the accepted program
    expl_share = 0.0
    expl_vis_share = 0.0
    fit_off = None
    if accepted_terms:
        Vp_test, Fp_test, info_t = emit_program(accepted_terms, budget=max(400, 100 * len(accepted_terms)), h=s1b["h"], diag=diag)
        if len(Fp_test) > 0:
            tol_exp = max(3.0 * s1b["h"], 0.015 * diag)
            # Reconstruct manifold for inside-shell test (double_shell)
            m_test = m3d.Manifold(m3d.Mesh(Vp_test.astype(np.float32), Fp_test.astype(np.uint32))) if info_t.get("watertight") else None
            emask, expl_share = _explained_face_mask(V, F, Vp_test, Fp_test, tol_exp, prog_manifold=m_test)
            expl_vis_share = visible_share(area, vis_w, emask)
            if "fit" in fixes:
                fit_off = program_fit_off_share(V, F, vis_w, Vp_test, Fp_test, tol_exp, s1b["h"])
    fit_declined = fit_off is not None and fit_off > FIT_OFF_MAX
    result["fit_gate"] = {"applied": "fit" in fixes, "off_share": None if fit_off is None else round(fit_off, 4),
                          "max": FIT_OFF_MAX, "near_h": FIT_NEAR_H, "declined": fit_declined}
    if fit_declined:
        result["fit_gate"]["declined_terms"] = [t["spec"]["type"] for t in accepted_terms]
        accepted_terms, expl_share, expl_vis_share = [], 0.0, 0.0

    kind_counts = {}
    for t in accepted_terms:
        k = t["spec"]["type"]
        kind_counts[k] = kind_counts.get(k, 0) + 1

    result["pipeline"] = "single_s1b"
    result["s1b"] = {k: v for k, v in s1b.items() if k != "raw_program"}
    result["accepted_terms"] = accepted_terms
    result["kind_counts"] = kind_counts
    result["explained_surface_share"] = round(expl_share, 4)
    result["explained_visible_share"] = round(expl_vis_share, 4)
    result["analysis_seconds"] = round(time.time() - t0, 3)
    return result


# ---------------------------------------------------------------- budgeted emission + residual join

def face_components(analysis: dict[str, Any], V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """FYM-FS12: the analysis's per-face component labels (the ids its terms and repetition groups use) for the welded
    OBJ reloaded by the emission. Recomputing them there gave other ids (khr-lantern: the base instanced at the chain
    links' transforms, post + beam dropped). An analysis without them (a cache of an older run) is refused."""
    fc = analysis.get("face_comp")
    if fc is None or len(fc) != len(F):
        raise ValueError("analysis has no per-face component labels for this mesh (stale cache?): re-run the analysis")
    return np.asarray(fc, dtype=np.int64)


def emit_from_analysis(
    analysis: dict[str, Any],
    budget: int | str,
    out_path: Path,
    work_dir: Path,
    cli: Path,
    *,
    fallback: str = "auto",
    timeout_s: int = 300,
    apply_symmetry: bool = True,
    fixes: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Emit the final mesh at `budget` (int or 'min') from a precomputed `analyse_structure` bundle.

    `fixes` (FYM-FS1): 'visible' decides on the visible-exterior explained share; 'cull' keeps never-seen faces out of
    the residual; 'pay' applies the term-pays rule and the area-share budget split on multi-part inputs."""
    t0 = time.time()
    work_dir.mkdir(parents=True, exist_ok=True)
    in_obj = Path(analysis["welded_obj"])
    V, F = load_any_mesh(in_obj, weld=False)
    stats = analysis["stats"]
    diag = stats["diag"]
    h = stats["h"]
    fn, area = face_normals(V, F)
    tot_area = max(stats["area"], 1e-18)

    is_min = isinstance(budget, str) and str(budget).lower() == "min"
    # For all-residual fallback when budget == 'min', use 0.1% (min 60) so all 3 budgets (1%, 0.25%, min) stay distinct
    fallback_budget = max(60, int(round(0.001 * len(F)))) if is_min else max(12, int(budget))
    pipeline = analysis["pipeline"]
    expl_share = float(analysis.get("explained_surface_share", 0.0))
    if "visible" in fixes and analysis.get("explained_visible_share") is not None:
        expl_share = float(analysis["explained_visible_share"])
    fvis = analysis.get("face_vis")
    vis = np.asarray(fvis, dtype=np.float64) if fvis is not None and len(fvis) == len(F) else None
    sym_planes = analysis.get("symmetry", {}).get("planes", [])

    # -------------------------------- CASE 1: SINGLE-COMPONENT
    if pipeline in ("single_analytic", "single_s1b"):
        terms = analysis.get("accepted_terms", [])

        # All-residual case (stones, organic, scans, taper rejected by draft gate)
        if (not terms) or (expl_share < 0.05):
            # If global symmetry is ultra-clean (<0.2% diag) on a clean CAD mesh (not organic/scan), note it
            ok, fb_used, fb_info = _cook_with_fymesher(
                cli, in_obj, out_path, fallback_budget, fallback, timeout_s, is_closed=stats["closed"]
            )
            Vo, Fo = load_any_mesh(out_path, weld=False) if ok else (np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))
            return {
                "ok": ok,
                "mode": "all_residual_fallback",
                "fallback_used": fb_used,
                "budget": budget,
                "effective_budget": fallback_budget,
                "output_tris": int(len(Fo)),
                "explained_surface_share": round(expl_share, 4),
                "program_terms": 0,
                "symmetry_applied": False,
                "emit_seconds": round(time.time() - t0, 3),
                "fallback_info": fb_info,
            }

        # Pure program emission (program explains >= 92% of surface, or budget == 'min' with >= 60% explained)
        if expl_share >= 0.92 or (is_min and expl_share >= 0.60):
            # Apply global symmetry half+mirror only if plane error < 0.004 (p90) and < 0.010 (p98)
            sym_use = None
            if apply_symmetry and sym_planes and sym_planes[0]["adj_p90_rel"] <= 0.004 and sym_planes[0].get("adj_p98_rel", 0.0) <= 0.010:
                sym_use = sym_planes[0]
            Ve, Fe, einfo = emit_program(
                terms,
                budget="min" if is_min else int(budget),
                h=analysis.get("s1b", {}).get("h", h),
                diag=diag,
                symmetry=sym_use,
            )
            if len(Fe) > 0:
                save_obj(out_path, Ve, Fe)
                return {
                    "ok": True,
                    "mode": "program_only",
                    "fallback_used": None,
                    "budget": budget,
                    "output_tris": int(len(Fe)),
                    "watertight": einfo.get("watertight", False),
                    "explained_surface_share": round(expl_share, 4),
                    "program_terms": len(terms),
                    "symmetry_applied": sym_use is not None,
                    "emit_info": einfo,
                    "emit_seconds": round(time.time() - t0, 3),
                }

        # Hybrid single-component: emit program + cook unexplained residual faces (e.g. gopro_clamp partial)
        num_b = fallback_budget if is_min else int(budget)
        # Allocate budget between program and residual
        prog_b = "min" if is_min else max(24, min(int(num_b * 0.45), int(round(num_b * expl_share))))
        Vp, Fp, einfo = emit_program(terms, budget=prog_b, h=analysis.get("s1b", {}).get("h", h), diag=diag)
        tol_exp = max(3.0 * analysis.get("s1b", {}).get("h", h), 0.015 * diag)
        expl_mask, expl_actual = _explained_face_mask(V, F, Vp, Fp, tol_exp)
        res_mask = ~expl_mask
        if "cull" in fixes and vis is not None:
            res_mask &= vis > 0.0  # FYM-FS1 (4): never-seen faces are not cooked into the residual
        # Drop tiny fringe components (< 0.3% area)
        Vr, Fr = extract_submesh(V, F, res_mask)
        res_b = max(16, num_b - len(Fp))
        parts = [(Vp, Fp)] if len(Fp) > 0 else []
        fb_used = None
        if len(Fr) >= 8 and res_b >= 8:
            res_in = work_dir / "residual_in.obj"
            res_out = work_dir / "residual_out.obj"
            save_obj(res_in, Vr, Fr)
            # Residual surface cutout has open boundaries -> decimate
            ok_r, fb_used, _ = _cook_with_fymesher(cli, res_in, res_out, res_b, "decimate", timeout_s, is_closed=False)
            if ok_r:
                Vrc, Frc = load_any_mesh(res_out, weld=False)
                parts.append((Vrc, Frc))

        V_fin, F_fin = _merge_vf_list(parts)
        save_obj(out_path, V_fin, F_fin)
        return {
            "ok": len(F_fin) > 0,
            "mode": "hybrid_program_plus_residual",
            "fallback_used": fb_used,
            "budget": budget,
            "output_tris": int(len(F_fin)),
            "program_tris": int(len(Fp)),
            "residual_tris": int(len(F_fin) - len(Fp)),
            "explained_surface_share": round(expl_actual, 4),
            "program_terms": len(terms),
            "symmetry_applied": False,
            "emit_seconds": round(time.time() - t0, 3),
        }

    # -------------------------------- CASE 2: MULTI-PART HYBRID (analytic + instanced repetitions + cooked residual)
    clab = face_components(analysis, V, F)
    nc = int(clab.max()) + 1 if len(clab) else 0
    comp_areas = np.bincount(clab, weights=area, minlength=max(1, nc))
    analytic_list = analysis.get("analytic_terms", [])
    slab_list = analysis.get("slab_terms", [])
    rep_groups = analysis.get("repetition", {}).get("groups", [])

    # Check if we have ANY structure at all (analytic terms, slabs, OR repetition groups)
    has_structure = bool(analytic_list or slab_list or rep_groups)
    if not has_structure:
        ok, fb_used, fb_info = _cook_with_fymesher(
            cli, in_obj, out_path, fallback_budget, fallback, timeout_s, is_closed=stats["closed"]
        )
        Vo, Fo = load_any_mesh(out_path, weld=False) if ok else (np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))
        return {
            "ok": ok,
            "mode": "all_residual_fallback",
            "fallback_used": fb_used,
            "budget": budget,
            "effective_budget": fallback_budget,
            "output_tris": int(len(Fo)),
            "explained_surface_share": 0.0,
            "program_terms": 0,
            "symmetry_applied": False,
            "emit_seconds": round(time.time() - t0, 3),
        }

    # Map analytic/slab components
    analytic_by_comp: dict[int, dict[str, Any]] = {}
    for a in analytic_list:
        analytic_by_comp[int(a["comp"])] = a
    for s in slab_list:
        analytic_by_comp[int(s["comp"])] = s

    # Determine effective numeric budget
    # For budget == 'min' on multi-part: analytic terms at 'min', residual scaled cleanly to low budget (0.25% of residual tris, min 120)
    res_face_mask = np.ones(len(F), dtype=bool)
    for cid in analytic_by_comp:
        res_face_mask &= (clab != cid)
    n_res_in_faces = int(res_face_mask.sum())
    res_area_share = float(area[res_face_mask].sum() / tot_area)

    if is_min:
        total_budget = None
        analytic_budget: int | str = "min"
        # Minimal residual budget for unmodeled components (0.1%, min 60) so min < 0.25%
        res_budget_total = max(60, int(round(0.001 * len(F)))) if n_res_in_faces > 0 else 0
    else:
        total_budget = max(24, int(budget))
    pay_report: dict[str, Any] | None = None
    if "pay" in fixes and analytic_by_comp:
        # FYM-FS1 (3): a term pays when its own triangles (at its 'min' topology, times its instances) are <= the
        # triangles the residual would spend on the same visible area at the uniform rate rho = B / visible area.
        # B = the numeric budget ('min': the residual's own minimum budget plus every term's minimum triangles).
        w = area if vis is None else area * vis
        a_vis_tot = max(float(w.sum()), 1e-18)
        comp_vis = np.bincount(clab, weights=w, minlength=max(1, nc))
        protos: dict[int, list[int]] = {}
        for cid, a in analytic_by_comp.items():
            protos.setdefault(int(a.get("proto_comp", cid)), []).append(int(cid))
        cost: dict[int, int] = {}
        for pc, cids in protos.items():
            al, _ = allocate_budget([{"op": "add", "spec": analytic_by_comp[cids[0]]["spec"]}], "min", h=h, diag=diag)
            tm = build_term_manifold(analytic_by_comp[cids[0]]["spec"], al[0])
            c1 = len(manifold_to_vf(tm)[1]) if tm is not None and not tm.is_empty() else 10**9
            cost[pc] = c1 * len(cids)
        b_pay = (max(60, int(round(0.001 * len(F)))) + sum(c for c in cost.values() if c < 10**9)) if is_min else total_budget
        rho = float(b_pay) / a_vis_tot
        dropped = []
        for pc, cids in protos.items():
            a_i = float(sum(comp_vis[c] for c in cids))
            if cost[pc] > rho * a_i:
                dropped.append({"proto_comp": pc, "instances": len(cids), "tris": cost[pc], "pays_up_to": round(rho * a_i, 1)})
                for c in cids:
                    analytic_by_comp.pop(c, None)
        pay_report = {"rule": "term tris <= (budget / visible area) x term visible area", "budget_for_rule": b_pay,
                      "kept_protos": len(protos) - len(dropped), "dropped": dropped}
        res_face_mask = np.ones(len(F), dtype=bool)
        for cid in analytic_by_comp:
            res_face_mask &= (clab != cid)
        n_res_in_faces = int(res_face_mask.sum())
        expl_share = visible_share(area, vis, ~res_face_mask)
        min_cost_kept = sum(cost[pc] for pc in protos if any(c in analytic_by_comp for c in protos[pc]))
        if is_min:
            res_budget_total = max(60, int(round(0.001 * len(F)))) if n_res_in_faces > 0 else 0
    if not is_min:
        # Give analytic terms a compact fraction (they need far fewer tris per unit area!)
        n_an = len(analytic_by_comp)
        if n_an > 0 and n_res_in_faces > 0 and "pay" in fixes:
            # FYM-FS1 (3): the program gets at most its visible-area share; what it does not use goes to the residual
            analytic_budget = max(min_cost_kept, int(round(total_budget * expl_share)))
        elif n_an > 0 and n_res_in_faces > 0:
            an_target = max(12 * n_an, int(round(total_budget * min(0.45, max(0.12, expl_share)))))
            analytic_budget = min(an_target, max(12 * n_an, int(total_budget * 0.6)))
        elif n_an > 0:
            analytic_budget = total_budget
        else:
            analytic_budget = 0

    # 1. Emit analytic prototypes ONCE and instance across repeated copies!
    emitted_parts: list[tuple[np.ndarray, np.ndarray]] = []
    analytic_proto_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    unique_proto_terms = []
    unique_proto_cids = []
    for cid, a in sorted(analytic_by_comp.items()):
        pc = int(a.get("proto_comp", cid))
        if pc not in unique_proto_cids:
            unique_proto_cids.append(pc)
            unique_proto_terms.append({"op": "add", "spec": a["spec"]})

    instanced_emitted_tris_saved = 0
    analytic_tris_total = 0
    if unique_proto_terms:
        # Allocate budget across all analytic instances (proportional to visible area)
        if analytic_budget == "min":
            allocs, _ = allocate_budget(unique_proto_terms, "min", h=h, diag=diag)
        else:
            # Divide by average multiplicity so total emitted analytic tris fits analytic_budget
            mult = len(analytic_by_comp) / max(1, len(unique_proto_terms))
            allocs, _ = allocate_budget(unique_proto_terms, max(12 * len(unique_proto_terms), int(analytic_budget / max(1.0, mult))), h=h, diag=diag)
        for pc, term, alloc in zip(unique_proto_cids, unique_proto_terms, allocs):
            tm = build_term_manifold(term["spec"], alloc)
            if tm is not None and not tm.is_empty():
                analytic_proto_cache[pc] = manifold_to_vf(tm)

        for cid, a in sorted(analytic_by_comp.items()):
            pc = int(a.get("proto_comp", cid))
            if pc not in analytic_proto_cache:
                continue
            Vp, Fp = analytic_proto_cache[pc]
            T = np.asarray(a.get("T", np.eye(4).tolist()), dtype=np.float64)
            Vi, Fi = _transform_vf(Vp, Fp, T)
            emitted_parts.append((Vi, Fi))
            analytic_tris_total += len(Fi)
            if cid != pc:
                instanced_emitted_tris_saved += len(Fi)

    # 2. Cook residual components: repeated residual groups cooked ONCE & instanced; non-repeated cooked together!
    if total_budget is not None:
        res_budget_total = max(0, total_budget - analytic_tris_total)

    residual_tris_total = 0
    fb_used = None
    if n_res_in_faces > 0 and res_budget_total >= 8:
        # Identify repeated residual groups (groups whose prototype is NOT analytic)
        rep_res_groups = [g for g in rep_groups if int(g["proto_comp"]) not in analytic_by_comp]
        rep_res_comps = {int(m["comp"]) for g in rep_res_groups for m in g["instances"]}

        # Separate non-repeated residual faces
        other_res_mask = res_face_mask.copy()
        for cid in rep_res_comps:
            other_res_mask &= (clab != cid)

        # Compute area shares among residual pieces to split res_budget_total cleanly
        grp_areas = [sum(float(comp_areas[int(m["comp"])]) for m in g["instances"]) for g in rep_res_groups]
        other_area = float(area[other_res_mask].sum())
        tot_res_area = max(sum(grp_areas) + other_area, 1e-18)

        # Decide whether to cook residual groups as instanced prototypes (only when budget per copy >= 12 tris)
        instanced_groups_used = []
        fallback_back_to_other = set()
        for g, ga in zip(rep_res_groups, grp_areas):
            k = int(g["count"])
            gb = int(round(res_budget_total * (ga / tot_res_area)))
            per_copy_b = gb // max(1, k)
            if per_copy_b >= 16:
                instanced_groups_used.append((g, per_copy_b, ga))
            else:
                # Budget too tight to spend >= 16 tris per copy: pool into combined residual (let voxel/QEM handle)
                for m in g["instances"]:
                    fallback_back_to_other.add(int(m["comp"]))

        for cid in fallback_back_to_other:
            other_res_mask |= (clab == cid)

        spent_rep = 0
        for g, per_copy_b, _ in instanced_groups_used:
            pc = int(g["proto_comp"])
            Vc, Fc = extract_submesh(V, F, clab == pc)
            p_in = work_dir / f"rep_proto_{g['group_id']}_in.obj"
            p_out = work_dir / f"rep_proto_{g['group_id']}_out.obj"
            save_obj(p_in, Vc, Fc)
            c_st = _mesh_stats(Vc, Fc)
            ok_p, _, _ = _cook_with_fymesher(cli, p_in, p_out, per_copy_b, "decimate", timeout_s, is_closed=c_st["closed"])
            if ok_p:
                Vpc, Fpc = load_any_mesh(p_out, weld=False)
                for m in g["instances"]:
                    T = np.asarray(m["T"], dtype=np.float64)
                    Vi, Fi = _transform_vf(Vpc, Fpc, T)
                    emitted_parts.append((Vi, Fi))
                    residual_tris_total += len(Fi)
                    spent_rep += len(Fi)
                    if int(m["comp"]) != pc:
                        instanced_emitted_tris_saved += len(Fi)

        rem_b = max(12, res_budget_total - spent_rep)
        if other_res_mask.any() and rem_b >= 12:
            Vo_in, Fo_in = extract_submesh(V, F, other_res_mask)
            o_in = work_dir / "other_res_in.obj"
            o_out = work_dir / "other_res_out.obj"
            save_obj(o_in, Vo_in, Fo_in)
            o_st = _mesh_stats(Vo_in, Fo_in)
            # For multi-part soups with hidden interiors, voxel works great at moderate/low budgets when fallback=='auto'
            # Wait: check if voxel fails or stalls; _cook_with_fymesher falls back cleanly to decimate!
            res_fb = fallback if fallback != "auto" else ("voxel" if (o_st["closed"] or len(Fo_in) > 20000) else "decimate")
            ok_o, fb_used, _ = _cook_with_fymesher(cli, o_in, o_out, rem_b, res_fb, timeout_s, is_closed=o_st["closed"])
            if ok_o:
                Voo, Foo = load_any_mesh(o_out, weld=False)
                emitted_parts.append((Voo, Foo))
                residual_tris_total += len(Foo)

    V_fin, F_fin = _merge_vf_list(emitted_parts)
    if len(F_fin) == 0:
        # Safety net: fall back to direct cook of input
        ok, fb_used, _ = _cook_with_fymesher(cli, in_obj, out_path, fallback_budget, fallback, timeout_s, is_closed=stats["closed"])
        V_fin, F_fin = load_any_mesh(out_path, weld=False) if ok else (np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))
    else:
        save_obj(out_path, V_fin, F_fin)

    return {
        "ok": len(F_fin) > 0,
        "mode": "multipart_hybrid",
        "fallback_used": fb_used,
        "budget": budget,
        "output_tris": int(len(F_fin)),
        "program_tris": analytic_tris_total,
        "residual_tris": residual_tris_total,
        "instanced_emitted_tris_saved": instanced_emitted_tris_saved,
        "explained_surface_share": round(expl_share, 4),
        "program_terms": len(analytic_by_comp),
        "repetition_groups": len(rep_groups),
        "pay_rule": pay_report,
        "symmetry_applied": False,
        "emit_seconds": round(time.time() - t0, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Structure search + optimal-topology emission + cooked residual arm.")
    ap.add_argument("input", help="input mesh (.obj, .glb, .gltf)")
    ap.add_argument("--budget", required=True, help="target triangles (int) or 'min' ('as few as the program needs')")
    ap.add_argument("-o", "--out", required=True, help="output mesh path (.obj)")
    ap.add_argument("--timeout", type=int, default=600, help="wall-clock timeout in seconds")
    ap.add_argument("--fymesher-bin", help="path to fymesher CLI binary")
    ap.add_argument("--fallback", choices=["auto", "voxel", "decimate"], default="auto")
    ap.add_argument("--lambda", dest="lam", type=float, default=0.01)
    ap.add_argument("--cache-json", help="optional path inside out dir to load/save structure analysis")
    ap.add_argument("--report", help="optional JSON report path inside out dir")
    ap.add_argument("--keep-work", action="store_true", help="keep scratch subdir inside out dir")
    ap.add_argument("--no-symmetry", action="store_true")
    ap.add_argument("--no-repetition", action="store_true")
    ap.add_argument("--no-revolve", action="store_true")
    ap.add_argument("--no-planar", action="store_true")
    a = ap.parse_args()

    def _alarm_handler(signum, frame):
        raise TimeoutError(f"structure_arm exceeded timeout {a.timeout}s")

    if a.timeout > 0:
        signal.signal(signal.SIGALRM, _alarm_handler)
        signal.alarm(a.timeout)

    t0 = time.time()
    in_path = Path(a.input).resolve()
    out_path = Path(a.out).resolve()
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    cli = Path(a.fymesher_bin) if a.fymesher_bin else find_cli()
    os.environ["FYMESHER_BIN"] = str(cli)

    work_dir = out_dir / f".structure_work_{out_path.stem}_{os.getpid()}"
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        cache_p = Path(a.cache_json).resolve() if a.cache_json else None
        if cache_p is not None and cache_p.is_file():
            analysis = json.loads(cache_p.read_text())
        else:
            analysis = None
        if analysis is not None and analysis.get("face_comp") is None:
            analysis = None  # FYM-FS12: a cache without per-face component labels is stale
        if analysis is not None:
            # Ensure welded_obj exists
            if not Path(analysis.get("welded_obj", "")).is_file():
                V, F = load_any_mesh(in_path, weld=True)
                in_obj = work_dir / "input_welded.obj"
                save_obj(in_obj, V, F)
                analysis["welded_obj"] = str(in_obj)
        else:
            analysis = analyse_structure(
                in_path,
                work_dir,
                use_symmetry=not a.no_symmetry,
                use_repetition=not a.no_repetition,
                use_revolve=not a.no_revolve,
                use_planar=not a.no_planar,
                lam=a.lam,
            )
            if cache_p is not None:
                cache_p.parent.mkdir(parents=True, exist_ok=True)
                # Copy welded_obj next to cache so subsequent budgets can reuse it even after work_dir cleanup
                cached_obj = cache_p.with_suffix(".welded.obj")
                shutil.copy2(analysis["welded_obj"], cached_obj)
                analysis["welded_obj"] = str(cached_obj)
                cache_p.write_text(json.dumps(analysis))

        rem_t = max(30, int(a.timeout - (time.time() - t0)))
        budget_val: int | str = "min" if str(a.budget).lower() == "min" else int(a.budget)
        emit_rep = emit_from_analysis(
            analysis,
            budget_val,
            out_path,
            work_dir,
            cli,
            fallback=a.fallback,
            timeout_s=rem_t,
            apply_symmetry=not a.no_symmetry,
        )
        full_rep = {
            "input": str(in_path),
            "output": str(out_path),
            "pipeline": analysis["pipeline"],
            "stats": analysis["stats"],
            "kind_counts": analysis.get("kind_counts", {}),
            "symmetry_planes": len(analysis.get("symmetry", {}).get("planes", [])),
            "repetition": {k: v for k, v in analysis.get("repetition", {}).items() if k != "groups"},
            "planar_diag": analysis.get("planar_diag", {}),
            "emit": emit_rep,
            "total_seconds": round(time.time() - t0, 3),
        }
        if a.report:
            Path(a.report).write_text(json.dumps(full_rep, indent=2))
        print(json.dumps(full_rep))
        sys.exit(0 if emit_rep.get("ok") else 2)
    except TimeoutError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr)
        sys.exit(124)
    finally:
        if not a.keep_work and work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
