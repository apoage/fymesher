#!/usr/bin/env python3
"""Family E long-shot prototypes:
- L20: ISO -> QEM sandwich (recipes/longshot/l20_iso_qem_sandwich.json)
- L21: QEM -> ISO -> project -> QEM (both router recipe and explicit original-surface reprojection)
- L22: Voxel then reproject (fymesher voxel --faces, --sharp, and raw voxel + visible-surface reproject + QEM)
- L24: Delete hidden faces, then reduce (both clean.t210 recipe and direct visibility==0 face drop + QEM)
- L25: Reduce half, mirror back (fymesher mirror-asym + clip + locked seam QEM + mirror + weld)
- L26: "LOD up": refine from coarsest level by longest-edge error bisection + project to original
- L27: Nested LOD chain for geomorphing (both chained QEM and strict vertex-subset half-edge QEM)
- L28: Detect and rebuild cylinders (PCA cylinder fitting + clean N-sided cylinder replacement + QEM rest)

Re-runnable standalone CLI; writes only under --out.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (  # noqa: E402
    build_o3d_scene,
    compute_visibility_scores,
    decimate_with_weights,
    face_normals_and_areas,
    load_welded_mesh,
    mesh_bbox_diag,
    project_points,
    run_fymesher,
    weld_exact_ordered,
    write_obj,
)
from family_d_weights import _qem_numba_core  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]


def run_l20(fymesher_bin: str, mesh_path: Path, budget: int, out_dir: Path) -> dict[str, Any]:
    """L20: FEAT(30 deg) -> ISO(edge = 0.5x target -> 4x budget) -> QEM(budget)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    recipe = REPO_ROOT / "recipes" / "longshot" / "l20_iso_qem_sandwich.json"
    run_dir = out_dir / "router_out"
    iso_budget = min(200_000, max(budget * 4, 1200))
    res = run_fymesher(
        fymesher_bin,
        [
            "run",
            str(recipe),
            str(mesh_path),
            "-o",
            str(run_dir),
            "--set",
            f"budget.tris={int(budget)}",
            "--set",
            f"iso.target_faces={int(iso_budget)}",
        ],
        time_file=out_dir / "arm.time",
    )
    cand = run_dir / "out.glb"
    return {
        "arm": "l20_iso_qem",
        "rc": res["rc"],
        "candidate": str(cand) if res["rc"] == 0 and cand.is_file() else None,
        "wall_s": res["wall_s"],
        "peak_kb": res["peak_kb"],
        "error": res["stderr"].strip()[-300:] if res["rc"] != 0 else "",
    }


def run_l21(fymesher_bin: str, mesh_path: Path, budget: int, out_dir: Path, *, project_to_orig: bool = True) -> dict[str, Any]:
    """L21: QEM(2x target) -> ISO(2x target) -> [project to original] -> QEM(target)."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    mid_budget = max(budget * 2, 600)
    if not project_to_orig:
        recipe = REPO_ROOT / "recipes" / "longshot" / "l21_qem_iso_qem.json"
        run_dir = out_dir / "router_out"
        res = run_fymesher(
            fymesher_bin,
            [
                "run",
                str(recipe),
                str(mesh_path),
                "-o",
                str(run_dir),
                "--set",
                f"budget.tris={int(budget)}",
                "--set",
                f"pre_qem.target_faces={int(mid_budget)}",
                "--set",
                f"iso.target_faces={int(mid_budget)}",
            ],
            time_file=out_dir / "arm.time",
        )
        cand = run_dir / "out.glb"
        return {
            "arm": "l21_qem_iso_qem_recipe",
            "rc": res["rc"],
            "candidate": str(cand) if res["rc"] == 0 and cand.is_file() else None,
            "wall_s": res["wall_s"],
            "peak_kb": res["peak_kb"],
            "error": res["stderr"].strip()[-300:] if res["rc"] != 0 else "",
        }

    # Explicit original-surface projection variant: QEM(2x) -> ISO(2x) -> project to original -> QEM(target)
    pre_glb = out_dir / "pre_qem.glb"
    r1 = run_fymesher(fymesher_bin, ["decimate", str(mesh_path), "-o", str(pre_glb), "--target-faces", str(mid_budget)])
    if r1["rc"] != 0 or not pre_glb.is_file():
        return {"arm": "l21_qem_iso_proj_qem", "rc": r1["rc"], "candidate": None, "wall_s": time.monotonic() - t0, "error": r1["stderr"][-200:]}

    iso_glb = out_dir / "iso.glb"
    r2 = run_fymesher(
        fymesher_bin,
        ["remesh", str(pre_glb), "-o", str(iso_glb), "--target-faces", str(mid_budget), "--iterations", "5", "--budget-iterations", "2", "--predecimate", "0"],
    )
    if r2["rc"] != 0 or not iso_glb.is_file():
        return {"arm": "l21_qem_iso_proj_qem", "rc": r2["rc"], "candidate": None, "wall_s": time.monotonic() - t0, "error": r2["stderr"][-200:]}

    V_orig, F_orig = load_welded_mesh(mesh_path)
    V_iso, F_iso = load_welded_mesh(iso_glb)
    diag = max(mesh_bbox_diag(V_orig), 1e-12)
    scene = build_o3d_scene(V_orig, F_orig)
    V_proj = project_points(V_iso, scene, max_move=0.02 * diag)
    proj_obj = write_obj(out_dir / "iso_proj.obj", V_proj, F_iso)
    cand = out_dir / "candidate.glb"
    r3 = run_fymesher(
        fymesher_bin,
        ["decimate", str(proj_obj), "-o", str(cand), "--target-faces", str(int(budget))],
        time_file=out_dir / "qem.time",
    )
    return {
        "arm": "l21_qem_iso_proj_qem",
        "rc": r3["rc"],
        "candidate": str(cand) if r3["rc"] == 0 and cand.is_file() else None,
        "wall_s": time.monotonic() - t0,
        "peak_kb": r3["peak_kb"],
        "error": r3["stderr"].strip()[-300:] if r3["rc"] != 0 else "",
    }


def run_l22(fymesher_bin: str, mesh_path: Path, budget: int, out_dir: Path, *, sharp: bool = False) -> dict[str, Any]:
    """L22: Voxel then reproject to visible surface -> QEM (`fymesher voxel --faces B [--sharp]`)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cand = out_dir / "candidate.glb"
    args = ["voxel", str(mesh_path), "-o", str(cand), "--faces", str(int(budget))]
    if sharp:
        args.append("--sharp")
    res = run_fymesher(fymesher_bin, args, time_file=out_dir / "arm.time")
    return {
        "arm": "l22_voxel_sharp" if sharp else "l22_voxel_reproject",
        "rc": res["rc"],
        "candidate": str(cand) if res["rc"] == 0 and cand.is_file() else None,
        "wall_s": res["wall_s"],
        "peak_kb": res["peak_kb"],
        "error": res["stderr"].strip()[-300:] if res["rc"] != 0 else "",
    }


def run_l24(fymesher_bin: str, mesh_path: Path, budget: int, out_dir: Path, *, mode: str = "vis_drop") -> dict[str, Any]:
    """L24: Delete hidden faces (score==0) then QEM, or `clean.t210` (visibility drop + seal) -> QEM."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    if mode == "clean_recipe":
        recipe = REPO_ROOT / "recipes" / "longshot" / "l24_clean_drop_hidden_qem.json"
        run_dir = out_dir / "router_out"
        res = run_fymesher(
            fymesher_bin,
            ["run", str(recipe), str(mesh_path), "-o", str(run_dir), "--set", f"budget.tris={int(budget)}"],
            time_file=out_dir / "arm.time",
        )
        cand = run_dir / "out.glb"
        return {
            "arm": "l24_clean_drop_qem",
            "rc": res["rc"],
            "candidate": str(cand) if res["rc"] == 0 and cand.is_file() else None,
            "wall_s": res["wall_s"],
            "peak_kb": res["peak_kb"],
            "error": res["stderr"].strip()[-300:] if res["rc"] != 0 else "",
        }

    # Direct visibility == 0 face deletion -> QEM
    V, F = load_welded_mesh(mesh_path)
    in_obj = write_obj(out_dir / "welded.obj", V, F)
    scores = compute_visibility_scores(fymesher_bin, in_obj, out_dir / "vis", dirs=64)
    if len(scores) != len(F):
        return {"arm": "l24_delete_hidden", "rc": 1, "candidate": None, "wall_s": time.monotonic() - t0, "error": f"score len {len(scores)} != {len(F)}"}
    keep = scores > 0.0
    if np.count_nonzero(keep) < 4:
        return {"arm": "l24_delete_hidden", "rc": 1, "candidate": None, "wall_s": time.monotonic() - t0, "error": "all faces hidden"}
    F_vis = F[keep]
    # Compact vertices
    uniq, inv = np.unique(F_vis.ravel(), return_inverse=True)
    V_vis = V[uniq]
    F_vis = inv.reshape(-1, 3).astype(np.int32)
    vis_obj = write_obj(out_dir / "visible_only.obj", V_vis, F_vis)
    cand = out_dir / "candidate.glb"
    res_q = run_fymesher(
        fymesher_bin,
        ["decimate", str(vis_obj), "-o", str(cand), "--target-faces", str(int(budget))],
        time_file=out_dir / "qem.time",
    )
    return {
        "arm": "l24_delete_hidden",
        "rc": res_q["rc"],
        "candidate": str(cand) if res_q["rc"] == 0 and cand.is_file() else None,
        "wall_s": time.monotonic() - t0,
        "peak_kb": res_q["peak_kb"],
        "dropped_faces": int(len(F) - len(F_vis)),
        "dropped_share": float(1.0 - len(F_vis) / max(len(F), 1)),
        "error": res_q["stderr"].strip()[-300:] if res_q["rc"] != 0 else "",
    }


def _clip_mesh_positive_half(V: np.ndarray, F: np.ndarray, axis: int, offset: float, eps: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact triangle-plane clip keeping x[axis] >= offset, returning (V_half, F_half, on_plane_mask)."""
    d = V[:, axis] - offset
    # Snap vertices within eps of plane onto exact plane
    V_s = V.copy()
    near = np.abs(d) <= eps
    V_s[near, axis] = offset
    d[near] = 0.0

    new_verts: list[np.ndarray] = [V_s]
    extra_v: list[list[float]] = []
    edge_split: dict[tuple[int, int], int] = {}
    nv0 = len(V_s)

    def get_split(i: int, j: int) -> int:
        key = (i, j) if i < j else (j, i)
        if key in edge_split:
            return edge_split[key]
        di, dj = d[i], d[j]
        t = di / (di - dj)
        pt = V_s[i] + t * (V_s[j] - V_s[i])
        pt[axis] = offset
        idx = nv0 + len(extra_v)
        extra_v.append(pt.tolist())
        edge_split[key] = idx
        return idx

    out_tris: list[tuple[int, int, int]] = []
    for a, b, c in F:
        ia, ib, ic = int(a), int(b), int(c)
        da, db, dc = d[ia], d[ib], d[ic]
        pa, pb, pc = da >= 0.0, db >= 0.0, dc >= 0.0
        cnt = int(pa) + int(pb) + int(pc)
        if cnt == 0:
            continue
        if cnt == 3:
            out_tris.append((ia, ib, ic))
        elif cnt == 1:
            # Rotate so single positive vertex is first
            if pa:
                v0, v1, v2 = ia, ib, ic
            elif pb:
                v0, v1, v2 = ib, ic, ia
            else:
                v0, v1, v2 = ic, ia, ib
            if d[v0] == 0.0:
                continue
            s01 = get_split(v0, v1)
            s02 = get_split(v0, v2)
            out_tris.append((v0, s01, s02))
        else:
            # 2 positive, 1 strictly negative; rotate so negative vertex is v2
            if not pa:
                v0, v1, v2 = ib, ic, ia
            elif not pb:
                v0, v1, v2 = ic, ia, ib
            else:
                v0, v1, v2 = ia, ib, ic
            s02 = get_split(v0, v2)
            s12 = get_split(v1, v2)
            out_tris.append((v0, v1, s12))
            out_tris.append((v0, s12, s02))

    if extra_v:
        V_all = np.vstack([V_s, np.asarray(extra_v, dtype=np.float64)])
    else:
        V_all = V_s
    if not out_tris:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32), np.zeros(0, dtype=bool)
    F_raw = np.asarray(out_tris, dtype=np.int32)
    # Compact & exact-weld
    uniq, inv = np.unique(F_raw.ravel(), return_inverse=True)
    Vh, Fh = weld_exact_ordered(V_all[uniq], inv.reshape(-1, 3))
    on_plane = np.abs(Vh[:, axis] - offset) <= 2.0 * eps
    return Vh, Fh, on_plane


def run_l25(fymesher_bin: str, mesh_path: Path, budget: int, out_dir: Path, *, max_asym_rel: float = 0.03) -> dict[str, Any]:
    """L25: Detect mirror plane (fymesher mirror-asym) -> clip half -> lock cut plane -> QEM(B/2) -> mirror -> weld."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    V, F = load_welded_mesh(mesh_path)
    lo, hi = V.min(axis=0), V.max(axis=0)
    mid = 0.5 * (lo + hi)
    diag = max(float(np.linalg.norm(hi - lo)), 1e-12)

    # Probe all 3 axes at both world 0.0 and bbox midpoint using fymesher mirror-asym
    best_axis = None
    best_offset = 0.0
    best_asym = float("inf")
    axis_names = ("x", "y", "z")
    for ax_i, ax_name in enumerate(axis_names):
        offsets = [float(mid[ax_i])]
        if abs(mid[ax_i]) > 1e-4 * diag:
            offsets.append(0.0)
        for off in offsets:
            r = run_fymesher(fymesher_bin, ["mirror-asym", str(mesh_path), "--axis", ax_name, "--offset", f"{off:.9g}", "--samples", "40000"])
            if r["rc"] == 0:
                doc = json.loads(r["stdout"])
                dist_d = doc.get("distance", {})
                m1 = dist_d.get("cand_to_ref", {}).get("mean")
                m2 = dist_d.get("ref_to_cand", {}).get("mean")
                if m1 is not None and m2 is not None:
                    asym_rel = 0.5 * (float(m1) + float(m2)) / diag
                elif "hausdorff_rel" in doc:
                    asym_rel = float(doc["hausdorff_rel"])
                else:
                    asym_rel = float("inf")
                if asym_rel < best_asym:
                    best_asym = asym_rel
                    best_axis = ax_i
                    best_offset = off

    if best_axis is None or best_asym > max_asym_rel:
        return {
            "arm": "l25_half_mirror",
            "rc": 0,
            "skipped_asymmetric": True,
            "best_asym_rel": float(best_asym),
            "candidate": None,
            "wall_s": time.monotonic() - t0,
            "peak_kb": None,
            "error": f"asymmetric (best mean_asym_rel={best_asym:.4f} > {max_asym_rel})",
        }

    eps = 1e-5 * diag
    Vh, Fh, on_plane = _clip_mesh_positive_half(V, F, best_axis, best_offset, eps)
    if len(Fh) < 4:
        return {"arm": "l25_half_mirror", "rc": 1, "candidate": None, "wall_s": time.monotonic() - t0, "error": "empty clipped half"}

    half_budget = max(4, budget // 2)
    half_glb = out_dir / "half_dec.glb"
    # Let fymesher's open-boundary constraint planes keep the cut seam on the mirror plane while allowing edges ALONG
    # the seam to collapse cleanly to budget/2 (hard-locking every seam vertex prevents reaching coarse budgets!).
    half_in = write_obj(out_dir / "half_in.obj", Vh, Fh)
    res_q = run_fymesher(
        fymesher_bin,
        ["decimate", str(half_in), "-o", str(half_glb), "--target-faces", str(half_budget)],
        time_file=out_dir / "qem.time",
    )
    if res_q["rc"] != 0 or not half_glb.is_file():
        return {"arm": "l25_half_mirror", "rc": res_q["rc"], "candidate": None, "wall_s": time.monotonic() - t0, "error": res_q["stderr"][-200:]}

    Vd, Fd = load_welded_mesh(half_glb)
    # Snap boundary vertices near mirror plane onto exact mirror plane so mirror weld is watertight
    near_seam = np.abs(Vd[:, best_axis] - best_offset) <= 1e-3 * diag
    Vd[near_seam, best_axis] = best_offset
    Vm = Vd.copy()
    Vm[:, best_axis] = 2.0 * best_offset - Vm[:, best_axis]
    # Flip triangle winding on mirrored copy
    Fm = Fd[:, [0, 2, 1]] + len(Vd)
    V_full, F_full = weld_exact_ordered(np.vstack([Vd, Vm]), np.vstack([Fd, Fm]))
    cand = write_obj(out_dir / "candidate.obj", V_full, F_full)
    return {
        "arm": "l25_half_mirror",
        "rc": 0,
        "skipped_asymmetric": False,
        "axis": axis_names[best_axis],
        "offset": best_offset,
        "best_asym_rel": float(best_asym),
        "candidate": str(cand),
        "wall_s": time.monotonic() - t0,
        "peak_kb": res_q["peak_kb"],
        "tris": int(len(F_full)),
        "error": "",
    }


def _refine_step_longest_edge(
    V: np.ndarray,
    F: np.ndarray,
    scene: o3d.t.geometry.RaycastingScene,
    target_faces: int,
    diag: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Refine coarse mesh upward toward `target_faces` by splitting highest-error edges & projecting to original."""
    Vc = V.copy()
    Fc = F.copy()
    while len(Fc) < target_faces:
        # Compute midpoint error of every unique edge against original surface
        e01 = np.sort(Fc[:, [0, 1]], axis=1)
        e12 = np.sort(Fc[:, [1, 2]], axis=1)
        e20 = np.sort(Fc[:, [2, 0]], axis=1)
        all_e = np.vstack([e01, e12, e20])
        keys = all_e[:, 0].astype(np.int64) * (len(Vc) + 1) + all_e[:, 1].astype(np.int64)
        uniq_keys, first_idx = np.unique(keys, return_index=True)
        ue = all_e[first_idx]
        mids = 0.5 * (Vc[ue[:, 0]] + Vc[ue[:, 1]])
        elen = np.linalg.norm(Vc[ue[:, 1]] - Vc[ue[:, 0]], axis=1)
        # Distance of midpoint from original surface (error-guided refinement!)
        cp = project_points(mids, scene)
        merr = np.linalg.norm(cp - mids, axis=1)
        # Combined priority: surface error + 0.1 * edge length (prevents unsplit gigantic flat triangles)
        prio = merr + 0.05 * elen

        # Decide how many edges to split in this round (each interior split adds ~2 tris)
        need_tris = target_faces - len(Fc)
        n_split = max(1, min(len(ue), max(need_tris // 2, 1)))
        # Cap batch split to 40% of edges per pass so refinement stays adaptive across rounds
        if len(Fc) * 2 < target_faces:
            n_split = min(n_split, max(1, int(0.45 * len(ue))))
        top_idx = np.argpartition(-prio, n_split - 1)[:n_split]

        # Build map of split edge -> new vertex id (projected onto original!)
        split_map: dict[tuple[int, int], int] = {}
        new_pts = cp[top_idx]
        # Clamp move to <= 0.5 * edge length to avoid wild jumps across thin walls
        raw_d = new_pts - mids[top_idx]
        dn = np.linalg.norm(raw_d, axis=1)
        lim = 0.5 * elen[top_idx]
        over = dn > lim
        if np.any(over):
            new_pts[over] = mids[top_idx][over] + raw_d[over] * (lim[over] / np.maximum(dn[over], 1e-18))[:, None]

        nv0 = len(Vc)
        for k, ei in enumerate(top_idx):
            split_map[(int(ue[ei, 0]), int(ue[ei, 1]))] = nv0 + k
        Vc = np.vstack([Vc, new_pts])

        # Conforming triangle subdivision (1, 2, or 3 split edges -> 2, 3, or 4 sub-triangles, ZERO T-junctions!)
        new_tris = []
        for a, b, c in Fc:
            ia, ib, ic = int(a), int(b), int(c)
            m01 = split_map.get((ia, ib) if ia < ib else (ib, ia), -1)
            m12 = split_map.get((ib, ic) if ib < ic else (ic, ib), -1)
            m20 = split_map.get((ic, ia) if ic < ia else (ia, ic), -1)
            cnt = int(m01 >= 0) + int(m12 >= 0) + int(m20 >= 0)
            if cnt == 0:
                new_tris.append((ia, ib, ic))
            elif cnt == 3:
                new_tris.append((ia, m01, m20))
                new_tris.append((m01, ib, m12))
                new_tris.append((m20, m12, ic))
                new_tris.append((m01, m12, m20))
            elif cnt == 1:
                if m01 >= 0:
                    new_tris.append((ia, m01, ic))
                    new_tris.append((m01, ib, ic))
                elif m12 >= 0:
                    new_tris.append((ia, ib, m12))
                    new_tris.append((ia, m12, ic))
                else:
                    new_tris.append((ia, ib, m20))
                    new_tris.append((m20, ib, ic))
            else:
                # Rotate so unsplit edge is (v1, v2), split edges are (v0,v1)->mA and (v2,v0)->mB
                if m12 < 0:
                    v0, v1, v2, mA, mB = ia, ib, ic, m01, m20
                elif m20 < 0:
                    v0, v1, v2, mA, mB = ib, ic, ia, m12, m01
                else:
                    v0, v1, v2, mA, mB = ic, ia, ib, m20, m12
                new_tris.append((v0, mA, mB))
                # Split quad (mA, v1, v2, mB) along shorter diagonal
                if np.linalg.norm(Vc[mA] - Vc[v2]) <= np.linalg.norm(Vc[mB] - Vc[v1]):
                    new_tris.append((mA, v1, v2))
                    new_tris.append((mA, v2, mB))
                else:
                    new_tris.append((mA, v1, mB))
                    new_tris.append((mB, v1, v2))
        Fc = np.asarray(new_tris, dtype=np.int32)
        if len(Fc) >= int(target_faces * 0.98):
            break
    return Vc, Fc


def run_l26(fymesher_bin: str, mesh_path: Path, budgets: list[int], out_dir: Path) -> dict[str, Any]:
    """L26: 'LOD up' — build coarsest LOD first (1% budget), then refine upward by error-driven edge splitting + project."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    V_orig, F_orig = load_welded_mesh(mesh_path)
    diag = max(mesh_bbox_diag(V_orig), 1e-12)
    scene = build_o3d_scene(V_orig, F_orig)

    # Budgets sorted ascending (coarsest -> finest)
    sorted_b = sorted(budgets)
    coarse_b = sorted_b[0]
    coarse_glb = out_dir / f"coarse_{coarse_b}.glb"
    r0 = run_fymesher(fymesher_bin, ["decimate", str(mesh_path), "-o", str(coarse_glb), "--target-faces", str(coarse_b)])
    if r0["rc"] != 0 or not coarse_glb.is_file():
        return {"arm": "l26_lod_up", "rc": r0["rc"], "outputs": {}, "wall_s": time.monotonic() - t0, "error": r0["stderr"][-200:]}

    Vc, Fc = load_welded_mesh(coarse_glb)
    outputs: dict[int, str] = {coarse_b: str(coarse_glb)}
    for b in sorted_b[1:]:
        Vc, Fc = _refine_step_longest_edge(Vc, Fc, scene, b, diag)
        p = write_obj(out_dir / f"lod_up_{b}.obj", Vc, Fc)
        # If slight overshoot > 1.05x, trim gently with QEM
        if len(Fc) > int(b * 1.05):
            pt = out_dir / f"lod_up_{b}_trim.glb"
            rt = run_fymesher(fymesher_bin, ["decimate", str(p), "-o", str(pt), "--target-faces", str(b)])
            if rt["rc"] == 0 and pt.is_file():
                outputs[b] = str(pt)
                Vc, Fc = load_welded_mesh(pt)
                continue
        outputs[b] = str(p)
    return {
        "arm": "l26_lod_up",
        "rc": 0,
        "outputs": {str(k): v for k, v in outputs.items()},
        "wall_s": time.monotonic() - t0,
        "error": "",
    }


def run_l27(fymesher_bin: str, mesh_path: Path, budgets: list[int], out_dir: Path, *, strict_half_edge: bool = True) -> dict[str, Any]:
    """L27: Nested LOD chain (LOD0 -> LOD1 -> LOD2 sequentially).

    Tests BOTH chained QEM (recipes/longshot/l27_nested_qem_step.json) and strict vertex-subset half-edge collapse QEM
    (where V(LOD2) subset V(LOD1) subset V(LOD0) subset V(orig) for zero-drift geomorphing).
    """
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    desc_b = sorted(budgets, reverse=True)  # finest -> coarsest
    outputs: dict[int, str] = {}

    if not strict_half_edge:
        recipe = REPO_ROOT / "recipes" / "longshot" / "l27_nested_qem_step.json"
        cur_in = mesh_path
        for b in desc_b:
            rdir = out_dir / f"chain_{b}"
            r = run_fymesher(fymesher_bin, ["run", str(recipe), str(cur_in), "-o", str(rdir), "--set", f"budget.tris={int(b)}"])
            out_m = rdir / "out.glb"
            if r["rc"] != 0 or not out_m.is_file():
                return {"arm": "l27_nested_chain", "rc": r["rc"], "outputs": {}, "wall_s": time.monotonic() - t0, "error": r["stderr"][-200:]}
            outputs[b] = str(out_m)
            cur_in = out_m
        return {"arm": "l27_nested_chain", "rc": 0, "outputs": {str(k): v for k, v in outputs.items()}, "wall_s": time.monotonic() - t0, "error": ""}

    # Strict half-edge collapse nested chain (every collapsed vertex lands on an existing parent vertex!)
    V, F = load_welded_mesh(mesh_path)
    cur_V, cur_F = V, F
    cos_35 = math.cos(math.radians(35.0))
    for b in desc_b:
        cur_V, cur_F = _qem_numba_core(cur_V, cur_F, int(b), 0.0, 0.0, cos_35, 100.0, True)
        p = write_obj(out_dir / f"nested_he_{b}.obj", cur_V, cur_F)
        outputs[b] = str(p)
    return {
        "arm": "l27_nested_halfedge",
        "rc": 0,
        "outputs": {str(k): v for k, v in outputs.items()},
        "wall_s": time.monotonic() - t0,
        "error": "",
    }


def _connected_face_components(F: np.ndarray) -> list[np.ndarray]:
    nf = len(F)
    edge_f: dict[tuple[int, int], list[int]] = {}
    for fi, (a, b, c) in enumerate(F):
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            k = (u, v) if u < v else (v, u)
            edge_f.setdefault(k, []).append(fi)
    adj: list[list[int]] = [[] for _ in range(nf)]
    for fl in edge_f.values():
        for i in range(len(fl)):
            for j in range(i + 1, len(fl)):
                adj[fl[i]].append(fl[j])
                adj[fl[j]].append(fl[i])
    vis = np.zeros(nf, dtype=bool)
    comps = []
    for i in range(nf):
        if vis[i]:
            continue
        stack = [i]
        vis[i] = True
        comp = []
        while stack:
            u = stack.pop()
            comp.append(u)
            for nb in adj[u]:
                if not vis[nb]:
                    vis[nb] = True
                    stack.append(nb)
        comps.append(np.asarray(comp, dtype=np.int32))
    return comps


def _make_cylinder_mesh(center: np.ndarray, axis: np.ndarray, radius: float, z_min: float, z_max: float, sides: int, capped: bool) -> tuple[np.ndarray, np.ndarray]:
    """Build a clean N-sided right circular cylinder aligned with `axis`."""
    axis = axis / np.linalg.norm(axis)
    ref = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(ref, axis)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    angles = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    ca, sa = np.cos(angles), np.sin(angles)
    ring = radius * (ca[:, None] * u[None, :] + sa[:, None] * v[None, :])
    bot = center[None, :] + z_min * axis[None, :] + ring
    top = center[None, :] + z_max * axis[None, :] + ring
    verts = [bot, top]
    tris = []
    for i in range(sides):
        j = (i + 1) % sides
        tris.append((i, j, sides + j))
        tris.append((i, sides + j, sides + i))
    if capped:
        cb = 2 * sides
        ct = 2 * sides + 1
        verts.append((center + z_min * axis)[None, :])
        verts.append((center + z_max * axis)[None, :])
        for i in range(sides):
            j = (i + 1) % sides
            tris.append((cb, j, i))
            tris.append((ct, sides + i, sides + j))
    return np.vstack(verts), np.asarray(tris, dtype=np.int32)


def run_l28(fymesher_bin: str, mesh_path: Path, budget: int, out_dir: Path) -> dict[str, Any]:
    """L28: Detect cylindrical components/patches (PCA + radial fit) -> rebuild clean N-sided cylinders + QEM rest."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    V, F = load_welded_mesh(mesh_path)
    diag = max(mesh_bbox_diag(V), 1e-12)
    fn, fa = face_normals_and_areas(V, F)
    comps = _connected_face_components(F)

    cyl_meshes: list[tuple[np.ndarray, np.ndarray]] = []
    keep_face_mask = np.ones(len(F), dtype=bool)
    cyl_faces_used = 0
    detected_cyls = 0

    for comp in comps:
        if len(comp) < 24:
            continue
        fc = F[comp]
        uverts = np.unique(fc.ravel())
        pts = V[uverts]
        cent = np.mean(pts, axis=0)
        rel = pts - cent
        # Try PCA principal axes as candidate cylinder axis
        _, _, vh = np.linalg.svd(rel, full_matrices=False)
        best_fit = None
        for ax in vh:
            ax = ax / max(np.linalg.norm(ax), 1e-12)
            # Identify side faces (normal nearly perpendicular to axis: |n.ax| < 0.25)
            ndot = np.abs(fn[comp] @ ax)
            side = ndot < 0.25
            side_area = float(np.sum(fa[comp[side]]))
            tot_area = float(np.sum(fa[comp]))
            if tot_area <= 1e-18 or side_area / tot_area < 0.45:
                continue
            side_v = np.unique(fc[side].ravel())
            spts = V[side_v] - cent
            proj_z = spts @ ax
            rad_vec = spts - proj_z[:, None] * ax[None, :]
            rads = np.linalg.norm(rad_vec, axis=1)
            r_med = float(np.median(rads))
            if r_med <= 1e-6 * diag:
                continue
            # Radial coefficient of variation (cylinder has near-constant radius!)
            r_err = float(np.percentile(np.abs(rads - r_med), 90)) / r_med
            z_all = rel @ ax
            height = float(z_all.max() - z_all.min())
            if r_err < 0.06 and height > 0.2 * r_med:
                score = r_err
                if best_fit is None or score < best_fit[0]:
                    capped = (tot_area - side_area) / tot_area > 0.12
                    best_fit = (score, ax, r_med, float(z_all.min()), float(z_all.max()), capped)
        if best_fit is not None:
            _, ax, r_med, z_min, z_max, capped = best_fit
            # Side count follows diameter / budget (report R42: scale sides with diameter share)
            diam_rel = (2.0 * r_med) / diag
            sides = int(np.clip(round(8 + 24 * diam_rel * math.sqrt(budget / 1000.0)), 8, 32))
            cv, cf = _make_cylinder_mesh(cent, ax, r_med, z_min, z_max, sides, capped)
            if cyl_faces_used + len(cf) < budget:
                cyl_meshes.append((cv, cf))
                cyl_faces_used += len(cf)
                keep_face_mask[comp] = False
                detected_cyls += 1

    if detected_cyls == 0:
        # No pure cylindrical components detected -> fall back to plain QEM and flag 0 cylinders found
        cand = out_dir / "candidate.glb"
        rq = run_fymesher(fymesher_bin, ["decimate", str(mesh_path), "-o", str(cand), "--target-faces", str(int(budget))], time_file=out_dir / "qem.time")
        return {
            "arm": "l28_rebuild_cylinders",
            "rc": rq["rc"],
            "candidate": str(cand) if rq["rc"] == 0 and cand.is_file() else None,
            "wall_s": time.monotonic() - t0,
            "peak_kb": rq["peak_kb"],
            "detected_cylinders": 0,
            "error": rq["stderr"].strip()[-300:] if rq["rc"] != 0 else "",
        }

    parts = list(cyl_meshes)
    rem_faces = F[keep_face_mask]
    rem_budget = max(4, budget - cyl_faces_used)
    peak_kb = None
    if len(rem_faces) > 0:
        u, inv = np.unique(rem_faces.ravel(), return_inverse=True)
        rem_obj = write_obj(out_dir / "rem_in.obj", V[u], inv.reshape(-1, 3))
        rem_out = out_dir / "rem_dec.glb"
        rq = run_fymesher(fymesher_bin, ["decimate", str(rem_obj), "-o", str(rem_out), "--target-faces", str(rem_budget)], time_file=out_dir / "qem.time")
        peak_kb = rq["peak_kb"]
        if rq["rc"] == 0 and rem_out.is_file():
            parts.append(load_welded_mesh(rem_out))
        else:
            parts.append((V[u], inv.reshape(-1, 3).astype(np.int32)))

    vs, fs = [], []
    off = 0
    for pv, pf in parts:
        vs.append(pv)
        fs.append(pf + off)
        off += len(pv)
    Vo, Fo = weld_exact_ordered(np.vstack(vs), np.vstack(fs))
    cand = write_obj(out_dir / "candidate.obj", Vo, Fo)
    return {
        "arm": "l28_rebuild_cylinders",
        "rc": 0,
        "candidate": str(cand),
        "wall_s": time.monotonic() - t0,
        "peak_kb": peak_kb,
        "detected_cylinders": detected_cyls,
        "cyl_tris": cyl_faces_used,
        "tris": int(len(Fo)),
        "error": "",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", choices=["l20", "l21", "l22", "l24", "l25", "l26", "l27", "l28"], required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--budget", type=int, default=1000)
    ap.add_argument("--budgets", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fymesher", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    inp = Path(args.input)
    bs = [int(x) for x in args.budgets.split(",") if x.strip()] or [args.budget]
    if args.recipe == "l20":
        r = run_l20(args.fymesher, inp, args.budget, out)
    elif args.recipe == "l21":
        r = run_l21(args.fymesher, inp, args.budget, out)
    elif args.recipe == "l22":
        r = run_l22(args.fymesher, inp, args.budget, out)
    elif args.recipe == "l24":
        r = run_l24(args.fymesher, inp, args.budget, out)
    elif args.recipe == "l25":
        r = run_l25(args.fymesher, inp, args.budget, out)
    elif args.recipe == "l26":
        r = run_l26(args.fymesher, inp, bs, out)
    elif args.recipe == "l27":
        r = run_l27(args.fymesher, inp, bs, out)
    else:
        r = run_l28(args.fymesher, inp, args.budget, out)
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
