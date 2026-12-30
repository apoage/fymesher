#!/usr/bin/env python3
"""Family A long-shot prototypes: L01 (Alpha-wrap + project + QEM), L02 (Alpha wrap ladder),
L03 (Visual-hull carving), L04 (Offset iso-surface + flow-back).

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
import pymeshlab
from skimage.measure import marching_cubes

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (  # noqa: E402
    build_o3d_scene,
    camera_basis,
    compute_visibility_scores,
    face_normals_and_areas,
    load_welded_mesh,
    mesh_bbox_diag,
    project_points,
    render_ortho_views,
    run_fymesher,
    weld_exact_ordered,
    write_obj,
)


def _visible_scene(V: np.ndarray, F: np.ndarray, fymesher_bin: str, mesh_path: Path, tmp_dir: Path) -> o3d.t.geometry.RaycastingScene:
    try:
        vis = compute_visibility_scores(fymesher_bin, mesh_path, tmp_dir / "vis", dirs=32)
        if len(vis) == len(F):
            keep = vis > 0.01
            if np.count_nonzero(keep) >= max(4, int(0.05 * len(F))):
                return build_o3d_scene(V, F[keep])
    except Exception:
        pass
    return build_o3d_scene(V, F)


def _alpha_wrap_pymeshlab(V: np.ndarray, F: np.ndarray, alpha_pct: float, offset_pct: float) -> tuple[np.ndarray, np.ndarray]:
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(np.ascontiguousarray(V, dtype=np.float64), np.ascontiguousarray(F, dtype=np.int32)))
    ms.generate_alpha_wrap(
        alpha=pymeshlab.PercentageValue(float(alpha_pct)),
        offset=pymeshlab.PercentageValue(float(offset_pct)),
    )
    m = ms.current_mesh()
    return np.asarray(m.vertex_matrix(), dtype=np.float64), np.asarray(m.face_matrix(), dtype=np.int32)


def _guarded_flow_step(
    V: np.ndarray,
    F: np.ndarray,
    target_pts: np.ndarray,
    step: float = 0.7,
    cos_min: float = 0.2,
) -> np.ndarray:
    """Move vertices toward `target_pts` while rejecting moves that flip incident face normals."""
    V_out = V.copy()
    n_old, _ = face_normals_and_areas(V, F)
    # Build vertex -> incident faces map
    vf: list[list[int]] = [[] for _ in range(len(V))]
    for fi, (a, b, c) in enumerate(F):
        vf[a].append(fi)
        vf[b].append(fi)
        vf[c].append(fi)
    # Two-phase damped update: try global move, roll back flipped vertices
    cand = V + step * (target_pts - V)
    n_new, a_new = face_normals_and_areas(cand, F)
    dots = np.sum(n_old * n_new, axis=1)
    bad_f = (dots < cos_min) | (a_new <= 1e-18)
    bad_v = np.zeros(len(V), dtype=bool)
    if np.any(bad_f):
        bad_v[F[bad_f].ravel()] = True
    V_out[~bad_v] = cand[~bad_v]
    # Try half-step on rolled-back vertices
    if np.any(bad_v):
        cand2 = V_out.copy()
        cand2[bad_v] = V[bad_v] + (0.25 * step) * (target_pts[bad_v] - V[bad_v])
        n2, a2 = face_normals_and_areas(cand2, F)
        dots2 = np.sum(n_old * n2, axis=1)
        bad_f2 = (dots2 < cos_min) | (a2 <= 1e-18)
        bad_v2 = np.zeros(len(V), dtype=bool)
        if np.any(bad_f2):
            bad_v2[F[bad_f2].ravel()] = True
        accept2 = bad_v & (~bad_v2)
        V_out[accept2] = cand2[accept2]
    return V_out


def _tangential_smooth(V: np.ndarray, F: np.ndarray, lam: float = 0.15) -> np.ndarray:
    nv = len(V)
    acc = np.zeros_like(V)
    deg = np.zeros(nv, dtype=np.float64)
    for k0, k1 in ((0, 1), (1, 2), (2, 0)):
        a, b = F[:, k0], F[:, k1]
        np.add.at(acc, a, V[b])
        np.add.at(acc, b, V[a])
        np.add.at(deg, a, 1.0)
        np.add.at(deg, b, 1.0)
    deg = np.maximum(deg, 1.0)
    avg = acc / deg[:, None]
    # Approximate vertex normals
    fn, fa = face_normals_and_areas(V, F)
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn * fa[:, None])
    vlen = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = vn / np.where(vlen > 1e-30, vlen, 1.0)
    disp = avg - V
    # Remove normal component
    disp_t = disp - np.sum(disp * vn, axis=1, keepdims=True) * vn
    return V + lam * disp_t


def run_l01(fymesher_bin: str, mesh_path: Path, budget: int, out_dir: Path, *, alpha_div: float = 20.0) -> dict[str, Any]:
    """L01: Alpha-wrap (CGAL via PyMeshLab, alpha=diag/20, offset=diag/600) -> PROJECT -> QEM."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    V, F = load_welded_mesh(mesh_path)
    diag = mesh_bbox_diag(V)
    # Use diag/40 when budget is high (>5000) so the wrap has enough detail before QEM; otherwise CGAL default diag/20.
    alpha_pct = 100.0 / alpha_div
    offset_pct = 100.0 / 600.0
    Vw, Fw = _alpha_wrap_pymeshlab(V, F, alpha_pct=alpha_pct, offset_pct=offset_pct)
    if len(Fw) == 0:
        return {"arm": "l01_alpha_wrap", "rc": 1, "candidate": None, "wall_s": time.monotonic() - t0, "error": "empty alpha wrap"}
    vis_scene = _visible_scene(V, F, fymesher_bin, mesh_path, out_dir)
    offset_abs = diag * (offset_pct / 100.0)
    cp = project_points(Vw, vis_scene, max_move=3.0 * offset_abs)
    Vp = _guarded_flow_step(Vw, Fw, cp, step=0.9, cos_min=0.1)
    wrap_obj = write_obj(out_dir / "wrap_projected.obj", Vp, Fw)
    cand = out_dir / "candidate.glb"
    res = run_fymesher(
        fymesher_bin,
        ["decimate", str(wrap_obj), "-o", str(cand), "--target-faces", str(int(budget))],
        time_file=out_dir / "qem.time",
    )
    return {
        "arm": "l01_alpha_wrap",
        "rc": res["rc"],
        "candidate": str(cand) if res["rc"] == 0 and cand.is_file() else None,
        "wall_s": time.monotonic() - t0,
        "peak_kb": res["peak_kb"],
        "wrap_faces": int(len(Fw)),
        "alpha_pct": alpha_pct,
        "offset_pct": offset_pct,
        "error": res["stderr"].strip()[-300:] if res["rc"] != 0 else "",
    }


def run_l02(fymesher_bin: str, mesh_path: Path, budget: int, lod_idx: int, out_dir: Path) -> dict[str, Any]:
    """L02: Alpha as the LOD knob (wrap ladder: alpha = diag / {40, 20, 10}, offset = alpha / 30) -> PROJECT -> QEM trim."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    alpha_divs = [40.0, 20.0, 10.0]
    alpha_div = alpha_divs[min(lod_idx, len(alpha_divs) - 1)]
    alpha_pct = 100.0 / alpha_div
    offset_pct = alpha_pct / 30.0
    V, F = load_welded_mesh(mesh_path)
    diag = mesh_bbox_diag(V)
    Vw, Fw = _alpha_wrap_pymeshlab(V, F, alpha_pct=alpha_pct, offset_pct=offset_pct)
    if len(Fw) == 0:
        return {"arm": "l02_wrap_ladder", "rc": 1, "candidate": None, "wall_s": time.monotonic() - t0, "error": "empty alpha wrap"}
    vis_scene = _visible_scene(V, F, fymesher_bin, mesh_path, out_dir)
    offset_abs = diag * (offset_pct / 100.0)
    cp = project_points(Vw, vis_scene, max_move=3.0 * offset_abs)
    Vp = _guarded_flow_step(Vw, Fw, cp, step=0.9, cos_min=0.1)
    wrap_obj = write_obj(out_dir / "wrap_projected.obj", Vp, Fw)
    cand = out_dir / "candidate.glb"
    res = run_fymesher(
        fymesher_bin,
        ["decimate", str(wrap_obj), "-o", str(cand), "--target-faces", str(int(budget))],
        time_file=out_dir / "qem.time",
    )
    return {
        "arm": "l02_wrap_ladder",
        "rc": res["rc"],
        "candidate": str(cand) if res["rc"] == 0 and cand.is_file() else None,
        "wall_s": time.monotonic() - t0,
        "peak_kb": res["peak_kb"],
        "wrap_faces": int(len(Fw)),
        "alpha_div": alpha_div,
        "error": res["stderr"].strip()[-300:] if res["rc"] != 0 else "",
    }


def run_l03(fymesher_bin: str, mesh_path: Path, budget: int, out_dir: Path, *, grid_n: int = 96, depth_carve: bool = True) -> dict[str, Any]:
    """L03: Multi-view visual-hull + depth carving -> marching cubes -> QEM."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    V, F = load_welded_mesh(mesh_path)
    lo = V.min(axis=0)
    hi = V.max(axis=0)
    center = 0.5 * (lo + hi)
    diag = float(np.linalg.norm(hi - lo))
    if diag <= 0:
        return {"arm": "l03_visual_hull", "rc": 1, "candidate": None, "wall_s": time.monotonic() - t0, "error": "zero bbox"}

    # 26 canonical cube directions: 6 faces + 12 edges + 8 corners
    dirs_list = []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                v = np.array([dx, dy, dz], dtype=np.float64)
                dirs_list.append(v / np.linalg.norm(v))
    dirs = np.stack(dirs_list, axis=0)

    radius = 0.5 * diag * 1.08
    res = 192
    scene = build_o3d_scene(V, F)
    views = render_ortho_views(V, F, dirs, res=res, scene=scene, bounds=(center, radius))

    # Build voxel grid covering padded bounding box
    pad = 0.04 * diag
    g_lo = lo - pad
    g_hi = hi + pad
    extent = g_hi - g_lo
    step = float(np.max(extent)) / (grid_n - 1)
    nx = max(8, int(math.ceil(extent[0] / step)) + 1)
    ny = max(8, int(math.ceil(extent[1] / step)) + 1)
    nz = max(8, int(math.ceil(extent[2] / step)) + 1)
    xs = g_lo[0] + np.arange(nx, dtype=np.float32) * step
    ys = g_lo[1] + np.arange(ny, dtype=np.float32) * step
    zs = g_lo[2] + np.arange(nz, dtype=np.float32) * step
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.ascontiguousarray(np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1), dtype=np.float32)  # (M, 3)

    # Start all voxels occupied; carve out anything outside silhouette or strictly in front of observed front depth.
    alive = np.ones(len(pts), dtype=bool)
    c32 = center.astype(np.float32)
    depth_eps = 1.25 * step
    for vw in views:
        idx = np.flatnonzero(alive)
        if len(idx) == 0:
            break
        p = pts[idx] - c32[None, :]
        right, up, fwd = camera_basis(vw["dir"])
        r32, u32, f32 = right.astype(np.float32), up.astype(np.float32), fwd.astype(np.float32)
        u_coord = p @ r32
        v_coord = p @ u32
        # Ray distance from camera plane (center + 2*radius*fwd) along -fwd is: 2*radius - (p . fwd)
        t_vox = (2.0 * radius) - (p @ f32)
        ix = np.rint((u_coord + radius) / (2.0 * radius) * (res - 1)).astype(np.int32)
        iy = np.rint((v_coord + radius) / (2.0 * radius) * (res - 1)).astype(np.int32)
        in_frame = (ix >= 0) & (ix < res) & (iy >= 0) & (iy < res)
        keep = np.zeros(len(idx), dtype=bool)
        if np.any(in_frame):
            m_hit = vw["mask"][iy[in_frame], ix[in_frame]]
            if depth_carve:
                t_hit = vw["t_hit"][iy[in_frame], ix[in_frame]]
                # Voxel survives this view if silhouette hit AND voxel is not strictly in front of the hit surface
                ok = m_hit & (t_vox[in_frame] >= (t_hit - depth_eps))
            else:
                ok = m_hit
            keep[in_frame] = ok
        alive[idx[~keep]] = False

    vol = alive.reshape((nx, ny, nz)).astype(np.float32)
    # Pad with zeros on all 6 faces so marching_cubes produces a closed watertight surface
    vol_p = np.pad(vol, 1, mode="constant", constant_values=0.0)
    if vol_p.max() < 0.5:
        return {"arm": "l03_visual_hull", "rc": 1, "candidate": None, "wall_s": time.monotonic() - t0, "error": "empty carved hull"}
    verts_mc, faces_mc, _, _ = marching_cubes(vol_p, level=0.5, spacing=(step, step, step))
    verts_mc = verts_mc + (g_lo - step)
    # Marching cubes with level=0.5 on inside=1 produces inward normals; flip winding so outward
    faces_mc = faces_mc[:, [0, 2, 1]]
    Vh, Fh = weld_exact_ordered(verts_mc, faces_mc)
    hull_obj = write_obj(out_dir / "visual_hull_raw.obj", Vh, Fh)
    cand = out_dir / "candidate.glb"
    res_q = run_fymesher(
        fymesher_bin,
        ["decimate", str(hull_obj), "-o", str(cand), "--target-faces", str(int(budget))],
        time_file=out_dir / "qem.time",
    )
    return {
        "arm": "l03_visual_hull",
        "rc": res_q["rc"],
        "candidate": str(cand) if res_q["rc"] == 0 and cand.is_file() else None,
        "wall_s": time.monotonic() - t0,
        "peak_kb": res_q["peak_kb"],
        "raw_hull_faces": int(len(Fh)),
        "error": res_q["stderr"].strip()[-300:] if res_q["rc"] != 0 else "",
    }


def run_l04(fymesher_bin: str, mesh_path: Path, budget: int, out_dir: Path, *, grid_n: int = 96, rounds: int = 4) -> dict[str, Any]:
    """L04: Offset iso-surface (unsigned distance field at small offset) -> iterative {QEM -> flow back to visible input}."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    V, F = load_welded_mesh(mesh_path)
    lo = V.min(axis=0)
    hi = V.max(axis=0)
    diag = float(np.linalg.norm(hi - lo))
    if diag <= 0:
        return {"arm": "l04_offset_flow", "rc": 1, "candidate": None, "wall_s": time.monotonic() - t0, "error": "zero bbox"}

    scene = build_o3d_scene(V, F)
    vis_scene = _visible_scene(V, F, fymesher_bin, mesh_path, out_dir)
    offset = 0.008 * diag
    pad = 2.5 * offset
    g_lo = lo - pad
    g_hi = hi + pad
    extent = g_hi - g_lo
    step = float(np.max(extent)) / (grid_n - 1)
    nx = max(8, int(math.ceil(extent[0] / step)) + 1)
    ny = max(8, int(math.ceil(extent[1] / step)) + 1)
    nz = max(8, int(math.ceil(extent[2] / step)) + 1)
    xs = g_lo[0] + np.arange(nx, dtype=np.float32) * step
    ys = g_lo[1] + np.arange(ny, dtype=np.float32) * step
    zs = g_lo[2] + np.arange(nz, dtype=np.float32) * step
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    q = np.ascontiguousarray(np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1), dtype=np.float32)
    # Chunked unsigned distance query to keep memory tiny
    dists = np.empty(len(q), dtype=np.float32)
    chunk = 250_000
    for s in range(0, len(q), chunk):
        e = min(len(q), s + chunk)
        dists[s:e] = scene.compute_distance(o3d.core.Tensor(q[s:e])).numpy()
    vol = dists.reshape((nx, ny, nz))
    # Inside = dist < offset => iso-level = offset; flip so outer surface has outward normals
    if vol.min() >= offset:
        offset = float(vol.min()) + 0.5 * step
    verts_mc, faces_mc, _, _ = marching_cubes(vol, level=offset, spacing=(step, step, step))
    verts_mc = verts_mc + g_lo
    # Since vol increases outward, marching_cubes gradient points outward -> faces_mc already outward (verify sign)
    Vc, Fc = weld_exact_ordered(verts_mc, faces_mc)
    # Orient outward: check signed volume (must be > 0)
    sv = float(np.sum(np.einsum("ij,ij->i", Vc[Fc[:, 0]], np.cross(Vc[Fc[:, 1]], Vc[Fc[:, 2]]))) / 6.0)
    if sv < 0:
        Fc = Fc[:, [0, 2, 1]]

    # Iterative QEM + flow-back toward visible input
    n0 = len(Fc)
    schedule = [max(budget, int(round(n0 * ((budget / max(n0, 1)) ** ((r + 1) / rounds))))) for r in range(rounds)]
    schedule[-1] = budget
    peak_kb = None
    for r_idx, tgt in enumerate(schedule):
        cur_obj = write_obj(out_dir / f"iter_{r_idx}_in.obj", Vc, Fc)
        next_obj = out_dir / f"iter_{r_idx}_qem.obj"
        res = run_fymesher(
            fymesher_bin,
            ["decimate", str(cur_obj), "-o", str(next_obj), "--target-faces", str(int(tgt))],
            time_file=out_dir / f"iter_{r_idx}.time",
        )
        if res["peak_kb"] is not None:
            peak_kb = max(peak_kb or 0, res["peak_kb"])
        if res["rc"] != 0 or not next_obj.is_file():
            return {"arm": "l04_offset_flow", "rc": res["rc"], "candidate": None, "wall_s": time.monotonic() - t0, "error": res["stderr"][-200:]}
        Vc, Fc = load_welded_mesh(next_obj)
        cp = project_points(Vc, vis_scene, max_move=2.5 * offset)
        Vc = _guarded_flow_step(Vc, Fc, cp, step=0.75, cos_min=0.15)
        if r_idx < rounds - 1:
            Vc = _tangential_smooth(Vc, Fc, lam=0.12)
            cp2 = project_points(Vc, vis_scene, max_move=2.0 * offset)
            Vc = _guarded_flow_step(Vc, Fc, cp2, step=0.6, cos_min=0.15)

    cand = out_dir / "candidate.obj"
    write_obj(cand, Vc, Fc)
    return {
        "arm": "l04_offset_flow",
        "rc": 0,
        "candidate": str(cand),
        "wall_s": time.monotonic() - t0,
        "peak_kb": peak_kb,
        "iso_faces": int(n0),
        "error": "",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", choices=["l01", "l02", "l03", "l04"], required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--budget", type=int, required=True)
    ap.add_argument("--lod-idx", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fymesher", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    inp = Path(args.input)
    if args.recipe == "l01":
        r = run_l01(args.fymesher, inp, args.budget, out)
    elif args.recipe == "l02":
        r = run_l02(args.fymesher, inp, args.budget, args.lod_idx, out)
    elif args.recipe == "l03":
        r = run_l03(args.fymesher, inp, args.budget, out)
    else:
        r = run_l04(args.fymesher, inp, args.budget, out)
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
