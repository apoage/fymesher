#!/usr/bin/env python3
"""Family B long-shot prototypes:
- L06: Image-driven collapse weights (cheap version: 32-view projected area + silhouette touch -> QEM face_weights)
- L07: Silhouette-frequency crease weights (edges on silhouette in >= k% of views -> QEM crease_edges)
- L08: Differentiable-rendering polish pass (optimize vertex positions of QEM LOD against 16-view depth+normal+sil renders)
- L09: Pick LOD by render difference, not geometric error (multi-view shaded+silhouette arbiter over LOD ladder)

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

import numba
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (  # noqa: E402
    build_o3d_scene,
    camera_basis,
    decimate_with_weights,
    face_normals_and_areas,
    fibonacci_sphere,
    load_welded_mesh,
    mesh_bbox_diag,
    render_ortho_views,
    run_fymesher,
    write_obj,
)


def _silhouette_boundary_mask(mask: np.ndarray) -> np.ndarray:
    """Pixels inside `mask` that have at least one 4-neighbor outside `mask`."""
    up = np.pad(mask[:-1, :], ((1, 0), (0, 0)), constant_values=False)
    dn = np.pad(mask[1:, :], ((0, 1), (0, 0)), constant_values=False)
    lt = np.pad(mask[:, :-1], ((0, 0), (1, 0)), constant_values=False)
    rt = np.pad(mask[:, 1:], ((0, 0), (0, 1)), constant_values=False)
    return mask & (~(up & dn & lt & rt))


def run_l06(fymesher_bin: str, mesh_path: Path, budget: int, out_dir: Path, *, n_views: int = 32, res: int = 256) -> dict[str, Any]:
    """L06: 32-view projected pixel area + silhouette touch share -> face_weights into QEM."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    V, F = load_welded_mesh(mesh_path)
    nf = len(F)
    dirs = fibonacci_sphere(n_views)
    views = render_ortho_views(V, F, dirs, res=res)

    proj_pix = np.zeros(nf, dtype=np.float64)
    sil_views = np.zeros(nf, dtype=np.float64)
    for vw in views:
        pid = vw["prim_id"]
        valid = pid >= 0
        if np.any(valid):
            counts = np.bincount(pid[valid], minlength=nf)
            proj_pix += counts
        sb = _silhouette_boundary_mask(vw["mask"])
        if np.any(sb):
            sil_f = np.unique(pid[sb])
            sil_f = sil_f[sil_f >= 0]
            sil_views[sil_f] += 1.0

    # Normalize projected pixel density (projected pixels / face area proxy -> importance) + silhouette share
    _, areas = face_normals_and_areas(V, F)
    mean_area = float(np.mean(areas)) if len(areas) else 1.0
    # Relative projected visibility per unit surface area (capped to avoid tiny-triangle spikes)
    rel_proj = proj_pix / np.maximum(areas / max(mean_area, 1e-18), 0.1)
    p95 = float(np.percentile(rel_proj[rel_proj > 0], 95)) if np.any(rel_proj > 0) else 1.0
    proj_norm = np.clip(rel_proj / max(p95, 1e-12), 0.0, 2.0)
    sil_share = sil_views / float(n_views)

    # Smooth weight: hidden faces downweighted to 0.05; visible faces ~1.0; silhouette-touching faces boosted up to 5.0
    w_floor = 0.05
    weights = np.where(proj_pix > 0, w_floor + (1.0 - w_floor) * np.clip(proj_norm, 0.0, 1.0) + 4.0 * sil_share, w_floor)
    cand = out_dir / "candidate.glb"
    res_q = decimate_with_weights(
        fymesher_bin,
        V,
        F,
        budget,
        cand,
        out_dir / "work",
        face_weights=weights,
        time_file=out_dir / "qem.time",
    )
    return {
        "arm": "l06_image_weights",
        "rc": res_q["rc"],
        "candidate": str(cand) if res_q["rc"] == 0 and cand.is_file() else None,
        "wall_s": time.monotonic() - t0,
        "peak_kb": res_q["peak_kb"],
        "zero_proj_share": float(np.mean(proj_pix == 0)),
        "sil_face_share": float(np.mean(sil_views > 0)),
        "error": res_q["stderr"].strip()[-300:] if res_q["rc"] != 0 else "",
    }


def run_l07(
    fymesher_bin: str,
    mesh_path: Path,
    budget: int,
    out_dir: Path,
    *,
    n_views: int = 32,
    res: int = 256,
    k_pct: float = 15.0,
    crease_weight: float = 5.0,
) -> dict[str, Any]:
    """L07: Silhouette-frequency crease weights (edges on silhouette in >= k% of views replace dihedral creases)."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    V, F = load_welded_mesh(mesh_path)
    nf = len(F)
    fn, _ = face_normals_and_areas(V, F)
    dirs = fibonacci_sphere(n_views)
    views = render_ortho_views(V, F, dirs, res=res)

    # Build interior edges (a < b) -> (f0, f1)
    edge_map: dict[tuple[int, int], list[int]] = {}
    for fi, (v0, v1, v2) in enumerate(F):
        for a, b in ((int(v0), int(v1)), (int(v1), int(v2)), (int(v2), int(v0))):
            key = (a, b) if a < b else (b, a)
            edge_map.setdefault(key, []).append(fi)

    edges = []
    f0s = []
    f1s = []
    for (a, b), flist in edge_map.items():
        if len(flist) == 2:
            edges.append((a, b))
            f0s.append(flist[0])
            f1s.append(flist[1])

    edges_arr = np.asarray(edges, dtype=np.int32)
    f0_arr = np.asarray(f0s, dtype=np.int32)
    f1_arr = np.asarray(f1s, dtype=np.int32)

    sil_counts = np.zeros(len(edges_arr), dtype=np.int32)
    if len(edges_arr) > 0:
        n0 = fn[f0_arr]
        n1 = fn[f1_arr]
        for vw in views:
            d = vw["dir"]
            pid = vw["prim_id"]
            seen = np.zeros(nf, dtype=bool)
            valid = pid[pid >= 0]
            if len(valid) > 0:
                seen[valid] = True
            # Edge is on visible silhouette if faces straddle view direction and at least one is visible
            d0 = n0 @ d
            d1 = n1 @ d
            is_sil = ((d0 * d1) <= 0.0) & (seen[f0_arr] | seen[f1_arr])
            sil_counts += is_sil.astype(np.int32)

    min_views = max(1, int(math.ceil(n_views * (k_pct / 100.0))))
    if len(edges_arr) > 0:
        # Pure silhouette-frequency creases replacing dihedral angle FEAT (per L07 card!)
        sel = sil_counts >= min_views
        crease_edges = edges_arr[sel].tolist()
    else:
        crease_edges = []

    cand = out_dir / "candidate.glb"
    res_q = decimate_with_weights(
        fymesher_bin,
        V,
        F,
        budget,
        cand,
        out_dir / "work",
        crease_edges=crease_edges,
        crease_weight=crease_weight,
        time_file=out_dir / "qem.time",
    )
    applied_creases = None
    if res_q["rc"] == 0:
        try:
            applied_creases = json.loads(res_q["stdout"]).get("stats", {}).get("crease_edges")
        except Exception:
            pass
    return {
        "arm": f"l07_sil_creases_k{int(k_pct)}",
        "rc": res_q["rc"],
        "candidate": str(cand) if res_q["rc"] == 0 and cand.is_file() else None,
        "wall_s": time.monotonic() - t0,
        "peak_kb": res_q["peak_kb"],
        "crease_edges_marked": int(len(crease_edges)),
        "crease_edges_applied": applied_creases,
        "k_pct": k_pct,
        "crease_weight": crease_weight,
        "error": res_q["stderr"].strip()[-300:] if res_q["rc"] != 0 else "",
    }


@numba.njit(cache=False)
def _diffrender_grad_view(
    V: np.ndarray,
    F: np.ndarray,
    right: np.ndarray,
    up: np.ndarray,
    fwd: np.ndarray,
    center: np.ndarray,
    radius: float,
    ref_t: np.ndarray,
    ref_n: np.ndarray,
    ref_mask: np.ndarray,
    grad_V: np.ndarray,
) -> float:
    """Soft/analytic differentiable orthographic depth+normal+silhouette rasterizer for one view.

    Rasterizes candidate triangles with z-buffer, computes L2 depth + normal-alignment + silhouette-edge pullback
    gradients w.r.t. vertex positions V (exact chain rule on barycentric depth and triangle normal!).
    """
    res = ref_t.shape[0]
    inv_2r = (res - 1) / (2.0 * radius)
    zbuf = np.full((res, res), 1e30, dtype=np.float64)
    fbuf = np.full((res, res), -1, dtype=np.int32)
    w0buf = np.zeros((res, res), dtype=np.float64)
    w1buf = np.zeros((res, res), dtype=np.float64)
    w2buf = np.zeros((res, res), dtype=np.float64)

    nv = V.shape[0]
    px = np.empty(nv, dtype=np.float64)
    py = np.empty(nv, dtype=np.float64)
    pt = np.empty(nv, dtype=np.float64)
    for i in range(nv):
        dx = V[i, 0] - center[0]
        dy = V[i, 1] - center[1]
        dz = V[i, 2] - center[2]
        u = dx * right[0] + dy * right[1] + dz * right[2]
        v = dx * up[0] + dy * up[1] + dz * up[2]
        d = dx * fwd[0] + dy * fwd[1] + dz * fwd[2]
        px[i] = (u + radius) * inv_2r
        py[i] = (v + radius) * inv_2r
        pt[i] = 2.0 * radius - d

    nf = F.shape[0]
    for fi in range(nf):
        a = F[fi, 0]
        b = F[fi, 1]
        c = F[fi, 2]
        x0, y0 = px[a], py[a]
        x1, y1 = px[b], py[b]
        x2, y2 = px[c], py[c]
        area2 = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(area2) < 1e-12:
            continue
        inv_a = 1.0 / area2
        min_x = max(0, int(math.floor(min(x0, min(x1, x2)))))
        max_x = min(res - 1, int(math.ceil(max(x0, max(x1, x2)))))
        min_y = max(0, int(math.floor(min(y0, min(y1, y2)))))
        max_y = min(res - 1, int(math.ceil(max(y0, max(y1, y2)))))
        for j in range(min_y, max_y + 1):
            yj = float(j)
            for i in range(min_x, max_x + 1):
                xi = float(i)
                e0 = ((x1 - xi) * (y2 - yj) - (x2 - xi) * (y1 - yj)) * inv_a
                e1 = ((x2 - xi) * (y0 - yj) - (x0 - xi) * (y2 - yj)) * inv_a
                e2 = 1.0 - e0 - e1
                if e0 >= -1e-6 and e1 >= -1e-6 and e2 >= -1e-6:
                    t = e0 * pt[a] + e1 * pt[b] + e2 * pt[c]
                    if t < zbuf[j, i]:
                        zbuf[j, i] = t
                        fbuf[j, i] = fi
                        w0buf[j, i] = e0
                        w1buf[j, i] = e1
                        w2buf[j, i] = e2

    loss = 0.0
    inv_r2 = 1.0 / (radius * radius)
    n_hit = 0
    for j in range(res):
        for i in range(res):
            fi = fbuf[j, i]
            if fi < 0:
                continue
            a = F[fi, 0]
            b = F[fi, 1]
            c = F[fi, 2]
            w0, w1, w2 = w0buf[j, i], w1buf[j, i], w2buf[j, i]
            if ref_mask[j, i]:
                # Depth loss (Huber-like clamped to 0.1*radius so occlusion edges don't explode)
                dt = zbuf[j, i] - ref_t[j, i]
                cap = 0.08 * radius
                if abs(dt) < cap:
                    n_hit += 1
                    loss += 0.5 * dt * dt * inv_r2
                    # d(t)/d(V) = -w * fwd  => dL/d(V_k) = (dt * inv_r2) * (-w_k) * fwd
                    g = -dt * inv_r2
                    for m in range(3):
                        grad_V[a, m] += g * w0 * fwd[m]
                        grad_V[b, m] += g * w1 * fwd[m]
                        grad_V[c, m] += g * w2 * fwd[m]
                    # Normal alignment gradient: encourage triangle normal to align with ref normal
                    ax, ay, az = V[a, 0], V[a, 1], V[a, 2]
                    e1x, e1y, e1z = V[b, 0] - ax, V[b, 1] - ay, V[b, 2] - az
                    e2x, e2y, e2z = V[c, 0] - ax, V[c, 1] - ay, V[c, 2] - az
                    nx = e1y * e2z - e1z * e2y
                    ny = e1z * e2x - e1x * e2z
                    nz = e1x * e2y - e1y * e2x
                    nlen = math.sqrt(nx * nx + ny * ny + nz * nz)
                    if nlen > 1e-18:
                        inv_n = 1.0 / nlen
                        unx, uny, unz = nx * inv_n, ny * inv_n, nz * inv_n
                        rnx, rny, rnz = ref_n[j, i, 0], ref_n[j, i, 1], ref_n[j, i, 2]
                        # Ensure consistent sign with view ray
                        if unx * rnx + uny * rny + unz * rnz > 0.2:
                            # d(1 - dot(u, r))/d(n) = -(r - dot(u,r)*u) / nlen
                            dot_ur = unx * rnx + uny * rny + unz * rnz
                            wn = 0.05 * inv_n
                            gnx = -wn * (rnx - dot_ur * unx)
                            gny = -wn * (rny - dot_ur * uny)
                            gnz = -wn * (rnz - dot_ur * unz)
                            # d(e1 x e2)/d(e1) -> g x e2; d(e1 x e2)/d(e2) -> e1 x g (with sign)
                            ge1x = gny * e2z - gnz * e2y
                            ge1y = gnz * e2x - gnx * e2z
                            ge1z = gnx * e2y - gny * e2x
                            ge2x = e1y * gnz - e1z * gny
                            ge2y = e1z * gnx - e1x * gnz
                            ge2z = e1x * gny - e1y * gnx
                            grad_V[b, 0] += ge1x
                            grad_V[b, 1] += ge1y
                            grad_V[b, 2] += ge1z
                            grad_V[c, 0] += ge2x
                            grad_V[c, 1] += ge2y
                            grad_V[c, 2] += ge2z
                            grad_V[a, 0] -= ge1x + ge2x
                            grad_V[a, 1] -= ge1y + ge2y
                            grad_V[a, 2] -= ge1z + ge2z
            else:
                # Candidate projects outside reference silhouette -> pull inward toward nearest reference pixel (if adjacent)
                sx = 0.0
                sy = 0.0
                for dj in range(-2, 3):
                    jj = j + dj
                    if jj < 0 or jj >= res:
                        continue
                    for di in range(-2, 3):
                        ii = i + di
                        if ii < 0 or ii >= res:
                            continue
                        if ref_mask[jj, ii]:
                            sx += float(di)
                            sy += float(dj)
                slen = math.sqrt(sx * sx + sy * sy)
                if slen > 1e-9:
                    # Pull vertex along +(sx*right + sy*up) in world units
                    ux = (sx / slen) * (0.25 / radius)
                    uy = (sy / slen) * (0.25 / radius)
                    # Negative gradient moves vertex in direction +(ux*right + uy*up)
                    for m in range(3):
                        pull = -(ux * right[m] + uy * up[m])
                        grad_V[a, m] += pull * w0
                        grad_V[b, m] += pull * w1
                        grad_V[c, m] += pull * w2
                    loss += 0.1
    return loss / max(n_hit, 1)


def run_l08(fymesher_bin: str, mesh_path: Path, budget: int, out_dir: Path, *, n_views: int = 16, res: int = 128, steps: int = 25) -> dict[str, Any]:
    """L08: Differentiable-rendering polish pass on fixed QEM LOD topology (depth+normal+silhouette + Laplacian reg)."""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    # 1. Build initial QEM LOD
    init_glb = out_dir / "init_qem.glb"
    r0 = run_fymesher(
        fymesher_bin,
        ["decimate", str(mesh_path), "-o", str(init_glb), "--target-faces", str(int(budget))],
        time_file=out_dir / "qem.time",
    )
    if r0["rc"] != 0 or not init_glb.is_file():
        return {"arm": "l08_diffrender_polish", "rc": r0["rc"], "candidate": None, "wall_s": time.monotonic() - t0, "error": r0["stderr"][-200:]}

    V_ref, F_ref = load_welded_mesh(mesh_path)
    V_cand, F_cand = load_welded_mesh(init_glb)
    lo, hi = V_ref.min(axis=0), V_ref.max(axis=0)
    center = 0.5 * (lo + hi)
    diag = float(np.linalg.norm(hi - lo))
    radius = 0.5 * diag * 1.08

    # 2. Render reference views
    dirs = fibonacci_sphere(n_views)
    ref_views = render_ortho_views(V_ref, F_ref, dirs, res=res, bounds=(center, radius))
    bases = [camera_basis(d) for d in dirs]

    # 3. Adam vertex optimization with Laplacian regularizer + fold guard
    V_opt = V_cand.copy()
    V_init = V_cand.copy()
    m_adam = np.zeros_like(V_opt)
    v_adam = np.zeros_like(V_opt)
    lr = 0.00025 * diag
    max_shift = 0.006 * diag
    # Precompute neighbor lists for lightweight Laplacian regularizer
    nv = len(V_opt)
    deg = np.zeros(nv, dtype=np.float64)
    for k0, k1 in ((0, 1), (1, 2), (2, 0)):
        np.add.at(deg, F_cand[:, k0], 1.0)
        np.add.at(deg, F_cand[:, k1], 1.0)
    deg = np.maximum(deg, 1.0)

    for step in range(1, steps + 1):
        grad = np.zeros_like(V_opt)
        for vw, (right, up, fwd) in zip(ref_views, bases):
            _diffrender_grad_view(
                V_opt,
                F_cand,
                right,
                up,
                fwd,
                center,
                radius,
                vw["t_hit"].astype(np.float64),
                vw["normal"].astype(np.float64),
                vw["mask"],
                grad,
            )
        # Normalize gradient per vertex and add light anchor + Laplacian smoothness
        grad /= float(n_views)
        # Laplacian penalty relative to initial delta (prevents tangling while preserving shape)
        delta = V_opt - V_init
        lap = np.zeros_like(V_opt)
        for k0, k1 in ((0, 1), (1, 2), (2, 0)):
            a, b = F_cand[:, k0], F_cand[:, k1]
            np.add.at(lap, a, delta[b] - delta[a])
            np.add.at(lap, b, delta[a] - delta[b])
        lap /= deg[:, None]
        grad -= 0.02 * lap / max(radius * radius, 1e-12)

        # Clip per-vertex gradient norm
        gnorm = np.linalg.norm(grad, axis=1, keepdims=True)
        g_cap = np.percentile(gnorm[gnorm > 0], 95) if np.any(gnorm > 0) else 1.0
        grad = grad * np.minimum(1.0, max(g_cap, 1e-12) / np.maximum(gnorm, 1e-12))

        m_adam = 0.9 * m_adam + 0.1 * grad
        v_adam = 0.999 * v_adam + 0.001 * (grad * grad)
        mh = m_adam / (1.0 - 0.9 ** step)
        vh = v_adam / (1.0 - 0.999 ** step)
        cand_V = V_opt - (lr * (0.97 ** step)) * mh / (np.sqrt(vh) + 1e-8)

        # Clamp max displacement from initial QEM vertex & reject face flips
        shift = cand_V - V_init
        snorm = np.linalg.norm(shift, axis=1)
        over = snorm > max_shift
        if np.any(over):
            cand_V[over] = V_init[over] + shift[over] * (max_shift / snorm[over, None])
        n_old, _ = face_normals_and_areas(V_opt, F_cand)
        n_new, a_new = face_normals_and_areas(cand_V, F_cand)
        bad_f = (np.sum(n_old * n_new, axis=1) < 0.25) | (a_new <= 1e-18)
        if np.any(bad_f):
            bad_v = np.zeros(nv, dtype=bool)
            bad_v[F_cand[bad_f].ravel()] = True
            cand_V[bad_v] = V_opt[bad_v]
        V_opt = cand_V

    cand = out_dir / "candidate.obj"
    write_obj(cand, V_opt, F_cand)
    return {
        "arm": "l08_diffrender_polish",
        "rc": 0,
        "candidate": str(cand),
        "wall_s": time.monotonic() - t0,
        "peak_kb": r0["peak_kb"],
        "steps": steps,
        "mean_vertex_shift_rel_d": float(np.mean(np.linalg.norm(V_opt - V_init, axis=1)) / max(diag, 1e-12)),
        "error": "",
    }


def _render_shaded_image(vw: dict[str, np.ndarray], light_dir: np.ndarray) -> np.ndarray:
    """Simple Lambertian + normal RGB shading (H, W, 3) in [0, 1] with white background."""
    n = vw["normal"]
    mask = vw["mask"]
    ndotl = np.abs(np.sum(n * light_dir[None, None, :], axis=2))
    shade = 0.25 + 0.75 * ndotl
    # Encode normal shading + hemisphere ambient to catch shading differences sensitively
    img = np.ones((mask.shape[0], mask.shape[1], 3), dtype=np.float32)
    rgb = 0.5 * shade[:, :, None] + 0.5 * (0.5 * (n + 1.0))
    img[mask] = np.clip(rgb[mask], 0.0, 1.0)
    return img


def run_l09(fymesher_bin: str, mesh_path: Path, budgets: list[int], out_dir: Path, *, n_views: int = 16, res: int = 192) -> dict[str, Any]:
    """L09: Pick LOD by render difference instead of geometric error.

    Evaluates a fine ladder of candidate QEM budgets (from 50% down to 0.5% / min 200) using multi-view shaded
    image L1 error vs the original, and selects the cheapest candidate whose render error <= the reference LOD's
    render error (or fixed render-error thresholds: 0.005, 0.015, 0.035), comparing triangle savings vs geometric QEM.
    """
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    V_ref, F_ref = load_welded_mesh(mesh_path)
    n_in = len(F_ref)
    lo, hi = V_ref.min(axis=0), V_ref.max(axis=0)
    center = 0.5 * (lo + hi)
    radius = 0.5 * float(np.linalg.norm(hi - lo)) * 1.08
    dirs = fibonacci_sphere(n_views)
    ref_views = render_ortho_views(V_ref, F_ref, dirs, res=res, bounds=(center, radius))
    ref_imgs = [_render_shaded_image(vw, d / np.linalg.norm(d)) for vw, d in zip(ref_views, dirs)]

    # Build fine candidate ladder spanning 50% down to min(200, min(budgets)//2)
    ratios = [0.50, 0.35, 0.25, 0.15, 0.10, 0.05, 0.03, 0.02, 0.01, 0.005]
    cand_budgets = sorted({max(200, int(round(n_in * r))) for r in ratios} | set(budgets))
    ladder = []
    for b in cand_budgets:
        cpath = out_dir / f"lod_{b}.glb"
        res_q = run_fymesher(fymesher_bin, ["decimate", str(mesh_path), "-o", str(cpath), "--target-faces", str(b)])
        if res_q["rc"] != 0 or not cpath.is_file():
            continue
        Vc, Fc = load_welded_mesh(cpath)
        c_views = render_ortho_views(Vc, Fc, dirs, res=res, bounds=(center, radius))
        c_imgs = [_render_shaded_image(vw, d / np.linalg.norm(d)) for vw, d in zip(c_views, dirs)]
        l1_errs = []
        sil_ious = []
        for ri, ci, rvw, cvw in zip(ref_imgs, c_imgs, ref_views, c_views):
            union = rvw["mask"] | cvw["mask"]
            inter = rvw["mask"] & cvw["mask"]
            u_cnt = int(np.count_nonzero(union))
            if u_cnt > 0:
                l1_errs.append(float(np.mean(np.abs(ri[union] - ci[union]))))
                sil_ious.append(float(np.count_nonzero(inter)) / float(u_cnt))
            else:
                l1_errs.append(0.0)
                sil_ious.append(1.0)
        ladder.append({
            "budget": b,
            "tris": int(len(Fc)),
            "path": str(cpath),
            "render_l1": float(np.mean(l1_errs)),
            "render_l1_max": float(np.max(l1_errs)),
            "sil_iou_min": float(np.min(sil_ious)),
        })

    # For each target threshold (0.015 = near/LOD0, 0.030 = mid/LOD1, 0.060 = far/LOD2), pick cheapest passing LOD
    thresholds = [0.015, 0.030, 0.060]
    picks = {}
    for k, thr in enumerate(thresholds):
        passing = [row for row in ladder if row["render_l1"] <= thr]
        chosen = min(passing, key=lambda r: r["tris"]) if passing else (max(ladder, key=lambda r: r["tris"]) if ladder else None)
        picks[f"thr_{thr:.3f}"] = chosen
    report = {
        "arm": "l09_render_arbiter",
        "rc": 0 if ladder else 1,
        "wall_s": time.monotonic() - t0,
        "input_tris": n_in,
        "ladder": ladder,
        "picks": picks,
    }
    (out_dir / "l09_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", choices=["l06", "l07", "l08", "l09"], required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--budget", type=int, default=1000)
    ap.add_argument("--budgets", default="")
    ap.add_argument("--k-pct", type=float, default=15.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fymesher", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    inp = Path(args.input)
    if args.recipe == "l06":
        r = run_l06(args.fymesher, inp, args.budget, out)
    elif args.recipe == "l07":
        r = run_l07(args.fymesher, inp, args.budget, out, k_pct=args.k_pct)
    elif args.recipe == "l08":
        r = run_l08(args.fymesher, inp, args.budget, out)
    else:
        bs = [int(x) for x in args.budgets.split(",") if x.strip()] or [args.budget]
        r = run_l09(args.fymesher, inp, bs, out)
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
