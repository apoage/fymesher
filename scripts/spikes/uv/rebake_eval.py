"""PART B.4: Closest-point texture re-baker (with gutter dilation) and 8-view Blender PSNR evaluator."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

from uv_common import run_bounded
from mesh_io import RichMesh, sample_base_color_at_face_bary

WORKER_SCRIPT = Path(__file__).resolve().parent / "blender_uv_worker.py"


def rebake_texture_to_uv(
    mesh: RichMesh,
    uv_corners: np.ndarray,
    out_png: Path,
    res: int = 1024,
    canonical_face_mask: np.ndarray | None = None,
) -> Path:
    """Bake original baseColor texture of `mesh` onto a new UV layout `uv_corners` (M, 3, 2).

    For folded UV layouts, pass `canonical_face_mask` (True on unique/canonical charts, False on
    folded siblings) so canonical faces bake cleanly first without cross-talk (matching the artist
    +1 U baking rule), and any uncovered folded faces fill in only unwritten pixels.
    Applies exact nearest-valid-texel gutter dilation (matching Blender Extend margin).
    """
    M = len(mesh.F)
    img = np.zeros((res, res, 3), dtype=np.float64)
    filled = np.zeros((res, res), dtype=bool)

    # Order faces so canonical faces paint first
    if canonical_face_mask is not None:
        order = np.concatenate([np.nonzero(canonical_face_mask)[0], np.nonzero(~canonical_face_mask)[0]])
    else:
        order = np.arange(M, dtype=np.int64)

    # Pixel coordinates (OpenGL UV: u -> col x, v -> row H-1-y)
    uv_px = np.empty_like(uv_corners, dtype=np.float64)
    uv_px[:, :, 0] = uv_corners[:, :, 0] * (res - 1)
    uv_px[:, :, 1] = (1.0 - uv_corners[:, :, 1]) * (res - 1)

    # Collect all (row, col, face_id, w0, w1, w2) batches to sample texture vectorized in chunks!
    pix_y_list: list[np.ndarray] = []
    pix_x_list: list[np.ndarray] = []
    fid_list: list[np.ndarray] = []
    bary_list: list[np.ndarray] = []

    for fi in order:
        t = uv_px[fi]
        x0 = max(0, int(math.floor(t[:, 0].min())))
        x1 = min(res - 1, int(math.ceil(t[:, 0].max())))
        y0 = max(0, int(math.floor(t[:, 1].min())))
        y1 = min(res - 1, int(math.ceil(t[:, 1].max())))
        if x1 < x0 or y1 < y0:
            continue

        # Skip if every pixel in bbox already painted by canonical face
        sub_filled = filled[y0 : y1 + 1, x0 : x1 + 1]
        if np.all(sub_filled):
            continue

        v0x, v0y = t[0, 0], t[0, 1]
        v1x, v1y = t[1, 0], t[1, 1]
        v2x, v2y = t[2, 0], t[2, 1]
        den = (v1y - v2y) * (v0x - v2x) + (v2x - v1x) * (v0y - v2y)
        if abs(den) < 1e-10:
            continue

        xs = np.arange(x0, x1 + 1, dtype=np.float64)
        ys = np.arange(y0, y1 + 1, dtype=np.float64)
        gx, gy = np.meshgrid(xs, ys)
        l1 = ((v1y - v2y) * (gx - v2x) + (v2x - v1x) * (gy - v2y)) / den
        l2 = ((v2y - v0y) * (gx - v2x) + (v0x - v2x) * (gy - v2y)) / den
        l3 = 1.0 - l1 - l2
        inside = (l1 >= -1e-2) & (l2 >= -1e-2) & (l3 >= -1e-2) & (~sub_filled)
        if not np.any(inside):
            continue

        ry, rx = np.nonzero(inside)
        py = y0 + ry
        px = x0 + rx
        filled[py, px] = True

        # Clamp slight negative edge barycentrics to simplex
        b0 = np.clip(l1[inside], 0.0, 1.0)
        b1 = np.clip(l2[inside], 0.0, 1.0)
        b2 = np.clip(l3[inside], 0.0, 1.0)
        bs = np.maximum(b0 + b1 + b2, 1e-12)
        bary = np.column_stack([b0 / bs, b1 / bs, b2 / bs])

        pix_y_list.append(py)
        pix_x_list.append(px)
        fid_list.append(np.full(len(py), fi, dtype=np.int64))
        bary_list.append(bary)

    if pix_y_list:
        all_py = np.concatenate(pix_y_list)
        all_px = np.concatenate(pix_x_list)
        all_fid = np.concatenate(fid_list)
        all_bary = np.vstack(bary_list)

        # Sample in chunks of 100k pixels to stay lean on RAM (especially on 150k highres_ref!)
        chunk = 80_000
        for s in range(0, len(all_fid), chunk):
            e = min(s + chunk, len(all_fid))
            rgb = sample_base_color_at_face_bary(mesh, all_fid[s:e], all_bary[s:e])
            img[all_py[s:e], all_px[s:e]] = rgb

    # Exact gutter dilation (nearest valid pixel via Euclidean distance transform — zero bleeding across islands!)
    if np.any(filled) and not np.all(filled):
        _, inds = distance_transform_edt(~filled, return_indices=True)
        img[~filled] = img[inds[0, ~filled], inds[1, ~filled]]

    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGB").save(out_png)
    return out_png


def compute_8view_psnr(ref_dir: Path, cand_dir: Path) -> dict[str, float]:
    """Compute foreground-masked mean PSNR and worst-view PSNR across 8 rendered RGBA views."""
    psnrs = []
    for vi in range(8):
        p_ref = ref_dir / f"v{vi}.png"
        p_cand = cand_dir / f"v{vi}.png"
        a = np.asarray(Image.open(p_ref).convert("RGBA"), dtype=np.float64)
        b = np.asarray(Image.open(p_cand).convert("RGBA"), dtype=np.float64)
        # Foreground mask: alpha > 128 on BOTH images (excludes background & 1px anti-alias silhouette edge)
        fg = (a[:, :, 3] > 200) & (b[:, :, 3] > 200)
        if fg.sum() < 16:
            fg = (a[:, :, 3] > 10) | (b[:, :, 3] > 10)
        diff = a[fg, :3] - b[fg, :3]
        mse = float(np.mean(diff * diff))
        psnr = 60.0 if mse < 1e-6 else float(10.0 * math.log10((255.0 * 255.0) / mse))
        psnrs.append(psnr)
    return {
        "psnr_mean_db": round(float(np.mean(psnrs)), 2),
        "psnr_worst_db": round(float(np.min(psnrs)), 2),
        "psnr_per_view": [round(x, 2) for x in psnrs],
    }


def run_8view_rebake_eval_batch(
    jobs: list[dict[str, Any]],
    work_dir: Path,
    render_res: int = 384,
) -> dict[str, dict[str, dict[str, float]]]:
    """Render original + re-baked arms (ours, smart_uv, xatlas) in one leased Blender call and compute PSNR.

    Each entry in `jobs` has:
      name, mesh (working RichMesh), rot_mat (3x3), rebake_pngs: {arm: Path}, arm_uvs: {arm: (M,3,2)}
    Returns {model_name: {arm: {psnr_mean_db, psnr_worst_db, psnr_per_view, view0_png}}}.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    manifest_items = []
    ref_dirs: dict[str, Path] = {}
    arm_dirs: dict[tuple[str, str], Path] = {}

    for job in jobs:
        name = job["name"]
        mesh: RichMesh = job["mesh"]
        ref_mesh = mesh.highres_ref if mesh.highres_ref is not None else mesh
        rot_mat = job["rot_mat"].tolist()

        # Save original textured mesh (with its original UVs and per-material PNGs) for exact reference render!
        ref_npz = work_dir / f"{name}_orig_mesh.npz"
        ref_uv = work_dir / f"{name}_orig_uv.npy"
        ref_fmat = work_dir / f"{name}_orig_fmat.npy"
        np.savez(ref_npz, V=ref_mesh.V.astype(np.float64), F=ref_mesh.F.astype(np.int64))
        np.save(ref_uv, ref_mesh.orig_uv_corners.astype(np.float64))
        np.save(ref_fmat, ref_mesh.face_mat.astype(np.int32))

        mat_specs = []
        for mat in ref_mesh.materials:
            img_png = None
            if mat.base_color_img is not None:
                p_img = work_dir / f"{name}_orig_mat{mat.mat_id}.png"
                # Multiply baseColorFactor if non-white
                arr = mat.base_color_img.astype(np.float64) * mat.base_color_factor[None, None, :]
                Image.fromarray(np.clip(arr + 0.5, 0, 255).astype(np.uint8), mode="RGB").save(p_img)
                img_png = str(p_img)
            mat_specs.append({
                "name": mat.name,
                "image_png": img_png,
                "factor": mat.base_color_factor.tolist(),
            })

        rdir = work_dir / f"views_{name}_orig"
        ref_dirs[name] = rdir
        manifest_items.append({
            "tag": f"{name}:orig",
            "mesh_npz": str(ref_npz),
            "uv_npy": str(ref_uv),
            "face_mat_npy": str(ref_fmat),
            "materials": mat_specs,
            "rot_mat": rot_mat,
            "out_dir": str(rdir),
        })

        # Candidate working mesh for rebaked arms
        work_npz = work_dir / f"{name}_work_mesh.npz"
        np.savez(work_npz, V=mesh.V.astype(np.float64), F=mesh.F.astype(np.int64))
        for arm, uv_c in job["arm_uvs"].items():
            auv = work_dir / f"{name}_{arm}_uv.npy"
            np.save(auv, uv_c.astype(np.float64))
            adir = work_dir / f"views_{name}_{arm}"
            arm_dirs[(name, arm)] = adir
            manifest_items.append({
                "tag": f"{name}:{arm}",
                "mesh_npz": str(work_npz),
                "uv_npy": str(auv),
                "texture_png": str(job["rebake_pngs"][arm]),
                "rot_mat": rot_mat,
                "out_dir": str(adir),
            })

    manifest_path = work_dir / "rebake_views_manifest.json"
    manifest_path.write_text(json.dumps({"res": render_res, "items": manifest_items}, indent=2))

    res = run_bounded(
        ["blender", "-b", "--factory-startup", "-P", str(WORKER_SCRIPT), "--", "render_rebake_batch", str(manifest_path)],
        timeout_s=900,
        use_blender_lease=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Blender rebake view render failed (rc={res.returncode}):\n{res.stderr[-2000:]}\n{res.stdout[-1000:]}")

    out: dict[str, dict[str, dict[str, float]]] = {}
    for job in jobs:
        name = job["name"]
        out[name] = {}
        for arm in job["arm_uvs"]:
            scores = compute_8view_psnr(ref_dirs[name], arm_dirs[(name, arm)])
            scores["orig_v0_png"] = str(ref_dirs[name] / "v0.png")
            scores["cand_v0_png"] = str(arm_dirs[(name, arm)] / "v0.png")
            out[name][arm] = scores
    return out
