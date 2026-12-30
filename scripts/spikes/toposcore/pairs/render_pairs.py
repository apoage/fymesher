"""FYM-TQ5 pair sheet renderer: find max-diff close-up region, batch-render in Blender, compose <400KB JPEGs.

Layout per sheet (landscape 16:9-friendly, fits one viewport without scrolling):
  - Header: `Pair P001` (blind: ZERO arm names, ZERO model names, ZERO metrics)
  - Left 2x2 grid (`Side A`): Front 3/4, Side 3/4, Back/Top 3/4, Close-up (max topo diff)
  - Vertical divider
  - Right 2x2 grid (`Side B`): exact same 4 cameras & zoom on candidate B
  - Mirrored repeats reuse the exact same rendered tiles with Left (A) and Right (B) swapped!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from toposcore.mesh_io import PolyMeshData, load_poly_mesh, save_poly_obj
from toposcore.pairs.make_label_html import write_label_html

BLENDER_SCRIPT = Path(__file__).resolve().with_name("blender_render_pair.py")
MAX_JPEG_BYTES = 395_000  # strictly < 400 KB per brief

# 3 fixed views (azim_deg, elev_deg, short_label) shared identically by Side A and Side B
FIXED_VIEWS: tuple[tuple[float, float, str], ...] = (
    (28.0, 18.0, "Front 3/4"),
    (-62.0, 14.0, "Side 3/4"),
    (152.0, 26.0, "Back / Top"),
)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    paths = (
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf")
        if bold
        else ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf")
    )
    for p in paths:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _save_jpeg_under_limit(img: Image.Image, out_path: Path, max_bytes: int = MAX_JPEG_BYTES) -> tuple[int, int]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".jpg.part")
    for q in (86, 80, 74, 68, 62, 54, 46, 38):
        img.save(tmp, "JPEG", quality=q, optimize=True, subsampling=1)
        sz = tmp.stat().st_size
        if sz <= max_bytes:
            os.replace(tmp, out_path)
            return sz, q
    for q in (44, 36, 28, 22):
        img.save(tmp, "JPEG", quality=q, optimize=True, subsampling=2)
        sz = tmp.stat().st_size
        if sz <= max_bytes:
            os.replace(tmp, out_path)
            return sz, q
    os.replace(tmp, out_path)
    return out_path.stat().st_size, 22


def _rotate_pts(P: np.ndarray, rot_deg: tuple[float, float, float]) -> np.ndarray:
    if rot_deg == (0.0, 0.0, 0.0):
        return P
    R = Rotation.from_euler("xyz", rot_deg, degrees=True).as_matrix()
    return P @ R.T


def _ortho_scale_for_bbox(lo: np.ndarray, hi: np.ndarray, azim_deg: float, elev_deg: float, margin: float = 1.12) -> float:
    """Compute exact Blender orthographic camera scale framing bbox [lo, hi] from (azim, elev)."""
    center = 0.5 * (lo + hi)
    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    view_dir = np.array([math.cos(el) * math.sin(az), -math.cos(el) * math.cos(az), math.sin(el)], dtype=np.float64)
    view_dir /= max(float(np.linalg.norm(view_dir)), 1e-12)
    up_hint = np.array([0.0, 0.0, 1.0]) if abs(view_dir[2]) < 0.99 else np.array([0.0, 1.0, 0.0])
    right = np.cross(up_hint, view_dir)
    right /= max(float(np.linalg.norm(right)), 1e-12)
    up = np.cross(view_dir, right)
    corners = np.array(
        [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
        dtype=np.float64,
    ) - center[None, :]
    w = 2.0 * float(np.max(np.abs(corners @ right)))
    h = 2.0 * float(np.max(np.abs(corners @ up)))
    return max(w, h, 1e-4) * margin


def _local_mesh_descriptors(pm: PolyMeshData, rot_deg: tuple[float, float, float]) -> dict[str, Any]:
    """Compute per-vertex rotated coordinates, normals, pole flags, non-quad flags, and local edge len."""
    Vr = _rotate_pts(pm.V, rot_deg)
    Nr = _rotate_pts(pm.vertex_normals, rot_deg)
    n_v = len(Vr)
    is_pole = np.zeros(n_v, dtype=np.float64)
    is_nonquad = np.zeros(n_v, dtype=np.float64)
    edge_len = np.zeros(n_v, dtype=np.float64)
    edge_dir = np.zeros((n_v, 3), dtype=np.float64)

    for vi in range(n_v):
        vfs = pm.vert_faces[vi]
        adj = pm.vert_adj[vi]
        if vfs:
            nonq = sum(1 for fi in vfs if len(pm.faces[fi]) != 4)
            is_nonquad[vi] = nonq / len(vfs)
            if vi not in pm.bnd_verts:
                arities = {len(pm.faces[fi]) for fi in vfs}
                if arities == {4}:
                    is_pole[vi] = 1.0 if len(adj) != 4 else 0.0
                elif arities == {3}:
                    is_pole[vi] = 1.0 if len(adj) != 6 else 0.0
                else:
                    is_pole[vi] = 1.0
        if adj:
            vecs = Vr[adj] - Vr[vi][None, :]
            lens = np.linalg.norm(vecs, axis=1)
            edge_len[vi] = float(np.mean(lens))
            k = int(np.argmax(lens))
            if lens[k] > 1e-12:
                edge_dir[vi] = vecs[k] / lens[k]

    return {
        "V": Vr,
        "N": Nr,
        "is_pole": is_pole,
        "is_nonquad": is_nonquad,
        "edge_len": edge_len,
        "edge_dir": edge_dir,
        "tree": cKDTree(Vr),
    }


def compute_max_diff_closeup(
    pm_a: PolyMeshData,
    pm_b: PolyMeshData,
    rot_deg: tuple[float, float, float],
    lo: np.ndarray,
    hi: np.ndarray,
) -> dict[str, Any]:
    """Find the 3D surface region where candidates A and B differ most topologically/geometrically.

    Returns {'center': [x,y,z], 'azim_deg': float, 'elev_deg': float, 'ortho_scale': float} in rotated coords.
    """
    center_bb = 0.5 * (lo + hi)
    diag = max(float(np.linalg.norm(hi - lo)), 1e-4)

    da = _local_mesh_descriptors(pm_a, rot_deg)
    db = _local_mesh_descriptors(pm_b, rot_deg)

    # Sample up to 1200 query points evenly across both meshes' vertices
    rng = np.random.default_rng(42)
    na, nb = len(da["V"]), len(db["V"])
    ia = rng.choice(na, size=min(600, na), replace=False) if na > 600 else np.arange(na)
    ib = rng.choice(nb, size=min(600, nb), replace=False) if nb > 600 else np.arange(nb)
    Q = np.vstack([da["V"][ia], db["V"][ib]])
    QN = np.vstack([da["N"][ia], db["N"][ib]])

    # Query k=8 nearest vertices on A and B to form smoothed local topological signatures
    ka = min(8, na)
    kb = min(8, nb)
    dist_a, idx_a = da["tree"].query(Q, k=ka)
    dist_b, idx_b = db["tree"].query(Q, k=kb)
    if ka == 1:
        dist_a, idx_a = dist_a[:, None], idx_a[:, None]
    if kb == 1:
        dist_b, idx_b = dist_b[:, None], idx_b[:, None]

    # 1. Local pole-density contrast
    pole_diff = np.abs(da["is_pole"][idx_a].mean(axis=1) - db["is_pole"][idx_b].mean(axis=1))
    # 2. Local non-quad share contrast
    nq_diff = np.abs(da["is_nonquad"][idx_a].mean(axis=1) - db["is_nonquad"][idx_b].mean(axis=1))
    # 3. Local edge-length density contrast (log ratio)
    ea = np.maximum(da["edge_len"][idx_a].mean(axis=1), 1e-6 * diag)
    eb = np.maximum(db["edge_len"][idx_b].mean(axis=1), 1e-6 * diag)
    ed_diff = np.minimum(np.abs(np.log(ea / eb)), 2.0) / 2.0
    # 4. Local surface distance gap
    geom_diff = np.minimum(np.abs(dist_a[:, 0] - dist_b[:, 0]) / (0.02 * diag), 2.0) / 2.0
    # 5. Local dominant edge direction divergence (0 if parallel/orthogonal quad grid, higher if 45-deg rotated)
    # Using |cos(2*theta)| proxy: 1 - max(|dot|, sqrt(1 - dot^2)) -> peaks at 45-deg flow twist!
    dot_e = np.abs(np.sum(da["edge_dir"][idx_a[:, 0]] * db["edge_dir"][idx_b[:, 0]], axis=1))
    dot_e = np.clip(dot_e, 0.0, 1.0)
    flow_diff = 1.0 - np.maximum(dot_e, np.sqrt(np.maximum(0.0, 1.0 - dot_e * dot_e)))
    flow_diff = flow_diff / (1.0 - math.sqrt(0.5))  # normalized to [0, 1]

    raw_score = 1.2 * pole_diff + 1.0 * nq_diff + 0.9 * ed_diff + 0.8 * geom_diff + 1.1 * flow_diff

    # Smooth score over spatial neighborhood (r = 0.06 * diag) so we center on a coherent patch, not 1 outlier
    qtree = cKDTree(Q)
    nbr_lists = qtree.query_ball_point(Q, r=0.06 * diag)
    smooth_score = np.array([float(np.mean(raw_score[ns])) if ns else 0.0 for ns in nbr_lists], dtype=np.float64)

    # Mild preference for outward-visible patches (dot(normal, p - center) > 0) so camera isn't blocked by back wall
    rad_vec = Q - center_bb[None, :]
    rad_len = np.linalg.norm(rad_vec, axis=1, keepdims=True)
    rad_u = np.where(rad_len > 1e-9, rad_vec / np.maximum(rad_len, 1e-9), np.array([0.0, -1.0, 0.0]))
    outward = np.clip(np.sum(QN * rad_u, axis=1), 0.0, 1.0)
    final_score = smooth_score * (0.65 + 0.35 * outward)

    best_i = int(np.argmax(final_score))
    target = Q[best_i]
    # Outward viewing direction: blend local surface normal + radial outward direction so close-up is unobstructed
    n_best = QN[best_i]
    n_len = float(np.linalg.norm(n_best))
    vdir = (0.65 * (n_best / n_len) + 0.35 * rad_u[best_i]) if n_len > 1e-6 else rad_u[best_i]
    vlen = float(np.linalg.norm(vdir))
    if vlen < 1e-6:
        vdir = np.array([0.4, -0.85, 0.3])
    else:
        vdir = vdir / vlen

    # Convert view_dir (from target toward camera) into Blender spherical (azim_deg, elev_deg):
    # view_dir = (cos(el)*sin(az), -cos(el)*cos(az), sin(el))
    elev_deg = math.degrees(math.asin(max(-0.92, min(0.92, float(vdir[2])))))
    azim_deg = math.degrees(math.atan2(float(vdir[0]), float(-vdir[1])))
    # Slight 10-deg horizontal offset so shading highlights surface form cleanly
    azim_deg += 10.0

    # Tight ~3x close-up ortho framing around target region
    ortho_scale = max(0.32 * diag, 1e-3)
    return {
        "center": [round(float(x), 6) for x in target],
        "azim_deg": round(float(azim_deg), 2),
        "elev_deg": round(float(elev_deg), 2),
        "ortho_scale": round(float(ortho_scale), 6),
    }


def _compose_pair_sheet(
    pair_id: str,
    tiles_a: list[Path],
    tiles_b: list[Path],
    view_labels: list[str],
    out_jpg: Path,
    tile_size: int = 380,
) -> tuple[int, int]:
    """Compose a blind 2x2 (Side A, left) | 2x2 (Side B, right) JPEG sheet strictly < 400 KB."""
    pad = 8
    hdr_h = 34
    sub_h = 26
    div_w = 18

    half_w = 2 * tile_size + 3 * pad
    total_w = 2 * half_w + div_w
    total_h = hdr_h + sub_h + 2 * tile_size + 3 * pad

    canvas = Image.new("RGB", (total_w, total_h), (24, 30, 39))
    dr = ImageDraw.Draw(canvas)

    f_hdr = _font(18, bold=True)
    f_side = _font(16, bold=True)
    f_tag = _font(12, bold=True)

    # Top header bar (ONLY pair ID — strictly blind, zero arm or model names!)
    dr.rectangle([0, 0, total_w, hdr_h], fill=(17, 22, 29))
    title = f"Pair {pair_id}   —   Compare Left (A) vs Right (B)"
    tw = dr.textlength(title, font=f_hdr)
    dr.text(((total_w - tw) / 2, 7), title, fill=(232, 238, 245), font=f_hdr)

    # Left/Right side headers ("A" and "B")
    dr.rectangle([0, hdr_h, half_w, hdr_h + sub_h], fill=(33, 66, 118))
    ta = "A   (Left)"
    dr.text(((half_w - dr.textlength(ta, font=f_side)) / 2, hdr_h + 4), ta, fill=(240, 247, 255), font=f_side)

    x_right = half_w + div_w
    dr.rectangle([x_right, hdr_h, total_w, hdr_h + sub_h], fill=(128, 82, 20))
    tb = "B   (Right)"
    dr.text((x_right + (half_w - dr.textlength(tb, font=f_side)) / 2, hdr_h + 4), tb, fill=(255, 248, 235), font=f_side)

    # Center vertical divider
    dr.rectangle([half_w, hdr_h, half_w + div_w, total_h], fill=(15, 19, 25))
    dr.line([(half_w + div_w // 2, hdr_h), (half_w + div_w // 2, total_h)], fill=(65, 80, 102), width=2)

    grid_pos = [(0, 0), (1, 0), (0, 1), (1, 1)]
    y0 = hdr_h + sub_h

    for side_x, tiles in ((0, tiles_a), (x_right, tiles_b)):
        for (gx, gy), tpath, vlab in zip(grid_pos, tiles, view_labels):
            px = side_x + pad + gx * (tile_size + pad)
            py = y0 + pad + gy * (tile_size + pad)
            if tpath.exists():
                im = Image.open(tpath).convert("RGB")
                if im.size != (tile_size, tile_size):
                    im = im.resize((tile_size, tile_size), Image.Resampling.LANCZOS)
                canvas.paste(im, (px, py))
            else:
                dr.rectangle([px, py, px + tile_size, py + tile_size], fill=(55, 42, 46))
                dr.text((px + 14, py + tile_size // 2 - 8), "MISSING TILE", fill=(255, 200, 200), font=f_tag)

            # Subtle view tag pill in top-left corner of tile
            pill_w = int(dr.textlength(vlab, font=f_tag)) + 14
            pill_h = 20
            is_cu = "Close" in vlab
            bg_c = (150, 52, 42) if is_cu else (26, 33, 44)
            dr.rectangle([px + 5, py + 5, px + 5 + pill_w, py + 5 + pill_h], fill=bg_c)
            dr.text((px + 12, py + 8), vlab, fill=(242, 246, 250), font=f_tag)
            # Subtle border around close-up panel
            if is_cu:
                dr.rectangle([px, py, px + tile_size - 1, py + tile_size - 1], outline=(205, 88, 72), width=2)

    return _save_jpeg_under_limit(canvas, out_jpg, max_bytes=MAX_JPEG_BYTES)


def _mesh_key(mesh_path: str, rot_deg: tuple[float, float, float]) -> str:
    h = hashlib.sha1(f"{mesh_path}|{rot_deg}".encode("utf-8")).hexdigest()[:12]
    return f"m_{h}"


def render_all_pairs(
    manifest_path: Path,
    out_dir: Path,
    work_dir: Path,
    *,
    tile_size: int = 380,
    batch_meshes: int = 36,
) -> dict[str, Any]:
    """Render all unique pairs via headless Blender foreground batches and compose 120 <400KB JPEG sheets."""
    t0 = time.perf_counter()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pairs = manifest["pairs"]
    sheets_dir = out_dir / "sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    tiles_dir = work_dir / "pair_tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)
    obj_conv_dir = work_dir / "conv_objs"
    obj_conv_dir.mkdir(parents=True, exist_ok=True)

    # Cache loaded PolyMeshData with bounded LRU-style eviction to keep peak RSS < 400 MB
    pm_cache: dict[str, PolyMeshData] = {}

    def _get_pm(p: str) -> PolyMeshData:
        if p not in pm_cache:
            if len(pm_cache) >= 8:
                pm_cache.clear()
            pm_cache[p] = load_poly_mesh(p, weld=True)
        return pm_cache[p]

    def _ensure_obj_path(orig_p: str) -> str:
        """Convert .glb/.gltf candidates to identity OBJ under work_dir so Blender never applies glTF Y-up swap."""
        pth = Path(orig_p)
        if pth.suffix.lower() == ".obj":
            return orig_p
        h = hashlib.sha1(orig_p.encode("utf-8")).hexdigest()[:12]
        out_obj = obj_conv_dir / f"{pth.stem}_{h}.obj"
        if not out_obj.exists():
            pm = _get_pm(orig_p)
            save_poly_obj(out_obj, pm.V, pm.faces)
        return str(out_obj)

    plan_path = work_dir / "view_plan.json"
    if plan_path.exists():
        saved_plan = json.loads(plan_path.read_text(encoding="utf-8"))
        job_list = saved_plan["job_list"]
        pair_tile_map = {
            pid: ([Path(x) for x in v[0]], [Path(x) for x in v[1]])
            for pid, v in saved_plan["pair_tile_map"].items()
        }
        print(f"[render_pairs] Loaded cached view plan from {plan_path} ({len(job_list)} meshes)", flush=True)
    else:
        # Group render views per unique (mesh_path, rot_deg) so each mesh is imported into Blender ONLY ONCE!
        mesh_jobs: dict[str, dict[str, Any]] = {}
        seen_out_pngs: set[str] = set()
        pair_tile_map = {}
        closeup_meta: dict[str, dict[str, Any]] = {}

        # Process primary pairs first (repeats reuse their exact original tiles swapped A <-> B!)
        primaries = [p for p in pairs if not p["is_repeat"]]
        repeats = [p for p in pairs if p["is_repeat"]]
        print(f"[render_pairs] Preparing views for {len(primaries)} unique pairs (+ {len(repeats)} mirrored repeats)...", flush=True)

        for pi, p in enumerate(primaries):
            pid = p["pair_id"]
            rot = tuple(float(x) for x in p["view_rot_deg"])
            bkey = f"{p['model_id']}|{p['input_path']}|{rot}"

            path_a = p["side_A"]["mesh_path"]
            path_b = p["side_B"]["mesh_path"]
            pm_a = _get_pm(path_a)
            pm_b = _get_pm(path_b)

            # Compute shared rotated bbox from union of candidate A and B (avoids loading 200k-tri raw GLB inputs)
            Va_r = _rotate_pts(pm_a.V, rot)
            Vb_r = _rotate_pts(pm_b.V, rot)
            lo = np.minimum(Va_r.min(axis=0), Vb_r.min(axis=0))
            hi = np.maximum(Va_r.max(axis=0), Vb_r.max(axis=0))
            center_bb = 0.5 * (lo + hi)

            # Compute max-difference close-up target shared by A and B
            cu = compute_max_diff_closeup(pm_a, pm_b, rot, lo, hi)
            closeup_meta[pid] = cu

            # Build the 4 view specs (3 fixed views + 1 close-up)
            sides_tiles: list[list[Path]] = []
            for side_label, mpath in (("A", path_a), ("B", path_b)):
                mkey = _mesh_key(mpath, rot)
                obj_for_bl = _ensure_obj_path(mpath)
                if mkey not in mesh_jobs:
                    mesh_jobs[mkey] = {
                        "mesh_id": mkey,
                        "mesh_obj": obj_for_bl,
                        "rot_xyz_deg": list(rot),
                        "views": [],
                    }
                stiles: list[Path] = []
                # 3 fixed views (keyed per pair_id + side so shared bbox matches A and B pixel-for-pixel)
                for vi, (az, el, _vlab) in enumerate(FIXED_VIEWS):
                    tpng = tiles_dir / f"{pid}_{side_label}_v{vi}.png"
                    stiles.append(tpng)
                    if str(tpng) not in seen_out_pngs:
                        seen_out_pngs.add(str(tpng))
                        oscale = _ortho_scale_for_bbox(lo, hi, az, el, margin=1.12)
                        mesh_jobs[mkey]["views"].append({
                            "out_png": str(tpng),
                            "res_x": tile_size,
                            "res_y": tile_size,
                            "center": [round(float(x), 6) for x in center_bb],
                            "ortho_scale": round(float(oscale), 6),
                            "azim_deg": az,
                            "elev_deg": el,
                            "wire_radius": round(float(oscale * 0.00115), 6),
                        })
                # 1 close-up view at max-diff region
                cu_png = tiles_dir / f"{pid}_{side_label}_cu.png"
                stiles.append(cu_png)
                if str(cu_png) not in seen_out_pngs:
                    seen_out_pngs.add(str(cu_png))
                    mesh_jobs[mkey]["views"].append({
                        "out_png": str(cu_png),
                        "res_x": tile_size,
                        "res_y": tile_size,
                        "center": cu["center"],
                        "ortho_scale": cu["ortho_scale"],
                        "azim_deg": cu["azim_deg"],
                        "elev_deg": cu["elev_deg"],
                        "wire_radius": round(float(cu["ortho_scale"] * 0.0014), 6),
                    })
                sides_tiles.append(stiles)

            pair_tile_map[pid] = (sides_tiles[0], sides_tiles[1])

        # Wire repeats to their exact mirrored tiles (A <-> B swapped!)
        for p in repeats:
            orig_id = p["mirror_of"]
            ta, tb = pair_tile_map[orig_id]
            pair_tile_map[p["pair_id"]] = (tb, ta)

        pm_cache.clear()
        job_list = list(mesh_jobs.values())
        plan_path.write_text(
            json.dumps(
                {
                    "job_list": job_list,
                    "pair_tile_map": {
                        pid: [[str(x) for x in v[0]], [str(x) for x in v[1]]]
                        for pid, v in pair_tile_map.items()
                    },
                    "closeup_meta": closeup_meta,
                },
                indent=1,
            ),
            encoding="utf-8",
        )

    total_views = sum(len(j["views"]) for j in job_list)
    print(f"[render_pairs] {len(job_list)} unique meshes, {total_views} total tiles to render in batches of {batch_meshes}", flush=True)
    if not BLENDER_SCRIPT.exists():
        raise FileNotFoundError(f"Blender script missing: {BLENDER_SCRIPT}")

    # Render sequentially in foreground batches via `orch-res run blender -- timeout -s KILL 900 blender ...`
    batch_reports = []
    for bi in range(0, len(job_list), batch_meshes):
        chunk = job_list[bi : bi + batch_meshes]
        n_missing = sum(1 for j in chunk for v in j["views"] if not Path(v["out_png"]).exists())
        if n_missing == 0:
            print(f"[render_pairs] Batch {bi // batch_meshes}: all tiles already exist, skipping", flush=True)
            continue
        jobs_p = work_dir / f"bl_jobs_{bi // batch_meshes}.json"
        rep_p = work_dir / f"bl_rep_{bi // batch_meshes}.json"
        if rep_p.exists():
            rep_p.unlink()
        jobs_p.write_text(json.dumps(chunk, indent=1), encoding="utf-8")
        cmd = [
            "orch-res", "run", "blender", "--",
            "timeout", "-s", "KILL", "900",
            "blender", "-b", "--factory-startup", "--python-exit-code", "1",
            "-P", str(BLENDER_SCRIPT), "--",
            str(jobs_p), str(rep_p),
        ]
        print(
            f"[render_pairs] Launching Blender batch {bi // batch_meshes} "
            f"({len(chunk)} meshes, {n_missing} tiles) via orch-res blender...",
            flush=True,
        )
        r = subprocess.run(cmd, text=True)
        if r.returncode != 0 or not rep_p.exists():
            raise RuntimeError(
                f"Blender batch {bi // batch_meshes} failed (rc={r.returncode}, report_exists={rep_p.exists()})"
            )
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        batch_reports.append(rep)
        if rep.get("n_ok", 0) != rep.get("n_meshes", 0):
            raise RuntimeError(f"Blender batch {bi // batch_meshes} had mesh errors: {rep}")

    # Verify ZERO missing tiles before composing sheets
    missing_tiles = [
        str(t) for ta, tb in pair_tile_map.values() for t in (ta + tb) if not t.exists()
    ]
    if missing_tiles:
        raise RuntimeError(f"{len(missing_tiles)} rendered tiles missing, e.g. {missing_tiles[:5]}")

    # Compose all 120 JPEG sheets (< 400 KB each)
    view_labels = [v[2] for v in FIXED_VIEWS] + ["Close-up (max diff)"]
    sizes: list[int] = []
    over_limit: list[str] = []
    for p in pairs:
        pid = p["pair_id"]
        ta, tb = pair_tile_map[pid]
        out_jpg = out_dir / p["sheet_rel"]
        sz, q = _compose_pair_sheet(pid, ta, tb, view_labels, out_jpg, tile_size=tile_size)
        sizes.append(sz)
        if sz >= 400_000:
            over_limit.append(f"{pid}:{sz}")

    # Generate self-contained label.html
    html_path = write_label_html(manifest_path, out_dir / "label.html")

    summary = {
        "n_sheets": len(pairs),
        "n_unique_meshes_rendered": len(job_list),
        "n_tiles_total": total_views,
        "jpeg_min_kb": round(min(sizes) / 1024.0, 1) if sizes else 0.0,
        "jpeg_median_kb": round(float(np.median(sizes)) / 1024.0, 1) if sizes else 0.0,
        "jpeg_max_kb": round(max(sizes) / 1024.0, 1) if sizes else 0.0,
        "over_400kb": over_limit,
        "label_html": str(html_path),
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "render_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[render_pairs] DONE: {summary}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[4]
    ap = argparse.ArgumentParser(description="Render 120 blind pair sheets (<400 KB JPEGs) and generate label.html.")
    ap.add_argument("--manifest", type=Path, default=repo_root / "out/topo_pairs_v01/pairs_manifest.json")
    ap.add_argument("--out-dir", type=Path, default=repo_root / "out/topo_pairs_v01")
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--tile-size", type=int, default=380)
    ap.add_argument("--batch-meshes", type=int, default=36)
    args = ap.parse_args(argv)
    render_all_pairs(
        args.manifest,
        args.out_dir,
        args.work_dir,
        tile_size=args.tile_size,
        batch_meshes=args.batch_meshes,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
