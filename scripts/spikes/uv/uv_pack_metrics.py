"""PART B.4: Fold-group-aware exact-silhouette UV packer (uniform texel density) & unified UV metrics.

Packs each unique `fold_group` ONCE into [0, 1]^2 at exact uniform 3D texel density using
minimum-area-bbox orientation + Python int-bitmask exact-silhouette raster packing (trying 0/90/180/270
rotations with guaranteed padding >= 4 px at 1024^2), then applies each group's exact transform to
all folded siblings so mirrored/repeated islands stack cleanly on the same texels.

Also computes identical metrics for any UV layout (Ours, Blender Smart UV, xatlas):
  - chart_count, unique_groups
  - seam_len_norm, vis_seam_len_norm, vis_seam_share, color_seam_share
  - angle_dist (mean, p95, max chart), area_dist (mean, p95, max chart), td_cv, stretch_l2, flip_pct
  - pack_eff (unique raster occupancy), unintended_overlap_pct, reuse_factor
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull

from uv_common import edge_lengths, face_normals_areas
from unwrap_charts import ChartUV, triangle_uv_distortion
from uv_overlap import measure_uv_overlap, min_chart_gap_px, strict_flipped_faces, uv_islands


# ---------------------------------------------------------------- min-area bounding box rotation

def _min_area_bbox_angle(pts: np.ndarray) -> float:
    """Find rotation angle (radians) minimizing axis-aligned bounding box area via convex hull edges."""
    if len(pts) < 3:
        return 0.0
    try:
        hull = ConvexHull(pts)
        hv = pts[hull.vertices]
    except Exception:
        return 0.0
    edges = np.roll(hv, -1, axis=0) - hv
    angs = np.arctan2(edges[:, 1], edges[:, 0])
    best_a = 0.0
    best_area = float("inf")
    for a in angs:
        ca, sa = math.cos(-a), math.sin(-a)
        rx = hv[:, 0] * ca - hv[:, 1] * sa
        ry = hv[:, 0] * sa + hv[:, 1] * ca
        area = (rx.max() - rx.min()) * (ry.max() - ry.min())
        if area < best_area:
            best_area = area
            best_a = -a
    return best_a


def _rotate_2d(pts: np.ndarray, angle: float) -> np.ndarray:
    ca, sa = math.cos(angle), math.sin(angle)
    x = pts[..., 0] * ca - pts[..., 1] * sa
    y = pts[..., 0] * sa + pts[..., 1] * ca
    return np.stack([x, y], axis=-1)


# ---------------------------------------------------------------- fast triangle rasterizer & bitmask packer

def _rasterize_uv_triangles(
    uv_tris: np.ndarray,  # (M, 3, 2) in pixel coordinates [0..W, 0..H]
    W: int,
    H: int,
) -> np.ndarray:
    """Return boolean (H, W) occupancy mask for triangles in pixel space."""
    mask = np.zeros((H, W), dtype=bool)
    if len(uv_tris) == 0:
        return mask
    # Vectorized bbox pre-filter
    xmin = np.clip(np.floor(uv_tris[:, :, 0].min(axis=1)).astype(np.int64), 0, W - 1)
    xmax = np.clip(np.ceil(uv_tris[:, :, 0].max(axis=1)).astype(np.int64), 0, W - 1)
    ymin = np.clip(np.floor(uv_tris[:, :, 1].min(axis=1)).astype(np.int64), 0, H - 1)
    ymax = np.clip(np.ceil(uv_tris[:, :, 1].max(axis=1)).astype(np.int64), 0, H - 1)

    for i in range(len(uv_tris)):
        x0, x1 = int(xmin[i]), int(xmax[i])
        y0, y1 = int(ymin[i]), int(ymax[i])
        if x1 == x0 and y1 == y0:
            mask[y0, x0] = True
            continue
        t = uv_tris[i]
        v0x, v0y = t[0, 0], t[0, 1]
        v1x, v1y = t[1, 0], t[1, 1]
        v2x, v2y = t[2, 0], t[2, 1]
        den = (v1y - v2y) * (v0x - v2x) + (v2x - v1x) * (v0y - v2y)
        if abs(den) < 1e-10:
            mask[y0 : y1 + 1, x0 : x1 + 1] = True
            continue
        xs = np.arange(x0, x1 + 1, dtype=np.float64) + 0.5
        ys = np.arange(y0, y1 + 1, dtype=np.float64) + 0.5
        gx, gy = np.meshgrid(xs, ys)
        l1 = ((v1y - v2y) * (gx - v2x) + (v2x - v1x) * (gy - v2y)) / den
        l2 = ((v2y - v0y) * (gx - v2x) + (v0x - v2x) * (gy - v2y)) / den
        l3 = 1.0 - l1 - l2
        inside = (l1 >= -1e-2) & (l2 >= -1e-2) & (l3 >= -1e-2)
        if not np.any(inside):
            # Sub-pixel triangle: mark its centroid pixel
            cx = int(np.clip(t[:, 0].mean(), 0, W - 1))
            cy = int(np.clip(t[:, 1].mean(), 0, H - 1))
            mask[cy, cx] = True
        else:
            mask[y0 : y1 + 1, x0 : x1 + 1] |= inside
    return mask


def _conservative_mask(uv_tris: np.ndarray, W: int, H: int, sub: int = 4) -> np.ndarray:
    """Cells (W x H) touched by any triangle: 4x supersampled interior + supercover of all 3 edges.

    Unlike centre sampling on the packing grid this never under-covers a cell the geometry reaches into
    (including thin needle triangles narrower than 1/sub cell), which is what makes the stated padding
    a guarantee (FYM-U2, A5).
    """
    from scipy.ndimage import binary_dilation
    from uv_overlap import rasterize_face_hits

    tris = np.asarray(uv_tris, dtype=np.float64)
    if len(tris) == 0:
        return np.zeros((H, W), dtype=bool)
    res = max(W, H) * sub
    hit_t, _ = rasterize_face_hits(tris * float(sub) / float(res), res)
    big = np.zeros(res * res, dtype=bool)
    big[hit_t] = True
    big = big.reshape(res, res)
    # one sub-sample of slack on every side absorbs exact ties of centre sampling under translation/rotation
    big = binary_dilation(big, structure=np.ones((3, 3), dtype=bool))[: H * sub, : W * sub]
    cells = big.reshape(H, sub, W, sub).any(axis=(1, 3))

    # Exact edge supercover: sample every triangle edge at step <= 0.25 cell and mark every cell within
    # L_inf <= 0.126 cell of each sample so no thin sliver or diagonal edge can leave a hole between vertices.
    e0 = tris[:, [0, 1, 2], :].reshape(-1, 2)
    e1 = tris[:, [1, 2, 0], :].reshape(-1, 2)
    d = e1 - e0
    linf = np.maximum(np.abs(d[:, 0]), np.abs(d[:, 1]))
    eps = 0.126

    def _mark_pts(pts_xy: np.ndarray) -> None:
        px = pts_xy[:, 0]
        py = pts_xy[:, 1]
        for dx in (-eps, eps):
            xi = np.clip(np.floor(px + dx).astype(np.int64), 0, W - 1)
            for dy in (-eps, eps):
                yi = np.clip(np.floor(py + dy).astype(np.int64), 0, H - 1)
                cells[yi, xi] = True

    _mark_pts(tris.reshape(-1, 2))
    lo = 0.0
    for lim, n_st in ((1.0, 5), (4.0, 17), (16.0, 65), (64.0, 257)):
        sel = np.nonzero((linf > lo) & (linf <= lim))[0]
        lo = lim
        if len(sel) == 0:
            continue
        t = np.linspace(0.0, 1.0, n_st, dtype=np.float64)[None, :, None]
        pts = e0[sel, None, :] + t * d[sel, None, :]
        _mark_pts(pts.reshape(-1, 2))
    for k in np.nonzero(linf > 64.0)[0]:
        n_st = int(math.ceil(float(linf[k]) * 4.0)) + 1
        t = np.linspace(0.0, 1.0, n_st, dtype=np.float64)[:, None]
        _mark_pts(e0[k] + t * d[k])
    return cells


def _dilate_mask(mask: np.ndarray, pad: int) -> np.ndarray:
    if pad <= 0:
        return mask
    from scipy.ndimage import binary_dilation
    return binary_dilation(mask, structure=np.ones((3, 3), dtype=bool), iterations=pad)


def _mask_to_row_ints(mask: np.ndarray) -> list[int]:
    """Convert boolean (h, w) array into list of h Python int bitmasks (bit x = col x)."""
    h, w = mask.shape
    rows = []
    for y in range(h):
        # Pack bits quickly using byte-wise or direct nonzero bit sum
        cols = np.nonzero(mask[y])[0]
        val = 0
        for c in cols:
            val |= 1 << int(c)
        rows.append(val)
    return rows


def _try_pack_at_scale(
    group_uvs: list[np.ndarray],
    scale: float,
    grid_res: int,
    pad_cells: int,
    n_rot: int = 2,
) -> list[tuple[int, int, int, np.ndarray]] | None:
    """Attempt exact-silhouette packing of all groups at uniform `scale` into `grid_res x grid_res`.

    Tries the first `n_rot` of 0/90/180/270 degree orientations (2 = the FYM-U1 behaviour, 4 = FYM-U4
    `pack_rotations=4`) for each group (sorted largest first) using Python int row-bitmasks for exact concavity
    nesting and zero unintended overlap. Returns list of `(gx, gy, rot_idx, shifted_min)` per group if all fit,
    else None.
    """
    nG = len(group_uvs)
    items = []
    for g, uvc in enumerate(group_uvs):
        uv_s = uvc * scale
        mn0 = uv_s.reshape(-1, 2).min(axis=0)
        uv0 = uv_s - mn0[None, None, :]
        ext0 = uv0.reshape(-1, 2).max(axis=0)
        # +1 extra cell margin on both sides prevents _conservative_mask's +/-eps from clipping _dilate_mask at 0
        off = pad_cells + 1
        w0 = int(math.ceil(ext0[0])) + 2 + 2 * pad_cells
        h0 = int(math.ceil(ext0[1])) + 2 + 2 * pad_cells
        if max(w0, h0) > grid_res:
            return None
        m0 = _conservative_mask(uv0 + off, w0, h0)
        m0d = _dilate_mask(m0, pad_cells)
        rots = []
        for k in range(n_rot):
            mk, mkd = np.rot90(m0, k=k), np.rot90(m0d, k=k)  # exact match for the continuous map in the apply step
            rots.append((k, mk.shape[1], mk.shape[0], _mask_to_row_ints(mk), _mask_to_row_ints(mkd)))
        area_px = int(m0d.sum())
        items.append((g, area_px, max(w0, h0), rots, mn0))

    # Sort largest max-dim / area first (classic FFDH / best-fit order)
    items.sort(key=lambda x: (-x[1], -x[2]))

    atlas_rows = [0] * grid_res
    placements: dict[int, tuple[int, int, int, np.ndarray]] = {}
    step_xy = 1 if grid_res <= 160 else 2

    for g, _apx, _md, rots, mn0 in items:
        # Candidate orientations: shorter height first for a tight skyline; a square chart needs no 90 deg turn
        cands = sorted(rots, key=lambda r: (r[2], r[0]))
        if abs(rots[0][1] - rots[0][2]) <= 2:
            first = cands[0]
            cands = [first] + ([rots[(first[0] + 2) % 4]] if len(rots) == 4 else [])
        best_place = None
        best_score = (10**9, 10**9)

        for rot_idx, w, h, rows_core, rows_dil in cands:
            if w > grid_res or h > grid_res:
                continue
            max_y = grid_res - h
            max_x = grid_res - w
            found_this = False
            # Scan y bottom-up; stop at first valid y band (minimizes top skyline!)
            # Test undilated core against dilated atlas (symmetric: guarantees Chebyshev gap >= pad_cells + 1).
            for y in range(0, max_y + 1, step_xy):
                if y + h > best_score[0]:
                    break
                for x in range(0, max_x + 1, step_xy):
                    ok = True
                    for dy in range(h):
                        if atlas_rows[y + dy] & (rows_core[dy] << x):
                            ok = False
                            break
                    if ok:
                        sc = (y + h, x + w)
                        if sc < best_score:
                            best_score = sc
                            best_place = (x, y, rot_idx, rows_dil, h)
                        found_this = True
                        break
                if found_this:
                    break

        if best_place is None:
            return None
        px, py, rot_idx, rows_dil, h = best_place
        for dy in range(h):
            atlas_rows[py + dy] |= rows_dil[dy] << px
        placements[g] = (px, py, rot_idx, mn0)

    return [placements[g] for g in range(nG)]


def _pack_groups_with_xatlas(
    groups: list[list[ChartUV]],
    group_rep_uvs: list[np.ndarray],
    atlas_res: int = 1024,
    padding_px: int = 4,
) -> bool:
    """Pack one representative UV mesh per fold group using xatlas C++ exact-polygon packer.

    Preserves exact uniform texel density across groups (xatlas packs all add_uv_mesh charts under
    a shared global scale!) and applies each group's exact 2D rigid+scale transform to all folded siblings.
    Returns True on success, False to fall back to bitmask packer.
    """
    import xatlas

    nG = len(groups)
    if nG == 0:
        return True

    # Build one indexed UV mesh per fold group (vertices deduplicated within group, positive orientation!)
    # Scale all group UVs to a comfortable world range (~100 units) so xatlas floating-point grid is crisp
    tot_a = sum(max(m.area_3d for m in groups[g]) for g in range(nG))
    pre_scale = 200.0 / math.sqrt(max(tot_a, 1e-18))

    atlas = xatlas.Atlas()
    group_pre_pts: list[np.ndarray] = []
    group_valid_idx: list[int] = []
    for g in range(nG):
        # Use canonical representative's triangles (or union of group) with guaranteed positive 2D orientation
        canon = groups[g][0]
        for m in groups[g]:
            if m.fold_role in ("canonical", "unique") and len(m.face_ids) >= len(canon.face_ids):
                canon = m
        uvc = canon.uv_corners.copy() * pre_scale
        # Ensure positive orientation for xatlas add_uv_mesh
        du1 = uvc[:, 1, 0] - uvc[:, 0, 0]
        dv1 = uvc[:, 1, 1] - uvc[:, 0, 1]
        du2 = uvc[:, 2, 0] - uvc[:, 0, 0]
        dv2 = uvc[:, 2, 1] - uvc[:, 0, 1]
        a2 = 0.5 * (du1 * dv2 - dv1 * du2)
        if float(a2.sum()) < 0.0:
            uvc[:, :, 0] = -uvc[:, :, 0]
        # Shift local origin to 0
        mn = uvc.reshape(-1, 2).min(axis=0)
        uvc -= mn[None, None, :]
        # Build indexed UV vertices for this group; verify 1 connected 2D component so xatlas
        # NEVER splits an atomic fold-group island into 2 disconnected pieces!
        flat = uvc.reshape(-1, 2)
        q = np.round(flat * 1e4).astype(np.int64)
        _, uidx, uinv = np.unique(q, axis=0, return_index=True, return_inverse=True)
        uv_v = flat[uidx].astype(np.float32)
        f_uv = uinv.reshape(-1, 3).astype(np.uint32)
        keep = (f_uv[:, 0] != f_uv[:, 1]) & (f_uv[:, 1] != f_uv[:, 2]) & (f_uv[:, 2] != f_uv[:, 0])
        if not np.any(keep):
            return False
        fk = f_uv[keep]

        # Check vertex connectivity of fk; if >1 component (or tiny degenerate), proxy with 2D Convex Hull fan!
        use_hull = False
        if len(fk) >= 2:
            e0 = np.concatenate([fk[:, 0], fk[:, 1], fk[:, 2]])
            e1 = np.concatenate([fk[:, 1], fk[:, 2], fk[:, 0]])
            nc_2d, _ = connected_components(
                coo_matrix((np.ones(len(e0), dtype=np.int8), (e0, e1)), shape=(len(uv_v), len(uv_v))),
                directed=False,
            )
            if nc_2d > 1:
                use_hull = True

        # Check also if group has multiple folded members whose silhouettes extend slightly past canon
        if len(groups[g]) > 1:
            all_g = np.vstack([m.uv_corners for m in groups[g]]).reshape(-1, 2) * pre_scale
            # If any folded sibling protrudes > 1% beyond canon bbox, use union Convex Hull so zero overlap!
            c_raw = canon.uv_corners.reshape(-1, 2) * pre_scale
            c_span = max(float((c_raw.max(0) - c_raw.min(0)).max()), 1e-6)
            if float(np.max(c_raw.min(0) - all_g.min(0))) > 0.01 * c_span or float(np.max(all_g.max(0) - c_raw.max(0))) > 0.01 * c_span:
                use_hull = True

        if use_hull:
            all_orig = np.vstack([m.uv_corners for m in groups[g]]).reshape(-1, 2)
            pts_sc = all_orig * pre_scale
            try:
                hull = ConvexHull(pts_sc)
                hv_idx = hull.vertices
                hv_orig = all_orig[hv_idx]
                hv_sc = pts_sc[hv_idx] - pts_sc[hv_idx].min(axis=0)[None, :]
                # Ensure CCW order for positive orientation
                hf = np.array([[0, i, i + 1] for i in range(1, len(hv_idx) - 1)], dtype=np.uint32)
                atlas.add_uv_mesh(hv_sc.astype(np.float32), hf)
                group_pre_pts.append((hv_orig[hf].reshape(-1, 2), len(hf)))
                group_valid_idx.append(g)
                continue
            except Exception:
                pass

        atlas.add_uv_mesh(uv_v, fk)
        orig_keep_pts = canon.uv_corners[keep].reshape(-1, 2)
        group_pre_pts.append((orig_keep_pts, len(fk)))
        group_valid_idx.append(g)

    po = xatlas.PackOptions()
    po.resolution = int(atlas_res)
    po.padding = int(padding_px)
    po.bruteForce = True
    po.rotate_charts = True
    po.rotate_charts_to_axis = True
    atlas.generate(pack_options=po)

    aw = max(float(atlas.width), float(atlas_res), 1.0)
    ah = max(float(atlas.height), float(atlas_res), 1.0)

    # Fit exact 2D similarity transform per group from original member UV -> packed xatlas UV!
    for mi, g in enumerate(group_valid_idx):
        vm, idx_out, uvs_out = atlas.get_mesh(mi)
        uvs_out = np.asarray(uvs_out, dtype=np.float64)
        if uvs_out.size == 0 or not np.all(np.isfinite(uvs_out)):
            return False
        if uvs_out.max() > 1.5:
            uvs_out[:, 0] /= aw
            uvs_out[:, 1] /= ah
        if abs(aw - ah) > 1.0:
            side = max(aw, ah)
            uvs_out[:, 0] *= aw / side
            uvs_out[:, 1] *= ah / side

        src_pts, n_tri_in = group_pre_pts[mi]
        idx_out = np.asarray(idx_out, dtype=np.int64).reshape(-1, 3)
        if len(idx_out) != n_tri_in or atlas.get_mesh_chart_count(mi) != 1:
            return False
        dst_pts = uvs_out[idx_out].reshape(-1, 2)

        mu_s = src_pts.mean(axis=0)
        mu_d = dst_pts.mean(axis=0)
        Xs = src_pts - mu_s
        Xd = dst_pts - mu_d
        var_s = float(np.mean(np.sum(Xs * Xs, axis=1)))
        if var_s <= 1e-18:
            for m in groups[g]:
                m.uv_corners = np.broadcast_to(mu_d, m.uv_corners.shape).copy()
            continue
        U, S, Vt = np.linalg.svd((Xs.T @ Xd) / len(src_pts))
        R = Vt.T @ U.T
        sc = float(np.sum((Xs @ R.T) * Xd) / max(float(np.sum(Xs * Xs)), 1e-18))
        pred = (Xs @ R.T) * sc + mu_d
        if float(np.max(np.linalg.norm(pred - dst_pts, axis=1))) > 0.025:
            return False

        for m in groups[g]:
            p = m.uv_corners.reshape(-1, 2)
            p_new = ((p - mu_s) @ R.T) * sc + mu_d
            m.uv_corners = p_new.reshape(m.uv_corners.shape)

    return True


def verify_packed_layout(F: np.ndarray, charts: list[ChartUV], atlas_res: int, padding_px: int) -> dict[str, Any]:
    """Measure a packed layout: unintended overlap texels (global raster), UVs in [0,1], gap between charts."""
    from uv_overlap import measure_uv_overlap, min_chart_gap_px, uv_islands

    M = len(F)
    uv_all = np.zeros((M, 3, 2), dtype=np.float64)
    fg = np.zeros(M, dtype=np.int64)
    cl = np.zeros(M, dtype=np.int64)
    for c in charts:
        uv_all[c.face_ids] = c.uv_corners
        fg[c.face_ids] = c.fold_group_id
        cl[c.face_ids] = c.chart_id
    ov = measure_uv_overlap(F, uv_all, atlas_res, chart_lab=cl, face_group=fg)
    # islands = UV-connected pieces (an unwrap chart can have several); a fold stack counts as one label
    isl, _n_isl = uv_islands(F, uv_all)
    stack_chart_count = np.zeros(int(fg.max()) + 1, dtype=np.int64)
    for c in charts:
        stack_chart_count[c.fold_group_id] += 1
    in_stack = stack_chart_count[fg] > 1
    lab = np.where(in_stack, int(isl.max()) + 1 + fg, isl)
    gap = min_chart_gap_px(uv_all, lab, atlas_res, max_gap=max(8, padding_px + 2))
    ok = ov["unintended_texels"] == 0 and ov["out_of_range_faces"] == 0 and gap["min_gap_px"] >= float(padding_px)
    return {
        "ok": bool(ok),
        "unintended_texels": int(ov["unintended_texels"]),
        "out_of_range_faces": int(ov["out_of_range_faces"]),
        "min_gap_px": float(gap["min_gap_px"]),
        "required_gap_px": float(padding_px),
    }


def _pack_bitmask_or_shelf(
    charts: list[ChartUV],
    groups: list[list[ChartUV]],
    group_rep_uvs: list[np.ndarray],
    nG: int,
    atlas_res: int,
    padding_px: int,
    allow_bitmask: bool = True,
    pack_grid_res: int = 192,
    pack_rotations: int = 2,
    pad_cells_override: int | None = None,
) -> tuple[float, str]:
    """Exact-silhouette bitmask packer (conservative masks, pad >= padding_px) with a shelf packer as last resort."""
    best_scale = 1.0
    kind = "bitmask"
    # Fallback to exact-silhouette Python bitmask packer
    grid_res = int(pack_grid_res)
    pad_cells = max(1, int(math.ceil(padding_px * grid_res / float(atlas_res))))
    if pad_cells_override is not None:
        pad_cells = max(1, int(pad_cells_override))
    tot_group_area = sum(max(m.area_3d for m in groups[g]) for g in range(nG))
    max_ext = max(float(uv.reshape(-1, 2).max()) for uv in group_rep_uvs)
    hi_scale = min(
        (grid_res - 2 * pad_cells - 2) / max(max_ext, 1e-12),
        math.sqrt(0.95 * (grid_res ** 2) / max(tot_group_area, 1e-18)),
    )
    lo_scale = hi_scale * 0.10

    best_place = None
    if allow_bitmask:
        best_place = _try_pack_at_scale(group_rep_uvs, lo_scale, grid_res, pad_cells, pack_rotations)
        best_scale = lo_scale
        while best_place is None and lo_scale > 1e-9:
            hi_scale = lo_scale
            lo_scale *= 0.5
            best_place = _try_pack_at_scale(group_rep_uvs, lo_scale, grid_res, pad_cells, pack_rotations)
            best_scale = lo_scale

        if best_place is not None:
            lo, hi = best_scale, hi_scale
            for _ in range(8):
                mid = 0.5 * (lo + hi)
                pl = _try_pack_at_scale(group_rep_uvs, mid, grid_res, pad_cells, pack_rotations)
                if pl is not None:
                    best_place = pl
                    best_scale = mid
                    lo = mid
                else:
                    hi = mid

    if best_place is None:
        kind = "shelf"
        pad_uv = float(padding_px + 2) / float(atlas_res)
        exts = [group_rep_uvs[g].reshape(-1, 2).max(axis=0) for g in range(nG)]
        order_g = sorted(range(nG), key=lambda g: (-float(exts[g][1]), -float(exts[g][0]), g))

        def _try_shelf(sc: float) -> dict[int, tuple[float, float]] | None:
            cx, cy, rh = pad_uv, pad_uv, 0.0
            pos: dict[int, tuple[float, float]] = {}
            for g in order_g:
                w_g, h_g = float(exts[g][0]) * sc, float(exts[g][1]) * sc
                if cx > pad_uv + 1e-12 and cx + w_g + pad_uv > 1.0:
                    cx = pad_uv
                    cy += rh + pad_uv
                    rh = 0.0
                if cx + w_g + pad_uv > 1.0 or cy + h_g + pad_uv > 1.0:
                    return None
                pos[g] = (cx, cy)
                cx += w_g + pad_uv
                rh = max(rh, h_g)
            return pos

        s_hi = (1.0 - 2.0 * pad_uv) / max(max_ext, 1e-12)
        s_lo = s_hi
        pos_best = _try_shelf(s_lo)
        while pos_best is None and s_lo > 1e-12:
            s_hi = s_lo
            s_lo *= 0.5
            pos_best = _try_shelf(s_lo)
        if pos_best is not None:
            for _ in range(16):
                mid = 0.5 * (s_lo + s_hi)
                cand = _try_shelf(mid)
                if cand is not None:
                    pos_best = cand
                    s_lo = mid
                else:
                    s_hi = mid
        s_fb = s_lo
        if pos_best is not None:
            for g in range(nG):
                ox, oy = pos_best[g]
                for m in groups[g]:
                    m.uv_corners = m.uv_corners * s_fb + np.array([ox, oy], dtype=np.float64)[None, None, :]
        best_scale = s_fb
    else:
        inv_g = 1.0 / float(grid_res)
        off = pad_cells + 1
        for g in range(nG):
            px, py, rot_idx, mn0 = best_place[g]
            grp_s = group_rep_uvs[g] * best_scale
            ext0 = grp_s.reshape(-1, 2).max(axis=0) - mn0
            # mask width in cells exactly as built in _try_pack_at_scale (incl. both pads + 1-cell margin)
            w0 = int(math.ceil(ext0[0])) + 2 + 2 * pad_cells
            h0 = int(math.ceil(ext0[1])) + 2 + 2 * pad_cells
            for m in groups[g]:
                uv_l = m.uv_corners * best_scale - mn0[None, None, :] + off  # mask space, cells
                # exact continuous counterpart of np.rot90(mask, k): k=1 (x, y) -> (y, w0 - x); k=2 -> (w0 - x, h0 - y);
                # k=3 -> (h0 - y, x)
                if rot_idx == 1:
                    uv_l = np.stack([uv_l[:, :, 1], w0 - uv_l[:, :, 0]], axis=-1)
                elif rot_idx == 2:
                    uv_l = np.stack([w0 - uv_l[:, :, 0], h0 - uv_l[:, :, 1]], axis=-1)
                elif rot_idx == 3:
                    uv_l = np.stack([h0 - uv_l[:, :, 1], uv_l[:, :, 0]], axis=-1)
                m.uv_corners = (uv_l + np.array([px, py], dtype=np.float64)[None, None, :]) * inv_g

    return best_scale, kind


def pack_folded_charts(
    charts: list[ChartUV],
    atlas_res: int = 1024,
    padding_px: int = 4,
    F: np.ndarray | None = None,
    packer: str = "auto",
    fold_offset_u: bool = False,
    pack_grid_res: int = 192,
    pack_rotations: int = 2,
    pad_cells_override: int | None = None,
) -> dict[str, Any]:
    """Pack unique fold groups into [0, 1]^2 at exact uniform texel density and apply transforms to all charts.

    `packer="auto"` (default) = our deterministic bitmask packer, shelf as the last resort (FYM-U3 F2): the old
    ladder admitted xatlas only when two unseeded multithreaded xatlas runs agreed, which made the packer choice
    (and pack %, gap, PSNR) a coin flip per run. xatlas (exact-polygon brute-force packer, exact uniform scale
    across groups) is still available as an explicit `packer="xatlas"`; it is NOT reproducible run to run.
    The result records `packer` (the one used) and `packer_requested`.

    FYM-U4 knobs (defaults = the old behaviour, byte-identical): `pack_grid_res` = bitmask grid side (192; a finer
    grid wastes less space between islands, the padding stays >= `padding_px` because the result is verified),
    `pack_rotations` = 2 (0/90 deg) or 4 (0/90/180/270), `pad_cells_override` = dilation in grid cells (default
    ceil(padding_px * grid / atlas_res)).
    """
    if not charts:
        return {"uv_corners": np.zeros((0, 3, 2)), "uniform_scale": 1.0, "n_groups": 0}

    nG = max(c.fold_group_id for c in charts) + 1
    groups: list[list[ChartUV]] = [[] for _ in range(nG)]
    for c in charts:
        groups[c.fold_group_id].append(c)

    # Rotate each group together by the min-area-bbox angle of its combined UV silhouette!
    group_rep_uvs: list[np.ndarray] = []
    for g in range(nG):
        members = groups[g]
        all_uv = np.vstack([m.uv_corners for m in members])
        ang = _min_area_bbox_angle(all_uv.reshape(-1, 2))
        rot_all = _rotate_2d(all_uv, ang)
        mn = rot_all.reshape(-1, 2).min(axis=0)
        for m in members:
            m.uv_corners = _rotate_2d(m.uv_corners, ang) - mn[None, None, :]
        group_rep_uvs.append(np.vstack([m.uv_corners for m in members]))

    # Packer ladder (FYM-U2): every candidate layout is VERIFIED (global overlap raster + chart gap) when `F` is
    # given; the first verified one wins. auto = bitmask -> shelf (deterministic; no xatlas race, FYM-U3 F2).
    backup = [c.uv_corners.copy() for c in charts]
    order = {"auto": ("bitmask", "shelf"), "xatlas": ("xatlas",), "bitmask": ("bitmask",), "shelf": ("shelf",)}[packer]
    best_scale = 1.0
    used = "none"
    check: dict[str, Any] = {}
    for attempt in order:
        for c, b in zip(charts, backup):
            c.uv_corners = b.copy()
        ok = False
        try:
            if attempt == "xatlas":
                ok = _pack_groups_with_xatlas(groups, group_rep_uvs, atlas_res=atlas_res, padding_px=padding_px)
                best_scale = 1.0
                kind = "xatlas"
            else:
                best_scale, kind = _pack_bitmask_or_shelf(
                    charts, groups, group_rep_uvs, nG, atlas_res, padding_px, allow_bitmask=(attempt == "bitmask"),
                    pack_grid_res=pack_grid_res, pack_rotations=pack_rotations, pad_cells_override=pad_cells_override,
                )
                ok = (kind == attempt) or packer != "auto" or attempt == "shelf"
        except Exception:
            ok = False
        if not ok:
            continue
        used = kind
        if F is None:
            break
        check = verify_packed_layout(F, charts, atlas_res, padding_px)
        if check["ok"]:
            break
    packed_ok = used == "xatlas"

    # Assemble global (M, 3, 2) UV corners
    M = sum(len(c.face_ids) for c in charts)
    uv_all = np.zeros((M, 3, 2), dtype=np.float64)
    face_group = np.zeros(M, dtype=np.int64)
    face_fold_mirrored = np.zeros(M, dtype=bool)
    for c in charts:
        uv_all[c.face_ids] = c.uv_corners
        face_group[c.face_ids] = c.fold_group_id
        # a mirrored COPY = a folded (non-canonical) chart whose stack member is a mirror image of the canonical one
        if c.fold_mirrored and c.fold_role.startswith("folded"):
            face_fold_mirrored[c.face_ids] = True
    uv_export = uv_all.copy()
    if fold_offset_u:
        uv_export[face_fold_mirrored, :, 0] += 1.0  # mirrored copies move one UV tile to the right (export layout)

    return {
        "uv_corners": uv_all,
        "uv_corners_export": uv_export,
        "face_fold_mirrored": face_fold_mirrored,
        "face_group": face_group,
        "uniform_scale": float(best_scale),
        "n_groups": nG,
        "packer": used,
        "packer_requested": packer,
        "pack_check": check,
    }


# ---------------------------------------------------------------- unified UV evaluator (Ours / Smart UV / xatlas)

def detect_uv_seams_and_charts(
    F: np.ndarray,
    uv_corners: np.ndarray,
    topo: dict[str, Any],
    uv_tol: float = 1e-4,
    sign_rule: bool = True,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Infer exact UV seam edges and UV-connected charts purely from (F, uv_corners) for any method."""
    M = len(F)
    E = len(topo["edges"])
    ii = topo["interior_idx"]
    f0 = topo["interior_f0"]
    f1 = topo["interior_f1"]
    edges = topo["edges"]

    # Precompute signed 2D triangle area so mirrored fold lines (where UVs touch continuously
    # across the symmetry axis but UV winding reverses sign!) are properly detected as UV seams!
    du1 = uv_corners[:, 1, 0] - uv_corners[:, 0, 0]
    dv1 = uv_corners[:, 1, 1] - uv_corners[:, 0, 1]
    du2 = uv_corners[:, 2, 0] - uv_corners[:, 0, 0]
    dv2 = uv_corners[:, 2, 1] - uv_corners[:, 0, 1]
    a2_s = 0.5 * (du1 * dv2 - dv1 * du2)

    seam = np.zeros(E, dtype=bool)
    # Boundary edges are open mesh borders (not interior cuts), keep seam purely for interior cuts
    if len(ii) > 0:
        for k in range(len(ii)):
            e = int(ii[k])
            va, vb = int(edges[e, 0]), int(edges[e, 1])
            fa, fb = int(f0[k]), int(f1[k])
            if sign_rule and a2_s[fa] * a2_s[fb] < 0.0:
                seam[e] = True
                continue
            t0 = F[fa]
            t1 = F[fb]
            ia0 = 0 if t0[0] == va else (1 if t0[1] == va else 2)
            ib0 = 0 if t0[0] == vb else (1 if t0[1] == vb else 2)
            ia1 = 0 if t1[0] == va else (1 if t1[1] == va else 2)
            ib1 = 0 if t1[0] == vb else (1 if t1[1] == vb else 2)
            da = np.linalg.norm(uv_corners[fa, ia0] - uv_corners[fb, ia1])
            db = np.linalg.norm(uv_corners[fa, ib0] - uv_corners[fb, ib1])
            if da > uv_tol or db > uv_tol:
                seam[e] = True

    # Connected charts across non-seam interior edges
    keep = ~seam[ii]
    if np.any(keep):
        r = np.concatenate([f0[keep], f1[keep]])
        c = np.concatenate([f1[keep], f0[keep]])
        nc, clab = connected_components(coo_matrix((np.ones(len(r), dtype=np.int8), (r, c)), shape=(M, M)), directed=False)
    else:
        nc, clab = M, np.arange(M, dtype=np.int64)
    return seam, clab.astype(np.int64), int(nc)


def evaluate_uv_layout(
    V: np.ndarray,
    F: np.ndarray,
    uv_corners: np.ndarray,
    topo: dict[str, Any],
    face_vis: np.ndarray,
    color_edge_mask: np.ndarray | None = None,
    face_fold_group: np.ndarray | None = None,
    overlap_res: int = 1024,
    face_chart: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute the complete unified quality metric suite for any UV layout (Ours, Smart UV, xatlas)."""
    M = len(F)
    _, fa = face_normals_areas(V, F)
    tot_3d = max(float(fa.sum()), 1e-18)
    sqrt_3d = math.sqrt(tot_3d)
    elen = edge_lengths(V, topo["edges"])
    ii = topo["interior_idx"]
    f0 = topo["interior_f0"]
    f1 = topo["interior_f1"]

    seam_mask, chart_lab, n_charts = detect_uv_seams_and_charts(F, uv_corners, topo)

    # Visibility per edge
    edge_vis = np.zeros(len(topo["edges"]), dtype=np.float64)
    if len(ii) > 0:
        edge_vis[ii] = 0.5 * (face_vis[f0] + face_vis[f1])

    seam_len = float(elen[seam_mask].sum())
    vis_seam_len = float((elen[seam_mask] * edge_vis[seam_mask]).sum())
    vis_seam_high = float(elen[seam_mask & (edge_vis > 0.35)].sum())
    col_seam_len = float(elen[seam_mask & color_edge_mask].sum()) if color_edge_mask is not None else 0.0

    # Per-chart distortion (handle mirrored charts cleanly by taking abs signed area per chart)
    angle_all = np.ones(M, dtype=np.float64)
    area_all = np.ones(M, dtype=np.float64)
    a2_abs = np.zeros(M, dtype=np.float64)
    flip_w_sum = 0.0
    chart_angle_means = []
    chart_area_means = []

    # Global per-face texel density = sqrt(|area_2d| / area_3d)
    du1 = uv_corners[:, 1, 0] - uv_corners[:, 0, 0]
    dv1 = uv_corners[:, 1, 1] - uv_corners[:, 0, 1]
    du2 = uv_corners[:, 2, 0] - uv_corners[:, 0, 0]
    dv2 = uv_corners[:, 2, 1] - uv_corners[:, 0, 1]
    a2_signed_all = 0.5 * (du1 * dv2 - dv1 * du2)
    a2_abs = np.abs(a2_signed_all)

    for cid in range(n_charts):
        fids = np.nonzero(chart_lab == cid)[0]
        if len(fids) == 0:
            continue
        uvc = uv_corners[fids].copy()
        # Allow a whole chart to be intentionally mirrored (negative total signed UV area) without flagging all faces flipped
        if float(a2_signed_all[fids].sum()) < 0.0:
            uvc[:, :, 0] = -uvc[:, :, 0]
        d = triangle_uv_distortion(V, F[fids], uvc)
        angle_all[fids] = d["angle_dist"]
        area_all[fids] = d["area_dist"]
        flip_w_sum += d["flip_frac"] * float(fa[fids].sum())
        if float(fa[fids].sum()) >= 0.002 * tot_3d:
            chart_angle_means.append(d["angle_dist_mean"])
            chart_area_means.append(float(np.average(np.minimum(d["area_dist"], 50.0), weights=np.maximum(fa[fids], 1e-18))))

    # Global area distortion relative to global mean texel density (catches inconsistent island scaling!)
    tot_2d_sum = float(a2_abs.sum())
    glob_scale = tot_2d_sum / tot_3d
    local_scale = a2_abs / np.maximum(fa, 1e-18)
    ratio_g = local_scale / max(glob_scale, 1e-18)
    area_dist_global = np.clip(np.maximum(ratio_g, 1.0 / np.maximum(ratio_g, 1e-6)), 1.0, 100.0)

    # Texel density CV (std / mean of sqrt(local_scale))
    td = np.sqrt(np.maximum(local_scale, 0.0))
    td_mean = float(np.average(td, weights=fa))
    td_std = float(np.sqrt(np.average((td - td_mean) ** 2, weights=fa)))
    td_cv = td_std / max(td_mean, 1e-18)

    w = fa / tot_3d
    def w_pct(arr: np.ndarray, q: float) -> float:
        o = np.argsort(arr)
        cdf = np.cumsum(w[o])
        idx = int(np.searchsorted(cdf, q))
        return float(arr[o[min(idx, M - 1)]])

    # FYM-U2 (A1/A11): overlap and reuse are MEASURED by one global rasterisation (pixel-centre sampling at
    # `overlap_res`), identically for every arm. A texel covered by two faces that are not UV-adjacent is an
    # overlap; it is "intended" only for faces of the same fold group in different charts (declared stacks).
    ov_chart = chart_lab if face_chart is None else face_chart
    ov = measure_uv_overlap(F, uv_corners, overlap_res, chart_lab=ov_chart, face_group=face_fold_group)
    n_groups = int(face_fold_group.max()) + 1 if (face_fold_group is not None and M > 0) else int(n_charts)
    pack_eff = float(ov["occupied_texels"]) / float(overlap_res * overlap_res)
    unintended_overlap_pct = float(ov["unintended_pct"])
    reuse_factor = float(ov["reuse_measured"])

    # Exact continuous reuse (sum of face UV areas / area of one member per stack) is kept only as a cross-check.
    reuse_area = None
    if face_fold_group is not None:
        uniq_2d = 0.0
        for g in range(n_groups):
            fids = np.nonzero(face_fold_group == g)[0]
            if len(fids) == 0:
                continue
            per_chart = [float(a2_abs[fids[chart_lab[fids] == sc]].sum()) for sc in np.unique(chart_lab[fids])]
            uniq_2d += max(per_chart)
        reuse_area = float(tot_2d_sum / max(uniq_2d, 1e-18))

    # A12: flips by the STRICT rule (UV-continuous neighbours with opposite signed area). Regions = the declared
    # unwrap charts when `face_chart` is given, otherwise the positional UV charts.
    # no declared charts (baselines): positional UV-continuity only, so a fold-over stays inside its chart as a flip
    region = detect_uv_seams_and_charts(F, uv_corners, topo, sign_rule=False)[1] if face_chart is None else face_chart
    flipped_strict = strict_flipped_faces(uv_corners, region)
    n_flipped_strict = int(flipped_strict.sum())

    # A5: the padding guarantee as measured on any arm: smallest distance between texels of two different UV islands
    isl_lab, n_islands = uv_islands(F, uv_corners)
    if face_fold_group is not None:  # a declared fold stack is one label
        cnt = np.zeros(int(face_fold_group.max()) + 1, dtype=np.int64)
        for g_ in np.unique(face_fold_group):
            cnt[g_] = len(np.unique(isl_lab[face_fold_group == g_]))
        isl_lab = np.where(cnt[face_fold_group] > 1, int(isl_lab.max()) + 1 + face_fold_group, isl_lab)
    gap_info = min_chart_gap_px(uv_corners, isl_lab, overlap_res, max_gap=16)

    # Effective texel area per 3D surface area = tot_2d_sum (larger = higher resolution texels on the mesh!)
    # Notice: effective_uv_util = tot_2d_sum = pack_eff * reuse_factor!
    return {
        "n_charts": int(n_charts),
        "n_unique_groups": int(n_groups),
        "seam_len_norm": round(seam_len / sqrt_3d, 4),
        "vis_seam_len_norm": round(vis_seam_len / sqrt_3d, 4),
        "vis_seam_share_pct": round(100.0 * vis_seam_high / max(seam_len, 1e-12), 1),
        "color_seam_share_pct": round(100.0 * col_seam_len / max(seam_len, 1e-12), 1),
        "angle_dist_mean": round(float(np.sum(w * np.minimum(angle_all, 50.0))), 4),
        "angle_dist_p95": round(w_pct(angle_all, 0.95), 4),
        "angle_dist_worst_chart": round(float(max(chart_angle_means)) if chart_angle_means else 1.0, 4),
        "area_dist_mean": round(float(np.sum(w * np.minimum(area_dist_global, 50.0))), 4),
        "area_dist_p95": round(w_pct(area_dist_global, 0.95), 4),
        "area_dist_worst_chart": round(float(max(chart_area_means)) if chart_area_means else 1.0, 4),
        "td_cv": round(td_cv, 4),
        "flip_pct": round(100.0 * flip_w_sum / tot_3d, 3),
        "pack_eff_pct": round(100.0 * pack_eff, 2),
        "unintended_overlap_pct": round(unintended_overlap_pct, 3),
        "overlap_res": int(overlap_res),
        "overlap_texels": int(ov["unintended_texels"]),
        "overlap_same_chart_texels": int(ov["unintended_same_chart_texels"]),
        "overlap_cross_chart_texels": int(ov["unintended_cross_chart_texels"]),
        "intended_stack_texels": int(ov["intended_texels"]),
        "out_of_range_faces": int(ov["out_of_range_faces"]),
        "n_uv_islands": int(n_islands),
        "min_island_gap_px": float(gap_info["min_gap_px"]),
        "n_flipped_faces_strict": n_flipped_strict,
        "flip_strict_pct": round(100.0 * float(fa[flipped_strict].sum()) / tot_3d, 4),
        "reuse_factor": float(reuse_factor),  # raw measured value (FYM-U3 F6): never rounded, 1.0001 must stay visible
        "reuse_factor_area": None if reuse_area is None else float(reuse_area),
        "effective_uv_util_pct": round(100.0 * pack_eff * reuse_factor, 2),
        "seam_mask": seam_mask,
        "chart_lab": chart_lab,
        "faces_unintended_overlap": ov["faces_unintended"],
        "faces_flipped_strict": flipped_strict,
    }
