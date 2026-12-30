"""Step 1: Partial geometric structure detector with confidence scores.

Imports and extends the detectors from `scripts/spikes/structure/` (and optionally
`scripts/spikes/rings/`) to label partial structure on ANY mesh — without requiring
the whole object to be explained:
  - planar regions (with interior/boundary split, 2D corners/arcs, plane-plane lines, 3-plane corners)
  - cylinder / cone / sphere patches (component-level + sub-component smooth patches + fillets)
  - extrusion and revolution terms (component-level + partial revolution normal-axis detector)
  - global symmetry planes (strict fidelity + clip-mirror self-consistency gate)
  - congruent repeated parts (visibility-aware + strict rigid-congruence gate)
  - sharp feature curves classified by what they bound (plane-plane, plane-cylinder, fillet-seam, silhouette-rim)
  - rim circles and circular arcs
  - optional landmark rings probe (via `scripts/spikes/rings/` when explicitly requested)
"""
from __future__ import annotations

import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

REPO_ROOT = Path(__file__).resolve().parents[3]
STRUCT_DIR = REPO_ROOT / "scripts/spikes/structure"
if str(STRUCT_DIR) not in sys.path:
    sys.path.insert(0, str(STRUCT_DIR))

from common import bilateral_denoise, plane_frame, poly_length, walk_cycles  # noqa: E402
from curve_terms import fit_circle, fit_line  # noqa: E402
from emit_mesh import _dp_simplify_closed, _ensure_ccw, _signed_area_2d, analyze_profile_2d  # noqa: E402
from pipeline import closest_point_to_lines, directed_boundary_loops  # noqa: E402
import widened as W  # noqa: E402

from mesh_io import (  # noqa: E402
    bbox_diag,
    build_edge_adjacency,
    clip_mesh_halfspace,
    connected_face_components,
    face_normals_areas,
    median_edge_len,
    mirror_and_weld_half,
)
from metrics import exact_points_to_mesh_dist  # noqa: E402

SEED = 1234


# ---------------------------------------------------------------- helpers

def _fit_plane_weighted(pts: np.ndarray, weights: np.ndarray, ref_n: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Area/weight-weighted plane fit -> (c, n, singular_values)."""
    w = np.maximum(weights, 1e-18)
    w_sum = float(w.sum())
    c = (pts * w[:, None]).sum(axis=0) / w_sum
    X = (pts - c) * np.sqrt(w / w_sum)[:, None]
    _, s, vt = np.linalg.svd(X, full_matrices=False)
    n = vt[2]
    n = n / max(float(np.linalg.norm(n)), 1e-12)
    if ref_n is not None and float(n @ ref_n) < 0.0:
        n = -n
    return c, n, s


def _plane_plane_line(c1: np.ndarray, n1: np.ndarray, c2: np.ndarray, n2: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Exact intersection line (p0, dir_unit) of two non-parallel planes."""
    d = np.cross(n1, n2)
    dn = float(np.linalg.norm(d))
    if dn < 0.12:  # < ~7 deg between planes
        return None
    d = d / dn
    A = np.vstack([n1, n2, d])
    b = np.array([float(n1 @ c1), float(n2 @ c2), float(d @ (0.5 * (c1 + c2)))], dtype=np.float64)
    try:
        p0 = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return None
    return p0, d


def _three_plane_corner(
    c1: np.ndarray, n1: np.ndarray, c2: np.ndarray, n2: np.ndarray, c3: np.ndarray, n3: np.ndarray
) -> np.ndarray | None:
    A = np.vstack([n1, n2, n3])
    if abs(float(np.linalg.det(A))) < 0.15:
        return None
    b = np.array([float(n1 @ c1), float(n2 @ c2), float(n3 @ c3)], dtype=np.float64)
    try:
        return np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return None


def _detect_loop_corners_2d(poly2: np.ndarray, turn_deg: float = 24.0) -> list[int]:
    """Identify sharp corner indices on a closed 2D polygon using multi-step tangent turn."""
    n = len(poly2)
    if n < 3:
        return []
    if n <= 6:
        return list(range(n))
    # Compute step size so noisy micro-edges don't create fake turns
    seg = np.linalg.norm(np.roll(poly2, -1, axis=0) - poly2, axis=1)
    perim = float(seg.sum())
    if perim <= 1e-12:
        return []
    win = max(1, min(4, int(round(n * 0.015))))
    cos_thr = math.cos(math.radians(turn_deg))
    turns = np.zeros(n, dtype=np.float64)
    for i in range(n):
        p_prev = poly2[(i - win) % n]
        p_cur = poly2[i]
        p_next = poly2[(i + win) % n]
        v1 = p_cur - p_prev
        v2 = p_next - p_cur
        l1, l2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if l1 > 1e-12 and l2 > 1e-12:
            c = max(-1.0, min(1.0, float(np.dot(v1, v2) / (l1 * l2))))
            if c < cos_thr:
                turns[i] = math.acos(c)
    # Local non-maximum suppression within window
    corners: list[int] = []
    for i in range(n):
        if turns[i] <= 0.0:
            continue
        is_max = True
        for k in range(-win, win + 1):
            if k == 0:
                continue
            j = (i + k) % n
            if turns[j] > turns[i] or (turns[j] == turns[i] and j < i):
                is_max = False
                break
        if is_max:
            corners.append(i)
    return corners


def _angular_sector_coverage(theta: np.ndarray, n_sectors: int = 16) -> int:
    if len(theta) == 0:
        return 0
    sec = np.floor((theta + math.pi) / (2.0 * math.pi) * n_sectors).astype(int) % n_sectors
    return int(len(np.unique(sec)))


def _angular_span_rad(theta: np.ndarray) -> float:
    """Smallest covering arc span (radians in [0, 2*pi]) of angles `theta` on S^1."""
    if len(theta) < 2:
        return 0.0
    ang = np.sort((theta + 2.0 * math.pi) % (2.0 * math.pi))
    gaps = np.diff(ang)
    wrap_gap = (2.0 * math.pi - ang[-1]) + ang[0]
    max_gap = max(float(gaps.max()), float(wrap_gap))
    return max(0.0, 2.0 * math.pi - max_gap)


# ---------------------------------------------------------------- 1. Planar regions

def detect_planar_regions(
    V_raw: np.ndarray,
    F: np.ndarray,
    V_seg: np.ndarray,
    fn_raw: np.ndarray,
    fn_seg: np.ndarray,
    area: np.ndarray,
    fa: np.ndarray,
    fb: np.ndarray,
    diag: float,
    h: float,
    is_noisy: bool,
) -> list[dict[str, Any]]:
    """Detect confident planar patches on clean OR noisy meshes, rejecting organic curvature."""
    nf = len(F)
    tot_area = float(area.sum())
    if nf < 4 or tot_area <= 1e-18:
        return []

    adj_deg = 5.5 if is_noisy else 3.5
    cos_adj = math.cos(math.radians(adj_deg))
    cos_smooth_strip = math.cos(math.radians(22.0))
    edge_dots = np.clip(np.einsum("ij,ij->i", fn_seg[fa], fn_seg[fb]), -1.0, 1.0)
    ok = edge_dots >= cos_adj
    G = coo_matrix((np.ones(int(ok.sum()), dtype=np.int8), (fa[ok], fb[ok])), shape=(nf, nf))
    n_cc, lab = connected_components(G, directed=False)

    # Precompute edge lengths for smooth-boundary strip check (prevents faceted cylinder strips becoming planes!)
    _, _, _, int_e, _ = build_edge_adjacency(F)
    edge_lens = np.linalg.norm(V_raw[int_e[:, 1]] - V_raw[int_e[:, 0]], axis=1) if len(int_e) > 0 else np.zeros(0)

    min_faces = 24 if is_noisy else 4
    min_area_rel = 0.008 if is_noisy else 0.0012
    plane_tol = max(0.0045 * diag, 1.5 * h) if is_noisy else max(0.0020 * diag, 0.5 * h)
    max_flat_ratio = 0.032 if is_noisy else 0.018
    max_norm_deg = 7.0 if is_noisy else 3.5

    # Build fast face->incident interior edge index list for boundary check & pinhole absorption
    f_adj_e: list[list[int]] = [[] for _ in range(nf)]
    for ei, (a_i, b_i) in enumerate(zip(fa, fb)):
        f_adj_e[int(a_i)].append(ei)
        f_adj_e[int(b_i)].append(ei)

    cen_raw = V_raw[F].mean(axis=1)
    if is_noisy:
        # On noisy/voxel-rounded meshes, single-link normal adjacency leaks right over rounded fillets!
        # Instead, grow planar patches from low-curvature faces constrained to a tight normal cone around the seed normal.
        # Compute local normal roughness (max angle to neighbors) to pick flat interior seeds first.
        f_max_ang = np.zeros(nf, dtype=np.float64)
        ang_e = np.degrees(np.arccos(edge_dots))
        np.maximum.at(f_max_ang, fa, ang_e)
        np.maximum.at(f_max_ang, fb, ang_e)
        # Neighbor list per face
        f_nbrs: list[list[int]] = [[] for _ in range(nf)]
        for a_i, b_i in zip(fa, fb):
            ia, ib = int(a_i), int(b_i)
            f_nbrs[ia].append(ib)
            f_nbrs[ib].append(ia)
        # Seed order: flattest faces first (max neighbor denoised dihedral < 5.0 deg)
        flat_cands = np.nonzero(f_max_ang < 5.0)[0]
        seed_order = flat_cands[np.argsort(f_max_ang[flat_cands], kind="mergesort")]
        visited = np.zeros(nf, dtype=bool)
        cos_cone = math.cos(math.radians(8.5))
        groups = []
        for s0 in seed_order:
            s0 = int(s0)
            if visited[s0]:
                continue
            n_seed = fn_seg[s0].copy()
            c_seed = cen_raw[s0].copy()
            visited[s0] = True
            queue = [s0]
            patch = [s0]
            head = 0
            while head < len(queue):
                cur = queue[head]
                head += 1
                for nb in f_nbrs[cur]:
                    if visited[nb]:
                        continue
                    if float(fn_seg[nb] @ n_seed) >= cos_cone and abs(float((cen_raw[nb] - c_seed) @ n_seed)) <= 1.25 * plane_tol:
                        visited[nb] = True
                        queue.append(nb)
                        patch.append(nb)
                        # Refine seed plane once patch stabilizes at 32 & 128 faces
                        if len(patch) in (32, 128):
                            p_arr = np.asarray(patch, dtype=np.int64)
                            w_p = area[p_arr]
                            c_seed, n_seed, _ = _fit_plane_weighted(cen_raw[p_arr], w_p, ref_n=n_seed)
            if len(patch) >= min_faces:
                groups.append(np.asarray(patch, dtype=np.int64))
    else:
        # Clean mesh: exact single-link coplanar connected components in O(F)
        order = np.argsort(lab, kind="mergesort")
        sorted_lab = lab[order]
        split_pts = np.nonzero(np.diff(sorted_lab))[0] + 1
        groups = np.split(order, split_pts)

    # First pass: select confident planar seed patches (rejecting faceted cylinder/curved strips)
    seed_patches: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []  # (fids, c, n)
    for fids in groups:
        if len(fids) < min_faces:
            continue
        ar = float(area[fids].sum())
        ar_rel = ar / tot_area
        if ar_rel < min_area_rel:
            if is_noisy or len(fids) < 12 or ar_rel < 0.0004:
                continue

        # Reject faceted strips of curved surfaces (e.g., 48-gon cylinder side quads meet at 7.5 deg smooth edges!)
        if not is_noisy and ar_rel < 0.04:
            fset = set(int(x) for x in fids)
            bnd_len_tot = 0.0
            bnd_len_smooth = 0.0
            for fi in fids:
                for ei in f_adj_e[int(fi)]:
                    other = int(fb[ei]) if int(fa[ei]) == int(fi) else int(fa[ei])
                    if other not in fset:
                        el = float(edge_lens[ei])
                        bnd_len_tot += el
                        if float(edge_dots[ei]) >= cos_smooth_strip:
                            bnd_len_smooth += el
            if bnd_len_tot > 1e-12 and (bnd_len_smooth / bnd_len_tot) >= 0.35:
                continue

        w = area[fids]
        avg_n = (fn_seg[fids] * w[:, None]).sum(axis=0)
        nl = float(np.linalg.norm(avg_n))
        if nl < 1e-9:
            continue
        avg_n /= nl

        uv = np.unique(F[fids])
        V_patch = V_raw[uv]
        c, n, _ = _fit_plane_weighted(cen_raw[fids], w, ref_n=avg_n)
        _, sv_v, _ = np.linalg.svd(V_patch - V_patch.mean(axis=0), full_matrices=False)
        if sv_v[1] <= 1e-12:
            continue
        flat_ratio = float(sv_v[2] / sv_v[1])
        if flat_ratio > max_flat_ratio:
            continue

        v_dist = np.abs((V_patch - c) @ n)
        res_p95 = float(np.percentile(v_dist, 95))
        res_p99 = float(np.percentile(v_dist, 99))
        if res_p95 > plane_tol or res_p99 > 2.2 * plane_tol:
            continue

        n_check = fn_seg[fids] if is_noisy else fn_raw[fids]
        dots = np.clip(np.abs(n_check @ n), 0.0, 1.0)
        ang_mean = float(np.degrees(np.arccos(dots)).mean())
        if ang_mean > max_norm_deg:
            continue

        if is_noisy and len(V_patch) >= 20:
            # Ensure patch spans >= 0.04 * diag in both planar axes (rejects thin noisy bevel strips)
            u_tmp, v_tmp = plane_frame(n)
            ext_u = float(np.ptp((V_patch - c) @ u_tmp))
            ext_v = float(np.ptp((V_patch - c) @ v_tmp))
            if min(ext_u, ext_v) < 0.04 * diag:
                continue

        seed_patches.append((fids.copy(), c, n))

    # Merge adjacent coplanar seed patches & absorb noise-perturbed unassigned faces lying cleanly on a seed plane
    face_owner = np.full(nf, -1, dtype=np.int32)
    seed_planes: list[tuple[np.ndarray, np.ndarray]] = []
    # Sort seeds largest first so big planes win tie-breaks during absorption
    seed_patches.sort(key=lambda x: -float(area[x[0]].sum()))
    for fids, c, n in seed_patches:
        pid = len(seed_planes)
        seed_planes.append((c, n))
        face_owner[fids] = pid

    if seed_planes:
        # Merge adjacent coplanar seeds (same plane within tol and normal within 4 deg)
        cos_merge = math.cos(math.radians(4.0))
        parent = list(range(len(seed_planes)))
        def find_p(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for ei in range(len(fa)):
            p1, p2 = int(face_owner[fa[ei]]), int(face_owner[fb[ei]])
            if p1 >= 0 and p2 >= 0 and p1 != p2:
                r1, r2 = find_p(p1), find_p(p2)
                if r1 != r2:
                    c1, n1 = seed_planes[r1]
                    c2, n2 = seed_planes[r2]
                    if float(n1 @ n2) >= cos_merge and abs(float((c2 - c1) @ n1)) <= plane_tol:
                        if r1 < r2:
                            parent[r2] = r1
                        else:
                            parent[r1] = r2
        for fi in range(nf):
            if face_owner[fi] >= 0:
                face_owner[fi] = find_p(int(face_owner[fi]))

        # Absorb adjacent unassigned faces (noise pinholes inside flat faces) in up to 4 BFS passes
        cos_absorb = math.cos(math.radians(15.0))
        absorb_tol = 1.4 * plane_tol
        fn_abs = fn_seg if is_noisy else fn_raw
        for _ in range(4):
            updates: list[tuple[int, int]] = []
            for ei in range(len(fa)):
                a_i, b_i = int(fa[ei]), int(fb[ei])
                oa, ob = int(face_owner[a_i]), int(face_owner[b_i])
                if (oa >= 0) == (ob >= 0):
                    continue
                src_p, dst_f = (oa, b_i) if oa >= 0 else (ob, a_i)
                c_p, n_p = seed_planes[src_p]
                if float(fn_abs[dst_f] @ n_p) < cos_absorb:
                    continue
                v_dst = V_raw[F[dst_f]]
                if float(np.max(np.abs((v_dst - c_p) @ n_p))) <= absorb_tol:
                    updates.append((dst_f, src_p))
            if not updates:
                break
            for dst_f, src_p in updates:
                if face_owner[dst_f] < 0:
                    face_owner[dst_f] = src_p

    # Finalize planar regions from face_owner
    regions: list[dict[str, Any]] = []
    for pid in sorted(set(int(x) for x in face_owner if x >= 0)):
        fids = np.nonzero(face_owner == pid)[0]
        if len(fids) < min_faces:
            continue
        ar = float(area[fids].sum())
        ar_rel = ar / tot_area
        w = area[fids]
        avg_n = (fn_seg[fids] * w[:, None]).sum(axis=0)
        nl = float(np.linalg.norm(avg_n))
        if nl < 1e-9:
            continue
        avg_n /= nl
        uv = np.unique(F[fids])
        V_patch = V_raw[uv]
        c, n, _ = _fit_plane_weighted(cen_raw[fids], w, ref_n=avg_n)
        _, sv_v, _ = np.linalg.svd(V_patch - V_patch.mean(axis=0), full_matrices=False)
        flat_ratio = float(sv_v[2] / max(sv_v[1], 1e-12))
        v_dist = np.abs((V_patch - c) @ n)
        res_p95 = float(np.percentile(v_dist, 95))

        # Extract directed boundary loops
        rlab = np.zeros(nf, dtype=np.int8)
        rlab[fids] = 1
        raw_loops = directed_boundary_loops(F, rlab, 1)
        closed_loops = [cyc for cyc, closed in raw_loops if closed and len(cyc) >= 3]
        if not closed_loops:
            continue

        u, v = plane_frame(n)
        bnd_vset: set[int] = set()
        for cyc, _ in raw_loops:
            bnd_vset.update(int(x) for x in cyc)
        # Interior vertices = vertices of this patch NOT on its boundary loops
        interior_vids = [int(vi) for vi in uv if int(vi) not in bnd_vset]
        bnd_vids = sorted(bnd_vset)

        # Classify interior vs rim faces
        bnd_flag = np.zeros(len(V_raw), dtype=bool)
        if bnd_vids:
            bnd_flag[bnd_vids] = True
        f_has_bnd = bnd_flag[F[fids]].any(axis=1)
        interior_fids = fids[~f_has_bnd]
        rim_fids = fids[f_has_bnd]

        # Analyze each closed boundary loop in 2D via Douglas-Peucker simplification (prevents voxel staircase fake corners!)
        loop_infos = []
        for cyc in closed_loops:
            P3 = V_raw[cyc]
            p2 = np.column_stack([(P3 - c) @ u, (P3 - c) @ v])
            s_area = _signed_area_2d(p2)
            diam_l = float(np.linalg.norm(p2.max(axis=0) - p2.min(axis=0)))
            # Fast circle test on closed loop
            circ_fit = None
            if len(P3) >= 6:
                cm, cres = fit_circle(P3, arc=False)
                r_c = float(cm["r"])
                c_tol = max(0.006 * diag, 1.5 * h) if is_noisy else max(0.0025 * diag, 0.7 * h)
                c_tol = min(c_tol, 0.08 * r_c)
                if 2.0 * h <= r_c <= 0.8 * diag and float(np.percentile(cres, 90)) <= c_tol:
                    cen_c = np.asarray(cm["c"])
                    uc, vc = np.asarray(cm["u"]), np.asarray(cm["v"])
                    th = np.arctan2((P3 - cen_c) @ vc, (P3 - cen_c) @ uc)
                    if _angular_sector_coverage(th, 16) >= 13 and diam_l >= 1.5 * r_c:
                        circ_fit = {
                            "c": cm["c"], "n": cm["n"], "r": r_c, "u": cm["u"], "v": cm["v"],
                            "res_p90_rel": round(float(np.percentile(cres, 90)) / max(r_c, 1e-9), 5),
                        }
            # DP-simplified polygon for accurate true corner count & minimal triangulation count
            dp_tol = max(0.025 * max(diam_l, 1e-6), 2.5 * h) if is_noisy else max(0.012 * max(diam_l, 1e-6), 1.0 * h)
            dp_pts = _dp_simplify_closed(p2, tol=dp_tol, min_pts=3)
            # Only treat DP vertices with a genuine sharp turn >= 28 deg as lockable corners (map back to nearest loop vid)
            corner_vids = []
            if circ_fit is None and len(dp_pts) >= 3:
                kd = len(dp_pts)
                cos_c = math.cos(math.radians(28.0))
                for k_i in range(kd):
                    v1 = dp_pts[k_i] - dp_pts[(k_i - 1) % kd]
                    v2 = dp_pts[(k_i + 1) % kd] - dp_pts[k_i]
                    l1, l2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
                    if l1 > 1e-9 and l2 > 1e-9 and float(np.dot(v1, v2) / (l1 * l2)) < cos_c:
                        j_near = int(np.argmin(np.linalg.norm(p2 - dp_pts[k_i], axis=1)))
                        vid_k = int(cyc[j_near])
                        if vid_k not in corner_vids:
                            corner_vids.append(vid_k)
            loop_infos.append({
                "vids": [int(x) for x in cyc],
                "abs_area": abs(s_area),
                "is_hole": False,  # assigned below
                "corner_vids": corner_vids,
                "dp_n_verts": int(len(dp_pts)),
                "circle": circ_fit,
                "length": float(poly_length(P3, closed=True)),
            })

        loop_infos.sort(key=lambda x: -x["abs_area"])
        for li in loop_infos[1:]:
            if li["abs_area"] > 0.002 * loop_infos[0]["abs_area"]:
                li["is_hole"] = True

        # True minimal polygon vertex count (4 for rectangle -> 2 tris; 6 for L-shape -> 4 tris; 12 for circle -> 10 tris)
        min_verts = 0
        n_holes = 0
        for idx_l, li in enumerate(loop_infos):
            if idx_l > 0 and not li["is_hole"]:
                continue  # ignore tiny (< 0.2% area) noise pinholes inside flat faces
            if li["is_hole"]:
                n_holes += 1
            if li["circle"] is not None:
                min_verts += 12
            else:
                min_verts += max(3, min(16, len(li["corner_vids"]) or li["dp_n_verts"]))
        min_tris_est = max(1, min_verts - 2 + 2 * n_holes)

        conf = max(0.0, min(1.0, 1.0 - res_p95 / max(plane_tol, 1e-12) * 0.5 - flat_ratio / max_flat_ratio * 0.4))
        regions.append({
            "id": len(regions),
            "c": c.tolist(),
            "n": n.tolist(),
            "u": u.tolist(),
            "v": v.tolist(),
            "area": ar,
            "area_share": ar_rel,
            "n_faces": int(len(fids)),
            "fids": fids,
            "interior_fids": interior_fids,
            "rim_fids": rim_fids,
            "interior_vids": interior_vids,
            "boundary_vids": bnd_vids,
            "loops": loop_infos,
            "n_holes": n_holes,
            "min_tris_est": min_tris_est,
            "res_p95_rel": round(res_p95 / max(diag, 1e-9), 6),
            "flat_ratio": round(flat_ratio, 6),
            "confidence": round(conf, 4),
        })

    # Sort deterministically by area descending and renumber
    regions.sort(key=lambda r: (-r["area"], -r["n_faces"]))
    for idx, r in enumerate(regions):
        r["id"] = idx
    return regions


# ---------------------------------------------------------------- 2. Cylinders, cones, spheres, fillets, revolves

def _fit_cylinder_patch(
    X: np.ndarray,
    N: np.ndarray,
    V_pts: np.ndarray,
    diag: float,
    h: float,
    is_noisy: bool,
) -> dict[str, Any] | None:
    """Fit a circular cylinder to a smooth curved patch using normal-covariance axis + algebraic circle fit."""
    if len(X) < 12:
        return None
    # Cylinder normals lie in a plane perpendicular to the axis -> smallest eigenvector of N^T N
    cov = (N.T @ N) / len(N)
    evals, evecs = np.linalg.eigh(cov)
    if evals[1] <= 1e-12:
        return None
    axis_ratio = float(evals[0] / evals[1])
    if axis_ratio > (0.035 if is_noisy else 0.025):
        return None
    a = evecs[:, 0]
    a = a / max(float(np.linalg.norm(a)), 1e-12)

    # Project points perpendicular to axis and fit 2D circle
    u, v = plane_frame(a)
    pu = V_pts @ u
    pv = V_pts @ v
    A = np.column_stack([2.0 * pu, 2.0 * pv, np.ones(len(V_pts))])
    b = pu * pu + pv * pv
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cu, cv = float(sol[0]), float(sol[1])
    r2 = float(sol[2]) + cu * cu + cv * cv
    if r2 <= 0.0:
        return None
    r = math.sqrt(r2)
    if r < max(1.8 * h, 0.005 * diag) or r > 1.2 * diag:
        return None

    p0 = cu * u + cv * v
    D = V_pts - p0
    hh = D @ a
    h0, h1 = float(hh.min()), float(hh.max())
    length = h1 - h0
    if length < max(1.5 * h, 0.008 * diag):
        return None
    rad_vec = D - np.outer(hh, a)
    rho = np.linalg.norm(rad_vec, axis=1)
    res_p95 = float(np.percentile(np.abs(rho - r), 95))
    tol = min(0.008 * diag, max(0.005 * diag, 1.5 * h)) if is_noisy else min(0.004 * diag, max(0.0025 * diag, 0.75 * h))
    if res_p95 > tol or res_p95 > 0.05 * r:
        return None

    # Check angular span (reject near-flat strips & organic lumps masquerading as cylinders)
    th = np.arctan2((V_pts - p0) @ v, (V_pts - p0) @ u)
    span_rad = _angular_span_rad(th)
    span_deg = math.degrees(span_rad)
    if span_deg < (90.0 if is_noisy else 35.0):
        return None
    # Sagitta must exceed 4x residual
    sagitta = r * (1.0 - math.cos(min(span_rad, math.pi) * 0.5))
    if sagitta < 4.0 * max(res_p95, 1e-6 * diag):
        return None

    # Check face normal alignment with radial direction
    Dc = X - p0
    rc_vec = Dc - np.outer(Dc @ a, a)
    rc_len = np.linalg.norm(rc_vec, axis=1)
    valid = rc_len > 1e-9
    if valid.sum() < 8:
        return None
    r_hat = rc_vec[valid] / rc_len[valid, None]
    n_align = float(np.abs(np.einsum("ij,ij->i", r_hat, N[valid])).mean())
    if n_align < (0.94 if is_noisy else 0.965):
        return None

    # Center p0 at midpoint along axis
    p0_mid = p0 + 0.5 * (h0 + h1) * a
    hh_mid = (V_pts - p0_mid) @ a
    conf = max(0.0, min(1.0, 1.0 - res_p95 / max(tol, 1e-12) * 0.5 - (1.0 - n_align) * 3.0))
    return {
        "kind": "cylinder",
        "c": p0_mid.tolist(),
        "axis": a.tolist(),
        "u": u.tolist(),
        "v": v.tolist(),
        "r": float(r),
        "h0": float(hh_mid.min()),
        "h1": float(hh_mid.max()),
        "length": float(length),
        "span_deg": round(span_deg, 2),
        "full": span_deg >= 290.0,
        "res_p95_rel": round(res_p95 / max(diag, 1e-9), 6),
        "n_align": round(n_align, 4),
        "confidence": round(conf, 4),
    }


def _fit_cone_patch(
    X: np.ndarray,
    N: np.ndarray,
    V_pts: np.ndarray,
    diag: float,
    h: float,
    is_noisy: bool,
) -> dict[str, Any] | None:
    """Fit a circular cone / frustum to a smooth curved patch."""
    if len(X) < 16:
        return None
    # Normals of a cone lie in a plane `n . a = const` -> fit plane to unit normals N!
    N_mean = N.mean(axis=0)
    _, s, vt = np.linalg.svd(N - N_mean, full_matrices=False)
    if s[1] <= 1e-9 or (s[2] / s[1]) > (0.12 if is_noisy else 0.06):
        return None
    a = vt[2]
    a = a / max(float(np.linalg.norm(a)), 1e-12)
    # Normal angle to axis should be consistent and not 90 deg (cylinder) or 0 deg (plane)
    cos_na = np.abs(N @ a)
    c_med = float(np.median(cos_na))
    if c_med < 0.06 or c_med > 0.96:
        return None
    if float(np.percentile(np.abs(cos_na - c_med), 90)) > (0.09 if is_noisy else 0.045):
        return None

    # Refine axis point by normal-line moment
    p0, a = W._fit_revolve_axis(X, N, np.ones(len(X)), a)
    D = V_pts - p0
    hh = D @ a
    h0, h1 = float(hh.min()), float(hh.max())
    if h1 - h0 < max(1.5 * h, 0.008 * diag):
        return None
    u, v = plane_frame(a)
    rho = np.linalg.norm(D - np.outer(hh, a), axis=1)
    A = np.column_stack([hh, np.ones_like(hh)])
    al, be = np.linalg.lstsq(A, rho, rcond=None)[0]
    if abs(float(al)) < 0.05 or abs(float(al)) > 4.0:
        return None
    res = np.abs(rho - (al * hh + be)) / math.sqrt(1.0 + float(al) ** 2)
    res_p95 = float(np.percentile(res, 95))
    tol = min(0.008 * diag, max(0.005 * diag, 1.5 * h)) if is_noisy else min(0.004 * diag, max(0.0025 * diag, 0.75 * h))
    if res_p95 > tol:
        return None
    r0, r1 = float(al * h0 + be), float(al * h1 + be)
    if max(r0, r1) < max(2.0 * h, 0.008 * diag) or max(r0, r1) > 1.2 * diag:
        return None
    th = np.arctan2((V_pts - p0) @ v, (V_pts - p0) @ u)
    span_deg = math.degrees(_angular_span_rad(th))
    if span_deg < 60.0:
        return None
    conf = max(0.0, min(1.0, 1.0 - res_p95 / max(tol, 1e-12) * 0.6))
    return {
        "kind": "cone",
        "c": p0.tolist(),
        "axis": a.tolist(),
        "u": u.tolist(),
        "v": v.tolist(),
        "alpha": float(al),
        "beta": float(be),
        "r0": r0,
        "r1": r1,
        "r": float(0.5 * (max(r0, 0.0) + max(r1, 0.0))),
        "h0": h0,
        "h1": h1,
        "span_deg": round(span_deg, 2),
        "full": span_deg >= 290.0,
        "res_p95_rel": round(res_p95 / max(diag, 1e-9), 6),
        "confidence": round(conf, 4),
    }


def _fit_sphere_patch(
    X: np.ndarray,
    N: np.ndarray,
    V_pts: np.ndarray,
    diag: float,
    h: float,
    is_noisy: bool,
) -> dict[str, Any] | None:
    """Fit a sphere patch with strict radial + normal alignment + 2D angular coverage gates."""
    if len(X) < 20:
        return None
    A = np.column_stack([2.0 * V_pts, np.ones(len(V_pts))])
    b = np.sum(V_pts * V_pts, axis=1)
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    c = sol[:3]
    rs = np.linalg.norm(V_pts - c, axis=1)
    r = float(np.median(rs))
    if r < max(2.5 * h, 0.015 * diag) or r > 1.0 * diag:
        return None
    res_p95 = float(np.percentile(np.abs(rs - r), 95))
    tol = min(0.008 * diag, max(0.005 * diag, 1.5 * h)) if is_noisy else min(0.004 * diag, max(0.0025 * diag, 0.7 * h))
    if res_p95 > tol or res_p95 > 0.05 * r:
        return None

    # Normal alignment
    Dc = X - c
    dl = np.linalg.norm(Dc, axis=1)
    valid = dl > 1e-9
    if valid.sum() < 12:
        return None
    n_align = float(np.abs(np.einsum("ij,ij->i", Dc[valid] / dl[valid, None], N[valid])).mean())
    if n_align < (0.93 if is_noisy else 0.975):
        return None

    # Must span >= 40 deg in BOTH orthogonal directions on the sphere (rejects cylindrical strips & flat caps!)
    dirs = (V_pts - c) / np.maximum(rs, 1e-9)[:, None]
    _, s_d, _ = np.linalg.svd(dirs - dirs.mean(axis=0), full_matrices=False)
    if float(s_d[1]) < 0.25 * math.sqrt(len(dirs)):  # ~35+ deg spread in 2nd axis
        return None

    conf = max(0.0, min(1.0, 1.0 - res_p95 / max(tol, 1e-12) * 0.5 - (1.0 - n_align) * 4.0))
    return {
        "kind": "sphere",
        "c": c.tolist(),
        "r": float(r),
        "res_p95_rel": round(res_p95 / max(diag, 1e-9), 6),
        "n_align": round(n_align, 4),
        "confidence": round(conf, 4),
    }


def detect_partial_revolves(
    V: np.ndarray,
    F: np.ndarray,
    fn: np.ndarray,
    area: np.ndarray,
    unassigned_mask: np.ndarray,
    comp_labels: np.ndarray,
    diag: float,
    h: float,
    is_noisy: bool,
) -> list[dict[str, Any]]:
    """Detect partial or full revolved patches (e.g., wheel rim barrels, flanges, stepped collars)
    using the exact surface-of-revolution differential invariant `((x - p0) x n) . a == 0`."""
    tot_area = float(area.sum())
    if tot_area <= 1e-18 or not np.any(unassigned_mask):
        return []
    cen = V[F].mean(axis=1)
    _, fa, fb, _, _ = build_edge_adjacency(F)
    n_comps = int(comp_labels.max()) + 1 if len(comp_labels) else 0

    revolves: list[dict[str, Any]] = []
    used = ~unassigned_mask.copy()

    # Only inspect top 12 largest components (keeps multi-part assemblies fast)
    comp_areas = []
    for cid in range(n_comps):
        m = (comp_labels == cid) & (~used)
        if int(m.sum()) >= 36:
            ar = float(area[m].sum())
            if ar >= 0.015 * tot_area:
                comp_areas.append((ar, cid))
    comp_areas.sort(reverse=True)

    for _, cid in comp_areas[:12]:
        cmask = (comp_labels == cid) & (~used)
        fids_c = np.nonzero(cmask)[0]
        if len(fids_c) < 36:
            continue
        pts_c = cen[fids_c]
        w_c = area[fids_c]
        mean_c = (pts_c * w_c[:, None]).sum(axis=0) / max(float(w_c.sum()), 1e-12)
        _, _, vt = np.linalg.svd(pts_c - mean_c, full_matrices=False)
        cand_axes: list[np.ndarray] = []
        for ax in [vt[2], vt[0], vt[1], np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])]:
            ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
            if not any(abs(float(ax @ prev)) > 0.99 for prev in cand_axes):
                cand_axes.append(ax)

        best_rev = None
        for ax0 in cand_axes:
            p0, a = W._fit_revolve_axis(cen[fids_c], fn[fids_c], area[fids_c], ax0)
            D = cen[fids_c] - p0
            z = D @ a
            rad_v = D - np.outer(z, a)
            r = np.linalg.norm(rad_v, axis=1)
            # Surface of revolution invariant: normal intersects axis => |((x-p0) x n) . a| / r ≈ 0
            mom = np.abs(np.einsum("ij,ij->i", np.cross(D, fn[fids_c]), np.broadcast_to(a, D.shape)))
            rel_mom = mom / np.maximum(r, 1e-9)
            not_cap = np.abs(fn[fids_c] @ a) < 0.96
            rev_ok = not_cap & (r > 0.03 * diag) & (rel_mom < (0.10 if is_noisy else 0.06))
            if int(rev_ok.sum()) < 32:
                continue

            # Connected components of rev_ok faces
            sel_global = np.zeros(len(F), dtype=bool)
            sel_global[fids_c[rev_ok]] = True
            ok_e = sel_global[fa] & sel_global[fb]
            if not np.any(ok_e):
                continue
            G = coo_matrix((np.ones(int(ok_e.sum()), dtype=np.int8), (fa[ok_e], fb[ok_e])), shape=(len(F), len(F)))
            n_cc, rlab = connected_components(G, directed=False)
            # Check largest connected revolved patches
            u, v = plane_frame(a)
            for rid in np.unique(rlab[fids_c[rev_ok]]):
                pf = np.nonzero((rlab == rid) & sel_global)[0]
                if len(pf) < 32:
                    continue
                ar_p = float(area[pf].sum())
                if ar_p < 0.02 * tot_area:
                    continue
                Dp = cen[pf] - p0
                zp = Dp @ a
                rp = np.linalg.norm(Dp - np.outer(zp, a), axis=1)
                thp = np.arctan2(Dp @ v, Dp @ u)
                # Must wrap at least 12/16 sectors (270+ deg) around axis to be a true revolution (not organic!)
                if _angular_sector_coverage(thp, 16) < 12:
                    continue
                # Verify low radial variance within z-bins
                zmin, zmax = float(zp.min()), float(zp.max())
                Lz = zmax - zmin
                if Lz < 0.015 * diag:
                    continue
                n_bins = min(32, max(8, int(round(Lz / max(1.5 * h, 0.015 * diag)))))
                edges = np.linspace(zmin, zmax, n_bins + 1)
                r_devs = []
                prof_zr = []
                for bi in range(n_bins):
                    bm = (zp >= edges[bi]) & (zp <= edges[bi + 1])
                    if bm.sum() < 4:
                        continue
                    rb = rp[bm]
                    rmed = float(np.median(rb))
                    r_devs.append(np.abs(rb - rmed))
                    prof_zr.append((0.5 * (edges[bi] + edges[bi + 1]), rmed))
                if not r_devs or len(prof_zr) < 2:
                    continue
                all_dev = np.concatenate(r_devs)
                dev_p90 = float(np.percentile(all_dev, 90))
                dev_tol = max(0.008 * diag, 2.0 * h) if is_noisy else max(0.005 * diag, 1.2 * h)
                if dev_p90 > dev_tol:
                    continue
                score = ar_p / max(dev_p90 + 1e-6 * diag, 1e-9)
                if best_rev is None or score > best_rev[0]:
                    best_rev = (score, pf, p0, a, u, v, prof_zr, ar_p, dev_p90, float(np.median(rp)))

        if best_rev is not None:
            _, pf, p0, a, u, v, prof_zr, ar_p, dev_p90, r_med = best_rev
            used[pf] = True
            # Simplify (z, r) profile via DP to find key ring z-stations
            from emit_mesh import _dp_simplify_open
            zr_arr = np.asarray(prof_zr, dtype=np.float64)
            simp_zr = _dp_simplify_open(zr_arr, tol=max(0.005 * diag, 1.2 * h))
            revolves.append({
                "id": len(revolves),
                "kind": "revolve",
                "c": p0.tolist(),
                "axis": a.tolist(),
                "u": u.tolist(),
                "v": v.tolist(),
                "r": r_med,
                "z_min": float(zr_arr[0, 0]),
                "z_max": float(zr_arr[-1, 0]),
                "profile_zr": simp_zr.tolist(),
                "fids": pf,
                "area": ar_p,
                "area_share": ar_p / tot_area,
                "n_faces": int(len(pf)),
                "res_p90_rel": round(dev_p90 / max(diag, 1e-9), 6),
                "confidence": round(max(0.0, min(1.0, 1.0 - dev_p90 / max(0.01 * diag, 1e-9))), 4),
            })

    return revolves


def detect_curved_primitives(
    V_raw: np.ndarray,
    F: np.ndarray,
    fn_raw: np.ndarray,
    fn_seg: np.ndarray,
    area: np.ndarray,
    fa: np.ndarray,
    fb: np.ndarray,
    planar_face_mask: np.ndarray,
    face_plane_id: np.ndarray,
    comp_labels: np.ndarray,
    diag: float,
    h: float,
    is_noisy: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Detect cylinders, cones, spheres, fillets (partial-cyl blends between planes), and revolved patches."""
    nf = len(F)
    tot_area = float(area.sum())
    cylinders: list[dict[str, Any]] = []
    cones: list[dict[str, Any]] = []
    spheres: list[dict[str, Any]] = []
    extrusions: list[dict[str, Any]] = []

    if nf < 12 or tot_area <= 1e-18:
        return cylinders, cones, spheres, extrusions

    assigned = planar_face_mask.copy()
    cen = V_raw[F].mean(axis=1)

    # 2A. Component-level analytic detection (boxes/cyls/cones/spheres/extrusions/revolves on multi-part assemblies)
    n_comps = int(comp_labels.max()) + 1 if len(comp_labels) else 0
    if n_comps >= 2:
        t_comp = time.monotonic()
        comp_sizes = []
        for cid in range(n_comps):
            m = comp_labels == cid
            nfc = int(m.sum())
            arc = float(area[m].sum())
            if nfc >= 16 and arc >= 0.0005 * tot_area:
                comp_sizes.append((arc, cid))
        comp_sizes.sort(reverse=True)
        for arc, cid in comp_sizes[:40]:  # cap to top 40 components for speed
            if time.monotonic() - t_comp > 6.0:
                break
            m = comp_labels == cid
            fids_c = np.nonzero(m)[0]
            # Skip if component is already >= 85% planar-labeled
            if float(area[fids_c][assigned[fids_c]].sum()) >= 0.85 * arc:
                continue
            Vc, Fc = W.extract_submesh(V_raw, F, m)
            try:
                fit = W.fit_component_analytic(Vc, Fc, diag_global=diag, tol_p90_rel=0.012)
            except Exception:
                fit = None
            if fit is None:
                continue
            kind = fit["kind"]
            spec = fit["spec"]
            if kind == "cyl":
                a = np.asarray(spec["axis"], dtype=np.float64)
                u, v = plane_frame(a)
                lat = (~assigned[fids_c]) & (np.abs(fn_raw[fids_c] @ a) < 0.85)
                pf = fids_c[lat] if int(lat.sum()) >= 8 else fids_c[~assigned[fids_c]]
                if len(pf) >= 8:
                    assigned[pf] = True
                    cylinders.append({
                        "id": len(cylinders),
                        "kind": "cylinder",
                        "source": "component",
                        "c": spec["c"],
                        "axis": spec["axis"],
                        "u": u.tolist(),
                        "v": v.tolist(),
                        "r": float(spec["r"]),
                        "h0": float(spec["h0"]),
                        "h1": float(spec["h1"]),
                        "length": float(spec["h1"] - spec["h0"]),
                        "span_deg": 360.0,
                        "full": True,
                        "is_fillet": False,
                        "fids": pf,
                        "area": float(area[pf].sum()),
                        "area_share": float(area[pf].sum()) / tot_area,
                        "n_faces": int(len(pf)),
                        "res_p95_rel": float(fit["p90_rel"]),
                        "confidence": round(max(0.5, 1.0 - float(fit["p90_rel"]) / 0.015), 4),
                    })
            elif kind == "cone":
                a = np.asarray(spec["axis"], dtype=np.float64)
                u, v = plane_frame(a)
                lat = (~assigned[fids_c]) & (np.abs(fn_raw[fids_c] @ a) < 0.92)
                pf = fids_c[lat] if int(lat.sum()) >= 8 else fids_c[~assigned[fids_c]]
                if len(pf) >= 8:
                    assigned[pf] = True
                    cones.append({
                        "id": len(cones),
                        "kind": "cone",
                        "source": "component",
                        "c": spec["c"],
                        "axis": spec["axis"],
                        "u": u.tolist(),
                        "v": v.tolist(),
                        "alpha": float(spec["alpha"]),
                        "beta": float(spec["beta"]),
                        "h0": float(spec["h0"]),
                        "h1": float(spec["h1"]),
                        "r": float(0.5 * (abs(spec["alpha"] * spec["h0"] + spec["beta"]) + abs(spec["alpha"] * spec["h1"] + spec["beta"]))),
                        "span_deg": 360.0,
                        "full": True,
                        "fids": pf,
                        "area": float(area[pf].sum()),
                        "area_share": float(area[pf].sum()) / tot_area,
                        "n_faces": int(len(pf)),
                        "res_p95_rel": float(fit["p90_rel"]),
                        "confidence": round(max(0.5, 1.0 - float(fit["p90_rel"]) / 0.015), 4),
                    })
            elif kind == "sphere":
                pf = fids_c[~assigned[fids_c]]
                if len(pf) >= 12:
                    assigned[pf] = True
                    spheres.append({
                        "id": len(spheres),
                        "kind": "sphere",
                        "source": "component",
                        "c": spec["c"],
                        "r": float(spec["r"]),
                        "fids": pf,
                        "area": float(area[pf].sum()),
                        "area_share": float(area[pf].sum()) / tot_area,
                        "n_faces": int(len(pf)),
                        "res_p95_rel": float(fit["p90_rel"]),
                        "confidence": round(max(0.5, 1.0 - float(fit["p90_rel"]) / 0.015), 4),
                    })
            elif kind in ("extrusion", "revolve"):
                extrusions.append({
                    "id": len(extrusions),
                    "kind": kind,
                    "comp": int(cid),
                    "spec": spec,
                    "fids": fids_c,
                    "area": float(arc),
                    "area_share": float(arc / tot_area),
                    "p90_rel": float(fit["p90_rel"]),
                    "confidence": round(max(0.5, 1.0 - float(fit["p90_rel"]) / 0.015), 4),
                })

    # 2B. Sub-component smooth curved patches (captures cylindrical bosses, bolt holes, fillets on single-comp CAD!)
    rem_mask = ~assigned
    if np.any(rem_mask):
        smooth_deg = 9.0 if is_noisy else 24.0
        cos_sm = math.cos(math.radians(smooth_deg))
        ok = rem_mask[fa] & rem_mask[fb] & (np.einsum("ij,ij->i", fn_seg[fa], fn_seg[fb]) >= cos_sm)
        G = coo_matrix((np.ones(int(ok.sum()), dtype=np.int8), (fa[ok], fb[ok])), shape=(nf, nf))
        _, plab = connected_components(G, directed=False)
        order = np.argsort(plab, kind="mergesort")
        splits = np.nonzero(np.diff(plab[order]))[0] + 1
        groups = np.split(order, splits)

        # Build quick face->adjacent-plane lookup for fillet classification
        adj_planes: dict[int, set[int]] = defaultdict(set)
        pl_e = (face_plane_id[fa] >= 0) ^ (face_plane_id[fb] >= 0)
        for ia, ib in zip(fa[pl_e], fb[pl_e]):
            if face_plane_id[ia] >= 0:
                adj_planes[int(ib)].add(int(face_plane_id[ia]))
            else:
                adj_planes[int(ia)].add(int(face_plane_id[ib]))

        min_cf = 24 if is_noisy else 12
        min_ca = 0.004 if is_noisy else 0.0015
        for fids in groups:
            if not rem_mask[fids[0]] or len(fids) < min_cf:
                continue
            ar = float(area[fids].sum())
            if ar < min_ca * tot_area:
                continue
            uv = np.unique(F[fids])
            V_pts = V_raw[uv]
            X = cen[fids]
            N = fn_seg[fids] if is_noisy else fn_raw[fids]

            fit = _fit_cylinder_patch(X, N, V_pts, diag, h, is_noisy)
            if fit is not None:
                # Check if this partial cylinder is a fillet blending 2 distinct planar patches
                touched_planes: set[int] = set()
                for fi in fids:
                    if int(fi) in adj_planes:
                        touched_planes.update(adj_planes[int(fi)])
                is_fillet = (not fit["full"]) and (len(touched_planes) >= 2) and (fit["r"] <= 0.25 * diag)
                fit["id"] = len(cylinders)
                fit["source"] = "patch"
                fit["is_fillet"] = bool(is_fillet)
                fit["touched_planes"] = sorted(touched_planes)
                fit["fids"] = fids
                fit["area"] = ar
                fit["area_share"] = ar / tot_area
                fit["n_faces"] = int(len(fids))
                cylinders.append(fit)
                assigned[fids] = True
                continue

            fit_c = _fit_cone_patch(X, N, V_pts, diag, h, is_noisy)
            if fit_c is not None:
                fit_c["id"] = len(cones)
                fit_c["source"] = "patch"
                fit_c["fids"] = fids
                fit_c["area"] = ar
                fit_c["area_share"] = ar / tot_area
                fit_c["n_faces"] = int(len(fids))
                cones.append(fit_c)
                assigned[fids] = True
                continue

            fit_s = _fit_sphere_patch(X, N, V_pts, diag, h, is_noisy)
            if fit_s is not None:
                fit_s["id"] = len(spheres)
                fit_s["source"] = "patch"
                fit_s["fids"] = fids
                fit_s["area"] = ar
                fit_s["area_share"] = ar / tot_area
                fit_s["n_faces"] = int(len(fids))
                spheres.append(fit_s)
                assigned[fids] = True

    return cylinders, cones, spheres, extrusions


# ---------------------------------------------------------------- 3. Classified sharp feature curves & rim circles

def detect_classified_curves_and_rims(
    V: np.ndarray,
    F: np.ndarray,
    fn_raw: np.ndarray,
    fa: np.ndarray,
    fb: np.ndarray,
    int_edges: np.ndarray,
    bnd_edges: np.ndarray,
    face_kind: np.ndarray,   # 0=unexplained, 1=plane, 2=cyl, 3=cone, 4=sphere, 5=revolve, 6=fillet
    face_prim_id: np.ndarray,
    planes: list[dict[str, Any]],
    cylinders: list[dict[str, Any]],
    revolves: list[dict[str, Any]],
    diag: float,
    h: float,
    is_noisy: bool,
) -> dict[str, Any]:
    """Classify sharp & primitive-boundary curves, fit plane-plane lines, 3-plane corners, and rim circles."""
    nv = len(V)
    crease_deg = 32.0 if is_noisy else 26.0
    cos_cr = math.cos(math.radians(crease_deg))

    dots = np.clip(np.einsum("ij,ij->i", fn_raw[fa], fn_raw[fb]), -1.0, 1.0)
    is_sharp = dots < cos_cr

    ka, kb = face_kind[fa], face_kind[fb]
    pa, pb = face_prim_id[fa], face_prim_id[fb]
    diff_prim = ((ka > 0) | (kb > 0)) & ((ka != kb) | (pa != pb))

    # Classify each candidate feature edge
    edges_by_class: dict[str, list[tuple[int, int]]] = defaultdict(list)
    plane_pair_edges: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)

    sel_idx = np.nonzero(is_sharp | diff_prim)[0]
    for ei in sel_idx:
        u, v = int(int_edges[ei, 0]), int(int_edges[ei, 1])
        a_k, b_k = int(ka[ei]), int(kb[ei])
        a_p, b_p = int(pa[ei]), int(pb[ei])
        sharp = bool(is_sharp[ei])
        if a_k == 1 and b_k == 1 and a_p != b_p:
            # Plane-plane crease! Verify planes aren't nearly parallel
            n1 = np.asarray(planes[a_p]["n"])
            n2 = np.asarray(planes[b_p]["n"])
            if abs(float(n1 @ n2)) < 0.96:
                edges_by_class["plane-plane"].append((u, v))
                pair = (min(a_p, b_p), max(a_p, b_p))
                plane_pair_edges[pair].append((u, v))
        elif (a_k == 1 and b_k in (2, 3, 5)) or (b_k == 1 and a_k in (2, 3, 5)):
            edges_by_class["plane-cylinder"].append((u, v))
        elif (a_k == 1 and b_k == 6) or (b_k == 1 and a_k == 6):
            edges_by_class["fillet-seam"].append((u, v))
        elif (a_k in (2, 3, 5, 6) and b_k in (2, 3, 5, 6)) and (a_k != b_k or a_p != b_p):
            edges_by_class["cyl-cyl"].append((u, v))
        elif (a_k > 0) ^ (b_k > 0):
            if sharp or a_k in (1, 2, 5) or b_k in (1, 2, 5):
                edges_by_class["silhouette-rim"].append((u, v))
        elif sharp:
            edges_by_class["unexplained-crease"].append((u, v))

    for u, v in bnd_edges:
        edges_by_class["open-boundary"].append((int(u), int(v)))

    # 3A. Exact plane-plane intersection lines (Salinas-Lafarge-Alliez style)
    plane_plane_lines = []
    for (p1, p2), elist in sorted(plane_pair_edges.items()):
        if len(elist) < 2:
            continue
        pl1, pl2 = planes[p1], planes[p2]
        line = _plane_plane_line(
            np.asarray(pl1["c"]), np.asarray(pl1["n"]),
            np.asarray(pl2["c"]), np.asarray(pl2["n"]),
        )
        if line is None:
            continue
        lp0, ldir = line
        vids = sorted({x for e in elist for x in e})
        P = V[vids]
        t = (P - lp0) @ ldir
        proj = lp0 + np.outer(t, ldir)
        perp_d = np.linalg.norm(P - proj, axis=1)
        p95 = float(np.percentile(perp_d, 95))
        line_tol = max(0.008 * diag, 2.0 * h) if is_noisy else max(0.003 * diag, 0.8 * h)
        if p95 > line_tol:
            continue
        seg_len = float(t.max() - t.min())
        if seg_len < max(2.0 * h, 0.015 * diag):
            continue
        plane_plane_lines.append({
            "planes": [p1, p2],
            "p0": lp0.tolist(),
            "dir": ldir.tolist(),
            "a": (lp0 + float(t.min()) * ldir).tolist(),
            "b": (lp0 + float(t.max()) * ldir).tolist(),
            "length": seg_len,
            "vids": vids,
            "edges": [list(e) for e in elist],
            "res_p95_rel": round(p95 / max(diag, 1e-9), 6),
        })

    # 3B. Exact 3-plane corners (vertices incident to >= 3 planar regions)
    v_planes: dict[int, set[int]] = defaultdict(set)
    for fi in range(len(F)):
        if face_kind[fi] == 1:
            pid = int(face_prim_id[fi])
            for vi in F[fi]:
                v_planes[int(vi)].add(pid)
    corners_3plane = []
    corner_tol = max(0.010 * diag, 2.5 * h) if is_noisy else max(0.003 * diag, 0.8 * h)
    for vi, pset in sorted(v_planes.items()):
        if len(pset) < 3:
            continue
        plist = sorted(pset)
        best_c = None
        # Try triples of planes to find best-conditioned triple intersection
        for i in range(len(plist)):
            for j in range(i + 1, len(plist)):
                for k in range(j + 1, len(plist)):
                    pl1, pl2, pl3 = planes[plist[i]], planes[plist[j]], planes[plist[k]]
                    pt = _three_plane_corner(
                        np.asarray(pl1["c"]), np.asarray(pl1["n"]),
                        np.asarray(pl2["c"]), np.asarray(pl2["n"]),
                        np.asarray(pl3["c"]), np.asarray(pl3["n"]),
                    )
                    if pt is None:
                        continue
                    dist_v = float(np.linalg.norm(pt - V[vi]))
                    if dist_v <= corner_tol and (best_c is None or dist_v < best_c[0]):
                        best_c = (dist_v, pt, [plist[i], plist[j], plist[k]])
        if best_c is not None:
            corners_3plane.append({
                "vid": vi,
                "pos": best_c[1].tolist(),
                "planes": best_c[2],
                "shift_rel": round(best_c[0] / max(diag, 1e-9), 6),
            })

    # 3C. Rim circles & circular arcs (from planar boundary circles + plane-cylinder/revolve/silhouette-rim chains)
    rim_circles: list[dict[str, Any]] = []
    seen_rim_centers: list[tuple[np.ndarray, np.ndarray, float]] = []

    def _try_add_rim(vids: list[int], closed: bool, source: str) -> None:
        if len(vids) < 6:
            return
        P = V[vids]
        cm, cres = fit_circle(P, arc=not closed)
        r_c = float(cm["r"])
        if r_c < max(2.0 * h, 0.006 * diag) or r_c > 0.75 * diag:
            return
        c_tol = max(0.006 * diag, 1.5 * h) if is_noisy else max(0.0028 * diag, 0.75 * h)
        p90 = float(np.percentile(cres, 90))
        if p90 > c_tol or p90 > 0.06 * r_c:
            return
        cen_c = np.asarray(cm["c"], dtype=np.float64)
        nc = np.asarray(cm["n"], dtype=np.float64)
        uc = np.asarray(cm["u"], dtype=np.float64)
        vc = np.asarray(cm["v"], dtype=np.float64)
        th = np.arctan2((P - cen_c) @ vc, (P - cen_c) @ uc)
        span_rad = _angular_span_rad(th)
        span_deg = math.degrees(span_rad)
        if closed:
            if _angular_sector_coverage(th, 16) < 13:
                return
            span_deg = 360.0
        else:
            if span_deg < 45.0 or span_deg > 330.0:
                return
            sag = r_c * (1.0 - math.cos(min(span_rad, math.pi) * 0.5))
            if sag < 4.0 * max(p90, 1e-6 * diag):
                return
        # Deduplicate circles with same center, normal, and radius
        for pc, pn, pr in seen_rim_centers:
            if float(np.linalg.norm(cen_c - pc)) < 0.12 * max(r_c, pr) and abs(float(nc @ pn)) > 0.96 and abs(r_c - pr) < 0.12 * max(r_c, pr):
                return
        seen_rim_centers.append((cen_c, nc, r_c))
        # Build chain edges
        e_list = [[vids[i], vids[(i + 1) % len(vids)]] for i in range(len(vids) if closed else len(vids) - 1)]
        rim_circles.append({
            "id": len(rim_circles),
            "source": source,
            "closed": bool(closed),
            "c": cen_c.tolist(),
            "n": nc.tolist(),
            "u": uc.tolist(),
            "v": vc.tolist(),
            "r": r_c,
            "span_deg": round(span_deg, 2),
            "vids": [int(x) for x in vids],
            "edges": e_list,
            "res_p90_rel": round(p90 / max(r_c, 1e-9), 5),
            "confidence": round(max(0.0, min(1.0, 1.0 - p90 / max(c_tol, 1e-12) * 0.6)), 4),
        })

    # First from planar boundary circular loops (holes, caps, bolt ears)
    for pl in planes:
        for li in pl["loops"]:
            if li["circle"] is not None:
                _try_add_rim(li["vids"], True, "plane-loop")

    # Then from plane-cylinder, silhouette-rim, and open-boundary feature chains
    for cls in ("plane-cylinder", "cyl-cyl", "silhouette-rim", "open-boundary"):
        elist = edges_by_class.get(cls, [])
        if len(elist) < 6:
            continue
        chains = walk_cycles(elist, split_at_junctions=True)
        for vs, closed in chains:
            if len(vs) >= 6:
                _try_add_rim(vs, closed, cls)

    # Also from revolved patch outer rim loops (e.g. wheel rim beads/lips!)
    for rev in revolves:
        rlab = np.zeros(len(F), dtype=np.int8)
        rlab[rev["fids"]] = 1
        for cyc, closed in directed_boundary_loops(F, rlab, 1):
            if closed and len(cyc) >= 8:
                _try_add_rim(cyc, True, "revolve-rim")

    curve_counts = {k: len(v) for k, v in sorted(edges_by_class.items())}
    return {
        "edges_by_class": {k: [list(e) for e in v] for k, v in edges_by_class.items()},
        "curve_edge_counts": curve_counts,
        "plane_plane_lines": plane_plane_lines,
        "corners_3plane": corners_3plane,
        "rim_circles": rim_circles,
    }


# ---------------------------------------------------------------- 4. Optional landmark rings probe

def _probe_landmark_rings(V: np.ndarray, F: np.ndarray) -> dict[str, Any]:
    """Optional K1 rings probe (only called when explicitly requested)."""
    rings_dir = REPO_ROOT / "scripts/spikes/rings"
    if not rings_dir.is_dir():
        return {"enabled": False, "declined": True, "reason": "rings_dir_missing", "n_landmarks": 0}
    try:
        if str(rings_dir) not in sys.path:
            sys.path.insert(0, str(rings_dir))
        import common as rc  # type: ignore
        import landmarks as rl  # type: ignore
        # Only run lightweight check on single-component smooth meshes <= 60k faces
        if len(F) > 60000:
            return {"enabled": True, "declined": True, "reason": "mesh_too_dense_for_rings_probe", "n_landmarks": 0}
        md = rc.build_mesh_data(V, F)
        res = rl.detect_landmarks(md)
        return {
            "enabled": True,
            "declined": bool(res.get("declined", True)),
            "reason": str(res.get("decline_reason", "")),
            "n_landmarks": len(res.get("landmarks", [])),
        }
    except Exception as exc:
        return {"enabled": True, "declined": True, "reason": f"probe_err:{type(exc).__name__}", "n_landmarks": 0}


# ---------------------------------------------------------------- Master detector

def detect_structure(
    V: np.ndarray,
    F: np.ndarray,
    vis_scores: np.ndarray | None = None,
    *,
    enable_symmetry: bool = True,
    enable_repeat: bool = True,
    enable_rings: bool = False,
) -> dict[str, Any]:
    """Run all partial-structure detectors on welded `(V, F)` and return structured analysis + coverage stats."""
    t0 = time.monotonic()
    nv, nf = len(V), len(F)
    diag = bbox_diag(V)
    h = median_edge_len(V, F)
    fn_raw, area = face_normals_areas(V, F)
    tot_area = float(area.sum())
    if vis_scores is None or len(vis_scores) != nf:
        vis_scores = np.ones(nf, dtype=np.float32)

    _, fa, fb, int_edges, bnd_edges = build_edge_adjacency(F)
    n_comps, comp_labels = connected_face_components(nv, F)

    # Measure flat_dihedral_share & sharp_dihedral_share to separate noisy/voxelized from clean CAD
    if len(fa) > 0:
        dots_all = np.clip(np.einsum("ij,ij->i", fn_raw[fa], fn_raw[fb]), -1.0, 1.0)
        flat_dihedral_share = float((dots_all >= math.cos(math.radians(2.0))).mean())
        sharp_dihedral_share = float((dots_all < math.cos(math.radians(30.0))).mean())
    else:
        flat_dihedral_share = 0.0
        sharp_dihedral_share = 0.0
    is_noisy = flat_dihedral_share < 0.25

    # On noisy meshes, compute bilateral-denoised copy ONLY for segmentation (never replaces V!)
    if is_noisy and nf >= 100 and nf <= 250_000:
        V_seg = bilateral_denoise(V, F, h, radius_vox=2.5, sigma_r=0.35, normal_iters=6, vertex_iters=12)
        fn_seg, _ = face_normals_areas(V_seg, F)
    else:
        V_seg, fn_seg = V, fn_raw

    # 1. Planar regions
    planes = detect_planar_regions(V, F, V_seg, fn_raw, fn_seg, area, fa, fb, diag, h, is_noisy)

    face_kind = np.zeros(nf, dtype=np.int8)      # 0=unexp, 1=plane, 2=cyl, 3=cone, 4=sphere, 5=revolve, 6=fillet
    face_prim_id = np.full(nf, -1, dtype=np.int32)
    for pl in planes:
        fids = pl["fids"]
        face_kind[fids] = 1
        face_prim_id[fids] = pl["id"]

    # 2. Cylinders, cones, spheres, fillets, extrusions
    cylinders, cones, spheres, extrusions = detect_curved_primitives(
        V, F, fn_raw, fn_seg, area, fa, fb,
        face_kind == 1, face_prim_id, comp_labels, diag, h, is_noisy,
    )
    for cy in cylinders:
        fids = cy["fids"]
        face_kind[fids] = 6 if cy.get("is_fillet") else 2
        face_prim_id[fids] = cy["id"]
    for co in cones:
        face_kind[co["fids"]] = 3
        face_prim_id[co["fids"]] = co["id"]
    for sp in spheres:
        face_kind[sp["fids"]] = 4
        face_prim_id[sp["fids"]] = sp["id"]

    # 3. Partial revolved patches (on remaining unassigned faces)
    revolves = detect_partial_revolves(
        V, F, fn_seg if is_noisy else fn_raw, area, face_kind == 0, comp_labels, diag, h, is_noisy
    )
    for rv in revolves:
        face_kind[rv["fids"]] = 5
        face_prim_id[rv["fids"]] = rv["id"]

    # 4. Classified feature curves, plane-plane lines, 3-plane corners, rim circles
    curves = detect_classified_curves_and_rims(
        V, F, fn_raw, fa, fb, int_edges, bnd_edges,
        face_kind, face_prim_id, planes, cylinders, revolves, diag, h, is_noisy,
    )

    # 5. Global symmetry plane(s) with clip-mirror self-consistency verification
    symmetry_planes: list[dict[str, Any]] = []
    if enable_symmetry and nf >= 24:
        sym_raw = W.detect_global_symmetry(V, F, diag=diag, tol_p90_rel=0.008, tol_mean_rel=0.0035)
        for pl in sym_raw.get("planes", []):
            if pl["adj_p90_rel"] <= 0.006 and pl["adj_p98_rel"] <= 0.010 and pl["inlier_share"] >= 0.95:
                # Clip + mirror self-fidelity gate (also test snapping near-world axes to exact canonical [1,0,0]/[0,1,0]/[0,0,1]
                # so ICP sample noise never introduces a 0.05 deg tilt on exact axis-aligned CAD symmetry planes!)
                p0 = np.asarray(pl["point"], dtype=np.float64)
                n_s = np.asarray(pl["normal"], dtype=np.float64)
                n_s = n_s / max(float(np.linalg.norm(n_s)), 1e-12)
                cands_sym: list[tuple[np.ndarray, np.ndarray]] = [(p0, n_s)]
                mid_bb = 0.5 * (V.min(axis=0) + V.max(axis=0))
                for ax_w in (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])):
                    if abs(float(n_s @ ax_w)) >= 0.9998:  # within ~1.1 deg of exact world axis
                        cands_sym.append((mid_bb, ax_w))
                        cands_sym.append((p0, ax_w))
                        break
                best_sym = None
                for cp0, cn in cands_sym:
                    try:
                        Vh, Fh, _ = clip_mesh_halfspace(V, F, cp0, cn)
                        if len(Fh) < 4:
                            continue
                        Vcm, Fcm = mirror_and_weld_half(Vh, Fh, cp0, cn)
                        if len(Fcm) < 4:
                            continue
                        S1, _ = W.sample_surface_area(V, F, 2500, seed=SEED)
                        S2, _ = W.sample_surface_area(Vcm, Fcm, 2500, seed=SEED + 1)
                        d12 = exact_points_to_mesh_dist(S1, Vcm, Fcm, k_near=12)
                        d21 = exact_points_to_mesh_dist(S2, V, F, k_near=12)
                        p95 = max(float(np.percentile(d12, 95)), float(np.percentile(d21, 95)))
                        mean_d = 0.5 * (float(d12.mean()) + float(d21.mean()))
                        if best_sym is None or (p95, mean_d) < best_sym[0]:
                            best_sym = ((p95, mean_d), cp0, cn)
                    except Exception:
                        pass
                if best_sym is not None:
                    (p95, mean_d), bp0, bn = best_sym
                    if p95 <= 0.008 * diag and mean_d <= 0.003 * diag:
                        pl_ok = dict(pl)
                        pl_ok["point"] = bp0.tolist()
                        pl_ok["normal"] = bn.tolist()
                        pl_ok["self_mirror_p95_rel"] = round(p95 / max(diag, 1e-9), 6)
                        pl_ok["self_mirror_mean_rel"] = round(mean_d / max(diag, 1e-9), 6)
                        pl_ok["confidence"] = round(max(0.0, 1.0 - p95 / (0.01 * max(diag, 1e-9))), 4)
                        symmetry_planes.append(pl_ok)

    # 6. Congruent repeated parts (visibility-aware + strict congruence gate)
    rep_groups: list[dict[str, Any]] = []
    rep_face_mask = np.zeros(nf, dtype=bool)
    if enable_repeat and n_comps >= 2:
        raw_rep = W.detect_repetitions(V, F, comp_labels, diag=diag, min_faces=8, min_area_rel=1e-4)
        for g in raw_rep.get("groups", []):
            # Strict per-instance congruence & visibility check
            proto_cid = int(g["proto_comp"])
            Vp, Fp = W.extract_submesh(V, F, comp_labels == proto_cid)
            kept_inst = []
            tot_vis_a = 0.0
            for inst in g["instances"]:
                cid = int(inst["comp"])
                T = np.asarray(inst["T"], dtype=np.float64)
                cm = comp_labels == cid
                vis_a = float(area[cm][vis_scores[cm] >= 0.05].sum())
                if cid != proto_cid:
                    if float(inst["p95_local_rel"]) > 0.018:
                        continue
                    # Exact point-to-triangle surface check against actual copy (zero random sampling-spacing floor!)
                    Vc, Fc = W.extract_submesh(V, F, cm)
                    Vt = Vp @ T[:3, :3].T + T[:3, 3]
                    Ft = Fp[:, [0, 2, 1]] if float(inst["det"]) < 0 else Fp
                    S1, _ = W.sample_surface_area(Vt, Ft, 1000, seed=SEED)
                    S2, _ = W.sample_surface_area(Vc, Fc, 1000, seed=SEED + 1)
                    d12 = exact_points_to_mesh_dist(S1, Vc, Fc, k_near=8)
                    d21 = exact_points_to_mesh_dist(S2, Vt, Ft, k_near=8)
                    if max(float(np.percentile(d12, 95)), float(np.percentile(d21, 95))) > 0.006 * diag:
                        continue
                inst_copy = dict(inst)
                inst_copy["vis_area"] = vis_a
                inst_copy["total_area"] = float(area[cm].sum())
                kept_inst.append(inst_copy)
                tot_vis_a += vis_a
            if len(kept_inst) >= 2 and tot_vis_a > 1e-5 * tot_area:
                g_clean = dict(g)
                g_clean["instances"] = kept_inst
                g_clean["count"] = len(kept_inst)
                g_clean["group_vis_area"] = tot_vis_a
                rep_groups.append(g_clean)
                for inst in kept_inst:
                    rep_face_mask |= (comp_labels == int(inst["comp"]))

    # 7. Optional landmark rings probe
    rings_info = _probe_landmark_rings(V, F) if (enable_rings and n_comps == 1 and len(planes) == 0) else {
        "enabled": False, "declined": True, "reason": "not_needed_or_disabled", "n_landmarks": 0
    }

    # Coverage summary (compare directly vs S2's 0-7% whole-term replacement!)
    planar_area_share = float(area[face_kind == 1].sum() / max(tot_area, 1e-18))
    cyl_area_share = float(area[(face_kind == 2) | (face_kind == 3) | (face_kind == 4)].sum() / max(tot_area, 1e-18))
    revolve_area_share = float(area[face_kind == 5].sum() / max(tot_area, 1e-18))
    fillet_area_share = float(area[face_kind == 6].sum() / max(tot_area, 1e-18))
    repeat_area_share = float(area[rep_face_mask].sum() / max(tot_area, 1e-18))
    prim_union_mask = (face_kind > 0) | rep_face_mask
    total_labeled_area_share = float(area[prim_union_mask].sum() / max(tot_area, 1e-18))
    geom_labeled_area_share = float(area[face_kind > 0].sum() / max(tot_area, 1e-18))

    return {
        "n_verts": nv,
        "n_faces": nf,
        "diag": diag,
        "h": h,
        "total_area": tot_area,
        "n_components": n_comps,
        "comp_labels": comp_labels,
        "flat_dihedral_share": round(flat_dihedral_share, 4),
        "sharp_dihedral_share": round(sharp_dihedral_share, 4),
        "is_noisy": bool(is_noisy),
        "face_kind": face_kind,
        "face_prim_id": face_prim_id,
        "planes": planes,
        "cylinders": [c for c in cylinders if not c.get("is_fillet")],
        "fillets": [c for c in cylinders if c.get("is_fillet")],
        "cones": cones,
        "spheres": spheres,
        "revolves": revolves,
        "extrusions": extrusions,
        "curves": curves,
        "symmetry_planes": symmetry_planes,
        "repetitions": rep_groups,
        "landmark_rings": rings_info,
        "coverage": {
            "planar_area_share": round(planar_area_share, 4),
            "cyl_cone_sphere_area_share": round(cyl_area_share, 4),
            "revolve_area_share": round(revolve_area_share, 4),
            "fillet_area_share": round(fillet_area_share, 4),
            "repeat_area_share": round(repeat_area_share, 4),
            "geom_labeled_area_share": round(geom_labeled_area_share, 4),
            "total_labeled_area_share": round(total_labeled_area_share, 4),
            "n_planes": len(planes),
            "n_cylinders": sum(1 for c in cylinders if not c.get("is_fillet")),
            "n_fillets": sum(1 for c in cylinders if c.get("is_fillet")),
            "n_cones": len(cones),
            "n_spheres": len(spheres),
            "n_revolves": len(revolves),
            "n_extrusions": len(extrusions),
            "n_rim_circles": len(curves["rim_circles"]),
            "n_plane_plane_lines": len(curves["plane_plane_lines"]),
            "n_corners_3plane": len(curves["corners_3plane"]),
            "n_sym_planes": len(symmetry_planes),
            "n_repeat_groups": len(rep_groups),
            "n_repeat_instances": sum(g["count"] for g in rep_groups),
            "has_symmetry": len(symmetry_planes) > 0,
            "has_structure": (
                total_labeled_area_share >= 0.03
                or len(curves["rim_circles"]) > 0
                or len(symmetry_planes) > 0
                or len(rep_groups) > 0
            ),
        },
        "detect_seconds": round(time.monotonic() - t0, 3),
    }


def summary_json_safe(det: dict[str, Any]) -> dict[str, Any]:
    """Strip numpy arrays from `detect_structure` output for clean JSON serialization."""
    return {
        "n_verts": det["n_verts"],
        "n_faces": det["n_faces"],
        "diag": round(float(det["diag"]), 6),
        "h": round(float(det["h"]), 6),
        "n_components": det["n_components"],
        "flat_dihedral_share": det["flat_dihedral_share"],
        "sharp_dihedral_share": det["sharp_dihedral_share"],
        "is_noisy": det["is_noisy"],
        "coverage": det["coverage"],
        "curve_edge_counts": det["curves"]["curve_edge_counts"],
        "symmetry_planes": det["symmetry_planes"],
        "repetitions": [
            {k: v for k, v in g.items() if k != "instances"} | {"count": g["count"]}
            for g in det["repetitions"]
        ],
        "landmark_rings": det["landmark_rings"],
        "detect_seconds": det["detect_seconds"],
    }
