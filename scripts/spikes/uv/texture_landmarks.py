"""PART B.1: Texture colour as a landmark and seam signal on the mesh surface.

Samples original base colour into CIE L*a*b* (D65) perceptual space using 7-point triangle
quadrature, computes on-surface colour gradients and edge Delta-E jumps, runs Felzenszwalb
graph-based colour segmentation on the dual face graph, and outputs:
  - color_boundary_edges: boolean mask (E,) of colour/material boundary edges
  - color_curves: chained polylines in structure-spike format
  - color_landmarks: compact distinct colour regions (eyes, lips, logos, stripes, panels)
    in rings-spike landmark format
  - coincidence report: how much colour boundary coincides with geometric creases vs
    NEW landmarks geometry cannot see.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from uv_common import (
    delta_e_lab,
    edge_dihedral_angles,
    edge_lengths,
    face_normals_areas,
    srgb_to_lab,
)
from mesh_io import RichMesh, sample_base_color_at_face_bary


# 7-point symmetric triangle quadrature (centroid + 3 mid-vertex + 3 mid-edge points)
_QUAD7_BARY = np.array([
    [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
    [0.65, 0.175, 0.175],
    [0.175, 0.65, 0.175],
    [0.175, 0.175, 0.65],
    [0.45, 0.45, 0.10],
    [0.45, 0.10, 0.45],
    [0.10, 0.45, 0.45],
], dtype=np.float64)
_QUAD7_W = np.array([0.22, 0.13, 0.13, 0.13, 0.13, 0.13, 0.13], dtype=np.float64)


def sample_surface_lab(mesh: RichMesh) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-face supersampled CIE Lab (M, 3), per-face sRGB (M, 3), and per-vertex Lab (N, 3)."""
    M = len(mesh.F)
    N = len(mesh.V)
    if M == 0:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3))

    fids = np.arange(M, dtype=np.int64)
    face_rgb = np.zeros((M, 3), dtype=np.float64)
    for k in range(len(_QUAD7_BARY)):
        b = np.broadcast_to(_QUAD7_BARY[k], (M, 3))
        c = sample_base_color_at_face_bary(mesh, fids, b)
        face_rgb += _QUAD7_W[k] * c
    face_rgb = np.clip(face_rgb, 0.0, 1.0)
    face_lab = srgb_to_lab(face_rgb)

    # Area-weighted per-vertex Lab
    _, fa = face_normals_areas(mesh.V, mesh.F)
    v_lab = np.zeros((N, 3), dtype=np.float64)
    v_w = np.zeros(N, dtype=np.float64)
    w_lab = face_lab * fa[:, None]
    for k in range(3):
        np.add.at(v_lab, mesh.F[:, k], w_lab)
        np.add.at(v_w, mesh.F[:, k], fa)
    v_lab /= np.maximum(v_w[:, None], 1e-18)
    return face_lab, face_rgb, v_lab


def compute_surface_color_gradient(
    V: np.ndarray,
    F: np.ndarray,
    v_lab: np.ndarray,
    diag: float,
) -> np.ndarray:
    """Per-face tangent-plane colour gradient magnitude ||grad_M Lab|| (in Delta-E per normalized diag)."""
    M = len(F)
    if M == 0:
        return np.zeros(0, dtype=np.float64)
    v0 = V[F[:, 0]]
    v1 = V[F[:, 1]]
    v2 = V[F[:, 2]]
    fn, fa = face_normals_areas(V, F)
    # Piecewise linear gradient of scalar u on triangle: grad u = (1/(2A)) * sum_i u_i (n x e_i)
    e0 = v2 - v1
    e1 = v0 - v2
    e2 = v1 - v0
    nx0 = np.cross(fn, e0)
    nx1 = np.cross(fn, e1)
    nx2 = np.cross(fn, e2)
    inv2a = 1.0 / np.maximum(2.0 * fa, 1e-18)

    grad_sq = np.zeros(M, dtype=np.float64)
    for ch in range(3):
        u0 = v_lab[F[:, 0], ch]
        u1 = v_lab[F[:, 1], ch]
        u2 = v_lab[F[:, 2], ch]
        g = (u0[:, None] * nx0 + u1[:, None] * nx1 + u2[:, None] * nx2) * inv2a[:, None]
        grad_sq += np.sum(g * g, axis=1)
    return np.sqrt(grad_sq) * max(diag, 1e-9)


def felzenszwalb_mesh_segmentation(
    M: int,
    fa: np.ndarray,
    f0: np.ndarray,
    f1: np.ndarray,
    edge_de: np.ndarray,
    same_mat: np.ndarray,
    k_scale: float = 18.0,
    min_area_rel: float = 0.0025,
) -> np.ndarray:
    """Graph-based Felzenszwalb-Huttenlocher colour segmentation on the dual face graph.

    Merges adjacent same-material faces in ascending order of Delta-E when the edge difference
    does not exceed min(int_diff(A) + k/area_norm(A), int_diff(B) + k/area_norm(B)).
    Then absorbs tiny noise speckles (< min_area_rel of total area) into their closest-colour neighbour.
    """
    if M == 0:
        return np.zeros(0, dtype=np.int64)
    tot_area = max(float(fa.sum()), 1e-18)
    # Normalize face area to units of average face area so k_scale is resolution-independent!
    # Wait: use relative area * 1000 so k_scale behaves consistently from 1.5k to 25k tris!
    a_unit = (fa / tot_area) * 1000.0

    parent = np.arange(M, dtype=np.int64)
    comp_area = a_unit.copy()
    comp_int = np.zeros(M, dtype=np.float64)
    comp_max_de = np.zeros(M, dtype=np.float64)

    def find(x: int) -> int:
        r = x
        while parent[r] != r:
            r = parent[r]
        while parent[x] != r:
            nxt = parent[x]
            parent[x] = r
            x = nxt
        return r

    # Only allow merging across same-material edges
    valid = np.nonzero(same_mat)[0]
    order = valid[np.argsort(edge_de[valid], kind="mergesort")]

    # Hard cap: never merge across a sharp colour jump >= 22 Delta-E unless speckle absorption later
    hard_cap = 22.0
    for idx in order:
        w = float(edge_de[idx])
        if w > hard_cap:
            break
        ra = find(int(f0[idx]))
        rb = find(int(f1[idx]))
        if ra == rb:
            continue
        ta = comp_int[ra] + k_scale / max(comp_area[ra], 1e-6)
        tb = comp_int[rb] + k_scale / max(comp_area[rb], 1e-6)
        if w <= min(ta, tb):
            # Union by area
            if comp_area[ra] < comp_area[rb]:
                ra, rb = rb, ra
            parent[rb] = ra
            comp_area[ra] += comp_area[rb]
            comp_int[ra] = max(comp_int[ra], comp_int[rb], w)
            comp_max_de[ra] = max(comp_max_de[ra], comp_max_de[rb], w)

    # Second pass: absorb speckles smaller than min_area_rel (unless high contrast >= 28 dE eye/dot!)
    min_u = min_area_rel * 1000.0
    tiny_u = 0.0005 * 1000.0
    for idx in order:
        w = float(edge_de[idx])
        ra = find(int(f0[idx]))
        rb = find(int(f1[idx]))
        if ra == rb:
            continue
        small = min(comp_area[ra], comp_area[rb])
        # Keep genuine small high-contrast colour landmarks (like eye pupils/buttons) down to 0.05% area
        if small < tiny_u or (small < min_u and w < 26.0):
            if comp_area[ra] < comp_area[rb]:
                ra, rb = rb, ra
            parent[rb] = ra
            comp_area[ra] += comp_area[rb]

    # Compress and relabel 0..K-1
    roots = np.array([find(i) for i in range(M)], dtype=np.int64)
    _, labels = np.unique(roots, return_inverse=True)
    return labels.astype(np.int64)


def _chain_edges_to_polylines(V: np.ndarray, edges_sel: np.ndarray) -> list[list[list[float]]]:
    """Chain a subset of undirected edges (K, 2) into maximal polylines/loops."""
    if len(edges_sel) == 0:
        return []
    adj: dict[int, list[int]] = {}
    for a, b in edges_sel:
        ia, ib = int(a), int(b)
        adj.setdefault(ia, []).append(ib)
        adj.setdefault(ib, []).append(ia)

    visited: set[tuple[int, int]] = set()
    curves: list[list[list[float]]] = []

    def ekey(a: int, b: int) -> tuple[int, int]:
        return (a, b) if a < b else (b, a)

    # Start from non-degree-2 vertices first (endpoints / junctions)
    starts = [v for v, nbrs in adj.items() if len(nbrs) != 2]
    for s in starts:
        for nxt in adj[s]:
            k = ekey(s, nxt)
            if k in visited:
                continue
            path = [s, nxt]
            visited.add(k)
            cur = nxt
            while len(adj[cur]) == 2:
                n0, n1 = adj[cur]
                cand = n0 if n1 == path[-2] else n1
                ek = ekey(cur, cand)
                if ek in visited:
                    break
                visited.add(ek)
                path.append(cand)
                cur = cand
            if len(path) >= 3:
                curves.append(V[path].tolist())

    # Remaining closed loops (all degree-2)
    for s, nbrs in adj.items():
        for nxt in nbrs:
            k = ekey(s, nxt)
            if k in visited:
                continue
            path = [s, nxt]
            visited.add(k)
            cur = nxt
            while True:
                moved = False
                for cand in adj[cur]:
                    ek = ekey(cur, cand)
                    if ek not in visited:
                        visited.add(ek)
                        path.append(cand)
                        cur = cand
                        moved = True
                        break
                if not moved:
                    break
            if len(path) >= 3:
                curves.append(V[path].tolist())
    return curves


def analyze_texture_signal(
    mesh: RichMesh,
    topo: dict[str, Any],
    crease_deg: float = 28.0,
    de_edge_thresh: float = 12.0,
) -> dict[str, Any]:
    """Extract on-surface perceptual colour gradients, segmentation, feature curves, and landmarks.

    Returns a rich dict containing masks, polylines (structure format), landmarks (rings format),
    and quantitative comparison against geometric creases.
    """
    M = len(mesh.F)
    E = len(topo["edges"])
    ii = topo["interior_idx"]
    f0 = topo["interior_f0"]
    f1 = topo["interior_f1"]
    elen = edge_lengths(mesh.V, topo["edges"])
    dihed = edge_dihedral_angles(mesh.V, mesh.F, topo)
    _, fa = face_normals_areas(mesh.V, mesh.F)
    tot_area = max(float(fa.sum()), 1e-18)
    sqrt_area = float(np.sqrt(tot_area))

    # Material boundary edges (even on untextured multi-material meshes like flight_helmet!)
    mat_bnd_mask = np.zeros(E, dtype=bool)
    if len(ii) > 0:
        mat_bnd_mask[ii] = mesh.face_mat[f0] != mesh.face_mat[f1]

    geom_crease_mask = np.zeros(E, dtype=bool)
    if len(ii) > 0:
        geom_crease_mask[ii] = dihed[ii] >= crease_deg

    # Vertex 1-ring around geometric creases (for fair geometric coincidence matching)
    crease_verts = np.zeros(len(mesh.V), dtype=bool)
    if np.any(geom_crease_mask):
        ce = topo["edges"][geom_crease_mask]
        crease_verts[ce[:, 0]] = True
        crease_verts[ce[:, 1]] = True
    near_crease_edge = np.zeros(E, dtype=bool)
    if np.any(crease_verts):
        near_crease_edge = geom_crease_mask | (crease_verts[topo["edges"][:, 0]] & crease_verts[topo["edges"][:, 1]])

    if not mesh.has_texture:
        return {
            "has_texture": False,
            "face_lab": None,
            "face_rgb": None,
            "face_grad": np.zeros(M, dtype=np.float64),
            "edge_de": np.zeros(E, dtype=np.float64),
            "color_seg": mesh.face_mat.copy(),
            "color_edge_mask": mat_bnd_mask.copy(),
            "material_edge_mask": mat_bnd_mask,
            "new_color_edge_mask": mat_bnd_mask & (~near_crease_edge),
            "geom_crease_mask": geom_crease_mask,
            "color_curves": _chain_edges_to_polylines(mesh.V, topo["edges"][mat_bnd_mask]),
            "color_landmarks": [],
            "stats": {
                "has_texture": False,
                "n_color_regions": int(len(np.unique(mesh.face_mat))),
                "n_color_curves": 0,
                "n_new_color_landmarks": 0,
                "color_edge_len_norm": round(float(elen[mat_bnd_mask].sum() / sqrt_area), 4),
                "geom_crease_len_norm": round(float(elen[geom_crease_mask].sum() / sqrt_area), 4),
                "pct_color_on_geom": 0.0,
                "pct_color_new": 0.0,
                "mean_boundary_de": 0.0,
                "p90_grad_de": 0.0,
            },
        }

    # 1. Perceptual Lab surface sampling + gradient
    face_lab, face_rgb, v_lab = sample_surface_lab(mesh)
    face_grad = compute_surface_color_gradient(mesh.V, mesh.F, v_lab, mesh.diag)

    edge_de = np.zeros(E, dtype=np.float64)
    if len(ii) > 0:
        edge_de[ii] = delta_e_lab(face_lab[f0], face_lab[f1])

    # 2. On-surface colour segmentation (Felzenszwalb graph merging in Lab space)
    same_mat = (mesh.face_mat[f0] == mesh.face_mat[f1]) if len(ii) > 0 else np.zeros(0, dtype=bool)
    # Adapt k_scale gently to the mesh's colour variance so painted props AND subtle face scans both segment cleanly
    p90_de = float(np.percentile(edge_de[ii], 90)) if len(ii) > 0 else 10.0
    k_scale = float(np.clip(14.0 + 0.8 * p90_de, 14.0, 32.0))
    color_seg = felzenszwalb_mesh_segmentation(
        M, fa, f0, f1, edge_de[ii] if len(ii) > 0 else np.zeros(0), same_mat,
        k_scale=k_scale, min_area_rel=0.0025,
    )

    # Ensure each colour region is face-connected
    n_regions = int(color_seg.max()) + 1 if M > 0 else 0

    # Colour boundary edges = segmentation region borders with real perceptual contrast OR sharp raw jump
    seg_bnd = np.zeros(E, dtype=bool)
    if len(ii) > 0:
        seg_diff = color_seg[f0] != color_seg[f1]
        # Require either material change, or seg border with meaningful mean/local Delta-E
        # Compute per-region mean Lab to filter out arbitrary low-contrast internal cuts
        reg_lab = np.zeros((n_regions, 3), dtype=np.float64)
        reg_area = np.zeros(n_regions, dtype=np.float64)
        np.add.at(reg_lab, color_seg, face_lab * fa[:, None])
        np.add.at(reg_area, color_seg, fa)
        reg_lab /= np.maximum(reg_area[:, None], 1e-18)
        reg_de = delta_e_lab(reg_lab[color_seg[f0]], reg_lab[color_seg[f1]])
        seg_bnd[ii] = seg_diff & ((reg_de >= de_edge_thresh) | (edge_de[ii] >= de_edge_thresh) | (~same_mat))

    # Also include strong direct Delta-E jumps (>= 18) even inside large gradients
    color_edge_mask = mat_bnd_mask | seg_bnd | ((edge_de >= max(de_edge_thresh * 1.5, 18.0)) & (np.arange(E) >= 0))
    # Only keep interior edges
    is_int = np.zeros(E, dtype=bool)
    is_int[ii] = True
    color_edge_mask &= is_int

    on_geom_mask = color_edge_mask & near_crease_edge
    new_color_mask = color_edge_mask & (~near_crease_edge)

    col_len = float(elen[color_edge_mask].sum())
    on_geom_len = float(elen[on_geom_mask].sum())
    new_col_len = float(elen[new_color_mask].sum())
    geom_len = float(elen[geom_crease_mask].sum())

    # 3. Extract colour feature curves (structure format) & colour landmark regions (rings format)
    color_curves = _chain_edges_to_polylines(mesh.V, topo["edges"][color_edge_mask])
    new_color_curves = _chain_edges_to_polylines(mesh.V, topo["edges"][new_color_mask])

    center = 0.5 * (mesh.V.min(0) + mesh.V.max(0))
    diag = max(mesh.diag, 1e-9)
    cen_f = mesh.V[mesh.F].mean(axis=1)

    color_landmarks: list[dict[str, Any]] = []
    if n_regions > 1:
        reg_lab = np.zeros((n_regions, 3), dtype=np.float64)
        reg_area = np.zeros(n_regions, dtype=np.float64)
        np.add.at(reg_lab, color_seg, face_lab * fa[:, None])
        np.add.at(reg_area, color_seg, fa)
        reg_lab /= np.maximum(reg_area[:, None], 1e-18)

        # Build region adjacency to measure contrast against neighbours & geometric crease coincidence
        reg_nbr_de: dict[int, list[float]] = {}
        reg_bnd_len = np.zeros(n_regions, dtype=np.float64)
        reg_bnd_geom = np.zeros(n_regions, dtype=np.float64)
        if len(ii) > 0:
            diff_k = np.nonzero(color_seg[f0] != color_seg[f1])[0]
            for k in diff_k:
                e = int(ii[k])
                ra, rb = int(color_seg[f0[k]]), int(color_seg[f1[k]])
                de_ab = float(delta_e_lab(reg_lab[ra], reg_lab[rb]))
                reg_nbr_de.setdefault(ra, []).append(de_ab)
                reg_nbr_de.setdefault(rb, []).append(de_ab)
                el = float(elen[e])
                reg_bnd_len[ra] += el
                reg_bnd_len[rb] += el
                if near_crease_edge[e]:
                    reg_bnd_geom[ra] += el
                    reg_bnd_geom[rb] += el

        # Compact, high-contrast regions (< 15% of surface area, >= 0.08% area, mean nbr dE >= 14)
        for r in range(n_regions):
            ashare = float(reg_area[r] / tot_area)
            if ashare < 0.0008 or ashare > 0.18:
                continue
            ndes = reg_nbr_de.get(r, [])
            if not ndes:
                continue
            mean_de = float(np.mean(ndes))
            if mean_de < 14.0:
                continue
            rfaces = np.nonzero(color_seg == r)[0]
            pos_w = np.average(cen_f[rfaces], axis=0, weights=np.maximum(fa[rfaces], 1e-12))
            pos_n = (pos_w - center) / diag
            rad_n = float(np.sqrt(reg_area[r] / np.pi) / diag)
            geom_ov = float(reg_bnd_geom[r] / max(reg_bnd_len[r], 1e-12))
            color_landmarks.append({
                "name": f"color_lm_{len(color_landmarks):02d}",
                "kind": "color_region",
                "pos_world": np.round(pos_w, 5).tolist(),
                "pos_norm": np.round(pos_n, 5).tolist(),
                "radius_norm": round(rad_n, 5),
                "area_share": round(ashare, 5),
                "delta_e": round(mean_de, 2),
                "geom_crease_overlap": round(geom_ov, 3),
                "is_color_only": bool(geom_ov < 0.35),
                "n_faces": int(len(rfaces)),
            })

    # Sort landmarks by contrast * visual salience (color-only first, then delta_e)
    color_landmarks.sort(key=lambda x: (-int(x["is_color_only"]), -x["delta_e"], -x["area_share"]))
    n_new_lm = sum(1 for x in color_landmarks if x["is_color_only"])

    stats = {
        "has_texture": True,
        "n_color_regions": int(n_regions),
        "n_color_curves": int(len(color_curves)),
        "n_new_color_curves": int(len(new_color_curves)),
        "n_color_landmarks": int(len(color_landmarks)),
        "n_new_color_landmarks": int(n_new_lm),
        "color_edge_len_norm": round(col_len / sqrt_area, 4),
        "geom_crease_len_norm": round(geom_len / sqrt_area, 4),
        "pct_color_on_geom": round(100.0 * on_geom_len / max(col_len, 1e-12), 1),
        "pct_color_new": round(100.0 * new_col_len / max(col_len, 1e-12), 1),
        "mean_boundary_de": round(float(edge_de[color_edge_mask].mean()) if np.any(color_edge_mask) else 0.0, 2),
        "p90_grad_de": round(float(np.percentile(face_grad, 90)) if M > 0 else 0.0, 2),
    }

    return {
        "has_texture": True,
        "face_lab": face_lab,
        "face_rgb": face_rgb,
        "v_lab": v_lab,
        "face_grad": face_grad,
        "edge_de": edge_de,
        "color_seg": color_seg,
        "color_edge_mask": color_edge_mask,
        "material_edge_mask": mat_bnd_mask,
        "new_color_edge_mask": new_color_mask,
        "geom_crease_mask": geom_crease_mask,
        "color_curves": color_curves,
        "new_color_curves": new_color_curves,
        "color_landmarks": color_landmarks,
        "stats": stats,
    }
