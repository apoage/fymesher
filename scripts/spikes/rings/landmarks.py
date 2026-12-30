"""Persistent landmark extraction, bilateral symmetry detection, classification, and decline gate."""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from common import MeshData, boundary_vertices, vertex_adjacency_list


@dataclass
class Landmark:
    id: str
    kind: str                  # "socket" | "protrusion" | "handle"
    vertex: int
    pos_norm: list[float]
    pos_world: list[float]
    radius_norm: float
    persistence_rel: float
    confidence: float
    source_field: str
    symmetry_role: str = "unpaired"  # "midline" | "paired" | "unpaired"
    paired_with: str | None = None
    basin_vertices: list[int] | None = None

    def to_public_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("basin_vertices", None)
        return d


def extract_persistent_extrema(
    field: np.ndarray,
    nbrs: list[list[int]],
    Vn: np.ndarray,
    vert_area: np.ndarray,
    mode: str = "max",
    min_pers_rel: float = 0.12,
    min_sep: float = 0.055,
    max_keep: int = 16,
    exclude_mask: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Exact 0D topological persistence on the mesh vertex graph (elder-rule Union-Find).

    mode='max' runs superlevel filtration (high -> low) to extract persistent local maxima.
    mode='min' runs sublevel filtration (low -> high) to extract persistent local minima.
    """
    n = len(field)
    f = field.astype(np.float64) if mode == "max" else (-field.astype(np.float64))
    p02, p98 = np.percentile(f, [2.0, 98.0])
    scale = max(float(p98 - p02), 1e-9)

    order = np.argsort(-f, kind="mergesort")  # descending in f
    parent = np.full(n, -1, dtype=np.int64)
    # Each component root stores the birth vertex (highest f in component)
    comp_birth = np.full(n, -1, dtype=np.int64)
    active = np.zeros(n, dtype=bool)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    deaths: list[tuple[int, float, float, int]] = []  # (birth_v, birth_f, saddle_f, saddle_v)

    for v in order:
        vi = int(v)
        active[vi] = True
        parent[vi] = vi
        comp_birth[vi] = vi

        adj_roots: set[int] = set()
        for nb in nbrs[vi]:
            if active[nb]:
                adj_roots.add(find(nb))

        if not adj_roots:
            continue

        # Elder rule: component with highest birth value survives
        roots_list = sorted(adj_roots, key=lambda r: (f[comp_birth[r]], -comp_birth[r]), reverse=True)
        elder = roots_list[0]
        parent[vi] = elder

        for r in roots_list[1:]:
            bv = int(comp_birth[r])
            deaths.append((bv, float(f[bv]), float(f[vi]), vi))
            parent[r] = elder

    # Global maximum survives forever -> assign full dynamic range as persistence
    seen_births = {d[0] for d in deaths}
    global_roots = {find(int(order[0]))}
    for r in global_roots:
        bv = int(comp_birth[r])
        if bv not in seen_births:
            deaths.append((bv, float(f[bv]), float(f[order[-1]]), int(order[-1])))

    # Filter by relative persistence threshold
    raw_cands = []
    for bv, bf, sf, sv in deaths:
        if exclude_mask is not None and exclude_mask[bv]:
            continue
        pers = bf - sf
        pers_rel = pers / scale
        if pers_rel >= min_pers_rel:
            raw_cands.append((pers_rel, bf, bv, sf, sv))

    # Sort strongest first, then apply spatial non-max suppression (`min_sep`)
    raw_cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
    kept: list[dict[str, Any]] = []
    for pers_rel, bf, bv, sf, sv in raw_cands:
        p = Vn[bv]
        if any(float(np.linalg.norm(p - Vn[k["vertex"]])) < min_sep for k in kept):
            continue
        # Grow basin down to half-prominence level via BFS on mesh graph
        half_lvl = sf + 0.45 * (bf - sf)
        basin = [bv]
        visited = {bv}
        head = 0
        max_basin = max(60, n // 15)
        while head < len(basin) and len(basin) < max_basin:
            cur = basin[head]
            head += 1
            for nb in nbrs[cur]:
                if nb not in visited and f[nb] >= half_lvl:
                    visited.add(nb)
                    basin.append(nb)
        b_area = float(np.sum(vert_area[basin]))
        rad = float(np.clip(math.sqrt(max(b_area, 1e-8) / math.pi), 0.022, 0.14))
        kept.append({
            "vertex": bv,
            "pos_norm": Vn[bv].tolist(),
            "value": float(field[bv]),
            "saddle_value": float(sf if mode == "max" else -sf),
            "persistence_rel": float(pers_rel),
            "radius_norm": rad,
            "basin_vertices": basin,
        })
        if len(kept) >= max_keep:
            break
    return kept


def detect_bilateral_symmetry(
    md: MeshData,
    n_samples: int = 3500,
    trim_frac: float = 0.72,
    seed: int = 1,
) -> dict[str, Any]:
    """Detect best bilateral reflection symmetry plane (normal, offset) via multi-start + trimmed ICP.

    Using a trimmed 72% Chamfer distance makes the plane robust to asymmetric tails (fox) or
    tilted plinths (Helen Keller bust).
    """
    rng = np.random.default_rng(seed)
    n_v = len(md.Vn)
    if n_v > n_samples:
        # Area-weighted sample of mesh vertices
        v_area = np.zeros(n_v, dtype=np.float64)
        for k in range(3):
            np.add.at(v_area, md.F[:, k], md.FA / 3.0)
        probs = v_area / np.maximum(v_area.sum(), 1e-15)
        idx = rng.choice(n_v, size=n_samples, replace=False, p=probs)
        pts = md.Vn[idx]
    else:
        pts = md.Vn

    tree = cKDTree(md.Vn)
    mean_pt = pts.mean(axis=0)
    cov = np.cov((pts - mean_pt).T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Candidate normals: 3 world axes + 3 PCA axes + 18 Fibonacci hemisphere directions
    cands: list[np.ndarray] = [
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        eigvecs[:, 0], eigvecs[:, 1], eigvecs[:, 2],
    ]
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(18):
        z = (i + 0.5) / 18.0
        r = math.sqrt(max(0.0, 1.0 - z * z))
        th = golden * i
        cands.append(np.array([r * math.cos(th), r * math.sin(th), z]))

    def eval_plane(n_vec: np.ndarray, d_off: float) -> tuple[float, np.ndarray]:
        n_u = n_vec / max(float(np.linalg.norm(n_vec)), 1e-12)
        signed = pts @ n_u - d_off
        reflected = pts - 2.0 * signed[:, None] * n_u[None, :]
        dists, _ = tree.query(reflected, k=1)
        k_trim = max(10, int(len(dists) * trim_frac))
        trimmed = np.partition(dists, k_trim - 1)[:k_trim]
        return float(np.mean(trimmed)), dists

    scored = []
    for n0 in cands:
        n_u = n0 / max(float(np.linalg.norm(n0)), 1e-12)
        # Test median projection offset (robust to asymmetric tail!)
        d_med = float(np.median(pts @ n_u))
        d_mean = float(mean_pt @ n_u)
        s1, _ = eval_plane(n_u, d_med)
        s2, _ = eval_plane(n_u, d_mean)
        if s1 <= s2:
            scored.append((s1, n_u, d_med))
        else:
            scored.append((s2, n_u, d_mean))

    scored.sort(key=lambda x: x[0])

    # Refine top 4 candidates via trimmed reflection-ICP
    best_score = 1e9
    best_n = np.array([1.0, 0.0, 0.0])
    best_d = 0.0
    best_dists = np.ones(len(pts))

    for _, n_init, d_init in scored[:4]:
        n_cur = n_init.copy()
        d_cur = float(d_init)
        for _ in range(10):
            signed = pts @ n_cur - d_cur
            reflected = pts - 2.0 * signed[:, None] * n_cur[None, :]
            dists, nn_idx = tree.query(reflected, k=1)
            q_pts = md.Vn[nn_idx]
            # Keep trimmed inliers with non-tiny distance from plane
            thresh = float(np.quantile(dists, trim_frac))
            inlier = (dists <= thresh) & (np.linalg.norm(pts - q_pts, axis=1) > 0.04)
            if np.sum(inlier) < 30:
                break
            diffs = pts[inlier] - q_pts[inlier]
            # Orient diffs consistently with n_cur
            signs = np.where((diffs @ n_cur) >= 0.0, 1.0, -1.0)
            diffs_o = diffs * signs[:, None]
            # Weighted average normal (each reflection pair's difference vector is parallel to plane normal!)
            w = 1.0 / (dists[inlier] + 0.01)
            n_new = np.sum(diffs_o * w[:, None], axis=0)
            n_norm = float(np.linalg.norm(n_new))
            if n_norm < 1e-9:
                break
            n_cur = n_new / n_norm
            mids = 0.5 * (pts[inlier] + q_pts[inlier])
            d_cur = float(np.average(mids @ n_cur, weights=w))
        sc, full_d = eval_plane(n_cur, d_cur)
        if sc < best_score:
            best_score = sc
            best_n = n_cur
            best_d = d_cur
            best_dists = full_d

    # Canonical sign for plane normal (largest abs component positive)
    max_ax = int(np.argmax(np.abs(best_n)))
    if best_n[max_ax] < 0:
        best_n = -best_n
        best_d = -best_d

    return {
        "normal": best_n.tolist(),
        "offset": float(best_d),
        "asym_trimmed_mean": float(best_score),
        "asym_med": float(np.median(best_dists)),
        "asym_p80": float(np.percentile(best_dists, 80.0)),
        "asym_p85": float(np.percentile(best_dists, 85.0)),
    }


def compute_organic_gate_metrics(md: MeshData) -> dict[str, Any]:
    """Compute cheap geometric properties used by the DECLINE gate (PCA shape, planarity, sharp creases, genus)."""
    # 1. PCA extent ratios (area-weighted)
    fc = md.Vn[md.F].mean(axis=1)
    w = np.maximum(md.FA, 1e-15)
    w /= w.sum()
    mu = np.sum(fc * w[:, None], axis=0)
    xc = fc - mu
    cov = (xc * w[:, None]).T @ xc
    evals = np.sort(np.maximum(np.linalg.eigvalsh(cov), 1e-15))[::-1]
    sigmas = np.sqrt(evals)
    pca_ratio_2 = float(sigmas[1] / sigmas[0])
    pca_ratio_3 = float(sigmas[2] / sigmas[0])

    # 2. Dihedral crease share (> 35 deg) & planar area share (normal quantization clusters within 5 deg)
    n_v = len(md.Vn)
    e01 = np.sort(md.F[:, [0, 1]], axis=1)
    e12 = np.sort(md.F[:, [1, 2]], axis=1)
    e20 = np.sort(md.F[:, [2, 0]], axis=1)
    all_e = np.vstack([e01, e12, e20])
    f_ids = np.tile(np.arange(len(md.F)), 3)
    keys = all_e[:, 0].astype(np.int64) * n_v + all_e[:, 1].astype(np.int64)
    order = np.argsort(keys)
    keys_s = keys[order]
    f_s = f_ids[order]
    # Interior manifold edges have consecutive equal keys (pair)
    same = keys_s[:-1] == keys_s[1:]
    idx_pair = np.where(same)[0]
    if len(idx_pair) > 0:
        f1 = f_s[idx_pair]
        f2 = f_s[idx_pair + 1]
        dots = np.clip(np.einsum("ij,ij->i", md.FN[f1], md.FN[f2]), -1.0, 1.0)
        dihedrals_deg = np.degrees(np.arccos(dots))
        crease_35_share = float(np.mean(dihedrals_deg > 35.0))
        flat_2deg_share = float(np.mean(dihedrals_deg < 2.0))
    else:
        crease_35_share = 0.0
        flat_2deg_share = 0.0

    # Quantized normal histogram (5-deg bins): CAD objects concentrate area on a handful of planes!
    # Map normal to spherical grid (theta, phi) in 5-deg cells; count area in cells >= 3% of total area
    nx, ny, nz = md.FN[:, 0], md.FN[:, 1], md.FN[:, 2]
    phi = np.floor((np.arctan2(ny, nx) + math.pi) / math.radians(6.0)).astype(np.int64)
    theta = np.floor(np.arccos(np.clip(nz, -1.0, 1.0)) / math.radians(6.0)).astype(np.int64)
    cell_keys = theta * 1000 + phi
    uniq_c, inv_c = np.unique(cell_keys, return_inverse=True)
    cell_area = np.bincount(inv_c, weights=md.FA) / max(float(md.FA.sum()), 1e-15)
    planar_area_share = float(np.sum(cell_area[cell_area >= 0.03]))

    # 3. Topology / Euler / boundary loops
    uniq_e, cnt_e = np.unique(keys_s, return_counts=True)
    n_edges = len(uniq_e)
    n_bnd_edges = int(np.sum(cnt_e == 1))
    n_nm_edges = int(np.sum(cnt_e > 2))
    euler = len(md.Vn) - n_edges + len(md.F)
    bnd_share = float(n_bnd_edges / max(n_edges, 1))
    # Approximate genus (exact for closed manifold)
    genus_est = max(0, int(round((2 - euler) / 2))) if n_bnd_edges == 0 and n_nm_edges == 0 else 0

    return {
        "pca_ratio_2": pca_ratio_2,
        "pca_ratio_3": pca_ratio_3,
        "crease_35_share": crease_35_share,
        "flat_2deg_share": flat_2deg_share,
        "planar_area_share": planar_area_share,
        "boundary_edges": n_bnd_edges,
        "boundary_edge_share": bnd_share,
        "nonmanifold_edges": n_nm_edges,
        "euler": int(euler),
        "genus_est": genus_est,
    }


def _boundary_exclusion_mask(md: MeshData, margin: float = 0.035) -> np.ndarray:
    """Exclude vertices within `margin` (in diag units) of open mesh boundaries (e.g. cut back of bust)."""
    bnd_v = boundary_vertices(md.F, len(md.Vn))
    mask = np.zeros(len(md.Vn), dtype=bool)
    if len(bnd_v) == 0:
        return mask
    tree = cKDTree(md.Vn[bnd_v])
    d, _ = tree.query(md.Vn, k=1)
    mask[d < margin] = True
    return mask


def _planar_region_exclusion_mask(md: MeshData, min_cell_area: float = 0.04, margin: float = 0.025) -> np.ndarray:
    """Exclude vertices lying on or immediately next to large flat planar slabs (e.g., bust plinths)."""
    nx, ny, nz = md.FN[:, 0], md.FN[:, 1], md.FN[:, 2]
    phi = np.floor((np.arctan2(ny, nx) + math.pi) / math.radians(6.0)).astype(np.int64)
    theta = np.floor(np.arccos(np.clip(nz, -1.0, 1.0)) / math.radians(6.0)).astype(np.int64)
    cell_keys = theta * 1000 + phi
    _, inv_c = np.unique(cell_keys, return_inverse=True)
    cell_area = np.bincount(inv_c, weights=md.FA) / max(float(md.FA.sum()), 1e-15)
    planar_faces = cell_area[inv_c] >= min_cell_area
    mask = np.zeros(len(md.Vn), dtype=bool)
    if not np.any(planar_faces):
        return mask
    p_verts = np.unique(md.F[planar_faces].ravel())
    tree = cKDTree(md.Vn[p_verts])
    d, _ = tree.query(md.Vn, k=1)
    mask[d < margin] = True
    return mask


def pair_landmarks_across_symmetry(
    landmarks: list[Landmark],
    sym: dict[str, Any],
    midline_tol: float = 0.024,
    pair_tol: float = 0.085,
) -> list[Landmark]:
    """Classify each landmark as midline, bilaterally paired, or unpaired across symmetry plane."""
    n = np.asarray(sym["normal"], dtype=np.float64)
    d = float(sym["offset"])
    pos = np.array([lm.pos_norm for lm in landmarks], dtype=np.float64) if landmarks else np.zeros((0, 3))

    for lm in landmarks:
        lm.symmetry_role = "unpaired"
        lm.paired_with = None

    if len(landmarks) == 0:
        return landmarks

    signed = pos @ n - d
    for i, lm in enumerate(landmarks):
        if abs(signed[i]) <= midline_tol:
            lm.symmetry_role = "midline"

    # Mutual nearest mirror partner of same kind on opposite sides of plane
    off_idx = [i for i, lm in enumerate(landmarks) if lm.symmetry_role != "midline"]
    matched: set[int] = set()
    candidates = []
    for ii in range(len(off_idx)):
        i = off_idx[ii]
        pi_ref = pos[i] - 2.0 * signed[i] * n
        for jj in range(ii + 1, len(off_idx)):
            j = off_idx[jj]
            if landmarks[i].kind != landmarks[j].kind:
                continue
            if signed[i] * signed[j] > 0:
                continue
            dist = float(np.linalg.norm(pi_ref - pos[j]))
            if dist <= pair_tol:
                candidates.append((dist, i, j))
    candidates.sort(key=lambda x: x[0])
    for dist, i, j in candidates:
        if i in matched or j in matched:
            continue
        matched.add(i)
        matched.add(j)
        landmarks[i].symmetry_role = "paired"
        landmarks[j].symmetry_role = "paired"
        landmarks[i].paired_with = landmarks[j].id
        landmarks[j].paired_with = landmarks[i].id
        # Boost confidence for symmetric pairs
        landmarks[i].confidence = min(1.0, landmarks[i].confidence * 1.25)
        landmarks[j].confidence = min(1.0, landmarks[j].confidence * 1.25)

    return landmarks


def extract_landmarks_per_field(
    md: MeshData,
    fields: dict[str, Any],
    sym: dict[str, Any],
) -> dict[str, list[Landmark]]:
    """Run topological persistence landmark extraction on EACH of the 4 candidate fields individually,
    plus a fused multi-field detector combining the best socket + protrusion signals."""
    nbrs = vertex_adjacency_list(md.F, len(md.Vn))
    vert_area = np.zeros(len(md.Vn), dtype=np.float64)
    for k in range(3):
        np.add.at(vert_area, md.F[:, k], md.FA / 3.0)
    bnd_mask = _boundary_exclusion_mask(md, margin=0.032)
    planar_mask = _planar_region_exclusion_mask(md, min_cell_area=0.045, margin=0.022)
    excl_mask = bnd_mask | planar_mask

    H_field = fields["ms_mean_curv"]["field"]
    H_s2 = fields["ms_mean_curv"]["s2"]
    ao_field = fields["vis_ao"]["field"]
    sdf_field = fields["sdf"]["field"]
    geo_field = fields["geo_centroid"]["field"]

    results: dict[str, list[Landmark]] = {}

    # 1. Multi-scale mean curvature alone: minima = sockets (H < -0.55), maxima = protrusions (H > 0.90)
    lms_curv: list[Landmark] = []
    curv_min = extract_persistent_extrema(H_field, nbrs, md.Vn, vert_area, mode="min", min_pers_rel=0.20, min_sep=0.055, max_keep=8, exclude_mask=excl_mask)
    for idx, c in enumerate(curv_min):
        if c["value"] < -0.55:
            vi = c["vertex"]
            lms_curv.append(Landmark(
                id=f"curv_sock_{idx}", kind="socket", vertex=vi,
                pos_norm=md.Vn[vi].tolist(), pos_world=md.V[vi].tolist(),
                radius_norm=c["radius_norm"], persistence_rel=c["persistence_rel"],
                confidence=min(1.0, 0.55 + 0.45 * min(1.0, c["persistence_rel"])),
                source_field="ms_mean_curv", basin_vertices=c["basin_vertices"],
            ))
    curv_max = extract_persistent_extrema(H_field, nbrs, md.Vn, vert_area, mode="max", min_pers_rel=0.22, min_sep=0.065, max_keep=10, exclude_mask=excl_mask)
    for idx, c in enumerate(curv_max):
        if c["value"] > 0.90:
            vi = c["vertex"]
            lms_curv.append(Landmark(
                id=f"curv_prot_{idx}", kind="protrusion", vertex=vi,
                pos_norm=md.Vn[vi].tolist(), pos_world=md.V[vi].tolist(),
                radius_norm=c["radius_norm"], persistence_rel=c["persistence_rel"],
                confidence=min(1.0, 0.55 + 0.45 * min(1.0, c["persistence_rel"])),
                source_field="ms_mean_curv", basin_vertices=c["basin_vertices"],
            ))
    results["ms_mean_curv"] = pair_landmarks_across_symmetry(lms_curv, sym)

    # 2. Visibility depth (AO = 1 - fymesher visibility) alone: maxima = sockets
    lms_vis: list[Landmark] = []
    ao_max = extract_persistent_extrema(ao_field, nbrs, md.Vn, vert_area, mode="max", min_pers_rel=0.14, min_sep=0.055, max_keep=10, exclude_mask=excl_mask)
    for idx, c in enumerate(ao_max):
        if c["value"] >= 0.12:
            vi = c["vertex"]
            lms_vis.append(Landmark(
                id=f"vis_sock_{idx}", kind="socket", vertex=vi,
                pos_norm=md.Vn[vi].tolist(), pos_world=md.V[vi].tolist(),
                radius_norm=c["radius_norm"], persistence_rel=c["persistence_rel"],
                confidence=min(1.0, 0.5 + 0.5 * min(1.0, c["persistence_rel"])),
                source_field="vis_ao", basin_vertices=c["basin_vertices"],
            ))
    results["vis_ao"] = pair_landmarks_across_symmetry(lms_vis, sym)

    # 3. Shape Diameter Function (SDF) alone: minima = thin protrusions
    lms_sdf: list[Landmark] = []
    sdf_min = extract_persistent_extrema(sdf_field, nbrs, md.Vn, vert_area, mode="min", min_pers_rel=0.18, min_sep=0.065, max_keep=10, exclude_mask=excl_mask)
    for idx, c in enumerate(sdf_min):
        if c["value"] < 0.70:
            vi = c["vertex"]
            lms_sdf.append(Landmark(
                id=f"sdf_prot_{idx}", kind="protrusion", vertex=vi,
                pos_norm=md.Vn[vi].tolist(), pos_world=md.V[vi].tolist(),
                radius_norm=c["radius_norm"], persistence_rel=c["persistence_rel"],
                confidence=min(1.0, 0.5 + 0.5 * min(1.0, c["persistence_rel"])),
                source_field="sdf", basin_vertices=c["basin_vertices"],
            ))
    results["sdf"] = pair_landmarks_across_symmetry(lms_sdf, sym)

    # 4. Centroid geodesic distance alone: maxima = extremal protrusions
    lms_geo: list[Landmark] = []
    geo_max = extract_persistent_extrema(geo_field, nbrs, md.Vn, vert_area, mode="max", min_pers_rel=0.10, min_sep=0.075, max_keep=10, exclude_mask=excl_mask)
    for idx, c in enumerate(geo_max):
        vi = c["vertex"]
        lms_geo.append(Landmark(
            id=f"geo_prot_{idx}", kind="protrusion", vertex=vi,
            pos_norm=md.Vn[vi].tolist(), pos_world=md.V[vi].tolist(),
            radius_norm=c["radius_norm"], persistence_rel=c["persistence_rel"],
            confidence=min(1.0, 0.5 + 0.5 * min(1.0, c["persistence_rel"])),
            source_field="geo_centroid", basin_vertices=c["basin_vertices"],
        ))
    results["geo_centroid"] = pair_landmarks_across_symmetry(lms_geo, sym)

    # 5. Fused multi-field detector:
    #    Keep socket and protrusion budgets balanced (so deep armpit AO never crowds out
    #    anatomical protrusions like snout/legs/ears), and require genuine concavity for sockets.
    # Protrusions: primary anchor = ms_mean_curv maxima (sharply localized on nose/snout/ears/horns/limbs),
    # confirmed by SDF/geo_centroid; add SDF/geo-only tips only when > 0.085 away from any curv_max.
    prot_list: list[Landmark] = []
    for c in curv_max:
        vi = c["vertex"]
        if H_field[vi] <= 0.90:
            continue
        p = md.Vn[vi]
        if any(float(np.linalg.norm(p - np.asarray(lm.pos_norm))) < 0.062 for lm in prot_list):
            continue
        sdf_bonus = 0.30 * max(0.0, 0.65 - float(sdf_field[vi]))
        geo_bonus = 0.20 * float(geo_field[vi] / max(float(geo_field.max()), 1e-6))
        conf = min(1.0, 0.48 + 0.38 * min(1.0, c["persistence_rel"] + sdf_bonus + geo_bonus))
        prot_list.append(Landmark(
            id=f"prot_{len(prot_list)}", kind="protrusion", vertex=vi,
            pos_norm=md.Vn[vi].tolist(), pos_world=md.V[vi].tolist(),
            radius_norm=c["radius_norm"], persistence_rel=c["persistence_rel"],
            confidence=conf, source_field="fused(curv)", basin_vertices=c["basin_vertices"],
        ))
    # Rescue extreme limb/tail tips found by geo_centroid or SDF that curv_max missed (e.g. blunt paws/tail)
    for src_tag, cand_list in (("geo", geo_max), ("sdf", sdf_min)):
        for c in cand_list:
            vi = c["vertex"]
            if H_field[vi] <= 0.35 or c["persistence_rel"] < 0.16:
                continue
            p = md.Vn[vi]
            if any(float(np.linalg.norm(p - np.asarray(lm.pos_norm))) < 0.085 for lm in prot_list):
                continue
            conf = min(1.0, 0.45 + 0.38 * min(1.0, c["persistence_rel"]))
            prot_list.append(Landmark(
                id=f"prot_{len(prot_list)}", kind="protrusion", vertex=vi,
                pos_norm=md.Vn[vi].tolist(), pos_world=md.V[vi].tolist(),
                radius_norm=c["radius_norm"], persistence_rel=c["persistence_rel"],
                confidence=conf, source_field=f"fused({src_tag})", basin_vertices=c["basin_vertices"],
            ))

    # Sockets: negative multi-scale mean curvature boosted by visibility depth (keeps genuine eyes/mouth)
    ao_max_v = max(float(np.percentile(ao_field, 98.0)), 0.15)
    sock_score = np.maximum(-H_field, 0.0) * (1.0 + 0.50 * np.clip(ao_field / ao_max_v, 0.0, 1.5))
    sock_cands = extract_persistent_extrema(
        sock_score, nbrs, md.Vn, vert_area,
        mode="max", min_pers_rel=0.20, min_sep=0.052, max_keep=8, exclude_mask=excl_mask,
    )
    # Also rescue midline/paired high-visibility sockets (like Lincoln's mouth) when not strongly convex
    for c in ao_max:
        if c["value"] >= 0.24 and c["persistence_rel"] >= 0.20:
            vi = c["vertex"]
            if H_s2[vi] <= 0.9:
                p = md.Vn[vi]
                if not any(float(np.linalg.norm(p - np.asarray(sc_c["pos_norm"]))) < 0.052 for sc_c in sock_cands):
                    sock_cands.append(c)

    sock_list: list[Landmark] = []
    for c in sock_cands:
        vi = c["vertex"]
        h_val = float(H_field[vi])
        ao_val = float(ao_field[vi])
        if not (h_val < -0.55 or (h_val < 0.40 and ao_val >= 0.24)):
            continue
        p = md.Vn[vi]
        # Suppress concave collars tightly hugging a much stronger protrusion (e.g. ear/horn base)
        is_collar = False
        for pr in prot_list:
            d_pr = float(np.linalg.norm(p - np.asarray(pr.pos_norm)))
            if d_pr < 0.092 and ao_val < 0.38 and h_val > -2.5:
                is_collar = True
                break
        if is_collar:
            continue
        conf = min(1.0, 0.42 + 0.33 * min(1.0, c["persistence_rel"]) + 0.25 * min(1.0, ao_val))
        sock_list.append(Landmark(
            id=f"sock_{len(sock_list)}", kind="socket", vertex=vi,
            pos_norm=md.Vn[vi].tolist(), pos_world=md.V[vi].tolist(),
            radius_norm=c["radius_norm"], persistence_rel=c["persistence_rel"],
            confidence=conf, source_field="fused(curv+vis)", basin_vertices=c["basin_vertices"],
        ))

    def _select_balanced(lms: list[Landmark], cap: int, allow_unpaired_pers: float) -> list[Landmark]:
        lms = pair_landmarks_across_symmetry(lms, sym, midline_tol=0.026, pair_tol=0.085)
        kept_raw = [
            lm for lm in lms
            if lm.symmetry_role == "paired"
            or (lm.symmetry_role == "midline" and lm.persistence_rel >= 0.18)
            or (lm.persistence_rel >= allow_unpaired_pers)
        ]
        if len(kept_raw) <= cap:
            return kept_raw
        by_id = {lm.id: lm for lm in kept_raw}
        seen: set[str] = set()
        units: list[tuple[float, list[Landmark]]] = []
        for lm in kept_raw:
            if lm.id in seen:
                continue
            if lm.paired_with and lm.paired_with in by_id:
                o = by_id[lm.paired_with]
                seen.add(lm.id); seen.add(o.id)
                units.append((1.35 * max(lm.persistence_rel, o.persistence_rel) + 0.5 * (lm.confidence + o.confidence), [lm, o]))
            else:
                seen.add(lm.id)
                units.append((lm.persistence_rel + lm.confidence, [lm]))
        units.sort(key=lambda x: x[0], reverse=True)
        out_l: list[Landmark] = []
        for _, grp in units:
            if len(out_l) + len(grp) <= cap:
                out_l.extend(grp)
        return out_l

    sel_socks = _select_balanced(sock_list, cap=5, allow_unpaired_pers=0.80)
    sel_prots = _select_balanced(prot_list, cap=9, allow_unpaired_pers=0.35)
    pruned = sel_socks + sel_prots

    for idx, lm in enumerate(pruned):
        lm.id = f"L{idx}_{lm.kind[:4]}"
    pruned = pair_landmarks_across_symmetry(pruned, sym, midline_tol=0.026, pair_tol=0.085)
    results["fused"] = pruned
    return results


def evaluate_decline_gate(
    gate_metrics: dict[str, Any],
    sym: dict[str, Any],
    fused_landmarks: list[Landmark],
) -> tuple[bool, list[str]]:
    """Part B.5 DECLINE rule: reject flat slabs, planar CAD, or shapes without stable bilateral landmarks."""
    reasons: list[str] = []
    if gate_metrics["pca_ratio_3"] < 0.10:
        reasons.append(f"flat_slab(pca_ratio_3={gate_metrics['pca_ratio_3']:.3f}<0.10)")
    if gate_metrics["planar_area_share"] >= 0.35:
        reasons.append(f"planar_cad(planar_area_share={gate_metrics['planar_area_share']:.3f}>=0.35)")
    if gate_metrics["genus_est"] >= 3 and gate_metrics["flat_2deg_share"] >= 0.30:
        reasons.append(
            f"machined_handles(genus={gate_metrics['genus_est']}>=3,flat2={gate_metrics['flat_2deg_share']:.3f}>=0.30)"
        )

    n_lm = len(fused_landmarks)
    n_paired = sum(1 for lm in fused_landmarks if lm.symmetry_role == "paired")
    n_sym = sum(1 for lm in fused_landmarks if lm.symmetry_role in ("paired", "midline"))
    if n_lm < 2:
        reasons.append(f"too_few_landmarks(n={n_lm}<2)")
    if n_paired < 2 and sym["asym_med"] > 0.035:
        reasons.append(f"no_bilateral_structure(paired={n_paired},asym_med={sym['asym_med']:.3f})")
    if n_sym < 2:
        reasons.append(f"insufficient_symmetric_landmarks(n_sym={n_sym}<2)")

    return (len(reasons) == 0), reasons


def score_landmarks_against_gt(
    detected: list[Landmark],
    gt_landmarks: list[dict[str, Any]],
    match_tol: float = 0.075,
    kind_aware: bool = False,
) -> dict[str, Any]:
    """Match detected landmarks to pre-run modeller GT within `match_tol` (bbox diagonal units)."""
    n_gt = len(gt_landmarks)
    n_det = len(detected)
    if n_gt == 0:
        return {
            "n_gt": 0, "n_det": n_det, "found": 0, "missed": 0, "spurious": n_det,
            "recall": 1.0 if n_det == 0 else 0.0, "precision": 1.0 if n_det == 0 else 0.0,
            "mean_err": None, "matches": [], "missed_names": [],
        }
    if n_det == 0:
        return {
            "n_gt": n_gt, "n_det": 0, "found": 0, "missed": n_gt, "spurious": 0,
            "recall": 0.0, "precision": 0.0, "mean_err": None, "matches": [],
            "missed_names": [g["name"] for g in gt_landmarks],
        }

    pairs = []
    for gi, g in enumerate(gt_landmarks):
        gp = np.asarray(g["pos_norm"], dtype=np.float64)
        for di, d in enumerate(detected):
            if kind_aware and d.kind != g["kind"]:
                continue
            dp = np.asarray(d.pos_norm, dtype=np.float64)
            dist = float(np.linalg.norm(gp - dp))
            if dist <= match_tol:
                pairs.append((dist, gi, di))
    pairs.sort(key=lambda x: x[0])

    used_g: set[int] = set()
    used_d: set[int] = set()
    matches = []
    for dist, gi, di in pairs:
        if gi in used_g or di in used_d:
            continue
        used_g.add(gi)
        used_d.add(di)
        matches.append({
            "gt_name": gt_landmarks[gi]["name"],
            "gt_kind": gt_landmarks[gi]["kind"],
            "det_id": detected[di].id,
            "det_kind": detected[di].kind,
            "dist_norm": round(dist, 4),
            "kind_match": gt_landmarks[gi]["kind"] == detected[di].kind,
        })

    found = len(matches)
    missed = n_gt - found
    spurious = n_det - found
    missed_names = [gt_landmarks[i]["name"] for i in range(n_gt) if i not in used_g]
    mean_err = float(np.mean([m["dist_norm"] for m in matches])) if matches else None

    return {
        "n_gt": n_gt,
        "n_det": n_det,
        "found": found,
        "missed": missed,
        "spurious": spurious,
        "recall": round(found / n_gt, 3),
        "precision": round(found / max(n_det, 1), 3),
        "mean_err": round(mean_err, 4) if mean_err is not None else None,
        "matches": matches,
        "missed_names": missed_names,
    }
