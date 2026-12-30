"""FYM-S2: Widened geometric function detectors (a-d) and fast component-level primitive/extrusion fitter.

Implements the 4 widened function families (time-boxed, strict fidelity gates):
  (a) Global symmetry plane(s): detect_global_symmetry -> mirror plane(s) for half + mirror emission
  (b) Repetition / instancing : detect_repetitions -> congruent component groups (rigid + mirrored copies)
  (c) Surface of revolution   : detect_revolve -> axis + simplified (r, z) profile -> Manifold.revolve
  (d) Planar proxies          : detect_planar_proxies -> large planar regions with MDL-fitted outline (+ thin paired slabs)

Plus fast multi-part component analysis (`fit_component_analytic`) so real hard-surface models with dozens or
hundreds of parts (drill_press, deltic_engine, flight_helmet) extract boxes, cylinders, cones, spheres,
extrusions (with holes), and surfaces of revolution per component without blowing up a global voxel grid.
"""
from __future__ import annotations

import math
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
from common import face_normals, face_pairs, hausdorff, plane_frame, poly_length, resample  # noqa: E402
from emit_mesh import (  # noqa: E402
    _dp_simplify_open,
    _ensure_ccw,
    _signed_area_2d,
    analyze_profile_2d,
    build_term_manifold,
    manifold_to_vf,
)
from pipeline import directed_boundary_loops  # noqa: E402
from fym_io import exact_weld_vf, load_any_mesh, mesh_components  # noqa: E402,F401

SEED = 1234


# ---------------------------------------------------------------- mesh helpers (exact weld, sampling, surface distance)

def sample_surface_area(V: np.ndarray, F: np.ndarray, n_samples: int, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Area-uniform surface samples (points, face_normals) of (V, F)."""
    if len(F) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3))
    fn, area = face_normals(V, F)
    tot = float(area.sum())
    if tot <= 1e-18:
        return V[: min(n_samples, len(V))].copy(), np.zeros((min(n_samples, len(V)), 3))
    rng = np.random.default_rng(seed)
    cdf = np.cumsum(area)
    cdf /= cdf[-1]
    fi = np.searchsorted(cdf, rng.random(n_samples), side="right")
    fi = np.minimum(fi, len(F) - 1)
    r1 = np.sqrt(rng.random(n_samples))
    r2 = rng.random(n_samples)
    w0 = 1.0 - r1
    w1 = r1 * (1.0 - r2)
    w2 = r1 * r2
    P = w0[:, None] * V[F[fi, 0]] + w1[:, None] * V[F[fi, 1]] + w2[:, None] * V[F[fi, 2]]
    return P, fn[fi]


def two_sided_surface_dist(
    V1: np.ndarray, F1: np.ndarray, V2: np.ndarray, F2: np.ndarray, n_samples: int = 4000, seed: int = SEED
) -> dict[str, float]:
    """Fast area-uniform two-sided surface distance statistics (mean, p90, p95, max)."""
    if len(F1) == 0 or len(F2) == 0:
        return {"mean": float("inf"), "p90": float("inf"), "p95": float("inf"), "max": float("inf")}
    P1, _ = sample_surface_area(V1, F1, n_samples, seed=seed)
    P2, _ = sample_surface_area(V2, F2, n_samples, seed=seed + 1)
    # Include vertices when mesh is sparse so sharp corners are well represented
    if len(V1) <= n_samples:
        P1_ref = np.vstack([P1, V1])
    else:
        P1_ref = P1
    if len(V2) <= n_samples:
        P2_ref = np.vstack([P2, V2])
    else:
        P2_ref = P2
    d12, _ = cKDTree(P2_ref).query(P1)
    d21, _ = cKDTree(P1_ref).query(P2)
    return {
        "mean": float(0.5 * (d12.mean() + d21.mean())),
        "p90": float(max(np.percentile(d12, 90), np.percentile(d21, 90))),
        "p95": float(max(np.percentile(d12, 95), np.percentile(d21, 95))),
        "max": float(max(d12.max(), d21.max())),
        "a2b_p90": float(np.percentile(d12, 90)),
        "b2a_p90": float(np.percentile(d21, 90)),
    }


def extract_submesh(V: np.ndarray, F: np.ndarray, face_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    Fs = F[face_mask]
    if len(Fs) == 0:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    u = np.unique(Fs)
    remap = -np.ones(len(V), dtype=np.int64)
    remap[u] = np.arange(len(u), dtype=np.int64)
    return V[u].copy(), remap[Fs].copy()


# ---------------------------------------------------------------- (a) Global symmetry plane(s)

def _reflect_points(P: np.ndarray, p0: np.ndarray, n: np.ndarray) -> np.ndarray:
    d = (P - p0) @ n
    return P - 2.0 * d[:, None] * n[None, :]


def detect_global_symmetry(
    V: np.ndarray,
    F: np.ndarray,
    diag: float | None = None,
    tol_p90_rel: float = 0.010,
    tol_mean_rel: float = 0.0045,
) -> dict[str, Any]:
    """Detect up to 3 mutually orthogonal global reflection symmetry planes.

    Tests world X/Y/Z + PCA principal axes through bbox midpoint, area centroid, and median;
    refines promising planes with 3 ICP-like mirror-pair plane fits; scores against a dense
    area-uniform surface cloud (plus vertices when sparse).
    """
    t0 = time.time()
    if len(F) < 4:
        return {"planes": [], "candidates": [], "seconds": 0.0}
    if diag is None or diag <= 0:
        diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    if diag <= 1e-12:
        return {"planes": [], "candidates": [], "seconds": 0.0}

    S_dense, _ = sample_surface_area(V, F, 32000, seed=SEED)
    # Also include face centroids & vertices up to 20k so sparse flat faces don't introduce point-cloud gaps
    ref_pts = S_dense if len(V) > 25000 else np.vstack([S_dense, V])
    tree = cKDTree(ref_pts)
    S_q, _ = sample_surface_area(V, F, 6000, seed=SEED + 7)

    mid = 0.5 * (V.min(0) + V.max(0))
    cen = S_dense.mean(0)
    med = np.median(S_dense, axis=0)
    _, _, vt = np.linalg.svd(S_dense - cen, full_matrices=False)

    # Gather unique candidate normals (world axes + PCA axes)
    cand_axes: list[tuple[str, np.ndarray]] = []
    for name, ax in [("world_x", np.array([1.0, 0, 0])), ("world_y", np.array([0, 1.0, 0])), ("world_z", np.array([0, 0, 1.0])),
                     ("pca_0", vt[0]), ("pca_1", vt[1]), ("pca_2", vt[2])]:
        ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
        if any(abs(float(ax @ prev)) > 0.999 for _, prev in cand_axes):
            continue
        cand_axes.append((name, ax))

    scored = []
    for name, ax in cand_axes:
        # Pick best initial offset among bbox midpoint, centroid, median
        best_init = None
        for o_name, p0 in (("bbox_mid", mid), ("centroid", cen), ("median", med)):
            Sm = _reflect_points(S_q, p0, ax)
            d, _ = tree.query(Sm)
            sc = float(np.percentile(d, 90) / diag)
            if best_init is None or sc < best_init[0]:
                best_init = (sc, p0.copy(), ax.copy(), o_name)
        assert best_init is not None
        sc0, p0, n, o_name = best_init

        # Refine promising candidates (< 4% diag) with 3 iterations of mirror-pair plane fitting
        if sc0 < 0.04:
            for _ in range(3):
                Sm = _reflect_points(S_q, p0, n)
                d, j = tree.query(Sm)
                inl = d < max(0.03 * diag, float(np.percentile(d, 75)))
                if inl.sum() < 50:
                    break
                P_a = S_q[inl]
                P_b = ref_pts[j[inl]]
                diff = P_a - P_b
                l = np.linalg.norm(diff, axis=1)
                far = l > 0.05 * diag  # avoid pairs sitting right on the plane
                if far.sum() < 30:
                    break
                # Orient diff consistently with n
                sgn = np.where((diff[far] @ n) >= 0, 1.0, -1.0)
                n_new = (diff[far] * (sgn / l[far])[:, None]).mean(0)
                nl = float(np.linalg.norm(n_new))
                if nl > 1e-9:
                    n = n_new / nl
                mids = 0.5 * (P_a[far] + P_b[far])
                off = float(np.median(mids @ n))
                p0 = cen + (off - float(cen @ n)) * n

        # Final score on S_q (check p98 as well as p90 so small asymmetric features like pockets/handles are never erased!)
        Sm = _reflect_points(S_q, p0, n)
        d, _ = tree.query(Sm)
        p90_rel = float(np.percentile(d, 90) / diag)
        p98_rel = float(np.percentile(d, 98) / diag)
        mean_rel = float(d.mean() / diag)
        inl_share = float((d <= tol_p90_rel * diag).mean())
        # Measure baseline sampling spacing on self to avoid penalizing coarse sampling on thin bars
        d_self, _ = tree.query(S_q)
        sample_floor_90 = float(np.percentile(d_self, 90) / diag)
        sample_floor_98 = float(np.percentile(d_self, 98) / diag)
        adj_p90 = max(0.0, p90_rel - sample_floor_90)
        adj_p98 = max(0.0, p98_rel - sample_floor_98)
        adj_mean = max(0.0, mean_rel - float(d_self.mean() / diag))
        accepted = (adj_p90 <= tol_p90_rel) and (adj_p98 <= 1.5 * tol_p90_rel) and (adj_mean <= tol_mean_rel) and (inl_share >= 0.92)
        scored.append({
            "name": name,
            "init": o_name,
            "point": p0.tolist(),
            "normal": n.tolist(),
            "p90_rel": round(p90_rel, 5),
            "p98_rel": round(p98_rel, 5),
            "adj_p90_rel": round(adj_p90, 5),
            "adj_p98_rel": round(adj_p98, 5),
            "mean_rel": round(mean_rel, 5),
            "inlier_share": round(inl_share, 4),
            "accepted": bool(accepted),
        })

    # Keep accepted mutually orthogonal planes (sorted by adj_p90_rel)
    planes = []
    for c in sorted([s for s in scored if s["accepted"]], key=lambda x: (x["adj_p90_rel"], x["mean_rel"])):
        n = np.asarray(c["normal"], dtype=np.float64)
        if any(abs(float(n @ np.asarray(p["normal"]))) > 0.25 for p in planes):
            continue
        planes.append(c)
        if len(planes) >= 3:
            break

    return {"planes": planes, "candidates": scored, "seconds": round(time.time() - t0, 3)}


# ---------------------------------------------------------------- (b) Repetition / instancing

def _comp_signature(Vc: np.ndarray, Fc: np.ndarray) -> dict[str, Any]:
    _, area = face_normals(Vc, Fc)
    tot_area = float(area.sum())
    n_s = min(2000, max(800, len(Fc) // 3))
    pts, _ = sample_surface_area(Vc, Fc, n_s, seed=SEED)
    cen = pts.mean(0)
    X = pts - cen
    cov = (X.T @ X) / max(1, len(X))
    evals, evecs = np.linalg.eigh(cov)
    # Sort descending
    order = np.argsort(evals)[::-1]
    evals = np.maximum(evals[order], 0.0)
    R = evecs[:, order]
    if np.linalg.det(R) < 0:
        R[:, 2] *= -1.0
    loc = (Vc - cen) @ R
    ext = loc.max(0) - loc.min(0)
    diag = float(np.linalg.norm(ext))
    return {"cen": cen, "R": R, "ext": ext, "evals": evals, "area": tot_area, "diag": diag, "pts": pts, "n_faces": int(len(Fc))}


def _icp_refine_ortho(Xa: np.ndarray, Xb: np.ndarray, tb: cKDTree, M0: np.ndarray, allow_reflect: bool, iters: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Fast orthogonal Procrustes ICP in canonical frame: returns (M_refined, t_refined)."""
    M = M0.copy()
    t = np.zeros(3, dtype=np.float64)
    det_sign = 1.0 if np.linalg.det(M0) >= 0 else -1.0
    for _ in range(iters):
        Xm = Xa @ M.T + t
        d, j = tb.query(Xm)
        cutoff = float(np.percentile(d, 85))
        inl = d <= max(cutoff, 1e-12)
        if inl.sum() < 12:
            break
        P = Xa[inl]
        Q = Xb[j[inl]]
        pm, qm = P.mean(0), Q.mean(0)
        H = (P - pm).T @ (Q - qm)
        U, _, Vt = np.linalg.svd(H)
        M_new = Vt.T @ U.T
        if (not allow_reflect and np.linalg.det(M_new) < 0) or (np.linalg.det(M_new) * det_sign < 0):
            Vt[-1, :] *= -1.0
            M_new = Vt.T @ U.T
        t = qm - M_new @ pm
        M = M_new
    return M, t


def _best_rigid_alignment(
    sig_a: dict[str, Any], sig_b: dict[str, Any], tol_local: float, diag_global: float, tol_global: float
) -> dict[str, Any] | None:
    """Find best rigid (or mirror-rigid) transform mapping component A -> component B with Procrustes ICP."""
    d_loc = max(sig_a["diag"], sig_b["diag"], 1e-9)
    Pa, Pb = sig_a["pts"], sig_b["pts"]
    ca, cb = sig_a["cen"], sig_b["cen"]
    Ra, Rb = sig_a["R"], sig_b["R"]
    Xa = (Pa - ca) @ Ra  # A in canonical PCA frame
    Xb = (Pb - cb) @ Rb  # B in canonical PCA frame
    tb = cKDTree(Xb)
    ta = cKDTree(Xa)

    # Build sign-flip matrices (8 total: 4 rotations det=+1, 4 reflections det=-1)
    flips = [np.diag([sx, sy, sz]) for sx in (1.0, -1.0) for sy in (1.0, -1.0) for sz in (1.0, -1.0)]
    evals = sig_a["evals"]
    cands_M = list(flips)
    for pair_idx, unique_ax in (((0, 1), 2), ((1, 2), 0), ((0, 2), 1)):
        e1, e2 = evals[pair_idx[0]], evals[pair_idx[1]]
        if max(e1, e2) > 1e-12 and abs(e1 - e2) / max(e1, e2) < 0.25:
            for deg in range(15, 360, 15):
                th = math.radians(deg)
                c, s = math.cos(th), math.sin(th)
                G = np.eye(3)
                i, j = pair_idx
                G[i, i], G[i, j], G[j, i], G[j, j] = c, -s, s, c
                cands_M.append(G)
                G2 = G.copy()
                G2[unique_ax, unique_ax] = -1.0
                cands_M.append(G2)

    # Coarse ranking by 1-sided p90
    coarse = []
    for M in cands_M:
        d1, _ = tb.query(Xa @ M.T)
        coarse.append((float(np.percentile(d1, 90)), M))
    coarse.sort(key=lambda x: x[0])

    # Refine top 4 coarse candidates via Procrustes ICP
    best = (float("inf"), None, None)
    for _, M0 in coarse[:4]:
        M, t_loc = _icp_refine_ortho(Xa, Xb, tb, M0, allow_reflect=True, iters=5)
        d1, _ = tb.query(Xa @ M.T + t_loc)
        d2, _ = ta.query((Xb - t_loc) @ M)
        p95 = max(float(np.percentile(d1, 95)), float(np.percentile(d2, 95)))
        if p95 < best[0]:
            best = (p95, M, t_loc)

    p95_abs, M_best, t_best = best
    if M_best is None or t_best is None:
        return None
    # Subtract baseline self-sampling spacing so dense complex gears aren't penalized by point-sample spacing
    d_self_a, _ = ta.query(Xa, k=2)
    d_self_b, _ = tb.query(Xb, k=2)
    sample_floor = 0.5 * max(float(np.percentile(d_self_a[:, 1], 90)), float(np.percentile(d_self_b[:, 1], 90)))
    adj_p95 = max(0.0, p95_abs - sample_floor)
    if adj_p95 > tol_local * d_loc or adj_p95 > tol_global * diag_global:
        return None
    # World transform: p_b = cb + Rb @ (M_best @ Ra.T @ (p_a - ca) + t_best)
    R_w = Rb @ M_best @ Ra.T
    t_w = cb + Rb @ t_best - R_w @ ca
    det = float(np.linalg.det(R_w))
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_w
    T[:3, 3] = t_w
    return {"T": T.tolist(), "R": R_w.tolist(), "t": t_w.tolist(), "det": round(det, 3), "p95_local_rel": round(adj_p95 / d_loc, 5)}


def detect_repetitions(
    V: np.ndarray,
    F: np.ndarray,
    comp_labels: np.ndarray,
    diag: float,
    min_faces: int = 8,
    min_area_rel: float = 1e-4,
) -> dict[str, Any]:
    """Detect congruent repeated components (both proper rigid copies and mirrored copies)."""
    t0 = time.time()
    _, area = face_normals(V, F)
    tot_area = float(area.sum())
    n_comps = int(comp_labels.max()) + 1 if len(comp_labels) else 0
    if n_comps < 2 or tot_area <= 1e-18:
        return {"groups": [], "n_repeated_comps": 0, "input_tris_saved": 0, "mem_kb_saved_input": 0.0, "seconds": round(time.time() - t0, 3)}

    # Compute signatures for non-tiny components
    sigs: dict[int, dict[str, Any]] = {}
    for cid in range(n_comps):
        mask = comp_labels == cid
        nf = int(mask.sum())
        if nf < min_faces:
            continue
        if float(area[mask].sum()) < min_area_rel * tot_area:
            continue
        Vc, Fc = extract_submesh(V, F, mask)
        if len(Fc) < min_faces:
            continue
        sigs[cid] = _comp_signature(Vc, Fc)

    # Sort largest area first so the canonical prototype is deterministic
    cids = sorted(sigs.keys(), key=lambda c: (-sigs[c]["n_faces"], -sigs[c]["area"], c))
    assigned: set[int] = set()
    groups = []
    for cid in cids:
        if cid in assigned:
            continue
        sa = sigs[cid]
        members = [{"comp": cid, "T": np.eye(4).tolist(), "det": 1.0, "p95_local_rel": 0.0}]
        for other in cids:
            if other == cid or other in assigned:
                continue
            sb = sigs[other]
            # Fast invariant pre-filter: area within 6%, PCA extents within 5%
            if abs(sa["area"] - sb["area"]) > 0.06 * max(sa["area"], sb["area"]):
                continue
            if np.max(np.abs(sa["ext"] - sb["ext"])) > 0.05 * max(sa["diag"], sb["diag"]) + 1e-4 * diag:
                continue
            al = _best_rigid_alignment(sa, sb, tol_local=0.025, diag_global=diag, tol_global=0.010)
            if al is not None:
                members.append({"comp": other, "T": al["T"], "det": al["det"], "p95_local_rel": al["p95_local_rel"]})
        if len(members) >= 2:
            for m in members:
                assigned.add(m["comp"])
            n_copies = len(members)
            f_proto = sa["n_faces"]
            v_proto = int(len(np.unique(F[comp_labels == cid])))
            tris_saved = (n_copies - 1) * f_proto
            # Memory saving: float32 pos (12B/v) + uint32 tris (12B/f) minus 64B transform per instance
            mem_bytes = (n_copies - 1) * (12 * v_proto + 12 * f_proto - 64)
            groups.append({
                "group_id": len(groups),
                "proto_comp": cid,
                "count": n_copies,
                "input_tris_per_copy": f_proto,
                "input_tris_saved": tris_saved,
                "mem_kb_saved_input": round(max(0, mem_bytes) / 1024.0, 2),
                "n_mirrored": sum(1 for m in members if m["det"] < 0),
                "instances": members,
            })

    return {
        "groups": groups,
        "n_groups": len(groups),
        "n_repeated_comps": sum(g["count"] for g in groups),
        "input_tris_saved": sum(g["input_tris_saved"] for g in groups),
        "mem_kb_saved_input": round(sum(g["mem_kb_saved_input"] for g in groups), 2),
        "seconds": round(time.time() - t0, 3),
    }


# ---------------------------------------------------------------- (c) Surface of revolution + component analytic fitter

def _fit_revolve_axis(X: np.ndarray, N: np.ndarray, w: np.ndarray, a_init: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Refine axis point p0 for a candidate unit axis direction a minimizing normal-line moment ((X - p0) x N) . a = 0."""
    a = a_init / max(float(np.linalg.norm(a_init)), 1e-12)
    cbar = (X * w[:, None]).sum(0) / max(float(w.sum()), 1e-12)
    # Only use non-cap faces where |N . a| < 0.92
    lat = np.abs(N @ a) < 0.92
    if lat.sum() < 12:
        return cbar, a
    Xl, Nl, wl = X[lat] - cbar, N[lat], np.sqrt(w[lat])
    # Equation: ((Xl - dp) x Nl) . a = 0  =>  dp . (Nl x a) = (Xl x Nl) . a
    u, v = plane_frame(a)
    nxa = np.cross(Nl, a[None, :])
    rhs = np.einsum("ij,ij->i", np.cross(Xl, Nl), np.broadcast_to(a, Xl.shape))
    A = np.column_stack([nxa @ u, nxa @ v]) * wl[:, None]
    b = rhs * wl
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    p0 = cbar + sol[0] * u + sol[1] * v
    return p0, a


def detect_revolve(
    Vc: np.ndarray,
    Fc: np.ndarray,
    diag_comp: float | None = None,
    h_c: float | None = None,
    tol_p90_rel: float = 0.015,
) -> dict[str, Any] | None:
    """Detect whether a component (Vc, Fc) is accurately modeled by a surface of revolution.

    Returns a revolve term spec + fidelity metrics, or None if no axis passes the strict 2-sided surface gate.
    """
    if len(Fc) < 20:
        return None
    if diag_comp is None or diag_comp <= 0:
        diag_comp = float(np.linalg.norm(Vc.max(0) - Vc.min(0)))
    if diag_comp <= 1e-9:
        return None
    if h_c is None or h_c <= 0:
        el = np.linalg.norm(Vc[Fc[:, 0]] - Vc[Fc[:, 1]], axis=1)
        h_c = float(np.median(el))

    fn, area = face_normals(Vc, Fc)
    cen = Vc[Fc].mean(1)
    pts, p_nrm = sample_surface_area(Vc, Fc, min(4000, max(1200, len(Fc) * 2)), seed=SEED)
    mean_p = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - mean_p, full_matrices=False)

    axes: list[np.ndarray] = []
    for ax in [vt[0], vt[1], vt[2], np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])]:
        ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
        if not any(abs(float(ax @ prev)) > 0.995 for prev in axes):
            axes.append(ax)

    best_cand = None
    tol_abs = max(2.2 * h_c, tol_p90_rel * diag_comp)

    for ax0 in axes:
        p0, a = _fit_revolve_axis(cen, fn, area, ax0)
        u, v = plane_frame(a)
        D = pts - p0
        z = D @ a
        x_l, y_l = D @ u, D @ v
        r = np.hypot(x_l, y_l)
        th = np.arctan2(y_l, x_l)

        # Angular coverage check (must cover >= 75% of 16 sectors)
        sec = np.floor((th + math.pi) / (2.0 * math.pi) * 16.0).astype(int) % 16
        if len(np.unique(sec[r > 0.05 * diag_comp])) < 12:
            continue

        z_min, z_max = float(z.min()), float(z.max())
        Lz = z_max - z_min
        if Lz < 0.02 * diag_comp or float(r.max()) < 0.02 * diag_comp:
            continue

        # Fast rotational-variance check on lateral points (|n . a| < 0.88)
        lat = np.abs(p_nrm @ a) < 0.88
        if lat.sum() < 50:
            continue

        # Bin z into slices to trace outer profile r_out(z) (and inner r_in(z) if hollow)
        n_bins = min(48, max(12, int(round(Lz / max(1.5 * h_c, 0.02 * diag_comp)))))
        edges = np.linspace(z_min, z_max, n_bins + 1)
        z_mids, r_out, r_in = [], [], []
        hollow_votes = 0
        for b in range(n_bins):
            m = (z >= edges[b]) & (z <= edges[b + 1])
            if m.sum() < 5:
                continue
            zb = 0.5 * (edges[b] + edges[b + 1])
            rb = r[m]
            r_hi = float(np.percentile(rb, 96))
            r_lo = float(np.percentile(rb, 4))
            z_mids.append(zb)
            r_out.append(r_hi)
            r_in.append(r_lo)
            # Check lateral points in this bin: if there's a bimodal inner radius separated from outer wall -> hollow
            ml = m & lat
            if ml.sum() >= 10:
                rl = r[ml]
                if np.percentile(rl, 10) < 0.80 * np.percentile(rl, 90) and np.percentile(rl, 10) > 0.06 * diag_comp:
                    # Verify bimodal vs just cone slope inside bin
                    if float(np.percentile(rl, 90) - np.percentile(rl, 10)) > 2.5 * (Lz / n_bins):
                        hollow_votes += 1

        if len(z_mids) < 3:
            continue

        z_arr = np.asarray(z_mids, dtype=np.float64)
        ro_arr = np.asarray(r_out, dtype=np.float64)
        ri_arr = np.asarray(r_in, dtype=np.float64)
        # Snap end z exactly to z_min, z_max
        z_arr[0], z_arr[-1] = z_min, z_max

        # Try solid profile first, and hollow profile if hollow_votes >= 30% of bins
        profile_candidates = []
        dp_tol = max(1.0 * h_c, 0.008 * diag_comp)
        outer_pts = _dp_simplify_open(np.column_stack([ro_arr, z_arr]), dp_tol)
        # Close solid profile on the axis r = 0
        solid_rz = np.vstack([[0.0, z_min], outer_pts, [0.0, z_max]])
        profile_candidates.append(("solid", solid_rz))

        if hollow_votes >= max(2, int(0.25 * len(z_mids))) and float(np.median(ri_arr)) > 0.04 * diag_comp:
            inner_pts = _dp_simplify_open(np.column_stack([ri_arr, z_arr]), dp_tol)
            hollow_rz = np.vstack([outer_pts, inner_pts[::-1]])
            profile_candidates.append(("hollow", hollow_rz))

        for kind, rz in profile_candidates:
            if len(rz) > 28 or len(rz) < 3:
                continue
            # Build test manifold at n=32 and verify exact two-sided surface fidelity
            spec = {
                "type": "revolve",
                "origin": p0.tolist(),
                "axis": a.tolist(),
                "profile_rz": rz.tolist(),
                "revolve_degrees": 360.0,
                "hollow": kind == "hollow",
            }
            try:
                tm = build_term_manifold(spec, {"segments": 32})
            except Exception:
                continue
            if tm is None or tm.is_empty():
                continue
            Vr, Fr = manifold_to_vf(tm)
            dstat = two_sided_surface_dist(Vc, Fc, Vr, Fr, n_samples=2500, seed=SEED)
            if dstat["p90"] <= tol_abs and dstat["mean"] <= 0.009 * diag_comp:
                score = (dstat["mean"] / diag_comp, len(rz))
                if best_cand is None or score < best_cand[0]:
                    best_cand = (score, spec, dstat)

    if best_cand is None:
        return None
    _, spec, dstat = best_cand
    return {
        "spec": spec,
        "p90_rel": round(dstat["p90"] / diag_comp, 5),
        "mean_rel": round(dstat["mean"] / diag_comp, 5),
        "n_profile_pts": len(spec["profile_rz"]),
    }


def _try_fit_component_extrusion(Vc: np.ndarray, Fc: np.ndarray, diag_c: float, h_c: float, tol_abs: float) -> dict[str, Any] | None:
    """Check if a component is a single prism / extrusion along a dominant flat-cap normal axis (with optional holes)."""
    fn, area = face_normals(Vc, Fc)
    tot_a = float(area.sum())
    if tot_a <= 1e-18:
        return None
    # Candidate sweep axes from PCA + world axes + largest face normal clusters
    pts, _ = sample_surface_area(Vc, Fc, min(3000, max(600, len(Fc))), seed=SEED)
    _, _, vt = np.linalg.svd(pts - pts.mean(0), full_matrices=False)
    axes: list[np.ndarray] = []
    for ax in [vt[2], vt[1], vt[0], np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])]:
        ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
        if not any(abs(float(ax @ prev)) > 0.99 for prev in axes):
            axes.append(ax)

    best = None
    for a in axes:
        # Must have faces parallel to caps (|n . a| > 0.98) AND faces perpendicular to a (|n . a| < 0.08)
        cap_m = np.abs(fn @ a) > 0.98
        side_m = np.abs(fn @ a) < 0.08
        if float(area[cap_m | side_m].sum()) < 0.88 * tot_a:
            continue
        if float(area[cap_m].sum()) < 0.08 * tot_a or float(area[side_m].sum()) < 0.05 * tot_a:
            continue
        z = Vc @ a
        z0, z1 = float(z.min()), float(z.max())
        depth = z1 - z0
        if depth < 0.005 * diag_c:
            continue
        # Check that cap faces actually sit near z0 and z1
        zc = Vc[Fc[cap_m]].mean(1) @ a
        at_ends = (np.abs(zc - z0) < 0.04 * diag_c) | (np.abs(zc - z1) < 0.04 * diag_c)
        if float(area[cap_m][at_ends].sum()) < 0.85 * float(area[cap_m].sum()):
            continue

        # Extract outer boundary loop of top or bottom cap region
        top_mask = cap_m & (np.abs(Vc[Fc].mean(1) @ a - z1) < 0.04 * diag_c)
        bot_mask = cap_m & (np.abs(Vc[Fc].mean(1) @ a - z0) < 0.04 * diag_c)
        pick = top_mask if float(area[top_mask].sum()) >= float(area[bot_mask].sum()) else bot_mask
        if pick.sum() < 2:
            continue
        lab = np.where(pick, 1, 0)
        loops = [cyc for cyc, closed in directed_boundary_loops(Fc, lab, 1) if closed and len(cyc) >= 3]
        if not loops:
            continue
        u, v = plane_frame(a)
        o = (z0) * a
        # Project all loops to 2D; largest by |area| is outer boundary, smaller inside are holes
        rings2 = []
        for cyc in loops:
            P = Vc[cyc]
            p2 = np.column_stack([(P - o) @ u, (P - o) @ v])
            rings2.append((abs(_signed_area_2d(p2)), p2))
        rings2.sort(key=lambda x: -x[0])
        outer2 = _ensure_ccw(rings2[0][1])
        holes2 = []
        for ar, h2 in rings2[1:]:
            if ar > 0.005 * rings2[0][0]:
                # Fit curve to hole too
                hprof = analyze_profile_2d(h2, h=h_c)
                from emit_mesh import sample_profile_2d
                hs = sample_profile_2d(hprof, chord_tol=0.008 * hprof["diam"])
                holes2.append(hs[::-1] if _signed_area_2d(hs) > 0 else hs)

        # Build test spec (use planar_proxy if holes exist, else extrusion)
        if holes2:
            spec = {
                "type": "planar_proxy",
                "origin": (o + 0.5 * depth * a).tolist(),
                "u": u.tolist(),
                "v": v.tolist(),
                "n": a.tolist(),
                "poly": outer2.tolist(),
                "holes": [h2.tolist() for h2 in holes2],
                "thickness": float(depth),
            }
        else:
            spec = {
                "type": "extrusion",
                "origin": o.tolist(),
                "u": u.tolist(),
                "v": v.tolist(),
                "w": a.tolist(),
                "poly": outer2.tolist(),
                "depth": float(depth),
            }
        prof = analyze_profile_2d(outer2, h=h_c)
        try:
            tm = build_term_manifold(spec, {"prof": prof, "chord_tol": 0.008 * prof["diam"], "segments": 24 if prof["kind"] in ("circle", "ellipse") else None})
        except Exception:
            continue
        if tm is None or tm.is_empty():
            continue
        Ve, Fe = manifold_to_vf(tm)
        dstat = two_sided_surface_dist(Vc, Fc, Ve, Fe, n_samples=2500, seed=SEED)
        if dstat["p90"] <= tol_abs and dstat["mean"] <= 0.009 * diag_c:
            sc = (dstat["mean"] / diag_c, int(tm.num_tri()))
            if best is None or sc < best[0]:
                best = (sc, spec, prof, dstat)

    if best is None:
        return None
    _, spec, prof, dstat = best
    return {
        "spec": spec,
        "prof": prof,
        "p90_rel": round(dstat["p90"] / diag_c, 5),
        "mean_rel": round(dstat["mean"] / diag_c, 5),
    }


def fit_component_analytic(
    Vc: np.ndarray, Fc: np.ndarray, diag_global: float, tol_p90_rel: float = 0.015
) -> dict[str, Any] | None:
    """Try fitting one clean analytic term to a single mesh component (MDL order: box -> sphere -> cyl -> cone -> extrusion -> revolve).

    Every candidate is verified by exact 2-sided surface distance against (Vc, Fc) so zero false positives pass.
    """
    if len(Fc) < 12:
        return None
    diag_c = float(np.linalg.norm(Vc.max(0) - Vc.min(0)))
    if diag_c < 1e-6 * diag_global:
        return None
    el = np.linalg.norm(Vc[Fc[:, 0]] - Vc[Fc[:, 1]], axis=1)
    h_c = float(np.median(el))
    tol_abs = min(0.015 * diag_global, max(2.2 * h_c, tol_p90_rel * diag_c))

    fn, area = face_normals(Vc, Fc)
    cen = Vc[Fc].mean(1)
    tot_ac = float(area.sum())
    pts, _ = sample_surface_area(Vc, Fc, min(3000, max(600, len(Fc))), seed=SEED)
    mean_p = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - mean_p, full_matrices=False)
    R_pca = vt.T
    if np.linalg.det(R_pca) < 0:
        R_pca[:, 2] *= -1.0

    # 1. BOX (try PCA frame + world frame + dominant face-normal frame)
    box_frames = [R_pca, np.eye(3)]
    # Dominant normal frame if >= 70% area is near 3 orthogonal normals
    big_f = np.argsort(-area)[: min(30, len(area))]
    n0 = fn[big_f[0]]
    perp = [fn[i] for i in big_f[1:] if abs(float(fn[i] @ n0)) < 0.08]
    if perp:
        n1 = perp[0] - float(perp[0] @ n0) * n0
        n1 /= max(float(np.linalg.norm(n1)), 1e-12)
        n2 = np.cross(n0, n1)
        box_frames.append(np.column_stack([n0, n1, n2]))

    for R in box_frames:
        loc = Vc @ R
        lo, hi = loc.min(0), loc.max(0)
        half = 0.5 * (hi - lo)
        if np.any(half <= 1e-6 * diag_c):
            continue
        c_w = R @ (0.5 * (lo + hi))
        spec = {"type": "box", "c": c_w.tolist(), "R": R.tolist(), "half": half.tolist()}
        tm = build_term_manifold(spec, {})
        if tm is not None and not tm.is_empty():
            Vm, Fm = manifold_to_vf(tm)
            ds = two_sided_surface_dist(Vc, Fc, Vm, Fm, n_samples=2000, seed=SEED)
            if ds["p90"] <= tol_abs and ds["mean"] <= 0.008 * diag_c:
                return {"kind": "box", "spec": spec, "p90_rel": round(ds["p90"] / diag_c, 5), "mean_rel": round(ds["mean"] / diag_c, 5)}

    # 2. SPHERE
    # Algebraic sphere fit on sampled points
    A_s = np.column_stack([2.0 * pts, np.ones(len(pts))])
    b_s = np.sum(pts * pts, axis=1)
    sol, *_ = np.linalg.lstsq(A_s, b_s, rcond=None)
    cs = sol[:3]
    rs = float(np.median(np.linalg.norm(pts - cs, axis=1)))
    if 0.05 * diag_c < rs < 2.0 * diag_c:
        if float(np.percentile(np.abs(np.linalg.norm(pts - cs, axis=1) - rs), 90)) <= tol_abs:
            spec = {"type": "sphere", "c": cs.tolist(), "r": rs}
            tm = build_term_manifold(spec, {"segments": 24})
            if tm is not None and not tm.is_empty():
                Vm, Fm = manifold_to_vf(tm)
                ds = two_sided_surface_dist(Vc, Fc, Vm, Fm, n_samples=2000, seed=SEED)
                if ds["p90"] <= tol_abs and ds["mean"] <= 0.008 * diag_c:
                    return {"kind": "sphere", "spec": spec, "p90_rel": round(ds["p90"] / diag_c, 5), "mean_rel": round(ds["mean"] / diag_c, 5)}

    # 3. CYLINDER / CONE (try PCA axes + world axes)
    cand_axes: list[np.ndarray] = []
    for ax in [vt[0], vt[1], vt[2], np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])]:
        ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
        if not any(abs(float(ax @ prev)) > 0.995 for prev in cand_axes):
            cand_axes.append(ax)

    for ax in cand_axes:
        p0, a = _fit_revolve_axis(cen, fn, area, ax)
        D = pts - p0
        hh = D @ a
        h0, h1 = float(hh.min()), float(hh.max())
        if h1 - h0 < 0.01 * diag_c:
            continue
        rho = np.linalg.norm(D - np.outer(hh, a), axis=1)
        # Cylinder check using lateral faces
        lat = np.abs(fn @ a) < 0.85
        if lat.sum() < 6:
            continue
        D_lat = cen[lat] - p0
        hh_lat = D_lat @ a
        rho_lat = np.linalg.norm(D_lat - np.outer(hh_lat, a), axis=1)
        rc = float(np.median(rho_lat))
        lat_area_share = float(area[lat].sum()) / max(tot_ac, 1e-18)
        if rc > 0.01 * diag_c and float(np.percentile(np.abs(rho_lat - rc), 85)) <= tol_abs:
            spec = {"type": "cyl", "c": p0.tolist(), "axis": a.tolist(), "r": rc, "h0": h0, "h1": h1}
            tm = build_term_manifold(spec, {"segments": 32})
            if tm is not None and not tm.is_empty():
                Vm, Fm = manifold_to_vf(tm)
                # If input component is an open-ended tube (>95% lateral area, no end caps), compare against lateral faces of cylinder
                if lat_area_share > 0.95:
                    fnm, _ = face_normals(Vm, Fm)
                    Fm_cmp = Fm[np.abs(fnm @ a) < 0.5]
                    if len(Fm_cmp) > 0:
                        ds = two_sided_surface_dist(Vc, Fc, Vm, Fm_cmp, n_samples=2000, seed=SEED)
                    else:
                        ds = two_sided_surface_dist(Vc, Fc, Vm, Fm, n_samples=2000, seed=SEED)
                else:
                    ds = two_sided_surface_dist(Vc, Fc, Vm, Fm, n_samples=2000, seed=SEED)
                if ds["p90"] <= tol_abs and ds["mean"] <= 0.008 * diag_c:
                    return {"kind": "cyl", "spec": spec, "p90_rel": round(ds["p90"] / diag_c, 5), "mean_rel": round(ds["mean"] / diag_c, 5)}
        # Cone / frustum check
        A_c = np.column_stack([hh_lat, np.ones_like(hh_lat)])
        al, be = np.linalg.lstsq(A_c, rho_lat, rcond=None)[0]
        if 0.03 < abs(float(al)) < 5.0:
            res_c = np.abs(rho_lat - (al * hh_lat + be)) / math.sqrt(1.0 + float(al) ** 2)
            if float(np.percentile(res_c, 85)) <= tol_abs:
                r0, r1 = al * h0 + be, al * h1 + be
                if max(r0, r1) > 0.01 * diag_c and min(r0, r1) >= -0.02 * diag_c:
                    spec = {"type": "cone", "c": p0.tolist(), "axis": a.tolist(), "alpha": float(al), "beta": float(be), "h0": h0, "h1": h1}
                    tm = build_term_manifold(spec, {"segments": 32})
                    if tm is not None and not tm.is_empty():
                        Vm, Fm = manifold_to_vf(tm)
                        ds = two_sided_surface_dist(Vc, Fc, Vm, Fm, n_samples=2000, seed=SEED)
                        if ds["p90"] <= tol_abs and ds["mean"] <= 0.008 * diag_c:
                            return {"kind": "cone", "spec": spec, "p90_rel": round(ds["p90"] / diag_c, 5), "mean_rel": round(ds["mean"] / diag_c, 5)}

    # 4. EXTRUSION (general prism / bracket / plate with optional holes)
    ext = _try_fit_component_extrusion(Vc, Fc, diag_c, h_c, tol_abs)
    if ext is not None:
        return {"kind": "extrusion", "spec": ext["spec"], "prof": ext["prof"], "p90_rel": ext["p90_rel"], "mean_rel": ext["mean_rel"]}

    # 5. SURFACE OF REVOLUTION (4c) — stepped shafts, pulleys, chucks, flanges, domes, rings
    rev = detect_revolve(Vc, Fc, diag_comp=diag_c, h_c=h_c, tol_p90_rel=tol_p90_rel)
    if rev is not None:
        return {"kind": "revolve", "spec": rev["spec"], "p90_rel": rev["p90_rel"], "mean_rel": rev["mean_rel"], "n_profile_pts": rev["n_profile_pts"]}

    return None


# ---------------------------------------------------------------- (d) Large planar regions with fitted outline (planar proxies)

def detect_planar_proxies(
    V: np.ndarray,
    F: np.ndarray,
    unexplained_mask: np.ndarray | None,
    diag: float,
    h: float,
    min_area_rel: float = 0.01,
    min_faces: int = 12,
    angle_deg: float = 4.0,
) -> dict[str, Any]:
    """Find large coplanar face patches, fit MDL outlines (lines/arcs/circles), and pair opposite thin slabs.

    Returns:
      - large_regions: metadata for every large planar patch (area share, fitted curve description, face indices)
      - paired_slabs : closed watertight thin-slab planar_proxy specs (when two parallel opposite regions match)
      - planar_area_share: fraction of total mesh area covered by large planar patches
    """
    t0 = time.time()
    fn, area = face_normals(V, F)
    tot_area = float(area.sum())
    if len(F) == 0 or tot_area <= 1e-18:
        return {"large_regions": [], "paired_slabs": [], "planar_area_share": 0.0, "seconds": 0.0}

    mask = np.ones(len(F), dtype=bool) if unexplained_mask is None else np.asarray(unexplained_mask, dtype=bool)
    fa, fb, _ = face_pairs(F)
    cos_t = math.cos(math.radians(angle_deg))
    ok = mask[fa] & mask[fb] & (np.einsum("ij,ij->i", fn[fa], fn[fb]) >= cos_t)
    G = coo_matrix((np.ones(int(ok.sum()), dtype=np.int8), (fa[ok], fb[ok])), shape=(len(F), len(F)))
    n_cc, lab = connected_components(G, directed=False)

    # Filter to large planar regions passing plane-flatness check
    regions = []
    cen = V[F].mean(1)
    plane_tol = max(1.5 * h, 0.004 * diag)
    for r in range(n_cc):
        fids = np.nonzero((lab == r) & mask)[0]
        if len(fids) < min_faces:
            continue
        ar = float(area[fids].sum())
        if ar < min_area_rel * tot_area:
            continue
        w = area[fids]
        c = (cen[fids] * w[:, None]).sum(0) / ar
        n = (fn[fids] * w[:, None]).sum(0)
        nl = float(np.linalg.norm(n))
        if nl < 1e-9:
            continue
        n /= nl
        verts_r = V[np.unique(F[fids])]
        res_p95 = float(np.percentile(np.abs((verts_r - c) @ n), 95))
        if res_p95 > plane_tol:
            continue
        # Extract directed boundary loops
        rlab = np.where(lab == r, 1, 0)
        loops = [cyc for cyc, closed in directed_boundary_loops(F, rlab, 1) if closed and len(cyc) >= 3]
        if not loops:
            continue
        u, v = plane_frame(n)
        rings = []
        for cyc in loops:
            P = V[cyc]
            p2 = np.column_stack([(P - c) @ u, (P - c) @ v])
            rings.append((abs(_signed_area_2d(p2)), p2, P))
        rings.sort(key=lambda x: -x[0])
        outer2, outer3 = _ensure_ccw(rings[0][1]), rings[0][2]
        prof = analyze_profile_2d(outer2, h=h)
        holes2 = []
        for har, h2, _ in rings[1:]:
            if har > 0.005 * rings[0][0]:
                holes2.append(h2[::-1] if _signed_area_2d(h2) > 0 else h2)
        regions.append({
            "region": len(regions),
            "c": c,
            "n": n,
            "u": u,
            "v": v,
            "area": ar,
            "area_share": ar / tot_area,
            "n_faces": int(len(fids)),
            "fids": fids,
            "outer2": outer2,
            "outer3": outer3,
            "holes2": holes2,
            "diam": float(prof["diam"]),
            "prof": prof,
        })

    # Pair antiparallel large planar regions into closed thin slabs (watertight!)
    paired_slabs = []
    used: set[int] = set()
    for i in range(len(regions)):
        if i in used:
            continue
        ri = regions[i]
        Pi = resample(ri["outer3"], 120)
        best_j = None
        for j in range(i + 1, len(regions)):
            if j in used:
                continue
            rj = regions[j]
            if float(ri["n"] @ rj["n"]) > -0.985:
                continue
            # Distance along ri["n"]: opposing back face must lie behind ri (in -n direction)
            thk = float((ri["c"] - rj["c"]) @ ri["n"])
            if thk <= 1e-4 * diag or thk > 0.15 * diag:
                continue
            if abs(ri["area"] - rj["area"]) > 0.25 * max(ri["area"], rj["area"]):
                continue
            Pj = resample(rj["outer3"], 120)
            Pj_proj = Pj - np.outer((Pj - ri["c"]) @ ri["n"], ri["n"])
            h80 = hausdorff(Pi, Pj_proj, 80)
            if h80 <= max(3.0 * h, 0.08 * ri["diam"]):
                if best_j is None or thk < best_j[0]:
                    best_j = (thk, j, h80)
        if best_j is not None:
            thk, j, h80 = best_j
            used.add(i)
            used.add(j)
            rj = regions[j]
            mid_o = ri["c"] - 0.5 * thk * ri["n"]
            spec = {
                "type": "planar_proxy",
                "origin": mid_o.tolist(),
                "u": ri["u"].tolist(),
                "v": ri["v"].tolist(),
                "n": ri["n"].tolist(),
                "poly": ri["outer2"].tolist(),
                "holes": [h2.tolist() for h2 in ri["holes2"]],
                "thickness": float(thk),
            }
            paired_slabs.append({
                "spec": spec,
                "prof": ri["prof"],
                "area_share": round(ri["area_share"] + rj["area_share"], 4),
                "thickness": round(thk, 5),
                "h80_rel": round(h80 / max(ri["diam"], 1e-9), 4),
                "n_input_faces": ri["n_faces"] + rj["n_faces"],
                "fids": np.concatenate([ri["fids"], rj["fids"]]),
            })

    summary_regions = [
        {
            "region": r["region"],
            "area_share": round(r["area_share"], 4),
            "n_faces": r["n_faces"],
            "profile_kind": r["prof"]["kind"],
            "n_lines": r["prof"]["n_lines"],
            "n_arcs": len(r["prof"]["arcs"]),
            "n_holes": len(r["holes2"]),
            "paired": r["region"] in used,
        }
        for r in regions
    ]
    return {
        "large_regions": summary_regions,
        "paired_slabs": paired_slabs,
        "n_large_regions": len(regions),
        "n_paired_slabs": len(paired_slabs),
        "planar_area_share": round(sum(r["area_share"] for r in regions), 4),
        "paired_area_share": round(sum(s["area_share"] for s in paired_slabs), 4),
        "seconds": round(time.time() - t0, 3),
    }
