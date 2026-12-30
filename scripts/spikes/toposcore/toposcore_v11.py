"""FYM-TQ2 Topology Quality Score v1.1: frozen fixes to the 5 known flaws of v1.0.

v1.0 (`score.py`, `input_analysis.py`) is kept frozen and unmodified for direct side-by-side comparison.

Five pre-registered v1.1 fixes (committed BEFORE scoring any candidate meshes):
  1. C3 `landmark_loops` — Non-self-referential:
       (a) External guides (`fymesher guides.json` loops) or external landmark file when supplied;
       (b) Else strict 2-field independent detector consensus (`ms_mean_curv` + `vis_ao` for deep
           non-collar concave sockets; `ms_mean_curv` + `sdf`/`geo_centroid` for 3-sigma convex
           protrusions; `sdf` disabled on open shells; bilateral symmetry pairing with >= 1 pair);
       (c) Otherwise report C3 as `'n/a'` (`score=None`, `applicable=False`, excluded from FOLLOWS).
  2. Optional Region Mask (`face_mask` — deforming / editable region):
       Computes all 10 components C1..C10 cleanly inside the masked submesh AND reports full
       whole-mesh scores alongside it (`region` + `whole`). Includes helper for stitched templates.
  3. C2 `feature_capture` — Two-pass damped area-weighted dual face-normal smoothing at 35 deg
       directly on the INPUT polygon mesh (ignoring quad diagonals; raw >= 20 deg anti-halo guard;
       interior chain length >= 0.04d; boundary edges always included). Zero `voting` noise.
  4. C6 `poles` — Resolution-invariant normalized star density `rho_star = star_excess / |V_int|`
       (`s_count = exp(-8 * rho_exc) * exp(-20 * rho_star)`), separating 96%-quad meshes from
       shattered meshes while preserving strong UV-sphere / polar-fan penalties.
  5. C5 `symmetry` — Reject symmetry planes whose normal is a thin PCA axis (`sigma_n / sigma_1 < 0.25`)
       and enforce normal-extent-relative symmetry (`asym_med / sigma_n <= 0.08`,
       `asym_p80 / sigma_n <= 0.20`), eliminating chiral hand/foot false positives.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree
import trimesh

from .input_analysis import (
    _build_feature_representation,
    _compute_lfs,
    _compute_sdf_on_samples,
    _detect_tube_stations,
    _estimate_principal_curvatures,
    _fibonacci_sphere,
    _sample_surface_deterministic,
)
from .loops_and_patches import compute_motorcycle_base_complex, decompose_quad_edge_loops
from .mesh_io import PolyMeshData, compute_euler_pole_budget, load_poly_mesh, make_poly_mesh, save_poly_obj
from .score import _loop_encircles_landmark, _loop_matches_tube_station, _scaled_jacobian_face, _weighted_median

SCORE_VERSION_V11 = "1.1.0"

COMP_NAMES = [
    "curv_align",
    "feature_capture",
    "landmark_loops",
    "sweep_loops",
    "symmetry",
    "poles",
    "loop_structure",
    "patch_layout",
    "element_quality",
    "density_fit",
]


# ----------------------------------------------------------------------------
# Fix 3: Two-pass smoothed dihedral features on INPUT polygon mesh (no quad diagonals!)
# ----------------------------------------------------------------------------


def extract_feature_edges_smoothed_dihedral_v11(
    in_pm: PolyMeshData,
    *,
    passes: int = 2,
    angle_deg: float = 35.0,
    raw_min_deg: float = 20.0,
    min_chain_len: float = 0.04,
) -> tuple[list[tuple[int, int]], set[tuple[int, int]]]:
    """Two-pass damped area-weighted dual face-normal smoothing at 35 deg on the INPUT polygon mesh.

    Operates directly on `in_pm.faces` and `in_pm.edge_faces` so internal quad diagonals are never
    created and completely ignored. Requiring `raw_dihedral >= 20 deg` alongside `smoothed >= 35 deg`
    prevents 1-ring halo double-banding adjacent to sharp 90-deg CAD creases while smoothing away
    scan jitter and smooth organic bumps.
    """
    n_f = len(in_pm.faces)
    if n_f == 0 or not in_pm.edge_faces:
        return [], set()

    V_norm = (in_pm.V - in_pm.center[None, :]) / in_pm.diag
    FA = np.maximum(in_pm.face_areas, 1e-18)
    FN_raw = in_pm.face_normals

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for fl in in_pm.edge_faces.values():
        if len(fl) == 2:
            f0, f1 = fl[0], fl[1]
            rows.append(f0)
            cols.append(f1)
            vals.append(float(FA[f1]))
            rows.append(f1)
            cols.append(f0)
            vals.append(float(FA[f0]))

    FN = FN_raw.copy()
    if rows:
        A = sp.csr_matrix((vals, (rows, cols)), shape=(n_f, n_f))
        row_sum = np.asarray(A.sum(axis=1)).ravel()
        inv = np.where(row_sum > 1e-18, 1.0 / np.maximum(row_sum, 1e-18), 0.0)
        W = sp.diags(inv) @ A
        has_nbr = (row_sum > 1e-18)[:, None]
        for _ in range(passes):
            nbr_n = W @ FN
            FN = np.where(has_nbr, 0.5 * FN + 0.5 * nbr_n, FN)
            nl = np.linalg.norm(FN, axis=1, keepdims=True)
            FN = np.where(nl > 1e-15, FN / np.maximum(nl, 1e-15), FN_raw)

    cos_sm = math.cos(math.radians(angle_deg))
    cos_raw = math.cos(math.radians(raw_min_deg))

    bnd_set: set[tuple[int, int]] = set()
    raw_feat: set[tuple[int, int]] = set()
    for ek, fl in in_pm.edge_faces.items():
        if len(fl) == 1:
            bnd_set.add(ek)
            raw_feat.add(ek)
        elif len(fl) == 2:
            f0, f1 = fl[0], fl[1]
            if float(np.dot(FN[f0], FN[f1])) < cos_sm and float(np.dot(FN_raw[f0], FN_raw[f1])) < cos_raw:
                raw_feat.add(ek)
        else:
            raw_feat.add(ek)

    if not raw_feat:
        return [], bnd_set

    # Prune isolated tiny interior crease spurs (< min_chain_len); always keep open boundary loops
    adj: dict[int, list[tuple[int, int]]] = {}
    for u, v in raw_feat:
        adj.setdefault(u, []).append((u, v))
        adj.setdefault(v, []).append((u, v))

    seen: set[tuple[int, int]] = set()
    kept: list[tuple[int, int]] = []
    for ek in sorted(raw_feat):
        if ek in seen:
            continue
        q = deque([ek])
        seen.add(ek)
        comp: list[tuple[int, int]] = []
        has_bnd = False
        tot_len = 0.0
        while q:
            cur = q.popleft()
            comp.append(cur)
            if cur in bnd_set:
                has_bnd = True
            tot_len += float(np.linalg.norm(V_norm[cur[1]] - V_norm[cur[0]]))
            for ev in cur:
                for neb in adj.get(ev, ()):
                    if neb not in seen:
                        seen.add(neb)
                        q.append(neb)
        if has_bnd or tot_len >= min_chain_len:
            kept.extend(comp)

    return kept, bnd_set


# ----------------------------------------------------------------------------
# Fix 5: Symmetry plane detection with thin-PCA-axis & normal-relative asymmetry guards
# ----------------------------------------------------------------------------


def detect_symmetry_plane_v11(
    pts: np.ndarray,
    V_norm: np.ndarray,
    T: np.ndarray,
    *,
    thin_axis_ratio_min: float = 0.25,
    asym_med_max: float = 0.015,
    asym_p80_max: float = 0.035,
    asym_med_rel_max: float = 0.08,
    asym_p80_rel_max: float = 0.20,
) -> dict[str, Any]:
    """24-start trimmed (75%) reflection-ICP rejecting thin-PCA-axis planes and narrow chiral mimics."""
    if len(pts) < 20 or len(T) == 0:
        return {
            "normal": np.array([1.0, 0.0, 0.0]),
            "offset": 0.0,
            "asym_med": 1.0,
            "asym_p80": 1.0,
            "sigma_n": 0.0,
            "sigma_ratio": 0.0,
            "asym_med_rel": 1.0,
            "asym_p80_rel": 1.0,
            "is_symmetric": False,
            "reject_reason": "insufficient_samples",
        }

    import igl

    T_i64 = T.astype(np.int64, copy=False)
    mean_p = pts.mean(axis=0)
    centered = pts - mean_p[None, :]
    _, svals, vh = np.linalg.svd(centered, full_matrices=False)
    sigmas = svals / math.sqrt(len(pts))
    sigma_1 = max(float(sigmas[0]), 1e-12)

    def _sigma_along(n_u: np.ndarray) -> float:
        return float(np.std(centered @ n_u))

    cand_dirs: list[np.ndarray] = [
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        vh[0],
        vh[1],
        vh[2],
    ]
    for d in _fibonacci_sphere(36):
        if (
            d[0] > 1e-6
            or (abs(d[0]) <= 1e-6 and d[1] > 1e-6)
            or (abs(d[0]) <= 1e-6 and abs(d[1]) <= 1e-6 and d[2] > 0)
        ):
            cand_dirs.append(d)

    # Deduplicate AND exclude thin-PCA-axis normals (sigma_n / sigma_1 < 0.25) upfront!
    uniq_dirs: list[np.ndarray] = []
    for d in cand_dirs:
        dn = d / max(float(np.linalg.norm(d)), 1e-12)
        if _sigma_along(dn) / sigma_1 < thin_axis_ratio_min:
            continue
        if all(abs(float(np.dot(dn, ex))) < 0.9945 for ex in uniq_dirs):
            uniq_dirs.append(dn)

    if not uniq_dirs:
        return {
            "normal": vh[1].copy(),
            "offset": float(mean_p @ vh[1]),
            "asym_med": 1.0,
            "asym_p80": 1.0,
            "sigma_n": 0.0,
            "sigma_ratio": 0.0,
            "asym_med_rel": 1.0,
            "asym_p80_rel": 1.0,
            "is_symmetric": False,
            "reject_reason": "all_candidates_thin_axis",
        }

    step_c = max(1, len(pts) // 1000)
    P_c = np.ascontiguousarray(pts[::step_c], dtype=np.float64)
    step_r = max(1, len(pts) // 3000)
    P_r = np.ascontiguousarray(pts[::step_r], dtype=np.float64)

    def _eval_trimmed(P_q: np.ndarray, n_u: np.ndarray, d_off: float) -> tuple[float, np.ndarray, np.ndarray]:
        signed = P_q @ n_u - d_off
        P_ref = np.ascontiguousarray(P_q - 2.0 * signed[:, None] * n_u[None, :], dtype=np.float64)
        d2, _, closest = igl.point_mesh_squared_distance(P_ref, V_norm, T_i64)
        dists = np.sqrt(np.maximum(d2, 0.0))
        k_trim = max(10, int(0.75 * len(dists)))
        tmean = float(np.mean(np.partition(dists, k_trim - 1)[:k_trim]))
        return tmean, dists, closest

    scored: list[tuple[float, np.ndarray, float]] = []
    for n0 in uniq_dirs:
        d_med = float(np.median(P_c @ n0))
        d_mean = float(mean_p @ n0)
        s_med, _, _ = _eval_trimmed(P_c, n0, d_med)
        s_mean, _, _ = _eval_trimmed(P_c, n0, d_mean)
        if s_med <= s_mean:
            scored.append((s_med, n0, d_med))
        else:
            scored.append((s_mean, n0, d_mean))
    scored.sort(key=lambda x: x[0])

    best_score = float("inf")
    best_n = scored[0][1].copy()
    best_d = float(scored[0][2])

    for _, n_init, d_init in scored[:4]:
        n_cur = n_init.copy()
        d_cur = float(d_init)
        cur_score, dists, q_match = _eval_trimmed(P_r, n_cur, d_cur)
        if cur_score < best_score and (_sigma_along(n_cur) / sigma_1 >= thin_axis_ratio_min):
            best_score, best_n, best_d = cur_score, n_cur.copy(), d_cur
        if cur_score < 1e-6:
            break
        for _ in range(12):
            thr = float(np.percentile(dists, 75.0)) + 1e-9
            diff = P_r - q_match
            dlen = np.linalg.norm(diff, axis=1)
            keep = (dists <= thr) & (dlen > 0.03)
            if int(np.sum(keep)) < 20:
                break
            u_diff = diff[keep] / dlen[keep, None]
            M_cov = u_diff.T @ u_diff
            _, evecs = np.linalg.eigh(M_cov)
            n_new = evecs[:, 2]
            if float(np.dot(n_new, n_cur)) < 0.0:
                n_new = -n_new
            # Reject ICP steps that drift into a thin PCA axis!
            if _sigma_along(n_new) / sigma_1 < thin_axis_ratio_min:
                break
            mids = 0.5 * (P_r[keep] + q_match[keep])
            d_new = float(np.median(mids @ n_new))
            new_score, new_dists, new_q = _eval_trimmed(P_r, n_new, d_new)
            if new_score < cur_score - 1e-7:
                n_cur, d_cur, cur_score, dists, q_match = n_new, d_new, new_score, new_dists, new_q
                if cur_score < best_score:
                    best_score, best_n, best_d = cur_score, n_cur.copy(), d_cur
            else:
                break

    if (
        best_n[0] < -1e-6
        or (abs(best_n[0]) <= 1e-6 and best_n[1] < -1e-6)
        or (abs(best_n[0]) <= 1e-6 and abs(best_n[1]) <= 1e-6 and best_n[2] < 0)
    ):
        best_n = -best_n
        best_d = -best_d

    _, dists_all, _ = _eval_trimmed(P_r, best_n, best_d)
    asym_med = float(np.median(dists_all))
    asym_p80 = float(np.percentile(dists_all, 80.0))
    sigma_n = max(_sigma_along(best_n), 1e-9)
    sigma_ratio = sigma_n / sigma_1
    asym_med_rel = asym_med / sigma_n
    asym_p80_rel = asym_p80 / sigma_n

    reject_reasons: list[str] = []
    if sigma_ratio < thin_axis_ratio_min:
        reject_reasons.append(f"thin_pca_axis(sigma_n/sigma_1={sigma_ratio:.3f}<{thin_axis_ratio_min})")
    if asym_med > asym_med_max:
        reject_reasons.append(f"asym_med({asym_med:.4f}>{asym_med_max})")
    if asym_p80 > asym_p80_max:
        reject_reasons.append(f"asym_p80({asym_p80:.4f}>{asym_p80_max})")
    if asym_med_rel > asym_med_rel_max:
        reject_reasons.append(f"asym_med_rel({asym_med_rel:.3f}>{asym_med_rel_max})")
    if asym_p80_rel > asym_p80_rel_max:
        reject_reasons.append(f"asym_p80_rel({asym_p80_rel:.3f}>{asym_p80_rel_max})")

    return {
        "normal": best_n,
        "offset": best_d,
        "asym_med": round(asym_med, 6),
        "asym_p80": round(asym_p80, 6),
        "sigma_n": round(sigma_n, 5),
        "sigma_ratio": round(sigma_ratio, 4),
        "asym_med_rel": round(asym_med_rel, 4),
        "asym_p80_rel": round(asym_p80_rel, 4),
        "is_symmetric": len(reject_reasons) == 0,
        "reject_reason": ";".join(reject_reasons) if reject_reasons else None,
    }


# ----------------------------------------------------------------------------
# Fix 1: External guides/landmarks loader + Strict 2-field consensus detector
# ----------------------------------------------------------------------------


def load_external_landmarks_or_guides(
    path: str | Path,
    in_center: np.ndarray,
    in_diag: float,
) -> tuple[list[dict[str, Any]], str]:
    """Load external landmarks from either a `fymesher guides.json` v1 file OR a landmarks JSON file.

    Supported formats:
      1. `fymesher guides.json`: `{"version": 1, "loops": [{"id": ..., "points": [[x,y,z], ...]}, ...]}`
         Each closed loop polyline is converted into `(pos_norm, radius_norm)` in the input mesh frame.
      2. Landmarks JSON: list of dicts or `{"landmarks": [...]}` with `pos_world` (or `pos_norm`)
         and `radius_world` (or `radius_norm`).
    """
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    out: list[dict[str, Any]] = []

    if isinstance(data, dict) and "loops" in data and isinstance(data["loops"], list):
        for i, lp in enumerate(data["loops"]):
            pts = np.asarray(lp.get("points", []), dtype=np.float64)
            if pts.ndim != 2 or len(pts) < 3 or pts.shape[1] != 3:
                continue
            cw = pts.mean(axis=0)
            rw = float(np.mean(np.linalg.norm(pts - cw[None, :], axis=1)))
            cn = (cw - in_center) / in_diag
            rn = max(rw / in_diag, 0.015)
            out.append(
                {
                    "id": str(lp.get("id", f"guide_loop_{i}")),
                    "kind": str(lp.get("kind", "guide_loop")),
                    "pos_norm": cn.tolist(),
                    "radius_norm": round(rn, 5),
                    "symmetry_role": "external",
                    "source_field": "external_guides",
                }
            )
        return out, "external_guides"

    raw_list = data.get("landmarks", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
    for i, item in enumerate(raw_list):
        if not isinstance(item, dict):
            continue
        if "pos_world" in item:
            pw = np.asarray(item["pos_world"], dtype=np.float64)
            pn = ((pw - in_center) / in_diag).tolist()
        elif "pos_norm" in item:
            pn = [float(x) for x in item["pos_norm"]]
        else:
            continue
        if "radius_world" in item:
            rn = max(float(item["radius_world"]) / in_diag, 0.015)
        else:
            rn = max(float(item.get("radius_norm", 0.045)), 0.015)
        out.append(
            {
                "id": str(item.get("id", item.get("name", f"ext_lm_{i}"))),
                "kind": str(item.get("kind", "landmark")),
                "pos_norm": pn,
                "radius_norm": round(rn, 5),
                "symmetry_role": str(item.get("symmetry_role", "external")),
                "source_field": "external_landmarks",
            }
        )
    return out, "external_landmarks"


def normalize_landmarks_override(
    landmarks_override: list[dict[str, Any]],
    in_center: np.ndarray,
    in_diag: float,
) -> list[dict[str, Any]]:
    """Normalize an in-memory landmarks list into the input mesh's `(in_center, in_diag)` frame."""
    out: list[dict[str, Any]] = []
    for i, item in enumerate(landmarks_override):
        if "pos_world" in item:
            pw = np.asarray(item["pos_world"], dtype=np.float64)
            pn = ((pw - in_center) / in_diag).tolist()
        elif "pos_norm" in item:
            pn = [float(x) for x in item["pos_norm"]]
        else:
            continue
        if "radius_world" in item:
            rn = max(float(item["radius_world"]) / in_diag, 0.015)
        else:
            rn = max(float(item.get("radius_norm", 0.045)), 0.015)
        out.append(
            {
                "id": str(item.get("id", item.get("name", f"ov_lm_{i}"))),
                "kind": str(item.get("kind", "landmark")),
                "pos_norm": pn,
                "radius_norm": round(rn, 5),
                "symmetry_role": str(item.get("symmetry_role", "external")),
                "source_field": str(item.get("source_field", "external_override")),
            }
        )
    return out


def detect_consensus_landmarks_v11(
    in_mesh: PolyMeshData,
    fymesher_bin: str | Path | None,
    *,
    agree_tol: float = 0.030,
) -> tuple[list[dict[str, Any]], bool, list[str]]:
    """Strict 2-field independent detector consensus (non-self-referential; never uses K1's fused list).

    A landmark counts ONLY when two independent scalar fields from `scripts/spikes/rings/scalar_fields.py`
    independently detect a persistent extremum of the same kind within `agree_tol = 0.030d`:
      - Protrusion: `ms_mean_curv` max (`H >= 3.0`, `pers >= 0.25`) confirmed by `sdf` min
        (`sdf < 0.60`, `pers >= 0.25`, closed meshes only) OR `geo_centroid` max (`pers >= 0.25`).
      - Socket: `ms_mean_curv` min (`H <= -1.8`, `pers >= 0.25`) confirmed by `vis_ao` max
        (`ao >= 0.40`, `pers >= 0.20`), excluding shallow collars near consensus protrusions.
      - Bilateral symmetry: keep only `paired` or `midline` landmarks and require `n_paired >= 2`.
    If no consensus exists (or organic gate declines), returns `([], True, reasons)` so C3 reports `'n/a'`.
    """
    repo_root = Path(__file__).resolve().parents[3]
    rings_dir = repo_root / "scripts/spikes/rings"
    if not rings_dir.exists():
        return [], True, ["rings_spike_missing"]

    rings_str = str(rings_dir)
    if rings_str not in sys.path:
        sys.path.insert(0, rings_str)
    try:
        import common as rings_common  # type: ignore
        import landmarks as rings_lm  # type: ignore
        import scalar_fields as rings_sf  # type: ignore
    except Exception as exc:
        return [], True, [f"rings_import_failed:{exc}"]

    V_in, T_in = in_mesh.to_tri_arrays()
    if len(V_in) < 20 or len(T_in) < 20:
        return [], True, ["mesh_too_small"]

    with tempfile.TemporaryDirectory(prefix="toposcore_v11_cons_") as td:
        td_p = Path(td)
        raw_obj = td_p / "raw.obj"
        save_poly_obj(raw_obj, V_in, T_in)
        work_obj = raw_obj

        if len(T_in) > 20000 and fymesher_bin is not None:
            dec_obj = td_p / "work16k.obj"
            cmd = [
                str(fymesher_bin),
                "decimate",
                str(raw_obj),
                "-o",
                str(dec_obj),
                "--target-faces",
                "16000",
            ]
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
                if r.returncode == 0 and dec_obj.exists():
                    work_obj = dec_obj
            except (OSError, subprocess.SubprocessError):
                pass

        try:
            md = rings_common.load_clean_mesh(work_obj, keep_largest_component=True)
            if len(md.V) < 20 or len(md.F) < 20:
                return [], True, ["cleaned_mesh_too_small"]
            gm = rings_lm.compute_organic_gate_metrics(md)
            gate_reasons: list[str] = []
            if gm["pca_ratio_3"] < 0.10:
                gate_reasons.append(f"flat_slab(pca3={gm['pca_ratio_3']:.3f}<0.10)")
            if gm["planar_area_share"] >= 0.35:
                gate_reasons.append(f"planar_cad(planar={gm['planar_area_share']:.3f}>=0.35)")
            if gm["genus_est"] >= 3 and gm["flat_2deg_share"] >= 0.30:
                gate_reasons.append(f"machined_handles(genus={gm['genus_est']},flat2={gm['flat_2deg_share']:.3f})")
            if gate_reasons:
                return [], True, gate_reasons

            fb = str(fymesher_bin) if fymesher_bin is not None else "/nonexistent_fymesher_fallback"
            fields = rings_sf.compute_all_scalar_fields(md, fb, td_p, tag="v11")
            sym = rings_lm.detect_bilateral_symmetry(md)
            pf = rings_lm.extract_landmarks_per_field(md, fields, sym)
        except Exception as exc:
            return [], True, [f"consensus_error:{exc}"]

        H = fields["ms_mean_curv"]["field"]
        ao = fields["vis_ao"]["field"]
        sdf = fields["sdf"]["field"]
        sdf_miss = float(fields["sdf"].get("miss_rate", 0.0))
        sdf_valid = (sdf_miss <= 0.25) and (gm["boundary_edge_share"] <= 0.005)

        prots: list[Any] = []
        for lm_c in pf["ms_mean_curv"]:
            if lm_c.kind != "protrusion":
                continue
            if float(H[lm_c.vertex]) < 3.0 or lm_c.persistence_rel < 0.25:
                continue
            pc = np.asarray(lm_c.pos_norm, dtype=np.float64)
            agree_fields: list[str] = []
            if sdf_valid:
                for ls in pf["sdf"]:
                    if ls.persistence_rel >= 0.25 and float(sdf[ls.vertex]) < 0.60:
                        if float(np.linalg.norm(pc - np.asarray(ls.pos_norm, dtype=np.float64))) <= agree_tol:
                            agree_fields.append("sdf")
                            break
            for lg in pf["geo_centroid"]:
                if lg.persistence_rel >= 0.25:
                    if float(np.linalg.norm(pc - np.asarray(lg.pos_norm, dtype=np.float64))) <= agree_tol:
                        agree_fields.append("geo_centroid")
                        break
            if agree_fields:
                prots.append(
                    rings_lm.Landmark(
                        id=f"cprot_{len(prots)}",
                        kind="protrusion",
                        vertex=lm_c.vertex,
                        pos_norm=list(lm_c.pos_norm),
                        pos_world=list(lm_c.pos_world),
                        radius_norm=lm_c.radius_norm,
                        persistence_rel=lm_c.persistence_rel,
                        confidence=lm_c.confidence,
                        source_field="ms_mean_curv+" + "+".join(agree_fields),
                    )
                )

        socks: list[Any] = []
        for lm_c in pf["ms_mean_curv"]:
            if lm_c.kind != "socket":
                continue
            h_v = float(H[lm_c.vertex])
            if h_v > -1.8 or lm_c.persistence_rel < 0.25:
                continue
            pc = np.asarray(lm_c.pos_norm, dtype=np.float64)
            ok_vis = False
            for lv in pf["vis_ao"]:
                if lv.persistence_rel >= 0.20 and float(ao[lv.vertex]) >= 0.40:
                    if float(np.linalg.norm(pc - np.asarray(lv.pos_norm, dtype=np.float64))) <= agree_tol:
                        ok_vis = True
                        break
            if not ok_vis:
                continue
            ao_v = float(ao[lm_c.vertex])
            d_prot = min(
                (float(np.linalg.norm(pc - np.asarray(p.pos_norm, dtype=np.float64))) for p in prots),
                default=1.0,
            )
            if d_prot < 0.095 and not (ao_v >= 0.55 and h_v <= -3.0):
                continue
            socks.append(
                rings_lm.Landmark(
                    id=f"csock_{len(socks)}",
                    kind="socket",
                    vertex=lm_c.vertex,
                    pos_norm=list(lm_c.pos_norm),
                    pos_world=list(lm_c.pos_world),
                    radius_norm=lm_c.radius_norm,
                    persistence_rel=lm_c.persistence_rel,
                    confidence=lm_c.confidence,
                    source_field="ms_mean_curv+vis_ao",
                )
            )

        comb = prots + socks
        comb = rings_lm.pair_landmarks_across_symmetry(comb, sym, midline_tol=0.026, pair_tol=0.085)
        kept = [c for c in comb if c.symmetry_role in ("paired", "midline")]
        n_paired = sum(1 for c in kept if c.symmetry_role == "paired")
        if n_paired < 2:
            return [], True, [f"insufficient_paired_consensus(n_paired={n_paired})"]

        out_lms: list[dict[str, Any]] = []
        for idx, lm in enumerate(kept):
            pw = np.asarray(lm.pos_world, dtype=np.float64)
            pn = (pw - in_mesh.center) / in_mesh.diag
            r_world = float(lm.radius_norm) * float(md.diag)
            out_lms.append(
                {
                    "id": f"C{idx}_{lm.kind[:4]}",
                    "kind": lm.kind,
                    "pos_norm": pn.tolist(),
                    "pos_world": pw.tolist(),
                    "radius_norm": round(r_world / in_mesh.diag, 5),
                    "symmetry_role": lm.symmetry_role,
                    "source_field": lm.source_field,
                    "persistence_rel": round(float(lm.persistence_rel), 3),
                }
            )
        return out_lms, False, []


# ----------------------------------------------------------------------------
# InputAnalysisV11
# ----------------------------------------------------------------------------


@dataclass
class InputAnalysisV11:
    """Cached geometric & structural description of an input surface S_in (v1.1)."""

    version: str
    center: np.ndarray
    diag: float
    V_norm: np.ndarray
    T: np.ndarray
    sample_pts: np.ndarray
    sample_normals: np.ndarray
    sample_tree: cKDTree
    k1: np.ndarray
    k2: np.ndarray
    d1: np.ndarray
    d2: np.ndarray
    aniso_weight: np.ndarray
    aniso_mean: float
    kappa_mag: np.ndarray
    kappa_med: float
    kappa_p95: float
    sdf: np.ndarray
    lfs: np.ndarray
    features: dict[str, Any]
    features_source: str
    symmetry: dict[str, Any]
    tube_stations: list[dict[str, Any]]
    landmarks: list[dict[str, Any]]
    landmarks_source: str
    landmarks_declined: bool
    landmarks_decline_reasons: list[str]
    ray_mesh: trimesh.Trimesh = field(repr=False)
    analysis_seconds: float = 0.0


def analyze_input_v11(
    input_mesh: str | Path | PolyMeshData,
    *,
    fymesher_bin: str | Path | None = None,
    guides_path: str | Path | None = None,
    landmarks_path: str | Path | None = None,
    landmarks_override: list[dict[str, Any]] | None = None,
    detect_landmarks: bool = True,
    n_samples: int = 10000,
    seed: int = 42,
) -> InputAnalysisV11:
    """Precompute all intrinsic input-surface quantities once using v1.1 definitions."""
    t0 = time.perf_counter()
    in_pm = input_mesh if isinstance(input_mesh, PolyMeshData) else load_poly_mesh(input_mesh)
    V_w, T = in_pm.to_tri_arrays()
    center = in_pm.center.copy()
    diag = in_pm.diag
    V_norm = (V_w - center[None, :]) / diag

    # 1. Deterministic area-uniform samples + crease-aware normals
    pts, nrms, FA, FN = _sample_surface_deterministic(V_norm, T, n_samples=n_samples, seed=seed)

    # 2. Principal curvatures & anisotropy
    k1, k2, d1, d2, aniso, tree = _estimate_principal_curvatures(pts, nrms, k_nbrs=36)
    aniso_mean = float(np.mean(aniso)) if len(aniso) else 0.0
    kmag = np.sqrt(k1 * k1 + k2 * k2)
    kmed = float(np.median(kmag)) if len(kmag) else 0.0
    kp95 = float(np.percentile(kmag, 95.0)) if len(kmag) else 0.0

    # 3. SDF & Local Feature Size
    sdf = _compute_sdf_on_samples(V_norm, T, FN, pts, nrms, n_rays=8)
    lfs = _compute_lfs(k1, k2, sdf, tree, pts)

    # 4. Fix 3: Two-pass smoothed dihedral at 35 deg directly on INPUT polygon mesh (ignoring quad diagonals)
    feat_edges, _ = extract_feature_edges_smoothed_dihedral_v11(
        in_pm, passes=2, angle_deg=35.0, raw_min_deg=20.0, min_chain_len=0.04
    )
    V_pm_norm = (in_pm.V - center[None, :]) / diag if len(in_pm.V) else np.zeros((0, 3), dtype=np.float64)
    feat_rep = _build_feature_representation(V_pm_norm, feat_edges)

    # 5. Fix 5: Bilateral symmetry with thin-PCA-axis & normal-extent-relative guards
    sym = detect_symmetry_plane_v11(pts, V_norm, T)

    # 6. Tube cross-section stations
    tube_stations = _detect_tube_stations(V_norm, T, pts, nrms, k1, k2, d2, sdf)

    # 7. Fix 1: External guides/landmarks OR strict 2-field consensus OR 'n/a'
    if landmarks_override is not None:
        lms = normalize_landmarks_override(landmarks_override, center, diag)
        lm_src = "external_override" if lms else "n/a"
        lm_dec = len(lms) == 0
        lm_reasons = [] if lms else ["override_empty"]
    elif guides_path is not None:
        lms, lm_src = load_external_landmarks_or_guides(guides_path, center, diag)
        lm_dec = len(lms) == 0
        lm_reasons = [] if lms else ["external_guides_empty"]
        if lm_dec:
            lm_src = "n/a"
    elif landmarks_path is not None:
        lms, lm_src = load_external_landmarks_or_guides(landmarks_path, center, diag)
        lm_dec = len(lms) == 0
        lm_reasons = [] if lms else ["external_landmarks_empty"]
        if lm_dec:
            lm_src = "n/a"
    elif detect_landmarks:
        lms, lm_dec, lm_reasons = detect_consensus_landmarks_v11(in_pm, fymesher_bin)
        lm_src = "consensus_2field" if not lm_dec else "n/a"
    else:
        lms, lm_dec, lm_reasons = [], True, ["disabled"]
        lm_src = "n/a"

    ray_mesh = trimesh.Trimesh(vertices=V_norm, faces=T, process=False)
    return InputAnalysisV11(
        version=SCORE_VERSION_V11,
        center=center,
        diag=diag,
        V_norm=V_norm,
        T=T,
        sample_pts=pts,
        sample_normals=nrms,
        sample_tree=tree,
        k1=k1,
        k2=k2,
        d1=d1,
        d2=d2,
        aniso_weight=aniso,
        aniso_mean=round(aniso_mean, 5),
        kappa_mag=kmag,
        kappa_med=kmed,
        kappa_p95=kp95,
        sdf=sdf,
        lfs=lfs,
        features=feat_rep,
        features_source="smoothed_dihedral_2pass_35deg_poly",
        symmetry=sym,
        tube_stations=tube_stations,
        landmarks=lms,
        landmarks_source=lm_src,
        landmarks_declined=lm_dec,
        landmarks_decline_reasons=lm_reasons,
        ray_mesh=ray_mesh,
        analysis_seconds=round(time.perf_counter() - t0, 4),
    )


# ----------------------------------------------------------------------------
# Fix 2: Region-mask helpers (submesh extraction + stitched template mask)
# ----------------------------------------------------------------------------


def extract_submesh(mesh: PolyMeshData, face_mask: np.ndarray | list[bool]) -> PolyMeshData:
    """Extract a clean welded-topology submesh containing only faces where `face_mask` is True."""
    mask = np.asarray(face_mask, dtype=bool)
    if len(mask) != len(mesh.faces):
        raise ValueError(f"face_mask length {len(mask)} != number of faces {len(mesh.faces)}")
    kept_faces = [mesh.faces[fi] for fi in range(len(mesh.faces)) if mask[fi]]
    if not kept_faces:
        return make_poly_mesh(np.zeros((0, 3), dtype=np.float64), [], weld=False)

    used_v = sorted({vi for f in kept_faces for vi in f})
    remap = np.full(len(mesh.V), -1, dtype=np.int64)
    remap[used_v] = np.arange(len(used_v), dtype=np.int64)
    V_sub = mesh.V[used_v].copy()
    F_sub = [[int(remap[vi]) for vi in f] for f in kept_faces]
    return make_poly_mesh(V_sub, F_sub, weld=False)


def extract_stitched_template_mask(
    mesh: PolyMeshData,
    *,
    template_quads: int | None = None,
    report_path: str | Path | None = None,
    obj_path: str | Path | None = None,
) -> np.ndarray | None:
    """Return boolean per-face mask of the template-explained quad region in a FYM-T2 stitched mesh.

    Checks (in order): explicit `template_quads`, `template_report.json` (`stitch_info.template_quads`),
    or OBJ header comment (`tpl_Q=<N>`), because `stitch.py` writes the `template_quads` faces first.
    Returns `None` if the mesh is not a partial stitched template.
    """
    n_f = len(mesh.faces)
    if n_f == 0:
        return None
    n_tpl = template_quads
    if n_tpl is None and report_path is not None and Path(report_path).is_file():
        rep = json.loads(Path(report_path).read_text(encoding="utf-8"))
        if rep.get("stitched") and isinstance(rep.get("stitch_info"), dict):
            n_tpl = rep["stitch_info"].get("template_quads")
    if n_tpl is None and obj_path is not None and Path(obj_path).is_file():
        with open(obj_path, "r", encoding="utf-8", errors="replace") as fh:
            for _ in range(12):
                ln = fh.readline()
                if not ln:
                    break
                m = re.search(r"tpl_Q=(\d+)", ln)
                if m:
                    n_tpl = int(m.group(1))
                    break
    if n_tpl is None or n_tpl <= 0 or n_tpl >= n_f:
        return None
    # Verify leading block consists of quads
    if all(len(mesh.faces[i]) == 4 for i in range(n_tpl)):
        mask = np.zeros(n_f, dtype=bool)
        mask[:n_tpl] = True
        return mask
    # Fallback if faces were reordered: all quad faces form the template region in FYM-T2 stitched output
    q_mask = np.fromiter((len(f) == 4 for f in mesh.faces), dtype=bool, count=n_f)
    return q_mask if (np.any(q_mask) and not np.all(q_mask)) else None


def project_region_mask_from_mesh(
    candidate: PolyMeshData,
    region_mesh: PolyMeshData,
    *,
    tol_rel: float = 0.02,
    ref_diag: float | None = None,
) -> np.ndarray:
    """Project a spatial deforming-region mesh onto any candidate's faces (for apples-to-apples region scoring)."""
    n_f = len(candidate.faces)
    if n_f == 0 or len(region_mesh.V) == 0:
        return np.zeros(n_f, dtype=bool)
    diag = ref_diag if ref_diag is not None else max(region_mesh.diag, candidate.diag, 1e-12)
    pts_reg = np.vstack([region_mesh.V, region_mesh.face_centroids]) if len(region_mesh.face_centroids) else region_mesh.V
    tree = cKDTree(pts_reg)
    dists, _ = tree.query(candidate.face_centroids, k=1, workers=1)
    tol = max(tol_rel * diag, 1.5 * candidate.median_edge_len)
    return dists <= tol


# ----------------------------------------------------------------------------
# Component implementations (v1.1) — region-aware!
# ----------------------------------------------------------------------------


def _comp1_curv_align_v11(
    mesh: PolyMeshData,
    V_norm: np.ndarray,
    inp: InputAnalysisV11,
    *,
    is_region: bool = False,
) -> dict[str, Any]:
    if len(inp.sample_pts) == 0 or not mesh.edge_faces:
        return {"score": None, "status": "n/a", "applicable": False, "reason": "empty_mesh_or_samples"}
    if not is_region and inp.aniso_mean < 0.03:
        return {
            "score": None,
            "status": "n/a",
            "applicable": False,
            "reason": f"isotropic_or_flat (aniso_mean={inp.aniso_mean:.4f} < 0.03)",
        }

    edges = list(mesh.edge_faces.keys())
    ea = np.fromiter((e[0] for e in edges), dtype=np.int64, count=len(edges))
    eb = np.fromiter((e[1] for e in edges), dtype=np.int64, count=len(edges))
    pa = V_norm[ea]
    pb = V_norm[eb]
    ev = pb - pa
    el = np.linalg.norm(ev, axis=1)
    valid = el > 1e-12
    if not np.any(valid):
        return {"score": 0.0, "applicable": True, "reason": "zero_length_edges"}

    dual_a = np.zeros(len(edges), dtype=np.float64)
    for i, ek in enumerate(edges):
        acc = 0.0
        for fi in mesh.edge_faces[ek]:
            acc += mesh.face_areas[fi] / max(len(mesh.faces[fi]), 1)
        dual_a[i] = acc

    mids = 0.5 * (pa[valid] + pb[valid])
    eu = ev[valid] / el[valid, None]
    w_area = dual_a[valid]

    _, nn = inp.sample_tree.query(mids, k=1, workers=1)
    w_aniso = inp.aniso_weight[nn]
    region_aniso_mean = float(np.sum(w_area * w_aniso) / max(float(w_area.sum()), 1e-18))
    if is_region and region_aniso_mean < 0.03:
        return {
            "score": None,
            "status": "n/a",
            "applicable": False,
            "reason": f"region_isotropic (aniso_mean={region_aniso_mean:.4f} < 0.03)",
        }

    d1 = inp.d1[nn]
    d2 = inp.d2[nn]
    c1 = np.abs(np.einsum("ij,ij->i", eu, d1))
    c2 = np.abs(np.einsum("ij,ij->i", eu, d2))
    t_norm = np.hypot(c1, c2)
    phi = np.arctan2(c2, c1)
    theta = np.minimum(phi, 0.5 * math.pi - phi)
    align = np.where(t_norm > 1e-6, np.cos(2.0 * theta) ** 2, 0.0)

    weights = w_area * w_aniso
    w_sum = float(weights.sum())
    if w_sum <= 1e-18:
        return {"score": None, "status": "n/a", "applicable": False, "reason": "zero_anisotropic_weight"}

    score = float(np.sum(weights * align) / w_sum)
    mean_deg = float(np.sum(weights * np.degrees(theta)) / w_sum)
    return {
        "score": round(float(max(0.0, min(1.0, score))), 5),
        "applicable": True,
        "mean_angle_deg": round(float(mean_deg), 2),
        "aniso_mean": round(region_aniso_mean if is_region else float(inp.aniso_mean), 5),
    }


def _comp2_feature_capture_v11(
    mesh: PolyMeshData,
    V_norm: np.ndarray,
    inp: InputAnalysisV11,
    *,
    is_region: bool = False,
) -> dict[str, Any]:
    feat = inp.features
    fpts = feat["pts"]
    ftans = feat["tangents"]
    fw = feat["weights"]
    tot_len = float(feat["total_len"])

    if is_region and len(fpts) > 0 and len(V_norm) > 0:
        # Only score input feature samples lying on/near the masked region!
        fc_norm = (mesh.face_centroids - inp.center[None, :]) / inp.diag
        reg_cloud = np.vstack([V_norm, fc_norm]) if len(fc_norm) else V_norm
        rtree = cKDTree(reg_cloud)
        h_sub = max(mesh.median_edge_len / inp.diag, 1e-5)
        df_reg, _ = rtree.query(fpts, k=1, workers=1)
        keep = df_reg <= max(2.0 * h_sub, 0.025)
        fpts = fpts[keep]
        ftans = ftans[keep]
        fw = fw[keep]
        tot_len = float(fw.sum()) if len(fw) else 0.0
        min_len = max(0.05, 0.15 * (mesh.diag / inp.diag))
    else:
        min_len = 0.15

    if tot_len < min_len or len(fpts) == 0:
        return {
            "score": None,
            "status": "n/a",
            "applicable": False,
            "reason": f"no_macroscopic_features (len={tot_len:.4f}d < {min_len:.3f}d)",
            "feature_source": inp.features_source,
            "feature_len_d": round(tot_len, 4),
        }
    if not mesh.edge_faces:
        return {"score": 0.0, "applicable": True, "feature_len_d": round(tot_len, 4)}

    edges = list(mesh.edge_faces.keys())
    e_pa = np.empty((len(edges), 3), dtype=np.float64)
    e_pb = np.empty((len(edges), 3), dtype=np.float64)
    e_tan = np.empty((len(edges), 3), dtype=np.float64)
    e_len = np.empty(len(edges), dtype=np.float64)

    sub_pts: list[np.ndarray] = []
    sub_eid: list[int] = []
    step = 0.008
    for ei, (a, b) in enumerate(edges):
        pa, pb = V_norm[a], V_norm[b]
        v = pb - pa
        el = float(np.linalg.norm(v))
        e_pa[ei] = pa
        e_pb[ei] = pb
        e_len[ei] = el
        if el < 1e-12:
            e_tan[ei] = 0.0
            continue
        e_tan[ei] = v / el
        n_sub = max(1, min(20, int(math.ceil(el / step))))
        for s in range(n_sub):
            sub_pts.append(pa + ((s + 0.5) / n_sub) * v)
            sub_eid.append(ei)

    if not sub_pts:
        return {"score": 0.0, "applicable": True, "feature_len_d": round(tot_len, 4)}

    sub_pts_arr = np.asarray(sub_pts, dtype=np.float64)
    sub_eid_arr = np.asarray(sub_eid, dtype=np.int64)
    etree = cKDTree(sub_pts_arr)

    k_q = min(8, len(sub_pts_arr))
    _, nn = etree.query(fpts, k=k_q, workers=1)
    if k_q == 1:
        nn = nn[:, None]

    cos_30 = math.cos(math.radians(30.0))
    cand_eids = sub_eid_arr[nn]
    pa_k = e_pa[cand_eids]
    pb_k = e_pb[cand_eids]
    ab_k = pb_k - pa_k
    ab2_k = np.maximum(np.sum(ab_k * ab_k, axis=2), 1e-24)
    frac_k = np.clip(np.sum((fpts[:, None, :] - pa_k) * ab_k, axis=2) / ab2_k, 0.0, 1.0)
    proj_k = pa_k + frac_k[:, :, None] * ab_k
    dist_k = np.linalg.norm(fpts[:, None, :] - proj_k, axis=2)

    tau_k = np.clip(0.35 * e_len[cand_eids], 0.006, 0.025)
    d_score_k = np.exp(-((dist_k / tau_k) ** 2))
    dot_k = np.abs(np.einsum("md,mkd->mk", ftans, e_tan[cand_eids]))
    a_score_k = np.clip((dot_k - cos_30) / (1.0 - cos_30), 0.0, 1.0)

    best_credit = np.max(d_score_k * a_score_k, axis=1)
    score = float(np.sum(fw * best_credit) / max(float(fw.sum()), 1e-18))
    return {
        "score": round(max(0.0, min(1.0, score)), 5),
        "applicable": True,
        "feature_source": inp.features_source,
        "feature_len_d": round(tot_len, 4),
        "captured_share_50": round(float(np.sum(fw[best_credit >= 0.5]) / max(float(fw.sum()), 1e-18)), 4),
    }


def _comp3_landmark_loops_v11(
    mesh: PolyMeshData,
    V_norm: np.ndarray,
    inp: InputAnalysisV11,
    pure_closed_loops: list[list[int]],
    *,
    is_region: bool = False,
) -> dict[str, Any]:
    """Fix 1: Score landmark encirclement ONLY against external guides/landmarks or strict 2-field consensus; else 'n/a'."""
    if inp.landmarks_declined or not inp.landmarks:
        return {
            "score": None,
            "status": "n/a",
            "applicable": False,
            "source": "n/a",
            "reason": "no_external_or_consensus_landmarks:" + ",".join(inp.landmarks_decline_reasons),
            "n_landmarks": 0,
            "n_encircled": 0,
        }

    lms = inp.landmarks
    if is_region and len(V_norm) > 0:
        fc_norm = (mesh.face_centroids - inp.center[None, :]) / inp.diag
        reg_cloud = np.vstack([V_norm, fc_norm]) if len(fc_norm) else V_norm
        rtree = cKDTree(reg_cloud)
        in_reg: list[dict[str, Any]] = []
        for lm in lms:
            c = np.asarray(lm["pos_norm"], dtype=np.float64)
            r = max(float(lm["radius_norm"]), 0.015)
            d, _ = rtree.query(c, k=1)
            if float(d) <= max(1.5 * r, 0.04):
                in_reg.append(lm)
        lms = in_reg
        if not lms:
            return {
                "score": None,
                "status": "n/a",
                "applicable": False,
                "source": "n/a",
                "reason": "no_landmarks_in_region",
                "n_landmarks": 0,
                "n_encircled": 0,
            }

    loop_pts_list = [V_norm[lv] for lv in pure_closed_loops]
    n_enc = 0
    hits: list[dict[str, Any]] = []
    for lm in lms:
        c = np.asarray(lm["pos_norm"], dtype=np.float64)
        r = max(float(lm["radius_norm"]), 0.015)
        ok = any(_loop_encircles_landmark(lp, c, r) for lp in loop_pts_list)
        if ok:
            n_enc += 1
        hits.append({"id": lm["id"], "kind": lm["kind"], "encircled": ok})

    score = n_enc / len(lms)
    return {
        "score": round(score, 5),
        "status": "ok",
        "applicable": True,
        "source": inp.landmarks_source,
        "n_landmarks": len(lms),
        "n_encircled": n_enc,
        "per_landmark": hits,
    }


def _comp4_sweep_loops_v11(
    mesh: PolyMeshData,
    V_norm: np.ndarray,
    inp: InputAnalysisV11,
    pure_closed_loops: list[list[int]],
    *,
    is_region: bool = False,
) -> dict[str, Any]:
    stations = inp.tube_stations
    if is_region and stations and len(V_norm) > 0:
        fc_norm = (mesh.face_centroids - inp.center[None, :]) / inp.diag
        reg_cloud = np.vstack([V_norm, fc_norm]) if len(fc_norm) else V_norm
        rtree = cKDTree(reg_cloud)
        in_reg = []
        for st in stations:
            d, _ = rtree.query(st["center"], k=1)
            if float(d) <= max(1.5 * float(st["radius"]), 0.04):
                in_reg.append(st)
        stations = in_reg

    if len(stations) < 2:
        return {
            "score": None,
            "status": "n/a",
            "applicable": False,
            "reason": f"no_tubular_parts (stations={len(stations)} < 2)",
            "n_stations": len(stations),
            "n_matched": 0,
        }

    loop_pts_list = [V_norm[lv] for lv in pure_closed_loops]
    n_matched = 0
    for st in stations:
        if any(_loop_matches_tube_station(lp, st["center"], st["axis"], st["radius"]) for lp in loop_pts_list):
            n_matched += 1
    score = n_matched / len(stations)
    return {
        "score": round(score, 5),
        "applicable": True,
        "n_stations": len(stations),
        "n_matched": n_matched,
    }


def _comp5_symmetry_v11(
    mesh: PolyMeshData,
    V_norm: np.ndarray,
    inp: InputAnalysisV11,
    *,
    is_region: bool = False,
) -> dict[str, Any]:
    sym = inp.symmetry
    if not sym["is_symmetric"]:
        return {
            "score": None,
            "status": "n/a",
            "applicable": False,
            "reason": f"input_asymmetric ({sym.get('reject_reason') or 'failed_gate'})",
            "sigma_ratio": sym.get("sigma_ratio"),
            "asym_med_rel": sym.get("asym_med_rel"),
        }
    n_v = len(V_norm)
    if n_v == 0 or not mesh.edge_faces:
        return {"score": 0.0, "applicable": True}

    n_sym = sym["normal"]
    d_sym = float(sym["offset"])
    signed = V_norm @ n_sym - d_sym
    V_ref = V_norm - 2.0 * signed[:, None] * n_sym[None, :]

    vtree = cKDTree(V_norm)
    dists, pi = vtree.query(V_ref, k=1, workers=1)
    h_m = max(mesh.median_edge_len / inp.diag, 1e-6)

    if is_region:
        # Skip C5 if the masked region itself is unilateral (e.g., left arm only)
        sym_cover = float(np.mean(dists <= max(3.0 * h_m, 0.05)))
        if sym_cover < 0.60:
            return {
                "score": None,
                "status": "n/a",
                "applicable": False,
                "reason": f"region_not_symmetric (cover={sym_cover:.2f} < 0.60)",
            }

    delta = dists / h_m
    s_vert = float(np.mean(np.exp(-((delta / 0.5) ** 2))))

    degs = np.fromiter((len(a) for a in mesh.vert_adj), dtype=np.int64, count=n_v)
    val_ok = (degs == degs[pi]) & (delta <= 0.75)
    s_val = float(np.mean(val_ok))

    edge_set = set(mesh.edge_faces.keys())
    e_hits = 0
    for a, b in edge_set:
        if delta[a] > 0.75 or delta[b] > 0.75:
            continue
        pa, pb = int(pi[a]), int(pi[b])
        if pa == pb:
            continue
        ek_m = (pa, pb) if pa < pb else (pb, pa)
        if ek_m in edge_set:
            e_hits += 1
    s_edge = e_hits / max(len(edge_set), 1)
    s_conn = 0.5 * (s_edge + s_val)
    score = 0.5 * (s_vert + s_conn)
    return {
        "score": round(max(0.0, min(1.0, score)), 5),
        "applicable": True,
        "s_vert": round(s_vert, 4),
        "s_edge": round(s_edge, 4),
        "s_val": round(s_val, 4),
        "input_asym_med": sym["asym_med"],
        "sigma_ratio": sym["sigma_ratio"],
    }


def _comp6_poles_v11(
    mesh: PolyMeshData,
    V_norm: np.ndarray,
    inp: InputAnalysisV11,
) -> dict[str, Any]:
    """Fix 4: Normalize star_excess by interior vertex count |V_int| (rho_star = star_excess / |V_int|)."""
    n_v = len(V_norm)
    if n_v == 0 or not mesh.faces:
        return {"score": 0.0, "applicable": True}

    budget = compute_euler_pole_budget(mesh)
    n_min = int(budget["n_min_poles"])

    int_verts = [vi for vi in range(n_v) if vi not in mesh.bnd_verts and len(mesh.vert_adj[vi]) > 0]
    n_int = len(int_verts)
    irr_verts = [vi for vi in int_verts if len(mesh.vert_adj[vi]) != 4]
    n_irr = len(irr_verts)

    if n_int == 0:
        return {
            "score": 1.0,
            "applicable": True,
            "n_interior": 0,
            "n_irregular": 0,
            "n_min_poles": n_min,
            "s_count": 1.0,
            "s_place": 1.0,
            "star_excess": 0,
            "rho_star": 0.0,
        }

    w_irr = 0.0
    star_excess = 0
    val_hist: dict[int, int] = {}
    for vi in irr_verts:
        deg = len(mesh.vert_adj[vi])
        val_hist[deg] = val_hist.get(deg, 0) + 1
        if deg in (3, 5):
            w_irr += 1.0
        else:
            w_irr += 2.0 * abs(deg - 4)
            star_excess += max(0, abs(deg - 4) - 1)

    w_excess = max(0.0, w_irr - n_min)
    rho_exc = w_excess / max(n_int, 1)
    rho_star = star_excess / max(n_int, 1)
    # Fix 4: scale-invariant star density penalty!
    s_count = math.exp(-8.0 * rho_exc) * math.exp(-20.0 * rho_star)

    if n_irr == 0:
        s_place = 1.0
        mean_hazards = {"crease": 0.0, "rim": 0.0, "hinge": 0.0, "curv_sil": 0.0}
    else:
        pole_pts = V_norm[irr_verts]
        pole_degs = np.fromiter((len(mesh.vert_adj[vi]) for vi in irr_verts), dtype=np.int64, count=n_irr)
        pole_nrms = mesh.vertex_normals[irr_verts]
        h_m = max(mesh.median_edge_len / inp.diag, 1e-5)

        b_crease = np.zeros(n_irr, dtype=np.float64)
        ftree = inp.features["tree"]
        if ftree is not None and inp.features["total_len"] >= 0.15:
            df, _ = ftree.query(pole_pts, k=1, workers=1)
            b_crease = np.exp(-((df / (0.75 * h_m)) ** 2))
            corners = inp.features["corners"]
            if len(corners) > 0:
                dc, _ = cKDTree(corners).query(pole_pts, k=1, workers=1)
                is_true_corner = (pole_degs == 3) & (dc <= 1.0 * h_m)
                b_crease = np.where(is_true_corner, 0.0, b_crease)

        b_rim = np.zeros(n_irr, dtype=np.float64)
        if not inp.landmarks_declined and inp.landmarks:
            for lm in inp.landmarks:
                c = np.asarray(lm["pos_norm"], dtype=np.float64)
                r = max(float(lm["radius_norm"]), 0.015)
                rho = np.linalg.norm(pole_pts - c[None, :], axis=1)
                b_rim = np.maximum(b_rim, np.exp(-(((rho - r) / (0.30 * r)) ** 2)))

        b_hinge = np.zeros(n_irr, dtype=np.float64)
        if len(inp.tube_stations) >= 2:
            for st in inp.tube_stations:
                c = st["center"]
                ax = st["axis"]
                r = max(float(st["radius"]), 0.015)
                rel = pole_pts - c[None, :]
                z_proj = rel @ ax
                r_perp = np.linalg.norm(rel - z_proj[:, None] * ax[None, :], axis=1)
                in_band = np.abs(z_proj) <= 0.55 * r
                val = np.where(in_band, np.exp(-(((r_perp - r) / (0.35 * r)) ** 2)), 0.0)
                b_hinge = np.maximum(b_hinge, val)

        b_curv_sil = np.zeros(n_irr, dtype=np.float64)
        if len(inp.sample_pts) > 0:
            _, nn = inp.sample_tree.query(pole_pts, k=1, workers=1)
            k_rel = np.clip(
                (inp.kappa_mag[nn] - inp.kappa_med) / (inp.kappa_p95 - inp.kappa_med + 1.0),
                0.0,
                1.0,
            )
            sil_vis = np.ones(n_irr, dtype=np.float64)
            if len(inp.T) > 0:
                ray_dirs = _fibonacci_sphere(26)
                eval_idx = np.arange(n_irr) if n_irr <= 800 else np.linspace(0, n_irr - 1, 800, dtype=np.int64)
                sub_p = pole_pts[eval_idx]
                sub_n = pole_nrms[eval_idx]
                dots = np.abs(sub_n @ ray_dirs.T)
                pi_list, di_list = np.where(dots <= 0.35)
                if len(pi_list) > 0:
                    origs = sub_p[pi_list] + 2e-3 * sub_n[pi_list]
                    rdirs = ray_dirs[di_list]
                    hit_mask = inp.ray_mesh.ray.intersects_any(ray_origins=origs, ray_directions=rdirs)
                    tot_g = np.bincount(pi_list, minlength=len(eval_idx)).astype(np.float64)
                    vis_g = np.bincount(pi_list, weights=(~hit_mask).astype(np.float64), minlength=len(eval_idx))
                    sub_vis = np.where(tot_g > 0, vis_g / np.maximum(tot_g, 1.0), 1.0)
                    if n_irr <= 800:
                        sil_vis = sub_vis
                    else:
                        sil_vis[:] = float(np.mean(sub_vis))
            b_curv_sil = 0.8 * k_rel * sil_vis

        hazard = np.maximum.reduce([b_crease, b_rim, b_hinge, b_curv_sil])
        s_place = float(1.0 - np.mean(hazard))
        mean_hazards = {
            "crease": round(float(np.mean(b_crease)), 4),
            "rim": round(float(np.mean(b_rim)), 4),
            "hinge": round(float(np.mean(b_hinge)), 4),
            "curv_sil": round(float(np.mean(b_curv_sil)), 4),
        }

    score = math.sqrt(max(0.0, s_count) * max(0.0, s_place))
    return {
        "score": round(max(0.0, min(1.0, score)), 5),
        "applicable": True,
        "n_interior": n_int,
        "n_irregular": n_irr,
        "irregular_share": round(n_irr / max(n_int, 1), 4),
        "n_min_poles": n_min,
        "star_excess": star_excess,
        "rho_star": round(rho_star, 5),
        "valence_hist": {str(k): int(v) for k, v in sorted(val_hist.items())},
        "s_count": round(s_count, 4),
        "s_place": round(s_place, 4),
        "mean_hazards": mean_hazards,
    }


def _comp7_loop_structure_v11(mesh: PolyMeshData, loop_info: dict[str, Any]) -> dict[str, Any]:
    n_f = len(mesh.faces)
    if n_f == 0 or loop_info["quad_edges"] == 0:
        return {
            "score": 0.0,
            "applicable": True,
            "clean_edge_share": 0.0,
            "non_spiral_score": 0.0,
            "median_loop_len": 0.0,
            "edge_weighted_median_loop_len": 0.0,
            "s_len": 0.0,
            "spiral_loop_count": 0,
        }

    tri_equiv = sum(max(1, len(f) - 2) for f in mesh.faces)
    q_eq = max(tri_equiv / 2.0, 1.0)
    f_clean = float(loop_info["clean_non_spiral_edge_share"])
    s_non_spiral = float(loop_info["non_spiral_score"])
    ew_med = float(loop_info["edge_weighted_median_loop_len"])
    target_len = max(4.0, 0.35 * math.sqrt(q_eq))
    s_len = max(0.0, min(1.0, ew_med / target_len))
    score = s_non_spiral * 0.5 * (f_clean + s_len)
    return {
        "score": round(max(0.0, min(1.0, score)), 5),
        "applicable": True,
        "clean_edge_share": round(f_clean, 4),
        "non_spiral_score": round(s_non_spiral, 4),
        "median_loop_len": loop_info["median_loop_len"],
        "edge_weighted_median_loop_len": ew_med,
        "s_len": round(s_len, 4),
        "spiral_loop_count": loop_info["spiral_loop_count"],
        "pure_closed_loops": len(loop_info["pure_closed_loops"]),
    }


def _comp8_patch_layout_v11(mesh: PolyMeshData) -> dict[str, Any]:
    bc = compute_motorcycle_base_complex(mesh)
    p1k = float(bc["patches_per_1k_quads"])
    if bc["n_patches"] == 0:
        return {"score": 0.0, "applicable": True, **bc}
    score = 1.0 / (1.0 + p1k / 60.0)
    return {
        "score": round(max(0.0, min(1.0, score)), 5),
        "applicable": True,
        **bc,
    }


def _comp9_element_quality_v11(mesh: PolyMeshData) -> dict[str, Any]:
    n_f = len(mesh.faces)
    if n_f == 0:
        return {"score": 0.0, "applicable": True}

    areas = mesh.face_areas
    tot_a = float(areas.sum())
    if tot_a <= 1e-18:
        return {"score": 0.0, "applicable": True}

    sjs = np.empty(n_f, dtype=np.float64)
    aspects = np.empty(n_f, dtype=np.float64)
    mean_el = np.empty(n_f, dtype=np.float64)
    quad_area = 0.0

    for fi, f in enumerate(mesh.faces):
        sjs[fi] = _scaled_jacobian_face(mesh.V, f)
        pts = mesh.V[f]
        el = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
        emax = float(np.max(el))
        emin = float(np.min(el))
        aspects[fi] = emin / emax if emax > 1e-15 else 0.0
        mean_el[fi] = float(np.mean(el))
        if len(f) == 4:
            quad_area += areas[fi]

    sj_pos = np.maximum(0.0, sjs)
    sj_neg_frac = float(np.mean(sjs <= 0.0))
    s_sj = float(np.sum(areas * sj_pos) / tot_a) * math.exp(-10.0 * sj_neg_frac)
    s_aspect = float(np.sum(areas * aspects) / tot_a)
    s_quad = quad_area / tot_a

    adj_ratios: list[float] = []
    for fl in mesh.edge_faces.values():
        if len(fl) == 2:
            l1, l2 = mean_el[fl[0]], mean_el[fl[1]]
            mx = max(l1, l2)
            if mx > 1e-15:
                adj_ratios.append(min(l1, l2) / mx)
    adj_mean = float(np.mean(adj_ratios)) if adj_ratios else 1.0

    all_el = np.fromiter(
        (float(np.linalg.norm(mesh.V[b] - mesh.V[a])) for a, b in mesh.edge_faces.keys()),
        dtype=np.float64,
        count=len(mesh.edge_faces),
    )
    pos_el = all_el[all_el > 1e-15]
    log_std = float(np.std(np.log(pos_el))) if len(pos_el) > 1 else 0.0
    s_unif = adj_mean * math.exp(-0.25 * log_std)

    score = 0.25 * (s_sj + s_aspect + s_unif + s_quad)
    return {
        "score": round(float(max(0.0, min(1.0, score))), 5),
        "applicable": True,
        "s_sj": round(float(s_sj), 4),
        "sj_mean_raw": round(float(np.sum(areas * sjs) / tot_a), 4),
        "sj_neg_count": int(np.sum(sjs <= 0.0)),
        "s_aspect": round(float(s_aspect), 4),
        "s_unif": round(float(s_unif), 4),
        "s_quad": round(float(s_quad), 4),
        "quad_count": sum(1 for f in mesh.faces if len(f) == 4),
        "tri_count": sum(1 for f in mesh.faces if len(f) == 3),
        "ngon_count": sum(1 for f in mesh.faces if len(f) > 4),
    }


def _comp10_density_fit_v11(
    mesh: PolyMeshData,
    V_norm: np.ndarray,
    inp: InputAnalysisV11,
) -> dict[str, Any]:
    n_f = len(mesh.faces)
    if n_f == 0 or len(inp.sample_pts) == 0:
        return {"score": 0.0, "applicable": True}

    areas = mesh.face_areas
    tot_a = float(areas.sum())
    if tot_a <= 1e-18:
        return {"score": 0.0, "applicable": True}

    h_f = np.empty(n_f, dtype=np.float64)
    cents_n = np.empty((n_f, 3), dtype=np.float64)
    for fi, f in enumerate(mesh.faces):
        pts = V_norm[f]
        cents_n[fi] = pts.mean(axis=0)
        h_f[fi] = float(np.mean(np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)))

    _, nn = inp.sample_tree.query(cents_n, k=1, workers=1)
    target_shape = np.sqrt(np.maximum(inp.lfs[nn], 1e-6))

    valid = (h_f > 1e-12) & (areas > 1e-18)
    if not np.any(valid):
        return {"score": 0.0, "applicable": True}

    ratios = h_f[valid] / target_shape[valid]
    c_scale = _weighted_median(ratios, areas[valid])
    h_hat = max(c_scale, 1e-12) * target_shape[valid]
    log_err = np.log(h_f[valid] / h_hat)
    rms_log = math.sqrt(float(np.sum(areas[valid] * (log_err ** 2)) / float(areas[valid].sum())))
    score = math.exp(-1.5 * rms_log)
    return {
        "score": round(max(0.0, min(1.0, score)), 5),
        "applicable": True,
        "rms_log_err": round(rms_log, 4),
        "lfs_p10": round(float(np.percentile(inp.lfs, 10.0)), 4),
        "lfs_p90": round(float(np.percentile(inp.lfs, 90.0)), 4),
    }


def _evaluate_scope_v11(
    mesh: PolyMeshData,
    inp: InputAnalysisV11,
    *,
    is_region: bool = False,
) -> dict[str, Any]:
    """Compute all 10 components + FOLLOWS/USABLE/TOPO_SCORE on a PolyMeshData (whole or masked submesh)."""
    V_norm = (mesh.V - inp.center[None, :]) / inp.diag if len(mesh.V) else np.zeros((0, 3), dtype=np.float64)
    loop_info = decompose_quad_edge_loops(mesh)
    pure_closed = loop_info["pure_closed_loops"]

    c1 = _comp1_curv_align_v11(mesh, V_norm, inp, is_region=is_region)
    c2 = _comp2_feature_capture_v11(mesh, V_norm, inp, is_region=is_region)
    c3 = _comp3_landmark_loops_v11(mesh, V_norm, inp, pure_closed, is_region=is_region)
    c4 = _comp4_sweep_loops_v11(mesh, V_norm, inp, pure_closed, is_region=is_region)
    c5 = _comp5_symmetry_v11(mesh, V_norm, inp, is_region=is_region)

    c6 = _comp6_poles_v11(mesh, V_norm, inp)
    c7 = _comp7_loop_structure_v11(mesh, loop_info)
    c8 = _comp8_patch_layout_v11(mesh)
    c9 = _comp9_element_quality_v11(mesh)
    c10 = _comp10_density_fit_v11(mesh, V_norm, inp)

    follows_map = {
        "curv_align": c1,
        "feature_capture": c2,
        "landmark_loops": c3,
        "sweep_loops": c4,
        "symmetry": c5,
    }
    usable_map = {
        "poles": c6,
        "loop_structure": c7,
        "patch_layout": c8,
        "element_quality": c9,
        "density_fit": c10,
    }

    follows_vals = [v["score"] for v in follows_map.values() if v["applicable"] and v["score"] is not None]
    usable_vals = [v["score"] for v in usable_map.values() if v["applicable"] and v["score"] is not None]

    follows_score = round(float(np.mean(follows_vals)), 5) if follows_vals else None
    usable_score = round(float(np.mean(usable_vals)), 5) if usable_vals else 0.0
    topo_score = (
        round(0.5 * (follows_score + usable_score), 5)
        if follows_score is not None
        else usable_score
    )

    return {
        "follows": follows_score,
        "usable": usable_score,
        "topo_score": topo_score,
        "follows_applicable": [k for k, v in follows_map.items() if v["applicable"]],
        "components": {**follows_map, **usable_map},
        "mesh_summary": {
            "vertices": len(mesh.V),
            "faces": len(mesh.faces),
            "edges": len(mesh.edge_faces),
            "boundary_edges": len(mesh.bnd_edges),
            "nonmanifold_edges": len(mesh.nm_edges),
            "quads": c9.get("quad_count", 0),
            "tris": c9.get("tri_count", 0),
            "ngons": c9.get("ngon_count", 0),
            "tri_equiv": sum(max(1, len(f) - 2) for f in mesh.faces),
        },
    }


# ----------------------------------------------------------------------------
# Public scoring API (v1.1)
# ----------------------------------------------------------------------------


def score_mesh_v11(
    candidate: str | Path | PolyMeshData,
    input_ref: str | Path | PolyMeshData | InputAnalysisV11 | None = None,
    *,
    face_mask: np.ndarray | list[bool] | None = None,
    fymesher_bin: str | Path | None = None,
    guides_path: str | Path | None = None,
    landmarks_path: str | Path | None = None,
    landmarks_override: list[dict[str, Any]] | None = None,
    detect_landmarks: bool = True,
    weld: bool = True,
) -> dict[str, Any]:
    """Evaluate the v1.1 10-component topology score, with optional per-face deforming-region mask.

    Always computes the full whole-mesh score (`result["whole"]`). When `face_mask` is provided
    (and selects >= 1 face), also computes all 10 components inside the masked submesh
    (`result["region"]`) and exposes `region` at top-level (`primary_scope == "region"`).
    """
    t0 = time.perf_counter()
    cand = candidate if isinstance(candidate, PolyMeshData) else load_poly_mesh(candidate, weld=weld)

    if isinstance(input_ref, InputAnalysisV11):
        inp = input_ref
    else:
        ref_src = cand if input_ref is None else input_ref
        inp = analyze_input_v11(
            ref_src,
            fymesher_bin=fymesher_bin,
            guides_path=guides_path,
            landmarks_path=landmarks_path,
            landmarks_override=landmarks_override,
            detect_landmarks=detect_landmarks,
        )

    t_score_start = time.perf_counter()
    whole = _evaluate_scope_v11(cand, inp, is_region=False)

    region: dict[str, Any] | None = None
    mask_summary: dict[str, Any] | None = None
    if face_mask is not None:
        mask_arr = np.asarray(face_mask, dtype=bool)
        if len(mask_arr) != len(cand.faces):
            raise ValueError(f"face_mask length {len(mask_arr)} != candidate faces {len(cand.faces)}")
        if np.any(mask_arr):
            sub_mesh = extract_submesh(cand, mask_arr)
            region = _evaluate_scope_v11(sub_mesh, inp, is_region=True)
            tot_a = max(float(cand.face_areas.sum()), 1e-18)
            reg_a = float(cand.face_areas[mask_arr].sum())
            mask_summary = {
                "masked_faces": int(np.sum(mask_arr)),
                "total_faces": len(cand.faces),
                "face_share": round(float(np.mean(mask_arr)), 4),
                "area_share": round(reg_a / tot_a, 4),
                "region_quad_share": region["components"]["element_quality"].get("s_quad", 0.0),
            }
            region["mask_summary"] = mask_summary

    primary = region if region is not None else whole
    primary_scope = "region" if region is not None else "whole"

    score_s = round(time.perf_counter() - t_score_start, 4)
    total_s = round(time.perf_counter() - t0, 4)

    return {
        "version": SCORE_VERSION_V11,
        "primary_scope": primary_scope,
        "follows": primary["follows"],
        "usable": primary["usable"],
        "topo_score": primary["topo_score"],
        "follows_applicable": primary["follows_applicable"],
        "components": primary["components"],
        "mesh_summary": primary["mesh_summary"],
        "whole": whole,
        "region": region,
        "mask_summary": mask_summary,
        "timing": {
            "input_analysis_s": inp.analysis_seconds,
            "score_s": score_s,
            "total_s": total_s,
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Score a candidate mesh's topology with v1.1 (FOLLOWS + USABLE).")
    ap.add_argument("candidate", type=Path, help="Candidate mesh (.obj/.glb/.gltf)")
    ap.add_argument("--input", type=Path, default=None, help="Reference input mesh (default: candidate itself)")
    ap.add_argument("--fymesher-bin", type=Path, default=None, help="Optional fymesher CLI binary")
    ap.add_argument("--guides", type=Path, default=None, help="External fymesher guides.json file for C3")
    ap.add_argument("--landmarks", type=Path, default=None, help="External landmarks JSON file for C3")
    ap.add_argument("--stitched-report", type=Path, default=None, help="Optional FYM-T2 template report JSON for region mask")
    ap.add_argument("--no-landmarks", action="store_true", help="Disable consensus landmark detector")
    ap.add_argument("--out", type=Path, default=None, help="Write JSON report here")
    args = ap.parse_args(argv)

    cand = load_poly_mesh(args.candidate, weld=True)
    fmask = extract_stitched_template_mask(
        cand,
        report_path=args.stitched_report,
        obj_path=args.candidate if args.candidate.suffix.lower() == ".obj" else None,
    )
    res = score_mesh_v11(
        cand,
        args.input,
        face_mask=fmask,
        fymesher_bin=args.fymesher_bin,
        guides_path=args.guides,
        landmarks_path=args.landmarks,
        detect_landmarks=not args.no_landmarks,
    )
    txt = json.dumps(res, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt + "\n", encoding="utf-8")
    else:
        print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
