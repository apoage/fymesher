"""FYM-TQ5 Design A2: structural rule cards (landmark rings, feature flow, pole curvature placement).

Each rule is exposed as a pure function `mesh -> float` (returning NaN when a mesh has no detected
landmarks or feature curves to judge), and also accepts an optional precomputed `A2Context` built
once per input reference surface so multiple candidates of the same input are evaluated against the
exact same detected rings, feature curves, and reference curvature field.

Rules:
  - A2_ring_loop_coverage   (higher is better, [0, 1]): fraction of detected ring landmarks
    (via `scripts/spikes/rings` library) covered by a pure closed quad edge loop within tolerance.
  - A2_feature_edge_flow    (higher is better, [0, 1]): fraction of detected feature-curve length
    (via `fymesher features --mode voting`) lying along mesh edges rather than crossed by faces.
  - A2_pole_high_curvature  (lower is better, [0, 1]): fraction of interior topological poles
    located in high total-curvature (|H| + sqrt(|K|)) regions.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from .mesh_io import PolyMeshData, load_poly_mesh, save_poly_obj

REPO_ROOT = Path(__file__).resolve().parents[3]
RINGS_DIR = REPO_ROOT / "scripts/spikes/rings"

A2_RULE_DIRECTIONS: dict[str, str] = {
    "A2_ring_loop_coverage": "higher",
    "A2_feature_edge_flow": "higher",
    "A2_pole_high_curvature": "lower",
}


# ---------------------------------------------------------------------------
# Pure closed quad loop tracing & polyline distance (reusing rings/loop_metrics_k3)
# ---------------------------------------------------------------------------

def _ensure_rings_importable() -> bool:
    if not RINGS_DIR.exists():
        return False
    s = str(RINGS_DIR)
    if s not in sys.path:
        sys.path.insert(0, s)
    return True


def _build_polyline_lookup(pts_loop: np.ndarray) -> tuple[np.ndarray, np.ndarray, cKDTree] | None:
    """Precompute segment starts, vectors, and 4x-subdivided cKDTree for a closed polyline."""
    m = len(pts_loop)
    if m < 3:
        return None
    a = pts_loop
    b = np.roll(pts_loop, -1, axis=0)
    ab = b - a
    t_vals = np.array([0.0, 0.25, 0.5, 0.75], dtype=np.float64)
    sub = (a[:, None, :] + t_vals[None, :, None] * ab[:, None, :]).reshape(-1, 3)
    return a, ab, cKDTree(sub)


def _polyline_closest_dists_cached(
    lookup: tuple[np.ndarray, np.ndarray, cKDTree] | None,
    query_pts: np.ndarray,
) -> np.ndarray:
    """Exact point-to-closed-polyline distance using a prebuilt `_build_polyline_lookup`."""
    if lookup is None or len(query_pts) == 0:
        return np.full(len(query_pts), 1e9, dtype=np.float64)
    a, ab, tree = lookup
    k_q = min(6, len(a) * 4)
    _, idx = tree.query(query_pts, k=k_q)
    if k_q == 1:
        idx = idx[:, None]
    seg_ids = idx // 4
    p_a = a[seg_ids]
    v_ab = ab[seg_ids]
    l2 = np.maximum(np.sum(v_ab * v_ab, axis=2), 1e-24)
    diff = query_pts[:, None, :] - p_a
    frac = np.clip(np.sum(diff * v_ab, axis=2) / l2, 0.0, 1.0)
    proj = p_a + frac[:, :, None] * v_ab
    dists = np.linalg.norm(query_pts[:, None, :] - proj, axis=2)
    return dists.min(axis=1)


def _polyline_closest_dists(pts_loop: np.ndarray, query_pts: np.ndarray) -> np.ndarray:
    """Exact point-to-closed-polyline distance for each query point."""
    return _polyline_closest_dists_cached(_build_polyline_lookup(pts_loop), query_pts)


def trace_pure_closed_quad_loops(mesh: PolyMeshData) -> list[list[int]]:
    """Trace every pure straight-through closed valence-4 edge loop on a PolyMeshData."""
    faces = mesh.faces
    adj = mesh.vert_adj
    ef = mesh.edge_faces

    def _next_straight(u: int, v: int) -> int | None:
        if len(adj[v]) != 4:
            return None
        k_in = (u, v) if u < v else (v, u)
        f_in = set(ef.get(k_in, []))
        if len(f_in) != 2 or any(len(faces[fi]) != 4 for fi in f_in):
            return None
        cands = []
        for w in adj[v]:
            if w == u:
                continue
            k_out = (v, w) if v < w else (w, v)
            f_out = set(ef.get(k_out, []))
            if not (f_in & f_out):
                cands.append(w)
        return cands[0] if len(cands) == 1 else None

    visited_dir: set[tuple[int, int]] = set()
    closed_loops: list[list[int]] = []
    for a, b in ef:
        for start in ((a, b), (b, a)):
            if start in visited_dir:
                continue
            path = [start[0], start[1]]
            cur = start
            seen_local = {cur}
            closed = False
            while True:
                nxt = _next_straight(cur[0], cur[1])
                if nxt is None:
                    break
                nd = (cur[1], nxt)
                if nd == start:
                    closed = True
                    break
                if nd in seen_local or nd in visited_dir:
                    break
                seen_local.add(nd)
                path.append(nxt)
                cur = nd
            # Straight-through valence-4 continuation is a 1-to-1 bijection on interior quad edges,
            # so directed components are strictly disjoint cycles and open paths. Every edge in
            # `seen_local` (and its reverse) belongs to the same component and needs no re-walk!
            for u, v in seen_local:
                visited_dir.add((u, v))
                visited_dir.add((v, u))
            if closed:
                lv = path[:-1]
                if len(lv) >= 3:
                    closed_loops.append(lv)
    return closed_loops


# ---------------------------------------------------------------------------
# Ring landmark detection via `scripts/spikes/rings` library
# ---------------------------------------------------------------------------

def detect_ring_landmarks(
    mesh: PolyMeshData,
    *,
    fymesher_bin: str | Path | None = None,
    force_accept: bool = False,
    max_work_tris: int = 12000,
) -> dict[str, Any]:
    """Detect ring landmarks and concentric harmonic rings by reusing `scripts/spikes/rings`.

    Returns:
      {
        "accepted": bool,
        "decline_reasons": list[str],
        "landmarks": list[dict],
        "rings_world": dict[str, list[np.ndarray]],  # lm_id -> concentric (K, 3) rings in world coords
        "diag": float,
      }
    """
    empty: dict[str, Any] = {
        "accepted": False,
        "decline_reasons": [],
        "landmarks": [],
        "rings_world": {},
        "diag": float(mesh.diag),
    }
    V_in, T_in = mesh.to_tri_arrays()
    if len(V_in) < 20 or len(T_in) < 20:
        empty["decline_reasons"] = ["mesh_too_small"]
        return empty
    if not _ensure_rings_importable():
        empty["decline_reasons"] = ["rings_spike_missing"]
        return empty

    try:
        import common as rings_common  # type: ignore
        import landmarks as rings_lm  # type: ignore
        import rings_layout as rings_rl  # type: ignore
        import scalar_fields as rings_sf  # type: ignore
    except Exception as exc:
        empty["decline_reasons"] = [f"rings_import_failed:{exc}"]
        return empty

    with tempfile.TemporaryDirectory(prefix="a2_rings_") as td:
        td_p = Path(td)
        raw_obj = td_p / "raw.obj"
        save_poly_obj(raw_obj, V_in, T_in)
        work_obj = raw_obj

        if len(T_in) > max_work_tris and fymesher_bin is not None:
            dec_obj = td_p / "work_dec.obj"
            cmd = [
                "timeout",
                "-s",
                "KILL",
                "900",
                "prlimit",
                "--as=12000000000",
                str(fymesher_bin),
                "decimate",
                str(raw_obj),
                "-o",
                str(dec_obj),
                "--target-faces",
                str(max_work_tris),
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
                empty["decline_reasons"] = ["cleaned_mesh_too_small"]
                return empty
            if fymesher_bin is not None and Path(fymesher_bin).exists():
                fields = rings_sf.compute_all_scalar_fields(md, str(fymesher_bin), td_p, tag="a2")
            else:
                # Re-use rings scalar field library functions directly with libigl AO fallback
                import igl  # type: ignore

                L_psd, M = rings_common.build_positive_laplacian(md.Vn, md.F)
                ms_curv = rings_sf.compute_multiscale_mean_curvature(md, L_psd, M)
                ao_v = igl.ambient_occlusion(md.Vn, md.F, md.Vn + 1e-4 * md.N, md.N, 64)
                vis_v = 1.0 - np.clip(ao_v, 0.0, 1.0)
                depth_raw = 1.0 - vis_v
                depth_smooth = rings_common.heat_diffuse(L_psd, M, depth_raw, 0.014)
                vis_ao = {
                    "vis_vertex": vis_v,
                    "depth_raw": depth_raw,
                    "field": depth_smooth,
                    "source": "igl_ao_fallback",
                }
                sdf = rings_sf.compute_shape_diameter(md, L_psd, M)
                geo = rings_sf.compute_centroid_geodesic(md, L_psd, M)
                fields = {
                    "L_psd": L_psd,
                    "M": M,
                    "ms_mean_curv": ms_curv,
                    "vis_ao": vis_ao,
                    "sdf": sdf,
                    "geo_centroid": geo,
                }
            sym = rings_lm.detect_bilateral_symmetry(md)
            gate_metrics = rings_lm.compute_organic_gate_metrics(md)
            per_field = rings_lm.extract_landmarks_per_field(md, fields, sym)
            fused = per_field["fused"]
            accepted, reasons = rings_lm.evaluate_decline_gate(gate_metrics, sym, fused)
            if (not accepted and not force_accept) or not fused:
                empty["decline_reasons"] = list(reasons) if reasons else ["no_landmarks"]
                return empty
            local = rings_rl.build_local_rings_and_spokes(md, fields["L_psd"], fused)
        except Exception as exc:
            empty["decline_reasons"] = [f"rings_error:{exc}"]
            return empty

        rings_world: dict[str, list[np.ndarray]] = {}
        for lid, loops_n in local["local_rings"].items():
            w_loops = [
                np.asarray(lp, dtype=np.float64) * float(md.diag) + np.asarray(md.center, dtype=np.float64)[None, :]
                for lp in loops_n
                if len(lp) >= 3
            ]
            if w_loops:
                rings_world[lid] = w_loops

        return {
            "accepted": bool(accepted or force_accept),
            "decline_reasons": list(reasons),
            "landmarks": [lm.to_public_dict() for lm in fused],
            "rings_world": rings_world,
            "diag": float(mesh.diag),
        }


# ---------------------------------------------------------------------------
# Feature curve detection via `fymesher features`
# ---------------------------------------------------------------------------

def _dihedral_feature_segments(mesh: PolyMeshData, angle_deg: float = 35.0) -> np.ndarray:
    """Fallback dihedral + open-boundary feature segments of shape (M, 2, 3)."""
    cos_thr = math.cos(math.radians(angle_deg))
    segs: list[tuple[np.ndarray, np.ndarray]] = []
    V = mesh.V
    FN = mesh.face_normals
    for (a, b), flist in mesh.edge_faces.items():
        is_feat = False
        if len(flist) == 1:
            is_feat = True
        elif len(flist) == 2:
            dot = float(np.dot(FN[flist[0]], FN[flist[1]]))
            if dot < cos_thr:
                is_feat = True
        elif len(flist) > 2:
            is_feat = True
        if is_feat:
            segs.append((V[a], V[b]))
    if not segs:
        return np.zeros((0, 2, 3), dtype=np.float64)
    return np.asarray(segs, dtype=np.float64)


def detect_feature_curves(
    mesh: PolyMeshData,
    *,
    fymesher_bin: str | Path | None = None,
    angle_deg: float = 35.0,
    include_boundary: bool = True,
) -> dict[str, Any]:
    """Detect feature curves on `mesh` using `fymesher features --mode voting --dump` (dihedral fallback if bin None).

    Returns:
      {
        "source": "fymesher_voting" | "fymesher_dihedral" | "dihedral_fallback",
        "segments": (M, 2, 3) float64 world-coordinate feature edge segments,
        "total_length": float,
      }
    """
    V_tri, T_tri = mesh.to_tri_arrays()
    if len(V_tri) == 0 or len(T_tri) == 0:
        return {"source": "empty", "segments": np.zeros((0, 2, 3), dtype=np.float64), "total_length": 0.0}

    edges_world: list[tuple[np.ndarray, np.ndarray]] | None = None
    source = "dihedral_fallback"

    if fymesher_bin is not None and Path(fymesher_bin).exists():
        # Order vertices by first appearance in T_tri so our vertex indices match tobj/fymesher bit-for-bit!
        flat = T_tri.ravel()
        _, first_idx = np.unique(flat, return_index=True)
        order_v = flat[np.sort(first_idx)]
        inv = np.empty(len(V_tri), dtype=np.int64)
        inv[order_v] = np.arange(len(order_v), dtype=np.int64)
        V_ord = V_tri[order_v]
        T_ord = inv[T_tri]

        with tempfile.TemporaryDirectory(prefix="a2_feat_") as td:
            td_p = Path(td)
            in_obj = td_p / "in.obj"
            dump_json = td_p / "feat.json"
            save_poly_obj(in_obj, V_ord, T_ord)
            cmd = [
                "timeout",
                "-s",
                "KILL",
                "900",
                "prlimit",
                "--as=12000000000",
                str(fymesher_bin),
                "features",
                str(in_obj),
                "--mode",
                "voting",
                "--angle",
                str(angle_deg),
                "--weld",
                "-1",
                "--dump",
                str(dump_json),
            ]
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
                if r.returncode == 0 and dump_json.exists():
                    data = json.loads(dump_json.read_text(encoding="utf-8"))
                    raw = data.get("edges", [])
                    n_v = len(V_ord)
                    parsed_ord: set[tuple[int, int]] = set()
                    for e in raw:
                        a, b = int(e[0]), int(e[1])
                        if 0 <= a < n_v and 0 <= b < n_v and a != b:
                            parsed_ord.add((a, b) if a < b else (b, a))
                    if include_boundary:
                        # Map mesh.bnd_edges into V_ord index space via `inv`
                        used_set = set(int(x) for x in order_v)
                        for ba, bb in mesh.bnd_edges:
                            if ba in used_set and bb in used_set:
                                ia, ib = int(inv[ba]), int(inv[bb])
                                parsed_ord.add((ia, ib) if ia < ib else (ib, ia))
                    if parsed_ord:
                        arr = np.asarray(sorted(parsed_ord), dtype=np.int64)
                        segs = np.stack([V_ord[arr[:, 0]], V_ord[arr[:, 1]]], axis=1)
                    else:
                        segs = np.zeros((0, 2, 3), dtype=np.float64)
                    edges_world = []
                    source = "fymesher_voting"
            except (OSError, subprocess.SubprocessError, ValueError):
                edges_world = None

    if edges_world is None:
        segs = _dihedral_feature_segments(mesh, angle_deg=angle_deg)

    if len(segs) > 0:
        lens = np.linalg.norm(segs[:, 1] - segs[:, 0], axis=1)
        keep = lens > 1e-12
        segs = segs[keep]
        tot_len = float(lens[keep].sum())
    else:
        tot_len = 0.0

    return {"source": source, "segments": segs, "total_length": tot_len}


# ---------------------------------------------------------------------------
# Intrinsic scale-invariant vertex curvature (|H| + sqrt(|K|))
# ---------------------------------------------------------------------------

def compute_vertex_curvature(mesh: PolyMeshData) -> np.ndarray:
    """Scale-invariant combined mean + Gaussian curvature magnitude `(|H| + sqrt(|K|)) * diag` per vertex.

    Catches both elliptic/hyperbolic curvature (domes, saddles, corners via angle defect K) AND
    cylindrical/developable bending curvature (fillets, ridges, bent limbs via dihedral mean curvature H).
    """
    n_v = len(mesh.V)
    if n_v == 0 or not mesh.faces:
        return np.zeros(0, dtype=np.float64)

    V = mesh.V
    FN = mesh.face_normals
    v_area = np.zeros(n_v, dtype=np.float64)
    angle_sum = np.zeros(n_v, dtype=np.float64)

    for fi, f in enumerate(mesh.faces):
        k = len(f)
        fa = float(mesh.face_areas[fi])
        share = fa / max(k, 1)
        P = V[f]
        e_next = np.roll(P, -1, axis=0) - P
        e_prev = np.roll(P, 1, axis=0) - P
        ln = np.linalg.norm(e_next, axis=1)
        lp = np.linalg.norm(e_prev, axis=1)
        cos_a = np.einsum("ij,ij->i", e_next, e_prev) / np.maximum(ln * lp, 1e-30)
        ang = np.arccos(np.clip(cos_a, -1.0, 1.0))
        for j, vi in enumerate(f):
            v_area[vi] += share
            angle_sum[vi] += float(ang[j])

    # Discrete Gaussian curvature K_v = (2*pi - sum_angles) / A_v
    min_a = max(float(np.median(v_area[v_area > 0])) * 1e-4, 1e-18) if np.any(v_area > 0) else 1e-18
    safe_area = np.maximum(v_area, min_a)
    defect = np.abs(2.0 * math.pi - angle_sum)
    if mesh.bnd_verts:
        for bv in mesh.bnd_verts:
            defect[bv] = 0.0
    k_gauss = np.sqrt(defect / safe_area)

    # Discrete unsigned mean curvature H_v = (1 / (4 A_v)) * sum_{e incident to v} |e| * theta_e
    h_acc = np.zeros(n_v, dtype=np.float64)
    for (a, b), flist in mesh.edge_faces.items():
        if len(flist) != 2:
            continue
        dot = float(np.dot(FN[flist[0]], FN[flist[1]]))
        theta = math.acos(max(-1.0, min(1.0, dot)))
        if theta < 1e-9:
            continue
        elen = float(np.linalg.norm(V[b] - V[a]))
        contrib = 0.25 * elen * theta
        h_acc[a] += contrib
        h_acc[b] += contrib
    k_mean = h_acc / safe_area

    return (k_mean + k_gauss) * float(mesh.diag)


def _interior_pole_indices(mesh: PolyMeshData) -> np.ndarray:
    """Indices of interior topological poles.

    - All-quad star: pole iff valence != 4.
    - All-tri star: pole iff valence != 6.
    - Mixed quad/tri or n-gon star: always irregular (pole).
    """
    n_v = len(mesh.V)
    poles: list[int] = []
    bnd = mesh.bnd_verts
    faces = mesh.faces
    for vi in range(n_v):
        if vi in bnd:
            continue
        vfs = mesh.vert_faces[vi]
        if not vfs:
            continue
        arities = {len(faces[fi]) for fi in vfs}
        val = len(mesh.vert_adj[vi])
        if arities == {4}:
            if val != 4:
                poles.append(vi)
        elif arities == {3}:
            if val != 6:
                poles.append(vi)
        else:
            poles.append(vi)
    return np.asarray(poles, dtype=np.int64)


# ---------------------------------------------------------------------------
# Precomputed reference context (one per input model)
# ---------------------------------------------------------------------------

@dataclass
class A2Context:
    """Reference-surface structures shared across all candidates of one input mesh."""

    diag: float
    rings_world: dict[str, list[np.ndarray]]
    rings_accepted: bool
    rings_decline_reasons: list[str]
    feature_segments: np.ndarray  # (M, 2, 3)
    feature_source: str
    feature_total_length: float
    ref_curv_pts: np.ndarray  # (N_ref, 3) interior vertices
    ref_curv_vals: np.ndarray  # (N_ref,)
    ref_curv_thr: float
    ref_curv_tree: cKDTree | None = field(default=None, repr=False)


def build_a2_context(
    ref_mesh: PolyMeshData | str | Path,
    *,
    fymesher_bin: str | Path | None = None,
    feature_angle_deg: float = 35.0,
    detect_rings: bool = True,
    high_curv_quantile: float = 0.75,
) -> A2Context:
    """Compute input-surface ring landmarks, feature curves, and curvature field once."""
    rm = ref_mesh if isinstance(ref_mesh, PolyMeshData) else load_poly_mesh(ref_mesh)
    if detect_rings:
        rinfo = detect_ring_landmarks(rm, fymesher_bin=fymesher_bin)
    else:
        rinfo = {"accepted": False, "decline_reasons": ["disabled"], "rings_world": {}}
    finfo = detect_feature_curves(rm, fymesher_bin=fymesher_bin, angle_deg=feature_angle_deg)

    curv = compute_vertex_curvature(rm)
    int_mask = np.ones(len(rm.V), dtype=bool)
    for b in rm.bnd_verts:
        int_mask[b] = False
    if np.any(int_mask):
        pts = rm.V[int_mask]
        vals = curv[int_mask]
    else:
        pts = rm.V
        vals = curv
    thr = float(np.quantile(vals, high_curv_quantile)) if len(vals) else 0.0
    thr = max(thr, 1e-3)
    tree = cKDTree(pts) if len(pts) else None

    return A2Context(
        diag=float(rm.diag),
        rings_world=rinfo["rings_world"],
        rings_accepted=bool(rinfo["accepted"]),
        rings_decline_reasons=list(rinfo["decline_reasons"]),
        feature_segments=finfo["segments"],
        feature_source=str(finfo["source"]),
        feature_total_length=float(finfo["total_length"]),
        ref_curv_pts=pts,
        ref_curv_vals=vals,
        ref_curv_thr=thr,
        ref_curv_tree=tree,
    )


# ---------------------------------------------------------------------------
# The three A2 rule-card pure functions: mesh -> float
# ---------------------------------------------------------------------------

def rule_ring_landmark_loops(
    mesh: PolyMeshData,
    *,
    ctx: A2Context | None = None,
    rings_world: dict[str, list[np.ndarray]] | list[np.ndarray] | None = None,
    fymesher_bin: str | Path | None = None,
    tol_norm: float = 0.035,
    force_accept: bool = False,
) -> float:
    """A2.1: Fraction of detected ring landmarks covered by a closed quad edge loop within tolerance.

    Pure function `mesh -> float` in [0, 1] (higher is better). Returns `float('nan')` when zero
    ring landmarks are detected on the surface.
    """
    diag = float(ctx.diag) if ctx is not None else float(mesh.diag)
    if rings_world is not None:
        if isinstance(rings_world, dict):
            ring_groups = [v for v in rings_world.values() if v]
        else:
            ring_groups = [[np.asarray(r, dtype=np.float64)] for r in rings_world if len(r) >= 3]
    elif ctx is not None:
        ring_groups = [v for v in ctx.rings_world.values() if v]
    else:
        det = detect_ring_landmarks(mesh, fymesher_bin=fymesher_bin, force_accept=force_accept)
        ring_groups = [v for v in det["rings_world"].values() if v]

    if not ring_groups:
        return float("nan")

    pure_loops = trace_pure_closed_quad_loops(mesh)
    if not pure_loops:
        return 0.0
    pure_loop_pts = [mesh.V[lv] for lv in pure_loops]
    # Precompute loop bounding spheres & lazy-build cKDTrees only for loops that pass one-sided check
    loop_centers = np.array([lp.mean(axis=0) for lp in pure_loop_pts], dtype=np.float64)
    loop_rads = np.array(
        [float(np.max(np.linalg.norm(lp - c[None, :], axis=1))) for lp, c in zip(pure_loop_pts, loop_centers)],
        dtype=np.float64,
    )
    loop_lookup_cache: dict[int, tuple[np.ndarray, np.ndarray, cKDTree] | None] = {}

    covered = 0
    inv_diag = 1.0 / max(diag, 1e-12)
    for group in ring_groups:
        # Check the innermost detected concentric ring(s) around this landmark (r0 and r1 if present)
        targets = group[:2]
        hit = False
        for ring_pts in targets:
            if len(ring_pts) < 3:
                continue
            r_center = ring_pts.mean(axis=0)
            r_rad = float(np.max(np.linalg.norm(ring_pts - r_center[None, :], axis=1)))
            ring_lookup = _build_polyline_lookup(ring_pts)
            # Vectorized bounding-sphere prefilter
            cdists = np.linalg.norm(loop_centers - r_center[None, :], axis=1) * inv_diag
            rad_sum = (r_rad + loop_rads) * inv_diag + 3.0 * tol_norm
            rad_diff = np.abs(loop_rads - r_rad) * inv_diag
            rad_lim = np.maximum(2.5 * tol_norm, 0.75 * np.maximum(r_rad, loop_rads) * inv_diag)
            cand_indices = np.where((cdists <= rad_sum) & (rad_diff <= rad_lim))[0]
            for li in cand_indices:
                lpts = pure_loop_pts[int(li)]
                # Exact lower-bound shortcut: sym_mean <= tol_norm requires mean(d1) <= 2 * tol_norm
                d1 = _polyline_closest_dists_cached(ring_lookup, lpts)
                m1 = float(np.mean(d1)) * inv_diag
                if m1 > 2.0 * tol_norm:
                    continue
                idx_i = int(li)
                if idx_i not in loop_lookup_cache:
                    loop_lookup_cache[idx_i] = _build_polyline_lookup(lpts)
                d2 = _polyline_closest_dists_cached(loop_lookup_cache[idx_i], ring_pts)
                sym_mean = 0.5 * (m1 + float(np.mean(d2)) * inv_diag)
                if sym_mean <= tol_norm:
                    hit = True
                    break
            if hit:
                break
        if hit:
            covered += 1
    return float(covered / len(ring_groups))


def rule_feature_curve_flow(
    mesh: PolyMeshData,
    *,
    ctx: A2Context | None = None,
    feature_segments: np.ndarray | None = None,
    fymesher_bin: str | Path | None = None,
    angle_deg: float = 35.0,
    cos_align: float = 0.90,
    tol_edge_mult: float = 0.35,
    tol_diag_min: float = 0.004,
) -> float:
    """A2.2: Fraction of detected feature-curve length lying on mesh edges vs crossed by faces.

    Pure function `mesh -> float` in [0, 1] (higher is better). Returns `float('nan')` when zero
    feature curves exist on the surface.
    """
    diag = float(ctx.diag) if ctx is not None else float(mesh.diag)
    if feature_segments is not None:
        segs = np.asarray(feature_segments, dtype=np.float64)
        if segs.size == 0:
            segs = np.zeros((0, 2, 3), dtype=np.float64)
    elif ctx is not None:
        segs = ctx.feature_segments
    else:
        segs = detect_feature_curves(mesh, fymesher_bin=fymesher_bin, angle_deg=angle_deg)["segments"]

    if len(segs) == 0:
        return float("nan")
    if len(mesh.edge_faces) == 0:
        return 0.0

    # Spatial tolerance: tight enough that a face crossing a crease fails, forgiving enough for remeshing
    tol = max(tol_diag_min * diag, min(tol_edge_mult * float(mesh.median_edge_len), 0.025 * diag))
    sample_step = max(0.003 * diag, min(0.25 * float(mesh.median_edge_len), 0.5 * tol))

    # Build dense lookup over candidate mesh edges
    edge_keys = list(mesh.edge_faces.keys())
    e_arr = np.asarray(edge_keys, dtype=np.int64)
    ea = mesh.V[e_arr[:, 0]]
    eb = mesh.V[e_arr[:, 1]]
    ev = eb - ea
    elen = np.linalg.norm(ev, axis=1)
    valid_e = elen > 1e-12
    if not np.any(valid_e):
        return 0.0
    ea = ea[valid_e]
    ev = ev[valid_e]
    elen = elen[valid_e]
    edir = ev / elen[:, None]

    # Vectorized candidate edge subdivision (5 uniform points per edge + extra splits only for very long edges)
    n_e = len(ea)
    ts5 = np.linspace(0.0, 1.0, 5, dtype=np.float64)
    base_pts = (ea[:, None, :] + ts5[None, :, None] * ev[:, None, :]).reshape(-1, 3)
    base_ids = np.repeat(np.arange(n_e, dtype=np.int64), 5)
    long_idx = np.where(elen > 4.0 * max(tol, 1e-9))[0]
    if len(long_idx) > 0:
        extra_pts = [base_pts]
        extra_ids = [base_ids]
        for ei in long_idx:
            ns = min(24, int(math.ceil(float(elen[ei]) / max(tol, 1e-9))) + 1)
            ts = np.linspace(0.0, 1.0, ns, dtype=np.float64)[1:-1]
            if len(ts):
                extra_pts.append(ea[ei][None, :] + ts[:, None] * ev[ei][None, :])
                extra_ids.append(np.full(len(ts), int(ei), dtype=np.int64))
        sub_pts = np.vstack(extra_pts)
        sub_ids = np.concatenate(extra_ids)
    else:
        sub_pts = base_pts
        sub_ids = base_ids
    etree = cKDTree(sub_pts)

    # Sample feature curve segments uniformly with arc-length weights (vectorized for typical short segments)
    sv = segs[:, 1] - segs[:, 0]
    slen = np.linalg.norm(sv, axis=1)
    valid_s = slen > 1e-12
    if not np.any(valid_s):
        return float("nan")
    segs_v = segs[valid_s]
    sv_v = sv[valid_s]
    slen_v = slen[valid_s]
    stan_v = sv_v / slen_v[:, None]

    # Adaptive sample step so even massive 25k-segment architectural meshes evaluate in < 0.3s
    eff_step = max(sample_step, float(slen_v.sum()) / 20000.0)
    ns_per = np.clip(np.ceil(slen_v / max(eff_step, 1e-9)).astype(np.int64), 1, 32)
    # Fast vectorized path when all segments take 1-2 samples
    if int(ns_per.max()) == 1:
        q_pts = segs_v[:, 0] + 0.5 * sv_v
        q_tan = stan_v
        q_w = slen_v
    else:
        q_pts_list: list[np.ndarray] = []
        q_tan_list: list[np.ndarray] = []
        q_w_list: list[np.ndarray] = []
        # Group by ns value for vectorized expansion
        for ns in np.unique(ns_per):
            ns_i = int(ns)
            mask = ns_per == ns_i
            fracs = (np.arange(ns_i, dtype=np.float64) + 0.5) / ns_i
            pts_g = (segs_v[mask, 0][:, None, :] + fracs[None, :, None] * sv_v[mask][:, None, :]).reshape(-1, 3)
            tan_g = np.repeat(stan_v[mask], ns_i, axis=0)
            w_g = np.repeat(slen_v[mask] / ns_i, ns_i)
            q_pts_list.append(pts_g)
            q_tan_list.append(tan_g)
            q_w_list.append(w_g)
        q_pts = np.vstack(q_pts_list)
        q_tan = np.vstack(q_tan_list)
        q_w = np.concatenate(q_w_list)

    total_w = float(q_w.sum())
    if total_w <= 1e-15:
        return float("nan")

    # Query k nearby edge samples so T-junctions / perpendicular edges never mask an aligned edge
    k_q = min(12, len(sub_pts))
    _, idxs = etree.query(q_pts, k=k_q)
    if k_q == 1:
        idxs = idxs[:, None]
    cand_eids = sub_ids[idxs]  # (Q, k_q)

    # Exact distance from each query point to each candidate edge segment + tangent alignment
    pa = ea[cand_eids]          # (Q, k_q, 3)
    pv = ev[cand_eids]          # (Q, k_q, 3)
    pd = edir[cand_eids]        # (Q, k_q, 3)
    pl2 = np.maximum(np.sum(pv * pv, axis=2), 1e-24)
    frac = np.clip(np.sum((q_pts[:, None, :] - pa) * pv, axis=2) / pl2, 0.0, 1.0)
    proj = pa + frac[:, :, None] * pv
    dist = np.linalg.norm(q_pts[:, None, :] - proj, axis=2)
    align = np.abs(np.sum(pd * q_tan[:, None, :], axis=2))

    on_edge = np.any((dist <= tol) & (align >= cos_align), axis=1)
    return float(q_w[on_edge].sum() / total_w)


def rule_pole_placement_curvature(
    mesh: PolyMeshData,
    *,
    ctx: A2Context | None = None,
    high_quantile: float = 0.75,
) -> float:
    """A2.3: Fraction of interior topological poles placed in high-curvature regions.

    Pure function `mesh -> float` in [0, 1] (lower is better; 0.0 if mesh has 0 interior poles).
    Uses combined mean + Gaussian curvature `(|H| + sqrt(|K|)) * diag`, evaluated on the reference
    input surface when `ctx` is supplied or directly on `mesh` when called standalone.
    """
    poles = _interior_pole_indices(mesh)
    if len(poles) == 0:
        return 0.0

    if ctx is not None and ctx.ref_curv_tree is not None and len(ctx.ref_curv_vals) > 0:
        _, nn = ctx.ref_curv_tree.query(mesh.V[poles], k=1)
        pole_curv = ctx.ref_curv_vals[nn]
        thr = ctx.ref_curv_thr
    else:
        curv = compute_vertex_curvature(mesh)
        int_mask = np.ones(len(mesh.V), dtype=bool)
        for b in mesh.bnd_verts:
            int_mask[b] = False
        vals = curv[int_mask] if np.any(int_mask) else curv
        thr = max(float(np.quantile(vals, high_quantile)) if len(vals) else 0.0, 1e-3)
        pole_curv = curv[poles]

    # Strict inequality with tiny epsilon avoids false positives on flat / constant-curvature surfaces
    return float(np.mean(pole_curv > thr + 1e-6))


def check_a2(
    mesh: PolyMeshData,
    *,
    ctx: A2Context | None = None,
    fymesher_bin: str | Path | None = None,
) -> dict[str, float | None]:
    """Evaluate all three A2 rule cards and return JSON-friendly values (None for NaN / N/A)."""
    r1 = rule_ring_landmark_loops(mesh, ctx=ctx, fymesher_bin=fymesher_bin)
    r2 = rule_feature_curve_flow(mesh, ctx=ctx, fymesher_bin=fymesher_bin)
    r3 = rule_pole_placement_curvature(mesh, ctx=ctx)

    def _clean(x: float) -> float | None:
        return None if (x is None or not math.isfinite(x)) else round(float(x), 6)

    return {
        "A2_ring_loop_coverage": _clean(r1),
        "A2_feature_edge_flow": _clean(r2),
        "A2_pole_high_curvature": _clean(r3),
    }
