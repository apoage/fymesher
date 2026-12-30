"""FYM-TQ3 Topology Quality Score v1.2: fixes for the findings of the GLM-R3 review (part B).

v1.0 (`score.py`, `input_analysis.py`) and v1.1 (`toposcore_v11.py`) are NOT touched: their frozen
definitions and old numbers stay reproducible. v1.2 is a new module that reuses v1.1 components
unchanged except where listed below.

v1.2 DEFINITION (stated here BEFORE anything is computed with it). Component formulas, weights,
FOLLOWS / USABLE / topo_score combination and every threshold are those of v1.1, EXCEPT:

  B1  Feature-edge vertex ids. Crease / boundary edges are always computed in (or mapped into) the id
      space of the mesh that is scored: the default detector (v1.1 smoothed dihedral) runs on the loaded
      polygon mesh itself; the optional `fymesher features --dump` path maps the dump's ids (= order of
      first use in the faces of the file that was written) back to the scored vertex ids
      (`map_dump_edges_first_use`). A vertex / face relabelling of the input cannot change C2 / C6.
  B2  Pose invariance. (a) The normalisation frame is rotation invariant: centre = area centroid of the
      input surface, diag = 2*sqrt(3) * rms distance of the surface from that centroid (exact triangle
      integral; equals the bbox diagonal for a sphere and for a thin rod, differs for boxes). Replaces
      bbox centre / bbox diagonal (which move with the pose). The canonical PCA frame (`_signed_principal_axes`)
      is right-handed (`det = +1`) with signs fixed by the two highest-|skewness| axes.
      (b) The symmetry-plane search (`detect_symmetry_plane_v12`) starts from pose-free candidates only:
      the 13 cube-group plane normals in the input's exact-moment PCA frame, in-plane 10-deg sweeps for
      near-degenerate pairs, and 4th-moment extremal + Fibonacci directions when 3-way degenerate, testing
      exact centroid offset `d = 0` alongside `d_med`/`d_mean`. On 2-way axially degenerate shapes whose
      unique axis is an exact mirror plane (`asym_med <= 0.002`), that unique axis is preferred over
      degenerate-plane discretization noise. Gates are those of v1.1.
      (c) SDF cones use an intrinsic radial-tangent frame; tube stations (`_detect_tube_stations_v12`)
      use plane-local `(u, v)` slice chaining and a deterministic tie break; loop spiral winding extent
      uses `sqrt(2) * diameter` (`loops_and_patches_v12.py`).
      (d) Consensus landmark detection (`_detect_consensus_landmarks_v12`) runs in the canonical right-handed
      PCA pose and pairs across `detect_symmetry_plane_v12`'s mirror plane.
  B3  Curvature fit. The quadric fit (k = 36) is solved in neighbourhood-scaled coordinates
      (u, v, h divided by the neighbourhood radius) with ridge 1e-7 on the scaled normal equations, so the
      regulariser no longer shrinks curvature of small / thin features. Otherwise as v1.0.
  B5  Input validation. Non-finite vertices, faces with < 3 vertices or out-of-range indices, and meshes
      with no faces raise `TopoScoreInputError` (a ValueError) naming the problem, for both in-memory
      `PolyMeshData` and file paths (`load_poly_mesh_v12` validates raw arrays before welding / construction,
      with zero RuntimeWarnings).
  B6  USABLE cannot be gamed. C6 poles: irregular rim vertices (valence != 3, not a geometric rim corner of
      > 45 deg) count like interior irregular vertices (reference valence 3), densities are normalised by
      interior + rim vertices (identical to v1.1 on closed meshes, up to the orientation of the silhouette ray
      set, B2), placement-hazard normals are oriented toward the exact closest input triangle. C9 element
      quality is multiplied by `s_orient * s_plan * s_no_dup`: `s_orient` = 1 - area share of faces whose
      normal opposes the exact closest input triangle normal (`igl.point_mesh_squared_distance`); `s_plan` =
      area-weighted mean quad planarity `max(0, min(d02, d13))` across both diagonals (1.0 for triangles);
      `s_no_dup` = 1 - area share of coincident same-side duplicate faces (`d < 0.01*min(h_i,h_j)`,
      `n_i.n_j > 0.95`, `0.8 <= A_i/A_j <= 1.25`). A closed manifold input is oriented outward (negative
      signed volume -> winding reversed) before analysis.

Candidate and input must be scored with the same version.
"""
from __future__ import annotations

import dataclasses
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
import trimesh

from . import input_analysis as _ia
from .input_analysis import (
    _compute_lfs,
    _cone_directions,
    _fibonacci_sphere,
    _sample_surface_deterministic,
    _build_feature_representation,
)
from .loops_and_patches import compute_motorcycle_base_complex  # noqa: F401
from .loops_and_patches_v12 import decompose_quad_edge_loops
from .mesh_io import PolyMeshData, compute_euler_pole_budget, load_poly_mesh, make_poly_mesh, save_poly_obj
from . import toposcore_v11 as v11
from .toposcore_v11 import InputAnalysisV11

SCORE_VERSION_V12 = "1.2.0"


class TopoScoreInputError(ValueError):
    """Input the score cannot be defined on (non-finite vertices, bad indices, no faces)."""


def _estimate_principal_curvatures_v12(pts, nrms, k_nbrs: int = 36, frame_axes=None):
    """B3: v1.0 quadric fit, solved in neighbourhood-scaled coordinates (u, v, h divided by the
    neighbourhood radius s), so the fixed ridge 1e-7 is relative to the normal equations and no longer
    shrinks the curvature of small features (v1.0: ridge on raw u^4 terms, 13 % of true kappa at R = 0.03).
    Returned values are in 1/length units of the input (theta_scaled / s)."""
    n = len(pts)
    if n == 0:
        z = np.zeros(0)
        return z, z, np.zeros((0, 3)), np.zeros((0, 3)), z, None
    tree = cKDTree(pts)
    if n < 6:
        z = np.zeros(n)
        e1 = np.tile(np.array([1.0, 0.0, 0.0]), (n, 1))
        e2 = np.tile(np.array([0.0, 1.0, 0.0]), (n, 1))
        return z, z, e1, e2, z, tree
    k = min(k_nbrs, n)
    dists, idx = tree.query(pts, k=k, workers=1)
    if frame_axes is None:  # world helper (only for isolated estimator tests); analysis passes the signed PCA frame
        helper = np.where(np.abs(nrms[:, 0:1]) < 0.85, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    else:  # B2: tangent frame from the input's own signed PCA axes -> bit-level pose independence
        helper = np.where(np.abs(nrms @ frame_axes[0])[:, None] < 0.85, frame_axes[0][None, :], frame_axes[1][None, :])
    e1 = np.cross(helper, nrms)
    e1 /= np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-12)
    e2 = np.cross(nrms, e1)
    dp = pts[idx] - pts[:, None, :]
    s = np.maximum(dists[:, -1], 1e-9)[:, None]  # neighbourhood radius
    u = np.einsum("nkd,nd->nk", dp, e1) / s
    v = np.einsum("nkd,nd->nk", dp, e2) / s
    h = np.einsum("nkd,nd->nk", dp, nrms) / s
    sigma = np.maximum(0.5 * dists[:, -1], 1e-4)[:, None]
    ndot = np.clip(np.einsum("nkd,nd->nk", nrms[idx], nrms), 0.0, 1.0)
    w = np.exp(-0.5 * (dists / sigma) ** 2) * (ndot ** 4)
    ones = np.ones_like(u)
    Phi = np.stack([ones, u, v, 0.5 * u * u, u * v, 0.5 * v * v], axis=-1)
    Phi_w = Phi * w[:, :, None]
    A = np.einsum("nki,nkj->nij", Phi_w, Phi)
    A[:, np.arange(6), np.arange(6)] += 1e-7
    rhs = np.einsum("nki,nk->ni", Phi_w, h)
    theta = np.linalg.solve(A, rhs[:, :, None])[:, :, 0]
    sc = s[:, 0]
    s11 = -theta[:, 3] / sc
    s12 = -theta[:, 4] / sc
    s22 = -theta[:, 5] / sc
    tr = s11 + s22
    diff = s11 - s22
    disc = np.sqrt(diff * diff + 4.0 * s12 * s12)
    lam_a = 0.5 * (tr + disc)
    lam_b = 0.5 * (tr - disc)
    ang_a = 0.5 * np.arctan2(2.0 * s12, diff)
    swap = np.abs(lam_b) > np.abs(lam_a)
    k1 = np.where(swap, lam_b, lam_a)
    k2 = np.where(swap, lam_a, lam_b)
    ang1 = np.where(swap, ang_a + 0.5 * math.pi, ang_a)
    k1 = np.clip(k1, -150.0, 150.0)
    k2 = np.clip(k2, -150.0, 150.0)
    c1 = np.cos(ang1)[:, None]
    s1 = np.sin(ang1)[:, None]
    d1 = c1 * e1 + s1 * e2
    d2 = -s1 * e1 + c1 * e2
    dk = np.abs(k1 - k2)
    aniso = (dk / (np.abs(k1) + np.abs(k2) + 0.5)) * (dk / (dk + 1.5))
    return k1, k2, d1, d2, aniso, tree


def map_dump_edges_first_use(
    dump_edges: list[tuple[int, int]] | list[list[int]],
    faces: list[list[int]],
    n_vertices: int,
) -> list[tuple[int, int]]:
    """B1: translate `fymesher features --dump` ids into the vertex ids of the polygon mesh that was written.

    The dump uses the loader's internal ids = order of FIRST USE of a vertex while walking the faces of the
    written file; they equal file / PolyMeshData ids only when the vertices are listed in that order."""
    order: list[int] = []
    seen: set[int] = set()
    for f in faces:
        for vi in f:
            vi = int(vi)
            if vi not in seen:
                seen.add(vi)
                order.append(vi)
    out: set[tuple[int, int]] = set()
    for e in dump_edges:
        a, b = int(e[0]), int(e[1])
        if 0 <= a < len(order) and 0 <= b < len(order) and a != b:
            ia, ib = order[a], order[b]
            if 0 <= ia < n_vertices and 0 <= ib < n_vertices:
                out.add((ia, ib) if ia < ib else (ib, ia))
    return sorted(out)


def extract_feature_edges_fymesher_v12(
    in_pm: PolyMeshData,
    fymesher_bin: str | Path,
    angle_deg: float = 35.0,
) -> list[tuple[int, int]] | None:
    """B1: `fymesher features --mode voting --weld -1 --dump` on `in_pm`, ids mapped back to `in_pm` ids."""
    with tempfile.TemporaryDirectory(prefix="toposcore_v12_feat_") as td:
        in_obj = Path(td) / "in.obj"
        dump_json = Path(td) / "edges.json"
        save_poly_obj(in_obj, in_pm.V, in_pm.faces)
        cmd = [str(fymesher_bin), "features", str(in_obj), "--mode", "voting", "--angle", str(angle_deg),
               "--weld", "-1", "--dump", str(dump_json)]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            return None
        if r.returncode != 0 or not dump_json.exists():
            return None
        data = json.loads(dump_json.read_text(encoding="utf-8"))
        return map_dump_edges_first_use(data.get("edges", []), in_pm.faces, len(in_pm.V))


def _tri_arrays_v12(pm: PolyMeshData) -> tuple[np.ndarray, np.ndarray]:
    """B2: fan triangulation as `PolyMeshData.to_tri_arrays`, but the quad diagonal tie-break is tolerant
    (the 0-2 diagonal is kept unless the 1-3 one is shorter by more than 1e-9 relative), so on regular
    grids float noise of a rotated pose cannot flip diagonals (v1.0: `d02 <= d13` on raw floats)."""
    V = pm.V
    tris: list[list[int]] = []
    for f in pm.faces:
        if len(f) == 3:
            tris.append([f[0], f[1], f[2]])
        elif len(f) == 4:
            d02 = float(np.sum((V[f[0]] - V[f[2]]) ** 2))
            d13 = float(np.sum((V[f[1]] - V[f[3]]) ** 2))
            if d13 >= d02 * (1.0 - 1e-9):
                tris.append([f[0], f[1], f[2]])
                tris.append([f[0], f[2], f[3]])
            else:
                tris.append([f[0], f[1], f[3]])
                tris.append([f[1], f[2], f[3]])
        else:
            for i in range(1, len(f) - 1):
                tris.append([f[0], f[i], f[i + 1]])
    T = np.asarray(tris, dtype=np.int64) if tris else np.zeros((0, 3), dtype=np.int64)
    return V, T


def _reframe_v12(pm: PolyMeshData) -> PolyMeshData:
    """B2: rotation-invariant normalisation frame. centre = area centroid of the surface, diag = 2*sqrt(3) *
    rms distance of the surface from that centroid (exact per-triangle integrals)."""
    V, T = _tri_arrays_v12(pm)
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    tot = float(area.sum())
    if tot <= 1e-18:
        return pm
    cen = (area[:, None] * (a + b + c) / 3.0).sum(axis=0) / tot
    a, b, c = a - cen, b - cen, c - cen
    # mean of |x|^2 over a triangle = (|a|^2 + |b|^2 + |c|^2 + a.b + b.c + c.a) / 6
    m2 = (
        (a * a).sum(1) + (b * b).sum(1) + (c * c).sum(1) + (a * b).sum(1) + (b * c).sum(1) + (c * a).sum(1)
    ) / 6.0
    rms = math.sqrt(max(float((area * m2).sum()) / tot, 0.0))
    diag = max(2.0 * math.sqrt(3.0) * rms, 1e-12)
    return dataclasses.replace(pm, center=cen, diag=diag)


def _validate_raw_arrays_v12(V: np.ndarray, faces: list[list[int]] | np.ndarray, what: str = "mesh") -> None:
    """B5: validate raw (V, faces) BEFORE welding or PolyMeshData construction (zero RuntimeWarnings)."""
    V_arr = np.asarray(V, dtype=np.float64)
    if V_arr.ndim != 2 or V_arr.shape[1] not in (2, 3):
        raise TopoScoreInputError(f"{what}: invalid vertex array shape {V_arr.shape}")
    if len(faces) == 0 or len(V_arr) == 0:
        raise TopoScoreInputError(f"{what}: no faces / vertices")
    bad = ~np.isfinite(V_arr).all(axis=1)
    if bad.any():
        raise TopoScoreInputError(
            f"{what}: {int(bad.sum())} non-finite vertex coordinate(s) (NaN / inf), first at vertex {int(np.argmax(bad))}"
        )
    n = len(V_arr)
    for fi, f in enumerate(faces):
        if len(f) < 3:
            raise TopoScoreInputError(f"{what}: face {fi} has {len(f)} vertices (< 3)")
        for vi in f:
            if not (0 <= int(vi) < n):
                raise TopoScoreInputError(f"{what}: face {fi} vertex index {int(vi)} out of range [0, {n})")


def _parse_obj_poly_raw_v12(path: Path) -> tuple[np.ndarray, list[list[int]]]:
    """Read OBJ preserving polygon faces AND keeping <3-vertex or out-of-range faces for B5 validation."""
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("v "):
                parts = s.split()
                if len(parts) >= 4:
                    verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif s.startswith("f "):
                parts = s.split()[1:]
                idx: list[int] = []
                n_cur = len(verts)
                for p in parts:
                    tok = p.split("/")[0]
                    if not tok:
                        continue
                    vi = int(tok)
                    idx.append(vi - 1 if vi > 0 else n_cur + vi)
                faces.append(idx)
    V = np.asarray(verts, dtype=np.float64) if verts else np.zeros((0, 3), dtype=np.float64)
    return V, faces


def load_poly_mesh_v12(path: str | Path, *, weld: bool = True, what: str = "mesh") -> PolyMeshData:
    """B5: load OBJ/GLB/GLTF/PLY/STL validating raw coordinates and face indices BEFORE welding."""
    p = Path(path)
    if p.suffix.lower() == ".obj":
        V, faces = _parse_obj_poly_raw_v12(p)
        _validate_raw_arrays_v12(V, faces, what)
        pm = make_poly_mesh(V, faces, weld=weld)
        validate_poly_mesh_v12(pm, what)
        return pm
    m = trimesh.load(str(p), force="mesh", process=False)
    V = np.asarray(m.vertices, dtype=np.float64)
    F = np.asarray(m.faces, dtype=np.int64)
    _validate_raw_arrays_v12(V, F, what)
    pm = make_poly_mesh(V, F, weld=weld)
    validate_poly_mesh_v12(pm, what)
    return pm


def validate_poly_mesh_v12(pm: PolyMeshData, what: str = "mesh") -> None:
    """B5: raise TopoScoreInputError for input the score cannot be defined on."""
    _validate_raw_arrays_v12(pm.V, pm.faces, what)


def _compute_sdf_on_samples_v12(
    V_norm: np.ndarray,
    T: np.ndarray,
    FN: np.ndarray,
    pts: np.ndarray,
    nrms: np.ndarray,
    frame_axes: np.ndarray,
    n_rays: int = 8,
) -> np.ndarray:
    """v1.0 inward cone SDF with a pose-free tangent frame (intrinsic radial tangent, fallback to signed PCA, B2)."""
    n = len(pts)
    if n == 0 or len(T) == 0:
        return np.full(n, np.nan, dtype=np.float64)
    tm = trimesh.Trimesh(vertices=V_norm, faces=T, process=False)
    cone = _cone_directions(n_rays=n_rays, half_angle_deg=55.0)
    z_ax = -nrms
    # Intrinsic pose-free radial tangent (pts are already centred at the area centroid)
    t_rad = pts - np.einsum("ij,ij->i", pts, z_ax)[:, None] * z_ax
    t_norm = np.linalg.norm(t_rad, axis=1, keepdims=True)
    helper = np.where(
        np.abs(z_ax @ frame_axes[0])[:, None] < 0.85,
        frame_axes[0][None, :],
        frame_axes[1][None, :],
    )
    fallback_x = np.cross(helper, z_ax)
    fallback_x /= np.maximum(np.linalg.norm(fallback_x, axis=1, keepdims=True), 1e-12)
    x_ax = np.where(t_norm > 1e-4, t_rad / np.maximum(t_norm, 1e-12), fallback_x)
    y_ax = np.cross(z_ax, x_ax)

    origins = np.repeat(pts + 8e-4 * z_ax, n_rays, axis=0)
    dirs = (
        cone[None, :, 0:1] * x_ax[:, None, :]
        + cone[None, :, 1:2] * y_ax[:, None, :]
        + cone[None, :, 2:3] * z_ax[:, None, :]
    ).reshape(-1, 3)

    locs, idx_ray, idx_tri = tm.ray.intersects_location(
        ray_origins=origins,
        ray_directions=dirs,
        multiple_hits=False,
    )
    dists = np.full(n * n_rays, np.nan, dtype=np.float64)
    if len(idx_ray) > 0:
        hd = np.linalg.norm(locs - origins[idx_ray], axis=1)
        dot_n = np.einsum("ij,ij->i", dirs[idx_ray], FN[idx_tri])
        ok = (hd > 1e-3) & (hd < 1.5) & (dot_n > -0.15)
        dists[idx_ray[ok]] = hd[ok]
    d2d = dists.reshape(n, n_rays)
    valid = np.sum(np.isfinite(d2d), axis=1) > 0
    sdf = np.full(n, np.nan, dtype=np.float64)
    if np.any(valid):
        sdf[valid] = np.nanmedian(d2d[valid], axis=1)
    return sdf


def _signed_principal_axes(V: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Exact principal axes as a right-handed SO(3) frame (det=+1) with pose-free sign.

    The signs of the two axes with largest |normalised skewness| are fixed to >= 0, and the third axis
    (e.g. a bilateral mirror normal whose skewness is 0) is fixed by right-handedness det = +1."""
    if len(T) == 0:
        return np.eye(3, dtype=np.float64)
    ax, ev = _exact_principal_axes(V, T)
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    tot = max(float(area.sum()), 1e-18)
    cen = (a + b + c) / 3.0
    mu = (area[:, None] * cen).sum(axis=0) / tot
    rel = cen - mu
    sk = [
        float((area * ((rel @ ax[i]) ** 3)).sum()) / tot / (max(float(ev[i]), 1e-18) ** 1.5)
        for i in range(3)
    ]
    out = ax.copy()
    order = sorted(range(3), key=lambda i: abs(sk[i]), reverse=True)
    for i in order[:2]:
        if sk[i] < 0.0:
            out[i] = -out[i]
    if float(np.linalg.det(out)) < 0.0:
        out[order[2]] = -out[order[2]]
    return out


def _octahedral_starts_4th_moment(V_norm: np.ndarray, ax: np.ndarray) -> list[np.ndarray]:
    """Pose-free 4th-moment extremal directions for 3-way degenerate shapes (e.g. cube, quadsphere)."""
    if len(V_norm) < 8:
        return []
    starts = _fibonacci_sphere(20) @ ax
    out: list[np.ndarray] = []
    for sign in (-1.0, 1.0):  # -1 = minimise E[(u.v)^4] (quadsphere axes), +1 = maximise (cube axes)
        U = starts.copy()
        for step_k in range(30):
            alpha = 0.25 * (0.85 ** step_k)
            proj = V_norm @ U.T  # (N, M)
            g = (V_norm.T @ (proj ** 3)).T / float(len(V_norm))  # (M, 3)
            g_tan = g - np.einsum("mi,mi->m", g, U)[:, None] * U
            gn = np.linalg.norm(g_tan, axis=1, keepdims=True)
            U = U + sign * alpha * np.where(gn > 1e-15, g_tan / np.maximum(gn, 1e-15), 0.0)
            U /= np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
        vals = np.mean((V_norm @ U.T) ** 4, axis=0)
        order = np.argsort(vals) if sign < 0.0 else np.argsort(-vals)
        picked: list[np.ndarray] = []
        for idx in order:
            u = U[idx]
            if all(abs(float(np.dot(u, ex))) < 0.98 for ex in picked):
                picked.append(u)
                out.append(u)
                if len(picked) >= 4:
                    break
        if len(picked) >= 2:
            for a in range(len(picked)):
                for b in range(a + 1, len(picked)):
                    cr = np.cross(picked[a], picked[b])
                    cl = float(np.linalg.norm(cr))
                    if cl > 0.2:
                        out.append(cr / cl)
    return out


def _exact_principal_axes(V: np.ndarray, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvectors (rows, descending) and eigenvalues of the area-weighted surface covariance (exact)."""
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    tot = max(float(area.sum()), 1e-18)
    cen = (area[:, None] * (a + b + c) / 3.0).sum(axis=0) / tot
    a, b, c = a - cen, b - cen, c - cen
    sm = a + b + c
    M = (
        np.einsum("t,ti,tj->ij", area, a, a)
        + np.einsum("t,ti,tj->ij", area, b, b)
        + np.einsum("t,ti,tj->ij", area, c, c)
        + np.einsum("t,ti,tj->ij", area, sm, sm)
    ) / (12.0 * tot)
    w, U = np.linalg.eigh(0.5 * (M + M.T))
    order = np.argsort(-w)
    return U[:, order].T, np.maximum(w[order], 0.0)


def detect_symmetry_plane_v12(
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
    """v1.1 symmetry gates with pose-free (PCA-frame) start planes (B2) and the sign canonicalisation of v1.1."""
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

    # B2: pose-free start set. The principal axes come from the EXACT area-weighted second moments of the
    # triangles (not from the random samples: with two near-equal eigenvalues the sample noise rotates the
    # eigenvectors by ~5 deg and the reflection-ICP then stalls in a wrong minimum). Starts = the 13 plane
    # normals of the cube group in that frame (3 axes, 6 face diagonals, 4 body diagonals) plus, for every pair
    # of axes with eigenvalue ratio < 1.3, normals swept every 10 deg inside their plane, plus 4th-moment extremal
    # directions + Fibonacci hemisphere in the PCA frame when 3-way degenerate (ev[0]/ev[2] < 1.05). No world axes.
    ax, ev = _exact_principal_axes(V_norm, T)
    cand_dirs: list[np.ndarray] = [ax[0], ax[1], ax[2]]
    for i, j in ((0, 1), (0, 2), (1, 2)):
        cand_dirs.append(ax[i] + ax[j])
        cand_dirs.append(ax[i] - ax[j])
        if ev[i] / max(ev[j], 1e-18) < 1.3:
            for t in np.arange(10.0, 180.0, 10.0):
                tr = math.radians(t)
                cand_dirs.append(math.cos(tr) * ax[i] + math.sin(tr) * ax[j])
    for sy in (1.0, -1.0):
        for sz in (1.0, -1.0):
            cand_dirs.append(ax[0] + sy * ax[1] + sz * ax[2])
    if ev[0] / max(ev[2], 1e-18) < 1.05:
        cand_dirs.extend(_octahedral_starts_4th_moment(V_norm, ax))
        cand_dirs.extend(list(_fibonacci_sphere(36) @ ax))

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
        s_zero, _, _ = _eval_trimmed(P_c, n0, 0.0)
        best_tri = min((s_zero, n0, 0.0), (s_med, n0, d_med), (s_mean, n0, d_mean), key=lambda x: x[0])
        scored.append(best_tri)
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

    # B2: on 2-way axially degenerate shapes (surfaces of revolution: torus, cylinder), prefer the unique
    # non-degenerate PCA axis when it is itself an exact mirror plane (asym_med <= 0.002) over a degenerate-plane
    # candidate that only beats it by quad-diagonal discretization noise.
    uniq_axis_idx: int | None = None
    if ev[0] / max(ev[1], 1e-18) < 1.02 and ev[1] / max(ev[2], 1e-18) > 1.05:
        uniq_axis_idx = 2
    elif ev[1] / max(ev[2], 1e-18) < 1.02 and ev[0] / max(ev[1], 1e-18) > 1.05:
        uniq_axis_idx = 0
    if uniq_axis_idx is not None:
        u_ax = ax[uniq_axis_idx]
        if _sigma_along(u_ax) / sigma_1 >= thin_axis_ratio_min:
            _, u_dists, _ = _eval_trimmed(P_r, u_ax, 0.0)
            if float(np.median(u_dists)) <= 0.002 and float(np.percentile(u_dists, 80.0)) <= 0.005:
                best_n = u_ax.copy()
                best_d = 0.0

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


def _plane_basis_v12(
    axis: np.ndarray,
    origin: np.ndarray,
    frame_axes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Pose-free orthonormal tangent basis (e1, e2) in the plane orthogonal to `axis`."""
    t_o = origin - float(np.dot(origin, axis)) * axis
    tn = float(np.linalg.norm(t_o))
    if tn > 1e-4:
        e1 = t_o / tn
    else:
        helper = frame_axes[0] if abs(float(np.dot(axis, frame_axes[0]))) < 0.85 else frame_axes[1]
        e1 = np.cross(helper, axis)
        e1 /= max(float(np.linalg.norm(e1)), 1e-12)
    e2 = np.cross(axis, e1)
    return e1, e2


def _slice_local_plane_loops_v12(
    V_norm: np.ndarray,
    T: np.ndarray,
    tri_idx: np.ndarray,
    origin: np.ndarray,
    normal: np.ndarray,
    frame_axes: np.ndarray,
) -> list[np.ndarray]:
    """Intersect local triangles with plane (origin, normal) using pose-free plane-local (u, v) chaining."""
    if len(tri_idx) == 0:
        return []
    sub_T = T[tri_idx]
    verts_t = V_norm[sub_T]
    sd = np.einsum("mvd,d->mv", verts_t - origin[None, None, :], normal)
    has_pos = np.any(sd > 0.0, axis=1)
    has_neg = np.any(sd < 0.0, axis=1)
    hit = np.where(has_pos & has_neg)[0]
    if len(hit) < 3:
        return []

    segs: list[tuple[np.ndarray, np.ndarray]] = []
    for hi in hit:
        p = verts_t[hi]
        d = sd[hi]
        cross_pts: list[np.ndarray] = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            da, db = float(d[a]), float(d[b])
            if (da > 0.0 and db <= 0.0) or (db > 0.0 and da <= 0.0):
                t = da / (da - db)
                cross_pts.append(p[a] + t * (p[b] - p[a]))
        if len(cross_pts) == 2:
            if float(np.linalg.norm(cross_pts[1] - cross_pts[0])) > 1e-10:
                segs.append((cross_pts[0], cross_pts[1]))
    if len(segs) < 3:
        return []

    e1, e2 = _plane_basis_v12(normal, origin, frame_axes)
    scale = 1e-6
    pt_id: dict[tuple[int, int], int] = {}
    pt_coords: list[np.ndarray] = []
    adj: dict[int, list[int]] = {}

    def _gid(pt: np.ndarray) -> int:
        rel = pt - origin
        k = (int(round(float(np.dot(rel, e1)) / scale)), int(round(float(np.dot(rel, e2)) / scale)))
        if k not in pt_id:
            pt_id[k] = len(pt_coords)
            pt_coords.append(pt)
        return pt_id[k]

    for pa, pb in segs:
        ia, ib = _gid(pa), _gid(pb)
        if ia == ib:
            continue
        adj.setdefault(ia, []).append(ib)
        adj.setdefault(ib, []).append(ia)

    visited_e: set[tuple[int, int]] = set()
    closed_loops: list[np.ndarray] = []
    for u in sorted(adj.keys()):
        if len(adj[u]) != 2:
            continue
        for v in adj[u]:
            ek = (u, v) if u < v else (v, u)
            if ek in visited_e:
                continue
            cyc = [u, v]
            visited_e.add(ek)
            prev_node, cur_node = u, v
            is_closed = False
            while True:
                nbrs = adj.get(cur_node, [])
                if len(nbrs) != 2:
                    break
                nxt = nbrs[0] if nbrs[1] == prev_node else nbrs[1]
                ek_n = (cur_node, nxt) if cur_node < nxt else (nxt, cur_node)
                if nxt == u:
                    visited_e.add(ek_n)
                    is_closed = True
                    break
                if ek_n in visited_e:
                    break
                visited_e.add(ek_n)
                cyc.append(nxt)
                prev_node, cur_node = cur_node, nxt
            if is_closed and len(cyc) >= 4:
                closed_loops.append(np.asarray([pt_coords[i] for i in cyc], dtype=np.float64))
    return closed_loops


def _loop_winding_and_radius_v12(
    loop_pts: np.ndarray,
    center: np.ndarray,
    axis: np.ndarray,
    frame_axes: np.ndarray,
) -> tuple[float, float, float, np.ndarray]:
    """Pose-free winding around center in the plane orthogonal to `axis`."""
    e1, e2 = _plane_basis_v12(axis, center, frame_axes)
    rel = loop_pts - center[None, :]
    u = rel @ e1
    v = rel @ e2
    rads = np.sqrt(u * u + v * v)
    ang = np.arctan2(v, u)
    dang = np.diff(np.append(ang, ang[0]))
    dang = (dang + math.pi) % (2.0 * math.pi) - math.pi
    winding = abs(float(np.sum(dang))) / (2.0 * math.pi)
    return winding, float(np.mean(rads)), float(np.max(rads)), loop_pts.mean(axis=0)


def _detect_tube_stations_v12(
    V_norm: np.ndarray,
    T: np.ndarray,
    pts: np.ndarray,
    nrms: np.ndarray,
    k1: np.ndarray,
    k2: np.ndarray,
    d2: np.ndarray,
    sdf: np.ndarray,
    frame_axes: np.ndarray,
    max_stations: int = 24,
) -> list[dict[str, Any]]:
    """B2: pose-free tube station detection (plane-local slice chaining + deterministic tie break)."""
    if len(pts) == 0 or len(T) == 0:
        return []
    valid_sdf = np.isfinite(sdf) & (sdf >= 0.02) & (sdf <= 0.45)
    cyl_ratio = np.abs(k2) / np.maximum(np.abs(k1), 1e-6)
    rk_prod = 0.5 * np.where(valid_sdf, sdf, 0.0) * k1
    cand_mask = valid_sdf & (k1 >= 2.0) & (cyl_ratio <= 0.30) & (rk_prod >= 0.45) & (rk_prod <= 2.5)
    cand_idx = np.where(cand_mask)[0]
    if len(cand_idx) < 5:
        return []

    scores = (1.0 - cyl_ratio[cand_idx]) * np.exp(-((rk_prod[cand_idx] - 1.0) / 0.8) ** 2)
    # Pose-free deterministic tie break (stable mergesort on rounded scores + deterministic sample index)
    order = cand_idx[np.argsort(-np.round(scores, 9), kind="mergesort")]

    tri_cents = V_norm[T].mean(axis=1)
    tri_tree = cKDTree(tri_cents)

    stations: list[dict[str, Any]] = []
    tried_centers: list[np.ndarray] = []

    for ci in order:
        if len(stations) >= max_stations:
            break
        r_est = 0.5 * float(sdf[ci])
        c_est = pts[ci] - r_est * nrms[ci]
        axis = d2[ci]
        alen = float(np.linalg.norm(axis))
        if alen < 1e-9:
            continue
        axis = axis / alen

        min_sp = max(1.2 * r_est, 0.045)
        if any(float(np.linalg.norm(c_est - s["center"])) < max(min_sp, 1.2 * s["radius"]) for s in stations):
            continue
        if any(float(np.linalg.norm(c_est - tc)) < 0.75 * min_sp for tc in tried_centers):
            continue
        tried_centers.append(c_est)

        search_r = min(0.65, 2.8 * r_est + 0.04)
        local_tris = np.asarray(tri_tree.query_ball_point(c_est, r=search_r), dtype=np.int64)
        if len(local_tris) < 6:
            continue

        def _best_slice(orig: np.ndarray) -> tuple[float, np.ndarray] | None:
            loops = _slice_local_plane_loops_v12(V_norm, T, local_tris, orig, axis, frame_axes)
            best_r = None
            best_c = None
            best_dist = float("inf")
            for lp in loops:
                w, mr, mxr, cent = _loop_winding_and_radius_v12(lp, orig, axis, frame_axes)
                if w < 0.85 or w > 1.15:
                    continue
                if mr < 0.015 or mr > 0.28:
                    continue
                if mxr / max(mr, 1e-9) > 2.3:
                    continue
                cd = float(np.linalg.norm(cent - orig))
                if cd <= 1.2 * r_est and cd < best_dist:
                    best_dist = cd
                    best_r = mr
                    best_c = cent
            if best_r is None or best_c is None:
                return None
            return best_r, best_c

        mid_res = _best_slice(c_est)
        if mid_res is None:
            continue
        r_mid, c_mid = mid_res
        p_res = _best_slice(c_mid + 0.55 * r_mid * axis)
        m_res = _best_slice(c_mid - 0.55 * r_mid * axis)
        if p_res is None or m_res is None:
            continue
        if not (0.45 * r_mid <= p_res[0] <= 2.2 * r_mid and 0.45 * r_mid <= m_res[0] <= 2.2 * r_mid):
            continue

        ax_ref = p_res[1] - m_res[1]
        ax_len = float(np.linalg.norm(ax_ref))
        if ax_len > 1e-6:
            ax_ref /= ax_len
            if abs(float(np.dot(ax_ref, axis))) >= 0.70:
                axis = ax_ref

        if any(float(np.linalg.norm(c_mid - s["center"])) < max(1.1 * r_mid, 0.045) for s in stations):
            continue

        stations.append({"center": c_mid, "axis": axis, "radius": round(r_mid, 5)})
    return stations


def _detect_consensus_landmarks_v12(
    in_pm: PolyMeshData,
    T_outward: np.ndarray,
    frame_axes: np.ndarray,
    sym_v12: dict[str, Any],
    fymesher_bin: str | Path | None,
    *,
    agree_tol: float = 0.030,
) -> tuple[list[dict[str, Any]], bool, list[str]]:
    """B2: v1.1 2-field consensus landmarks executed in the canonical right-handed PCA frame,
    paired across `detect_symmetry_plane_v12`'s exact mirror plane (pose-invariant)."""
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

    if len(in_pm.V) < 20 or len(T_outward) < 20:
        return [], True, ["mesh_too_small"]

    center = in_pm.center
    diag = in_pm.diag
    # Transform into pose-free right-handed canonical coordinates (det(frame_axes) == +1 -> winding preserved)
    V_canon = (in_pm.V - center[None, :]) @ frame_axes.T

    with tempfile.TemporaryDirectory(prefix="toposcore_v12_cons_") as td:
        td_p = Path(td)
        raw_obj = td_p / "raw.obj"
        save_poly_obj(raw_obj, V_canon, T_outward)
        work_obj = raw_obj

        if len(T_outward) > 20000 and fymesher_bin is not None:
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
            fields = rings_sf.compute_all_scalar_fields(md, fb, td_p, tag="v12")
            # Map v1.2's exact pose-free symmetry plane into `md`'s normalized frame!
            n_c = frame_axes @ np.asarray(sym_v12["normal"], dtype=np.float64)
            n_c = n_c / max(float(np.linalg.norm(n_c)), 1e-12)
            d_c_world = float(sym_v12["offset"]) * float(diag)
            d_md = (d_c_world - float(md.center @ n_c)) / max(float(md.diag), 1e-12)
            sym_md = {"normal": n_c.tolist(), "offset": float(d_md)}
            pf = rings_lm.extract_landmarks_per_field(md, fields, sym_md)
        except Exception as exc:
            return [], True, [f"consensus_error:{exc}"]

        H = fields["ms_mean_curv"]["field"]
        ao = fields["vis_ao"]["field"]
        sdf_f = fields["sdf"]["field"]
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
                    if ls.persistence_rel >= 0.25 and float(sdf_f[ls.vertex]) < 0.60:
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
        comb = rings_lm.pair_landmarks_across_symmetry(comb, sym_md, midline_tol=0.026, pair_tol=0.085)
        kept = [c for c in comb if c.symmetry_role in ("paired", "midline")]
        n_paired = sum(1 for c in kept if c.symmetry_role == "paired")
        if n_paired < 2:
            return [], True, [f"insufficient_paired_consensus(n_paired={n_paired})"]

        out_lms: list[dict[str, Any]] = []
        for idx, lm in enumerate(kept):
            pw_canon = np.asarray(lm.pos_world, dtype=np.float64)
            pw = pw_canon @ frame_axes + center
            pn = (pw - center) / diag
            r_world = float(lm.radius_norm) * float(md.diag)
            out_lms.append(
                {
                    "id": f"C{idx}_{lm.kind[:4]}",
                    "kind": lm.kind,
                    "pos_norm": pn.tolist(),
                    "pos_world": pw.tolist(),
                    "radius_norm": round(r_world / diag, 5),
                    "symmetry_role": lm.symmetry_role,
                    "source_field": lm.source_field,
                    "persistence_rel": round(float(lm.persistence_rel), 3),
                }
            )
        return out_lms, False, []


def analyze_input_v12(
    input_mesh: str | Path | PolyMeshData,
    *,
    fymesher_bin: str | Path | None = None,
    guides_path: str | Path | None = None,
    landmarks_path: str | Path | None = None,
    landmarks_override: list[dict[str, Any]] | None = None,
    detect_landmarks: bool = True,
    features_mode: str = "dihedral",
    n_samples: int = 10000,
    seed: int = 42,
) -> InputAnalysisV11:
    """v1.1 input analysis with the v1.2 estimator / symmetry / frame / landmarks (see module header)."""
    t0 = time.perf_counter()
    if isinstance(input_mesh, PolyMeshData):
        in_pm = input_mesh
        validate_poly_mesh_v12(in_pm, "input mesh")
    else:
        in_pm = load_poly_mesh_v12(input_mesh, weld=True, what="input mesh")
    in_pm = _reframe_v12(in_pm)
    V_w, T = _tri_arrays_v12(in_pm)
    center = in_pm.center.copy()
    diag = in_pm.diag
    V_norm = (V_w - center[None, :]) / diag
    # B6: a closed, manifold input is oriented outward (negative signed volume = inside-out file)
    if len(T) and not in_pm.bnd_edges and not in_pm.nm_edges:
        vol = float(np.einsum("ij,ij->", V_norm[T[:, 0]], np.cross(V_norm[T[:, 1]], V_norm[T[:, 2]])))
        if vol < 0.0:
            T = T[:, ::-1].copy()

    pts, nrms, FA, FN = _sample_surface_deterministic(V_norm, T, n_samples=n_samples, seed=seed)
    frame_axes = _signed_principal_axes(V_norm, T)
    k1, k2, d1, d2, aniso, tree = _estimate_principal_curvatures_v12(pts, nrms, k_nbrs=36, frame_axes=frame_axes)
    aniso_mean = float(np.mean(aniso)) if len(aniso) else 0.0
    kmag = np.sqrt(k1 * k1 + k2 * k2)
    kmed = float(np.median(kmag)) if len(kmag) else 0.0
    kp95 = float(np.percentile(kmag, 95.0)) if len(kmag) else 0.0

    sdf = _compute_sdf_on_samples_v12(V_norm, T, FN, pts, nrms, frame_axes, n_rays=8)
    lfs = _compute_lfs(k1, k2, sdf, tree, pts)

    feat_edges, bnd_set = v11.extract_feature_edges_smoothed_dihedral_v11(
        in_pm, passes=2, angle_deg=35.0, raw_min_deg=20.0, min_chain_len=0.04
    )
    feat_source = "smoothed_dihedral_2pass_35deg_poly"
    if features_mode == "fymesher" and fymesher_bin is not None:
        fe = extract_feature_edges_fymesher_v12(in_pm, fymesher_bin)
        if fe is not None:
            feat_edges = sorted(set(fe) | set(bnd_set))
            feat_source = "fymesher_voting_first_use_mapped"
    V_pm_norm = (in_pm.V - center[None, :]) / diag if len(in_pm.V) else np.zeros((0, 3), dtype=np.float64)
    feat_rep = _build_feature_representation(V_pm_norm, feat_edges)

    sym = detect_symmetry_plane_v12(pts, V_norm, T)
    tube_stations = _detect_tube_stations_v12(V_norm, T, pts, nrms, k1, k2, d2, sdf, frame_axes)

    if landmarks_override is not None:
        lms = v11.normalize_landmarks_override(landmarks_override, center, diag)
        lm_src = "external_override" if lms else "n/a"
        lm_dec = len(lms) == 0
        lm_reasons = [] if lms else ["override_empty"]
    elif guides_path is not None or landmarks_path is not None:
        lms, lm_src = v11.load_external_landmarks_or_guides(guides_path or landmarks_path, center, diag)
        lm_dec = len(lms) == 0
        lm_reasons = [] if lms else ["external_guides_empty"]
        if lm_dec:
            lm_src = "n/a"
    elif detect_landmarks:
        lms, lm_dec, lm_reasons = _detect_consensus_landmarks_v12(in_pm, T, frame_axes, sym, fymesher_bin)
        lm_src = "consensus_2field" if not lm_dec else "n/a"
    else:
        lms, lm_dec, lm_reasons = [], True, ["disabled"]
        lm_src = "n/a"

    ray_mesh = trimesh.Trimesh(vertices=V_norm, faces=T, process=False)
    inp = InputAnalysisV11(
        version=SCORE_VERSION_V12,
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
        features_source=feat_source,
        symmetry=sym,
        tube_stations=tube_stations,
        landmarks=lms,
        landmarks_source=lm_src,
        landmarks_declined=lm_dec,
        landmarks_decline_reasons=lm_reasons,
        ray_mesh=ray_mesh,
        analysis_seconds=round(time.perf_counter() - t0, 4),
    )
    inp.frame_axes = frame_axes
    inp.tri_normals = FN
    return inp


def _closest_input_normals(pts_norm: np.ndarray, inp: InputAnalysisV11) -> np.ndarray:
    """Exact closest-triangle normals on the input surface (fallback to sample_tree if T is empty)."""
    tri_n = getattr(inp, "tri_normals", None)
    if len(inp.T) > 0 and tri_n is not None and len(tri_n) == len(inp.T):
        import igl

        _, fid, _ = igl.point_mesh_squared_distance(
            np.ascontiguousarray(pts_norm, dtype=np.float64),
            np.ascontiguousarray(inp.V_norm, dtype=np.float64),
            np.ascontiguousarray(inp.T, dtype=np.int64),
        )
        return tri_n[fid]
    _, nn = inp.sample_tree.query(pts_norm, k=1, workers=1)
    return inp.sample_normals[nn]


def _orient_toward_input(nrm: np.ndarray, pts: np.ndarray, inp: InputAnalysisV11) -> np.ndarray:
    """Flip normals that point against the exact closest input surface normal."""
    if len(pts) == 0 or (len(inp.T) == 0 and len(inp.sample_pts) == 0):
        return nrm
    ref_n = _closest_input_normals(pts, inp)
    sgn = np.where(np.einsum("ij,ij->i", nrm, ref_n) < 0.0, -1.0, 1.0)
    return nrm * sgn[:, None]


def _rim_corner_mask(mesh: PolyMeshData, rim_verts: list[int]) -> list[bool]:
    """True for rim vertices with exactly 2 rim edges and a geometric turn > 45 deg (budgeted corners)."""
    nb: dict[int, list[int]] = {}
    for a, b in mesh.bnd_edges:
        nb.setdefault(a, []).append(b)
        nb.setdefault(b, []).append(a)
    out: list[bool] = []
    for v in rim_verts:
        ns = nb.get(v, [])
        if len(ns) != 2:
            out.append(False)
            continue
        e1 = mesh.V[v] - mesh.V[ns[0]]
        e2 = mesh.V[ns[1]] - mesh.V[v]
        l1, l2 = float(np.linalg.norm(e1)), float(np.linalg.norm(e2))
        if l1 < 1e-12 or l2 < 1e-12:
            out.append(False)
            continue
        cos_t = float(np.clip(np.dot(e1, e2) / (l1 * l2), -1.0, 1.0))
        out.append(math.degrees(math.acos(cos_t)) > 45.0)
    return out


def _comp6_poles_v12(
    mesh: PolyMeshData,
    V_norm: np.ndarray,
    inp: InputAnalysisV11,
) -> dict[str, Any]:
    """v1.1 poles (star density normalised by the vertex count) plus B6: irregular RIM vertices count.

A boundary vertex is irregular when its valence is not 3 and it is not a geometric rim corner (turn > 45 deg,
those are budgeted by the Gauss-Bonnet N_min). Irregular rim vertices enter w_irr / star_excess like interior
ones (reference valence 3 instead of 4) and the densities are normalised by ALL vertices (interior + rim);
for a closed mesh the counts are exactly v1.1. Vertex normals used for the placement hazards are oriented toward
the input surface, so a flipped winding cannot lower the silhouette hazard."""
    n_v = len(V_norm)
    if n_v == 0 or not mesh.faces:
        return {"score": 0.0, "applicable": True}

    budget = compute_euler_pole_budget(mesh)
    n_min = int(budget["n_min_poles"])

    int_verts = [vi for vi in range(n_v) if vi not in mesh.bnd_verts and len(mesh.vert_adj[vi]) > 0]
    rim_verts = [vi for vi in sorted(mesh.bnd_verts) if len(mesh.vert_adj[vi]) > 0]
    n_int = len(int_verts)
    n_all = n_int + len(rim_verts)
    rim_corner = _rim_corner_mask(mesh, rim_verts)
    rim_irr = [vi for vi, is_c in zip(rim_verts, rim_corner) if not is_c and len(mesh.vert_adj[vi]) != 3]
    irr_int = [vi for vi in int_verts if len(mesh.vert_adj[vi]) != 4]
    irr_verts = irr_int + rim_irr
    n_irr = len(irr_verts)

    if n_all == 0:
        return {
            "score": 1.0,
            "applicable": True,
            "n_interior": 0,
            "n_irregular": 0,
            "n_rim_irregular": 0,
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
        ref_deg = 3 if vi in mesh.bnd_verts else 4
        val_hist[deg] = val_hist.get(deg, 0) + 1
        if abs(deg - ref_deg) == 1:
            w_irr += 1.0
        else:
            w_irr += 2.0 * abs(deg - ref_deg)
            star_excess += max(0, abs(deg - ref_deg) - 1)

    w_excess = max(0.0, w_irr - n_min)
    rho_exc = w_excess / max(n_all, 1)
    rho_star = star_excess / max(n_all, 1)
    # Fix 4: scale-invariant star density penalty!
    s_count = math.exp(-8.0 * rho_exc) * math.exp(-20.0 * rho_star)

    if n_irr == 0:
        s_place = 1.0
        mean_hazards = {"crease": 0.0, "rim": 0.0, "hinge": 0.0, "curv_sil": 0.0}
    else:
        pole_pts = V_norm[irr_verts]
        pole_degs = np.fromiter((len(mesh.vert_adj[vi]) for vi in irr_verts), dtype=np.int64, count=n_irr)
        pole_nrms = _orient_toward_input(mesh.vertex_normals[irr_verts], pole_pts, inp)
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
                fa = getattr(inp, "frame_axes", None)
                if fa is not None:  # B2: silhouette ray set in the input's own PCA frame, not the world frame
                    ray_dirs = ray_dirs @ fa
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
        "irregular_share": round(n_irr / max(n_all, 1), 4),
        "n_rim_irregular": len(rim_irr),
        "n_min_poles": n_min,
        "star_excess": star_excess,
        "rho_star": round(rho_star, 5),
        "valence_hist": {str(k): int(v) for k, v in sorted(val_hist.items())},
        "s_count": round(s_count, 4),
        "s_place": round(s_place, 4),
        "mean_hazards": mean_hazards,
    }


def _quad_planarity_v12(mesh: PolyMeshData) -> float:
    """B6: area-weighted mean polygon planarity in [0, 1] (1.0 for triangles; min diagonal cos for quads)."""
    areas = mesh.face_areas
    tot = float(areas.sum())
    if tot <= 1e-18:
        return 1.0
    pvals = np.ones(len(mesh.faces), dtype=np.float64)
    for fi, f in enumerate(mesh.faces):
        m = len(f)
        if m == 4:
            p = mesh.V[f]
            n1 = np.cross(p[1] - p[0], p[2] - p[0])
            n2 = np.cross(p[2] - p[0], p[3] - p[0])
            l1, l2 = float(np.linalg.norm(n1)), float(np.linalg.norm(n2))
            d02 = float(np.dot(n1, n2) / (l1 * l2)) if (l1 > 1e-15 and l2 > 1e-15) else 0.0
            n3 = np.cross(p[1] - p[0], p[3] - p[0])
            n4 = np.cross(p[2] - p[1], p[3] - p[1])
            l3, l4 = float(np.linalg.norm(n3)), float(np.linalg.norm(n4))
            d13 = float(np.dot(n3, n4) / (l3 * l4)) if (l3 > 1e-15 and l4 > 1e-15) else 0.0
            pvals[fi] = max(0.0, min(d02, d13))
        elif m > 4:
            p = mesh.V[f]
            fn = mesh.face_normals[fi]
            if float(np.linalg.norm(fn)) < 1e-12:
                pvals[fi] = 0.0
            else:
                dots = []
                for k in range(1, m - 1):
                    nt = np.cross(p[k] - p[0], p[k + 1] - p[0])
                    lt = float(np.linalg.norm(nt))
                    if lt > 1e-15:
                        dots.append(float(np.dot(nt / lt, fn)))
                pvals[fi] = max(0.0, min(dots)) if dots else 0.0
    return float(np.sum(areas * pvals) / tot)


def _coincident_dup_share_v12(mesh: PolyMeshData) -> float:
    """B6: area share of coincident same-side duplicate faces (catches stacked double shells)."""
    n_f = len(mesh.faces)
    if n_f < 2:
        return 0.0
    tot = float(mesh.face_areas.sum())
    if tot <= 1e-18:
        return 0.0
    tree = cKDTree(mesh.face_centroids)
    dists, idx = tree.query(mesh.face_centroids, k=2, workers=1)
    d2, j2 = dists[:, 1], idx[:, 1]
    h = np.sqrt(np.maximum(mesh.face_areas, 1e-18))
    h_min = np.minimum(h, h[j2])
    ar = mesh.face_areas / np.maximum(mesh.face_areas[j2], 1e-18)
    ndot = np.einsum("ij,ij->i", mesh.face_normals, mesh.face_normals[j2])
    is_dup = (d2 < 0.01 * h_min) & (ndot > 0.95) & (ar >= 0.8) & (ar <= 1.25)
    return float(mesh.face_areas[is_dup].sum()) / tot


def _comp9_element_quality_v12(mesh: PolyMeshData, V_norm: np.ndarray, inp: InputAnalysisV11) -> dict[str, Any]:
    """v1.1 element quality times s_orient * s_plan * s_no_dup (B6)."""
    out = v11._comp9_element_quality_v11(mesh)
    if not mesh.faces or (len(inp.T) == 0 and len(inp.sample_pts) == 0) or "s_sj" not in out:
        return out
    nrm = _orient_signed(mesh.face_normals, mesh.face_centroids, inp)
    areas = mesh.face_areas
    tot = float(areas.sum())
    flipped = float(areas[nrm < 0.0].sum()) / tot if tot > 1e-18 else 0.0
    s_orient = 1.0 - flipped
    s_plan = _quad_planarity_v12(mesh)
    s_no_dup = 1.0 - _coincident_dup_share_v12(mesh)
    out["s_orient"] = round(s_orient, 4)
    out["s_plan"] = round(s_plan, 4)
    out["s_no_dup"] = round(s_no_dup, 4)
    out["score"] = round(float(out["score"]) * s_orient * s_plan * s_no_dup, 5)
    return out


def _orient_signed(fn: np.ndarray, fc: np.ndarray, inp: InputAnalysisV11) -> np.ndarray:
    c_norm = (fc - inp.center[None, :]) / inp.diag
    ref_n = _closest_input_normals(c_norm, inp)
    return np.einsum("ij,ij->i", fn, ref_n)


def _evaluate_scope_v12(
    mesh: PolyMeshData,
    inp: InputAnalysisV11,
    *,
    is_region: bool = False,
) -> dict[str, Any]:
    """Compute all 10 components + FOLLOWS/USABLE/TOPO_SCORE on a PolyMeshData (whole or masked submesh)."""
    V_norm = (mesh.V - inp.center[None, :]) / inp.diag if len(mesh.V) else np.zeros((0, 3), dtype=np.float64)
    loop_info = decompose_quad_edge_loops(mesh)
    pure_closed = loop_info["pure_closed_loops"]

    c1 = v11._comp1_curv_align_v11(mesh, V_norm, inp, is_region=is_region)
    c2 = v11._comp2_feature_capture_v11(mesh, V_norm, inp, is_region=is_region)
    c3 = v11._comp3_landmark_loops_v11(mesh, V_norm, inp, pure_closed, is_region=is_region)
    c4 = v11._comp4_sweep_loops_v11(mesh, V_norm, inp, pure_closed, is_region=is_region)
    c5 = v11._comp5_symmetry_v11(mesh, V_norm, inp, is_region=is_region)

    c6 = _comp6_poles_v12(mesh, V_norm, inp)
    c7 = v11._comp7_loop_structure_v11(mesh, loop_info)
    c8 = v11._comp8_patch_layout_v11(mesh)
    c9 = _comp9_element_quality_v12(mesh, V_norm, inp)
    c10 = v11._comp10_density_fit_v11(mesh, V_norm, inp)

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


def score_mesh_v12(
    candidate: str | Path | PolyMeshData,
    input_ref: str | Path | PolyMeshData | InputAnalysisV11 | None = None,
    *,
    face_mask: np.ndarray | list[bool] | None = None,
    fymesher_bin: str | Path | None = None,
    guides_path: str | Path | None = None,
    landmarks_path: str | Path | None = None,
    landmarks_override: list[dict[str, Any]] | None = None,
    detect_landmarks: bool = True,
    features_mode: str = "dihedral",
    weld: bool = True,
) -> dict[str, Any]:
    """v1.2 score. Same result layout as `score_mesh_v11` (version field = 1.2.0)."""
    t0 = time.perf_counter()
    if isinstance(candidate, PolyMeshData):
        cand = candidate
        validate_poly_mesh_v12(cand, "candidate mesh")
    else:
        cand = load_poly_mesh_v12(candidate, weld=weld, what="candidate mesh")
    if isinstance(input_ref, InputAnalysisV11):
        inp = input_ref
    else:
        ref_src = cand if input_ref is None else input_ref
        inp = analyze_input_v12(
            ref_src,
            fymesher_bin=fymesher_bin,
            guides_path=guides_path,
            landmarks_path=landmarks_path,
            landmarks_override=landmarks_override,
            detect_landmarks=detect_landmarks,
            features_mode=features_mode,
        )
    t_score_start = time.perf_counter()
    whole = _evaluate_scope_v12(cand, inp, is_region=False)
    region = None
    mask_summary = None
    if face_mask is not None:
        mask_arr = np.asarray(face_mask, dtype=bool)
        if len(mask_arr) != len(cand.faces):
            raise ValueError(f"face_mask length {len(mask_arr)} != candidate faces {len(cand.faces)}")
        if np.any(mask_arr):
            sub_mesh = v11.extract_submesh(cand, mask_arr)
            region = _evaluate_scope_v12(sub_mesh, inp, is_region=True)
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
    return {
        "version": SCORE_VERSION_V12,
        "primary_scope": "region" if region is not None else "whole",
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
            "score_s": round(time.perf_counter() - t_score_start, 4),
            "total_s": round(time.perf_counter() - t0, 4),
        },
    }
