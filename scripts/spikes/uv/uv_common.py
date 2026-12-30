"""Shared utilities, external spike bootstrap, and mesh/visibility helpers for FYM-U1 UV spike."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

REPO_ROOT = Path(__file__).resolve().parents[3]
BENCH_ROOT = Path.home() / ".cache" / "fymesher-bench"
SEED = 1234


def ensure_ext_spikes() -> tuple[Path, Path]:
    """Locate scripts/spikes/structure and scripts/spikes/rings (on main, or git-archived to $TMPDIR)."""
    struct_dir = REPO_ROOT / "scripts" / "spikes" / "structure"
    rings_dir = REPO_ROOT / "scripts" / "spikes" / "rings"
    tmp_root = Path(os.environ.get("TMPDIR", str(Path.home() / ".cache" / "orch-tmp" / "fymesher" / "FYM-U1")))
    ext_root = tmp_root / "ext_spikes"

    if not struct_dir.is_dir():
        cand = ext_root / "scripts" / "spikes" / "structure"
        if not cand.is_dir():
            ext_root.mkdir(parents=True, exist_ok=True)
            for ref in ("main",):
                p = subprocess.run(
                    ["git", "-C", str(REPO_ROOT), "archive", ref, "scripts/spikes/structure"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                )
                if p.returncode == 0 and p.stdout:
                    subprocess.run(["tar", "-x", "-C", str(ext_root)], input=p.stdout, check=True)
                    break
        struct_dir = cand

    if not rings_dir.is_dir():
        cand = ext_root / "scripts" / "spikes" / "rings"
        if not cand.is_dir():
            ext_root.mkdir(parents=True, exist_ok=True)
            for ref in ("main",):
                p = subprocess.run(
                    ["git", "-C", str(REPO_ROOT), "archive", ref, "scripts/spikes/rings"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                )
                if p.returncode == 0 and p.stdout:
                    subprocess.run(["tar", "-x", "-C", str(ext_root)], input=p.stdout, check=True)
                    break
        rings_dir = cand

    return struct_dir, rings_dir


def _import_isolated_spike(spike_dir: Path, mod_name: str):
    """Import a module from structure/ or rings/ without leaking its `common` into sys.modules."""
    import importlib
    s_str = str(spike_dir)
    cache_key = f"_ext_{spike_dir.name}_{mod_name}"
    if cache_key in sys.modules:
        return sys.modules[cache_key]
    saved_common = sys.modules.pop("common", None)
    saved_path = list(sys.path)
    try:
        # Remove competing spike dirs from sys.path during import
        sys.path = [s_str] + [p for p in saved_path if not (p.endswith("/structure") or p.endswith("/rings"))]
        mod = importlib.import_module(mod_name)
        sys.modules[cache_key] = mod
        return mod
    finally:
        sys.path = saved_path
        sys.modules.pop("common", None)
        if saved_common is not None:
            sys.modules["common"] = saved_common


def import_structure_module(mod_name: str):
    """Use the shipped structure modules rather than a historical branch."""
    struct_dir, _ = ensure_ext_spikes()
    # The generators remain in the spike; widened moved to scripts/structure.
    if not (struct_dir / (mod_name + ".py")).is_file():
        struct_dir = REPO_ROOT / "scripts" / "structure"
    return _import_isolated_spike(struct_dir, mod_name)


def import_rings_module(mod_name: str):
    """Import a module from scripts/spikes/rings without modifying its files."""
    _, rings_dir = ensure_ext_spikes()
    return _import_isolated_spike(rings_dir, mod_name)


def run_bounded(
    cmd: list[str],
    timeout_s: int = 900,
    mem_bytes: int = 12_000_000_000,
    nice_level: int = 10,
    use_blender_lease: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run an external command bounded by nice, timeout, and prlimit (optionally under blender lease)."""
    if use_blender_lease:
        full_cmd = [
            "orch-res", "run", "blender", "--",
            "timeout", "-s", "KILL", str(timeout_s),
            *cmd,
        ]
    else:
        full_cmd = [
            "nice", "-n", str(nice_level),
            "timeout", "-s", "KILL", str(timeout_s),
            "prlimit", f"--as={mem_bytes}",
            *cmd,
        ]
    return subprocess.run(full_cmd, text=True, capture_output=True)


# ---------------------------------------------------------------- geometry basics

def face_normals_areas(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(F) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.float64)
    v0 = V[F[:, 0]]
    v1 = V[F[:, 1]]
    v2 = V[F[:, 2]]
    cr = np.cross(v1 - v0, v2 - v0)
    dbl = np.linalg.norm(cr, axis=1)
    areas = 0.5 * dbl
    normals = cr / np.maximum(dbl[:, None], 1e-18)
    return normals, areas


def vertex_normals_area_weighted(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    fn, fa = face_normals_areas(V, F)
    vn = np.zeros_like(V, dtype=np.float64)
    wfn = fn * fa[:, None]
    for k in range(3):
        np.add.at(vn, F[:, k], wfn)
    ln = np.linalg.norm(vn, axis=1, keepdims=True)
    return vn / np.maximum(ln, 1e-18)


def build_edge_topology(F: np.ndarray) -> dict[str, Any]:
    """Build unique undirected edges, incident faces, interior edge pairs, and boundary/NM masks.

    Returns dict:
      edges: (E, 2) sorted vertex pairs (u < v)
      edge_faces: list of lists of incident face indices per edge
      face_edges: (M, 3) edge index for local edge (v0-v1, v1-v2, v2-v0)
      interior_idx: (Ei,) edge indices with exactly 2 incident faces
      interior_f0, interior_f1: (Ei,) incident face indices
      boundary_idx: (Eb,) edge indices with 1 incident face
      nonmanifold_idx: (Enm,) edge indices with >=3 incident faces
    """
    M = len(F)
    if M == 0:
        empty = np.zeros(0, dtype=np.int64)
        return {
            "edges": np.zeros((0, 2), dtype=np.int64),
            "edge_faces": [],
            "face_edges": np.zeros((0, 3), dtype=np.int64),
            "interior_idx": empty,
            "interior_f0": empty,
            "interior_f1": empty,
            "boundary_idx": empty,
            "nonmanifold_idx": empty,
        }

    he_u = np.concatenate([F[:, 0], F[:, 1], F[:, 2]])
    he_v = np.concatenate([F[:, 1], F[:, 2], F[:, 0]])
    he_f = np.tile(np.arange(M, dtype=np.int64), 3)
    he_loc = np.repeat(np.arange(3, dtype=np.int64), M)

    u = np.minimum(he_u, he_v)
    v = np.maximum(he_u, he_v)
    # Pack edge key into int64 (safe up to 2^31 vertices)
    max_v = int(F.max()) + 2
    keys = u * max_v + v
    order = np.argsort(keys, kind="mergesort")
    keys_s = keys[order]
    uniq_mask = np.empty(len(keys_s), dtype=bool)
    uniq_mask[0] = True
    uniq_mask[1:] = keys_s[1:] != keys_s[:-1]
    starts = np.nonzero(uniq_mask)[0]
    counts = np.diff(np.append(starts, len(keys_s)))
    E = len(starts)

    edges = np.column_stack([u[order[starts]], v[order[starts]]]).astype(np.int64)
    eid_sorted = np.repeat(np.arange(E, dtype=np.int64), counts)
    he_eid = np.empty(len(keys), dtype=np.int64)
    he_eid[order] = eid_sorted

    face_edges = np.empty((M, 3), dtype=np.int64)
    face_edges[he_f, he_loc] = he_eid

    int_idx = np.nonzero(counts == 2)[0]
    bnd_idx = np.nonzero(counts == 1)[0]
    nm_idx = np.nonzero(counts > 2)[0]

    int_starts = starts[int_idx]
    int_f0 = he_f[order[int_starts]]
    int_f1 = he_f[order[int_starts + 1]]

    # Build sparse edge_faces only when needed; store CSR-like slices
    edge_faces_arr = he_f[order]
    return {
        "edges": edges,
        "edge_starts": starts,
        "edge_counts": counts,
        "edge_faces_flat": edge_faces_arr,
        "face_edges": face_edges,
        "interior_idx": int_idx,
        "interior_f0": int_f0,
        "interior_f1": int_f1,
        "boundary_idx": bnd_idx,
        "nonmanifold_idx": nm_idx,
    }


def edge_dihedral_angles(V: np.ndarray, F: np.ndarray, topo: dict[str, Any]) -> np.ndarray:
    """Return dihedral angle in degrees for every edge (0 for boundary/NM, [0, 180] for interior)."""
    fn, _ = face_normals_areas(V, F)
    E = len(topo["edges"])
    ang = np.zeros(E, dtype=np.float64)
    ii = topo["interior_idx"]
    if len(ii) > 0:
        dots = np.sum(fn[topo["interior_f0"]] * fn[topo["interior_f1"]], axis=1)
        ang[ii] = np.degrees(np.arccos(np.clip(dots, -1.0, 1.0)))
    return ang


def edge_lengths(V: np.ndarray, edges: np.ndarray) -> np.ndarray:
    if len(edges) == 0:
        return np.zeros(0, dtype=np.float64)
    return np.linalg.norm(V[edges[:, 1]] - V[edges[:, 0]], axis=1)


# ---------------------------------------------------------------- visibility scoring

def compute_face_visibility(
    V: np.ndarray,
    F: np.ndarray,
    fymesher_bin: str | Path | None = None,
    work_dir: Path | None = None,
    dirs: int = 64,
) -> np.ndarray:
    """Per-face exterior visibility score in [0, 1] (0 = hidden/occluded, 1 = fully exposed).

    Uses `fymesher visibility --scores` when `fymesher_bin` is provided; otherwise falls back to
    a ray-cast multi-direction visibility estimate using trimesh.
    """
    M = len(F)
    if M == 0:
        return np.zeros(0, dtype=np.float64)

    if fymesher_bin is not None and Path(fymesher_bin).is_file():
        wd = work_dir or Path(os.environ.get("TMPDIR", "."))
        wd.mkdir(parents=True, exist_ok=True)
        tmp_obj = wd / f"_vis_in_{os.getpid()}.obj"
        tmp_scores = wd / f"_vis_sc_{os.getpid()}.json"
        try:
            with open(tmp_obj, "w") as fp:
                for p in V:
                    fp.write(f"v {p[0]:.9g} {p[1]:.9g} {p[2]:.9g}\n")
                for t in F:
                    fp.write(f"f {int(t[0])+1} {int(t[1])+1} {int(t[2])+1}\n")
            res = run_bounded(
                [
                    str(fymesher_bin), "visibility", str(tmp_obj),
                    "--dirs", str(dirs if dirs % 2 == 0 else dirs + 1),
                    "--seed", str(SEED),
                    "--scores", str(tmp_scores),
                ],
                timeout_s=300,
            )
            if res.returncode == 0 and tmp_scores.is_file():
                d = json.loads(tmp_scores.read_text())
                arr = d.get("score") if isinstance(d, dict) else d
                if arr is not None and len(arr) == M:
                    return np.clip(np.asarray(arr, dtype=np.float64), 0.0, 1.0)
        finally:
            tmp_obj.unlink(missing_ok=True)
            tmp_scores.unlink(missing_ok=True)

    # Pure-Python fallback: Fibonacci sphere rays with trimesh ray_triangle / rtree or normal-hull AO
    import trimesh
    fn, fa = face_normals_areas(V, F)
    cen = V[F].mean(axis=1)
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    eps = max(1e-5 * diag, 1e-9)

    # Fibonacci sphere directions (24 directions for fast fallback)
    n_dirs = 24
    idx = np.arange(n_dirs, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n_dirs)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * idx
    D = np.column_stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)])

    mesh = trimesh.Trimesh(vertices=V, faces=F, process=False)
    # Use trimesh ray intersector (fast if embree/rtree available; else approximate by outward exposure)
    try:
        inter = mesh.ray
        # Sample up to 8000 faces directly, interpolate for huge meshes
        if M <= 12000:
            sel = np.arange(M)
        else:
            sel = np.linspace(0, M - 1, 8000, dtype=np.int64)
        vis_sub = np.zeros(len(sel), dtype=np.float64)
        denom = np.zeros(len(sel), dtype=np.float64)
        origins_base = cen[sel] + fn[sel] * eps
        for d in D:
            front = (fn[sel] @ d) > 0.05
            if not np.any(front):
                continue
            orig = origins_base[front]
            dirs_rep = np.broadcast_to(d, orig.shape)
            hit = inter.intersects_any(orig, dirs_rep)
            vis_sub[front] += (~hit).astype(np.float64)
            denom[front] += 1.0
        vis_sel = vis_sub / np.maximum(denom, 1.0)
        if M <= 12000:
            return np.clip(vis_sel, 0.0, 1.0)
        from scipy.spatial import cKDTree
        _, nn = cKDTree(cen[sel]).query(cen)
        return np.clip(vis_sel[nn], 0.0, 1.0)
    except Exception:
        # Geometric proxy: outward normal alignment with radial vector from centroid + convex-hull distance
        c0 = V.mean(axis=0)
        rad = cen - c0
        rad_n = rad / np.maximum(np.linalg.norm(rad, axis=1, keepdims=True), 1e-12)
        sc = 0.5 + 0.5 * np.sum(fn * rad_n, axis=1)
        return np.clip(sc, 0.05, 1.0)


# ---------------------------------------------------------------- perceptual color space (CIE Lab D65)

def srgb_to_lab(rgb_u8_or_f: np.ndarray) -> np.ndarray:
    """Convert sRGB (..., 3) in [0, 1] or uint8 [0, 255] to CIE L*a*b* (D65).

    L* in [0, 100], a*, b* in roughly [-128, 128]. Euclidean distance = Delta E_76 (JND ~ 2.3).
    """
    arr = np.asarray(rgb_u8_or_f, dtype=np.float64)
    if arr.dtype == np.uint8 or (arr.size > 0 and arr.max() > 1.5):
        arr = arr / 255.0
    arr = np.clip(arr, 0.0, 1.0)
    lin = np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)
    # sRGB to XYZ (D65)
    M = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ], dtype=np.float64)
    xyz = lin @ M.T
    # Normalize by D65 white point
    xyz /= np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f = np.where(xyz > eps, np.cbrt(np.maximum(xyz, 0.0)), (kappa * xyz + 16.0) / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def delta_e_lab(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    return np.linalg.norm(lab1 - lab2, axis=-1)


# ---------------------------------------------------------------- seam / chart cutting helpers

def chart_components_from_seams(F: np.ndarray, topo: dict[str, Any], seam_edge_mask: np.ndarray) -> tuple[int, np.ndarray]:
    """Partition faces into connected charts separated by seam_edge_mask (and boundary/NM edges)."""
    M = len(F)
    if M == 0:
        return 0, np.zeros(0, dtype=np.int64)
    ii = topo["interior_idx"]
    keep = ~seam_edge_mask[ii]
    f0 = topo["interior_f0"][keep]
    f1 = topo["interior_f1"][keep]
    if len(f0) == 0:
        return M, np.arange(M, dtype=np.int64)
    rows = np.concatenate([f0, f1])
    cols = np.concatenate([f1, f0])
    A = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(M, M))
    nc, labels = connected_components(A, directed=False)
    return int(nc), labels.astype(np.int64)


def extract_chart_submesh_split(
    V: np.ndarray,
    F: np.ndarray,
    face_ids: np.ndarray,
    seam_edge_mask: np.ndarray,
    topo: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract a single chart's faces into a manifold local mesh splitting internal seam slits cleanly.

    If an interior seam edge has BOTH incident faces inside the SAME chart (e.g., an open slit cut
    into a sphere or cylinder to make it a topological disk!), those two faces must NOT share the
    slit edge in the local chart mesh! We split vertices by local fan connectivity across non-seam
    chart edges.

    Returns (V_local, F_local, local_to_global_v).
    """
    face_ids = np.asarray(face_ids, dtype=np.int64)
    Mc = len(face_ids)
    if Mc == 0:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.int64)

    # Map global face -> local face [0..Mc-1]
    global_to_local_f = {int(gf): i for i, gf in enumerate(face_ids)}
    # Build corner graph: 3*Mc corners; connect two corners at the same global vertex if they share
    # a non-seam interior edge whose both faces are in this chart.
    n_corners = 3 * Mc
    c_u = []
    c_v = []
    fe = topo["face_edges"]
    ii = topo["interior_idx"]
    f0_all = topo["interior_f0"]
    f1_all = topo["interior_f1"]
    edges = topo["edges"]

    # Fast lookup: only check edges belonging to chart faces
    chart_edges = np.unique(fe[face_ids].ravel())
    # Map edge -> incident interior faces via inverse on interior_idx
    int_map: dict[int, tuple[int, int]] = {}
    in_chart_edge = np.zeros(len(edges), dtype=bool)
    in_chart_edge[chart_edges] = True
    sel_int = np.nonzero(in_chart_edge[ii] & (~seam_edge_mask[ii]))[0]
    for k in sel_int:
        e = int(ii[k])
        gf0 = int(f0_all[k])
        gf1 = int(f1_all[k])
        lf0 = global_to_local_f.get(gf0)
        lf1 = global_to_local_f.get(gf1)
        if lf0 is None or lf1 is None:
            continue
        va, vb = int(edges[e, 0]), int(edges[e, 1])
        # Find local corner indices of va and vb in gf0 and gf1
        t0 = F[gf0]
        t1 = F[gf1]
        for target_v in (va, vb):
            k0 = 0 if t0[0] == target_v else (1 if t0[1] == target_v else 2)
            k1 = 0 if t1[0] == target_v else (1 if t1[1] == target_v else 2)
            c0 = 3 * lf0 + k0
            c1 = 3 * lf1 + k1
            c_u.append(c0)
            c_v.append(c1)

    if c_u:
        rows = np.asarray(c_u + c_v, dtype=np.int64)
        cols = np.asarray(c_v + c_u, dtype=np.int64)
        A = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_corners, n_corners))
        n_lv, corner_to_lv = connected_components(A, directed=False)
    else:
        n_lv = n_corners
        corner_to_lv = np.arange(n_corners, dtype=np.int64)

    corner_global_v = F[face_ids].ravel()
    local_to_global_v = np.empty(n_lv, dtype=np.int64)
    local_to_global_v[corner_to_lv] = corner_global_v
    V_local = V[local_to_global_v].copy()
    F_local = corner_to_lv.reshape(Mc, 3).astype(np.int64)
    return V_local, F_local, local_to_global_v


def ensure_disk_cut_edges(
    V: np.ndarray,
    F: np.ndarray,
    edge_weights: np.ndarray,
    seam_edge_mask: np.ndarray,
    topo: dict[str, Any],
    chart_faces: np.ndarray,
    protected_v_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Ensure a single chart has disk topology (chi=1, 1 boundary loop) by adding minimum-weight
    slit/handle cuts along chart-internal edges. Returns updated boolean mask of added seam edges.
    """
    added = np.zeros(len(topo["edges"]), dtype=bool)
    V_l, F_l, l2g = extract_chart_submesh_split(V, F, chart_faces, seam_edge_mask, topo)
    if len(F_l) < 4:
        return added

    # Map local edges to global edge indices
    topo_l = build_edge_topology(F_l)
    nV = len(V_l)
    nE = len(topo_l["edges"])
    nF = len(F_l)
    chi = nV - nE + nF
    bnd_e = topo_l["boundary_idx"]

    # Map global vertex pair -> global edge index for chart edges
    g_edges = topo["edges"]
    fe = topo["face_edges"]
    c_eids = np.unique(fe[chart_faces].ravel())
    max_gv = int(V.shape[0]) + 2
    g_key_to_eid = {int(g_edges[e, 0]) * max_gv + int(g_edges[e, 1]): int(e) for e in c_eids}

    def local_edge_to_global(u_l: int, v_l: int) -> int | None:
        gu, gv = int(l2g[u_l]), int(l2g[v_l])
        if gu > gv:
            gu, gv = gv, gu
        return g_key_to_eid.get(gu * max_gv + gv)

    # Case 1: Closed shell (no boundary edges -> genus 0 or higher)
    # Cut a visibility+colour+crease-weighted path connecting two distant least-visible vertices
    # (or run libigl cut_to_disk when genus > 0!)
    if len(bnd_e) == 0:
        # Build weighted vertex graph of local edges
        el = topo_l["edges"]
        w = np.empty(len(el), dtype=np.float64)
        for i, (ul, vl) in enumerate(el):
            ge = local_edge_to_global(int(ul), int(vl))
            w[i] = float(edge_weights[ge]) if ge is not None else float(np.linalg.norm(V_l[vl] - V_l[ul]))

        # Vertex cost = average incident edge weight / length (lower = better hidden/colour/crease vertex)
        v_score = np.zeros(nV, dtype=np.float64)
        v_deg = np.zeros(nV, dtype=np.float64)
        el_len = np.linalg.norm(V_l[el[:, 1]] - V_l[el[:, 0]], axis=1)
        rel_w = w / np.maximum(el_len, 1e-12)
        np.add.at(v_score, el[:, 0], rel_w)
        np.add.at(v_score, el[:, 1], rel_w)
        np.add.at(v_deg, el[:, 0], 1.0)
        np.add.at(v_deg, el[:, 1], 1.0)
        v_score /= np.maximum(v_deg, 1.0)
        if protected_v_mask is not None:
            prot_l = protected_v_mask[l2g]
            v_score = np.where(prot_l, v_score + 1e4, v_score)

        # Pick start vertex = lowest visibility/cost vertex (e.g., back/bottom of head or hidden side)
        v_start = int(np.argmin(v_score))
        rows = np.concatenate([el[:, 0], el[:, 1]])
        cols = np.concatenate([el[:, 1], el[:, 0]])
        vals = np.concatenate([w, w])
        G = csr_matrix((vals, (rows, cols)), shape=(nV, nV))

        dist_s, pred_s = dijkstra(G, directed=False, indices=v_start, return_predecessors=True)
        # Pick end vertex = farthest low-cost vertex in the hidden hemisphere (score = geom_dist - penalty * v_score)
        g_dist = np.linalg.norm(V_l - V_l[v_start], axis=1)
        diag_l = max(float(np.linalg.norm(V_l.max(0) - V_l.min(0))), 1e-9)
        # Prefer cutting a clean arc across the hidden side (~55-85% of diameter) without entering protected front
        cand_obj = (g_dist / diag_l) - 0.65 * (v_score / max(float(np.percentile(v_score, 90)), 1e-6))
        if protected_v_mask is not None:
            cand_obj = np.where(protected_v_mask[l2g], -1e9, cand_obj)
        cand_obj[~np.isfinite(dist_s)] = -1e9
        v_end = int(np.argmax(cand_obj))
        if v_end == v_start:
            v_end = int(np.argmax(g_dist))

        # Backtrack shortest path v_end -> v_start
        cur = v_end
        guard = 0
        while cur != v_start and cur >= 0 and guard < nV:
            nxt = int(pred_s[cur])
            if nxt < 0:
                break
            ge = local_edge_to_global(cur, nxt)
            if ge is not None:
                added[ge] = True
            cur = nxt
            guard += 1

        # Re-check genus after adding slit (if genus > 0, cut_to_disk finishes handles)
        V_l, F_l, l2g = extract_chart_submesh_split(V, F, chart_faces, seam_edge_mask | added, topo)
        topo_l = build_edge_topology(F_l)
        chi = len(V_l) - len(topo_l["edges"]) + len(F_l)
        bnd_e = topo_l["boundary_idx"]

    # Case 2: Multiple boundary loops (cylinder/tube/annulus/ring!) or genus > 0 -> connect boundary loops
    # by minimum-weight seam paths until 1 boundary loop and chi == 1!
    for _iter in range(12):
        # Count boundary loops
        bnd_edges = topo_l["edges"][bnd_e]
        if len(bnd_edges) == 0:
            break
        nV_l = len(V_l)
        b_rows = np.concatenate([bnd_edges[:, 0], bnd_edges[:, 1]])
        b_cols = np.concatenate([bnd_edges[:, 1], bnd_edges[:, 0]])
        bA = coo_matrix((np.ones(len(b_rows), dtype=np.int8), (b_rows, b_cols)), shape=(nV_l, nV_l))
        _, b_comp = connected_components(bA, directed=False)
        bnd_verts = np.unique(bnd_edges.ravel())
        loops = []
        for cid in np.unique(b_comp[bnd_verts]):
            lv = bnd_verts[b_comp[bnd_verts] == cid]
            loops.append(lv)
        chi = len(V_l) - len(topo_l["edges"]) + len(F_l)
        if len(loops) == 1 and chi == 1 and len(topo_l["nonmanifold_idx"]) == 0:
            break

        # Rebuild map for current local mesh
        g_key_map = g_key_to_eid
        el = topo_l["edges"]
        w = np.empty(len(el), dtype=np.float64)
        for i, (ul, vl) in enumerate(el):
            gu, gv = int(l2g[ul]), int(l2g[vl])
            if gu > gv:
                gu, gv = gv, gu
            ge = g_key_map.get(gu * max_gv + gv)
            w[i] = float(edge_weights[ge]) if ge is not None else float(np.linalg.norm(V_l[vl] - V_l[ul]))

        if len(loops) > 1:
            # Connect loop 0 to nearest other loop via minimum-weight path (this unrolls cylinders along least-visible generator!)
            rows = np.concatenate([el[:, 0], el[:, 1]])
            cols = np.concatenate([el[:, 1], el[:, 0]])
            vals = np.concatenate([w, w])
            G = csr_matrix((vals, (rows, cols)), shape=(nV_l, nV_l))
            # Multi-source Dijkstra from loop 0
            src = loops[0]
            other = np.concatenate(loops[1:])
            dist_all, pred_all, _sources = dijkstra(G, directed=False, indices=src, return_predecessors=True, min_only=True)
            best_t = int(other[int(np.argmin(dist_all[other]))])
            if not np.isfinite(dist_all[best_t]):
                break
            cur = best_t
            src_set = set(int(x) for x in src)
            guard = 0
            while cur not in src_set and cur >= 0 and guard < nV_l:
                nxt = int(pred_all[cur])
                if nxt < 0:
                    break
                gu, gv = int(l2g[cur]), int(l2g[nxt])
                if gu > gv:
                    gu, gv = gv, gu
                ge = g_key_map.get(gu * max_gv + gv)
                if ge is not None:
                    added[ge] = True
                cur = nxt
                guard += 1
        else:
            # 1 boundary loop but chi < 1 (handle/tunnel!) -> use libigl cut_to_disk on current local mesh
            try:
                import igl
                cuts = igl.cut_to_disk(F_l)
                any_new = False
                for path in cuts:
                    for a, b in zip(path[:-1], path[1:]):
                        gu, gv = int(l2g[int(a)]), int(l2g[int(b)])
                        if gu > gv:
                            gu, gv = gv, gu
                        ge = g_key_map.get(gu * max_gv + gv)
                        if ge is not None and not (seam_edge_mask[ge] or added[ge]):
                            added[ge] = True
                            any_new = True
                if not any_new:
                    break
            except Exception:
                break

        V_l, F_l, l2g = extract_chart_submesh_split(V, F, chart_faces, seam_edge_mask | added, topo)
        topo_l = build_edge_topology(F_l)
        bnd_e = topo_l["boundary_idx"]

    return added
