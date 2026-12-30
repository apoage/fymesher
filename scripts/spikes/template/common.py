"""Shared utilities for FYM-T1 template-as-function spike.

Pure Python + NumPy + SciPy + Trimesh. Bounded execution and write-safety guards.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[3]
BENCH_DIR = Path.home() / ".cache" / "fymesher-bench"

import sys as _sys
_SCRIPTS = str(Path(__file__).resolve().parents[2])
if _SCRIPTS not in _sys.path:
    _sys.path.insert(0, _SCRIPTS)
from fymesher_drives import is_allowed_drive_path  # noqa: E402

# Safety: paths we must NEVER write into (except FYMESHER_ALLOWED_DRIVES)
_FORBIDDEN_WRITE_ROOTS = (
    BENCH_DIR,
    Path("/run/media"),
    Path("/media"),
    Path("/mnt"),
)


def assert_safe_output_path(path: Path, allowed_root: Path | None = None) -> Path:
    """Refuse writes to read-only bench cache, mount roots, home root, or outside allowed_root."""
    p = Path(path).resolve()
    if p == Path("/") or p == Path.home().resolve():
        raise ValueError(f"refusing to write at root/home: {p}")
    for root in _FORBIDDEN_WRITE_ROOTS:
        try:
            r = root.resolve()
            if (p == r or r in p.parents) and not is_allowed_drive_path(p):
                raise ValueError(f"refusing to write under forbidden root {r}: {p}")
        except OSError:
            pass
    # Refuse writing inside tracked repo directories (except out/ or explicit allowed_root)
    repo_res = REPO_ROOT.resolve()
    bases = [repo_res]
    dot_git = repo_res / ".git"
    if dot_git.is_file():
        line = dot_git.read_text(encoding="utf-8", errors="ignore").strip()
        if line.startswith("gitdir:"):
            gd = (repo_res / line.split(":", 1)[1].strip()).resolve()
            if gd.parent.name == "worktrees" and gd.parent.parent.name == ".git":
                bases.append(gd.parent.parent.parent)
    for base in bases:
        if p == base:
            raise ValueError(f"refusing to write at repo root: {p}")
        if base in p.parents:
            rel = p.relative_to(base)
            top = rel.parts[0] if rel.parts else ""
            if top not in ("out",):
                if allowed_root is None or (allowed_root.resolve() != p and allowed_root.resolve() not in p.parents):
                    raise ValueError(f"refusing to write inside repo subtree {top!r}: {p}")
    if allowed_root is not None:
        ar = allowed_root.resolve()
        if p != ar and ar not in p.parents:
            raise ValueError(f"output path {p} escapes allowed root {ar}")
    return p


def read_obj_polygons(path: Path, *, group: str | None = None, max_faces: int | None = None) -> tuple[np.ndarray, list[list[int]]]:
    """Read OBJ vertices and polygon faces (preserving quads/n-gons), optionally filtered by group."""
    vs: list[list[float]] = []
    fs: list[list[int]] = []
    cur_g: str | None = None
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                vs.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("g "):
                cur_g = line[2:].strip()
            elif line.startswith("f "):
                if group is not None and cur_g != group:
                    continue
                if max_faces is not None and len(fs) >= max_faces:
                    break
                toks = line.split()[1:]
                idx = []
                for t in toks:
                    raw = int(t.split("/")[0])
                    idx.append(raw - 1 if raw > 0 else len(vs) + raw)
                if len(idx) >= 3:
                    fs.append(idx)
    V = np.asarray(vs, dtype=np.float64)
    if not fs:
        return np.zeros((0, 3), dtype=np.float64), []
    used = sorted({i for poly in fs for i in poly})
    remap = np.full(len(V), -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    V_compact = V[used].copy()
    F_compact = [[int(remap[i]) for i in poly] for poly in fs]
    return V_compact, F_compact


def write_obj_polygons(path: Path, V: np.ndarray, faces: Sequence[Sequence[int]], *, header: str = "") -> None:
    """Write vertices and quad/tri polygon faces to OBJ (1-based indices)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        if header:
            for ln in header.splitlines():
                f.write(f"# {ln}\n")
        for x, y, z in V:
            f.write(f"v {x:.7f} {y:.7f} {z:.7f}\n")
        for poly in faces:
            f.write("f " + " ".join(str(int(i) + 1) for i in poly) + "\n")


def quads_to_tris(Q: np.ndarray) -> np.ndarray:
    """Split each quad [a,b,c,d] into 2 triangles [a,b,c], [a,c,d] preserving winding."""
    Q = np.asarray(Q, dtype=np.int32)
    if len(Q) == 0:
        return np.zeros((0, 3), dtype=np.int32)
    t1 = Q[:, [0, 1, 2]]
    t2 = Q[:, [0, 2, 3]]
    return np.vstack([t1, t2])


def weld_exact_vertices(V: np.ndarray, F: np.ndarray, *, rel_tol: float = 1e-7) -> tuple[np.ndarray, np.ndarray]:
    """Weld exact/UV-seam duplicate vertices (matching `fymesher` exact weld) and drop degenerate faces."""
    if len(V) == 0 or len(F) == 0:
        return V.copy(), F.copy()
    diag = float(np.linalg.norm(V.max(axis=0) - V.min(axis=0)))
    step = max(diag * rel_tol, 1e-12)
    q = np.round(V / step).astype(np.int64)
    # Fast lexicographic unique via structured view
    q_c = np.ascontiguousarray(q)
    dt = np.dtype((np.void, q_c.dtype.itemsize * 3))
    _, first_idx, inv = np.unique(q_c.view(dt).ravel(), return_index=True, return_inverse=True)
    # Preserve deterministic vertex ordering by first appearance
    order = np.argsort(first_idx)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    V_w = V[first_idx[order]].copy()
    F_w = rank[inv[F]].astype(np.int32)
    valid = (F_w[:, 0] != F_w[:, 1]) & (F_w[:, 1] != F_w[:, 2]) & (F_w[:, 2] != F_w[:, 0])
    return V_w, F_w[valid]


def load_input_trimesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load any supported mesh (.obj, .glb, .gltf, .stl, .ply) as a single welded (V, F) triangle mesh."""
    m = trimesh.load(str(path), force="mesh", process=False)
    if isinstance(m, trimesh.Scene):
        m = m.dump(concatenate=True)
    if not isinstance(m, trimesh.Trimesh) or len(m.faces) == 0:
        raise ValueError(f"failed to load non-empty triangle mesh from {path}")
    V = np.asarray(m.vertices, dtype=np.float64)
    F = np.asarray(m.faces, dtype=np.int32)
    # Remove degenerate/out-of-range faces
    valid = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])
    F = F[valid]
    return V, F


def compute_face_normals_areas(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return unit face normals (M, 3) and face areas (M,) for triangles or quads."""
    F = np.asarray(F, dtype=np.int32)
    if F.ndim == 2 and F.shape[1] == 4:
        # Quad normal via Newell / diagonal cross
        c1 = np.cross(V[F[:, 2]] - V[F[:, 0]], V[F[:, 3]] - V[F[:, 1]])
        lens = np.linalg.norm(c1, axis=1)
        areas = 0.5 * lens
        n = c1 / np.maximum(lens[:, None], 1e-15)
        return n, areas
    e1 = V[F[:, 1]] - V[F[:, 0]]
    e2 = V[F[:, 2]] - V[F[:, 0]]
    c = np.cross(e1, e2)
    lens = np.linalg.norm(c, axis=1)
    areas = 0.5 * lens
    n = c / np.maximum(lens[:, None], 1e-15)
    return n, areas


def compute_vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Area-weighted unit vertex normals for triangles or quads."""
    fn, fa = compute_face_normals_areas(V, F)
    wn = fn * fa[:, None]
    vn = np.zeros_like(V, dtype=np.float64)
    for k in range(F.shape[1]):
        np.add.at(vn, F[:, k], wn)
    lens = np.linalg.norm(vn, axis=1, keepdims=True)
    return vn / np.maximum(lens, 1e-15)


def compute_smooth_vertex_normals(V: np.ndarray, F: np.ndarray, iters: int = 2) -> np.ndarray:
    """Area-weighted vertex normals with optional 1-ring Laplacian smoothing to suppress scan micro-noise."""
    vn = compute_vertex_normals(V, F)
    if iters <= 0 or len(F) == 0:
        return vn
    n_v = len(V)
    if F.shape[1] == 4:
        e_list = [F[:, [k, (k + 1) % 4]] for k in range(4)]
    else:
        e_list = [F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]
    edges = np.unique(np.sort(np.vstack(e_list), axis=1), axis=0)
    u, v = edges[:, 0], edges[:, 1]
    deg = np.zeros(n_v, dtype=np.float64)
    np.add.at(deg, u, 1.0)
    np.add.at(deg, v, 1.0)
    deg_safe = np.maximum(deg, 1.0)[:, None]
    for _ in range(iters):
        acc = np.zeros_like(vn)
        np.add.at(acc, u, vn[v])
        np.add.at(acc, v, vn[u])
        vn = 0.5 * vn + 0.5 * (acc / deg_safe)
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-15)
    return vn


def sample_surface_uniform(
    V: np.ndarray,
    F: np.ndarray,
    n_samples: int,
    seed: int = 42,
    *,
    smooth_normals: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Area-uniform random samples (points, normals) from triangle or quad mesh."""
    if F.shape[1] == 4:
        F = quads_to_tris(F)
    fn, fa = compute_face_normals_areas(V, F)
    total = float(fa.sum())
    if total <= 1e-18:
        raise ValueError("mesh has zero surface area")
    cdf = np.cumsum(fa) / total
    cdf[-1] = 1.0
    rng = np.random.default_rng(seed)
    u = rng.random(n_samples)
    fids = np.searchsorted(cdf, u, side="right")
    fids = np.clip(fids, 0, len(F) - 1)
    r1 = np.sqrt(rng.random(n_samples))
    r2 = rng.random(n_samples)
    w0 = 1.0 - r1
    w1 = r1 * (1.0 - r2)
    w2 = r1 * r2
    tris = V[F[fids]]
    pts = w0[:, None] * tris[:, 0] + w1[:, None] * tris[:, 1] + w2[:, None] * tris[:, 2]
    if smooth_normals:
        vn = compute_smooth_vertex_normals(V, F, iters=2)
        tn = vn[F[fids]]
        nrm = w0[:, None] * tn[:, 0] + w1[:, None] * tn[:, 1] + w2[:, None] * tn[:, 2]
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-15)
    else:
        nrm = fn[fids]
    return pts, nrm


def extract_mesh_creases(
    V: np.ndarray,
    F: np.ndarray,
    *,
    quantile: float = 0.80,
    max_points: int = 12000,
    seed: int = 7,
) -> np.ndarray:
    """Extract multi-scale local curvature ridge/valley points from an input triangle mesh.

    Compares smoothed normal mean-curvature at each vertex against its local spatial neighborhood
    so macro anatomical features (eyelids, brows, nose bridge, nostrils, lips, neck, shoulders,
    elbows, waist, knees) are detected alongside fine creases rather than being swamped by razor
    rim cuts or fingertip/toe curvature spikes.
    """
    from scipy.spatial import cKDTree

    n_v = len(V)
    if F.shape[1] == 4:
        F = quads_to_tris(F)
    edges = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    u, v = edges[:, 0], edges[:, 1]
    deg = np.zeros(n_v, dtype=np.float64)
    np.add.at(deg, u, 1.0)
    np.add.at(deg, v, 1.0)
    deg_safe = np.maximum(deg, 1.0)

    # Light smoothing suppresses scan micro-noise without erasing anatomical features
    Vs = V.copy()
    for _ in range(3):
        acc = np.zeros_like(Vs)
        np.add.at(acc, u, Vs[v])
        np.add.at(acc, v, Vs[u])
        Vs = 0.55 * Vs + 0.45 * (acc / deg_safe[:, None])

    acc = np.zeros_like(Vs)
    np.add.at(acc, u, Vs[v])
    np.add.at(acc, v, Vs[u])
    lap = Vs - acc / deg_safe[:, None]
    vn = compute_smooth_vertex_normals(Vs, F, iters=2)
    elen = np.linalg.norm(Vs[u] - Vs[v], axis=1)
    elen_acc = np.zeros(n_v, dtype=np.float64)
    np.add.at(elen_acc, u, elen)
    np.add.at(elen_acc, v, elen)
    mean_h = elen_acc / deg_safe
    curv = np.abs(np.sum(lap * vn, axis=1)) / np.maximum(mean_h, 1e-12)
    c_acc = np.zeros(n_v, dtype=np.float64)
    np.add.at(c_acc, u, curv[v])
    np.add.at(c_acc, v, curv[u])
    curv_s = 0.5 * curv + 0.5 * (c_acc / deg_safe)

    # Subsample up to 24k interior vertices for fast local-neighborhood ridge/valley contrast
    interior = np.flatnonzero(deg >= 4)
    if len(interior) < 80:
        interior = np.arange(n_v)
    rng = np.random.default_rng(seed)
    if len(interior) > 24000:
        cand_idx = rng.choice(interior, size=24000, replace=False)
    else:
        cand_idx = interior
    Vc = Vs[cand_idx]
    cc = curv_s[cand_idx]

    # Local contrast: compare each vertex's curvature against its k=48 spatial neighbors
    k_nb = min(48, max(8, len(Vc) // 20))
    tree = cKDTree(Vc)
    _, nb = tree.query(Vc, k=k_nb, workers=1)
    local_med = np.median(cc[nb], axis=1)
    # Exclude top 1.5% razor rim cuts (e.g. sharp flat back edges) and require local ridge contrast
    hi_cut = float(np.quantile(cc, 0.985))
    floor = float(np.quantile(cc, 0.35))
    ratio = cc / np.maximum(local_med, floor * 0.5 + 1e-12)
    thr_ratio = float(np.quantile(ratio[cc <= hi_cut], quantile)) if np.any(cc <= hi_cut) else 1.35
    keep = (cc <= hi_cut) & (cc >= floor) & (ratio >= max(thr_ratio, 1.25))
    pts = V[cand_idx[keep]]
    if len(pts) < 40:
        pts = V[cand_idx[cc >= float(np.quantile(cc, quantile))]]
    if len(pts) > max_points:
        pts = pts[rng.choice(len(pts), size=max_points, replace=False)]
    return pts


def quad_share_of_obj(path: Path) -> tuple[float, int, int, int]:
    """Return (quad_share, n_quads, n_tris, n_total_faces) for an OBJ file."""
    nq = nt = no = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("f "):
                k = len(line.split()) - 1
                if k == 4:
                    nq += 1
                elif k == 3:
                    nt += 1
                elif k > 4:
                    no += 1
    tot = nq + nt + no
    return (nq / tot if tot > 0 else 0.0), nq, nt, tot


def run_bounded(
    cmd: Sequence[str],
    *,
    timeout_s: int = 900,
    mem_bytes: int = 12_000_000_000,
    nice_val: int = 10,
    cwd: Path | None = None,
) -> tuple[int, str, str, float]:
    """Run a subprocess under nice + prlimit + timeout -s KILL."""
    wrapped = [
        "nice", "-n", str(nice_val),
        "timeout", "-s", "KILL", str(timeout_s),
        "prlimit", f"--as={mem_bytes}",
        *cmd,
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(
        wrapped,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    dt = time.perf_counter() - t0
    return proc.returncode, proc.stdout, proc.stderr, dt


def run_fymesher_bench_score(
    fymesher_bin: Path,
    reference: Path,
    candidate: Path,
    *,
    samples: int = 100_000,
    seed: int = 1,
) -> dict[str, Any]:
    """Invoke `fymesher bench-score` bounded and return parsed JSON."""
    rc, out, err, dt = run_bounded(
        [
            str(fymesher_bin),
            "bench-score",
            str(reference),
            str(candidate),
            "--samples",
            str(samples),
            "--seed",
            str(seed),
            "--json",
        ],
        timeout_s=300,
    )
    if rc != 0:
        return {"error": f"bench-score exit {rc}: {err.strip() or out.strip()}", "wall_s": dt}
    try:
        data = json.loads(out)
        data["bench_score_wall_s"] = dt
        return data
    except json.JSONDecodeError as exc:
        return {"error": f"bench-score bad json: {exc}", "raw": out[:400], "wall_s": dt}
