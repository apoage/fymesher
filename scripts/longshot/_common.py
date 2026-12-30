"""Shared utilities for FYM-R4b long-shot prototypes.

All helpers are deterministic, read inputs read-only, and write only under caller-specified output directories.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d
import trimesh

MEM_LIMIT_BYTES = 12_000_000_000
TIMEOUT_S = 900
EXIT_BUDGET_MISSED = 4  # fymesher's exit code for a written mesh over its face budget (FYM-BH1)

_ELAPSED_RE = re.compile(r"Elapsed \(wall clock\) time \([^)]*\):\s*(\S+)")
_RSS_RE = re.compile(r"Maximum resident set size \(kbytes\):\s*(\d+)")


def parse_elapsed_s(text: str) -> float:
    parts = text.strip().split(":")
    try:
        if len(parts) == 2:
            return int(parts[0]) * 60.0 + float(parts[1])
        if len(parts) == 3:
            return int(parts[0]) * 3600.0 + int(parts[1]) * 60.0 + float(parts[2])
        return float(text)
    except ValueError:
        return math.nan


def parse_time_v(path: Path) -> tuple[float, int | None]:
    try:
        txt = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return math.nan, None
    wall = math.nan
    peak_kb: int | None = None
    for ln in txt.splitlines():
        m = _ELAPSED_RE.search(ln)
        if m:
            wall = parse_elapsed_s(m.group(1))
        m2 = _RSS_RE.search(ln)
        if m2:
            peak_kb = int(m2.group(1))
    return wall, peak_kb


def run_fymesher(
    fymesher_bin: str | Path,
    args: list[str],
    *,
    time_file: Path | None = None,
    timeout_s: int = TIMEOUT_S,
    mem_bytes: int = MEM_LIMIT_BYTES,
) -> dict[str, Any]:
    """Run `fymesher` under `timeout -s KILL` + `prlimit --as` (+ `/usr/bin/time -v` if time_file given)."""
    cmd = ["timeout", "-s", "KILL", str(int(timeout_s))]
    if time_file is not None:
        time_file.parent.mkdir(parents=True, exist_ok=True)
        cmd += ["/usr/bin/time", "-v", "-o", str(time_file)]
    cmd += ["prlimit", f"--as={int(mem_bytes)}", str(fymesher_bin), *args]
    t0 = time.monotonic()
    proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True)
    elapsed = time.monotonic() - t0
    wall_s, peak_kb = (parse_time_v(time_file) if time_file is not None else (elapsed, None))
    if not math.isfinite(wall_s):
        wall_s = elapsed
    # FYM-BH1 / BH1v: exit 4 = the mesh WAS written, over its face budget (the report's `budget_missed` says so). The
    # families pick their candidate on `rc == 0`, so a written-over-budget run is reported as rc 0 with the miss kept
    # in `budget_missed` / `cli_rc` (a run that wrote nothing still fails on its own rc).
    budget_missed = proc.returncode == EXIT_BUDGET_MISSED
    return {
        "rc": 0 if budget_missed else proc.returncode,
        "cli_rc": proc.returncode,
        "budget_missed": budget_missed,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "wall_s": wall_s,
        "peak_kb": peak_kb,
        "cmd": cmd,
    }


def weld_exact_ordered(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact-duplicate vertex weld in face-traversal first-appearance order (matches tobj::load_obj + TriMesh::weld(0.0))."""
    V = np.ascontiguousarray(V, dtype=np.float64)
    F = np.ascontiguousarray(F, dtype=np.int64)
    # Canonicalize -0.0 to +0.0 so bit equality matches fymesher::mesh::weld_map_exact.
    V_canon = np.where(V == 0.0, 0.0, V)
    nv = len(V_canon)
    if nv == 0 or len(F) == 0:
        return V_canon, F.astype(np.int32)
    # View each row of 3 float64 as 24 raw bytes for exact bitwise grouping.
    raw = V_canon.view(np.dtype((np.void, 24))).ravel()
    _, first_idx, inv = np.unique(raw, return_index=True, return_inverse=True)
    tmp_F = inv[F]
    valid = (tmp_F[:, 0] != tmp_F[:, 1]) & (tmp_F[:, 1] != tmp_F[:, 2]) & (tmp_F[:, 0] != tmp_F[:, 2])
    tmp_F = tmp_F[valid]
    if len(tmp_F) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int32)
    # Reorder surviving unique vertices by first appearance in F so tobj::load_obj preserves exact 0..nv-1 indices!
    flat = tmp_F.ravel()
    _, first_in_f = np.unique(flat, return_index=True)
    order_u = flat[np.sort(first_in_f)]
    u_to_final = np.empty(len(first_idx), dtype=np.int32)
    u_to_final[order_u] = np.arange(len(order_u), dtype=np.int32)
    new_V = V_canon[first_idx[order_u]]
    new_F = u_to_final[tmp_F]
    return np.ascontiguousarray(new_V, dtype=np.float64), np.ascontiguousarray(new_F, dtype=np.int32)


def load_welded_mesh(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load .obj/.glb/.gltf via trimesh (applying scene transforms) and exact-weld vertices."""
    tm = trimesh.load(str(path), force="mesh", process=False)
    if isinstance(tm, trimesh.Scene):
        tm = tm.to_mesh()
    return weld_exact_ordered(np.asarray(tm.vertices, dtype=np.float64), np.asarray(tm.faces, dtype=np.int64))


def write_obj(path: str | Path, V: np.ndarray, F: np.ndarray) -> Path:
    """Fast deterministic OBJ writer (1-based indices, high precision)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    with p.open("w", encoding="utf-8") as fh:
        # Format in chunks for speed and bounded memory
        v_lines = [f"v {x:.9g} {y:.9g} {z:.9g}\n" for x, y, z in V]
        fh.writelines(v_lines)
        f_lines = [f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in F]
        fh.writelines(f_lines)
    return p


def mesh_bbox_diag(V: np.ndarray) -> float:
    if len(V) == 0:
        return 0.0
    lo = V.min(axis=0)
    hi = V.max(axis=0)
    return float(np.linalg.norm(hi - lo))


def face_normals_and_areas(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v0 = V[F[:, 0]]
    v1 = V[F[:, 1]]
    v2 = V[F[:, 2]]
    cr = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(cr, axis=1)
    areas = 0.5 * norms
    safe = np.where(norms > 1e-30, norms, 1.0)
    unit_n = cr / safe[:, None]
    return unit_n, areas


def build_o3d_scene(V: np.ndarray, F: np.ndarray) -> o3d.t.geometry.RaycastingScene:
    scene = o3d.t.geometry.RaycastingScene()
    v32 = np.ascontiguousarray(V, dtype=np.float32)
    f32 = np.ascontiguousarray(F, dtype=np.uint32)
    scene.add_triangles(o3d.core.Tensor(v32), o3d.core.Tensor(f32))
    return scene


def project_points(
    pts: np.ndarray,
    scene: o3d.t.geometry.RaycastingScene,
    max_move: float | None = None,
) -> np.ndarray:
    """Closest point on `scene` for each point in `pts` (clamped by `max_move` if given)."""
    q = o3d.core.Tensor(np.ascontiguousarray(pts, dtype=np.float32))
    ans = scene.compute_closest_points(q)
    cp = ans["points"].numpy().astype(np.float64)
    if max_move is not None and max_move > 0:
        delta = cp - pts
        dist = np.linalg.norm(delta, axis=1)
        over = dist > max_move
        if np.any(over):
            cp[over] = pts[over] + delta[over] * (max_move / dist[over, None])
    return cp


def fibonacci_sphere(n: int) -> np.ndarray:
    """Deterministic unit directions evenly distributed on the unit sphere."""
    idx = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n)
    theta = math.pi * (1.0 + 5.0 ** 0.5) * idx
    x = np.sin(phi) * np.cos(theta)
    y = np.sin(phi) * np.sin(theta)
    z = np.cos(phi)
    dirs = np.stack([x, y, z], axis=1)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    return dirs


def camera_basis(view_dir: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orthonormal basis (right, up, forward_from_origin_to_cam) for orthographic view `view_dir`."""
    d = np.asarray(view_dir, dtype=np.float64)
    d = d / max(np.linalg.norm(d), 1e-12)
    ref = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    right = np.cross(ref, d)
    right /= np.linalg.norm(right)
    up = np.cross(d, right)
    up /= np.linalg.norm(up)
    return right, up, d


def render_ortho_views(
    V: np.ndarray,
    F: np.ndarray,
    dirs: np.ndarray,
    res: int = 256,
    scene: o3d.t.geometry.RaycastingScene | None = None,
    bounds: tuple[np.ndarray, float] | None = None,
) -> list[dict[str, np.ndarray]]:
    """Cast orthographic rays from `dirs` through a square frame covering the mesh.

    Returns per-view dict with:
      - `prim_id`: (res, res) int32 face index (-1 for miss)
      - `t_hit`: (res, res) float32 ray distance (inf for miss)
      - `normal`: (res, res, 3) float32 hit face normal
      - `mask`: (res, res) bool silhouette mask
    """
    if scene is None:
        scene = build_o3d_scene(V, F)
    if bounds is None:
        lo, hi = V.min(axis=0), V.max(axis=0)
        center = 0.5 * (lo + hi)
        radius = 0.5 * float(np.linalg.norm(hi - lo)) * 1.08
    else:
        center, radius = bounds
    if radius <= 0.0:
        radius = 1.0
    coords = np.linspace(-radius, radius, res, dtype=np.float32)
    uu, vv = np.meshgrid(coords, coords)
    uu_flat = uu.ravel()
    vv_flat = vv.ravel()
    n_pix = res * res
    invalid_id = o3d.t.geometry.RaycastingScene.INVALID_ID

    out = []
    for d in dirs:
        right, up, fwd = camera_basis(d)
        r32 = right.astype(np.float32)
        u32 = up.astype(np.float32)
        f32 = fwd.astype(np.float32)
        c32 = center.astype(np.float32)
        # Ray origin on plane `center + 2*radius * fwd`, shooting along `-fwd`
        origins = (
            c32[None, :]
            + (2.0 * radius) * f32[None, :]
            + uu_flat[:, None] * r32[None, :]
            + vv_flat[:, None] * u32[None, :]
        )
        ray_dirs = np.broadcast_to(-f32[None, :], (n_pix, 3))
        rays = np.ascontiguousarray(np.concatenate([origins, ray_dirs], axis=1), dtype=np.float32)
        ans = scene.cast_rays(o3d.core.Tensor(rays))
        pid_u = ans["primitive_ids"].numpy().reshape(res, res)
        mask = pid_u != invalid_id
        pid = np.where(mask, pid_u.astype(np.int32), -1)
        t_hit = ans["t_hit"].numpy().reshape(res, res)
        normals = ans["primitive_normals"].numpy().reshape(res, res, 3)
        out.append({"prim_id": pid, "t_hit": t_hit, "normal": normals, "mask": mask, "dir": d})
    return out


def compute_visibility_scores(
    fymesher_bin: str | Path,
    mesh_path: str | Path,
    tmp_dir: Path,
    dirs: int = 64,
) -> np.ndarray:
    """Run `fymesher visibility --scores` and return (F,) float32 scores."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    sc_path = tmp_dir / "vis_scores.json"
    if sc_path.exists():
        sc_path.unlink()
    res = run_fymesher(
        fymesher_bin,
        ["visibility", str(mesh_path), "--dirs", str(dirs), "--scores", str(sc_path)],
    )
    if res["rc"] != 0:
        raise RuntimeError(f"fymesher visibility failed ({res['rc']}): {res['stderr'].strip()}")
    doc = json.loads(sc_path.read_text(encoding="utf-8"))
    return np.asarray(doc["score"], dtype=np.float32)


def decimate_with_weights(
    fymesher_bin: str | Path,
    V: np.ndarray,
    F: np.ndarray,
    target_faces: int,
    out_mesh: Path,
    work_dir: Path,
    *,
    face_weights: np.ndarray | None = None,
    locked: np.ndarray | None = None,
    crease_edges: list[list[int]] | np.ndarray | None = None,
    crease_deg: float = 35.0,
    crease_weight: float = 100.0,
    time_file: Path | None = None,
) -> dict[str, Any]:
    """Write welded OBJ + weights JSON under `work_dir` and run `fymesher decimate --weights`."""
    work_dir.mkdir(parents=True, exist_ok=True)
    in_obj = write_obj(work_dir / "welded_in.obj", V, F)
    w_obj: dict[str, Any] = {}
    if face_weights is not None:
        fw = np.asarray(face_weights, dtype=np.float64)
        fw = np.where(np.isfinite(fw) & (fw >= 0.0), fw, 0.0)
        w_obj["face_weights"] = [float(x) for x in fw]
    if locked is not None:
        w_obj["locked"] = [bool(x) for x in locked]
    if crease_edges is not None:
        w_obj["crease_edges"] = [[int(e[0]), int(e[1])] for e in crease_edges]
    w_path = work_dir / "weights.json"
    w_path.write_text(json.dumps(w_obj), encoding="utf-8")
    args = [
        "decimate",
        str(in_obj),
        "-o",
        str(out_mesh),
        "--target-faces",
        str(int(target_faces)),
        "--crease-deg",
        f"{crease_deg:.6g}",
        "--crease-weight",
        f"{crease_weight:.6g}",
        "--weights",
        str(w_path),
    ]
    return run_fymesher(fymesher_bin, args, time_file=time_file)


def bench_score_mesh(
    fymesher_bin: str | Path,
    ref_mesh: str | Path,
    cand_mesh: str | Path,
    samples: int = 100_000,
) -> dict[str, Any]:
    """Run `fymesher bench-score` and return parsed JSON."""
    res = run_fymesher(
        fymesher_bin,
        ["bench-score", str(ref_mesh), str(cand_mesh), "--samples", str(int(samples)), "--json"],
    )
    if res["rc"] != 0:
        raise RuntimeError(f"bench-score failed ({res['rc']}): {res['stderr'].strip()}")
    return json.loads(res["stdout"])
