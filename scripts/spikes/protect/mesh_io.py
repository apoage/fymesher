"""Mesh I/O, exact-weld index alignment with `fymesher`, CLI wrappers, guarded snapping, and exact half-mirroring."""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

REPO_ROOT = Path(__file__).resolve().parents[3]
STRUCT_DIR = REPO_ROOT / "scripts/spikes/structure"
if str(STRUCT_DIR) not in sys.path:
    sys.path.insert(0, str(STRUCT_DIR))

PRLIMIT_BYTES = 12_000_000_000
DEFAULT_TIMEOUT_S = 900


def find_fymesher_bin(explicit: str | Path | None = None) -> Path:
    """Locate the `fymesher` CLI binary (prefer explicit arg, $FYMESHER_BIN, $TMPDIR/fymesher)."""
    cands: list[Path] = []
    if explicit:
        cands.append(Path(explicit))
    env_bin = os.environ.get("FYMESHER_BIN")
    if env_bin:
        cands.append(Path(env_bin))
    tmpdir = os.environ.get("TMPDIR")
    if tmpdir:
        cands.append(Path(tmpdir) / "fymesher")
    cands.append(Path.home() / ".cache/orch-target/fymesher-shared/release/fymesher")
    cands.append(REPO_ROOT / "target/release/fymesher")
    for c in cands:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    raise FileNotFoundError(f"fymesher binary not found in {[str(c) for c in cands]}")


def run_bounded(
    cmd: list[str],
    *,
    timeout_s: int = DEFAULT_TIMEOUT_S,
    mem_bytes: int = PRLIMIT_BYTES,
    nice: int = 10,
) -> dict[str, Any]:
    """Run a subprocess under `nice`, `timeout -s KILL`, and `prlimit --as`."""
    full_cmd = [
        "nice", "-n", str(int(nice)),
        "timeout", "-s", "KILL", str(int(timeout_s)),
        "prlimit", f"--as={int(mem_bytes)}",
        *cmd,
    ]
    t0 = time.monotonic()
    p = subprocess.run(full_cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True)
    return {
        "rc": p.returncode,
        "stdout": p.stdout,
        "stderr": p.stderr,
        "wall_s": round(time.monotonic() - t0, 4),
        "cmd": full_cmd,
    }


def parse_obj_fast(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Fast OBJ reader for triangulated meshes (preserves exact vertex and face order)."""
    vs: list[tuple[float, float, float]] = []
    fs: list[tuple[int, int, int]] = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("v "):
                t = line.split()
                if len(t) >= 4:
                    vs.append((float(t[1]), float(t[2]), float(t[3])))
            elif line.startswith("f "):
                t = line.split()[1:]
                if len(t) < 3:
                    continue
                nv = len(vs)
                idx = []
                for tok in t:
                    vi = int(tok.split("/")[0])
                    idx.append(vi - 1 if vi > 0 else nv + vi)
                for k in range(1, len(idx) - 1):
                    fs.append((idx[0], idx[k], idx[k + 1]))
    V = np.asarray(vs, dtype=np.float64) if vs else np.zeros((0, 3), dtype=np.float64)
    F = np.asarray(fs, dtype=np.int64) if fs else np.zeros((0, 3), dtype=np.int64)
    return V, F


def write_obj_fast(path: str | Path, V: np.ndarray, F: np.ndarray) -> Path:
    """Deterministic OBJ writer with high-precision f64 coordinates (exact round-trip)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    with p.open("w", encoding="utf-8") as fh:
        fh.writelines(f"v {x:.12g} {y:.12g} {z:.12g}\n" for x, y, z in V)
        fh.writelines(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in F)
    return p


def weld_exact_ordered(
    V: np.ndarray,
    F: np.ndarray,
    face_extra: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Exact-duplicate vertex weld in face-traversal first-appearance order.

    Matches `tobj::load_obj` + `TriMesh::weld(0.0)` in `fymesher decimate` so vertex and face
    indices written to OBJ match `fymesher`'s internal `0..nv-1` and `0..nf-1` indices 1:1.
    """
    V = np.ascontiguousarray(V, dtype=np.float64)
    F = np.ascontiguousarray(F, dtype=np.int64)
    if len(V) == 0 or len(F) == 0:
        ex = None if face_extra is None else face_extra[:0]
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64), ex

    V_canon = np.where(V == 0.0, 0.0, V)
    raw = V_canon.view(np.dtype((np.void, 24))).ravel()
    _, first_idx, inv = np.unique(raw, return_index=True, return_inverse=True)
    tmp_F = inv[F]
    valid = (tmp_F[:, 0] != tmp_F[:, 1]) & (tmp_F[:, 1] != tmp_F[:, 2]) & (tmp_F[:, 2] != tmp_F[:, 0])
    tmp_F = tmp_F[valid]
    ex_out = face_extra[valid] if face_extra is not None else None
    if len(tmp_F) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64), ex_out

    flat = tmp_F.ravel()
    _, first_in_f = np.unique(flat, return_index=True)
    order_u = flat[np.sort(first_in_f)]
    u_to_final = np.empty(len(first_idx), dtype=np.int64)
    u_to_final[order_u] = np.arange(len(order_u), dtype=np.int64)
    new_V = np.ascontiguousarray(V_canon[first_idx[order_u]], dtype=np.float64)
    new_F = np.ascontiguousarray(u_to_final[tmp_F], dtype=np.int64)
    return new_V, new_F, ex_out


def load_mesh_and_visibility(
    cli: Path,
    mesh_path: str | Path,
    work_dir: Path,
    *,
    vis_dirs: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Load any mesh (.obj/.glb/.gltf) via `fymesher visibility` for exact loader + ear-clipping + visibility parity."""
    work_dir.mkdir(parents=True, exist_ok=True)
    welded_obj = work_dir / "vis_welded.obj"
    scores_json = work_dir / "vis_scores.json"
    for p in (welded_obj, scores_json):
        if p.exists():
            p.unlink()
    res = run_bounded([
        str(cli), "visibility", str(mesh_path),
        "--dirs", str(int(vis_dirs)),
        "--weld", "0",
        "--scores", str(scores_json),
        "-o", str(welded_obj),
    ])
    if res["rc"] != 0 or not welded_obj.is_file():
        raise RuntimeError(f"fymesher visibility failed (rc={res['rc']}): {res['stderr'].strip()[:300]}")
    vis_doc = json.loads(scores_json.read_text(encoding="utf-8"))
    vis_scores = np.asarray(vis_doc["score"], dtype=np.float32)
    V_raw, F_raw = parse_obj_fast(welded_obj)
    if len(vis_scores) != len(F_raw):
        vis_scores = np.ones(len(F_raw), dtype=np.float32)
    V, F, vis = weld_exact_ordered(V_raw, F_raw, vis_scores)
    assert vis is not None
    # Note: OBJ round-trip at %.12g keeps exact duplicate order identical when re-read by fymesher
    return V, F, vis, vis_doc


def run_fymesher_decimate(
    cli: Path,
    V: np.ndarray,
    F: np.ndarray,
    target_faces: int,
    out_path: Path,
    work_dir: Path,
    *,
    face_weights: np.ndarray | None = None,
    locked: np.ndarray | None = None,
    crease_edges: list[list[int]] | np.ndarray | None = None,
    crease_deg: float = 60.0,
    crease_weight: float = 10.0,
    timeout_s: int = DEFAULT_TIMEOUT_S,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Write exact-ordered OBJ + weights JSON, invoke `fymesher decimate --weights`, and load output (V, F)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    in_obj = work_dir / "dec_in.obj"
    w_json = work_dir / "dec_weights.json"
    out_obj = work_dir / "dec_out.obj"
    for p in (in_obj, w_json, out_obj):
        if p.exists():
            p.unlink()

    # Guarantee exact-ordered weld and validate lengths
    nv, nf = len(V), len(F)
    if nf <= max(4, int(target_faces)):
        write_obj_fast(out_path, V, F)
        return V.copy(), F.copy(), {"rc": 0, "skipped": True, "faces_in": nf, "faces_out": nf}

    write_obj_fast(in_obj, V, F)
    # Re-parse the written OBJ to guarantee that text round-trip didn't merge two distinct vertices
    V_rt, F_rt = parse_obj_fast(in_obj)
    if len(V_rt) == nv and len(F_rt) == nf:
        # Check whether fymesher's exact weld would collapse any pair after %.12g formatting
        V_chk, F_chk, _ = weld_exact_ordered(V_rt, F_rt)
        if len(V_chk) != nv or len(F_chk) != nf:
            # Extremely rare float round-trip collision -> drop vertex/face weights to stay safe or remap
            face_weights = None
            locked = None
            crease_edges = None

    payload: dict[str, Any] = {}
    if face_weights is not None:
        fw = np.asarray(face_weights, dtype=np.float32)
        fw = np.where(np.isfinite(fw) & (fw >= 0.0), fw, 1.0)
        if len(fw) == nf:
            payload["face_weights"] = [round(float(x), 6) for x in fw]
    if locked is not None:
        lk = np.asarray(locked, dtype=bool)
        if len(lk) == nv and bool(lk.any()):
            payload["locked"] = [bool(x) for x in lk]
    if crease_edges is not None:
        ce_clean = []
        seen_e: set[tuple[int, int]] = set()
        for e in crease_edges:
            u, v = int(e[0]), int(e[1])
            if 0 <= u < nv and 0 <= v < nv and u != v:
                k = (u, v) if u < v else (v, u)
                if k not in seen_e:
                    seen_e.add(k)
                    ce_clean.append([k[0], k[1]])
        payload["crease_edges"] = ce_clean

    cmd = [
        str(cli), "decimate", str(in_obj),
        "-o", str(out_obj),
        "--target-faces", str(max(4, int(target_faces))),
        "--crease-deg", f"{float(crease_deg):.4f}",
        "--crease-weight", f"{float(crease_weight):.4f}",
    ]
    if payload:
        w_json.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        cmd += ["--weights", str(w_json)]

    res = run_bounded(cmd, timeout_s=timeout_s)
    if res["rc"] != 0 or not out_obj.is_file():
        raise RuntimeError(f"fymesher decimate failed (rc={res['rc']}): {res['stderr'].strip()[:300]}")
    meta = json.loads(res["stdout"])
    meta["wall_s"] = res["wall_s"]
    V_out, F_out = parse_obj_fast(out_obj)
    if out_path != out_obj:
        write_obj_fast(out_path, V_out, F_out)
    return V_out, F_out, meta


def run_fymesher_recipe(
    cli: Path,
    recipe_path: str | Path,
    input_path: str | Path,
    budget: int,
    out_obj: Path,
    work_dir: Path,
    *,
    timeout_s: int = DEFAULT_TIMEOUT_S,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run a router recipe (e.g. `recipes/game/qem_zero_crease.json`) and save as OBJ."""
    work_dir.mkdir(parents=True, exist_ok=True)
    run_dir = work_dir / "recipe_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(cli), "run", str(recipe_path), str(input_path),
        "-o", str(run_dir),
        "--set", f"budget.tris={max(4, int(budget))}",
        "--save", "surface=out_surface.obj",
    ]
    res = run_bounded(cmd, timeout_s=timeout_s)
    if res["rc"] != 0:
        raise RuntimeError(f"fymesher run {recipe_path} failed (rc={res['rc']}): {res['stderr'].strip()[:300]}")
    surf = run_dir / "out_surface.obj"
    if not surf.is_file():
        raise RuntimeError(f"fymesher run did not produce {surf}")
    V_out, F_out = parse_obj_fast(surf)
    write_obj_fast(out_obj, V_out, F_out)
    meta = json.loads(res["stdout"]) if res["stdout"].strip().startswith("{") else {}
    meta["wall_s"] = res["wall_s"]
    return V_out, F_out, meta


def run_bench_score(
    cli: Path,
    ref_path: str | Path,
    cand_path: str | Path,
    *,
    samples: int = 200_000,
    seed: int = 1,
    design_path: str | Path | None = None,
    timeout_s: int = DEFAULT_TIMEOUT_S,
) -> dict[str, Any]:
    """Run `fymesher bench-score` and return parsed JSON."""
    cmd = [
        str(cli), "bench-score", str(ref_path), str(cand_path),
        "--samples", str(int(samples)),
        "--seed", str(int(seed)),
        "--json",
    ]
    if design_path is not None:
        cmd += ["--design", str(design_path)]
    res = run_bounded(cmd, timeout_s=timeout_s)
    if res["rc"] != 0:
        return {"ok": False, "rc": res["rc"], "error": res["stderr"].strip()[:300], "wall_s": res["wall_s"]}
    doc = json.loads(res["stdout"])
    doc["ok"] = True
    doc["score_wall_s"] = res["wall_s"]
    return doc


# ---------------------------------------------------------------- geometry & topology helpers

def face_normals_areas(V: np.ndarray, F: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(F) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=np.float64)
    v0 = V[F[:, 0]]
    v1 = V[F[:, 1]]
    v2 = V[F[:, 2]]
    cr = np.cross(v1 - v0, v2 - v0)
    nrm = np.linalg.norm(cr, axis=1)
    area = 0.5 * nrm
    safe = np.where(nrm > 1e-30, nrm, 1.0)
    return cr / safe[:, None], area


def bbox_diag(V: np.ndarray) -> float:
    if len(V) == 0:
        return 0.0
    return float(np.linalg.norm(V.max(axis=0) - V.min(axis=0)))


def median_edge_len(V: np.ndarray, F: np.ndarray) -> float:
    if len(F) == 0:
        return 0.0
    l0 = np.linalg.norm(V[F[:, 1]] - V[F[:, 0]], axis=1)
    l1 = np.linalg.norm(V[F[:, 2]] - V[F[:, 1]], axis=1)
    l2 = np.linalg.norm(V[F[:, 0]] - V[F[:, 2]], axis=1)
    return float(np.median(np.concatenate([l0, l1, l2])))


def build_edge_adjacency(F: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return unique undirected edges, interior face pairs (fa, fb, edge_idx), and boundary edges.

    Returns:
      - E_uniq: (M, 2) sorted vertex pairs (u < v)
      - fa, fb: (K,) pairs of face indices sharing manifold interior edges
      - int_edges: (K, 2) vertex pairs for manifold interior edges
      - bnd_edges: (B, 2) vertex pairs for degree-1 open boundary edges
    """
    nf = len(F)
    if nf == 0:
        z2 = np.zeros((0, 2), dtype=np.int64)
        z1 = np.zeros(0, dtype=np.int64)
        return z2, z1, z1, z2, z2
    e_raw = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=0)
    f_raw = np.tile(np.arange(nf, dtype=np.int64), 3)
    e_s = np.sort(e_raw, axis=1)
    # Sort lexicographically via 64-bit packed key
    nv_stride = int(F.max()) + 1
    keys = e_s[:, 0] * nv_stride + e_s[:, 1]
    order = np.argsort(keys, kind="mergesort")
    ks = keys[order]
    fs = f_raw[order]
    es = e_s[order]

    # Run-length encode sorted keys
    change = np.empty(len(ks) + 1, dtype=bool)
    change[0] = True
    change[-1] = True
    change[1:-1] = ks[1:] != ks[:-1]
    starts = np.nonzero(change[:-1])[0]
    ends = np.nonzero(change[1:])[0] + 1
    counts = ends - starts

    E_uniq = es[starts]
    is_int = counts == 2
    s_int = starts[is_int]
    fa = fs[s_int]
    fb = fs[s_int + 1]
    int_edges = es[s_int]

    is_bnd = counts == 1
    bnd_edges = es[starts[is_bnd]]
    return E_uniq, fa, fb, int_edges, bnd_edges


def vertex_face_lists(nv: int, F: np.ndarray) -> list[list[int]]:
    vf: list[list[int]] = [[] for _ in range(nv)]
    for fi, (a, b, c) in enumerate(F):
        vf[int(a)].append(fi)
        vf[int(b)].append(fi)
        vf[int(c)].append(fi)
    return vf


def connected_face_components(nv: int, F: np.ndarray) -> tuple[int, np.ndarray]:
    """Vertex-connected components -> (n_components, face_comp_id)."""
    if len(F) == 0:
        return 0, np.zeros(0, dtype=np.int64)
    e0 = np.concatenate([F[:, 0], F[:, 1], F[:, 2]])
    e1 = np.concatenate([F[:, 1], F[:, 2], F[:, 0]])
    G = coo_matrix((np.ones(len(e0), dtype=np.int8), (e0, e1)), shape=(nv, nv))
    nc, vlab = connected_components(G, directed=False)
    return int(nc), vlab[F[:, 0]].astype(np.int64)


def total_mean_curvature_integral(V: np.ndarray, F: np.ndarray, face_mask: np.ndarray | None = None) -> float:
    """Discrete total absolute mean curvature integral `sum |theta_e| * len_e` over interior edges."""
    if len(F) == 0:
        return 0.0
    fn, _ = face_normals_areas(V, F)
    _, fa, fb, ie, _ = build_edge_adjacency(F)
    if len(fa) == 0:
        return 0.0
    if face_mask is not None:
        m = face_mask[fa] & face_mask[fb]
        fa, fb, ie = fa[m], fb[m], ie[m]
    if len(fa) == 0:
        return 0.0
    dots = np.clip(np.einsum("ij,ij->i", fn[fa], fn[fb]), -1.0, 1.0)
    ang = np.arccos(dots)
    elen = np.linalg.norm(V[ie[:, 1]] - V[ie[:, 0]], axis=1)
    return float(np.sum(ang * elen))


def guarded_vertex_snap(
    V: np.ndarray,
    F: np.ndarray,
    targets: dict[int, np.ndarray],
    max_shift: float,
    *,
    min_normal_cos: float = 0.35,
    vf: list[list[int]] | None = None,
) -> tuple[np.ndarray, int, int]:
    """Apply vertex position snaps with strict flip / degeneracy / max-shift guards.

    Returns (V_new, n_accepted, n_rejected). Never flips or collapses any incident triangle.
    """
    V_new = V.copy()
    if not targets or len(F) == 0:
        return V_new, 0, 0
    if vf is None:
        vf = vertex_face_lists(len(V), F)
    accepted = 0
    rejected = 0
    for vi, tgt in sorted(targets.items()):
        p_old = V_new[vi]
        delta = tgt - p_old
        d = float(np.linalg.norm(delta))
        if d <= 1e-14:
            continue
        if d > max_shift:
            # Try clamping? No — reject shifts larger than max_shift so wrong associations never warp geometry
            rejected += 1
            continue
        fids = vf[vi]
        if not fids:
            V_new[vi] = tgt
            accepted += 1
            continue
        # Test full step, then 0.5 backoff if needed
        placed = False
        for alpha in (1.0, 0.5):
            cand = p_old + alpha * delta
            ok = True
            for fi in fids:
                i0, i1, i2 = int(F[fi, 0]), int(F[fi, 1]), int(F[fi, 2])
                a0, b0, c0 = V_new[i0], V_new[i1], V_new[i2]
                old_cr = np.cross(b0 - a0, c0 - a0)
                lo = float(np.linalg.norm(old_cr))
                a1 = cand if i0 == vi else a0
                b1 = cand if i1 == vi else b0
                c1 = cand if i2 == vi else c0
                new_cr = np.cross(b1 - a1, c1 - a1)
                ln = float(np.linalg.norm(new_cr))
                if ln <= 1e-12 * max(lo, 1e-18) or ln == 0.0:
                    ok = False
                    break
                if lo > 1e-18 and float(np.dot(old_cr, new_cr)) < min_normal_cos * lo * ln:
                    ok = False
                    break
            if ok:
                V_new[vi] = cand
                accepted += 1
                placed = True
                break
        if not placed:
            rejected += 1
    return V_new, accepted, rejected


# ---------------------------------------------------------------- exact half-space clip & mirror (policy d)

def clip_mesh_halfspace(
    V: np.ndarray,
    F: np.ndarray,
    p0: np.ndarray,
    normal: np.ndarray,
    eps_snap: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Clip triangle mesh (V, F) to half-space `(x - p0) . normal >= 0` with exact manifold seam vertices.

    Returns:
      - V_half: (Nv_h, 3) float64 vertices
      - F_half: (Nf_h, 3) int64 triangles
      - seam_mask: (Nv_h,) bool mask of vertices lying exactly on the symmetry plane `s == 0`
    """
    p0 = np.asarray(p0, dtype=np.float64)
    n = np.asarray(normal, dtype=np.float64)
    n = n / max(float(np.linalg.norm(n)), 1e-12)
    diag = bbox_diag(V)
    if eps_snap is None:
        eps_snap = 3e-4 * max(diag, 1e-9)

    s = (V - p0) @ n
    # Snap vertices within eps_snap to exactly s=0 to avoid micro-slivers at the plane
    V_work = V.copy()
    on_plane = np.abs(s) <= eps_snap
    V_work[on_plane] = V_work[on_plane] - np.outer(s[on_plane], n)
    s[on_plane] = 0.0

    # Classify triangles
    s0, s1, s2 = s[F[:, 0]], s[F[:, 1]], s[F[:, 2]]
    all_pos = (s0 >= 0.0) & (s1 >= 0.0) & (s2 >= 0.0)
    all_zero = (s0 == 0.0) & (s1 == 0.0) & (s2 == 0.0)
    all_neg = (s0 <= 0.0) & (s1 <= 0.0) & (s2 <= 0.0)
    straddle = (~all_pos) & (~all_neg)

    new_verts: list[np.ndarray] = [V_work]
    edge_vmap: dict[tuple[int, int], int] = {}
    next_vid = len(V_work)

    def interp_edge(u: int, v: int) -> int:
        nonlocal next_vid
        key = (u, v) if u < v else (v, u)
        hit = edge_vmap.get(key)
        if hit is not None:
            return hit
        su, sv = float(s[u]), float(s[v])
        denom = su - sv
        t = 0.5 if abs(denom) < 1e-15 else su / denom
        t = min(max(t, 0.0), 1.0)
        pt = V_work[u] + t * (V_work[v] - V_work[u])
        # Project exactly onto plane
        pt = pt - float((pt - p0) @ n) * n
        vid = next_vid
        next_vid += 1
        edge_vmap[key] = vid
        new_verts.append(pt.reshape(1, 3))
        return vid

    # Keep strictly positive-side faces (skip faces lying completely in the mirror plane to avoid double-sided z-fighting)
    keep_f: list[tuple[int, int, int]] = []
    pos_idx = np.nonzero(all_pos & (~all_zero))[0]
    for fi in pos_idx:
        keep_f.append((int(F[fi, 0]), int(F[fi, 1]), int(F[fi, 2])))

    str_idx = np.nonzero(straddle)[0]
    for fi in str_idx:
        verts = [int(F[fi, 0]), int(F[fi, 1]), int(F[fi, 2])]
        ss = [float(s[verts[0]]), float(s[verts[1]]), float(s[verts[2]])]
        # Rotate cyclic order so positive vertices come first (preserve winding!)
        pos_flags = [val > 0.0 for val in ss]
        n_pos = sum(pos_flags)
        n_neg = sum(val < 0.0 for val in ss)
        if n_pos == 1 and n_neg == 1:
            # One pos, one zero, one neg -> 1 triangle (pos, zero, mid) keeping cyclic order
            ip = pos_flags.index(True)
            v0, v1, v2 = verts[ip], verts[(ip + 1) % 3], verts[(ip + 2) % 3]
            if s[v1] == 0.0:
                vm = interp_edge(v0, v2)
                keep_f.append((v0, v1, vm))
            else:
                vm = interp_edge(v0, v1)
                keep_f.append((v0, vm, v2))
        elif n_pos == 1 and n_neg == 2:
            ip = pos_flags.index(True)
            v0, v1, v2 = verts[ip], verts[(ip + 1) % 3], verts[(ip + 2) % 3]
            m01 = interp_edge(v0, v1)
            m02 = interp_edge(v0, v2)
            keep_f.append((v0, m01, m02))
        elif n_pos == 2 and n_neg == 1:
            in_idx = [val < 0.0 for val in ss].index(True)
            v_neg = verts[in_idx]
            v_a = verts[(in_idx + 1) % 3]
            v_b = verts[(in_idx + 2) % 3]
            # Original cyclic order: (v_neg, v_a, v_b). Positive quad is (m_na, v_a, v_b, m_nb).
            m_na = interp_edge(v_neg, v_a)
            m_nb = interp_edge(v_neg, v_b)
            # Split quad along shorter diagonal
            pa, pb = V_work[v_a], V_work[v_b]
            p_na = new_verts[m_na - len(V_work) + 1][0]
            p_nb = new_verts[m_nb - len(V_work) + 1][0]
            if float(np.linalg.norm(pa - p_nb)) <= float(np.linalg.norm(pb - p_na)):
                keep_f.append((m_na, v_a, m_nb))
                keep_f.append((v_a, v_b, m_nb))
            else:
                keep_f.append((m_na, v_a, v_b))
                keep_f.append((m_na, v_b, m_nb))

    V_all = np.vstack(new_verts) if len(new_verts) > 1 else V_work
    F_all = np.asarray(keep_f, dtype=np.int64) if keep_f else np.zeros((0, 3), dtype=np.int64)
    V_h, F_h, _ = weld_exact_ordered(V_all, F_all)
    if len(V_h) == 0:
        return V_h, F_h, np.zeros(0, dtype=bool)
    sh = np.abs((V_h - p0) @ n)
    seam_mask = sh <= max(1e-7 * max(diag, 1.0), 0.5 * eps_snap)
    # Snap seam vertices exactly onto plane
    V_h[seam_mask] = V_h[seam_mask] - np.outer(((V_h[seam_mask] - p0) @ n), n)
    return V_h, F_h, seam_mask


def mirror_and_weld_half(
    V_half: np.ndarray,
    F_half: np.ndarray,
    p0: np.ndarray,
    normal: np.ndarray,
    seam_tol: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Mirror a decimated half-mesh across `(p0, normal)` and weld shared seam vertices exactly."""
    if len(F_half) == 0:
        return V_half.copy(), F_half.copy()
    p0 = np.asarray(p0, dtype=np.float64)
    n = np.asarray(normal, dtype=np.float64)
    n = n / max(float(np.linalg.norm(n)), 1e-12)
    diag = bbox_diag(V_half)
    if seam_tol is None:
        seam_tol = 2e-3 * max(diag, 1e-9)

    V_h = V_half.copy()
    s = (V_h - p0) @ n
    # Only snap boundary vertices (or vertices already very close to s=0) to the symmetry plane
    _, _, _, _, bnd_e = build_edge_adjacency(F_half)
    is_bnd = np.zeros(len(V_h), dtype=bool)
    if len(bnd_e) > 0:
        is_bnd[bnd_e.ravel()] = True
    seam_v = (is_bnd & (np.abs(s) <= seam_tol)) | (np.abs(s) <= 1e-5 * max(diag, 1.0))
    V_h[seam_v] = V_h[seam_v] - np.outer(((V_h[seam_v] - p0) @ n), n)

    # Clamp any accidentally drifted non-seam vertices slightly on negative side to s >= 0
    s_new = (V_h - p0) @ n
    neg_drift = (~seam_v) & (s_new < 0.0) & (s_new > -seam_tol)
    if np.any(neg_drift):
        V_h[neg_drift] = V_h[neg_drift] - np.outer(s_new[neg_drift], n)
        seam_v |= neg_drift

    # Build mirrored vertex table: seam vertices reuse original index; others get reflected copy
    nv = len(V_h)
    mirror_idx = np.empty(nv, dtype=np.int64)
    extra_pts: list[np.ndarray] = []
    nxt = nv
    for i in range(nv):
        if seam_v[i]:
            mirror_idx[i] = i
        else:
            d = float((V_h[i] - p0) @ n)
            extra_pts.append(V_h[i] - 2.0 * d * n)
            mirror_idx[i] = nxt
            nxt += 1

    V_full = np.vstack([V_h, np.asarray(extra_pts, dtype=np.float64)]) if extra_pts else V_h
    # Reverse winding on mirrored triangles (a, b, c) -> (a', c', b') to keep outward normals
    F_mir = np.column_stack([mirror_idx[F_half[:, 0]], mirror_idx[F_half[:, 2]], mirror_idx[F_half[:, 1]]])
    # Skip any degenerate mirrored face whose all 3 vertices were on the seam plane
    on_seam_f = seam_v[F_half[:, 0]] & seam_v[F_half[:, 1]] & seam_v[F_half[:, 2]]
    F_mir = F_mir[~on_seam_f]
    F_full = np.vstack([F_half, F_mir])
    V_out, F_out, _ = weld_exact_ordered(V_full, F_full)
    return V_out, F_out
