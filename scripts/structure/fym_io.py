"""Light helpers of the function search (FYM-FS1): mesh loading / exact weld, components, bounded `fymesher` calls.

numpy + scipy (+ trimesh for .glb / .gltf) only: no manifold3d, so the terms engine (run.py --engine terms) runs in
the repo venv. Moved here unchanged from widened.py / structure_arm.py (which re-import them)."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def exact_weld_vf(V: np.ndarray, F: np.ndarray, rel_tol: float = 1e-7) -> tuple[np.ndarray, np.ndarray]:
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    if len(V) == 0 or len(F) == 0:
        return V, F
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    step = max(1e-12, rel_tol * max(diag, 1e-9))
    keys = np.round(V / step).astype(np.int64)
    _, idx, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    Vn = V[idx]
    Fn = inv[F]
    keep = (Fn[:, 0] != Fn[:, 1]) & (Fn[:, 1] != Fn[:, 2]) & (Fn[:, 2] != Fn[:, 0])
    return Vn, Fn[keep]


def load_any_mesh(path: str | Path, weld: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Load .obj, .glb, or .gltf into (V, F) float64/int64 matching fymesher's exact-weld positions."""
    p = Path(path)
    if p.suffix.lower() == ".obj":
        # Fast direct OBJ parser handles quads/polygons by fan triangulation
        V_list, F_list = [], []
        with open(p, "r", errors="replace") as f:
            for line in f:
                if line.startswith("v "):
                    toks = line.split()
                    if len(toks) >= 4:
                        V_list.append((float(toks[1]), float(toks[2]), float(toks[3])))
                elif line.startswith("f "):
                    toks = line.split()[1:]
                    if len(toks) < 3:
                        continue
                    nv = len(V_list)
                    idxs = []
                    for tok in toks:
                        vi = int(tok.split("/")[0])
                        idxs.append(vi - 1 if vi > 0 else nv + vi)
                    for k in range(1, len(idxs) - 1):
                        F_list.append((idxs[0], idxs[k], idxs[k + 1]))
        V = np.asarray(V_list, dtype=np.float64)
        F = np.asarray(F_list, dtype=np.int64)
    else:
        import trimesh
        from trimesh.resolvers import FilePathResolver
        # glTF buffers may sit in a sibling directory ('../raw/x.bin'): the user's own file references are allowed
        loaded = trimesh.load(p, force="mesh", process=False, resolver=FilePathResolver(p, allow_anywhere=True))
        V = np.asarray(loaded.vertices, dtype=np.float64)
        F = np.asarray(loaded.faces, dtype=np.int64)
    if weld and len(F) > 0:
        V, F = exact_weld_vf(V, F)
    return V, F


def mesh_components(V: np.ndarray, F: np.ndarray) -> tuple[int, np.ndarray]:
    """Vertex-connected components -> (num_components, face_comp_label)."""
    if len(F) == 0:
        return 0, np.zeros(0, dtype=np.int64)
    e0 = np.concatenate([F[:, 0], F[:, 1], F[:, 2]])
    e1 = np.concatenate([F[:, 1], F[:, 2], F[:, 0]])
    A = coo_matrix((np.ones(len(e0), dtype=np.int8), (e0, e1)), shape=(len(V), len(V)))
    nc, vlab = connected_components(A, directed=False)
    return int(nc), vlab[F[:, 0]].astype(np.int64)


def _terminate_pgrp(proc: subprocess.Popen[Any], grace_s: float = 1.0) -> None:
    pgid = proc.pid
    try:
        if os.name == "posix" and pgid > 0:
            try:
                os.killpg(pgid, signal.SIGTERM)
            except OSError:
                pass
        else:
            try:
                proc.terminate()
            except OSError:
                pass
        deadline = time.monotonic() + grace_s
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            time.sleep(0.02)
    finally:  # also when a second signal raises inside the grace
        if os.name == "posix" and pgid > 0:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except OSError:
                pass
        elif proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass


def _run_fymesher(cli: Path, args: list[str], timeout_s: int) -> tuple[int, str, str]:
    cmd = [str(cli)] + args
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                            text=True, start_new_session=(os.name == "posix"))
    try:
        out, err = proc.communicate(timeout=max(5, int(timeout_s)))
        return proc.returncode, out, err
    except subprocess.TimeoutExpired:
        _terminate_pgrp(proc, grace_s=1.0)
        return 124, "", f"fymesher timed out after {timeout_s}s"
    except BaseException:
        _terminate_pgrp(proc, grace_s=1.0)
        raise


# FYM-BH1: the CLI wrote its output (4 = EXIT_BUDGET_MISSED: more faces than the budget x 1.1; the caller counts them)
CLI_WRITTEN = (0, 4)


def _cook_with_fymesher(
    cli: Path,
    in_obj: Path,
    out_obj: Path,
    budget: int,
    method: str,
    timeout_s: int,
    is_closed: bool = True,
) -> tuple[bool, str, dict[str, Any]]:
    """Cook a mesh to `budget` triangles with `fymesher voxel` or `fymesher decimate`."""
    budget = max(4, int(budget))
    chosen = method
    if chosen == "auto":
        chosen = "voxel" if (is_closed and budget >= 16) else "decimate"

    if chosen == "voxel":
        rc, out, err = _run_fymesher(cli, ["voxel", str(in_obj), "-o", str(out_obj), "--faces", str(budget)], timeout_s)
        if rc in CLI_WRITTEN and out_obj.is_file() and out_obj.stat().st_size > 0:
            try:
                info = json.loads(out)
            except Exception:
                info = {}
            return True, "voxel", info
        # Fallback to decimate if voxel failed (e.g. open sheet or too thin)
        chosen = "decimate"

    rc, out, err = _run_fymesher(cli, ["decimate", str(in_obj), "-o", str(out_obj), "--target-faces", str(budget)], timeout_s)
    if rc in CLI_WRITTEN and out_obj.is_file() and out_obj.stat().st_size > 0:
        try:
            info = json.loads(out)
        except Exception:
            info = {}
        return True, "decimate", info
    return False, chosen, {"error": err.strip(), "rc": rc}


def write_glb_vf(dest: Path, V: np.ndarray, F: np.ndarray) -> None:
    """Write welded (V, F) as a minimal glTF 2.0 binary (positions + triangle indices, exact face order)."""
    import struct
    dest.parent.mkdir(parents=True, exist_ok=True)
    V32 = np.asarray(V, dtype=np.float32).reshape(-1, 3)
    F32 = np.asarray(F, dtype=np.uint32).reshape(-1, 3)
    vb, ib = V32.tobytes(), F32.tobytes()
    pad = lambda b, c=b"\x00": b + c * ((4 - len(b) % 4) % 4)  # noqa: E731
    vb = pad(vb)
    gltf = {"asset": {"version": "2.0", "generator": "fymesher structure fym_io"}, "scene": 0,
            "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "mode": 4}]}],
            "buffers": [{"byteLength": len(vb) + len(ib)}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(V32) * 12, "target": 34962},
                            {"buffer": 0, "byteOffset": len(vb), "byteLength": len(ib), "target": 34963}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": int(len(V32)), "type": "VEC3",
                           "min": V32.min(0).tolist() if len(V32) else [0, 0, 0],
                           "max": V32.max(0).tolist() if len(V32) else [0, 0, 0]},
                          {"bufferView": 1, "componentType": 5125, "count": int(F32.size), "type": "SCALAR"}]}
    js = pad(json.dumps(gltf, separators=(",", ":")).encode(), b" ")
    bin_ = pad(vb + ib)
    total = 12 + 8 + len(js) + 8 + len(bin_)
    with open(dest, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        f.write(struct.pack("<II", len(bin_), 0x004E4942) + bin_)


def visibility_scores(cli: Path, mesh_obj: Path, n_faces: int, work_dir: Path, timeout_s: int = 600,
                      dirs: int | None = None) -> np.ndarray | None:
    """Per-face visibility scores from `fymesher visibility --scores` (input face order), or None on any mismatch."""
    eff_dirs = int(dirs) if dirs is not None else (16 if n_faces > 250_000 else 64)
    sp = work_dir / f"{mesh_obj.stem}.vis_scores.json"
    rc, _, _ = _run_fymesher(cli, ["visibility", str(mesh_obj), "--dirs", str(eff_dirs), "--scores", str(sp)], timeout_s)
    if rc != 0 or not sp.is_file():
        return None
    doc = json.loads(sp.read_text())
    s = np.asarray(doc.get("score") or [], dtype=np.float64)
    return s if len(s) == n_faces else None
