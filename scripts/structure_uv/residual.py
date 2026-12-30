"""FYM-FS2: the placeholder unwrap for faces no program term explains (and the Blender arms of the measurement).

`placeholder_unwrap(V, F)` is the ONE plug point for the non-structured remainder: lane FYM-X1b compares generic
unwrappers (xatlas, uvunwrap, Blender) and its winner replaces the backend here. Backends:
  blender  Blender Smart UV Project 66 deg (one Blender process under the machine-wide lease, `orch-res run blender`
           when available, else plain `blender`); the default when a Blender binary is found.
  planar   box projection: faces grouped by their dominant normal axis (6 directions), each connected group projected
           on its plane; no dependency, used by the tests and when Blender is absent.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from structure_uv.charts import edge_map, face_normals

HERE = Path(__file__).resolve().parent


def blender_bin() -> str | None:
    return os.environ.get("FYMESHER_BLENDER") or shutil.which("blender")


def run_blender_uv(V: np.ndarray, F: np.ndarray, mode: str, timeout: int = 900) -> np.ndarray:
    """Run blender_uv.py (one mesh, one operator) and return per-corner UVs (m,3,2). Raises RuntimeError on failure."""
    bb = blender_bin()
    if bb is None:
        raise RuntimeError("blender not found (set FYMESHER_BLENDER)")
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
        src = Path(td) / "in.npz"
        dst = Path(td) / "out.npy"
        np.savez(src, V=np.asarray(V, float), F=np.asarray(F, np.int64))
        cmd = [bb, "-b", "--factory-startup", "-P", str(HERE / "blender_uv.py"), "--", str(src), str(dst), mode]
        cmd = ["timeout", "-s", "KILL", str(timeout), "prlimit", "--as=10000000000"] + cmd
        if shutil.which("orch-res") and not os.environ.get("FYMESHER_NO_LEASE"):
            cmd = ["orch-res", "run", "blender", "--"] + cmd
        r = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL)
        if r.returncode != 0 or not dst.exists():
            raise RuntimeError(f"blender {mode} failed (exit {r.returncode}): {r.stderr[-400:]}")
        return np.load(dst)


def planar_unwrap(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Box projection by dominant normal axis + connectivity (deterministic, dependency free)."""
    Fn, _ = face_normals(V, F)
    ax = np.argmax(np.abs(Fn), axis=1)
    sg = np.sign(Fn[np.arange(len(F)), ax])
    lab = ax * 2 + (sg > 0)
    uv = np.zeros((len(F), 3, 2))
    proj = {0: (1, 2), 1: (2, 0), 2: (0, 1)}
    for f in range(len(F)):
        i, j = proj[int(ax[f])]
        P = V[F[f]]
        u, v = P[:, i], P[:, j]
        if sg[f] < 0:
            u = -u
        uv[f] = np.stack([u, v], 1)
    # split into connected groups of one label: faces of different labels never share UV continuity
    del lab
    return uv


def placeholder_unwrap(V: np.ndarray, F: np.ndarray, backend: str = "auto") -> tuple[np.ndarray, str]:
    """Per-corner UVs (m,3,2) for the residual faces and the backend used."""
    if len(F) == 0:
        return np.zeros((0, 3, 2)), "none"
    if backend in ("auto", "blender") and blender_bin() is not None:
        try:
            return run_blender_uv(V, F, "smart"), "blender_smart_uv_66"
        except RuntimeError:
            if backend == "blender":
                raise
    return planar_unwrap(V, F), "planar_box_projection"


def residual_submesh(V: np.ndarray, F: np.ndarray, fids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    used, inv = np.unique(F[fids].ravel(), return_inverse=True)
    return V[used], inv.reshape(-1, 3)


__all__ = ["placeholder_unwrap", "run_blender_uv", "planar_unwrap", "residual_submesh", "edge_map"]
