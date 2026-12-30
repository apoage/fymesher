"""UV baseline runners: xatlas (Python bindings) and Blender Smart UV Project (headless lease)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import xatlas

from uv_common import run_bounded

WORKER_SCRIPT = Path(__file__).resolve().parent / "blender_uv_worker.py"


def run_xatlas_uv(
    V: np.ndarray,
    F: np.ndarray,
    resolution: int = 1024,
    padding: int = 4,
) -> np.ndarray:
    """Run xatlas chart generation + packing and return per-face-corner UVs (M, 3, 2) in [0, 1]^2.

    Normalizes positions to unit diagonal before calling xatlas so tiny-scale glTF assets (e.g.
    BoomBox at 0.02 m) do not trigger xatlas internal scale tolerances (fair baseline comparison).
    """
    Vn = np.asarray(V, dtype=np.float64)
    diag = float(np.linalg.norm(Vn.max(0) - Vn.min(0)))
    if diag > 1e-12:
        Vn = (Vn - Vn.mean(axis=0)) / diag
    atlas = xatlas.Atlas()
    atlas.add_mesh(Vn.astype(np.float32), F.astype(np.uint32))
    co = xatlas.ChartOptions()
    po = xatlas.PackOptions()
    po.resolution = int(resolution)
    po.padding = int(padding)
    atlas.generate(chart_options=co, pack_options=po)
    vmapping, indices, uvs = atlas.get_mesh(0)
    # indices has shape (M, 3) referencing uvs; xatlas returns uvs already normalized in [0, 1]!
    uvs = np.asarray(uvs, dtype=np.float64)
    # Guard if xatlas returned pixel coordinates (> 1.5) instead of [0, 1]
    if uvs.size > 0 and uvs.max() > 1.5:
        w = max(float(atlas.width), float(resolution), 1.0)
        h = max(float(atlas.height), float(resolution), 1.0)
        uvs[:, 0] /= w
        uvs[:, 1] /= h
    idx = np.asarray(indices, dtype=np.int64).reshape(len(F), 3)
    return uvs[idx]


def run_blender_smart_uv_batch(
    models: list[tuple[str, np.ndarray, np.ndarray]],
    work_dir: Path,
    angle_limit_deg: float = 66.0,
    island_margin: float = 0.005,
) -> dict[str, np.ndarray]:
    """Run Blender Smart UV Project in one headless leased batch and return {name: uv_corners (M,3,2)}."""
    work_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for name, V, F in models:
        m_npz = work_dir / f"{name}_smart_in.npz"
        uv_npy = work_dir / f"{name}_smart_uv.npy"
        np.savez(m_npz, V=V.astype(np.float64), F=F.astype(np.int64))
        items.append({
            "name": name,
            "mesh_npz": str(m_npz),
            "out_uv_npy": str(uv_npy),
            "angle_limit_deg": angle_limit_deg,
            "island_margin": island_margin,
        })

    manifest_path = work_dir / "smart_uv_manifest.json"
    manifest_path.write_text(json.dumps({"items": items}, indent=2))

    res = run_bounded(
        ["blender", "-b", "--factory-startup", "-P", str(WORKER_SCRIPT), "--", "smart_uv_batch", str(manifest_path)],
        timeout_s=900,
        use_blender_lease=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Blender Smart UV failed (rc={res.returncode}):\n{res.stderr[-2000:]}\n{res.stdout[-1000:]}")

    out: dict[str, np.ndarray] = {}
    for item in items:
        out[item["name"]] = np.load(item["out_uv_npy"])
    return out
