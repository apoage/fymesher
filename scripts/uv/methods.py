"""Unwrapper arms (FYM-X1b). Every method maps (V, F) -> UV per triangle corner (nf, 3, 2) in [0, 1].

Third-party tools are CALLED, never copied: xatlas (PyPI `xatlas`, MIT), uvunwrap (PyPI `uvunwrap`, MIT), Blender
(external program, `blender` on PATH or $FYMESHER_BLENDER). Gutter is the same for every arm: 4 px at 1024
(= 8 px at 2048, the margin scripts/bake uses), so packing ratios compare.
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
RES = 1024
PAD_PX = 4
PAD_FRAC = PAD_PX / RES
SMART_MARGIN = max(0.002, 2.0 * 8 / 2048)  # scripts/bake/_blender_bake.py smart_unwrap() with its defaults

BLENDER_SETTINGS = {
    "blender-smart66": {"op": "smart", "angle": 66.0, "island_margin": SMART_MARGIN},
    "blender-smart80-pack": {"op": "smart", "angle": 80.0, "island_margin": 0.0, "pack": True, "pack_margin": PAD_FRAC},
    "blender-smart89-pack": {"op": "smart", "angle": 89.0, "island_margin": 0.0, "pack": True, "pack_margin": PAD_FRAC},
    "blender-sharp-abf": {"op": "unwrap", "method": "ANGLE_BASED", "pack_margin": PAD_FRAC, "seams": "sharp30"},
    "blender-sharp-minstretch": {"op": "unwrap", "method": "MINIMUM_STRETCH", "pack_margin": PAD_FRAC,
                                 "seams": "sharp30"},
}
XATLAS_TUNED = {  # stated in the hand-back: fewer, straighter charts than the defaults + un-mirror / re-pack pass
    "chart": {"max_cost": 6.0, "straightness_weight": 12.0, "max_iterations": 4},
    "pack": {"bruteForce": True},
    "unmirror": True,
}
METHODS = ["blender-smart66", "blender-smart80-pack", "blender-smart89-pack", "xatlas", "xatlas-tuned", "uvunwrap",
           "blender-sharp-abf", "blender-sharp-minstretch", "farthing", "farthing-vflip", "fymesher-uv"]
BASELINE = "blender-smart66"


class MissingPackage(RuntimeError):
    pass


def _need(mod: str):
    try:
        return __import__(mod)
    except ImportError as e:
        raise MissingPackage(f"method needs the Python package '{mod}' (pip install {mod}); not installed") from e


def unwrap_xatlas(V, F, tuned: bool = False):
    xatlas = _need("xatlas")
    co, po = xatlas.ChartOptions(), xatlas.PackOptions()
    po.resolution, po.padding = RES, PAD_PX
    if tuned:
        for k, v in XATLAS_TUNED["chart"].items():
            setattr(co, k, v)
        for k, v in XATLAS_TUNED["pack"].items():
            setattr(po, k, v)
    atlas = xatlas.Atlas()
    atlas.add_mesh(np.ascontiguousarray(V, np.float32), np.ascontiguousarray(F, np.uint32))
    atlas.generate(co, po)
    _vmap, idx, uvs = atlas[0]
    if len(idx) != len(F):
        raise RuntimeError(f"xatlas returned {len(idx)} faces for {len(F)}")
    uv = np.asarray(uvs, float)[np.asarray(idx)]
    if tuned and XATLAS_TUNED["unmirror"]:
        uv = unmirror_islands(F, uv)
    return uv


def unmirror_islands(F, uv):
    """xatlas returns whole charts mirrored (negative UV area; measured on 16 / 16 X1b meshes). Mirror each such
    island in u, then re-pack the (now all positive) charts with xatlas's own UV-mesh packer, axis rotations only
    (free rotation in xatlas's packer mirrors charts again: 62 flipped triangles on khr-boombox_500)."""
    xatlas = _need("xatlas")
    from uv_metrics import signed_uv_area, uv_islands  # noqa: PLC0415
    lab = uv_islands(F, uv)["label"]
    a = signed_uv_area(uv)
    out = uv.copy()
    for i in np.flatnonzero(np.bincount(lab, weights=a) < 0):
        fs = lab == i
        u = out[fs, :, 0]
        out[fs, :, 0] = u.min() + u.max() - u
    key = np.c_[np.repeat(lab, 3), np.round(out.reshape(-1, 2) * 1e7)]
    uk, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    pts = np.zeros((len(uk), 2))
    pts[inv] = out.reshape(-1, 2)
    at = xatlas.Atlas()
    at.add_uv_mesh(pts.astype(np.float32), inv.reshape(-1, 3).astype(np.uint32))
    po = xatlas.PackOptions()
    po.resolution, po.padding, po.bruteForce = RES, PAD_PX, True
    po.rotate_charts, po.rotate_charts_to_axis = False, True
    at.generate(xatlas.ChartOptions(), po)
    _vm, idx, uvs = at[0]
    if len(idx) != len(F):
        raise RuntimeError("xatlas re-pack changed the face count")
    return np.asarray(uvs, float)[np.asarray(idx)]


def unwrap_uvunwrap(V, F):
    uvunwrap = _need("uvunwrap")
    mesh = uvunwrap.Mesh(np.ascontiguousarray(V, np.float64).ravel(), np.ascontiguousarray(F, np.uint32).ravel())
    atlas = uvunwrap.generate([mesh], page_size=RES, padding=PAD_PX)
    if atlas.page_count != 1:
        raise RuntimeError(f"uvunwrap made {atlas.page_count} pages")
    return np.asarray(atlas.meshes[0].corner_uvs, float).reshape(len(F), 3, 2)


def unwrap_farthing(V, F, timeout: int = 900):
    """farthing-cli 0.24.0 (MIT-0, Rust): `farthing uv in.glb -o out.glb --atlas 1024` (CLI padding fixed at its
    default 2 px). Binary: $FARTHING_BIN or `farthing` on PATH. Its output is split along charts; triangles are
    matched back to the input by their (welded) corner positions."""
    import shutil  # noqa: PLC0415

    import trimesh  # noqa: PLC0415
    exe = os.environ.get("FARTHING_BIN") or shutil.which("farthing")
    if not exe or not Path(exe).exists():
        raise MissingPackage("method needs the farthing CLI (cargo install farthing-cli, or set FARTHING_BIN); not installed")
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
        src, dst = Path(td) / "in.glb", Path(td) / "out.glb"
        trimesh.Trimesh(V, F, process=False).export(src)
        p = subprocess.run([exe, "uv", str(src), "-o", str(dst), "--atlas", str(RES)], capture_output=True, text=True,
                           stdin=subprocess.DEVNULL, timeout=timeout)
        if p.returncode != 0 or not dst.exists():
            raise RuntimeError(f"farthing rc={p.returncode}: {(p.stdout + p.stderr)[-600:]}")
        return _match_back(V, F, dst, "farthing")


def _match_back(V, F, dst: Path, who: str):
    """UV set 0 of an output GLB per input triangle corner, triangles matched by their corner positions."""
    from glb_io import read_glb  # noqa: PLC0415
    g = read_glb(dst)
    P, UV = [], []
    for pr in g.prims:
        pos = pr.attrs["POSITION"].astype(np.float64)
        pos = (np.c_[pos, np.ones(len(pos))] @ pr.world.T)[:, :3]
        P.append(pos[pr.faces])
    P = np.concatenate(P)
    UV = g.uv_corners(0)
    if UV is None or len(P) != len(F):
        raise RuntimeError(f"{who} returned {len(P)} triangles for {len(F)}")
    # match triangles: key = the three corner positions rotated so the smallest corner comes first (keeps winding)
    q = lambda X: np.round(X / 1e-6).astype(np.int64)  # noqa: E731
    def keyed(T):
        k = q(T)
        out = {}
        for i in range(len(k)):
            r = min(range(3), key=lambda j: tuple(k[i, j]))
            out.setdefault(tuple(np.roll(k[i], -r, axis=0).ravel()), []).append((i, r))
        return out
    src_tri = np.asarray(V, np.float64)[F].astype(np.float32).astype(np.float64)
    ko = keyed(P)
    res = np.full((len(F), 3, 2), np.nan)
    ks = q(src_tri)
    for i in range(len(F)):
        r = min(range(3), key=lambda j: tuple(ks[i, j]))
        lst = ko.get(tuple(np.roll(ks[i], -r, axis=0).ravel()))
        if not lst:
            raise RuntimeError(f"{who} output has no triangle matching input face {i}")
        j, rj = lst.pop()
        res[i] = np.roll(np.roll(UV[j], -rj, axis=0), r, axis=0)
    return res


def unwrap_fymesher(V, F, timeout: int = 900):
    """FYM-UV1: the fymesher CLI's own unwrapper, `fymesher uv in.glb -o out.glb --texture-size 1024 --margin-px 4`
    (binary: $FYMESHER_BIN; extra CLI arguments, e.g. `--params '{...}'`: $FYMESHER_UV_ARGS, shell-quoted, FYM-UV2).
    Seconds = the CLI's own `unwrap_seconds` (load / save excluded, like the in-process arms); the CLI's peak RSS is
    returned too."""
    import trimesh  # noqa: PLC0415
    exe = os.environ.get("FYMESHER_BIN")
    if not exe or not Path(exe).exists():
        raise MissingPackage("method needs the fymesher CLI (set FYMESHER_BIN); not found")
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
        src, dst = Path(td) / "in.glb", Path(td) / "out.glb"
        trimesh.Trimesh(V, F, process=False).export(src)
        p = subprocess.run([exe, "uv", str(src), "-o", str(dst), "--texture-size", str(RES), "--margin-px", str(PAD_PX)]
                           + shlex.split(os.environ.get("FYMESHER_UV_ARGS", "")),
                           capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=timeout)
        if p.returncode != 0 or not dst.exists():
            raise RuntimeError(f"fymesher uv rc={p.returncode}: {(p.stdout + p.stderr)[-600:]}")
        info = json.loads(p.stdout)
        uv = _match_back(V, F, dst, "fymesher uv")
    return uv, float(info["unwrap_seconds"]), float(info["peak_rss_mb"])


def blender_cmd() -> list[str]:
    prefix = shlex.split(os.environ.get("UV_BLENDER_PREFIX", ""))
    exe = os.environ.get("FYMESHER_BLENDER", "blender")
    return prefix + [exe, "-b", "--factory-startup", "-P", str(HERE / "blender_unwrap.py"), "--"]


def unwrap_blender(V, F, name: str, timeout: int = 900):
    st = dict(BLENDER_SETTINGS[name])
    seams = np.zeros((0, 2), np.int64)
    t0 = time.perf_counter()
    if st.pop("seams", None) == "sharp30":
        from seams import sharp_disk_seams  # noqa: PLC0415
        seams = sharp_disk_seams(V, F, 30.0)
    t_seams = time.perf_counter() - t0
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as td:
        job, out = Path(td) / "job.npz", Path(td) / "out.npz"
        np.savez(job, V=np.asarray(V, float), F=np.asarray(F, np.int64), seams=seams, setting=json.dumps(st))
        p = subprocess.run(blender_cmd() + [str(job), str(out)], capture_output=True, text=True,
                           stdin=subprocess.DEVNULL, timeout=timeout)
        if p.returncode != 0 or not out.exists():
            raise RuntimeError(f"blender rc={p.returncode}: {(p.stdout + p.stderr)[-800:]}")
        d = np.load(out)
        return d["uv"], float(d["seconds"]) + t_seams


def unwrap(V, F, method: str):
    """Returns (uv corners, seconds of the unwrap itself; Blender start-up excluded)."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    # scale-free input for every arm: centre + unit bounding-box diagonal (xatlas drops faces of tiny models
    # through its absolute area epsilon: 82 of 500 on khr-boombox_500 unnormalised; UVs are scale-invariant)
    V = (V - V.mean(0)) / max(float(np.linalg.norm(np.ptp(V, 0))), 1e-300)
    if method in BLENDER_SETTINGS:
        return unwrap_blender(V, F, method)
    if method == "fymesher-uv":
        uv, sec, _rss = unwrap_fymesher(V, F)
        return uv, sec
    t0 = time.perf_counter()
    if method == "xatlas":
        uv = unwrap_xatlas(V, F)
    elif method == "xatlas-tuned":
        uv = unwrap_xatlas(V, F, tuned=True)
    elif method == "uvunwrap":
        uv = unwrap_uvunwrap(V, F)
    elif method == "farthing":
        uv = unwrap_farthing(V, F)
    elif method == "farthing-vflip":  # post-hoc X1b variant: farthing-cli 0.24.0 writes glTF UVs V-mirrored (all faces)
        uv = unwrap_farthing(V, F)
        uv[..., 1] = 1.0 - uv[..., 1]
    else:
        raise ValueError(f"unknown method {method!r}; one of {', '.join(METHODS)}")
    return uv, time.perf_counter() - t0
