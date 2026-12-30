#!/usr/bin/env python3
"""Vertex clustering baseline with QEM-optimal cell representatives (FYM-L2b).

Algorithm (FROM MEMORY — not verified against original PDFs):
- Uniform-grid vertex clustering: Rossignac & Borrel (1993), "Multi-resolution 3D
  approximations for rendering complex scenes".
- QEM-optimal representative vertex per occupied cell via accumulated incident triangle
  plane quadrics and truncated-SVD / eigendecomposition solve (minimum-norm around cell
  centroid, clamped to the cell box): Garland & Heckbert (1997) / Lindstrom (2000),
  "Out-of-core simplification of large polygonal models".

Pure Python + numpy, deterministic (single-threaded BLAS, deterministic sort order).
Output paths are validated with `scripts/bench/_safety.py` when run as a CLI.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import struct  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

BENCH_DIR = Path(__file__).resolve().parents[1]
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from _safety import UnsafeDest, check_output_file, fresh  # noqa: E402

VERSION = 1
_INDEX_DTYPES = {
    5121: np.dtype("<u1"),  # UNSIGNED_BYTE
    5123: np.dtype("<u2"),  # UNSIGNED_SHORT
    5125: np.dtype("<u4"),  # UNSIGNED_INT
}


def _read_glb(path: Path) -> tuple[np.ndarray, np.ndarray]:
    raw = path.read_bytes()
    if len(raw) < 20 or raw[:4] != b"glTF":
        raise ValueError(f"{path}: not a GLB file")
    version, total_len = struct.unpack_from("<II", raw, 4)
    if version != 2 or total_len > len(raw):
        raise ValueError(f"{path}: invalid GLB header")
    j_len, j_type = struct.unpack_from("<I4s", raw, 12)
    if j_type != b"JSON" or 20 + j_len > len(raw):
        raise ValueError(f"{path}: invalid JSON chunk")
    doc = json.loads(raw[20:20 + j_len].decode("utf-8"))
    bin_off = 20 + j_len
    if bin_off + 8 > len(raw):
        raise ValueError(f"{path}: missing BIN chunk")
    b_len, b_type = struct.unpack_from("<I4s", raw, bin_off)
    if b_type != b"BIN\x00" or bin_off + 8 + b_len > len(raw):
        raise ValueError(f"{path}: invalid BIN chunk")
    bin_data = memoryview(raw)[bin_off + 8:bin_off + 8 + b_len]

    accessors = doc.get("accessors", [])
    views = doc.get("bufferViews", [])
    meshes = doc.get("meshes", [])
    if not meshes:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)

    def _read_accessor(idx: int) -> np.ndarray:
        acc = accessors[idx]
        bv = views[acc["bufferView"]]
        off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        count = int(acc["count"])
        ctype = int(acc["componentType"])
        atype = acc["type"]
        if atype == "VEC3" and ctype == 5126:
            stride = int(bv.get("byteStride", 12))
            if stride == 12:
                arr = np.frombuffer(bin_data, dtype="<f4", count=count * 3, offset=off).reshape(count, 3)
            else:
                out = np.empty((count, 3), dtype="<f4")
                for i in range(count):
                    out[i] = np.frombuffer(bin_data, dtype="<f4", count=3, offset=off + i * stride)
                arr = out
            return arr.astype(np.float64, copy=True)
        if atype == "SCALAR" and ctype in _INDEX_DTYPES:
            dt = _INDEX_DTYPES[ctype]
            stride = int(bv.get("byteStride", dt.itemsize))
            if stride == dt.itemsize:
                arr = np.frombuffer(bin_data, dtype=dt, count=count, offset=off)
            else:
                arr = np.empty(count, dtype=dt)
                for i in range(count):
                    arr[i] = np.frombuffer(bin_data, dtype=dt, count=1, offset=off + i * stride)[0]
            return arr.astype(np.int64, copy=True)
        raise ValueError(f"{path}: unsupported accessor type={atype} componentType={ctype}")

    vs: list[np.ndarray] = []
    fs: list[np.ndarray] = []
    v_off = 0
    for mesh in meshes:
        for prim in mesh.get("primitives", []):
            mode = prim.get("mode", 4)
            if mode != 4:
                continue
            pos_idx = prim.get("attributes", {}).get("POSITION")
            if pos_idx is None:
                continue
            v = _read_accessor(pos_idx)
            if "indices" in prim:
                ind = _read_accessor(prim["indices"])
            else:
                ind = np.arange(len(v), dtype=np.int64)
            n_tri = len(ind) // 3
            if n_tri == 0:
                continue
            f = ind[:n_tri * 3].reshape(n_tri, 3) + v_off
            vs.append(v)
            fs.append(f)
            v_off += len(v)
    if not vs:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)
    return np.concatenate(vs, axis=0), np.concatenate(fs, axis=0)


def _read_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("f "):
                toks = line.split()[1:]
                idx: list[int] = []
                n = len(verts)
                for t in toks:
                    raw_i = int(t.split("/")[0])
                    idx.append(raw_i - 1 if raw_i > 0 else n + raw_i)
                for k in range(1, len(idx) - 1):
                    faces.append([idx[0], idx[k], idx[k + 1]])
    v = np.asarray(verts, dtype=np.float64).reshape(-1, 3) if verts else np.zeros((0, 3), dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3) if faces else np.zeros((0, 3), dtype=np.int64)
    return v, f


def read_mesh(path: Path) -> tuple[np.ndarray, np.ndarray]:
    ext = path.suffix.lower()
    if ext == ".glb":
        return _read_glb(path)
    if ext == ".obj":
        return _read_obj(path)
    raise ValueError(f"{path}: unsupported input extension {ext!r} (expected .glb or .obj)")


def _glb_bytes(v: np.ndarray, f: np.ndarray) -> bytes:
    v32 = np.ascontiguousarray(v, dtype="<f4")
    f32 = np.ascontiguousarray(f, dtype="<u4")
    pb = v32.tobytes()
    ib = f32.tobytes()
    binc = pb + ib
    vmin = [float(x) for x in v32.min(axis=0)] if len(v32) else [0.0, 0.0, 0.0]
    vmax = [float(x) for x in v32.max(axis=0)] if len(v32) else [0.0, 0.0, 0.0]
    doc = {
        "asset": {"version": "2.0", "generator": "fymesher scripts/bench/baselines/vclust"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "buffers": [{"byteLength": len(binc)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pb)},
            {"buffer": 0, "byteOffset": len(pb), "byteLength": len(ib)},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(v32), "type": "VEC3", "min": vmin, "max": vmax},
            {"bufferView": 1, "componentType": 5125, "count": int(f32.size), "type": "SCALAR"},
        ],
    }
    j = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    j += b" " * (-len(j) % 4)
    total = 12 + 8 + len(j) + 8 + len(binc)
    return (
        b"glTF"
        + struct.pack("<II", 2, total)
        + struct.pack("<I", len(j))
        + b"JSON"
        + j
        + struct.pack("<I", len(binc))
        + b"BIN\x00"
        + binc
    )


def _obj_bytes(v: np.ndarray, f: np.ndarray) -> bytes:
    lines = [f"v {x:.9g} {y:.9g} {z:.9g}" for x, y, z in v.tolist()]
    lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in f.tolist()]
    return ("\n".join(lines) + "\n").encode("utf-8")


def write_mesh(path: Path, v: np.ndarray, f: np.ndarray) -> None:
    ext = path.suffix.lower()
    if ext == ".glb":
        data = _glb_bytes(v, f)
    elif ext == ".obj":
        data = _obj_bytes(v, f)
    else:
        raise ValueError(f"{path}: unsupported output extension {ext!r} (expected .glb or .obj)")
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh(path)
    path.write_bytes(data)


def _cluster_faces(
    v: np.ndarray,
    f: np.ndarray,
    lo: np.ndarray,
    cell_size: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize vertices onto a cubic grid of side `cell_size` and return deduplicated faces."""
    ijk = np.floor((v - lo) / cell_size).astype(np.int64)
    uniq_ijk, inv = np.unique(ijk, axis=0, return_inverse=True)
    fc = inv[f]
    keep = (fc[:, 0] != fc[:, 1]) & (fc[:, 1] != fc[:, 2]) & (fc[:, 2] != fc[:, 0])
    fc = fc[keep]
    if len(fc) == 0:
        return np.zeros((0, 3), dtype=np.int64), uniq_ijk, inv
    keys = np.sort(fc, axis=1)
    _, first_idx = np.unique(keys, axis=0, return_index=True)
    first_idx.sort()  # deterministic input face order
    return fc[first_idx], uniq_ijk, inv


def _choose_cell_size(
    v: np.ndarray,
    f: np.ndarray,
    lo: np.ndarray,
    diag: float,
    area: float,
    target_faces: int,
    budget_tolerance: float = 1.02,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Binary search on log(cell_size) for the finest grid yielding <= floor(tolerance * target_faces)."""
    max_faces = max(1, int(math.floor(target_faces * budget_tolerance)))
    s0 = math.sqrt(max(2.5 * area / max(target_faces, 1), 1e-30))
    s_min = diag * 1e-5
    s_max = diag * 2.0
    s0 = min(max(s0, s_min), s_max)

    def eval_s(s: float):
        return _cluster_faces(v, f, lo, s)

    f_cur, u_cur, inv_cur = eval_s(s0)
    best: tuple[float, np.ndarray, np.ndarray, np.ndarray] | None = None
    fallback: tuple[float, np.ndarray, np.ndarray, np.ndarray] = (s0, f_cur, u_cur, inv_cur)

    def consider(s: float, res):
        nonlocal best, fallback
        fc, u, inv = res
        n = len(fc)
        if 0 < n <= max_faces:
            if best is None or n > len(best[1]) or (n == len(best[1]) and s < best[0]):
                best = (s, fc, u, inv)
        if n > 0:
            if len(fallback[1]) == 0 or abs(n - target_faces) < abs(len(fallback[1]) - target_faces):
                fallback = (s, fc, u, inv)

    consider(s0, (f_cur, u_cur, inv_cur))

    # Bracket: s_lo gives > max_faces (too fine), s_hi gives <= max_faces (coarse enough).
    s_lo = s0
    s_hi = s0
    if len(f_cur) > max_faces:
        for _ in range(24):
            s_hi = min(s_hi * 2.0, s_max)
            res = eval_s(s_hi)
            consider(s_hi, res)
            if len(res[0]) <= max_faces or s_hi >= s_max:
                break
    else:
        for _ in range(24):
            s_lo = max(s_lo * 0.5, s_min)
            res = eval_s(s_lo)
            consider(s_lo, res)
            if len(res[0]) > max_faces or s_lo <= s_min:
                break

    if s_lo < s_hi:
        log_lo = math.log(s_lo)
        log_hi = math.log(s_hi)
        for _ in range(18):
            mid = math.exp(0.5 * (log_lo + log_hi))
            res = eval_s(mid)
            consider(mid, res)
            n_mid = len(res[0])
            if n_mid > max_faces:
                log_lo = math.log(mid)
            else:
                log_hi = math.log(mid)

    return best if best is not None else fallback


def vertex_cluster_qem(
    v: np.ndarray,
    f: np.ndarray,
    target_faces: int,
    *,
    budget_tolerance: float = 1.02,
    sv_tol: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Simplify `(v, f)` to <= `budget_tolerance * target_faces` via QEM vertex clustering.

    Returns `(v_out, f_out, cell_size)`. Deterministic.
    """
    v = np.asarray(v, dtype=np.float64)
    f = np.asarray(f, dtype=np.int64)
    if target_faces < 1:
        raise ValueError(f"target_faces must be >= 1, got {target_faces}")
    if len(f) == 0 or len(v) == 0:
        raise ValueError("input mesh has no faces")
    if not np.all(np.isfinite(v)):
        raise ValueError("input mesh has non-finite coordinates")
    if f.min() < 0 or f.max() >= len(v):
        raise ValueError("input mesh has out-of-range face indices")

    e1 = v[f[:, 1]] - v[f[:, 0]]
    e2 = v[f[:, 2]] - v[f[:, 0]]
    cross = np.cross(e1, e2)
    norms = np.linalg.norm(cross, axis=1)
    areas = 0.5 * norms
    total_area = float(areas.sum())
    if not math.isfinite(total_area) or total_area <= 0.0:
        raise ValueError("input mesh has zero total area")

    # Compact to used vertices when already within budget.
    if len(f) <= target_faces:
        used, remap = np.unique(f.reshape(-1), return_inverse=True)
        return v[used].copy(), remap.reshape(-1, 3).astype(np.int64), 0.0

    used = np.unique(f.reshape(-1))
    lo = v[used].min(axis=0)
    hi = v[used].max(axis=0)
    diag = float(np.linalg.norm(hi - lo))
    if not math.isfinite(diag) or diag <= 0.0:
        raise ValueError("input mesh has zero bounding-box diagonal")

    cell_size, f_out, uniq_ijk, inv = _choose_cell_size(
        v, f, lo, diag, total_area, target_faces, budget_tolerance=budget_tolerance
    )
    if len(f_out) == 0:
        raise ValueError("vertex clustering collapsed mesh to 0 faces")

    n_cells = len(uniq_ijk)
    # Cell centroids of input vertices (minimum-norm anchor for underconstrained QEM).
    counts = np.bincount(inv, minlength=n_cells).astype(np.float64)
    p_bar = np.zeros((n_cells, 3), dtype=np.float64)
    np.add.at(p_bar, inv, v)
    p_bar /= np.maximum(counts, 1.0)[:, None]

    # Accumulate area-weighted plane quadrics in cell-local coordinates x = (p - p_bar) / cell_size.
    valid = norms > 1e-30
    unit_n = np.zeros_like(cross)
    unit_n[valid] = cross[valid] / norms[valid, None]
    w_corner = (areas / 3.0) * valid

    A = np.zeros((n_cells, 3, 3), dtype=np.float64)
    b = np.zeros((n_cells, 3), dtype=np.float64)
    nnT = unit_n[:, :, None] * unit_n[:, None, :]
    p0 = v[f[:, 0]]
    inv_s = 1.0 / cell_size

    for k in range(3):
        ck = inv[f[:, k]]
        d_loc = np.einsum("ij,ij->i", unit_n, p_bar[ck] - p0) * inv_s
        wk = w_corner
        np.add.at(A, ck, wk[:, None, None] * nnT)
        np.add.at(b, ck, (wk * d_loc)[:, None] * unit_n)

    # Solve A x = -b per cell via batched symmetric eigendecomposition (truncated pseudoinverse).
    tr = A[:, 0, 0] + A[:, 1, 1] + A[:, 2, 2]
    scale = np.where(tr > 1e-30, 1.0 / np.where(tr > 1e-30, tr, 1.0), 0.0)
    A_norm = A * scale[:, None, None]
    b_norm = b * scale[:, None]
    eigvals, eigvecs = np.linalg.eigh(A_norm)
    lam_max = np.maximum(eigvals[:, -1:], 0.0)
    thresh = np.maximum(sv_tol * lam_max, 1e-12)
    keep_ev = eigvals > thresh
    inv_ev = np.where(keep_ev, 1.0 / np.where(keep_ev, eigvals, 1.0), 0.0)
    vt_b = np.einsum("nji,nj->ni", eigvecs, b_norm)
    x_opt = -np.einsum("nij,nj->ni", eigvecs, inv_ev * vt_b)

    p_opt = p_bar + cell_size * x_opt
    # Clamp each representative to its cell box so no poorly conditioned solve leaves the cell.
    box_lo = lo + uniq_ijk * cell_size
    box_hi = box_lo + cell_size
    p_opt = np.clip(p_opt, box_lo, box_hi)

    # Compact to only cells referenced by surviving faces.
    used_cells, remap = np.unique(f_out.reshape(-1), return_inverse=True)
    v_out = p_opt[used_cells]
    f_comp = remap.reshape(-1, 3).astype(np.int64)
    return v_out, f_comp, float(cell_size)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="QEM vertex clustering baseline (Rossignac & Borrel 1993, FROM MEMORY).")
    ap.add_argument("input", type=Path, help="input mesh (.glb or .obj)")
    ap.add_argument("-o", "--output", type=Path, required=True, help="output mesh (.glb or .obj)")
    ap.add_argument("--target-faces", type=int, required=True, help="target triangle budget (>= 1)")
    ap.add_argument("--tolerance", type=float, default=1.02, help="budget tolerance factor (default 1.02)")
    args = ap.parse_args(argv)

    try:
        out_path = check_output_file(args.output, "-o")
    except UnsafeDest as e:
        print("vclust: " + " ".join(str(e).split()), file=sys.stderr)
        return 2
    if not args.input.is_file():
        print(f"vclust: input not found: {args.input}", file=sys.stderr)
        return 2
    try:
        v, f = read_mesh(args.input)
        v_out, f_out, cell_size = vertex_cluster_qem(
            v, f, args.target_faces, budget_tolerance=args.tolerance
        )
        write_mesh(out_path, v_out, f_out)
    except Exception as e:
        print(f"vclust: {e}", file=sys.stderr)
        return 2

    print(
        json.dumps(
            {
                "arm": "vclust",
                "version": VERSION,
                "input": str(args.input),
                "output": str(out_path),
                "faces_in": int(len(f)),
                "faces_out": int(len(f_out)),
                "verts_in": int(len(v)),
                "verts_out": int(len(v_out)),
                "target_faces": int(args.target_faces),
                "cell_size": float(cell_size),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
