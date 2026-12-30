"""Pure-Python mesh / CLI / attribute bridge for fymesher_blender (no bpy import).

Handles exact triangle <-> polygon index mapping, bit-exact vertex welding matching
`fymesher_core::TriMesh::weld(0.0)`, deterministic edge-connected components,
edge-chain/loop decomposition for guides, validated `--weights` JSON export,
raw glTF 2.0 `.glb` reading (no Y-up axis swap), timeout-guarded CLI execution,
and optional subprocess bridges to the Python structure / ring-landmark spikes.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from collections import deque
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

DEFAULT_TIMEOUT_S = 300

TERM_KIND_TO_INT: dict[str, int] = {
    "residual": 0,
    "unexplained": 0,
    "plane": 1,
    "cylinder": 2,
    "cyl": 2,
    "cone": 3,
    "sphere": 4,
    "box": 5,
    "extrusion": 6,
    "revolve": 7,
}

INT_TO_TERM_KIND: dict[int, str] = {
    0: "residual",
    1: "plane",
    2: "cylinder",
    3: "cone",
    4: "sphere",
    5: "box",
    6: "extrusion",
    7: "revolve",
}

LANDMARK_KIND_TO_INT: dict[str, int] = {
    "none": 0,
    "socket": 1,
    "protrusion": 2,
    "handle": 3,
}

INT_TO_LANDMARK_KIND: dict[int, str] = {
    0: "none",
    1: "socket",
    2: "protrusion",
    3: "handle",
}


# ---------------------------------------------------------------------------------------------------------------------
# CLI & spike Python discovery + timeout-guarded subprocess execution


def repo_root() -> Path | None:
    """Return the fymesher repo root when running from a source checkout, else None."""
    here = Path(__file__).resolve()
    for p in here.parents:
        if (p / "Cargo.toml").is_file() and (p / "scripts" / "spikes").is_dir():
            return p
    return None


def find_cli() -> str | None:
    """Resolve the fymesher CLI executable: $FYMESHER_BIN, then `fymesher` on PATH."""
    env = os.environ.get("FYMESHER_BIN")
    if env and os.path.isfile(env):
        return env
    return shutil.which("fymesher")


def find_spike_python() -> str | None:
    """Resolve a Python interpreter for spike subprocesses: $FYMESHER_PYTHON, <repo>/.venv/bin/python, then PATH."""
    env = os.environ.get("FYMESHER_PYTHON")
    if env and os.path.isfile(env):
        return env
    root = repo_root()
    if root is not None:
        venv_py = root / ".venv" / "bin" / "python"
        if venv_py.is_file():
            return str(venv_py)
    return shutil.which("python3")


def cli_error_message(stdout: str, stderr: str, returncode: int) -> str:
    """Human-readable error from a failed CLI call (`{"error": ...}` on exit 2, or stderr message on exit 3)."""
    se = (stderr or "").strip()
    so = (stdout or "").strip()
    if so.startswith("{"):
        try:
            doc = json.loads(so)
            if isinstance(doc, dict) and isinstance(doc.get("error"), str) and doc["error"].strip():
                return doc["error"].strip()[-2000:]
        except ValueError:
            pass
    if se:
        return se[-2000:]
    if so:
        return so[-2000:]
    return f"exit {returncode}"


BUDGET_MISSED_EXIT = 4  # FYM-BH1 / BH1v: output written, but more faces than budget x (1 + tolerance)


def run_cli(
    args: Sequence[str],
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    exe: str | None = None,
    cwd: str | Path | None = None,
) -> subprocess.CompletedProcess:
    """Run the fymesher CLI with a mandatory timeout. Exit 0 or 4 (written over budget; one warning print) returns
    CompletedProcess; raises RuntimeError on missing binary, timeout, or any other nonzero exit."""
    cli = exe or find_cli()
    if not cli:
        raise RuntimeError("fymesher CLI not found (set FYMESHER_BIN or put `fymesher` on PATH)")
    cmd = [cli, *args]
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=float(timeout_s),
            cwd=str(cwd) if cwd is not None else None,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"fymesher timed out after {timeout_s}s: {' '.join(cmd[:4])}") from exc
    if res.returncode == BUDGET_MISSED_EXIT:
        warn = next(
            (ln.strip().removeprefix("fymesher: ") for ln in reversed((res.stderr or "").splitlines()) if "budget missed" in ln),
            "budget missed (exit 4): the output has more faces than its budget",
        )
        print(f"fymesher: warning: {warn}")
        return res
    if res.returncode != 0:
        msg = cli_error_message(res.stdout, res.stderr, res.returncode)
        raise RuntimeError(f"fymesher exited {res.returncode}: {msg}")
    return res


# ---------------------------------------------------------------------------------------------------------------------
# Exact mesh I/O (OBJ + raw glTF 2.0 GLB without axis conversion)


def write_obj(path: str | Path, verts: Sequence[Sequence[float]], faces: Sequence[Sequence[int]]) -> None:
    """Write vertices and polygon/triangle faces to an OBJ file in exact input order."""
    with open(path, "w", encoding="utf-8") as fh:
        for x, y, z in verts:
            fh.write(f"v {float(x)!r} {float(y)!r} {float(z)!r}\n")
        for f in faces:
            fh.write("f " + " ".join(str(int(idx) + 1) for idx in f) + "\n")


def read_poly_obj(path: str | Path) -> tuple[list[tuple[float, float, float]], list[list[int]]]:
    """Read OBJ vertices and faces (preserving quads / n-gons and negative relative indices)."""
    verts: list[tuple[float, float, float]] = []
    faces: list[list[int]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            s = line.split()
            if not s:
                continue
            if s[0] == "v" and len(s) >= 4:
                verts.append((float(s[1]), float(s[2]), float(s[3])))
            elif s[0] == "f" and len(s) >= 4:
                nv = len(verts)
                idxs: list[int] = []
                for tok in s[1:]:
                    raw = int(tok.split("/")[0])
                    if raw == 0 or (raw < 0 and nv + raw < 0):
                        raise ValueError(f"OBJ face index {raw} out of range in {path}")
                    idxs.append(raw - 1 if raw > 0 else nv + raw)
                faces.append(idxs)
    nv = len(verts)
    for f in faces:
        if any(i >= nv for i in f):
            raise ValueError(f"OBJ face index out of range ({nv} vertices) in {path}")
    return verts, faces


_GLTF_COMP_DTYPE = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_GLTF_TYPE_COUNT = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}


def _read_glb_accessor(gltf: dict[str, Any], bin_chunk: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    dtype = np.dtype(_GLTF_COMP_DTYPE[acc["componentType"]]).newbyteorder("<")
    ncomp = _GLTF_TYPE_COUNT[acc["type"]]
    count = int(acc["count"])
    offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    stride = int(bv.get("byteStride") or (dtype.itemsize * ncomp))
    elem_bytes = dtype.itemsize * ncomp
    if stride == elem_bytes:
        arr = np.frombuffer(bin_chunk, dtype=dtype, count=count * ncomp, offset=offset)
        return arr.reshape(count, ncomp) if ncomp > 1 else arr.copy()
    out = np.empty((count, ncomp), dtype=dtype)
    for i in range(count):
        start = offset + i * stride
        out[i] = np.frombuffer(bin_chunk, dtype=dtype, count=ncomp, offset=start)
    return out if ncomp > 1 else out.reshape(count)


def read_glb(path: str | Path) -> tuple[list[tuple[float, float, float]], list[list[int]]]:
    """Read a binary glTF 2.0 (.glb) file into raw (verts, tris) without applying any axis rotation."""
    data = Path(path).read_bytes()
    if len(data) < 20 or data[:4] != b"glTF":
        raise ValueError(f"not a valid GLB file: {path}")
    version, _length = struct.unpack_from("<II", data, 4)
    if version != 2:
        raise ValueError(f"unsupported GLB version {version}: {path}")
    pos = 12
    gltf_json: dict[str, Any] | None = None
    bin_chunk = b""
    while pos + 8 <= len(data):
        chunk_len, chunk_type = struct.unpack_from("<I4s", data, pos)
        pos += 8
        chunk = data[pos : pos + chunk_len]
        pos += chunk_len
        if chunk_type == b"JSON":
            gltf_json = json.loads(chunk.decode("utf-8"))
        elif chunk_type == b"BIN\x00":
            bin_chunk = chunk
    if gltf_json is None:
        raise ValueError(f"GLB missing JSON chunk: {path}")

    verts_all: list[np.ndarray] = []
    tris_all: list[np.ndarray] = []
    v_offset = 0
    for mesh in gltf_json.get("meshes", []):
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            if "POSITION" not in attrs:
                continue
            pos_arr = _read_glb_accessor(gltf_json, bin_chunk, attrs["POSITION"]).astype(np.float64)
            nv = len(pos_arr)
            if "indices" in prim:
                idx = _read_glb_accessor(gltf_json, bin_chunk, prim["indices"]).astype(np.int64).ravel()
            else:
                idx = np.arange(nv, dtype=np.int64)
            mode = int(prim.get("mode", 4))
            if mode != 4:
                raise ValueError(f"unsupported glTF primitive mode {mode} (only TRIANGLES=4 supported)")
            if len(idx) % 3 != 0:
                idx = idx[: (len(idx) // 3) * 3]
            if idx.size and (int(idx.min()) < 0 or int(idx.max()) >= nv):
                raise ValueError(f"GLB index out of range for {nv} vertices: {path}")
            tris = idx.reshape(-1, 3) + v_offset
            verts_all.append(pos_arr)
            tris_all.append(tris)
            v_offset += nv

    if not verts_all:
        return [], []
    V = np.vstack(verts_all)
    F = np.vstack(tris_all) if tris_all else np.zeros((0, 3), dtype=np.int64)
    return [tuple(map(float, row)) for row in V.tolist()], [list(map(int, row)) for row in F.tolist()]


def read_mesh(path: str | Path) -> tuple[list[tuple[float, float, float]], list[list[int]]]:
    """Read an .obj or .glb mesh without coordinate-axis transforms."""
    ext = Path(path).suffix.lower()
    if ext == ".obj":
        return read_poly_obj(path)
    if ext == ".glb":
        return read_glb(path)
    raise ValueError(f"unsupported mesh extension '{ext}' for {path}")


# ---------------------------------------------------------------------------------------------------------------------
# Exact triangulation / polygon mapping, exact welding, components, edge chains


def tobj_first_appearance_remap(
    verts: Sequence[Sequence[float]],
    tris: Sequence[Sequence[int]],
) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]], list[int], dict[int, int]]:
    """Compact & order vertices in exact first-appearance order in `tris`, matching `tobj::load_obj`
    used by `fymesher-core`. Preserves exact triangle count and order.

    Returns `(ordered_verts, remapped_tris, new_to_orig, orig_to_new)` where `new_to_orig[new_i] = orig_i`.
    """
    orig_to_new: dict[int, int] = {}
    new_to_orig: list[int] = []
    ordered_verts: list[tuple[float, float, float]] = []
    remapped_tris: list[tuple[int, int, int]] = []
    for t in tris:
        a, b, c = int(t[0]), int(t[1]), int(t[2])
        out_t: list[int] = []
        for vi in (a, b, c):
            ni = orig_to_new.get(vi)
            if ni is None:
                ni = len(new_to_orig)
                orig_to_new[vi] = ni
                new_to_orig.append(vi)
                p = verts[vi]
                ordered_verts.append((float(p[0]), float(p[1]), float(p[2])))
            out_t.append(ni)
        remapped_tris.append((out_t[0], out_t[1], out_t[2]))
    return ordered_verts, remapped_tris, new_to_orig, orig_to_new


def _canon_f64_bits(x: float) -> int:
    fx = float(x)
    if fx == 0.0:
        return 0
    return struct.unpack("<Q", struct.pack("<d", fx))[0]


def exact_weld_tris(
    verts: Sequence[Sequence[float]],
    tris: Sequence[Sequence[int]],
    tri_to_poly: Sequence[int] | None = None,
) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]], list[int], list[int]]:
    """Replicate `fymesher_core::TriMesh::weld(0.0)`: exact-coordinate vertex dedup in first-appearance order,
    and drop triangles whose welded vertices collapse (`a == b or b == c or a == c`).

    Returns `(new_verts, new_tris, new_tri_to_poly, vert_remap)`.
    """
    n = len(verts)
    key_to_new: dict[tuple[int, int, int], int] = {}
    new_verts: list[tuple[float, float, float]] = []
    remap: list[int] = [0] * n
    for i, p in enumerate(verts):
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        if math.isnan(x) or math.isnan(y) or math.isnan(z):
            remap[i] = len(new_verts)
            new_verts.append((x, y, z))
            continue
        k = (_canon_f64_bits(x), _canon_f64_bits(y), _canon_f64_bits(z))
        ni = key_to_new.get(k)
        if ni is None:
            ni = len(new_verts)
            key_to_new[k] = ni
            new_verts.append((x, y, z))
        remap[i] = ni

    new_tris: list[tuple[int, int, int]] = []
    new_t2p: list[int] = []
    for ti, t in enumerate(tris):
        a, b, c = remap[int(t[0])], remap[int(t[1])], remap[int(t[2])]
        if a == b or b == c or a == c:
            continue
        new_tris.append((a, b, c))
        new_t2p.append(int(tri_to_poly[ti]) if tri_to_poly is not None else ti)
    return new_verts, new_tris, new_t2p, remap


def tri_areas(verts: Sequence[Sequence[float]], tris: Sequence[Sequence[int]]) -> np.ndarray:
    """Compute per-triangle areas as float64 ndarray."""
    if len(tris) == 0:
        return np.zeros(0, dtype=np.float64)
    V = np.asarray(verts, dtype=np.float64)
    F = np.asarray(tris, dtype=np.int64)
    e1 = V[F[:, 1]] - V[F[:, 0]]
    e2 = V[F[:, 2]] - V[F[:, 0]]
    return 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)


def aggregate_tri_to_poly_float(
    tri_values: Sequence[float],
    tri_to_poly: Sequence[int],
    n_polys: int,
    tri_weights: Sequence[float] | None = None,
    default: float = 0.0,
) -> list[float]:
    """Area-weighted mean of per-triangle floats back onto original polygons `0..n_polys-1`.
    Falls back to unweighted mean when all triangles of a polygon have zero weight.
    """
    if len(tri_values) != len(tri_to_poly):
        raise ValueError(f"tri_values ({len(tri_values)}) != tri_to_poly ({len(tri_to_poly)})")
    w_sum = np.zeros(n_polys, dtype=np.float64)
    wv_sum = np.zeros(n_polys, dtype=np.float64)
    cnt = np.zeros(n_polys, dtype=np.int64)
    v_sum = np.zeros(n_polys, dtype=np.float64)

    vals = np.asarray(tri_values, dtype=np.float64)
    t2p = np.asarray(tri_to_poly, dtype=np.int64)
    wts = np.ones(len(vals), dtype=np.float64) if tri_weights is None else np.asarray(tri_weights, dtype=np.float64)

    np.add.at(w_sum, t2p, wts)
    np.add.at(wv_sum, t2p, wts * vals)
    np.add.at(cnt, t2p, 1)
    np.add.at(v_sum, t2p, vals)

    out = np.full(n_polys, float(default), dtype=np.float64)
    has_w = w_sum > 0.0
    out[has_w] = wv_sum[has_w] / w_sum[has_w]
    fallback = (~has_w) & (cnt > 0)
    out[fallback] = v_sum[fallback] / cnt[fallback]
    return out.tolist()


def aggregate_tri_to_poly_int(
    tri_values: Sequence[int],
    tri_to_poly: Sequence[int],
    n_polys: int,
    tri_weights: Sequence[float] | None = None,
    default: int = -1,
) -> list[int]:
    """Area-weighted majority vote of per-triangle integer labels back onto original polygons.
    Tie breaks deterministically by smallest integer label.
    """
    if len(tri_values) != len(tri_to_poly):
        raise ValueError(f"tri_values ({len(tri_values)}) != tri_to_poly ({len(tri_to_poly)})")
    votes: list[dict[int, float]] = [{} for _ in range(n_polys)]
    for ti, (val, pi) in enumerate(zip(tri_values, tri_to_poly)):
        w = 1.0 if tri_weights is None else float(tri_weights[ti])
        if w <= 0.0:
            w = 1e-12
        d = votes[int(pi)]
        iv = int(val)
        d[iv] = d.get(iv, 0.0) + w
    out: list[int] = [int(default)] * n_polys
    for pi, d in enumerate(votes):
        if d:
            # Largest weight; deterministic tie-break on smallest label
            out[pi] = min(d.items(), key=lambda kv: (-kv[1], kv[0]))[0]
    return out


def expand_poly_to_tri_float(poly_values: Sequence[float], tri_to_poly: Sequence[int]) -> list[float]:
    """Expand per-polygon floats onto triangulated copy faces using `tri_to_poly`."""
    return [float(poly_values[int(pi)]) for pi in tri_to_poly]


def compute_face_components(
    verts: Sequence[Sequence[float]],
    tris: Sequence[Sequence[int]],
    *,
    exact_weld: bool = True,
) -> list[int]:
    """Deterministic edge-connected face component IDs (`0..C-1`), sorted by descending face count
    (tie-break by smallest face index). Preserves exact input face count and order (degenerate faces get own or -1).
    """
    nf = len(tris)
    if nf == 0:
        return []
    if exact_weld:
        key_to_id: dict[tuple[int, int, int], int] = {}
        remap = [0] * len(verts)
        nxt = 0
        for i, p in enumerate(verts):
            k = (_canon_f64_bits(p[0]), _canon_f64_bits(p[1]), _canon_f64_bits(p[2]))
            cid = key_to_id.get(k)
            if cid is None:
                cid = nxt
                key_to_id[k] = cid
                nxt += 1
            remap[i] = cid
    else:
        remap = list(range(len(verts)))

    edge_to_faces: dict[tuple[int, int], list[int]] = {}
    for fi, t in enumerate(tris):
        a, b, c = remap[int(t[0])], remap[int(t[1])], remap[int(t[2])]
        if a == b or b == c or a == c:
            continue
        for u, v in ((a, b), (b, c), (c, a)):
            e = (u, v) if u < v else (v, u)
            edge_to_faces.setdefault(e, []).append(fi)

    adj: list[list[int]] = [[] for _ in range(nf)]
    for fids in edge_to_faces.values():
        if len(fids) < 2:
            continue
        f0 = fids[0]
        for fk in fids[1:]:
            adj[f0].append(fk)
            adj[fk].append(f0)

    raw_comp = [-1] * nf
    groups: list[list[int]] = []
    for start in range(nf):
        if raw_comp[start] != -1:
            continue
        cid = len(groups)
        q = deque([start])
        raw_comp[start] = cid
        members: list[int] = []
        while q:
            cur = q.popleft()
            members.append(cur)
            for nb in adj[cur]:
                if raw_comp[nb] == -1:
                    raw_comp[nb] = cid
                    q.append(nb)
        groups.append(members)

    # Sort deterministically: largest face count first, tie-break by smallest face index
    groups.sort(key=lambda m: (-len(m), min(m)))
    out = [0] * nf
    for new_id, members in enumerate(groups):
        for fi in members:
            out[fi] = new_id
    return out


def map_feature_edges_to_mesh_edges(
    feature_edges: Sequence[Sequence[int]],
    mesh_edge_keys: Sequence[tuple[int, int]],
) -> list[bool]:
    """Map `[u, v]` feature edge pairs from `fymesher features --weld -1 --dump` onto original Blender edges.
    Internal triangulation diagonals that are not in `mesh_edge_keys` are ignored cleanly.
    """
    feat_set = {(min(int(u), int(v)), max(int(u), int(v))) for u, v in feature_edges if int(u) != int(v)}
    return [(min(int(a), int(b)), max(int(a), int(b))) in feat_set for a, b in mesh_edge_keys]


def decompose_edge_chains(edges: Iterable[tuple[int, int]]) -> list[tuple[list[int], bool]]:
    """Decompose an arbitrary undirected edge set into simple open chains and closed loops.

    Unlike `guides_io.order_edge_chain` (which rejects disjoint or branching sets), this handles
    multiple disjoint loops/chains and splits cleanly at junction vertices (degree != 2), returning
    `[(vertex_indices, is_closed), ...]` in deterministic sorted order.
    """
    canon: set[tuple[int, int]] = set()
    for a, b in edges:
        u, v = int(a), int(b)
        if u != v:
            canon.add((u, v) if u < v else (v, u))
    if not canon:
        return []

    adj: dict[int, list[int]] = {}
    for u, v in sorted(canon):
        adj.setdefault(u, []).append(v)
        adj.setdefault(v, []).append(u)

    visited_edges: set[tuple[int, int]] = set()
    chains: list[tuple[list[int], bool]] = []

    def _edge_key(u: int, v: int) -> tuple[int, int]:
        return (u, v) if u < v else (v, u)

    # 1. Start open chains (or junction-to-junction paths) at all vertices with degree != 2
    terminals = sorted(v for v, nbs in adj.items() if len(nbs) != 2)
    for start in terminals:
        for nb in adj[start]:
            ek = _edge_key(start, nb)
            if ek in visited_edges:
                continue
            visited_edges.add(ek)
            path = [start, nb]
            cur = nb
            while len(adj[cur]) == 2:
                n0, n1 = adj[cur]
                nxt = n1 if n0 == path[-2] else n0
                ek2 = _edge_key(cur, nxt)
                if ek2 in visited_edges:
                    break
                visited_edges.add(ek2)
                path.append(nxt)
                cur = nxt
            closed = len(path) >= 4 and path[0] == path[-1]
            if closed:
                path.pop()
            chains.append((path, closed))

    # 2. Remaining unvisited edges must belong to pure degree-2 cycles
    for u, v in sorted(canon):
        ek = (u, v)
        if ek in visited_edges:
            continue
        visited_edges.add(ek)
        path = [u, v]
        cur = v
        closed = False
        while True:
            nxt_cands = [x for x in adj[cur] if _edge_key(cur, x) not in visited_edges]
            if not nxt_cands:
                if u in adj[cur] and len(path) >= 3:
                    closed = True
                break
            nxt = min(nxt_cands)
            visited_edges.add(_edge_key(cur, nxt))
            if nxt == u:
                closed = True
                break
            path.append(nxt)
            cur = nxt
        chains.append((path, closed))

    chains.sort(key=lambda item: (not item[1], -len(item[0]), item[0][0]))
    return chains


def write_weights_json(
    path: str | Path,
    face_weights: Sequence[float],
    *,
    locked: Sequence[bool] | None = None,
    crease_edges: Sequence[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Validate and write a `fymesher decimate --weights` JSON file."""
    fw: list[float] = []
    for i, w in enumerate(face_weights):
        val = float(w)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"face_weights[{i}] must be finite and >= 0, got {w!r}")
        fw.append(val)
    payload: dict[str, Any] = {"face_weights": fw}
    if locked is not None:
        payload["locked"] = [bool(x) for x in locked]
    if crease_edges is not None:
        payload["crease_edges"] = [[int(u), int(v)] for u, v in crease_edges if int(u) != int(v)]
    Path(path).write_text(json.dumps(payload), encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------------------------------------------------
# Structure labels (fym_term_id / fym_term_kind) & Ring landmarks (fym_landmark)


def _fit_plane_np(X: np.ndarray, N: np.ndarray, tol: float) -> float | None:
    if len(X) < 3:
        return None
    c = X.mean(axis=0)
    _, _, vt = np.linalg.svd(X - c, full_matrices=False)
    n = vt[-1]
    n = n / max(float(np.linalg.norm(n)), 1e-12)
    d = np.abs((X - c) @ n)
    ang = 1.0 - np.abs(N @ n)
    if float(np.percentile(d, 90)) <= tol and float(np.percentile(ang, 90)) <= 0.08:
        return float(np.mean(d))
    return None


def _fit_sphere_np(X: np.ndarray, N: np.ndarray, tol: float, diag: float) -> float | None:
    if len(X) < 8:
        return None
    A = np.column_stack([2.0 * X, np.ones(len(X))])
    b = np.sum(X * X, axis=1)
    try:
        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    c = sol[:3]
    r2 = float(np.dot(c, c) + sol[3])
    if r2 <= 0.0:
        return None
    r = math.sqrt(r2)
    if r < 0.02 * diag or r > 5.0 * diag:
        return None
    diff = X - c
    dl = np.linalg.norm(diff, axis=1)
    err = np.abs(dl - r)
    ndot = np.abs(np.sum(diff * N, axis=1) / np.maximum(dl, 1e-12))
    if float(np.percentile(err, 90)) <= tol and float(np.percentile(1.0 - ndot, 90)) <= 0.12:
        return float(np.mean(err))
    return None


def _fit_cylinder_np(X: np.ndarray, N: np.ndarray, tol: float, diag: float) -> float | None:
    if len(X) < 8:
        return None
    # Cylinder normals lie in a plane orthogonal to the axis -> smallest eigenvector of N^T N
    cov = (N.T @ N) / len(N)
    evals, evecs = np.linalg.eigh(cov)
    if evals[0] > 0.05:
        return None
    axis = evecs[:, 0]
    axis /= max(float(np.linalg.norm(axis)), 1e-12)
    if float(np.percentile(np.abs(N @ axis), 90)) > 0.18:
        return None
    ref = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(axis, ref)
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    px, py = X @ u, X @ v
    A = np.column_stack([2.0 * px, 2.0 * py, np.ones(len(X))])
    b = px * px + py * py
    try:
        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cx, cy = float(sol[0]), float(sol[1])
    r2 = cx * cx + cy * cy + float(sol[2])
    if r2 <= 0.0:
        return None
    r = math.sqrt(r2)
    if r < 0.01 * diag or r > 5.0 * diag:
        return None
    rho = np.hypot(px - cx, py - cy)
    err = np.abs(rho - r)
    if float(np.percentile(err, 90)) <= tol:
        return float(np.mean(err))
    return None


def _structure_labels_numpy_fallback(
    obj_path: Path,
    cli_exe: str | None,
    timeout_s: float,
    work_dir: Path,
    angle_deg: float = 35.0,
) -> dict[str, Any]:
    verts, tris = read_poly_obj(obj_path)
    V = np.asarray(verts, dtype=np.float64)
    F = np.asarray(tris, dtype=np.int64)
    nf = len(F)
    if nf == 0:
        return {"backend": "builtin_numpy_fallback", "term_id": [], "term_kind": [], "terms": []}

    feat_edges: set[tuple[int, int]] = set()
    if cli_exe:
        dump = work_dir / "struct_feat.json"
        run_cli(
            ["features", str(obj_path), "--weld", "-1", "--mode", "dihedral", "--angle", str(angle_deg), "--dump", str(dump)],
            timeout_s=timeout_s,
            exe=cli_exe,
        )
        data = json.loads(dump.read_text(encoding="utf-8"))
        feat_edges = {(min(int(u), int(v)), max(int(u), int(v))) for u, v in data.get("edges", [])}
    else:
        # Pure-numpy dihedral feature detection when CLI is absent
        e1 = V[F[:, 1]] - V[F[:, 0]]
        e2 = V[F[:, 2]] - V[F[:, 0]]
        fn = np.cross(e1, e2)
        fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
        cos_thr = math.cos(math.radians(angle_deg))
        em: dict[tuple[int, int], list[int]] = {}
        for fi, (a, b, c) in enumerate(F.tolist()):
            for u, v in ((a, b), (b, c), (c, a)):
                em.setdefault((u, v) if u < v else (v, u), []).append(fi)
        for ek, fids in em.items():
            if len(fids) != 2 or float(np.dot(fn[fids[0]], fn[fids[1]])) < cos_thr:
                feat_edges.add(ek)

    # Flood-fill across non-feature manifold edges
    em2: dict[tuple[int, int], list[int]] = {}
    for fi, (a, b, c) in enumerate(F.tolist()):
        for u, v in ((a, b), (b, c), (c, a)):
            ek = (u, v) if u < v else (v, u)
            if ek not in feat_edges:
                em2.setdefault(ek, []).append(fi)
    adj: list[list[int]] = [[] for _ in range(nf)]
    for fids in em2.values():
        if len(fids) == 2:
            adj[fids[0]].append(fids[1])
            adj[fids[1]].append(fids[0])

    reg = [-1] * nf
    regions: list[list[int]] = []
    for s in range(nf):
        if reg[s] != -1:
            continue
        rid = len(regions)
        q = deque([s])
        reg[s] = rid
        mem = []
        while q:
            cur = q.popleft()
            mem.append(cur)
            for nb in adj[cur]:
                if reg[nb] == -1:
                    reg[nb] = rid
                    q.append(nb)
        regions.append(mem)

    e1 = V[F[:, 1]] - V[F[:, 0]]
    e2 = V[F[:, 2]] - V[F[:, 0]]
    fn = np.cross(e1, e2)
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    cen = V[F].mean(axis=1)
    diag = float(np.linalg.norm(V.max(axis=0) - V.min(axis=0)))
    h = float(np.median(np.linalg.norm(e1, axis=1)))
    tol = max(1.5 * h, 0.015 * diag, 1e-6)

    regions.sort(key=lambda m: (-len(m), min(m)))
    term_id = [0] * nf
    term_kind = [0] * nf
    terms: list[dict[str, Any]] = []
    next_tid = 1
    for mem in regions:
        idx = np.asarray(mem, dtype=np.int64)
        X, N = cen[idx], fn[idx]
        kind = "residual"
        if _fit_plane_np(X, N, tol) is not None:
            kind = "plane"
        elif _fit_cylinder_np(X, N, tol, diag) is not None:
            kind = "cylinder"
        elif _fit_sphere_np(X, N, tol, diag) is not None:
            kind = "sphere"
        if kind != "residual":
            tid = next_tid
            next_tid += 1
            kint = TERM_KIND_TO_INT[kind]
            for fi in mem:
                term_id[fi] = tid
                term_kind[fi] = kint
            terms.append({"term_id": tid, "kind": kind, "kind_int": kint, "faces": len(mem)})
    return {"backend": "builtin_numpy_fallback", "term_id": term_id, "term_kind": term_kind, "terms": terms}


def run_structure_labels(
    obj_path: str | Path,
    cli_exe: str | None = None,
    *,
    timeout_s: float = 120.0,
    angle_deg: float = 35.0,
    temp_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Compute per-triangle `term_id` (0=residual, 1..K=term) and `term_kind` (int code) on a triangulated OBJ.
    Prefers `scripts/spikes/structure/pipeline.py` via subprocess when available, with a pure-numpy fallback.
    """
    obj_p = Path(obj_path)
    cli = cli_exe or find_cli()
    root = repo_root()
    py = find_spike_python()
    with tempfile.TemporaryDirectory(prefix="fym_struct_", dir=str(temp_dir) if temp_dir else None) as td:
        tdir = Path(td)
        if root is not None and py is not None and cli is not None and (root / "scripts/spikes/structure/pipeline.py").is_file():
            out_json = tdir / "struct_out.json"
            worker = tdir / "run_struct.py"
            worker.write_text(
                "\n".join([
                    "import json, sys",
                    "from pathlib import Path",
                    "import numpy as np",
                    f"sys.path.insert(0, {str(root / 'scripts/spikes/structure')!r})",
                    "import common, pipeline",
                    "obj_p, cli_p, out_p, angle = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), float(sys.argv[4])",
                    "V, F = common.load_obj(obj_p)",
                    "nf = len(F)",
                    "if nf == 0:",
                    "    out_p.write_text(json.dumps({'backend':'structure_spike','term_id':[],'term_kind':[],'terms':[]}))",
                    "    raise SystemExit(0)",
                    "el = np.linalg.norm(V[F[:, 0]] - V[F[:, 1]], axis=1)",
                    "h = float(np.median(el))",
                    "size = float(np.linalg.norm(V.max(0) - V.min(0)))",
                    "import subprocess",
                    "dump = out_p.parent / 'feat_raw.json'",
                    "subprocess.run([str(cli_p), 'features', str(obj_p), '--weld', '-1', '--mode', 'dihedral', '--angle', str(angle), '--dump', str(dump)], check=True, capture_output=True)",
                    "raw_e = json.loads(dump.read_text()).get('edges', [])",
                    "E = np.asarray(raw_e, dtype=np.int64).reshape(-1, 2) if raw_e else np.zeros((0, 2), dtype=np.int64)",
                    "lab = common.segment_regions(V, F, E)[0]",
                    "fn, _ = common.face_normals(V, F)",
                    "cen = V[F].mean(1)",
                    "fa, fb, _ = common.face_pairs(F)",
                    "if len(fa) > 0 and int(lab.max()) < 2:",
                    "    lab = pipeline.split_unexplained(lab, cen, fn, h, size, np.random.default_rng(1234), fa, fb, 120)",
                    "tol = max(1.0 * h, 0.008 * size, 1e-6)",
                    "kind_map = {'plane': 1, 'cyl': 2, 'cylinder': 2, 'cone': 3, 'sphere': 4, 'box': 5, 'extrusion': 6, 'revolve': 7}",
                    "reg_ids = sorted(range(int(lab.max()) + 1), key=lambda r: (-int((lab == r).sum()), r))",
                    "term_id = [0] * nf",
                    "term_kind = [0] * nf",
                    "terms = []",
                    "tid = 1",
                    "for r in reg_ids:",
                    "    fidx = np.nonzero(lab == r)[0]",
                    "    if len(fidx) < 2:",
                    "        continue",
                    "    ch = pipeline.choose(pipeline.fit_all(cen[fidx], fn[fidx]), tol, size) if len(fidx) >= 8 else None",
                    "    if ch is None:",
                    "        # Small exact planar face (e.g. box side of 2 tris)",
                    "        c0 = cen[fidx].mean(0)",
                    "        n0 = fn[fidx].mean(0)",
                    "        nl = float(np.linalg.norm(n0))",
                    "        if nl > 0.99:",
                    "            n0 /= nl",
                    "            if float(np.max(np.abs((cen[fidx] - c0) @ n0))) <= tol and float(np.min(np.abs(fn[fidx] @ n0))) > 0.98:",
                    "                ch = ('plane', {'c': c0, 'n': n0})",
                    "    if ch is not None:",
                    "        kstr = 'cylinder' if ch[0] == 'cyl' else ch[0]",
                    "        kint = kind_map.get(kstr, 0)",
                    "        if kint > 0:",
                    "            for fi in fidx.tolist():",
                    "                term_id[fi] = tid",
                    "                term_kind[fi] = kint",
                    "            terms.append({'term_id': tid, 'kind': kstr, 'kind_int': kint, 'faces': int(len(fidx))})",
                    "            tid += 1",
                    "out_p.write_text(json.dumps({'backend':'structure_spike','term_id':term_id,'term_kind':term_kind,'terms':terms}))",
                ]),
                encoding="utf-8",
            )
            try:
                res = subprocess.run(
                    [py, str(worker), str(obj_p), cli, str(out_json), str(angle_deg)],
                    capture_output=True,
                    text=True,
                    timeout=float(timeout_s),
                )
                if res.returncode == 0 and out_json.is_file():
                    return json.loads(out_json.read_text(encoding="utf-8"))
            except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError):
                pass
        return _structure_labels_numpy_fallback(obj_p, cli, timeout_s, tdir, angle_deg=angle_deg)


def _persistent_extrema_uf(
    field: np.ndarray,
    nbrs: list[list[int]],
    Vn: np.ndarray,
    mode: str = "max",
    min_pers_rel: float = 0.14,
    min_sep: float = 0.08,
    max_keep: int = 12,
) -> list[dict[str, Any]]:
    """0D topological persistence on vertex graph (elder-rule Union-Find, matching scripts/spikes/rings/landmarks.py)."""
    n = len(field)
    if n == 0:
        return []
    f = field.astype(np.float64) if mode == "max" else (-field.astype(np.float64))
    p02, p98 = np.percentile(f, [2.0, 98.0])
    scale = float(p98 - p02)
    if scale < 1e-9:
        return []

    order = np.argsort(-f, kind="mergesort")
    parent = np.full(n, -1, dtype=np.int64)
    comp_birth = np.full(n, -1, dtype=np.int64)
    active = np.zeros(n, dtype=bool)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    deaths: list[tuple[int, float, float]] = []
    for v in order:
        vi = int(v)
        active[vi] = True
        parent[vi] = vi
        comp_birth[vi] = vi
        adj_roots = {find(nb) for nb in nbrs[vi] if active[nb]}
        if not adj_roots:
            continue
        roots = sorted(adj_roots, key=lambda r: (f[comp_birth[r]], -comp_birth[r]), reverse=True)
        elder = roots[0]
        parent[vi] = elder
        for r in roots[1:]:
            bv = int(comp_birth[r])
            deaths.append((bv, float(f[bv]), float(f[vi])))
            parent[r] = elder

    seen = {d[0] for d in deaths}
    top = int(comp_birth[find(int(order[0]))])
    if top not in seen:
        deaths.append((top, float(f[top]), float(f[int(order[-1])])))

    cands = []
    for bv, bf, sf in deaths:
        pers_rel = (bf - sf) / scale
        if pers_rel >= min_pers_rel:
            cands.append((pers_rel, bf, bv, sf))
    cands.sort(key=lambda x: (x[0], x[1]), reverse=True)

    kept: list[dict[str, Any]] = []
    for pers_rel, bf, bv, sf in cands:
        p = Vn[bv]
        if any(float(np.linalg.norm(p - Vn[k["vertex"]])) < min_sep for k in kept):
            continue
        half_lvl = sf + 0.5 * (bf - sf)
        basin = [bv]
        vis = {bv}
        head = 0
        max_b = max(12, n // 15)
        while head < len(basin) and len(basin) < max_b:
            cur = basin[head]
            head += 1
            for nb in nbrs[cur]:
                if nb not in vis and f[nb] >= half_lvl:
                    vis.add(nb)
                    basin.append(nb)
        kept.append({"vertex": bv, "persistence_rel": float(pers_rel), "basin": basin})
        if len(kept) >= max_keep:
            break
    return kept


def _ring_landmarks_numpy_fallback(
    obj_path: Path,
    cli_exe: str | None,
    timeout_s: float,
    work_dir: Path,
) -> dict[str, Any]:
    verts, tris = read_poly_obj(obj_path)
    V = np.asarray(verts, dtype=np.float64)
    F = np.asarray(tris, dtype=np.int64)
    nv = len(V)
    if nv == 0 or len(F) == 0:
        return {"backend": "builtin_persistence", "vertex_landmark_id": [], "vertex_landmark_kind": [], "landmarks": []}

    lo, hi = V.min(axis=0), V.max(axis=0)
    diag = max(float(np.linalg.norm(hi - lo)), 1e-9)
    Vn = (V - 0.5 * (lo + hi)) / diag

    nbr_sets: list[set[int]] = [set() for _ in range(nv)]
    for a, b, c in F.tolist():
        nbr_sets[a].update((b, c))
        nbr_sets[b].update((a, c))
        nbr_sets[c].update((a, b))
    nbrs = [sorted(s) for s in nbr_sets]

    # Vertex normals (area-weighted)
    e1 = Vn[F[:, 1]] - Vn[F[:, 0]]
    e2 = Vn[F[:, 2]] - Vn[F[:, 0]]
    fn = np.cross(e1, e2)
    vn = np.zeros((nv, 3), dtype=np.float64)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)

    # Signed umbrella mean curvature (positive = convex protrusion, negative = concave socket)
    H = np.zeros(nv, dtype=np.float64)
    for vi, nb in enumerate(nbrs):
        if nb:
            lap = Vn[vi] - Vn[nb].mean(axis=0)
            H[vi] = float(np.dot(lap, vn[vi]))
    # Smooth 2 passes
    for _ in range(2):
        H2 = H.copy()
        for vi, nb in enumerate(nbrs):
            if nb:
                H2[vi] = 0.5 * H[vi] + 0.5 * float(H[nb].mean())
        H = H2

    # Optional visibility AO field (1 - vis_score) via CLI for socket reinforcement
    ao = np.zeros(nv, dtype=np.float64)
    if cli_exe:
        sp = work_dir / "lm_vis.json"
        try:
            run_cli(["visibility", str(obj_path), "--dirs", "32", "--scores", str(sp)], timeout_s=timeout_s, exe=cli_exe)
            scores = np.asarray(json.loads(sp.read_text(encoding="utf-8"))["score"], dtype=np.float64)
            cnt = np.zeros(nv, dtype=np.float64)
            for k in range(3):
                np.add.at(ao, F[:, k], 1.0 - scores)
                np.add.at(cnt, F[:, k], 1.0)
            ao = np.where(cnt > 0, ao / np.maximum(cnt, 1.0), 0.0)
        except RuntimeError:
            pass

    sockets = _persistent_extrema_uf(H, nbrs, Vn, mode="min", min_pers_rel=0.22, min_sep=0.10, max_keep=6)
    protrusions = _persistent_extrema_uf(H, nbrs, Vn, mode="max", min_pers_rel=0.22, min_sep=0.10, max_keep=6)
    ao_sockets = _persistent_extrema_uf(ao, nbrs, Vn, mode="max", min_pers_rel=0.25, min_sep=0.10, max_keep=4)

    all_lm: list[dict[str, Any]] = []
    for kind, lst in (("socket", sockets + ao_sockets), ("protrusion", protrusions)):
        for item in lst:
            p = Vn[item["vertex"]]
            if any(float(np.linalg.norm(p - Vn[ex["vertex"]])) < 0.08 for ex in all_lm):
                continue
            all_lm.append({
                "id": len(all_lm) + 1,
                "kind": kind,
                "kind_int": LANDMARK_KIND_TO_INT[kind],
                "vertex": int(item["vertex"]),
                "pos_world": V[item["vertex"]].tolist(),
                "persistence_rel": round(float(item["persistence_rel"]), 4),
                "basin": [int(v) for v in item["basin"]],
            })

    v_lid = [0] * nv
    v_lkind = [0] * nv
    for lm in all_lm:
        lid, kint = lm["id"], lm["kind_int"]
        for vi in lm["basin"]:
            if v_lid[vi] == 0:
                v_lid[vi] = lid
                v_lkind[vi] = kint
        v_lid[lm["vertex"]] = lid
        v_lkind[lm["vertex"]] = kint

    public_lms = [{k: v for k, v in lm.items() if k != "basin"} for lm in all_lm]
    return {
        "backend": "builtin_persistence",
        "vertex_landmark_id": v_lid,
        "vertex_landmark_kind": v_lkind,
        "landmarks": public_lms,
    }


def run_ring_landmarks(
    obj_path: str | Path,
    cli_exe: str | None = None,
    *,
    timeout_s: float = 120.0,
    temp_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Compute per-vertex ring landmarks (`0` = none, `1..K` = landmark ID) on a triangulated OBJ.
    Prefers `scripts/spikes/rings` via subprocess when `igl` is importable in FYMESHER_PYTHON, else
    runs the built-in 0D persistent-extrema extractor matching `landmarks.py`.
    """
    obj_p = Path(obj_path)
    cli = cli_exe or find_cli()
    root = repo_root()
    py = find_spike_python()
    with tempfile.TemporaryDirectory(prefix="fym_rings_", dir=str(temp_dir) if temp_dir else None) as td:
        tdir = Path(td)
        if root is not None and py is not None and cli is not None and (root / "scripts/spikes/rings/landmarks.py").is_file():
            out_json = tdir / "rings_out.json"
            worker = tdir / "run_rings.py"
            worker.write_text(
                "\n".join([
                    "import json, sys",
                    "from pathlib import Path",
                    "import numpy as np",
                    f"sys.path.insert(0, {str(root / 'scripts/spikes/rings')!r})",
                    "import common, scalar_fields, landmarks",
                    "obj_p, cli_p, out_p = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])",
                    "md = common.load_clean_mesh(obj_p, keep_largest_component=False)",
                    "fields = scalar_fields.compute_all_scalar_fields(md, cli_p, out_p.parent, tag='lm')",
                    "sym = landmarks.detect_bilateral_symmetry(md)",
                    "per_f = landmarks.extract_landmarks_per_field(md, fields, sym)",
                    "fused = per_f['fused']",
                    "kind_map = {'socket': 1, 'protrusion': 2, 'handle': 3}",
                    "v_lid = [0] * len(md.V)",
                    "v_lkind = [0] * len(md.V)",
                    "pub = []",
                    "for i, lm in enumerate(fused, start=1):",
                    "    kint = kind_map.get(lm.kind, 1)",
                    "    for vi in (lm.basin_vertices or [lm.vertex]):",
                    "        if 0 <= vi < len(v_lid) and v_lid[vi] == 0:",
                    "            v_lid[vi] = i",
                    "            v_lkind[vi] = kint",
                    "    d = lm.to_public_dict()",
                    "    d['id_int'] = i",
                    "    pub.append(d)",
                    "out_p.write_text(json.dumps({'backend':'rings_spike','vertex_landmark_id':v_lid,'vertex_landmark_kind':v_lkind,'landmarks':pub}))",
                ]),
                encoding="utf-8",
            )
            try:
                res = subprocess.run(
                    [py, str(worker), str(obj_p), cli, str(out_json)],
                    capture_output=True,
                    text=True,
                    timeout=float(timeout_s),
                )
                if res.returncode == 0 and out_json.is_file():
                    data = json.loads(out_json.read_text(encoding="utf-8"))
                    # Ensure vertex count matches raw input OBJ (rings load_clean_mesh may weld)
                    raw_v, _ = read_poly_obj(obj_p)
                    if len(data.get("vertex_landmark_id", [])) == len(raw_v):
                        return data
            except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError):
                pass
        return _ring_landmarks_numpy_fallback(obj_p, cli, timeout_s, tdir)
