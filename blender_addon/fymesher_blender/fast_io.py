"""FYM-B6: the fast mesh files of the Blender bridge (numpy only, no bpy; importable without Blender).

Every function here works on whole numpy buffers: there is no per-vertex / per-face Python loop (the only Python loops
run over attribute layers, materials, glTF primitives and header lines). The bpy side is `fast_mesh.py`.

Files (the CLI reads all three; it writes OBJ and GLB only, so results come back as OBJ or GLB):

* PLY (binary little endian), written by `write_ply`: `vertex` (float x y z) + `face` (`list int int
  vertex_indices`). With `MeshData.attrs` / edges it is also the LOSSLESS container of a Blender mesh: extra elements
  `fym_poly` (loop_total), `fym_edge` (2 ints), `fym_corner_edge` and one `fym_attr<k>` element per attribute
  (raw values), described by one `comment fym_meta <json>` header line. The CLI's PLY reader (crates/fymesher-core
  src/io_ply.rs) reads `vertex` + `face` and skips every other element, so the same file is a valid CLI input.
* GLB, written by `write_glb`: what the glTF exporter wrote for the attribute boxes (Y-up, one primitive per
  material, glTF vertices = the distinct (vertex, normal, UVs, colour) corner tuples, TEXCOORD_0..3 with V flipped,
  NORMAL, COLOR_0 as linear float RGBA, the object's world matrix as the node matrix). `read_glb_full` reads any
  triangle GLB back (node matrices applied, Z-up).
* OBJ: `read_obj_fast` parses `v` / `f` lines (quads and n-gons kept, `a/b/c` tokens and negative indices handled)
  with byte masks + `np.fromstring`; `write_obj_fast` writes `repr`-exact coordinates for the scripts that read
  only OBJ (scripts/structure/run.py).
"""

from __future__ import annotations

import json
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

BRIDGE_TAG = "fymesher-blender-bridge 1"

# Blender attribute data type -> (numpy dtype, components, foreach field). BYTE_COLOR is carried as its sRGB floats
# (`color_srgb`: byte / 255, exact both ways); STRING is not carried.
ATTR_TYPES: dict[str, tuple[str, int, str]] = {
    "FLOAT": ("<f4", 1, "value"),
    "INT": ("<i4", 1, "value"),
    "FLOAT_VECTOR": ("<f4", 3, "vector"),
    "FLOAT_COLOR": ("<f4", 4, "color"),
    "BYTE_COLOR": ("<f4", 4, "color_srgb"),
    "FLOAT2": ("<f4", 2, "vector"),
    "BOOLEAN": ("u1", 1, "value"),
    "INT8": ("i1", 1, "value"),
    "INT16_2D": ("<i2", 2, "value"),
    "INT32_2D": ("<i4", 2, "value"),
    "QUATERNION": ("<f4", 4, "value"),
    "FLOAT4X4": ("<f4", 16, "value"),
}
_PLY_SCALAR = {"<f4": "float", "<i4": "int", "u1": "uchar", "i1": "char", "<i2": "short", "<f8": "double",
               "<u4": "uint", "<u2": "ushort"}
_PLY_DTYPE = {"float": "<f4", "float32": "<f4", "int": "<i4", "int32": "<i4", "uchar": "u1", "uint8": "u1",
              "char": "i1", "int8": "i1", "short": "<i2", "int16": "<i2", "ushort": "<u2", "uint16": "<u2",
              "uint": "<u4", "uint32": "<u4", "double": "<f8", "float64": "<f8"}


@dataclass
class Attr:
    name: str
    domain: str  # POINT / EDGE / FACE / CORNER
    data_type: str  # a key of ATTR_TYPES
    values: np.ndarray  # (count,) or (count, comps), dtype of ATTR_TYPES


@dataclass
class MeshData:
    """A polygon mesh as flat buffers (Blender's own layout)."""

    positions: np.ndarray  # (V, 3) float32
    corner_verts: np.ndarray  # (L,) int32
    poly_sizes: np.ndarray  # (F,) int32
    edges: np.ndarray | None = None  # (E, 2) int32 (None: Blender computes them)
    corner_edges: np.ndarray | None = None  # (L,) int32, only with `edges`
    attrs: list[Attr] = field(default_factory=list)
    materials: list[str] = field(default_factory=list)  # material slot names ("" = empty slot)
    meta: dict[str, Any] = field(default_factory=dict)  # active UV / colour names, the matrix, ...

    @property
    def loop_starts(self) -> np.ndarray:
        s = np.zeros(len(self.poly_sizes), dtype=np.int32)
        if len(s) > 1:
            np.cumsum(self.poly_sizes[:-1], out=s[1:])
        return s

    def attr(self, name: str) -> Attr | None:
        return next((a for a in self.attrs if a.name == name), None)


def _ensure(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def indices_to_int32(idx: np.ndarray) -> np.ndarray:
    """FYM-F3 (LD4-2): index array -> int32 for Blender; an index beyond 2^31-1 is refused, never wrapped."""
    idx = np.asarray(idx).reshape(-1)
    _ensure(len(idx) == 0 or int(idx.max()) <= np.iinfo(np.int32).max, "vertex index beyond 2^31-1: Blender meshes cannot hold it")
    return idx.astype(np.int32)


def check_topology(md: MeshData) -> None:
    """Indices in range, sizes >= 3, buffers consistent (numpy; before anything reaches Blender's C code)."""
    nv, nl = len(md.positions), len(md.corner_verts)
    _ensure(md.positions.ndim == 2 and md.positions.shape[1] == 3, "positions must be (V, 3)")
    _ensure(int(md.poly_sizes.sum()) == nl, f"poly sizes sum {int(md.poly_sizes.sum())} != corners {nl}")
    if len(md.poly_sizes):
        _ensure(int(md.poly_sizes.min()) >= 3, "a polygon has fewer than 3 corners")
    if nl:
        _ensure(int(md.corner_verts.min()) >= 0 and int(md.corner_verts.max()) < nv,
                f"a corner vertex index is out of range [0, {nv})")
    if not np.isfinite(md.positions).all():
        raise ValueError("a vertex position is NaN or infinite")


def degenerate_polys(md: MeshData) -> int:
    """Polygons that repeat a vertex on two consecutive corners (Blender's `validate` removes them)."""
    cv = md.corner_verts
    if len(cv) == 0:
        return 0
    nxt = np.arange(1, len(cv) + 1)
    starts = md.loop_starts
    nxt[starts + md.poly_sizes - 1] = starts
    return int(np.count_nonzero(cv == cv[nxt]))


def tri_mesh_data(positions, tris) -> MeshData:
    tris = np.ascontiguousarray(tris, dtype=np.int32).reshape(-1, 3)
    return MeshData(np.ascontiguousarray(positions, dtype=np.float32).reshape(-1, 3), tris.reshape(-1),
                    np.full(len(tris), 3, dtype=np.int32))


# ---------------------------------------------------------------------------------------------------------------------
# PLY


def _face_block(sizes: np.ndarray, corner_verts: np.ndarray) -> np.ndarray:
    """The int32 body of `list int int vertex_indices`: per face [n, v0 .. v(n-1)]."""
    nf, nl = len(sizes), len(corner_verts)
    if nf and int(sizes.min()) == int(sizes.max()):
        k = int(sizes[0])
        out = np.empty((nf, k + 1), dtype="<i4")
        out[:, 0] = k
        out[:, 1:] = corner_verts.reshape(nf, k)
        return out.reshape(-1)
    out = np.empty(nf + nl, dtype="<i4")
    starts = np.zeros(nf, dtype=np.int64)
    if nf > 1:
        np.cumsum(sizes[:-1], out=starts[1:])
    cpos = starts + np.arange(nf)
    out[cpos] = sizes
    out[np.arange(nl) + np.repeat(np.arange(nf) + 1, sizes)] = corner_verts
    return out


def write_ply(path, md: MeshData, *, container: bool = True) -> int:
    """Write `md` as binary PLY; `container=False` writes only `vertex` + `face` (the CLI's input). Returns bytes."""
    check_topology(md)
    pos = np.ascontiguousarray(md.positions, dtype="<f4")
    sizes = np.ascontiguousarray(md.poly_sizes, dtype="<i4")
    cv = np.ascontiguousarray(md.corner_verts, dtype="<i4")
    head = ["ply", "format binary_little_endian 1.0", f"comment {BRIDGE_TAG}"]
    blocks: list[np.ndarray] = []
    extra_elems: list[tuple[str, int, list[tuple[str, str]], np.ndarray]] = []
    if container:
        meta = dict(md.meta)
        meta["loops"] = int(len(cv))
        meta["materials"] = list(md.materials)
        meta["attrs"] = [{"name": a.name, "domain": a.domain, "type": a.data_type} for a in md.attrs]
        head.append("comment fym_meta " + json.dumps(meta, separators=(",", ":"), sort_keys=True))
        extra_elems.append(("fym_poly", len(sizes), [("int", "loop_total")], sizes))
        if md.edges is not None:
            extra_elems.append(("fym_edge", len(md.edges), [("int", "v0"), ("int", "v1")],
                                np.ascontiguousarray(md.edges, dtype="<i4")))
            if md.corner_edges is not None:
                extra_elems.append(("fym_corner_edge", len(md.corner_edges), [("int", "e")],
                                    np.ascontiguousarray(md.corner_edges, dtype="<i4")))
        for k, a in enumerate(md.attrs):
            dt, comps, _f = ATTR_TYPES[a.data_type]
            vals = np.ascontiguousarray(a.values, dtype=dt)
            n = len(vals)
            props = [(_PLY_SCALAR[dt], f"c{i}") for i in range(comps)]
            extra_elems.append((f"fym_attr{k}", n, props, vals))
    head += [f"element vertex {len(pos)}", "property float x", "property float y", "property float z",
             f"element face {len(sizes)}", "property list int int vertex_indices"]
    for name, n, props, _v in extra_elems:
        head.append(f"element {name} {n}")
        head += [f"property {t} {p}" for t, p in props]
    head.append("end_header")
    blocks = [pos.reshape(-1), _face_block(sizes, cv)] + [v.reshape(-1) for _n, _c, _p, v in extra_elems]
    with open(path, "wb") as fh:
        fh.write(("\n".join(head) + "\n").encode("ascii"))
        for b in blocks:
            fh.write(memoryview(np.ascontiguousarray(b)).cast("B"))
    return Path(path).stat().st_size


def _ply_header(data: bytes) -> tuple[list[str], int]:
    end = data.find(b"end_header")
    _ensure(data[:3] == b"ply" and end > 0, "not a PLY file")
    nl = data.index(b"\n", end)
    return data[:end].decode("ascii", "replace").splitlines(), nl + 1


def read_ply(path) -> MeshData:
    """Read a binary little-endian PLY with fixed-size elements + one `face` list element: our container exactly
    (every `fym_*` element), any other such PLY as positions + polygons (uniform face sizes, or a `fym_poly` element).
    Other layouts raise ValueError (callers fall back)."""
    data = Path(path).read_bytes()
    lines, off = _ply_header(data)
    _ensure(any(ln.strip() == "format binary_little_endian 1.0" for ln in lines), "only binary_little_endian PLY")
    elems: list[dict[str, Any]] = []
    meta: dict[str, Any] = {}
    for ln in lines[1:]:
        t = ln.split()
        if not t:
            continue
        if t[0] == "comment" and len(t) > 2 and t[1] == "fym_meta":
            meta = json.loads(ln.split(" ", 2)[2])
        elif t[0] == "element":
            elems.append({"name": t[1], "n": int(t[2]), "props": []})
        elif t[0] == "property":
            if t[1] == "list":
                elems[-1]["props"].append(("list", _PLY_DTYPE[t[2]], _PLY_DTYPE[t[3]], t[4]))
            else:
                elems[-1]["props"].append((t[2], _PLY_DTYPE[t[1]]))
    out: dict[str, np.ndarray] = {}
    for e in elems:
        props = e["props"]
        if props and props[0][0] == "list":
            _ensure(e["name"] == "face" and len(props) == 1 and props[0][1] == "<i4" and props[0][2] == "<i4",
                    "only a face element with one 'list int int' property is read fast")
            nf = e["n"]
            nl = meta.get("loops")
            if nl is None:  # uniform polygon size: read the first count
                k = int(np.frombuffer(data, "<i4", 1, off)[0]) if nf else 3
                nl = nf * k
            body = np.frombuffer(data, "<i4", nf + nl, off)
            out["face"] = body
            off += 4 * (nf + nl)
            continue
        dt = np.dtype([(p[0] + str(i), p[1]) for i, p in enumerate(props)]) if len(props) > 1 else np.dtype(props[0][1])
        comps = len(props)
        base = np.dtype(props[0][1])
        _ensure(all(np.dtype(p[1]) == base for p in props), f"element {e['name']}: mixed property types")
        arr = np.frombuffer(data, base, e["n"] * comps, off)
        out[e["name"]] = arr.reshape(e["n"], comps) if comps > 1 else arr
        off += dt.itemsize * e["n"] if len(props) > 1 else base.itemsize * e["n"]
    _ensure("vertex" in out and "face" in out, "a PLY without vertex / face elements")
    v = out["vertex"]
    _ensure(v.ndim == 2 and v.shape[1] >= 3, "vertex element needs x y z first")
    positions = np.ascontiguousarray(v[:, :3], dtype=np.float32)
    body = out["face"]
    nf = next(e["n"] for e in elems if e["name"] == "face")
    if "fym_poly" in out:
        sizes = out["fym_poly"].astype(np.int32)
    else:
        k = int(body[0]) if nf else 3
        sizes = np.full(nf, k, dtype=np.int32)
    starts = np.zeros(nf, dtype=np.int64)
    if nf > 1:
        np.cumsum(sizes[:-1], out=starts[1:])
    cpos = starts + np.arange(nf)
    _ensure(nf == 0 or bool((body[cpos] == sizes).all()), "PLY face sizes do not match (mixed sizes need fym_poly)")
    keep = np.ones(len(body), dtype=bool)
    keep[cpos] = False
    md = MeshData(positions, np.ascontiguousarray(body[keep], dtype=np.int32), sizes, meta=meta)
    md.materials = list(meta.pop("materials", []))
    meta.pop("loops", None)
    if "fym_edge" in out:
        md.edges = np.ascontiguousarray(out["fym_edge"], dtype=np.int32)
        if "fym_corner_edge" in out:
            md.corner_edges = np.ascontiguousarray(out["fym_corner_edge"], dtype=np.int32)
    for k, a in enumerate(meta.pop("attrs", [])):
        vals = out.get(f"fym_attr{k}")
        if vals is not None:
            md.attrs.append(Attr(a["name"], a["domain"], a["type"], vals.copy()))
    check_topology(md)
    return md


# ---------------------------------------------------------------------------------------------------------------------
# OBJ


def _line_table(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(starts, ends) of every line of a byte array (ends exclusive, at the newline or the end of the data)."""
    nl = np.flatnonzero(arr == 10)
    starts = np.concatenate(([0], nl + 1))
    ends = np.concatenate((nl, [len(arr)]))
    if starts[-1] >= len(arr):  # trailing newline: no empty last line
        starts, ends = starts[:-1], ends[:-1]
    return starts, ends


def _block(raw: bytes, arr: np.ndarray, starts, ends, sel) -> bytes:
    """The bytes of the selected lines, newline-separated: one slice when they are contiguous (the usual OBJ: all `v`
    lines, then all `f` lines), else a byte mask."""
    idx = np.flatnonzero(sel)
    if len(idx) == 0:
        return b""
    if idx[-1] - idx[0] + 1 == len(idx):
        return raw[int(starts[idx[0]]):int(ends[idx[-1]])] + b"\n"
    lens = np.minimum(ends - starts + 1, len(arr) - starts)
    out = arr[np.repeat(sel, lens)].tobytes()
    return out if out.endswith(b"\n") else out + b"\n"


def _tokens(block: bytes) -> tuple[np.ndarray, str]:
    """(tokens per line, the block as text) of a newline-separated block whose leading keyword was blanked."""
    b = np.frombuffer(block, dtype=np.uint8)
    ws = b <= 32
    ts = ~ws
    ts[1:] &= ws[:-1]
    line_of_tok = np.searchsorted(np.flatnonzero(b == 10), np.flatnonzero(ts))
    n_lines = int(np.count_nonzero(b == 10))
    return np.bincount(line_of_tok, minlength=n_lines)[:n_lines], block.decode("ascii", "replace")


def _numbers(text: str, dtype) -> np.ndarray:
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return np.fromstring(text, dtype=dtype, sep=" ")  # C parser; whitespace incl. newlines separates


def read_obj_fast(path) -> MeshData:
    """OBJ `v` + `f` lines -> MeshData (polygons kept as polygons; `a/b/c` tokens and negative indices handled).
    Positions are parsed as float64 and stored float32 (what Blender keeps: = float() + from_pydata before B6)."""
    raw = Path(path).read_bytes()
    arr = np.frombuffer(raw, dtype=np.uint8)
    if len(arr) == 0:
        return tri_mesh_data(np.zeros((0, 3)), np.zeros((0, 3)))
    starts, ends = _line_table(arr)
    last = len(arr) - 1
    c0 = arr[np.minimum(starts, last)]
    c1 = np.where(ends - starts > 1, arr[np.minimum(starts + 1, last)], 0)
    sp = (c1 == 32) | (c1 == 9)
    is_v = (c0 == ord("v")) & sp
    is_f = (c0 == ord("f")) & sp
    nv = int(is_v.sum())
    if nv:
        vtok, vtext = _tokens(_block(raw, arr, starts, ends, is_v).replace(b"v", b" "))
        vals = _numbers(vtext, np.float64)
        _ensure(len(vals) == int(vtok.sum()), "OBJ vertex line parse mismatch")
        _ensure(int(vtok.min()) >= 3, "an OBJ 'v' line has fewer than 3 numbers")
        if int(vtok.min()) == int(vtok.max()):
            pos = vals.reshape(nv, int(vtok[0]))[:, :3]
        else:
            off = np.concatenate(([0], np.cumsum(vtok)[:-1]))
            pos = vals[off[:, None] + np.arange(3)[None, :]]
    else:
        pos = np.zeros((0, 3))
    if bool(is_f.any()):
        fb = _block(raw, arr, starts, ends, is_f).replace(b"f", b" ")
        if b"/" in fb:
            fb = re.sub(rb"/[^\s]*", b"", fb)
        ftok, ftext = _tokens(fb)
        idx = _numbers(ftext, np.int64)
        _ensure(len(idx) == int(ftok.sum()), "OBJ face line parse mismatch")
        if bool((idx < 0).any()):
            v_before = np.cumsum(is_v)[is_f]  # vertices defined before each face line
            idx = np.where(idx < 0, np.repeat(v_before, ftok) + idx, idx - 1)
        else:
            idx -= 1
    else:
        ftok, idx = np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    if len(idx):  # checked before the int32 cast: 4294967297 - 1 must not wrap to a valid-looking 0
        _ensure(int(idx.min()) >= 0 and int(idx.max()) <= np.iinfo(np.int32).max,
                "an OBJ face index is out of range (vertex index beyond 2^31-1 or before the first vertex)")
    md = MeshData(np.ascontiguousarray(pos, dtype=np.float32), idx.astype(np.int32), ftok.astype(np.int32))
    if len(md.poly_sizes) and int(md.poly_sizes.min()) < 3:  # points / lines written as 'f': dropped
        keep = md.poly_sizes >= 3
        md = MeshData(md.positions, md.corner_verts[np.repeat(keep, md.poly_sizes)], md.poly_sizes[keep])
    check_topology(md)
    return md


def write_obj_fast(path, positions, corner_verts, poly_sizes) -> None:
    """The same text as mesh_bridge.write_obj (`v` with `repr` of the float64 value, 1-based `f`), built by ONE
    `%` format per block (no Python loop; repr itself still runs once per number: about 1.2 s per million vertices,
    so the panel uses this only where the reader takes nothing but OBJ: scripts/structure/run.py)."""
    p = np.asarray(positions, dtype=np.float32).astype(np.float64).reshape(-1, 3)
    sizes = np.asarray(poly_sizes, dtype=np.int64)
    cv = np.asarray(corner_verts, dtype=np.int64) + 1
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(("v %r %r %r\n" * len(p)) % tuple(p.reshape(-1).tolist()))
        if len(sizes) and int(sizes.min()) == int(sizes.max()):
            k = int(sizes[0])
            fh.write((("f" + " %d" * k + "\n") * len(sizes)) % tuple(cv.tolist()))
        elif len(sizes):
            sep = np.full(len(cv), " %d", dtype=object)
            starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))
            sep[starts] = "f %d"
            ends = np.cumsum(sizes) - 1
            sep[ends] = np.where(sizes == 1, "f %d\n", np.char.add(sep[ends].astype(str), "\n")).astype(object)
            fh.write("".join(sep.tolist()) % tuple(cv.tolist()))


# ---------------------------------------------------------------------------------------------------------------------
# GLB

_COMP = {5120: "i1", 5121: "u1", 5122: "<i2", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
# Blender Z-up -> glTF Y-up: (x, y, z) -> (x, z, -y); back: (x, y, z) -> (x, -z, y).
YUP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)
ZUP = YUP.T.copy()


def to_yup(p: np.ndarray) -> np.ndarray:
    out = np.empty_like(p)
    out[:, 0], out[:, 1], out[:, 2] = p[:, 0], p[:, 2], -p[:, 1]
    return out


def to_zup(p: np.ndarray) -> np.ndarray:
    out = np.empty_like(p)
    out[:, 0], out[:, 1], out[:, 2] = p[:, 0], -p[:, 2], p[:, 1]
    return out


_C1, _C2 = np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB)


def _mix(z: np.ndarray) -> None:
    """splitmix64's finaliser, in place (full avalanche: grid-like float bits do not collide)."""
    with np.errstate(over="ignore"):
        z ^= z >> np.uint64(30)
        z *= _C1
        z ^= z >> np.uint64(27)
        z *= _C2
        z ^= z >> np.uint64(31)


def _words64(c: np.ndarray) -> np.ndarray:
    """A (n, k) array of 4-byte items as (n, ceil(k / 2)) uint64 words (bit patterns; zero padded)."""
    c = np.ascontiguousarray(c).reshape(len(c), -1)
    if c.dtype.itemsize != 4:
        c = c.astype(np.int64 if c.dtype.kind in "iu" else np.float64)
        return np.ascontiguousarray(c).view(np.uint64)
    w = c.view(np.uint32)
    if w.shape[1] % 2:
        w = np.hstack([w, np.zeros((len(w), 1), dtype=np.uint32)])
    return np.ascontiguousarray(w).view(np.uint64)


def row_hash(comps: list[np.ndarray]) -> np.ndarray:
    """A 64-bit hash per row over the bit patterns of every component array (each (n, k), same n)."""
    h = None
    for c in comps:
        w = _words64(c)
        for j in range(w.shape[1]):
            if h is None:
                h = w[:, j].copy()
            else:
                h ^= w[:, j]
                h += np.uint64(0x9E3779B97F4A7C15)
            _mix(h)
    return h


def _rows_equal(comps: list[np.ndarray], i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Per pair (i[k], j[k]): every component bit-equal (compared as 64-bit words)."""
    ok = np.ones(len(i), dtype=bool)
    for c in comps:
        w = _words64(c)
        for col in range(w.shape[1]):
            wc = w[:, col]
            ok &= wc[i] == wc[j]
    return ok


def unique_rows(a, comps: list[np.ndarray] | None = None, h: np.ndarray | None = None):
    """(first index of each distinct row, in first-appearance order; inverse) comparing BIT patterns. The rows are
    `comps` side by side (or the 2-D array `a`). A 64-bit hash per row (`h`, or computed) is sorted; rows that share a
    hash with an earlier row are then compared exactly, and a real collision falls back to sorting the raw rows."""
    comps = [np.asarray(a)] if comps is None else comps
    n = len(comps[0])
    if n == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    h = row_hash(comps) if h is None else h
    perm = np.argsort(h, kind="quicksort")
    hs = h[perm]
    flag = np.empty(n, dtype=bool)
    flag[0] = True
    np.not_equal(hs[1:], hs[:-1], out=flag[1:])
    starts = np.flatnonzero(flag)
    first = np.minimum.reduceat(perm, starts)
    gid = np.cumsum(flag) - 1
    inv = np.empty(n, dtype=np.int64)
    inv[perm] = gid
    head = first[inv]
    dup = np.flatnonzero(head != np.arange(n))  # rows merged into an earlier one: check them exactly
    if len(dup) and not bool(_rows_equal(comps, dup, head[dup]).all()):  # a real 64-bit collision
        rows = np.hstack([np.ascontiguousarray(c).reshape(n, -1).view(np.uint8).reshape(n, -1) for c in comps])
        _u, first, inv = np.unique(_void_rows(rows), return_index=True, return_inverse=True)
        inv = inv.reshape(-1)
    order = np.argsort(first, kind="stable")
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order))
    return first[order], rank[inv]


def split_vertices(comps: list[np.ndarray], cvert: np.ndarray, n_verts: int) -> tuple[np.ndarray, np.ndarray]:
    """glTF vertices of a set of corners (`comps`: the per-corner attribute arrays, same length as `cvert`): corners of
    one mesh vertex whose attributes equal (bitwise) those of the vertex's representative corner share one glTF vertex;
    only the others (UV seams, hard normals) are sorted. Returns (source corner per glTF vertex, glTF vertex per
    corner)."""
    m = len(cvert)
    if m == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    rep = np.full(n_verts, -1, dtype=np.int64)
    rep[cvert] = np.arange(m)  # the last corner of each vertex represents it
    rc = rep[cvert]
    if comps:
        h = row_hash(comps)
        cand = np.flatnonzero(h == h[rc])  # equal hash: probably equal, checked exactly
        agree = np.zeros(m, dtype=bool)
        agree[cand[_rows_equal(comps, cand, rc[cand])]] = True
    else:
        h, agree = None, np.ones(m, dtype=bool)
    used = rep >= 0
    compact = np.cumsum(used) - 1
    n_used = int(used.sum())
    out = np.empty(m, dtype=np.int64)
    out[agree] = compact[cvert[agree]]
    src = [rep[used]]
    dis = np.flatnonzero(~agree)
    if len(dis):
        cv32 = cvert[dis].astype(np.int64)[:, None]
        hd = h[dis].copy()
        with np.errstate(over="ignore"):
            hd ^= cv32[:, 0].astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
        _mix(hd)
        first, inv = unique_rows(None, [cv32] + [c[dis] for c in comps], h=hd)
        out[dis] = n_used + inv
        src.append(dis[first])
    return np.concatenate(src), out


def _void_rows(a: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(a)
    return a.view(np.dtype((np.void, a.dtype.itemsize * a.shape[1]))).reshape(-1)


@dataclass
class GlbMesh:
    """A triangle mesh with per-corner attributes (corner = 3 * tri + k), Blender axes (Z-up)."""

    positions: np.ndarray  # (V, 3) float32
    tris: np.ndarray  # (T, 3) int32 into positions
    tri_material: np.ndarray  # (T,) int32 into `materials`
    materials: list[dict[str, Any]] = field(default_factory=list)  # {"name", "base_color"}
    uvs: list[np.ndarray] = field(default_factory=list)  # each (3T, 2) float32, Blender V (not flipped)
    color: np.ndarray | None = None  # (3T, 4) float32 linear
    normals: np.ndarray | None = None  # (3T, 3) float32
    matrix: np.ndarray | None = None  # (4, 4) float64 object -> world, Blender axes (None = identity)
    skinned: bool = False


def write_glb(path, g: GlbMesh) -> int:
    """One mesh node (matrix = g.matrix in Y-up), one primitive per used material, glTF vertices = distinct corner
    tuples per primitive. Returns bytes written."""
    T = len(g.tris)
    corner_v = g.tris.reshape(-1).astype(np.int64)
    comps = []
    if g.normals is not None:
        comps.append(np.asarray(g.normals, dtype="<f4").reshape(-1, 3))
    for uv in g.uvs:
        comps.append(np.asarray(uv, dtype="<f4").reshape(-1, 2))
    if g.color is not None:
        comps.append(np.asarray(g.color, dtype="<f4").reshape(-1, 4))
    bin_parts: list[bytes] = []
    views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    blen = 0

    def add(arr: np.ndarray, ctype: int, typ: str, target: int | None, minmax: bool = False) -> int:
        nonlocal blen
        arr = np.ascontiguousarray(arr)
        nb = arr.nbytes
        pad = (-nb) % 4
        v = {"buffer": 0, "byteOffset": blen, "byteLength": nb}
        if target:
            v["target"] = target
        views.append(v)
        bin_parts.append(arr)
        if pad:
            bin_parts.append(np.zeros(pad, dtype=np.uint8))
        blen += nb + pad
        acc = {"bufferView": len(views) - 1, "componentType": ctype, "count": int(len(arr)), "type": typ}
        if minmax:
            acc["min"] = [float(x) for x in arr.min(axis=0)]
            acc["max"] = [float(x) for x in arr.max(axis=0)]
        accessors.append(acc)
        return len(accessors) - 1

    tri_mat = np.asarray(g.tri_material, dtype=np.int64) if len(g.tri_material) else np.zeros(T, dtype=np.int64)
    if T == 0 or int(tri_mat.min()) == int(tri_mat.max()):
        order = np.arange(T)
        mats_used, bounds = np.array([int(tri_mat[0]) if T else 0]), [0, T]
    else:
        order = np.argsort(tri_mat, kind="stable")
        mats_used, first = np.unique(tri_mat[order], return_index=True)
        bounds = list(first) + [T]
    prims = []
    pos_all = np.asarray(g.positions, dtype=np.float32)
    for k, m in enumerate(mats_used.tolist()):
        tsel = order[bounds[k]:bounds[k + 1]]
        csel = (tsel[:, None] * 3 + np.arange(3)[None, :]).reshape(-1)
        if len(bounds) == 2:
            first_c, inv = split_vertices(comps, corner_v, len(pos_all))
        else:
            first_c, inv = split_vertices([c[csel] for c in comps], corner_v[csel], len(pos_all))
        src_c = csel[first_c]  # one representative corner per glTF vertex
        attrs = {"POSITION": add(to_yup(pos_all[corner_v[src_c]]), 5126, "VEC3", 34962, minmax=True)}
        if g.normals is not None:
            attrs["NORMAL"] = add(to_yup(np.asarray(g.normals, dtype=np.float32)[src_c]), 5126, "VEC3", 34962)
        for i, uv in enumerate(g.uvs):
            u = np.asarray(uv, dtype=np.float32)[src_c].copy()
            u[:, 1] = np.float32(1.0) - u[:, 1]
            attrs[f"TEXCOORD_{i}"] = add(u, 5126, "VEC2", 34962)
        if g.color is not None:
            attrs["COLOR_0"] = add(np.asarray(g.color, dtype=np.float32)[src_c], 5126, "VEC4", 34962)
        ind = add(inv.reshape(-1).astype("<u4"), 5125, "SCALAR", 34963)
        p = {"attributes": attrs, "indices": ind, "mode": 4}
        if m < len(g.materials):
            p["material"] = int(m)
        prims.append(p)
    gl: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": BRIDGE_TAG},
        "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "mesh"}],
        "meshes": [{"primitives": prims}],
        "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": blen}],
    }
    if g.materials:
        gl["materials"] = [{"name": m.get("name") or f"material{i}",
                            "pbrMetallicRoughness": {"baseColorFactor": [float(c) for c in
                                                                         (m.get("base_color") or (1, 1, 1, 1))]}}
                           for i, m in enumerate(g.materials)]
    if g.matrix is not None and not np.array_equal(g.matrix, np.eye(4)):
        m = YUP @ np.asarray(g.matrix, dtype=np.float64) @ ZUP
        gl["nodes"][0]["matrix"] = [float(x) for x in m.T.reshape(-1)]  # column-major
    js = json.dumps(gl, separators=(",", ":")).encode("utf-8")
    js += b" " * ((-len(js)) % 4)
    total = 12 + 8 + len(js) + 8 + blen
    with open(path, "wb") as fh:
        fh.write(struct.pack("<4sII", b"glTF", 2, total))
        fh.write(struct.pack("<I4s", len(js), b"JSON"))
        fh.write(js)
        fh.write(struct.pack("<I4s", blen, b"BIN\x00"))
        for b in bin_parts:
            fh.write(memoryview(b).cast("B"))
    return total


def _glb_json(raw: bytes) -> dict[str, Any]:
    try:
        return json.loads(raw.decode("utf-8"))
    except RecursionError:  # callers refuse a bad file by catching ValueError
        raise ValueError("GLB JSON is nested too deeply") from None


def _glb_split(data: bytes) -> tuple[dict[str, Any], bytes]:
    _ensure(len(data) >= 20 and data[:4] == b"glTF", "not a GLB file")
    pos, js, binc = 12, None, b""
    while pos + 8 <= len(data):
        n, typ = struct.unpack_from("<I4s", data, pos)
        pos += 8
        if typ == b"JSON":
            js = _glb_json(bytes(data[pos:pos + n]))
        elif typ == b"BIN\x00":
            binc = memoryview(data)[pos:pos + n]
        pos += n
    _ensure(js is not None, "GLB without a JSON chunk")
    return js, binc


def _accessor(gl, binc, i) -> np.ndarray:
    acc = gl["accessors"][i]
    _ensure("sparse" not in acc and "bufferView" in acc, "sparse / view-less accessors are not read fast")
    bv = gl["bufferViews"][acc["bufferView"]]
    _ensure(int(bv.get("buffer", 0)) == 0, "only the GLB's own buffer is read")
    dt = np.dtype(_COMP[acc["componentType"]])
    nc = _NCOMP[acc["type"]]
    cnt = int(acc["count"])
    off = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    stride = int(bv.get("byteStride") or dt.itemsize * nc)
    if stride == dt.itemsize * nc:
        a = np.frombuffer(binc, dt, cnt * nc, off).reshape(cnt, nc)
    else:  # interleaved: a strided view (no per-element loop)
        _ensure(off + stride * (cnt - 1) + dt.itemsize * nc <= len(binc), "accessor out of the buffer")
        a = np.lib.stride_tricks.as_strided(np.frombuffer(binc, dt, offset=off), (cnt, nc), (stride, dt.itemsize))
    if acc.get("normalized") and dt.kind in "iu":
        a = a.astype(np.float32) / np.float32(np.iinfo(dt).max)
        if dt.kind == "i":
            a = np.maximum(a, -1.0)
    return a


def _node_matrix(n: dict[str, Any]) -> np.ndarray:
    if "matrix" in n:
        return np.array(n["matrix"], dtype=np.float64).reshape(4, 4).T
    t = np.array(n.get("translation", [0, 0, 0]), dtype=np.float64)
    x, y, z, w = n.get("rotation", [0, 0, 0, 1])
    s = np.array(n.get("scale", [1, 1, 1]), dtype=np.float64)
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m = np.eye(4)
    m[:3, :3] = r * s[None, :]
    m[:3, 3] = t
    return m


def glb_info(path) -> dict[str, Any]:
    """Cheap facts the bridge needs to choose a path: skins / textures / morph targets present."""
    with open(path, "rb") as fh:
        head = fh.read(20)
        _ensure(head[:4] == b"glTF", "not a GLB file")
        n = struct.unpack_from("<I", head, 12)[0]
        gl = _glb_json(fh.read(n))
    prims = [p for m in gl.get("meshes", []) for p in m.get("primitives", [])]
    return {"skins": bool(gl.get("skins")), "textures": bool(gl.get("textures") or gl.get("images")),
            "morph": any(p.get("targets") for p in prims),
            "non_triangles": any(int(p.get("mode", 4)) != 4 for p in prims),
            "meshes": len(gl.get("meshes", [])), "materials": [m.get("name") for m in gl.get("materials", [])]}


def read_glb_full(path, *, weld: bool = True, zup: bool = True) -> GlbMesh:
    """Every triangle primitive of every mesh node (node world matrices applied in float64 unless identity), Z-up.
    `weld`: vertices at bit-identical positions become one (the glTF importer's `merge_vertices`); per-corner UVs,
    colours and normals keep their own values. `zup=False`: positions / normals as stored (no axis change: a GLB the
    CLI wrote from an object-space OBJ / PLY input)."""
    conv = to_zup if zup else (lambda a: a)
    gl, binc = _glb_split(Path(path).read_bytes())
    nodes = gl.get("nodes", [])
    scene = gl.get("scenes", [{}])[int(gl.get("scene", 0))] if gl.get("scenes") else {"nodes": list(range(len(nodes)))}
    def _node_ref(i, what):
        _ensure(isinstance(i, int) and not isinstance(i, bool) and 0 <= i < len(nodes),
                f"GLB {what} references node {i!r}, outside [0, {len(nodes)})")
        return i

    stack = [(_node_ref(i, "scene"), np.eye(4)) for i in scene.get("nodes", [])]
    on_path: set[int] = set()  # ancestors of the entry being visited; (i, None) on the stack leaves node i
    inst: list[tuple[int, np.ndarray]] = []
    visits = 0
    while stack:
        i, parent = stack.pop()
        if parent is None:
            on_path.remove(i)
            continue
        visits += 1
        _ensure(visits <= 100000, "GLB scene expands to more than 100000 node visits (refusing to truncate)")
        _ensure(i not in on_path, f"GLB node graph has a cycle through node {i}")
        n = nodes[i]
        w = parent @ _node_matrix(n)
        if "mesh" in n:
            mi = n["mesh"]
            _ensure(isinstance(mi, int) and not isinstance(mi, bool) and 0 <= mi < len(gl.get("meshes", [])),
                    f"GLB node {i} references mesh {mi!r}, which does not exist")
            inst.append((mi, w))
        on_path.add(i)
        stack.append((i, None))
        stack += [(_node_ref(c, f"node {i} child"), w) for c in n.get("children", [])]
    if not inst and gl.get("meshes"):
        inst = [(i, np.eye(4)) for i in range(len(gl["meshes"]))]
    P, TRI, TM, UV, COL, NRM = [], [], [], [], [], []
    n_uv = None
    has_col = has_nrm = True
    prims = []
    for mi, w in inst:
        for p in gl["meshes"][mi].get("primitives", []):
            _ensure(int(p.get("mode", 4)) == 4, "only triangle primitives are read fast")
            prims.append((p, w))
    for p, _w in prims:
        a = p["attributes"]
        k = 0
        while f"TEXCOORD_{k}" in a:
            k += 1
        n_uv = k if n_uv is None else min(n_uv, k)
        has_col &= "COLOR_0" in a
        has_nrm &= "NORMAL" in a
    n_uv = n_uv or 0
    voff = 0
    for p, w in prims:
        a = p["attributes"]
        ident = bool(np.array_equal(w, np.eye(4)))
        pos = np.asarray(_accessor(gl, binc, a["POSITION"]), dtype=np.float32 if ident else np.float64)
        if not ident:
            pos = pos @ w[:3, :3].T + w[:3, 3]
        nvp = len(pos)
        idx = (_accessor(gl, binc, p["indices"]).reshape(-1) if "indices" in p else np.arange(nvp, dtype=np.int64))
        idx = idx.astype(np.int32 if nvp < 2**31 - 1 else np.int64, copy=False)
        _ensure(len(idx) % 3 == 0, "glTF TRIANGLES index count is not a multiple of 3")  # refuse, never drop silently
        _ensure(len(idx) == 0 or (int(idx.min()) >= 0 and int(idx.max()) < nvp), "glTF index out of range")
        P.append(conv(np.asarray(pos, dtype=np.float32)))
        TRI.append(idx.reshape(-1, 3) + voff if voff else idx.reshape(-1, 3))
        TM.append(np.full(len(idx) // 3, int(p.get("material", -1)), dtype=np.int32))
        for k in range(n_uv):
            uv = np.asarray(_accessor(gl, binc, a[f"TEXCOORD_{k}"]), dtype=np.float32)[idx]
            uv[:, 1] = np.float32(1.0) - uv[:, 1]
            UV.append((k, uv))
        if has_col:
            c = np.asarray(_accessor(gl, binc, a["COLOR_0"]), dtype=np.float32)[idx]
            if c.shape[1] == 3:
                c = np.hstack([c, np.ones((len(c), 1), dtype=np.float32)])
            COL.append(c)
        if has_nrm:
            nr = np.asarray(_accessor(gl, binc, a["NORMAL"]), dtype=np.float32 if ident else np.float64)
            if not ident:
                nr = nr @ np.linalg.inv(w[:3, :3])
                nr /= np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-30)
            NRM.append(conv(np.asarray(nr, dtype=np.float32)[idx]))
        voff += nvp
    if not prims:
        return GlbMesh(np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32), np.zeros(0, np.int32))
    def cat(parts):
        return parts[0] if len(parts) == 1 else np.concatenate(parts)

    pos = cat(P)
    tris = cat(TRI)
    tm = cat(TM)
    mats = [{"name": m.get("name") or f"material{i}",
             "base_color": m.get("pbrMetallicRoughness", {}).get("baseColorFactor", [1, 1, 1, 1])}
            for i, m in enumerate(gl.get("materials", []))]
    if not mats:
        tm = np.zeros(len(tm), dtype=np.int32)
    elif (tm < 0).any():  # some primitives without a material: one extra empty slot
        mats.append({"name": "", "base_color": [1, 1, 1, 1]})
        tm = np.where(tm < 0, len(mats) - 1, tm).astype(np.int32)
    if weld and len(pos):
        first, inv = unique_rows(pos + np.float32(0.0))  # -0.0 -> +0.0; first-appearance order
        pos = pos[first]
        tris = inv[tris]
    uvs = [cat([u for k2, u in UV if k2 == k]) for k in range(n_uv)]
    return GlbMesh(np.ascontiguousarray(pos, dtype=np.float32), tris.astype(np.int32, copy=False),
                   tm.astype(np.int32, copy=False), mats, uvs, cat(COL) if has_col and COL else None,
                   cat(NRM) if has_nrm and NRM else None, None, bool(gl.get("skins")))
