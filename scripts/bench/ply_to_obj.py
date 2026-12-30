#!/usr/bin/env python3
"""Convert a PLY (or STL / OFF) mesh to a plain OBJ, streaming, so a 30 M-face file needs bounded memory.

fymesher reads OBJ and glTF/GLB only; this converts COPIES for the benchmark set (originals stay untouched).
A native PLY loader in the core would remove this step.

PLY: ascii, binary_little_endian and binary_big_endian; the `vertex` element's x/y/z (any scalar type) and the
`face` element's `vertex_indices` / `vertex_index` list (any count/index type, triangles or polygons). Every other
element and property (colours, normals, uvs, texcoord lists, materials) is parsed only to be skipped. Polygons are
written as polygons (OBJ `f` with n indices, no triangulation); faces with fewer than 3 indices are dropped and
counted. Coordinates: float32 sources are printed with 9 significant digits and float64 with 17, so they round-trip
bit-exactly.
STL (binary or ascii): exact-duplicate positions are merged (bytewise identical xyz; nothing within a tolerance);
facet normals are ignored. OFF: ascii OFF / COFF / NOFF with polygon faces (colours after the indices ignored).

Binary PLY fast path (numpy when importable): records are decoded in chunks as fixed-size structs assuming the list
counts of the first record; a chunk is cut at the first record whose counts differ, that record is decoded by the
generic path and the fast path resumes. When the counts keep changing (SHORT_CUTS cuts in a row, each after fewer
than SHORT_RUN records: mixed triangles / quads / n-gons), the next GENERIC_WINDOW records go through the generic
path before the fast path is tried again, so a mixed file costs about what the generic path costs.
Without numpy the generic path (struct, per record) does everything.
Memory: PLY and OFF stream one chunk (~CHUNK records) at a time, independent of the file size. STL does not: welding
keeps a dict of the distinct vertices AND the face list is collected before it is written (OBJ needs the vertices
first), so STL memory is O(vertices + faces).

The output is written to OUT.obj.part (or the tmp path a caller passes) and renamed when complete; OUT may not be
the input file.

Usage: ply_to_obj.py IN.(ply|stl|off) OUT.obj [--no-numpy]
Prints one JSON line (vertices, faces, polygon histogram, dropped faces, seconds) on stdout.
"""

from __future__ import annotations

import argparse
import io
import json
import struct
import sys
import time
from pathlib import Path

try:  # optional fast path
    import numpy as np
except ImportError:  # pragma: no cover - exercised via --no-numpy
    np = None

CHUNK = 1 << 18  # records per chunk
SHORT_RUN = 1024  # a fast-path chunk cut after fewer records than this is a "short cut"
SHORT_CUTS = 4  # this many short cuts in a row: the next GENERIC_WINDOW records take the generic path
GENERIC_WINDOW = 1 << 16

PLY_TYPES = {  # name -> (struct code, numpy code)
    "char": ("b", "i1"), "int8": ("b", "i1"), "uchar": ("B", "u1"), "uint8": ("B", "u1"),
    "short": ("h", "i2"), "int16": ("h", "i2"), "ushort": ("H", "u2"), "uint16": ("H", "u2"),
    "int": ("i", "i4"), "int32": ("i", "i4"), "uint": ("I", "u4"), "uint32": ("I", "u4"),
    "float": ("f", "f4"), "float32": ("f", "f4"), "double": ("d", "f8"), "float64": ("d", "f8"),
}
FACE_LISTS = ("vertex_indices", "vertex_index")


class PlyError(Exception):
    pass


# ------------------------------------------------------------------------------------------------ header

def read_header(f) -> tuple[str, list[dict]]:
    if f.readline().strip() != b"ply":
        raise PlyError("not a PLY file (missing 'ply' magic)")
    fmt = None
    elements: list[dict] = []
    while True:
        raw = f.readline()
        if not raw:
            raise PlyError("header has no end_header")
        p = raw.decode("ascii", "replace").split()
        if not p or p[0] in ("comment", "obj_info"):
            continue
        if p[0] == "end_header":
            break
        if p[0] == "format":
            fmt = p[1]
        elif p[0] == "element":
            elements.append({"name": p[1], "count": int(p[2]), "props": []})
        elif p[0] == "property":
            if not elements:
                raise PlyError("property before any element")
            if p[1] == "list":
                if p[2] not in PLY_TYPES or p[3] not in PLY_TYPES:
                    raise PlyError(f"unknown list type in {raw!r}")
                elements[-1]["props"].append({"name": p[4], "list": True, "ctype": p[2], "itype": p[3]})
            else:
                if p[1] not in PLY_TYPES:
                    raise PlyError(f"unknown property type {p[1]!r}")
                elements[-1]["props"].append({"name": p[2], "list": False, "type": p[1]})
    if fmt not in ("ascii", "binary_little_endian", "binary_big_endian"):
        raise PlyError(f"unsupported PLY format {fmt!r}")
    return fmt, elements


# ------------------------------------------------------------------------------------------------ writers

class ObjWriter:
    def __init__(self, out, coord_digits: int):
        self.out = out
        self.vfmt = f"v %.{coord_digits}g %.{coord_digits}g %.{coord_digits}g\n"
        self.vertices = 0
        self.faces = 0
        self.dropped = 0
        self.hist: dict[int, int] = {}

    def verts(self, xyz):  # iterable of (x, y, z) or an (n, 3) array
        if np is not None and isinstance(xyz, np.ndarray):
            n = len(xyz)
            if n:
                self.out.write((self.vfmt * n) % tuple(xyz.astype(np.float64).ravel().tolist()))
            self.vertices += n
            return
        vf = self.vfmt
        w = self.out.write
        for x, y, z in xyz:
            w(vf % (x, y, z))
            self.vertices += 1

    def tris(self, idx):  # (n, k) int array of 0-based indices, all rows length k
        n, k = idx.shape
        if k < 3:
            self.dropped += n
            return
        if n:
            self.out.write((("f" + " %d" * k + "\n") * n) % tuple((idx.astype(np.int64) + 1).ravel().tolist()))
        self.faces += n
        self.hist[k] = self.hist.get(k, 0) + n

    def face(self, ids):
        k = len(ids)
        if k < 3:
            self.dropped += 1
            return
        self.out.write("f " + " ".join(str(i + 1) for i in ids) + "\n")
        self.faces += 1
        self.hist[k] = self.hist.get(k, 0) + 1


# ------------------------------------------------------------------------------------------------ PLY body

def _face_list(el: dict) -> int | None:
    for i, p in enumerate(el["props"]):
        if p["list"] and p["name"] in FACE_LISTS:
            return i
    return None


def _ascii_body(f, elements, w: ObjWriter):
    """ascii PLY: x/y/z tokens are copied verbatim (lossless whatever their precision)."""
    def tokens():
        for line in f:
            yield from line.split()
    tok = tokens()
    for el in elements:
        is_v = el["name"] == "vertex"
        is_f = el["name"] == "face"
        if is_v:
            names = [p["name"] for p in el["props"] if not p["list"]]
            xi = [names.index(c) for c in "xyz"]
        fl = _face_list(el) if is_f else None
        for _ in range(el["count"]):
            vals = []
            face = None
            for j, p in enumerate(el["props"]):
                if p["list"]:
                    n = int(next(tok))
                    items = [next(tok) for _ in range(n)]
                    if j == fl:
                        face = [int(t) for t in items]
                else:
                    vals.append(next(tok))
            if is_v:
                w.out.write(f"v {vals[xi[0]]} {vals[xi[1]]} {vals[xi[2]]}\n")
                w.vertices += 1
            elif is_f and face is not None:
                w.face(face)


def _generic_record(buf: io.BufferedReader, el: dict, end: str):
    """One binary record via struct: returns (scalars list, lists list)."""
    scal, lists = [], []
    for p in el["props"]:
        if p["list"]:
            cc = PLY_TYPES[p["ctype"]][0]
            n = struct.unpack(end + cc, _read(buf, struct.calcsize(cc)))[0]
            ic = PLY_TYPES[p["itype"]][0]
            lists.append(struct.unpack(end + ic * n, _read(buf, struct.calcsize(ic) * n)) if n else ())
        else:
            c = PLY_TYPES[p["type"]][0]
            scal.append(struct.unpack(end + c, _read(buf, struct.calcsize(c)))[0])
    return scal, lists


def _read(buf, n: int) -> bytes:
    b = buf.read(n)
    if len(b) != n:
        raise PlyError("unexpected end of file in the PLY body")
    return b


def _binary_generic(buf, el: dict, end: str, w: ObjWriter, count: int):
    is_v = el["name"] == "vertex"
    is_f = el["name"] == "face"
    if is_v:
        names = [p["name"] for p in el["props"] if not p["list"]]
        xi = [names.index(c) for c in "xyz"]
    fl = None
    if is_f:
        lst = [p for p in el["props"] if p["list"]]
        fl = next((i for i, p in enumerate(lst) if p["name"] in FACE_LISTS), None)
    for _ in range(count):
        scal, lists = _generic_record(buf, el, end)
        if is_v:
            w.verts([(scal[xi[0]], scal[xi[1]], scal[xi[2]])])
        elif is_f and fl is not None:
            w.face(lists[fl])


def _peek_counts(buf, el: dict, end: str) -> list[int] | None:
    """List counts of the next record without consuming it (None at EOF)."""
    off, counts = 0, []
    # walk the record lazily: peek enough bytes for the prefix up to each list's count
    data = buf.peek(1 << 16)
    for p in el["props"]:
        if p["list"]:
            cc = PLY_TYPES[p["ctype"]][0]
            cs = struct.calcsize(cc)
            if off + cs > len(data):
                return None
            n = struct.unpack_from(end + cc, data, off)[0]
            counts.append(n)
            off += cs + n * struct.calcsize(PLY_TYPES[p["itype"]][0])
        else:
            off += struct.calcsize(PLY_TYPES[p["type"]][0])
    return counts


def _record_dtype(el: dict, end: str, counts: list[int]):
    fields, ci = [], 0
    e = "<" if end == "<" else ">"
    for j, p in enumerate(el["props"]):
        if p["list"]:
            fields.append((f"c{j}", e + PLY_TYPES[p["ctype"]][1]))
            n = counts[ci]
            ci += 1
            if n:
                fields.append((f"l{j}", e + PLY_TYPES[p["itype"]][1], (n,)))
        else:
            fields.append((f"s{j}", e + PLY_TYPES[p["type"]][1]))
    return np.dtype(fields)


def _binary_fast(buf, el: dict, end: str, w: ObjWriter):
    is_v = el["name"] == "vertex"
    is_f = el["name"] == "face"
    names = [p["name"] for p in el["props"]]
    left = el["count"]
    if not any(p["list"] for p in el["props"]):
        # fixed-size records (vertex, or any element without lists)
        dt = _record_dtype(el, end, [])
        while left:
            n = min(left, CHUNK)
            a = np.frombuffer(_read(buf, n * dt.itemsize), dtype=dt, count=n)
            if is_v:
                w.verts(np.stack([a[f"s{names.index(c)}"] for c in "xyz"], axis=1))
            left -= n
        return
    if not is_f:  # a non-face element with list properties: rare, generic path
        _binary_generic(buf, el, end, w, left)
        return
    fl = next((j for j, p in enumerate(el["props"]) if p["list"] and p["name"] in FACE_LISTS), None)
    list_props = [j for j, p in enumerate(el["props"]) if p["list"]]
    short = 0
    while left:
        if short >= SHORT_CUTS:  # S4: the list counts keep changing; per-record decoding is cheaper here
            k = min(left, GENERIC_WINDOW)
            _binary_generic(buf, el, end, w, k)
            left -= k
            short = 0
            continue
        counts = _peek_counts(buf, el, end)
        if counts is None:
            _binary_generic(buf, el, end, w, 1)  # raises a clean PlyError on truncation
            left -= 1
            continue
        dt = _record_dtype(el, end, counts)
        n = min(left, CHUNK)
        raw = buf.read(n * dt.itemsize)
        avail = len(raw) // dt.itemsize
        a = np.frombuffer(raw, dtype=dt, count=avail)
        ok = np.ones(avail, dtype=bool)
        for j, c in zip(list_props, counts):
            ok &= a[f"c{j}"] == c
        bad = np.flatnonzero(~ok)
        good = int(bad[0]) if len(bad) else avail
        if fl is not None and good:
            k = counts[list_props.index(fl)]
            w.tris(a[f"l{fl}"][:good].reshape(good, k) if k else np.zeros((good, 0), dtype=np.int64))
        # give back the bytes after the last good record (buf is a BufferedReader over a seekable file)
        unread = len(raw) - good * dt.itemsize
        if unread:
            buf.seek(-unread, io.SEEK_CUR)
        left -= good
        if good < n and left:
            short = short + 1 if good < SHORT_RUN else 0
            _binary_generic(buf, el, end, w, 1)
            left -= 1
        else:
            short = 0


def convert_ply(src: Path, dst_stream, use_numpy: bool = True) -> dict:
    with open(src, "rb", buffering=1 << 20) as f:
        fmt, elements = read_header(f)
        vel = next((e for e in elements if e["name"] == "vertex"), None)
        if vel is None:
            raise PlyError("no vertex element")
        double = any(p["name"] in "xyz" and not p["list"] and PLY_TYPES[p["type"]][1] == "f8" for p in vel["props"])
        w = ObjWriter(dst_stream, 17 if double else 9)
        if not any(e["name"] == "face" and e["count"] for e in elements):
            raise PlyError("no faces: a point cloud, not a mesh")
        if fmt == "ascii":
            _ascii_body(io.TextIOWrapper(f, encoding="ascii", errors="replace"), elements, w)
        else:
            end = "<" if fmt == "binary_little_endian" else ">"
            buf = f  # open(..., 'rb') is a seekable BufferedReader
            for el in elements:
                if use_numpy and np is not None:
                    _binary_fast(buf, el, end, w)
                else:
                    _binary_generic(buf, el, end, w, el["count"])
    return {"format": f"ply {fmt}", "vertices": w.vertices, "faces": w.faces, "polygon_sizes": w.hist,
            "dropped_faces": w.dropped}


# ------------------------------------------------------------------------------------------------ STL / OFF

def convert_stl(src: Path, dst_stream) -> dict:
    size = src.stat().st_size
    with open(src, "rb") as f:
        head = f.read(84)
        binary = len(head) == 84 and 84 + 50 * struct.unpack_from("<I", head, 80)[0] == size
        verts: dict[bytes, int] = {}
        faces = []
        w = ObjWriter(dst_stream, 9)

        def vid(key: bytes) -> int:
            i = verts.get(key)
            if i is None:
                i = verts[key] = len(verts)
                w.verts([struct.unpack("<3f", key)])
            return i

        if binary:
            n = struct.unpack_from("<I", head, 80)[0]
            for _ in range(n):
                rec = f.read(50)
                faces.append((vid(rec[12:24]), vid(rec[24:36]), vid(rec[36:48])))
        else:
            f.seek(0)
            cur = []
            for line in f:
                p = line.split()
                if p[:1] == [b"vertex"]:
                    cur.append(vid(struct.pack("<3f", *(float(t) for t in p[1:4]))))
                elif p[:1] == [b"endloop"]:
                    faces.append(tuple(cur))
                    cur = []
    for fc in faces:
        w.face(fc)
    return {"format": "stl binary" if binary else "stl ascii", "vertices": w.vertices, "faces": w.faces,
            "polygon_sizes": w.hist, "dropped_faces": w.dropped, "weld": "exact duplicate positions merged"}


def convert_off(src: Path, dst_stream) -> dict:
    with open(src, "r", encoding="ascii", errors="replace") as f:
        def lines():
            for line in f:
                s = line.split("#", 1)[0].strip()
                if s:
                    yield s
        it = lines()
        first = next(it)
        magic = first.split()[0]
        if not magic.endswith("OFF"):
            raise PlyError("not an ascii OFF file")
        rest = first.split()[1:]  # counts may follow the magic on the same line ("OFF 8 6 0")
        counts = rest if rest else next(it).split()
        nv, nf = int(counts[0]), int(counts[1])
        w = ObjWriter(dst_stream, 17)
        for _ in range(nv):
            x, y, z = next(it).split()[:3]
            w.verts([(float(x), float(y), float(z))])
        for _ in range(nf):
            p = next(it).split()
            k = int(p[0])
            w.face([int(t) for t in p[1:1 + k]])
    return {"format": "off", "vertices": w.vertices, "faces": w.faces, "polygon_sizes": w.hist,
            "dropped_faces": w.dropped}


def convert(src: Path, dst: Path, use_numpy: bool = True, tmp: Path | None = None) -> dict:
    """src -> dst via tmp (default <dst>.part; fetch_models passes a safe_target path). The source is only read."""
    t0 = time.time()
    ext = src.suffix.lower()
    if ext not in (".ply", ".stl", ".off"):
        raise PlyError(f"unsupported input extension {ext!r}")
    tmp = tmp if tmp is not None else dst.with_name(dst.name + ".part")
    srcr = src.resolve()
    if dst.resolve() == srcr or tmp.resolve() == srcr:
        raise PlyError(f"refusing to write over the input file {src}")
    try:
        tmp.unlink(missing_ok=True)  # never write through a hard link / symlink planted at the .part name
        with open(tmp, "w", encoding="ascii", newline="\n", buffering=1 << 22) as out:
            if ext == ".ply":
                rep = convert_ply(src, out, use_numpy)
            elif ext == ".stl":
                rep = convert_stl(src, out)
            else:
                rep = convert_off(src, out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(dst)
    rep["seconds"] = round(time.time() - t0, 3)
    rep["input"] = str(src)
    rep["output"] = str(dst)
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--no-numpy", action="store_true", help="force the generic (pure Python) path")
    ap.add_argument("--force-outside", action="store_true",
                    help="skip the output-directory guard (refuses a git work tree, the repository, a mounted drive "
                         "and the source's own directory)")
    a = ap.parse_args()
    import fetch_models as fm  # noqa: PLC0415 - stdlib only: the path-safety helpers
    _FetchError = fm.FetchError
    try:
        if not a.force_outside:
            out_dir = fm.check_dest(a.dst.expanduser().parent, [a.src.expanduser().resolve().parent],
                                    "output directory")
            fm.safe_target(out_dir, a.dst.name)
            fm.safe_target(out_dir, a.dst.name + ".part")
        rep = convert(a.src, a.dst, use_numpy=not a.no_numpy)
    except (PlyError, OSError, ValueError, struct.error, _FetchError) as e:
        print(f"ply_to_obj: {a.src}: {e}", file=sys.stderr)
        return 2
    rep["polygon_sizes"] = {str(k): v for k, v in sorted(rep["polygon_sizes"].items())}
    print(json.dumps(rep))
    return 0


if __name__ == "__main__":
    sys.exit(main())
