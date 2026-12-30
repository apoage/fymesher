#!/usr/bin/env python3
"""Read static meshes out of UNCOOKED Unreal Engine .uasset packages without running the engine.

Pure Python (stdlib + numpy). Written from the package layout as understood by reading the engine
source as a format reference; no engine code is copied here.

What it reads
  * package summary, name map, import map, export map, custom versions, package trailer
    (packages saved by UE 4.18 .. 5.x; editor packages only)
  * tagged properties of the StaticMesh export (LOD source models, reduction settings, screen sizes,
    Nanite settings, material slots, build settings) into plain dicts
  * each LOD's stored geometry:
      - UE 4.18-4.23: FRawMesh in legacy bulk data (optionally zlib)
      - UE 4.24-4.27: MeshDescription (legacy sparse-array layout) in legacy bulk data, inline in the
        StaticMesh export or in a StaticMeshDescriptionBulkData object
      - UE 5.x: MeshDescription (element-container layout) in editor bulk data (package trailer or
        inline), compressed buffer with method None / LZ4 (pure-Python decoder here) / Oodle (see the
        Oodle class: the open-source `ooz` decoder through `kraken_decompressor` if importable, or an
        Oodle shared library via --oodle-lib; nothing is vendored)
    decoding vertex positions, vertex instances (normals, UVs), triangles and polygon groups.
  * writes lod<k>.glb (positions, indices, normals, UV0).

Coordinate transform (UE -> glTF): UE is centimetres, Z-up, left-handed (X forward, Y right, Z up);
glTF is metres, Y-up, right-handed. Positions and normals map (x, y, z) -> (x, z, y), positions also
* 0.01. One axis swap has determinant -1: it is the mirror a handedness change needs and it puts UE
Z (up) onto glTF Y (up). The stored triangle index order is kept: after the swap a triangle's
counter-clockwise (glTF front-face) normal points the way the authored vertex normals point.
winding_agreement() measures this per mesh. On the 951 LOD0 meshes of the test project it is 1.0 on 906,
below 1.0 on 45, below 0.999 on 14 (minimum 0.924); the 14 are authored data (flipped islands or
custom normals in the source), not a reader fault, since one global transform cannot flip a subset of
triangles. The result matches the UE FBX importer's own convention (it negates FBX Y), so GLBs from this reader and from
the FBX -> Blender -> glTF path coincide. UVs are copied unchanged (both use v down the image).

Not supported: cooked packages (unversioned properties, render data), IoStore (.utoc/.ucas),
virtualized or sidecar payloads, skeletal meshes. LODs without stored geometry are reported as
"generated" (the engine derives them from the reduction settings at build time).

Usage
  uasset_read.py info <file.uasset> [--json]
  uasset_read.py [--oodle-lib <liboo2core*.so>] export <file.uasset> --out <dir>
  uasset_read.py [--oodle-lib ...] [--max-payload-bytes N] scan <root> --csv <out.csv> [--out-root <dir>] [--jobs N]
(global options go BEFORE the subcommand)

Hostile input: this is benchmark tooling for your own project files, not a sandbox. It bounds what it
decodes: counts, sizes and offsets are checked against the bytes present before they allocate; decompression is
bounded by the declared size and a hard cap (--max-payload-bytes, default 256 MiB); mesh element counts and
per-element Python objects have per-payload budgets; source models (8) and property nesting (64) are capped. It has
been fuzzed in 4 review rounds, but that is not a guarantee: read untrusted packages under a memory and time limit,
e.g. `OPENBLAS_NUM_THREADS=1 timeout 30 prlimit --as=1000000000 python3 -I uasset_read.py ...`.
Any failure is one line `uasset_read: <file>: <reason>`, exit 2.
"""
from __future__ import annotations

import argparse
import ctypes
import itertools
import json
import os
import struct
import sys
import zlib
from dataclasses import dataclass, field

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir))
from _safety import UnsafeDest, check_output_dir, check_output_file, fresh, safe_file  # noqa: E402

PACKAGE_TAG = 0x9E2A83C1

# --- object versions (numbers needed to branch the layout) -------------------------------------
UE4_STRUCT_GUID_IN_PROPERTY_TAG = 441
UE4_PACKAGE_SUMMARY_HAS_COMPATIBLE_ENGINE_VERSION = 444
UE4_SERIALIZE_TEXT_IN_PACKAGES = 459
UE4_COOKED_ASSETS_IN_EDITOR_SUPPORT = 485
UE4_PROPERTY_GUID_IN_PROPERTY_TAG = 503
UE4_NAME_HASHES_SERIALIZED = 504
UE4_PRELOAD_DEPENDENCIES_IN_COOKED_EXPORTS = 507
UE4_TEMPLATE_INDEX_IN_COOKED_EXPORTS = 508
UE4_ADDED_SEARCHABLE_NAMES = 510
UE4_64BIT_EXPORTMAP_SERIALSIZES = 511
UE4_ADDED_PACKAGE_SUMMARY_LOCALIZATION_ID = 516
UE4_ADDED_PACKAGE_OWNER = 518
UE4_NON_OUTER_PACKAGE_IMPORT = 520

UE5_NAMES_REFERENCED_FROM_EXPORT_DATA = 1001
UE5_PAYLOAD_TOC = 1002
UE5_OPTIONAL_RESOURCES = 1003
UE5_LARGE_WORLD_COORDINATES = 1004
UE5_REMOVE_OBJECT_EXPORT_PACKAGE_GUID = 1005
UE5_TRACK_OBJECT_EXPORT_IS_INHERITED = 1006
UE5_ADD_SOFTOBJECTPATH_LIST = 1008
UE5_DATA_RESOURCES = 1009
UE5_SCRIPT_SERIALIZATION_OFFSET = 1010
UE5_PROPERTY_TAG_EXTENSION = 1011
UE5_PROPERTY_TAG_COMPLETE_TYPE_NAME = 1012
UE5_METADATA_SERIALIZATION_OFFSET = 1014
UE5_VERSE_CELLS = 1015
UE5_PACKAGE_SAVED_HASH = 1016
UE5_IMPORT_TYPE_HIERARCHIES = 1018
UE5_KNOWN_MAX = 1018

# --- custom versions (GUID as the four uint32 words, and the thresholds we branch on) ----------
CV_RELEASE = (0x9C54D522, 0xA8264FBE, 0x94210746, 0x61B482D0)
CV_EDITOR = (0xE4B068ED, 0xF49442E9, 0xA231DA0B, 0x2E46BB41)
CV_UE5_MAIN = (0x697DD581, 0xE64F41AB, 0xAA4A51EC, 0xBEB7B628)
CV_FORTNITE_MAIN = (0x601D1886, 0xAC644F84, 0xAA16D3DE, 0x0DEAC7D6)
CV_RENDERING = (0x12F88B9F, 0x88754AFC, 0xA67CD90C, 0x383ABD29)
CV_ENTERPRISE = (0x9DFFBCD6, 0x494F0158, 0xE2211282, 0x3C92A888)

REL_MD_NEW_SERIALIZATION = 17
REL_MD_NEW_FORMAT = 31
ED_REFACTOR_MESH_EDITOR_MATERIALS = 8
ED_UPROPERTY_FOR_MESH_SECTION = 10
ED_MD_NEW_ATTRIBUTE_FORMAT = 26
ED_STATIC_MESH_DEPRECATED_RAW_MESH = 28
ED_MD_BULKDATA_GUID = 29
ED_MD_REMOVED_HOLES = 30
ED_MD_TRIANGLES = 35
UE5_MD_NEW_FORMAT = 4
UE5_SERIALIZE_MESH_DESCRIPTION_BASE = 25
UE5_MD_VIRTUALIZATION = 41
UE5_VBD_UNIQUE_GUIDS = 51
FN_MD_FOR_SKELETAL_MESH = 133
FN_TRIANGLE_LABELS = 257
RENDER_DEPRECATED_HIGHRES_SOURCE_MESH = 49
ENT_MD_BULKDATA_GUID_IS_HASH = 8

# editor bulk data flags
EBD_IS_VIRTUALIZED = 1 << 0
EBD_HAS_SIDECAR = 1 << 1
EBD_REFERENCES_LEGACY_FILE = 1 << 2
EBD_LEGACY_FILE_IS_COMPRESSED = 1 << 3
EBD_REFERENCES_WORKSPACE = 1 << 8
EBD_STORED_IN_TRAILER = 1 << 9
EBD_IS_COOKED = 1 << 10

# legacy bulk data flags
BULK_PAYLOAD_AT_END = 1 << 0
BULK_ZLIB = 1 << 1
BULK_SEPARATE_FILE = 1 << 8
BULK_SIZE64 = 1 << 13
BULK_NO_OFFSET_FIXUP = 1 << 16

TRAILER_HEADER_TAG = 0xD1C43B2E80A5F697
TRAILER_FOOTER_TAG = 0x29BFCA045138DE76


class UAssetError(Exception):
    """A file we cannot read; the message says why (one line)."""


class _TooDeep(UAssetError):
    """Property nesting beyond MAX_NESTING (never swallowed by the per-property error capture)."""


MAX_PAYLOAD_BYTES = 256 << 20   # hard cap on any decoded payload (--max-payload-bytes)
MAX_NESTING = 64              # tagged-property struct nesting
MAX_NAME_ELEMENTS = 1 << 24   # elements of an index-compressed name attribute (no per-element bytes)
MAX_BLOCK_EXP = 30
MAX_SOURCE_MODELS = 8         # the engine's MAX_STATIC_MESH_LODS
MAX_PY_OBJECTS = 1 << 22      # per-element Python objects of one mesh payload (legacy sparse items, chunks)
MIN_PY_OBJECTS = 1 << 12      # floor for small payloads (attribute entries of a tiny mesh; ~1 MB at most)

# what malformed data can still raise inside numpy/struct/dict code: turned into one-line errors
_MALFORMED = (KeyError, IndexError, ValueError, TypeError, AttributeError, OverflowError, struct.error,
              zlib.error, MemoryError, RecursionError, ZeroDivisionError)


def _one_line(exc: BaseException) -> str:
    if isinstance(exc, UAssetError):
        msg = str(exc)
    elif isinstance(exc, MemoryError):
        msg = "out of memory while decoding (hostile or oversized data)"
    elif isinstance(exc, RecursionError):
        msg = "structure nested too deeply"
    else:
        msg = f"malformed data ({type(exc).__name__}: {exc})"
    return " ".join(msg.split())


def _guarded(fn):
    """Wrapper: malformed-data exceptions from the decoding code become UAssetError (bounds are the
    first line of defence; this keeps a missed case a one-line error)."""
    import functools

    @functools.wraps(fn)
    def inner(*a, **k):
        try:
            return fn(*a, **k)
        except UAssetError:
            raise
        except _MALFORMED as exc:
            raise UAssetError(_one_line(exc)) from None
    return inner


# ------------------------------------------------------------------------------------------------
# binary reader
# ------------------------------------------------------------------------------------------------
class Reader:
    def __init__(self, data: bytes | memoryview, pos: int = 0, ctx: "Package | None" = None):
        self.data = memoryview(data) if not isinstance(data, memoryview) else data
        self.pos = pos
        self.depth = 0
        self.ctx = ctx
        # set by mesh payload readers: use strings for FNames (FNameAsStringProxyArchive)
        self.names_as_strings = False
        # elements that are allocated without bytes of their own (bit-array slots, index-compressed names)
        # are charged here; a mesh payload gets len(payload) units (every real element owns >= 1 byte)
        self.budget: int | None = None
        # per-element Python objects (dict items, chunk arrays): a compressible payload must not turn a few KB
        # of file into gigabytes of objects; a mesh payload gets min(len/8, MAX_PY_OBJECTS) units
        self.objects: int | None = None

    def charge(self, n: int) -> None:
        if self.budget is not None:
            self.budget -= n
            if self.budget < 0:
                raise UAssetError("more elements than the payload has bytes (hostile or damaged data)")

    def charge_objects(self, n: int) -> None:
        if self.objects is not None:
            self.objects -= n
            if self.objects < 0:
                raise UAssetError(f"more mesh elements than the reader decodes per payload (one per 8 payload bytes, {MAX_PY_OBJECTS} at most)")

    def need(self, n: int) -> None:
        if n < 0 or self.pos < 0 or self.pos + n > len(self.data):
            raise UAssetError(f"truncated read: need {n} bytes at {self.pos}, size {len(self.data)}")

    def bytes(self, n: int) -> bytes:
        self.need(n)
        b = bytes(self.data[self.pos:self.pos + n])
        self.pos += n
        return b

    def _unpack(self, fmt: str, n: int):
        self.need(n)
        v = struct.unpack_from(fmt, self.data, self.pos)
        self.pos += n
        return v

    def u8(self) -> int: return self._unpack("<B", 1)[0]
    def u16(self) -> int: return self._unpack("<H", 2)[0]
    def i32(self) -> int: return self._unpack("<i", 4)[0]
    def u32(self) -> int: return self._unpack("<I", 4)[0]
    def i64(self) -> int: return self._unpack("<q", 8)[0]
    def u64(self) -> int: return self._unpack("<Q", 8)[0]
    def f32(self) -> float: return self._unpack("<f", 4)[0]
    def f64(self) -> float: return self._unpack("<d", 8)[0]
    def bool32(self) -> bool:
        v = self.u32()
        if v > 1:
            raise UAssetError(f"bad bool {v} at {self.pos - 4}")
        return bool(v)

    def guid(self) -> tuple:
        return self._unpack("<4I", 16)

    def fstring(self) -> str:
        n = self.i32()
        if n == 0:
            return ""
        if n > 0:
            if n > 1 << 24:
                raise UAssetError(f"string length {n} too large at {self.pos - 4}")
            raw = self.bytes(n)
            return raw[:-1].decode("latin-1")
        n = -n
        if n > 1 << 24:
            raise UAssetError(f"string length {n} too large at {self.pos - 4}")
        raw = self.bytes(2 * n)
        return raw[:-2].decode("utf-16-le", errors="replace")

    def count(self, limit: int = 1 << 28) -> int:
        n = self.i32()
        if n < 0 or n > limit:
            raise UAssetError(f"bad element count {n} at {self.pos - 4}")
        return n

    def count_of(self, item_size: int, limit: int = 1 << 28) -> int:
        """An element count whose elements take at least item_size bytes each: bounded by the bytes left."""
        n = self.count(limit)
        if n * item_size > len(self.data) - self.pos:
            raise UAssetError(f"element count {n} does not fit in the data at {self.pos - 4}")
        return n

    def fname(self) -> str:
        if self.names_as_strings:
            return self.fstring()
        idx = self.i32()
        num = self.i32()
        names = self.ctx.names if self.ctx is not None else []
        if not 0 <= idx < len(names):
            raise UAssetError(f"name index {idx} out of range ({len(names)}) at {self.pos - 8}")
        s = names[idx]
        return f"{s}_{num - 1}" if num > 0 else s

    def array(self, n: int, dtype: str) -> np.ndarray:
        dt = np.dtype(dtype)
        nb = n * dt.itemsize
        self.need(nb)
        a = np.frombuffer(self.data, dtype=dt, count=n, offset=self.pos).copy()
        self.pos += nb
        return a


# ------------------------------------------------------------------------------------------------
# package
# ------------------------------------------------------------------------------------------------
@dataclass
class Import:
    class_package: str
    class_name: str
    outer: int
    name: str


@dataclass
class Export:
    class_index: int
    super_index: int
    outer: int
    name: str
    serial_size: int
    serial_offset: int
    script_start: int = 0
    script_end: int = 0
    class_name: str = ""


@dataclass
class Package:
    path: str
    data: bytes
    legacy_version: int = 0
    ue4: int = 0
    ue5: int = 0
    licensee: int = 0
    custom: dict = field(default_factory=dict)
    total_header_size: int = 0
    package_flags: int = 0
    names: list = field(default_factory=list)
    imports: list = field(default_factory=list)
    exports: list = field(default_factory=list)
    bulk_data_start: int = 0
    payload_toc_offset: int = -1
    saved_by: str = ""
    trailer: dict | None = None

    def cv(self, guid: tuple) -> int:
        return self.custom.get(guid, -1)

    def ue5_at_least(self, v: int) -> bool:
        return self.ue5 >= v

    def resolve(self, index: int) -> str:
        if index == 0:
            return "None"
        if index < 0:
            i = -index - 1
            return self.imports[i].name if i < len(self.imports) else f"<import {i}?>"
        i = index - 1
        return self.exports[i].name if i < len(self.exports) else f"<export {i}?>"

    def class_of(self, index: int) -> str:
        if index < 0:
            i = -index - 1
            return self.imports[i].class_name if i < len(self.imports) else "?"
        if index > 0:
            return self.exports[index - 1].class_name
        return ""


def _engine_version(r: Reader) -> str:
    major, minor, patch = r.u16(), r.u16(), r.u16()
    cl = r.u32()
    branch = r.fstring()
    return f"{major}.{minor}.{patch}-{cl}+{branch}"


@_guarded
def read_package(path: str, data: bytes | None = None) -> Package:
    if data is None:
        with open(path, "rb") as fh:
            data = fh.read()
    pkg = Package(path=path, data=data)
    r = Reader(data, 0, pkg)
    if len(data) < 32:
        raise UAssetError("file too small for a package summary")
    tag = r.u32()
    if tag != PACKAGE_TAG:
        raise UAssetError(f"not an Unreal package (tag {tag:#x})")
    legacy = r.i32()
    pkg.legacy_version = legacy
    if legacy >= 0 or legacy < -9:
        raise UAssetError(f"unsupported legacy file version {legacy}")
    if legacy != -4:
        r.i32()  # legacy UE3 version
    pkg.ue4 = r.i32()
    if legacy <= -8:
        pkg.ue5 = r.i32()
    pkg.licensee = r.i32()
    if pkg.ue4 == 0 and pkg.ue5 == 0 and pkg.licensee == 0:
        raise UAssetError("unversioned package (cooked); only editor packages are supported")
    if pkg.ue5 > UE5_KNOWN_MAX:
        raise UAssetError(f"package UE5 version {pkg.ue5} is newer than this reader knows ({UE5_KNOWN_MAX})")
    if pkg.ue5 >= UE5_PACKAGE_SAVED_HASH:
        r.bytes(20)  # saved hash
        pkg.total_header_size = r.i32()
    # custom versions (optimized format: guid + int32)
    if legacy <= -2:
        if legacy == -2:
            raise UAssetError("enum-based custom versions (very old package) not supported")
        n = r.count(4096)
        for _ in range(n):
            g = r.guid()
            if legacy == -3 or legacy == -4 or legacy == -5:
                v = r.i32()
                r.fstring()  # friendly name (guid format)
            else:
                v = r.i32()
            pkg.custom[g] = v
    if pkg.ue5 < UE5_PACKAGE_SAVED_HASH:
        pkg.total_header_size = r.i32()
    r.fstring()  # package name (unused)
    pkg.package_flags = r.u32()
    filter_editor_only = bool(pkg.package_flags & 0x80000000)
    name_count, name_offset = r.i32(), r.i32()
    if pkg.ue5 >= UE5_ADD_SOFTOBJECTPATH_LIST:
        r.i32(); r.i32()
    if not filter_editor_only and pkg.ue4 >= UE4_ADDED_PACKAGE_SUMMARY_LOCALIZATION_ID:
        r.fstring()
    if pkg.ue4 >= UE4_SERIALIZE_TEXT_IN_PACKAGES:
        r.i32(); r.i32()
    export_count, export_offset = r.i32(), r.i32()
    import_count, import_offset = r.i32(), r.i32()
    if pkg.ue5 >= UE5_VERSE_CELLS:
        r.i32(); r.i32(); r.i32(); r.i32()
    if pkg.ue5 >= UE5_METADATA_SERIALIZATION_OFFSET:
        r.i32()
    r.i32()  # depends offset
    r.i32(); r.i32()  # soft package references (>= 384, always true here)
    if pkg.ue4 >= UE4_ADDED_SEARCHABLE_NAMES:
        r.i32()
    r.i32()  # thumbnail table offset
    if pkg.ue5 >= UE5_IMPORT_TYPE_HIERARCHIES:
        r.i32(); r.i32()
    if pkg.ue5 < UE5_PACKAGE_SAVED_HASH:
        r.guid()
    if not filter_editor_only:
        if pkg.ue4 >= UE4_ADDED_PACKAGE_OWNER:
            r.guid()
        if UE4_ADDED_PACKAGE_OWNER <= pkg.ue4 < UE4_NON_OUTER_PACKAGE_IMPORT:
            r.guid()
    gen = r.count(1 << 16)
    for _ in range(gen):
        r.i32(); r.i32()
    pkg.saved_by = _engine_version(r)
    if pkg.ue4 >= UE4_PACKAGE_SUMMARY_HAS_COMPATIBLE_ENGINE_VERSION:
        _engine_version(r)
    compression_flags = r.u32()
    chunks = r.count(1 << 16)
    if chunks or compression_flags:
        raise UAssetError("package-level compression (cooked package) not supported")
    r.u32()  # package source
    n_add = r.count(1 << 16)
    for _ in range(n_add):
        r.fstring()
    if legacy > -7:
        r.i32()
    r.i32()  # asset registry data offset
    pkg.bulk_data_start = r.i64()
    r.i32()  # world tile info
    n_chunks = r.count(1 << 16)
    for _ in range(n_chunks):
        r.i32()
    r.i32(); r.i32()  # preload dependencies (>= 507)
    if pkg.ue5 >= UE5_NAMES_REFERENCED_FROM_EXPORT_DATA:
        r.i32()
    if pkg.ue5 >= UE5_PAYLOAD_TOC:
        pkg.payload_toc_offset = r.i64()
    if pkg.ue5 >= UE5_DATA_RESOURCES:
        r.i32()

    # each name takes >= 4 bytes, each import >= 28, each export >= 60: counts must fit the file
    if not (0 < name_count < 1 << 22) or not (0 < name_offset < len(data)) \
            or name_count * 4 > len(data) - name_offset:
        raise UAssetError(f"bad name table ({name_count} @ {name_offset})")
    for what, cnt, off, size in (("import", import_count, import_offset, 28), ("export", export_count, export_offset, 60)):
        if cnt < 0 or (cnt and not (0 <= off < len(data) and cnt * size <= len(data) - off)):
            raise UAssetError(f"bad {what} table ({cnt} @ {off})")
    r.pos = name_offset
    for _ in range(name_count):
        s = r.fstring()
        if pkg.ue4 >= UE4_NAME_HASHES_SERIALIZED:
            r.u32()
        pkg.names.append(s)

    r.pos = import_offset
    for _ in range(import_count):
        cp, cn = r.fname(), r.fname()
        outer = r.i32()
        nm = r.fname()
        if pkg.ue4 >= UE4_NON_OUTER_PACKAGE_IMPORT and not filter_editor_only:
            r.fname()
        if pkg.ue5 >= UE5_OPTIONAL_RESOURCES:
            r.bool32()
        pkg.imports.append(Import(cp, cn, outer, nm))

    r.pos = export_offset
    for _ in range(export_count):
        ci, si = r.i32(), r.i32()
        if pkg.ue4 >= UE4_TEMPLATE_INDEX_IN_COOKED_EXPORTS:
            r.i32()
        outer = r.i32()
        nm = r.fname()
        r.u32()  # object flags
        if pkg.ue4 < UE4_64BIT_EXPORTMAP_SERIALSIZES:
            ssize, soff = r.i32(), r.i32()
        else:
            ssize, soff = r.i64(), r.i64()
        r.bool32(); r.bool32(); r.bool32()
        if pkg.ue5 < UE5_REMOVE_OBJECT_EXPORT_PACKAGE_GUID:
            r.guid()
        if pkg.ue5 >= UE5_TRACK_OBJECT_EXPORT_IS_INHERITED:
            r.bool32()
        r.u32()  # package flags
        r.bool32()  # not always loaded for editor game
        if pkg.ue4 >= UE4_COOKED_ASSETS_IN_EDITOR_SUPPORT:
            r.bool32()
        if pkg.ue5 >= UE5_OPTIONAL_RESOURCES:
            r.bool32()
        if pkg.ue4 >= UE4_PRELOAD_DEPENDENCIES_IN_COOKED_EXPORTS:
            for _ in range(5):
                r.i32()
        e = Export(ci, si, outer, nm, ssize, soff)
        if pkg.ue5 >= UE5_SCRIPT_SERIALIZATION_OFFSET:
            e.script_start, e.script_end = r.i64(), r.i64()
        pkg.exports.append(e)
    for e in pkg.exports:
        e.class_name = pkg.resolve(e.class_index)
        if not (0 <= e.serial_offset and 0 <= e.serial_size and e.serial_offset + e.serial_size <= len(data)):
            raise UAssetError(f"export {e.name} outside the file")
    if pkg.payload_toc_offset is not None and pkg.payload_toc_offset > 0:
        pkg.trailer = read_trailer(data, pkg.payload_toc_offset)
    return pkg


def read_trailer(data: bytes, offset: int) -> dict:
    r = Reader(data, offset)
    if r.u64() != TRAILER_HEADER_TAG:
        raise UAssetError("package trailer header tag mismatch")
    version = r.u32()
    header_len = r.u32()
    payloads_len = r.u64()
    if version < 1:
        r.u8()  # legacy access mode
    n = r.count_of(29, 1 << 20)
    entries = {}
    for _ in range(n):
        ident = r.bytes(20)
        off, csize, rsize = r.i64(), r.u64(), r.u64()
        if version >= 2:
            r.u16(); r.u16()
        access = r.u8() if version >= 1 else 0
        entries[ident] = (off, csize, rsize, access)
    return {"offset": offset, "header_len": header_len, "payloads_len": payloads_len, "entries": entries}


# ------------------------------------------------------------------------------------------------
# tagged properties
# ------------------------------------------------------------------------------------------------
@dataclass
class TypeName:
    """Property type as a tree: name + parameters (e.g. ArrayProperty(StructProperty(Vector)))."""
    name: str
    params: list = field(default_factory=list)

    def p(self, i: int) -> "TypeName | None":
        return self.params[i] if i < len(self.params) else None

    def __str__(self) -> str:
        return self.name + (f"({','.join(str(x) for x in self.params)})" if self.params else "")


@dataclass
class Tag:
    name: str
    type: TypeName
    size: int
    array_index: int = 0
    bool_val: bool = False
    binary: bool = False  # UE5 tag flag: struct serialized natively, not as nested tags
    skipped: bool = False


def _read_type_name_tree(r: Reader) -> TypeName:
    # flat pre-order list of (name, inner count)
    nodes = []
    remaining = 1
    while remaining > 0:
        nm = r.fname()
        inner = r.i32()
        if inner < 0 or inner > 64:
            raise UAssetError(f"bad type-name inner count {inner}")
        nodes.append((nm, inner))
        remaining += inner - 1
        if len(nodes) > 256:
            raise UAssetError("type name too deep")
    it = iter(nodes)

    def build() -> TypeName:
        nm, inner = next(it)
        return TypeName(nm, [build() for _ in range(inner)])
    return build()


def read_tag(r: Reader) -> Tag | None:
    pkg = r.ctx
    name = r.fname()
    if name == "None":
        return None
    if pkg.ue5 >= UE5_PROPERTY_TAG_COMPLETE_TYPE_NAME:
        tn = _read_type_name_tree(r)
        size = r.i32()
        flags = r.u8()
        t = Tag(name, tn, size)
        t.bool_val = bool(flags & 0x10)
        t.binary = bool(flags & 0x08)
        t.skipped = bool(flags & 0x20)
        if flags & 0x01:
            t.array_index = r.i32()
        if flags & 0x02:
            r.guid()
        if flags & 0x04:
            ext = r.u8()
            if ext & 0x02:
                r.u8(); r.bool32()
            if ext & 0x04:
                r.bool32()
        return t
    tname = r.fname()
    size = r.i32()
    aidx = r.i32()
    tn = TypeName(tname)
    t = Tag(name, tn, size, aidx)
    if tname == "StructProperty":
        sname = r.fname()
        if pkg.ue4 >= UE4_STRUCT_GUID_IN_PROPERTY_TAG:
            r.guid()
        tn.params = [TypeName(sname)]
    elif tname == "BoolProperty":
        t.bool_val = bool(r.u8())
    elif tname == "ByteProperty":
        en = r.fname()
        if en != "None":
            tn.params = [TypeName(en)]
    elif tname == "EnumProperty":
        en = r.fname()
        tn.params = [TypeName(en), TypeName("ByteProperty")]
    elif tname in ("ArrayProperty", "SetProperty", "OptionalProperty"):
        tn.params = [TypeName(r.fname())]
    elif tname == "MapProperty":
        tn.params = [TypeName(r.fname()), TypeName(r.fname())]
    if pkg.ue4 >= UE4_PROPERTY_GUID_IN_PROPERTY_TAG:
        if r.u8():
            r.guid()
    if pkg.ue5 >= UE5_PROPERTY_TAG_EXTENSION:
        ext = r.u8()
        if ext & 0x02:
            r.u8(); r.bool32()
        if ext & 0x04:
            r.bool32()
    return t


def _vec(r: Reader, n: int, lwc: bool):
    return tuple(r.f64() if lwc else r.f32() for _ in range(n))


# natively serialized structs we decode (all others with known size are skipped by tag size)
def _read_native_struct(r: Reader, sname: str, end: int):
    lwc = r.ctx.ue5 >= UE5_LARGE_WORLD_COORDINATES
    if sname in ("Vector", "Rotator"):
        return _vec(r, 3, lwc)
    if sname in ("Vector3f",):
        return _vec(r, 3, False)
    if sname == "Vector2D":
        return _vec(r, 2, lwc)
    if sname in ("Vector4", "Quat", "Plane"):
        return _vec(r, 4, lwc)
    if sname == "LinearColor":
        return _vec(r, 4, False)
    if sname == "Color":
        return tuple(r.bytes(4))
    if sname == "IntPoint":
        return (r.i32(), r.i32())
    if sname == "IntVector":
        return (r.i32(), r.i32(), r.i32())
    if sname == "Guid":
        return r.guid()
    if sname == "Box":
        mn, mx = _vec(r, 3, lwc), _vec(r, 3, lwc)
        valid = r.u8()
        return {"min": mn, "max": mx, "valid": valid}
    if sname in ("PerPlatformFloat", "PerPlatformInt", "PerPlatformBool", "PerQualityLevelInt",
                 "PerQualityLevelFloat"):
        cooked = r.bool32()
        if sname.startswith("PerPlatform"):
            default = r.f32() if sname == "PerPlatformFloat" else (r.i32() if sname == "PerPlatformInt" else r.bool32())
        else:
            default = r.i32() if sname.endswith("Int") else r.f32()
        rest = None
        if r.pos < end:
            rest = r.bytes(end - r.pos)  # per-platform overrides map: not needed
        return {"default": default, "cooked": cooked, "overrides_bytes": len(rest) if rest else 0}
    if sname in ("SoftObjectPath", "SoftClassPath"):
        return _soft_path(r)
    return None


NATIVE_STRUCTS = {"Vector", "Vector3f", "Vector2D", "Vector4", "Quat", "Plane", "Rotator", "LinearColor",
                  "Color", "IntPoint", "IntVector", "Guid", "Box", "PerPlatformFloat", "PerPlatformInt",
                  "PerPlatformBool", "PerQualityLevelInt", "PerQualityLevelFloat", "SoftObjectPath",
                  "SoftClassPath", "DateTime", "Timespan", "FrameNumber", "FrameRate", "Box2D",
                  "Vector2f", "Vector4f", "Matrix", "Transform", "Sphere", "TwoVectors"}


def _soft_path(r: Reader):
    pkg = r.ctx
    if pkg.ue5 >= 1007:  # FSOFTOBJECTPATH_REMOVE_ASSET_PATH_FNAMES: top-level path = package + asset names
        p, a = r.fname(), r.fname()
        sub = r.fstring()
        return f"{p}.{a}" + (f":{sub}" if sub else "")
    p = r.fname()
    sub = r.fstring()
    return p + (f":{sub}" if sub else "")


def read_value(r: Reader, tn: TypeName, end: int, tag: Tag | None = None, in_container: bool = False):
    t = tn.name
    if t == "BoolProperty":
        if in_container:
            return bool(r.u8())
        return tag.bool_val if tag else False
    if t in ("IntProperty",):
        return r.i32()
    if t == "Int8Property":
        return struct.unpack("<b", r.bytes(1))[0]
    if t == "Int16Property":
        return struct.unpack("<h", r.bytes(2))[0]
    if t == "Int64Property":
        return r.i64()
    if t == "UInt16Property":
        return r.u16()
    if t == "UInt32Property":
        return r.u32()
    if t == "UInt64Property":
        return r.u64()
    if t == "FloatProperty":
        return r.f32()
    if t == "DoubleProperty":
        return r.f64()
    if t in ("NameProperty",):
        return r.fname()
    if t == "StrProperty":
        return r.fstring()
    if t in ("ObjectProperty", "ClassProperty", "WeakObjectProperty", "LazyObjectProperty",
             "InterfaceProperty"):
        if t == "LazyObjectProperty":
            return r.guid()
        idx = r.i32()
        return {"ref": idx, "name": r.ctx.resolve(idx)}
    if t in ("SoftObjectProperty", "SoftClassProperty"):
        return _soft_path(r)
    if t == "ByteProperty":
        enum = tn.p(0)
        if enum is not None and enum.name != "None" and not in_container:
            return r.fname()
        if in_container and enum is not None and enum.name != "None":
            # in arrays, enum bytes stored as names when the tag size says so; handled by caller
            return r.fname()
        return r.u8()
    if t == "EnumProperty":
        return r.fname()
    if t == "TextProperty":
        raise _Skip()
    if t == "StructProperty":
        sname = tn.p(0).name if tn.p(0) else "?"
        binary = tag.binary if tag is not None else False
        if sname in NATIVE_STRUCTS or binary:
            v = _read_native_struct(r, sname, end)
            if v is None:
                raise _Skip()
            return v
        return read_properties(r, end)
    if t == "ArrayProperty" or t == "SetProperty":
        r.depth += 1
        try:
            if r.depth > MAX_NESTING:
                raise _TooDeep(f"tagged properties nested deeper than {MAX_NESTING}")
            return _read_container(r, t, tn, end)
        finally:
            r.depth -= 1
    if t == "MapProperty":
        raise _Skip()
    raise _Skip()


def _read_container(r: Reader, t: str, tn: TypeName, end: int):
    inner = tn.p(0)
    if t == "SetProperty":
        nrem = r.count()
        for _ in range(nrem):
            raise _Skip()
    n = r.count()
    if n > max(0, end - r.pos):  # every element takes at least one byte
        raise UAssetError(f"array of {n} elements does not fit the property")
    if inner is None:
        raise _Skip()
    if inner.name == "StructProperty" and r.ctx.ue5 < UE5_PROPERTY_TAG_COMPLETE_TYPE_NAME:
        itag = read_tag(r)
        inner = itag.type
    out = []
    for _ in range(n):
        out.append(read_value(r, inner, end, None, in_container=True))
    return out


class _Skip(Exception):
    pass


def read_properties(r: Reader, end: int) -> dict:
    """Read a tagged property list until 'None'. Unknown values are skipped by size."""
    props: dict = {}
    r.depth += 1
    try:
        if r.depth > MAX_NESTING:
            raise _TooDeep(f"tagged properties nested deeper than {MAX_NESTING}")
        return _read_property_list(r, end, props)
    finally:
        r.depth -= 1


def _read_property_list(r: Reader, end: int, props: dict) -> dict:
    while True:
        tag = read_tag(r)
        if tag is None:
            break
        vstart = r.pos
        vend = vstart + tag.size
        if tag.size < 0 or vend > len(r.data) or vend > end:
            raise UAssetError(f"property {tag.name} size {tag.size} runs past the object")
        if tag.skipped:
            value = None
        else:
            try:
                value = read_value(r, tag.type, vend, tag)
                if r.pos != vend:
                    value = {"_partial": value, "_type": str(tag.type)} if r.pos < vend else {"_misread": str(tag.type)}
            except _Skip:
                value = {"_skipped": str(tag.type)}
            except _TooDeep:
                raise
            except UAssetError as exc:
                value = {"_error": str(exc), "_type": str(tag.type)}
        r.pos = vend
        key = tag.name if tag.array_index == 0 else f"{tag.name}[{tag.array_index}]"
        props[key] = value
    return props


@_guarded
def read_export_properties(pkg: Package, e: Export) -> tuple[dict, int]:
    """Tagged properties of an export; returns (props, offset after the property list)."""
    r = Reader(pkg.data, e.serial_offset, pkg)
    end = e.serial_offset + e.serial_size
    if pkg.ue5 >= UE5_PROPERTY_TAG_EXTENSION:
        ctl = r.u8()
        if ctl & 0x02:
            r.u8()
    props = read_properties(r, end)
    # UObject: optional object guid after the properties
    if r.pos + 4 <= end:
        has_guid = r.u32()
        if has_guid == 1:
            r.guid()
        elif has_guid != 0:
            raise UAssetError(f"{e.name}: unexpected data after properties ({has_guid})")
    return props, r.pos


# ------------------------------------------------------------------------------------------------
# payload containers and decompression
# ------------------------------------------------------------------------------------------------
CB_MAGIC = 0xB7756362
CB_HEADER = 64  # magic, crc32, method, compressor, level, block exp, block count, raw size, total size, blake3


def lz4_block_decompress(src: bytes, raw_size: int) -> bytes:
    """Plain LZ4 block format (no frame). Output never grows past raw_size (checked before each copy)."""
    if raw_size < 0 or raw_size > MAX_PAYLOAD_BYTES:
        raise UAssetError(f"LZ4: raw size {raw_size} exceeds the limit")
    out = bytearray()
    i, n = 0, len(src)

    def ext(i: int, v: int) -> tuple[int, int]:
        while True:
            if i >= n:
                raise UAssetError("LZ4: truncated length")
            b = src[i]; i += 1
            v += b
            if v > raw_size + 255:
                raise UAssetError("LZ4: run longer than the declared size")
            if b != 255:
                return i, v

    while i < n:
        token = src[i]; i += 1
        lit = token >> 4
        if lit == 15:
            i, lit = ext(i, lit)
        if i + lit > n or len(out) + lit > raw_size:
            raise UAssetError("LZ4: literal run past the input or the declared size")
        out += src[i:i + lit]; i += lit
        if i >= n:
            break
        if i + 2 > n:
            raise UAssetError("LZ4: truncated match offset")
        off = src[i] | (src[i + 1] << 8); i += 2
        if off == 0 or off > len(out):
            raise UAssetError("LZ4: bad match offset")
        ml = token & 15
        if ml == 15:
            i, ml = ext(i, ml)
        ml += 4
        if len(out) + ml > raw_size:
            raise UAssetError("LZ4: match past the declared size")
        start = len(out) - off
        if off >= ml:
            out += out[start:start + ml]
        else:  # overlapping match: the last `off` bytes repeat
            out += (bytes(out[start:]) * (ml // off + 1))[:ml]
    if len(out) != raw_size:
        raise UAssetError(f"LZ4: size {len(out)} != {raw_size}")
    return bytes(out)


class Oodle:
    """Oodle block decoder. Backends, in the order tried:
    'ooz'  : the open-source (GPL-3.0) Kraken/Mermaid/Selkie/Leviathan decoder, through the python
             wrapper `kraken_decompressor` if it is importable (install it yourself; not vendored);
    'lib'  : an Oodle shared library (liboo2core*.so) loaded READ-ONLY via ctypes (--oodle-lib or
             $UE_OODLE_LIB), e.g. the one shipped in an engine source tree.
    """
    def __init__(self, lib_path: str | None = None, prefer: str = "auto"):
        self.backend = None
        self._fn = None
        if prefer in ("auto", "ooz"):
            try:
                import kraken_decompressor  # type: ignore
                self._kd = kraken_decompressor
                self.backend = "ooz"
            except ImportError:
                if prefer == "ooz":
                    raise UAssetError("backend 'ooz' requested but kraken_decompressor is not importable")
        if self.backend is None and prefer in ("auto", "lib"):
            lib_path = lib_path or os.environ.get("UE_OODLE_LIB")
            if lib_path:
                try:
                    lib = ctypes.CDLL(lib_path)
                    fn = lib.OodleLZ_Decompress
                except (OSError, AttributeError) as exc:
                    raise UAssetError(f"cannot load the Oodle library {lib_path!r}: {exc}") from None
                fn.restype = ctypes.c_int64
                fn.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_int64,
                               ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_int64,
                               ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int]
                self._lib = lib
                self._fn = fn
                self.backend = "lib"

    def decompress(self, comp: bytes, raw_size: int) -> bytes:
        if raw_size < 0 or raw_size > MAX_PAYLOAD_BYTES:
            raise UAssetError(f"Oodle block raw size {raw_size} exceeds the limit")
        if self.backend == "ooz":
            out = self._kd.decompress(comp, raw_size)
            if len(out) != raw_size:
                raise UAssetError(f"ooz: size {len(out)} != {raw_size}")
            return bytes(out)
        if self.backend == "lib":
            src = ctypes.create_string_buffer(comp, len(comp))
            dst = ctypes.create_string_buffer(raw_size + 64)
            n = self._fn(src, len(comp), dst, raw_size, 1, 0, 0, None, 0, None, None, None, 0, 3)
            if n != raw_size:
                raise UAssetError(f"Oodle library returned {n}, expected {raw_size}")
            return dst.raw[:raw_size]
        raise UAssetError("payload is Oodle-compressed and no Oodle decoder is available "
                          "(install kraken_decompressor or pass --oodle-lib)")


_OODLE: Oodle | None = None


def set_oodle(lib_path: str | None = None, prefer: str = "auto") -> Oodle:
    global _OODLE
    _OODLE = Oodle(lib_path, prefer)
    return _OODLE


def _limit(max_size: int | None) -> int:
    return MAX_PAYLOAD_BYTES if max_size is None else min(MAX_PAYLOAD_BYTES, max_size)


def decode_compressed_buffer(data: bytes | memoryview, offset: int, max_size: int | None = None) -> tuple[bytes, dict]:
    """Decode an FCompressedBuffer starting at offset. Returns (raw bytes, header info).
    The raw size is bounded by max_size (the declared payload size) and MAX_PAYLOAD_BYTES before anything
    is allocated; block count, block sizes and block exponent are checked against the bytes present."""
    if offset < 0 or offset + CB_HEADER > len(data):
        raise UAssetError("compressed buffer outside the file")
    magic, _crc, method, compressor, level, bexp, nblocks, raw_size, total = struct.unpack_from(">IIBBBBIQQ", data, offset)
    if magic != CB_MAGIC:
        raise UAssetError(f"compressed buffer magic mismatch ({magic:#x})")
    if total < CB_HEADER or offset + total > len(data):
        raise UAssetError("compressed buffer size out of range")
    if raw_size > _limit(max_size):
        raise UAssetError(f"compressed buffer raw size {raw_size} exceeds the limit {_limit(max_size)}")
    info = {"method": {0: "none", 3: "oodle", 4: "lz4"}.get(method, str(method)), "compressor": compressor,
            "level": level, "raw_size": raw_size, "compressed_size": total, "blocks": nblocks}
    body = offset + CB_HEADER
    end = offset + total
    if method == 0:
        if body + raw_size > end:
            raise UAssetError("compressed buffer: stored data runs past the buffer")
        return bytes(data[body:body + raw_size]), info
    if method not in (3, 4):
        raise UAssetError(f"unknown compressed buffer method {method}")
    if body + 4 * nblocks > end:
        raise UAssetError(f"compressed buffer: block count {nblocks} does not fit the buffer")
    if not 0 <= bexp <= MAX_BLOCK_EXP:
        raise UAssetError(f"compressed buffer: block exponent {bexp} out of range")
    bsize = 1 << bexp
    if nblocks != -(-raw_size // bsize):
        raise UAssetError(f"compressed buffer: {nblocks} blocks do not match raw size {raw_size} (block size {bsize})")
    sizes = struct.unpack_from(f">{nblocks}I", data, body)
    pos = body + 4 * nblocks
    out = []
    remaining = raw_size
    for cs in sizes:
        rs = min(bsize, remaining)
        if pos + cs > end:
            raise UAssetError("compressed buffer: block runs past the buffer")
        blk = bytes(data[pos:pos + cs])
        pos += cs
        if cs >= rs:
            out.append(blk[:rs])
        elif method == 4:
            out.append(lz4_block_decompress(blk, rs))
        else:
            if _OODLE is None:
                set_oodle()
            out.append(_OODLE.decompress(blk, rs))
        remaining -= rs
    raw = b"".join(out)
    if len(raw) != raw_size:
        raise UAssetError("compressed buffer decoded to the wrong size")
    return raw, info


def _serialize_compressed_zlib(data: bytes | memoryview, offset: int, max_size: int | None = None) -> bytes:
    """FArchive::SerializeCompressed (zlib): summary tag, chunk table (int64 pairs), zlib streams.
    Each stream is inflated with an output limit (its declared raw size), so a bomb stops at the limit."""
    r = Reader(data, offset)
    tag = r.u64()
    if tag & 0xFFFFFFFF != PACKAGE_TAG:
        raise UAssetError("zlib bulk data: bad tag")
    r.i64()  # chunk size
    r.i64()  # total compressed size
    raw_total = r.i64()
    if raw_total < 0 or raw_total > _limit(max_size):
        raise UAssetError(f"zlib bulk data: raw size {raw_total} exceeds the limit {_limit(max_size)}")
    chunks = []
    got = 0
    while got < raw_total:
        cs, rs = r.i64(), r.i64()
        if cs <= 0 or rs <= 0 or rs > raw_total - got:
            raise UAssetError(f"zlib bulk data: bad chunk entry ({cs}, {rs})")
        chunks.append((cs, rs)); got += rs
    out = []
    for cs, rs in chunks:
        d = zlib.decompressobj()
        try:
            piece = d.decompress(r.bytes(cs), rs)
        except zlib.error as exc:
            raise UAssetError(f"zlib bulk data: {exc}") from None
        if len(piece) != rs or not d.eof or d.unconsumed_tail:
            raise UAssetError("zlib bulk data: chunk does not inflate to its declared size")
        out.append(piece)
    return b"".join(out)


@dataclass
class Payload:
    kind: str  # "editor" | "legacy"
    size: int
    location: str  # "trailer" | "inline" | "end-of-file" | "virtualized" | "sidecar" | "empty"
    offset: int = -1
    flags: int = 0
    payload_id: bytes = b""


def read_editor_bulk_data(r: Reader) -> Payload:
    pkg = r.ctx
    flags = r.u32()
    r.guid()  # bulk data id
    pid = r.bytes(20)
    size = r.i64()
    if size < 0:
        raise UAssetError(f"payload size {size} is negative")
    p = Payload("editor", size, "inline", flags=flags, payload_id=pid)
    if size == 0:
        p.location = "empty"
        return p
    if flags & EBD_STORED_IN_TRAILER:
        ent = pkg.trailer["entries"].get(pid) if pkg.trailer else None
        if ent is None:
            raise UAssetError("payload stored in the package trailer but not listed there")
        off, _cs, _rs, access = ent
        if access == 2 or off < 0:
            p.location = "virtualized"
        elif access == 1:
            p.location, p.offset = "referenced", off
        else:
            p.location = "trailer"
            p.offset = pkg.trailer["offset"] + pkg.trailer["header_len"] + off
        return p
    if flags & (EBD_IS_VIRTUALIZED):
        p.location = "virtualized"
        return p
    if flags & EBD_HAS_SIDECAR:
        p.location = "sidecar"
    if not (flags & EBD_IS_COOKED):
        p.offset = r.i64()
    return p


def read_legacy_bulk_data(r: Reader) -> Payload:
    pkg = r.ctx
    flags = r.u32()
    if flags & BULK_SIZE64:
        count, on_disk = r.i64(), r.i64()
    else:
        count, on_disk = r.i32(), r.i32()
    if count < 0 or on_disk < 0:
        raise UAssetError(f"bulk data sizes ({count}, {on_disk}) are negative")
    off = r.i64()
    if not (flags & BULK_NO_OFFSET_FIXUP):
        off += pkg.bulk_data_start
    p = Payload("legacy", count, "end-of-file", offset=off, flags=flags)
    if count == 0:
        p.location = "empty"
    elif flags & BULK_SEPARATE_FILE:
        p.location = "sidecar"
    elif not (flags & BULK_PAYLOAD_AT_END):
        p.location = "inline"
        p.offset = r.pos
        r.need(on_disk)
        r.pos += on_disk
    p.on_disk = on_disk
    return p


def _slice(pkg: Package, offset: int, size: int) -> bytes:
    if offset < 0 or size < 0 or offset + size > len(pkg.data):
        raise UAssetError(f"payload [{offset}, +{size}) is outside the file ({len(pkg.data)} bytes)")
    return bytes(pkg.data[offset:offset + size])


def load_payload(pkg: Package, p: Payload) -> bytes:
    if p.location == "empty":
        return b""
    if p.location in ("virtualized", "sidecar", "referenced"):
        raise UAssetError(f"payload is {p.location} (not in this .uasset); not supported")
    if p.size < 0 or p.size > MAX_PAYLOAD_BYTES:
        raise UAssetError(f"payload size {p.size} exceeds the limit {MAX_PAYLOAD_BYTES}")
    if p.kind == "editor":
        if p.flags & EBD_REFERENCES_LEGACY_FILE:
            if p.flags & EBD_LEGACY_FILE_IS_COMPRESSED:
                raw = _serialize_compressed_zlib(pkg.data, p.offset, p.size)
            else:
                raw = _slice(pkg, p.offset, p.size)
        else:
            raw, _ = decode_compressed_buffer(pkg.data, p.offset, p.size)
        if len(raw) != p.size:
            raise UAssetError(f"payload size {len(raw)} != declared {p.size}")
        return raw
    if p.flags & BULK_ZLIB:
        raw = _serialize_compressed_zlib(pkg.data, p.offset, p.size)
    else:
        raw = _slice(pkg, p.offset, p.size)
    if len(raw) != p.size:
        raise UAssetError(f"legacy payload size {len(raw)} != declared {p.size}")
    return raw


# ------------------------------------------------------------------------------------------------
# MeshDescription
# ------------------------------------------------------------------------------------------------
# attribute value types, in the order the format numbers them
ATTR_TYPES = ["vec4f", "vec3f", "vec2f", "float", "int32", "bool", "name", "transform"]
ATTR_DTYPE = {"vec4f": ("<f4", 4), "vec3f": ("<f4", 3), "vec2f": ("<f4", 2), "float": ("<f4", 1),
              "int32": ("<i4", 1), "bool": ("u1", 1)}


class MDVersions:
    def __init__(self, pkg: Package):
        self.release = pkg.cv(CV_RELEASE)
        self.editor = pkg.cv(CV_EDITOR)
        self.ue5main = pkg.cv(CV_UE5_MAIN)
        self.fortnite = pkg.cv(CV_FORTNITE_MAIN)
        self.lwc = pkg.ue5 >= UE5_LARGE_WORLD_COORDINATES

    @property
    def new_format(self) -> bool:
        return self.release == REL_MD_NEW_FORMAT or self.ue5main >= UE5_MD_NEW_FORMAT

    @property
    def new_serialization(self) -> bool:
        return self.release >= REL_MD_NEW_SERIALIZATION


def _read_scalar(r: Reader, t: str, v: MDVersions, elementwise: bool):
    if t == "name":
        return r.fstring()
    if t == "transform":
        return [r.f64() if v.lwc else r.f32() for _ in range(10)]
    if t == "bool":
        return bool(r.u32())  # FArchive bool is 4 bytes
    dt, n = ATTR_DTYPE[t]
    return r.array(n, dt)


def _read_elementwise(r: Reader, t: str, v: MDVersions, n: int) -> np.ndarray | list:
    if t in ("name", "transform"):
        r.charge_objects(n * (4 if t == "transform" else 1))  # a str, or a list of 10 floats, per element
        return [_read_scalar(r, t, v, True) for _ in range(n)]
    if t == "bool":
        return r.array(n, "<u4").astype(bool)
    dt, k = ATTR_DTYPE[t]
    a = r.array(n * k, dt)
    return a.reshape(n, k) if k > 1 else a


def _read_bulk(r: Reader, t: str) -> np.ndarray:
    esize = r.i32()
    n = r.count()
    dt, k = ATTR_DTYPE[t]
    want = np.dtype(dt).itemsize * k
    if esize != want:
        raise UAssetError(f"bulk attribute element size {esize} != {want} for {t}")
    a = r.array(n * k, dt)
    return a.reshape(n, k) if k > 1 else a


def _read_attr_array_base(r: Reader, t: str, v: MDVersions):
    """One channel of a bounded attribute (TMeshAttributeArrayBase)."""
    extent = r.u32() if (v.new_format or (t == "name" and v.fortnite >= FN_TRIANGLE_LABELS)) else 1
    if t == "name":
        if v.fortnite >= FN_TRIANGLE_LABELS:
            # index-compressed names: count, unique names, then per-element indices
            nn = r.u32()
            if nn == 0:
                return [], extent
            if nn > MAX_NAME_ELEMENTS:
                raise UAssetError(f"name attribute with {nn} elements exceeds the limit {MAX_NAME_ELEMENTS}")
            nu = r.u32()
            if nu > nn or nu * 4 > len(r.data) - r.pos:
                raise UAssetError(f"name attribute: {nu} unique names for {nn} elements do not fit the data")
            if nu < nn:
                r.charge(nn)  # elements without bytes of their own
            r.charge_objects(nu + nn // 16)  # nu str objects and an nn-slot list
            uniq = [r.fstring() for _ in range(nu)]
            if nu == 1:
                return [uniq[0]] * nn, extent
            if nu == nn:
                return uniq, extent
            isz = r.u8()
            if isz not in (0, 1, 2):
                raise UAssetError(f"name attribute: bad index width {isz}")
            idx = r.array(nn, ("u1", "<u2", "<u4")[isz])
            if nu == 0 or int(idx.max()) >= nu:
                raise UAssetError("name attribute: index past the unique names")
            return [uniq[i] for i in idx], extent
        n = r.count()
        r.charge_objects(n)  # one str per element
        return [r.fstring() for _ in range(n)], extent
    if t == "transform":
        if v.fortnite < FN_MD_FOR_SKELETAL_MESH and v.fortnite >= 0:
            esize, n = r.i32(), r.count()
            if esize < 0:
                raise UAssetError(f"bad transform element size {esize}")
            r.bytes(esize * n)
            return [], extent
        n = r.count()
        r.charge_objects(4 * n)  # a list of 10 floats per element
        return [_read_scalar(r, t, v, True) for _ in range(n)], extent
    if not v.new_serialization:
        n = r.count()
        return _read_elementwise(r, t, v, n), extent
    return _read_bulk(r, t), extent


def _read_attr_set_entry(r: Reader, v: MDVersions, t: str, extent: int) -> dict:
    if extent > 0:
        num = r.i32()
        nch = r.count(4096)
        chans = []
        for _ in range(nch):
            arr, _ext = _read_attr_array_base(r, t, v)
            chans.append(arr)
        default = _read_scalar(r, t, v, False)
        flags = r.u32()
        return {"type": t, "extent": extent, "num": num, "channels": chans, "default": default, "flags": flags}
    # unbounded (variable-length per element), chunked container
    num = r.i32()
    nch = r.count(4096)
    chans = []
    for _ in range(nch):
        nchunks = r.count()
        r.charge_objects(4 * nchunks)  # four arrays per chunk
        data, starts, counts = [], [], []
        base = 0
        for _c in range(nchunks):
            n = r.count()
            d = _read_elementwise(r, t, v, n)
            ne = r.count(1 << 16)
            st = r.array(ne, "<i4"); ct = r.array(ne, "<i4"); r.array(ne, "<i4")
            data.append(d); starts.append(st + base); counts.append(ct)
            base += n
        r.i32()  # num elements
        _read_scalar(r, t, v, False)  # default value
        flat = np.concatenate(data) if data and isinstance(data[0], np.ndarray) else list(itertools.chain.from_iterable(data))
        chans.append({"data": flat, "start": np.concatenate(starts) if starts else np.zeros(0, int),
                      "count": np.concatenate(counts) if counts else np.zeros(0, int)})
    _read_scalar(r, t, v, False)
    flags = r.u32()
    return {"type": t, "extent": 0, "num": num, "channels": chans, "flags": flags}


def _read_attributes_set(r: Reader, v: MDVersions) -> tuple[int, dict]:
    if v.editor < ED_MD_NEW_ATTRIBUTE_FORMAT:
        ntypes = r.i32()
        if ntypes != 7:
            raise UAssetError(f"legacy attribute set with {ntypes} types")
        attrs = {}
        num = 0
        for t in ["vec4f", "vec3f", "vec2f", "float", "int32", "bool", "name"]:
            num = r.i32()
            n = r.count(4096)
            for _ in range(n):
                r.charge_objects(8)  # entry dict, name, default value, channel list
                nm = r.fstring()
                attrs[nm] = _read_attr_set_entry(r, v, t, 1)
        return num, attrs
    num = r.i32()
    n = r.count(4096)
    attrs = {}
    for _ in range(n):
        r.charge_objects(8)  # entry dict, name, default value, channel list
        nm = r.fstring()
        ti = r.u32()
        if ti >= len(ATTR_TYPES):
            raise UAssetError(f"unknown attribute type {ti}")
        extent = r.u32() if v.new_format else 1
        attrs[nm] = _read_attr_set_entry(r, v, ATTR_TYPES[ti], extent)
    return num, attrs


def _read_bitarray(r: Reader) -> np.ndarray:
    nbits = r.i32()
    if nbits < 0 or nbits > 1 << 30:
        raise UAssetError(f"bad bit array size {nbits}")
    r.charge(nbits)
    words = r.array((nbits + 31) // 32, "<u4")
    return np.unpackbits(words.view(np.uint8), count=nbits, bitorder="little").view(bool)


def _fit_alloc(alloc: np.ndarray, n: int) -> np.ndarray:
    """Allocation mask resized to n attribute slots (trailing slots beyond the bit array are unused)."""
    if len(alloc) >= n:
        return alloc[:n]
    return np.concatenate([alloc, np.zeros(n - len(alloc), bool)])


def _attr(attrs: dict, *names: str, channel: int = 0):
    for name in names:
        a = attrs.get(name)
        if a is not None and channel < len(a["channels"]):
            return a["channels"][channel]
    return None


@dataclass
class MeshData:
    """Triangle mesh in UE space (cm, Z-up, left-handed)."""
    positions: np.ndarray          # (V, 3) float32, vertex positions (all vertex slots, unused allowed)
    tri_vi: np.ndarray             # (T, 3) vertex-instance index per corner
    vi_vertex: np.ndarray          # (I,) vertex index per vertex instance
    vi_normal: np.ndarray | None   # (I, 3)
    vi_uv: list                    # list of (I, 2) per UV channel
    tri_group: np.ndarray          # (T,) polygon group (material section)
    num_polygons: int = 0
    num_groups: int = 0
    source: str = ""               # "md-new" | "md-legacy" | "rawmesh"
    triangulated_here: bool = False


@_guarded
def decode_mesh_description(raw: bytes, pkg: Package) -> MeshData:
    v = MDVersions(pkg)
    r = Reader(raw, 0, pkg)
    r.names_as_strings = True
    r.budget = len(raw)
    r.objects = min(max(len(raw) // 8, MIN_PY_OBJECTS), MAX_PY_OBJECTS)
    if v.new_format:
        md = _decode_md_new(r, v)
    else:
        md = _decode_md_legacy(r, v)
    if r.pos != len(raw):
        raise UAssetError(f"mesh description: {len(raw) - r.pos} trailing bytes (layout mismatch)")
    return md


def _decode_md_new(r: Reader, v: MDVersions) -> MeshData:
    n = r.count(64)
    elems = {}
    for _ in range(n):
        nm = r.fstring()
        nch = r.count(64)
        chans = []
        for _c in range(nch):
            alloc = _read_bitarray(r)
            r.i32()  # num holes
            num, attrs = _read_attributes_set(r, v)
            chans.append({"alloc": alloc, "num": num, "attrs": attrs})
        elems[nm] = chans
    verts = elems["Vertices"][0]
    vinst = elems["VertexInstances"][0]
    tris = elems["Triangles"][0]
    # the engine's vertex position attribute name carries a trailing space
    pos = _attr(verts["attrs"], "Position ", "Position")
    vi_vertex = _attr(vinst["attrs"], "VertexIndex", "VertexInstanceVertexIndex")
    tri_vi = _attr(tris["attrs"], "VertexInstanceIndex")
    tri_pg = _attr(tris["attrs"], "PolygonGroupIndex")
    if pos is None or vi_vertex is None or tri_vi is None:
        raise UAssetError("mesh description lacks Position / VertexInstanceVertexIndex / VertexInstanceIndex")
    tv = np.asarray(tri_vi).reshape(-1, 3)
    alloc = _fit_alloc(tris["alloc"], len(tv))
    tri_vi = tv[alloc]
    tri_pg = np.asarray(tri_pg)[alloc] if tri_pg is not None else np.zeros(len(tri_vi), np.int64)
    uvs = []
    uv_attr = vinst["attrs"].get("TextureCoordinate")
    if uv_attr:
        uvs = [np.asarray(c, np.float32).reshape(-1, 2) for c in uv_attr["channels"]]
    nrm = _attr(vinst["attrs"], "Normal")
    pg = elems.get("PolygonGroups", [{"alloc": np.zeros(0, bool)}])[0]
    polys = elems.get("Polygons", [{"alloc": np.zeros(0, bool)}])[0]
    return MeshData(np.asarray(pos, np.float32).reshape(-1, 3), tri_vi.astype(np.int64),
                    np.asarray(vi_vertex, np.int64), None if nrm is None else np.asarray(nrm, np.float32).reshape(-1, 3),
                    uvs, tri_pg.astype(np.int64), int(polys["alloc"].sum()), int(pg["alloc"].sum()), "md-new")


def _read_sparse(r: Reader, read_elem, weight: int = 1, keep: bool = True) -> tuple[np.ndarray, dict]:
    alloc = _read_bitarray(r)
    items = {}
    if read_elem is None:  # elements without data: the mask is all there is
        return alloc, items
    r.charge_objects(weight * int(np.count_nonzero(alloc)))
    for i in np.flatnonzero(alloc):
        item = read_elem()
        if keep:
            items[int(i)] = item
    return alloc, items


def _read_sparse_fixed(r: Reader, k: int, weight: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Sparse elements of k int32 each, read as one (n, k) array: no per-element Python objects. Still
    charged per element: the arrays derived from them (indices, int64 copies) scale with the count."""
    alloc = _read_bitarray(r)
    n = int(np.count_nonzero(alloc))
    r.charge_objects(weight * n)
    return alloc, r.array(n * k, "<i4").reshape(n, k)


def _int_array(r: Reader) -> np.ndarray:
    return r.array(r.count(), "<i4")


def _decode_md_legacy(r: Reader, v: MDVersions) -> MeshData:
    old = not v.new_serialization

    def vert():
        if old:
            _int_array(r); _int_array(r)
        return None

    def vinst():
        vid = r.i32()
        if old:
            _int_array(r)
        return vid

    def edge():
        a, b = r.i32(), r.i32()
        if old:
            _int_array(r)
        return (a, b)

    def tri_legacy():
        t = (r.i32(), r.i32(), r.i32())
        pid = r.i32() if v.editor >= ED_MD_TRIANGLES else -1
        return t, pid

    def poly():
        vis = _int_array(r)
        if v.editor < ED_MD_REMOVED_HOLES:
            nh = r.count()
            r.charge_objects(nh)  # a per-element loop, not stored
            for _ in range(nh):
                _int_array(r)
        if old:
            nt = r.count()
            r.charge_objects(nt)
            for _ in range(nt):
                tri_legacy()
        pg = r.i32()
        return vis, pg

    def pgroup():
        if old:
            _int_array(r)
        return None

    _read_sparse(r, vert if old else None)
    if old:  # elements carry int arrays: read one by one, charged
        vi_alloc, vi_items = _read_sparse(r, vinst)
        _read_sparse(r, edge, keep=False)  # edges are not used
        vi_ids = np.array([vi_items[int(i)] for i in np.flatnonzero(vi_alloc)], np.int64)
        del vi_items
    else:  # fixed-size elements: vertex id; edge vertex pair
        vi_alloc, vi_arr = _read_sparse_fixed(r, 1)
        vi_ids = vi_arr[:, 0].astype(np.int64)
        _read_sparse_fixed(r, 2)
    p_alloc, p_items = _read_sparse(r, poly, 3)
    pg_alloc, _ = _read_sparse(r, pgroup if old else None)
    _, vattrs = _read_attributes_set(r, v)
    _, viattrs = _read_attributes_set(r, v)
    _read_attributes_set(r, v)  # edges
    _read_attributes_set(r, v)  # polygons
    _read_attributes_set(r, v)  # polygon groups
    tri_arr = None
    if v.editor >= ED_MD_TRIANGLES:  # three vertex instances + polygon id, 16 bytes each
        _t_alloc, tri_arr = _read_sparse_fixed(r, 4, 2)
        _read_attributes_set(r, v)
    pos = _attr(vattrs, "Position ", "Position")
    if pos is None:
        raise UAssetError("legacy mesh description lacks vertex Position")
    pos = np.asarray(pos, np.float32).reshape(-1, 3)
    vi_vertex = np.full(len(vi_alloc), -1, np.int64)
    vi_vertex[np.flatnonzero(vi_alloc)] = vi_ids
    triangulated_here = False
    tris, groups = [], []
    if tri_arr is not None:
        tris = tri_arr[:, :3]
        # polygon group of each triangle's polygon; 0 for an unallocated or out-of-range polygon id
        pg_of = np.zeros(len(p_alloc) + 1, np.int64)  # last slot: out of range
        for i, (_vis, pg) in p_items.items():
            pg_of[i] = pg
        pid = tri_arr[:, 3].astype(np.int64)
        groups = pg_of[np.where((pid >= 0) & (pid < len(p_alloc)), pid, len(p_alloc))]
    else:
        triangulated_here = True
        for i in np.flatnonzero(p_alloc):
            vis, pg = p_items[i]
            for k in range(1, len(vis) - 1):  # fan; the engine ear-clips, identical for convex polygons
                tris.append((vis[0], vis[k], vis[k + 1]))
                groups.append(pg)
    uvs = []
    uv_attr = viattrs.get("TextureCoordinate")
    if uv_attr:
        uvs = [np.asarray(c, np.float32).reshape(-1, 2) for c in uv_attr["channels"]]
    nrm = _attr(viattrs, "Normal")
    return MeshData(pos, np.asarray(tris, np.int64).reshape(-1, 3), vi_vertex,
                    None if nrm is None else np.asarray(nrm, np.float32).reshape(-1, 3), uvs,
                    np.asarray(groups, np.int64), int(p_alloc.sum()), int(pg_alloc.sum()), "md-legacy",
                    triangulated_here)


@_guarded
def decode_raw_mesh(raw: bytes) -> MeshData:
    r = Reader(raw, 0)
    ver = r.i32(); r.i32()
    mat = _int_array(r)
    r.array(r.count(), "<u4")  # smoothing masks
    pos = r.array(3 * r.count(), "<f4").reshape(-1, 3)
    wedge = r.array(r.count(), "<u4").astype(np.int64)
    r.array(3 * r.count(), "<f4")  # tangent x
    r.array(3 * r.count(), "<f4")  # tangent y
    nz = r.array(3 * r.count(), "<f4").reshape(-1, 3)
    uvs = []
    for _ in range(8):
        uv = r.array(2 * r.count(), "<f4").reshape(-1, 2)
        if len(uv):
            uvs.append(uv)
    r.array(r.count(), "<u4")  # colours
    if ver >= 1:
        _int_array(r)
    if r.pos != len(raw):
        raise UAssetError(f"raw mesh: {len(raw) - r.pos} trailing bytes")
    nw = len(wedge)
    if nw % 3:
        raise UAssetError("raw mesh wedge count not a multiple of 3")
    nt = nw // 3
    return MeshData(pos.astype(np.float32), np.arange(nw, dtype=np.int64).reshape(nt, 3), wedge,
                    nz if len(nz) == nw else None, [u for u in uvs if len(u) == nw], mat.astype(np.int64)[:nt],
                    nt, int(len(np.unique(mat))) if len(mat) else 0, "rawmesh")


# ------------------------------------------------------------------------------------------------
# StaticMesh export -> LODs
# ------------------------------------------------------------------------------------------------
@dataclass
class LodSource:
    index: int
    kind: str                     # "lod" | "hires"
    payload: Payload | None
    props: dict
    payload_format: str = ""      # "md" | "rawmesh"
    error: str = ""


@dataclass
class StaticMeshInfo:
    name: str
    props: dict
    lods: list
    hires: LodSource | None
    nanite_enabled: bool
    package: Package


def _md_bulk(r: Reader) -> Payload:
    """FMeshDescriptionBulkData::Serialize (loading)."""
    pkg = r.ctx
    ue5m = pkg.cv(CV_UE5_MAIN)
    if ue5m < UE5_MD_VIRTUALIZATION:
        p = read_legacy_bulk_data(r)
    else:
        p = read_editor_bulk_data(r)
    if pkg.cv(CV_EDITOR) >= ED_MD_BULKDATA_GUID:
        r.guid()
    if pkg.cv(CV_ENTERPRISE) >= ENT_MD_BULKDATA_GUID_IS_HASH:
        r.bool32()
    return p


def _bulk_object_payload(pkg: Package, ref: int) -> Payload | None:
    if ref <= 0 or ref > len(pkg.exports):
        return None
    e = pkg.exports[ref - 1]
    _props, pos = read_export_properties(pkg, e)
    r = Reader(pkg.data, pos, pkg)
    p = _md_bulk(r)
    end = e.serial_offset + e.serial_size
    if r.pos > end:
        raise UAssetError(f"{e.name}: bulk data header runs past the object")
    return p


def _ref(v) -> int:
    return v.get("ref", 0) if isinstance(v, dict) else 0


@_guarded
def read_static_mesh(pkg: Package) -> StaticMeshInfo:
    sms = [e for e in pkg.exports if e.class_name == "StaticMesh"]
    if not sms:
        raise UAssetError("no StaticMesh export in this package")
    e = sms[0]
    props, pos = read_export_properties(pkg, e)
    end = e.serial_offset + e.serial_size
    models = props.get("SourceModels") or []
    if not isinstance(models, list):
        raise UAssetError("SourceModels property not readable")
    if len(models) > MAX_SOURCE_MODELS:
        raise UAssetError(f"{len(models)} source models (the engine allows {MAX_SOURCE_MODELS})")
    lods = [LodSource(i, "lod", None, m if isinstance(m, dict) else {}) for i, m in enumerate(models)]
    ue5m = pkg.cv(CV_UE5_MAIN)
    editor = pkg.cv(CV_EDITOR)
    if ue5m >= UE5_SERIALIZE_MESH_DESCRIPTION_BASE:
        for lod in lods:
            try:
                lod.payload = _bulk_object_payload(pkg, _ref(lod.props.get("StaticMeshDescriptionBulkData")))
                lod.payload_format = "md"
                if lod.payload is None:
                    lod.error = "no mesh description object"
            except UAssetError as exc:
                lod.error = str(exc)
    else:
        # inline in the StaticMesh export, after its native header
        r = Reader(pkg.data, pos, pkg)
        gflags, _cflags = r.u8(), r.u8()
        editor_stripped = bool(gflags & 1)
        r.bool32()  # cooked
        r.i32(); r.i32()  # body setup, nav collision
        if not editor_stripped and pkg.cv(CV_RENDERING) < RENDER_DEPRECATED_HIGHRES_SOURCE_MESH:
            r.fstring(); r.u32()
        r.guid()  # lighting guid
        for _ in range(r.count(1 << 16)):
            r.i32()  # sockets
        if editor_stripped:
            raise UAssetError("editor data stripped (cooked mesh)")
        for lod in lods:
            if editor < ED_STATIC_MESH_DEPRECATED_RAW_MESH:
                lod.payload = read_legacy_bulk_data(r)
                r.guid(); r.bool32()
                lod.payload_format = "rawmesh"
            else:
                valid = r.bool32()
                lod.payload_format = "md"
                if valid:
                    lod.payload = _md_bulk(r)
                else:
                    # not inline: the mesh description lives in its own bulk-data object
                    ref = _ref(lod.props.get("StaticMeshDescriptionBulkData"))
                    if ref:
                        try:
                            lod.payload = _bulk_object_payload(pkg, ref)
                        except UAssetError as exc:
                            lod.error = str(exc)
                    else:
                        lod.payload = Payload("legacy", 0, "empty")
            if r.pos > end:
                raise UAssetError("source model bulk data runs past the StaticMesh object")
    hires = None
    hr = props.get("HiResSourceModel")
    if isinstance(hr, dict) and _ref(hr.get("StaticMeshDescriptionBulkData")):
        hires = LodSource(-1, "hires", None, hr, "md")
        try:
            hires.payload = _bulk_object_payload(pkg, _ref(hr.get("StaticMeshDescriptionBulkData")))
        except UAssetError as exc:
            hires.error = str(exc)
    ns = props.get("NaniteSettings")
    nanite = bool(ns.get("bEnabled")) if isinstance(ns, dict) else False
    return StaticMeshInfo(e.name, props, lods, hires, nanite, pkg)


@_guarded
def load_lod_mesh(info: StaticMeshInfo, lod: LodSource) -> MeshData | None:
    if lod.error:
        raise UAssetError(lod.error)
    if lod.payload is None or lod.payload.location == "empty":
        return None
    raw = load_payload(info.package, lod.payload)
    if lod.payload_format == "rawmesh":
        return decode_raw_mesh(raw)
    return decode_mesh_description(raw, info.package)


# ------------------------------------------------------------------------------------------------
# glTF output
# ------------------------------------------------------------------------------------------------
UE_TO_GLTF = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]], np.float64)  # (x, y, z) -> (x, z, y); det = -1
CM_TO_M = 0.01


@_guarded
def to_gltf_arrays(md: MeshData, uv_channel: int = 0):
    """Split vertices where (vertex, normal, uv0) differ, like an importer would. Returns
    (positions_m (N,3) f32, normals (N,3) f32 | None, uv (N,2) f32 | None, indices (T*3,) u32)."""
    tri_vi = md.tri_vi
    if len(tri_vi) == 0:
        raise UAssetError("mesh has no triangles")
    if tri_vi.min() < 0 or tri_vi.max() >= len(md.vi_vertex):
        raise UAssetError("triangle references a missing vertex instance")
    corner_vi = tri_vi.reshape(-1)
    corner_v = md.vi_vertex[corner_vi]
    if corner_v.min() < 0 or corner_v.max() >= len(md.positions):
        raise UAssetError("vertex instance references a missing vertex")
    cols = [corner_v.astype(np.float64)[:, None]]
    nrm = md.vi_normal[corner_vi] if md.vi_normal is not None and len(md.vi_normal) == len(md.vi_vertex) else None
    uv = md.vi_uv[uv_channel][corner_vi] if len(md.vi_uv) > uv_channel and len(md.vi_uv[uv_channel]) == len(md.vi_vertex) else None
    if nrm is not None:
        cols.append(nrm.astype(np.float64))
    if uv is not None:
        cols.append(uv.astype(np.float64))
    key = np.ascontiguousarray(np.hstack(cols))
    keyv = key.view(np.dtype((np.void, key.dtype.itemsize * key.shape[1]))).ravel()
    _, first, inv = np.unique(keyv, return_index=True, return_inverse=True)
    with np.errstate(all="ignore"):  # non-finite input is refused below, not warned about
        pos = md.positions[corner_v[first]].astype(np.float64) @ UE_TO_GLTF.T * CM_TO_M
    if not np.isfinite(pos).all():
        raise UAssetError("mesh has non-finite vertex positions")
    if nrm is not None and not np.isfinite(nrm[first]).all():
        raise UAssetError("mesh has non-finite vertex normals")
    if uv is not None and not np.isfinite(uv[first]).all():
        raise UAssetError("mesh has non-finite vertex UVs")
    out_n = None
    if nrm is not None:
        n = nrm[first].astype(np.float64) @ UE_TO_GLTF.T
        ln = np.linalg.norm(n, axis=1)
        bad = ln <= 1e-12
        if bad.any():
            # zero-length authored normal (rare): use the area-weighted normal of the triangles using it
            t = pos[inv.reshape(-1, 3)]
            fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            acc = np.zeros_like(n)
            np.add.at(acc, inv.reshape(-1, 3), fn[:, None, :])
            n[bad] = acc[bad]
            ln = np.linalg.norm(n, axis=1)
        out_n = np.where((ln > 1e-12)[:, None], n / np.maximum(ln, 1e-12)[:, None],
                         np.array([0.0, 1.0, 0.0])).astype(np.float32)
    out_uv = uv[first].astype(np.float32) if uv is not None else None
    return pos.astype(np.float32), out_n, out_uv, inv.astype(np.uint32).reshape(-1)


def write_glb(path: str, pos: np.ndarray, nrm, uv, idx: np.ndarray) -> None:
    chunks = []
    views = []
    accessors = []
    off = 0

    def add(arr: np.ndarray, target: int, comp: int, typ: str, minmax: bool = False):
        nonlocal off
        b = arr.tobytes()
        pad = (-len(b)) % 4
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(b), "target": target})
        acc = {"bufferView": len(views) - 1, "componentType": comp, "count": int(arr.shape[0]), "type": typ}
        if minmax:
            acc["min"] = [float(x) for x in arr.min(axis=0)]
            acc["max"] = [float(x) for x in arr.max(axis=0)]
        accessors.append(acc)
        chunks.append(b + b"\0" * pad)
        off += len(b) + pad
        return len(accessors) - 1

    attrs = {"POSITION": add(np.ascontiguousarray(pos, np.float32), 34962, 5126, "VEC3", True)}
    if nrm is not None:
        attrs["NORMAL"] = add(np.ascontiguousarray(nrm, np.float32), 34962, 5126, "VEC3")
    if uv is not None:
        attrs["TEXCOORD_0"] = add(np.ascontiguousarray(uv, np.float32), 34962, 5126, "VEC2")
    ii = add(np.ascontiguousarray(idx, np.uint32), 34963, 5125, "SCALAR")
    gltf = {"asset": {"version": "2.0", "generator": "fymesher uasset_read.py"},
            "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
            "meshes": [{"primitives": [{"attributes": attrs, "indices": ii, "mode": 4}]}],
            "buffers": [{"byteLength": off}], "bufferViews": views, "accessors": accessors}
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((-len(js)) % 4)
    binb = b"".join(chunks)
    total = 12 + 8 + len(js) + 8 + len(binb)
    tmp = path + ".tmp"
    fresh(tmp)  # a planted symlink / hard link at the temp name is replaced, not written through
    with open(tmp, "wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, total))
        fh.write(struct.pack("<II", len(js), 0x4E4F534A)); fh.write(js)
        fh.write(struct.pack("<II", len(binb), 0x004E4942)); fh.write(binb)
    os.replace(tmp, path)


@_guarded
def winding_agreement(md: MeshData) -> float | None:
    """Fraction of triangles (by area) whose geometric normal, computed with the glTF (CCW) rule
    after the UE->glTF transform, points the same way as the authored vertex normals.
    ~1.0 means 'keep the index order' is right; ~0.0 would mean the order must be reversed."""
    if md.vi_normal is None or len(md.vi_normal) != len(md.vi_vertex) or len(md.tri_vi) == 0:
        return None
    v = md.vi_vertex[md.tri_vi]
    p = md.positions[v].astype(np.float64) @ UE_TO_GLTF.T
    gn = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    an = md.vi_normal[md.tri_vi].astype(np.float64).sum(axis=1) @ UE_TO_GLTF.T
    area = np.linalg.norm(gn, axis=1)
    ok = (gn * an).sum(axis=1) > 0
    tot = area.sum()
    return float(area[ok].sum() / tot) if tot > 0 else None


# ------------------------------------------------------------------------------------------------
# summaries and CLI
# ------------------------------------------------------------------------------------------------
def slugify(name: str) -> str:
    out = "".join(c.lower() if c.isalnum() else "-" for c in name)
    while "--" in out:
        out = out.replace("--", "-")
    return out.strip("-") or "mesh"


def _pp_default(v):
    return v.get("default") if isinstance(v, dict) else v


def summarize(info: StaticMeshInfo) -> dict:
    p = info.package
    props = info.props
    ns = props.get("NaniteSettings") if isinstance(props.get("NaniteSettings"), dict) else {}
    mats = props.get("StaticMaterials")
    lods = []
    for lod in info.lods:
        rs = lod.props.get("ReductionSettings") if isinstance(lod.props.get("ReductionSettings"), dict) else {}
        lods.append({
            "index": lod.index,
            "payload": None if lod.payload is None else lod.payload.location,
            "payload_bytes": None if lod.payload is None else lod.payload.size,
            "format": lod.payload_format,
            "screen_size": _pp_default(lod.props.get("ScreenSize")),
            "percent_triangles": rs.get("PercentTriangles"),
            "max_deviation": rs.get("MaxDeviation"),
            "base_lod": rs.get("BaseLODModel"),
            "cached_tris": lod.props.get("CacheMeshDescriptionTrianglesCount"),
            "cached_verts": lod.props.get("CacheMeshDescriptionVerticesCount"),
            "error": lod.error,
        })
    hires = None
    if info.hires is not None:
        hires = {"payload": None if info.hires.payload is None else info.hires.payload.location,
                 "payload_bytes": None if info.hires.payload is None else info.hires.payload.size,
                 "error": info.hires.error}
    return {
        "name": info.name,
        "ue4": p.ue4, "ue5": p.ue5, "saved_by": p.saved_by,
        "num_source_models": len(info.lods),
        "lods": lods,
        "nanite_enabled": info.nanite_enabled,
        "nanite": {k: v for k, v in ns.items() if not isinstance(v, dict)},
        "hires_source": hires,
        "material_slots": len(mats) if isinstance(mats, list) else None,
        "lightmap_coordinate_index": props.get("LightMapCoordinateIndex"),
        "lod_group": props.get("LODGroup"),
        "min_lod": _pp_default(props.get("MinLOD")),
    }


def export_mesh(path: str, out_dir: str, include_hires: bool = False) -> dict:
    """Read one package, write lod<k>.glb (+ hires.glb) into out_dir, return a summary dict."""
    pkg = read_package(path)
    info = read_static_mesh(pkg)
    summ = summarize(info)
    todo = [(lod, f"lod{lod.index}.glb", summ["lods"][lod.index]) for lod in info.lods]
    if include_hires and info.hires is not None:
        todo.append((info.hires, "hires.glb", summ["hires_source"]))
    try:  # REV-FYM-T29: every output name stays inside out_dir (a symlink planted there is not followed out)
        for name in [n for _l, f, _r in todo for n in (f, f + ".tmp")] + ["uasset_summary.json"]:
            safe_file(out_dir, name)
    except UnsafeDest as e:
        raise UAssetError(str(e)) from None
    os.makedirs(out_dir, exist_ok=True)
    for lod, fname, rec in todo:
        try:
            md = load_lod_mesh(info, lod)
        except UAssetError as exc:
            rec["error"] = f"{type(exc).__name__}: {_one_line(exc)}"
            continue
        if md is None:
            rec["generated"] = True  # no stored geometry: the engine derives this LOD at build time
            continue
        try:
            pos, nrm, uv, idx = to_gltf_arrays(md)
            used = np.unique(md.vi_vertex[md.tri_vi.reshape(-1)])
            winding = winding_agreement(md)
        except UAssetError as exc:
            rec["error"] = f"{type(exc).__name__}: {_one_line(exc)}"
            continue
        write_glb(os.path.join(out_dir, fname), pos, nrm, uv, idx)
        rec.update({
            "file": fname, "source": md.source, "tris": int(len(md.tri_vi)), "polygons": md.num_polygons,
            "vertices_used": int(len(used)), "vertex_instances": int(len(np.unique(md.tri_vi))),
            "gltf_vertices": int(len(pos)), "uv_channels": len(md.vi_uv), "groups": md.num_groups,
            "has_normals": nrm is not None, "triangulated_here": md.triangulated_here,
            "winding_agreement": winding,
        })
    with open(fresh(os.path.join(out_dir, "uasset_summary.json")), "w") as fh:
        json.dump(summ, fh, indent=1, default=str)
    return summ


def _cmd_info(a) -> int:
    pkg = read_package(a.file)
    out = {"ue4": pkg.ue4, "ue5": pkg.ue5, "licensee": pkg.licensee, "saved_by": pkg.saved_by,
           "names": len(pkg.names), "imports": len(pkg.imports),
           "exports": [{"name": e.name, "class": e.class_name, "size": e.serial_size} for e in pkg.exports],
           "trailer_payloads": len(pkg.trailer["entries"]) if pkg.trailer else 0}
    if any(e.class_name == "StaticMesh" for e in pkg.exports):
        out["static_mesh"] = summarize(read_static_mesh(pkg))
    if a.json:
        print(json.dumps(out, indent=1, default=str))
    else:
        sm = out.get("static_mesh")
        print(f"UE4 {pkg.ue4} UE5 {pkg.ue5} saved by {pkg.saved_by}; {len(pkg.exports)} exports")
        if sm:
            print(f"StaticMesh {sm['name']}: {sm['num_source_models']} source model(s), nanite={sm['nanite_enabled']}, "
                  f"material slots={sm['material_slots']}")
            for lod in sm["lods"]:
                print(f"  LOD{lod['index']}: payload={lod['payload']} ({lod['payload_bytes']} B) screen={lod['screen_size']} "
                      f"percent_tris={lod['percent_triangles']} cached_tris={lod['cached_tris']}")
    return 0


def _guard(path, what: str) -> None:
    """FYM-T29: an output directory may not be a git tree, a drive root, the home dir, ... (scripts/bench/_safety.py)."""
    try:
        check_output_dir(path, what)
    except UnsafeDest as e:
        raise UAssetError(str(e)) from None


def _cmd_export(a) -> int:
    a.out = os.path.expanduser(a.out)  # REV-FYM-T29r: write where the check looked (a quoted '~' is not the cwd's ./~)
    _guard(a.out, "--out")
    summ = export_mesh(a.file, a.out, a.hires)
    bad = [l for l in summ["lods"] if l.get("error")]
    for l in summ["lods"]:
        if not l.get("error"):
            print(f"LOD{l['index']}: " + ("generated by the engine (no stored geometry)" if l.get("generated")
                                          else f"{l['tris']} tris -> {os.path.join(a.out, l['file'])}"))
    if bad:  # one line, exit 2 (main prints it)
        raise UAssetError("; ".join(f"LOD{l['index']}: {l['error']}" for l in bad))
    return 0


def _scan_one(job):
    global MAX_PAYLOAD_BYTES
    path, rel, out_root, hires, oodle_lib, oodle_prefer, slug, max_payload = job
    MAX_PAYLOAD_BYTES = max_payload
    parts = rel.split(os.sep)
    pack = parts[0] if len(parts) > 1 else "-"
    row = {"pack": pack, "rel": rel, "slug": slug}
    try:
        if oodle_lib or oodle_prefer != "auto":
            set_oodle(oodle_lib, oodle_prefer)
        out_dir = os.path.join(out_root, pack, slug) if out_root else None
        if out_dir:
            base = os.path.realpath(out_root)
            if os.path.commonpath([base, os.path.realpath(out_dir)]) != base:
                raise UAssetError("output directory would leave --out-root")
            summ = export_mesh(path, out_dir, hires)
        else:
            summ = summarize(read_static_mesh(read_package(path)))
        row["summary"] = summ
        lod_errors = [f"LOD{l['index']}: {l['error']}" for l in summ["lods"] if l.get("error")]
        row["status"] = "ok" if not lod_errors else "lod-error"
        if lod_errors:
            row["error"] = "; ".join(lod_errors)
    except UAssetError as exc:
        row["status"] = "error"
        row["error"] = str(exc)
    except Exception as exc:  # report, never crash the scan
        row["status"] = "crash"
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def _cmd_scan(a) -> int:
    a.out_root, a.csv, a.jsonl = (os.path.expanduser(x) if x else x for x in (a.out_root, a.csv, a.jsonl))  # as checked
    if a.out_root:
        _guard(a.out_root, "--out-root")
    for flag, f in (("--csv", a.csv), ("--jsonl", a.jsonl)):
        if f:
            try:
                check_output_file(f, flag)
            except UnsafeDest as e:
                raise UAssetError(str(e)) from None
    for f in (a.csv, a.jsonl):  # the checked parent dir may not exist yet (~/.cache/fymesher-bench): create it now, not
        if f and f != os.devnull:  # after a long scan
            os.makedirs(os.path.dirname(os.path.abspath(f)), exist_ok=True)
    import csv
    from concurrent.futures import ProcessPoolExecutor
    found = []
    for dp, _dn, fn in os.walk(a.root):
        for f in sorted(fn):
            if f.endswith(".uasset") and f.startswith(a.prefix):
                full = os.path.join(dp, f)
                found.append((full, os.path.relpath(full, a.root)))
    found.sort()
    jobs, used = [], set()
    for full, rel in found:  # slugs that collide get -2, -3, ... (never overwrite another mesh)
        parts = rel.split(os.sep)
        pack = parts[0] if len(parts) > 1 else "-"
        base = slugify(os.path.splitext(parts[-1])[0])
        slug, k = base, 1
        while (pack, slug) in used:
            k += 1
            slug = f"{base}-{k}"
        used.add((pack, slug))
        jobs.append((full, rel, a.out_root, a.hires, a.oodle_lib, a.oodle, slug, MAX_PAYLOAD_BYTES))
    rows = []
    with ProcessPoolExecutor(max_workers=max(1, min(4, a.jobs))) as ex:
        for row in ex.map(_scan_one, jobs, chunksize=4):
            rows.append(row)
    with open(a.jsonl, "w") if a.jsonl else open(os.devnull, "w") as fh:
        for row in rows:
            fh.write(json.dumps(row, default=str) + "\n")
    cols = ["pack", "slug", "rel", "status", "error", "ue4", "ue5", "num_source_models", "stored_lods",
            "generated_lods", "nanite_enabled", "hires_source", "material_slots"] + \
           [f"lod{k}_{c}" for k in range(8) for c in ("tris", "gltf_verts", "screen", "pct_tris", "payload")]
    with open(a.csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            s = row.get("summary") or {}
            out = {k: row.get(k) for k in ("pack", "slug", "rel", "status", "error")}
            out.update({k: s.get(k) for k in ("ue4", "ue5", "num_source_models", "nanite_enabled", "material_slots")})
            out["hires_source"] = (s.get("hires_source") or {}).get("payload")
            lods = s.get("lods") or []
            out["stored_lods"] = sum(1 for l in lods if l.get("payload") not in (None, "empty"))
            out["generated_lods"] = sum(1 for l in lods if l.get("payload") == "empty")
            for l in lods[:8]:
                k = l["index"]
                out.update({f"lod{k}_tris": l.get("tris"), f"lod{k}_gltf_verts": l.get("gltf_vertices"),
                            f"lod{k}_screen": l.get("screen_size"), f"lod{k}_pct_tris": l.get("percent_triangles"),
                            f"lod{k}_payload": l.get("payload")})
            w.writerow(out)
    ok = sum(1 for r in rows if r["status"] == "ok")
    print(f"{ok}/{len(rows)} packages read fully; csv -> {a.csv}")
    return 2 if rows and ok == 0 else 0  # nothing readable at all is a failure


def main(argv=None) -> int:
    global MAX_PAYLOAD_BYTES
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--oodle-lib", help="Oodle shared library (liboo2core*.so) to load read-only via ctypes")
    ap.add_argument("--oodle", choices=["auto", "ooz", "lib"], default="auto", help="Oodle backend")
    ap.add_argument("--max-payload-bytes", type=int, default=MAX_PAYLOAD_BYTES,
                    help="refuse any decoded payload larger than this (default %(default)s)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("info"); p.add_argument("file"); p.add_argument("--json", action="store_true")
    p = sub.add_parser("export"); p.add_argument("file"); p.add_argument("--out", required=True)
    p.add_argument("--hires", action="store_true", help="also write the Nanite hi-res source mesh")
    p = sub.add_parser("scan"); p.add_argument("root"); p.add_argument("--csv", required=True)
    p.add_argument("--jsonl"); p.add_argument("--out-root"); p.add_argument("--prefix", default="SM_")
    p.add_argument("--hires", action="store_true"); p.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args(argv)
    subject = getattr(a, "file", None) or getattr(a, "root", "")
    saved_max, saved_oodle = MAX_PAYLOAD_BYTES, _OODLE
    MAX_PAYLOAD_BYTES = max(0, a.max_payload_bytes)
    try:
        if a.oodle_lib or a.oodle != "auto":
            set_oodle(a.oodle_lib, a.oodle)
        return {"info": _cmd_info, "export": _cmd_export, "scan": _cmd_scan}[a.cmd](a)
    except (UAssetError, OSError) + _MALFORMED as exc:
        print(f"uasset_read: {subject}: {_one_line(exc) if not isinstance(exc, OSError) else " ".join(str(exc).split())}", file=sys.stderr)
        return 2
    finally:
        MAX_PAYLOAD_BYTES = saved_max
        globals()["_OODLE"] = saved_oodle


if __name__ == "__main__":
    sys.exit(main())
