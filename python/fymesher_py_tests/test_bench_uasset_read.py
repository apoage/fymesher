"""Unit tests for scripts/bench/ue/uasset_read.py on SYNTHETIC, hand-built data (no Unreal content).

Covers: package summary / name / import / export tables of a UE5 package, complete-type-name property
tags, editor bulk data in the package trailer, compressed buffers (none / LZ4 / raw-stored blocks), the
new-format and the legacy MeshDescription layouts, FRawMesh, the UE -> glTF transform and the GLB writer.
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "bench" / "ue"))
import uasset_read as U  # noqa: E402


# ---------------------------------------------------------------------------------------------- writers
def fstr(s: str) -> bytes:
    if not s:
        return struct.pack("<i", 0)
    b = s.encode("latin-1") + b"\0"
    return struct.pack("<i", len(b)) + b


def i32(*v): return struct.pack(f"<{len(v)}i", *v)
def u32(*v): return struct.pack(f"<{len(v)}I", *v)
def i64(*v): return struct.pack(f"<{len(v)}q", *v)
def f32(*v): return struct.pack(f"<{len(v)}f", *v)


def bitarray(n: int, alloc=None) -> bytes:
    alloc = [True] * n if alloc is None else alloc
    words = [0] * ((n + 31) // 32)
    for i, a in enumerate(alloc):
        if a:
            words[i // 32] |= 1 << (i % 32)
    return i32(n) + u32(*words)


def bulk(fmt: str, values, esize: int) -> bytes:
    data = struct.pack(f"<{len(values)}{fmt}", *values)
    return i32(esize, len(data) // esize) + data


def guid_words(g): return u32(*g)


REL, EDITOR, UE5M, FN, REND, ENT = (U.CV_RELEASE, U.CV_EDITOR, U.CV_UE5_MAIN, U.CV_FORTNITE_MAIN,
                                    U.CV_RENDERING, U.CV_ENTERPRISE)
UE5_CUSTOM = {REL: 44, EDITOR: 40, UE5M: 123, FN: 268, REND: 49, ENT: 11}

# a unit quad in UE space (cm, Z-up): front face looks up (+Z). Corners 0..3 counter-clockwise seen
# from above in UE's (x forward, y right) frame; the triangle order below is the one UE stores for an
# upward-facing quad (validated on real packages: winding_agreement == 1 after the transform).
QUAD = [(0.0, 0.0, 0.0), (100.0, 0.0, 0.0), (100.0, 100.0, 0.0), (0.0, 100.0, 0.0)]
QUAD_TRIS = [0, 2, 1, 0, 3, 2]
QUAD_UV = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]


def attr_entry(name: str, type_index: int, extent: int, num: int, payload: bytes, default: bytes,
               new_format: bool = True) -> bytes:
    out = fstr(name) + u32(type_index)
    if new_format:
        out += u32(extent)
    out += i32(num) + i32(1)  # NumElements, one channel
    if new_format:
        out += u32(extent)
    return out + payload + default + u32(0)


def md_new_quad(label_count: int = 1) -> bytes:
    """New-format MeshDescription (element containers) of QUAD."""
    def element(name: str, n: int, attrs: list[bytes]) -> bytes:
        return fstr(name) + i32(1) + bitarray(n) + i32(0) + i32(n) + i32(len(attrs)) + b"".join(attrs)
    flat = [c for p in QUAD for c in p]
    verts = element("Vertices", 4, [attr_entry("Position ", 1, 1, 4, bulk("f", flat, 12), f32(0, 0, 0))])
    nrm = [0.0, 0.0, 1.0] * 4
    uv = [c for p in QUAD_UV for c in p]
    vinst = element("VertexInstances", 4, [
        attr_entry("VertexIndex", 4, 1, 4, bulk("i", [0, 1, 2, 3], 4), i32(-1)),
        attr_entry("Normal", 1, 1, 4, bulk("f", nrm, 12), f32(0, 0, 0)),
        attr_entry("TextureCoordinate", 2, 1, 4, bulk("f", uv, 8), f32(0, 0)),
    ])
    tris = element("Triangles", 2, [
        attr_entry("VertexInstanceIndex", 4, 3, 2, bulk("i", QUAD_TRIS, 4), i32(-1)),
        attr_entry("PolygonGroupIndex", 4, 1, 2, bulk("i", [0, 0], 4), i32(-1)),
    ])
    # index-compressed FName attribute (format of packages with the triangle-labels version)
    slot = u32(label_count) + u32(1) + fstr("Material_0")
    groups = element("PolygonGroups", 1, [attr_entry("ImportedMaterialSlotName", 6, 1, 1, slot, fstr("None"))])
    return i32(4) + verts + vinst + tris + groups


def compressed_none(raw: bytes) -> bytes:
    hdr = struct.pack(">IIBBBBIQQ", U.CB_MAGIC, 0, 0, 0, 0, 0, 1, len(raw), 64 + len(raw)) + b"\0" * 32
    return hdr + raw


def compressed_blocks(blocks: list[tuple[bytes, int]], method: int, bexp: int) -> bytes:
    """blocks: (stored bytes, raw size). Method 4 = LZ4."""
    raw_total = sum(r for _, r in blocks)
    body = struct.pack(f">{len(blocks)}I", *[len(b) for b, _ in blocks]) + b"".join(b for b, _ in blocks)
    hdr = struct.pack(">IIBBBBIQQ", U.CB_MAGIC, 0, method, 0, 0, bexp, len(blocks), raw_total, 64 + len(body))
    return hdr + b"\0" * 32 + body


# ------------------------------------------------------------------------------------- package builder
def build_ue5_package(payload_raw: bytes, ue5: int = 1017, comp: bytes | None = None, nlod: int = 1) -> bytes:
    names = ["None", "/Script/Engine", "/Script/CoreUObject", "Class", "StaticMesh",
             "StaticMeshDescriptionBulkData", "SM_Test", "MDBulk_0", "/Game/SM_Test", "Package",
             "SourceModels", "ArrayProperty", "StructProperty", "StaticMeshSourceModel", "ObjectProperty",
             "ScreenSize", "PerPlatformFloat", "NaniteSettings", "MeshNaniteSettings", "bEnabled",
             "BoolProperty", "/Script/MeshDescription"]
    ni = {n: i for i, n in enumerate(names)}

    def fn(n: str) -> bytes:
        return i32(ni[n], 0)

    def type_tree(nodes) -> bytes:
        return b"".join(fn(n) + i32(k) for n, k in nodes)

    # imports: 1 Package /Script/Engine, 2 Class StaticMesh, 3 Class StaticMeshDescriptionBulkData
    imports = [("/Script/CoreUObject", "Package", 0, "/Script/Engine"),
               ("/Script/CoreUObject", "Class", -1, "StaticMesh"),
               ("/Script/CoreUObject", "Class", -1, "StaticMeshDescriptionBulkData")]
    imp = b"".join(fn(cp) + fn(cn) + i32(o) + fn(n) + fn("None") + u32(0) for cp, cn, o, n in imports)

    # StaticMesh export body: control byte, tags, None, object-guid flag
    screen = u32(0) + f32(0.5) + i32(0)  # cooked=false, default, empty override map
    source_model = (fn("StaticMeshDescriptionBulkData") + type_tree([("ObjectProperty", 0)]) + i32(4) + b"\0" + i32(2)
                    + fn("ScreenSize") + type_tree([("StructProperty", 1), ("PerPlatformFloat", 0)]) + i32(len(screen))
                    + bytes([0x08]) + screen + fn("None"))
    arr = i32(nlod) + source_model * nlod
    nanite = fn("bEnabled") + type_tree([("BoolProperty", 0)]) + i32(0) + bytes([0x10]) + fn("None")
    sm_body = (b"\0" + fn("SourceModels")
               + type_tree([("ArrayProperty", 1), ("StructProperty", 1), ("StaticMeshSourceModel", 0)])
               + i32(len(arr)) + b"\0" + arr
               + fn("NaniteSettings") + type_tree([("StructProperty", 1), ("MeshNaniteSettings", 0)])
               + i32(len(nanite)) + b"\0" + nanite
               + fn("None") + u32(0))
    payload_id = bytes(range(1, 21))
    comp = compressed_none(payload_raw) if comp is None else comp
    bulk_body = (b"\0" + fn("None") + u32(0)
                 + u32(U.EBD_STORED_IN_TRAILER) + guid_words((1, 2, 3, 4)) + payload_id + i64(len(payload_raw))
                 + guid_words((5, 6, 7, 8)) + u32(0))

    def summary(off) -> bytes:
        s = u32(U.PACKAGE_TAG) + i32(-9, 864, 522, ue5, 0)
        if ue5 >= U.UE5_PACKAGE_SAVED_HASH:
            s += b"\0" * 20 + i32(off["header_end"])
        s += i32(len(UE5_CUSTOM)) + b"".join(guid_words(g) + i32(v) for g, v in UE5_CUSTOM.items())
        if ue5 < U.UE5_PACKAGE_SAVED_HASH:
            s += i32(off["header_end"])
        s += fstr("None") + u32(0)
        s += i32(len(names), off["names"])
        s += i32(0, 0)            # soft object paths
        s += fstr("")             # localization id
        s += i32(0, 0)            # gatherable text
        s += i32(2, off["exports"]) + i32(len(imports), off["imports"])
        if ue5 >= U.UE5_VERSE_CELLS:
            s += i32(0, 0, 0, 0)
        if ue5 >= U.UE5_METADATA_SERIALIZATION_OFFSET:
            s += i32(0)
        s += i32(0) + i32(0, 0) + i32(0) + i32(0)  # depends, soft package refs, searchable names, thumbnails
        if ue5 >= U.UE5_IMPORT_TYPE_HIERARCHIES:
            s += i32(0, 0)
        if ue5 < U.UE5_PACKAGE_SAVED_HASH:
            s += b"\0" * 16
        s += b"\0" * 16           # persistent guid
        s += i32(0)               # generations
        s += struct.pack("<HHHI", 5, 8, 4, 0) + fstr("test") + struct.pack("<HHHI", 5, 8, 4, 0) + fstr("test")
        s += u32(0) + i32(0)      # compression flags, chunks
        s += u32(0) + i32(0)      # package source, additional packages
        s += i32(0) + i64(off["header_end"]) + i32(0) + i32(0) + i32(0, 0) + i32(len(names))
        s += i64(off["trailer"]) + i32(-1)
        return s

    def exports(off) -> bytes:
        out = b""
        for cls, name, body_off, body_len in [(-2, "SM_Test", off["sm"], len(sm_body)),
                                              (-3, "MDBulk_0", off["bulk"], len(bulk_body))]:
            out += i32(cls, 0, 0, 0) + fn(name) + u32(0) + i64(body_len, body_off)
            out += u32(0, 0, 0) + u32(0) + u32(0) + u32(0) + u32(0) + u32(0) + i32(0, 0, 0, 0, 0)
            out += i64(0, 0)
        return out

    name_tab = b"".join(fstr(n) + u32(0) for n in names)
    off = {k: 0 for k in ("names", "imports", "exports", "header_end", "sm", "bulk", "trailer")}
    for _ in range(2):  # sizes do not depend on offset values: two passes settle the layout
        head = summary(off)
        off["names"] = len(head)
        off["imports"] = off["names"] + len(name_tab)
        off["exports"] = off["imports"] + len(imp)
        off["header_end"] = off["exports"] + len(exports(off))
        off["sm"] = off["header_end"]
        off["bulk"] = off["sm"] + len(sm_body)
        off["trailer"] = off["bulk"] + len(bulk_body)
    head = summary(off)
    hlen = 28 + 49
    trailer = (struct.pack("<QIIQ", U.TRAILER_HEADER_TAG, 2, hlen, len(comp)) + i32(1)
               + payload_id + i64(0) + struct.pack("<QQHHB", len(comp), len(payload_raw), 0, 0, 0) + comp)
    trailer += struct.pack("<QQI", U.TRAILER_FOOTER_TAG, len(trailer) + 20, U.PACKAGE_TAG)
    data = head + name_tab + imp + exports(off) + sm_body + bulk_body + trailer
    assert len(head) == off["names"]
    return data


# ---------------------------------------------------------------------------------------------- tests
@pytest.mark.parametrize("ue5", [1013, 1017, 1018])
def test_synthetic_ue5_package_end_to_end(tmp_path, ue5):
    data = build_ue5_package(md_new_quad(), ue5)
    path = tmp_path / "SM_Test.uasset"
    path.write_bytes(data)
    pkg = U.read_package(str(path))
    assert (pkg.ue4, pkg.ue5) == (522, ue5)
    assert [e.class_name for e in pkg.exports] == ["StaticMesh", "StaticMeshDescriptionBulkData"]
    info = U.read_static_mesh(pkg)
    assert info.nanite_enabled is True
    assert len(info.lods) == 1
    assert info.lods[0].props["ScreenSize"]["default"] == pytest.approx(0.5)
    assert info.lods[0].payload.location == "trailer"
    md = U.load_lod_mesh(info, info.lods[0])
    assert md.source == "md-new"
    assert md.tri_vi.tolist() == [[0, 2, 1], [0, 3, 2]]
    assert U.winding_agreement(md) == pytest.approx(1.0)

    out = tmp_path / "out"
    summ = U.export_mesh(str(path), str(out))
    lod0 = summ["lods"][0]
    assert lod0["tris"] == 2 and lod0["vertices_used"] == 4 and lod0["gltf_vertices"] == 4
    glb = (out / "lod0.glb").read_bytes()
    magic, version, total = struct.unpack_from("<III", glb, 0)
    assert (magic, version, total) == (0x46546C67, 2, len(glb))
    jlen = struct.unpack_from("<I", glb, 12)[0]
    gj = json.loads(glb[20:20 + jlen])
    acc = gj["accessors"][gj["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
    # UE (x, y, z) cm -> glTF (x, z, y) m: the quad lies in the glTF XZ plane, y = 0
    assert acc["min"] == pytest.approx([0.0, 0.0, 0.0]) and acc["max"] == pytest.approx([1.0, 0.0, 1.0])
    pos, nrm, uv, idx = U.to_gltf_arrays(md)
    t = pos[idx.reshape(-1, 3)]
    gn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    assert (gn[:, 1] > 0).all(), "counter-clockwise glTF front faces must face +Y (UE +Z)"
    assert np.allclose(nrm, [0.0, 1.0, 0.0])


def test_unversioned_and_garbage_are_one_line_errors(tmp_path):
    p = tmp_path / "x.uasset"
    p.write_bytes(b"\0" * 64)
    with pytest.raises(U.UAssetError, match="not an Unreal package"):
        U.read_package(str(p))
    p.write_bytes(u32(U.PACKAGE_TAG) + i32(-9, 864, 0, 0, 0) + b"\0" * 64)
    with pytest.raises(U.UAssetError, match="unversioned"):
        U.read_package(str(p))
    data = build_ue5_package(md_new_quad())
    p.write_bytes(data[:300])
    with pytest.raises(U.UAssetError):
        U.read_package(str(p))
    assert U.main(["info", str(p)]) == 2


def test_newer_package_version_is_refused(tmp_path):
    p = tmp_path / "x.uasset"
    p.write_bytes(u32(U.PACKAGE_TAG) + i32(-9, 864, 522, U.UE5_KNOWN_MAX + 1, 0) + b"\0" * 64)
    with pytest.raises(U.UAssetError, match="newer"):
        U.read_package(str(p))


def test_lz4_block_with_overlapping_match():
    # literals "abc", then a match of length 9 at offset 3 (overlapping copy), then literal "Z"
    blk = bytes([0x35]) + b"abc" + struct.pack("<H", 3) + bytes([0x10]) + b"Z"
    assert U.lz4_block_decompress(blk, 13) == b"abcabcabcabcZ"
    with pytest.raises(U.UAssetError):
        U.lz4_block_decompress(bytes([0x30]) + b"abc" + struct.pack("<H", 9), 12)


def test_compressed_buffer_methods():
    raw = b"hello world, hello world"
    assert U.decode_compressed_buffer(compressed_none(raw), 0)[0] == raw
    # LZ4, block size 16: block 0 compressed, block 1 stored raw (stored size >= raw size)
    b0 = bytes([0x35]) + b"abc" + struct.pack("<H", 3) + bytes([0x40]) + b"defg"  # abc + 9 + defg = 16 bytes
    b1 = b"tail"
    out, info = U.decode_compressed_buffer(compressed_blocks([(b0, 16), (b1, 4)], 4, 4), 0)
    assert out == b"abcabcabcabcdefg" + b"tail" and info["method"] == "lz4"
    with pytest.raises(U.UAssetError, match="magic"):
        U.decode_compressed_buffer(b"\0" * 80, 0)


def test_oodle_without_decoder_is_an_error():
    o = U.Oodle(lib_path=None, prefer="lib")
    assert o.backend is None
    with pytest.raises(U.UAssetError, match="no Oodle decoder"):
        o.decompress(b"\0" * 8, 16)


class _FakePkg:
    def __init__(self, custom):
        self.custom = custom
        self.ue5 = 0
        self.names = []

    def cv(self, g):
        return self.custom.get(g, -1)


def test_legacy_mesh_description_ue4_27_layout():
    pkg = _FakePkg({REL: 38, EDITOR: 40, ENT: 10, FN: 43})
    flat = [c for p in QUAD for c in p]

    def aset(num, entries):  # attribute set, new attribute format without extents
        return i32(num) + i32(len(entries)) + b"".join(entries)

    pos_entry = attr_entry("Position ", 1, 1, 4, bulk("f", flat, 12), f32(0, 0, 0), new_format=False)
    raw = (bitarray(4)                                   # vertices (no per-element data)
           + bitarray(4) + i32(0, 1, 2, 3)               # vertex instances -> vertex ids
           + bitarray(0)                                 # edges
           + bitarray(2) + i32(3, 0, 2, 1) + i32(0) + i32(3, 0, 3, 2) + i32(0)  # polygons
           + bitarray(1)                                 # polygon groups
           + aset(4, [pos_entry]) + aset(4, []) + aset(0, []) + aset(2, []) + aset(1, [])
           + bitarray(2) + i32(0, 2, 1, 0) + i32(0, 3, 2, 1)  # triangles (+ polygon id)
           + aset(2, []))
    md = U.decode_mesh_description(raw, pkg)
    assert md.source == "md-legacy" and not md.triangulated_here
    assert md.tri_vi.tolist() == [[0, 2, 1], [0, 3, 2]]
    assert md.positions.shape == (4, 3)
    with pytest.raises(U.UAssetError, match="trailing"):
        U.decode_mesh_description(raw + b"\0\0\0\0", pkg)


def test_raw_mesh_ue4_19_layout():
    flat = [c for p in QUAD for c in p]
    wedge = QUAD_TRIS
    raw = (i32(1, 0) + i32(2) + i32(0, 0) + i32(2) + u32(1, 1) + i32(4) + f32(*flat)
           + i32(6) + u32(*wedge)
           + i32(0) + i32(0) + i32(6) + f32(*([0.0, 0.0, 1.0] * 6))
           + i32(6) + f32(*[c for w in wedge for c in QUAD_UV[w]]) + i32(0) * 7
           + i32(0) + i32(1) + i32(0))
    md = U.decode_raw_mesh(raw)
    assert md.source == "rawmesh" and len(md.tri_vi) == 2
    assert md.vi_vertex.tolist() == wedge
    pos, nrm, uv, idx = U.to_gltf_arrays(md)
    assert len(pos) == 4 and len(idx) == 6  # wedges with equal (vertex, normal, uv) merge
    assert U.winding_agreement(md) == pytest.approx(1.0)
    # a zero-length authored normal is replaced by the normal of the faces using it, not a placeholder
    md.vi_normal[1] = 0.0
    pos, nrm, uv, idx = U.to_gltf_arrays(md)
    assert np.allclose(np.linalg.norm(nrm, axis=1), 1.0) and np.allclose(nrm[:, 1], 1.0)


def test_slugify():
    assert U.slugify("SM_Test_Box01") == "sm-test-box01"
    assert U.slugify("SM__A b.c") == "sm-a-b-c"


# ------------------------------------------------------------------------------------ hostile input
# Every count, size and offset read from a package is bounded against the bytes present before it is used
# to unpack or allocate; every failure is one line `uasset_read: <file>: <reason>` and exit code 2.
import random  # noqa: E402
import subprocess  # noqa: E402
import tracemalloc  # noqa: E402
import zlib  # noqa: E402


def cb_header(method, bexp, nblocks, raw_size, total, pad=32):
    return struct.pack(">IIBBBBIQQ", U.CB_MAGIC, 0, method, 0, 0, bexp, nblocks, raw_size, total) + b"\0" * pad


def peak_of(fn):
    tracemalloc.start()
    try:
        try:
            fn()
        except U.UAssetError:
            pass
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_compressed_buffer_block_count_is_bounded_by_the_data():
    data = cb_header(4, 16, 0xFFFFFFFF, 1 << 20, 64 + 16)
    with pytest.raises(U.UAssetError, match="block"):
        U.decode_compressed_buffer(data + b"\0" * 16, 0)


def test_compressed_buffer_raw_size_is_capped_before_any_allocation(monkeypatch):
    class Boom:
        def decompress(self, comp, raw_size):
            raise AssertionError(f"decoder called for {raw_size} raw bytes")
    monkeypatch.setattr(U, "_OODLE", Boom())
    data = cb_header(3, 40, 1, 1 << 33, 64 + 4 + 8) + struct.pack(">I", 8) + b"\0" * 8
    with pytest.raises(U.UAssetError, match="exceeds"):
        U.decode_compressed_buffer(data, 0)
    # a size inside the global cap but above the declared payload size is refused too
    data = cb_header(3, 20, 1, 1 << 20, 64 + 4 + 8) + struct.pack(">I", 8) + b"\0" * 8
    with pytest.raises(U.UAssetError, match="exceeds"):
        U.decode_compressed_buffer(data, 0, max_size=1000)


def test_compressed_buffer_blocks_must_match_the_raw_size():
    # 2 blocks of 16 raw bytes declared, but raw size 100 needs 7 blocks
    data = cb_header(4, 4, 2, 100, 64 + 8 + 8) + struct.pack(">II", 4, 4) + b"\0" * 8
    with pytest.raises(U.UAssetError, match="block"):
        U.decode_compressed_buffer(data, 0)
    # block stored size past the end of the buffer
    data = cb_header(4, 4, 1, 16, 64 + 4 + 4) + struct.pack(">I", 1000) + b"\0" * 4
    with pytest.raises(U.UAssetError, match="block"):
        U.decode_compressed_buffer(data, 0)


def test_lz4_output_is_bounded_by_the_declared_size():
    # literals "ab" then one match of 4 + 255*N bytes: expands far beyond raw_size 16
    blk = bytes([0x2F]) + b"ab" + struct.pack("<H", 1) + bytes([255]) * 200000 + bytes([0])
    assert peak_of(lambda: U.lz4_block_decompress(blk, 16)) < 2_000_000
    with pytest.raises(U.UAssetError):
        U.lz4_block_decompress(blk, 16)
    with pytest.raises(U.UAssetError):  # literal run past the end of the input
        U.lz4_block_decompress(bytes([0xF0, 255]), 100)


def _zlib_serialized(raw_total: int, chunks: list[tuple[bytes, int]]) -> bytes:
    out = struct.pack("<Qqq", U.PACKAGE_TAG, 1 << 17, sum(len(c) for c, _ in chunks))
    out += i64(raw_total)
    for c, rs in chunks:
        out += i64(len(c), rs)
    return out + b"".join(c for c, _ in chunks)


def test_zlib_bomb_is_refused_without_inflating_it(monkeypatch):
    monkeypatch.setattr(U, "MAX_PAYLOAD_BYTES", 1 << 20)
    bomb = zlib.compress(bytes(128 << 20), 9)  # 128 MiB of zeros in ~130 KB
    data = _zlib_serialized(1 << 20, [(bomb, 1 << 20)])
    assert peak_of(lambda: U._serialize_compressed_zlib(data, 0)) < 8 << 20
    with pytest.raises(U.UAssetError):
        U._serialize_compressed_zlib(data, 0)
    # declared total above the cap
    data = _zlib_serialized(1 << 40, [(zlib.compress(b"x"), 1)])
    with pytest.raises(U.UAssetError, match="exceeds"):
        U._serialize_compressed_zlib(data, 0)
    # zero-size / negative chunk entries
    data = _zlib_serialized(10, [(b"", 0), (b"", -5)])
    with pytest.raises(U.UAssetError):
        U._serialize_compressed_zlib(data, 0)


def test_name_attribute_count_is_bounded():
    raw = md_new_quad(label_count=0xFFFFFFFF)
    p = _FakePkg({REL: 44, EDITOR: 40, UE5M: 123, FN: 268})
    assert peak_of(lambda: U.decode_mesh_description(raw, p)) < 50 << 20
    with pytest.raises(U.UAssetError):
        U.decode_mesh_description(raw, p)


def test_bit_array_size_is_bounded_by_the_stream():
    p = _FakePkg({REL: 38, EDITOR: 40, ENT: 10, FN: 43})
    raw = i32(1 << 29) + b"\0" * 64
    with pytest.raises(U.UAssetError):
        U.decode_mesh_description(raw, p)


def test_property_nesting_is_bounded():
    names = ["None", "S", "StructProperty", "Foo"]
    fn = lambda n: i32(names.index(n), 0)  # noqa: E731
    body = fn("None")
    for _ in range(3000):
        tree = fn("StructProperty") + i32(1) + fn("Foo") + i32(0)
        body = fn("S") + tree + i32(len(body)) + b"\0" + body + fn("None")
    pkg = _FakePkg({})
    pkg.ue5 = 1017
    pkg.ue4 = 522
    pkg.names = names
    r = U.Reader(body, 0, pkg)
    with pytest.raises(U.UAssetError, match="nest"):
        U.read_properties(r, len(body))


def test_negative_and_wild_offsets_are_errors():
    data = build_ue5_package(md_new_quad())
    pkg = U.read_package("x", data)
    with pytest.raises(U.UAssetError):
        U.Reader(data, -4).u32()
    p = U.Payload("legacy", 16, "end-of-file", offset=-8, flags=0)
    with pytest.raises(U.UAssetError):
        U.load_payload(pkg, p)
    p = U.Payload("legacy", -1, "end-of-file", offset=0, flags=0)
    with pytest.raises(U.UAssetError):
        U.load_payload(pkg, p)
    p = U.Payload("legacy", 16, "end-of-file", offset=len(data) - 4, flags=0)
    with pytest.raises(U.UAssetError):
        U.load_payload(pkg, p)
    p = U.Payload("editor", 1 << 62, "trailer", offset=0, flags=U.EBD_REFERENCES_LEGACY_FILE)
    with pytest.raises(U.UAssetError):
        U.load_payload(pkg, p)


def _cli(args, capsys):
    rc = U.main(args)
    cap = capsys.readouterr()
    return rc, cap.out, cap.err


def test_hostile_compressed_payload_is_a_one_line_exit_2(tmp_path, capsys):
    path = tmp_path / "SM_Test.uasset"
    raw = md_new_quad()
    bad = cb_header(4, 16, 0xFFFFFFFF, len(raw), 64 + 16) + b"\0" * 16
    path.write_bytes(build_ue5_package(raw, comp=bad))
    for cmd in (["export", str(path), "--out", str(tmp_path / "o")],):
        rc, out, err = _cli(cmd, capsys)
        assert rc == 2
        lines = err.strip().splitlines()
        assert len(lines) == 1 and lines[0].startswith(f"uasset_read: {path}: "), err
        assert "Traceback" not in err


def test_bad_oodle_lib_and_missing_backend_are_one_line_errors(tmp_path, capsys):
    path = tmp_path / "SM_Test.uasset"
    path.write_bytes(build_ue5_package(md_new_quad()))
    rc, out, err = _cli(["--oodle-lib", str(tmp_path / "nope.so"), "info", str(path)], capsys)
    assert rc == 2 and err.startswith("uasset_read: ") and len(err.strip().splitlines()) == 1
    rc, out, err = _cli(["--oodle", "ooz", "info", str(path)], capsys) if _no_ooz() else (2, "", "uasset_read: x")
    assert rc == 2 and err.startswith("uasset_read: ")


def _no_ooz():
    try:
        import kraken_decompressor  # noqa: F401
        return False
    except ImportError:
        return True


def test_max_payload_bytes_flag(tmp_path, capsys):
    path = tmp_path / "SM_Test.uasset"
    raw = md_new_quad()
    path.write_bytes(build_ue5_package(raw))
    rc, out, err = _cli(["--max-payload-bytes", "100", "export", str(path), "--out", str(tmp_path / "o")], capsys)
    assert rc == 2 and "exceeds" in err and len(err.strip().splitlines()) == 1
    assert U.MAX_PAYLOAD_BYTES == 256 << 20  # the flag is scoped to the call
    rc, out, err = _cli(["export", str(path), "--out", str(tmp_path / "o")], capsys)
    assert rc == 0


def test_scan_exit_code_and_error_column(tmp_path, capsys):
    root = tmp_path / "root" / "PackA"
    root.mkdir(parents=True)
    (root / "SM_Bad.uasset").write_bytes(b"\0" * 64)
    rc, out, err = _cli(["scan", str(tmp_path / "root"), "--csv", str(tmp_path / "s.csv"), "--jobs", "1"], capsys)
    assert rc == 2 and "0/1" in out
    assert "not an Unreal package" in (tmp_path / "s.csv").read_text()


def _fuzz_target(data: bytes):
    pkg = U.read_package("fuzz", data)
    info = U.read_static_mesh(pkg)
    for lod in info.lods:
        md = U.load_lod_mesh(info, lod)
        if md is not None:
            U.to_gltf_arrays(md)
            U.winding_agreement(md)


def _mutate(rng: random.Random, data: bytes) -> bytes:
    b = bytearray(data)
    for _ in range(rng.choice([1, 1, 2, 4])):
        mode = rng.random()
        i = rng.randrange(len(b))
        if mode < 0.35:
            b[i] ^= 1 << rng.randrange(8)
        elif mode < 0.7:
            w = rng.choice([4, 8])
            v = rng.choice([0, 1, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 1 << 40, rng.getrandbits(32), 0xFFFFFFFFFFFFFFFF])
            b[i:i + w] = (v & ((1 << (8 * w)) - 1)).to_bytes(w, "little")
        elif mode < 0.85:
            del b[i:i + rng.randrange(1, 40)]
        else:
            b[i:i + 1] = bytes(rng.randrange(256) for _ in range(rng.randrange(1, 9)))
    return bytes(b)


@pytest.mark.parametrize("seed", [20261206, 7])
def test_seeded_mutation_fuzz_only_raises_uasset_error(seed):
    rng = random.Random(seed)
    raw = md_new_quad()
    bases = [build_ue5_package(raw, 1013), build_ue5_package(raw, 1017),
             build_ue5_package(raw, 1017, comp=compressed_blocks([(b"abc", 16)], 4, 4)),
             build_ue5_package(raw, 1018)]
    tracemalloc.start()
    try:
        for n in range(500):
            data = _mutate(rng, bases[n % len(bases)])
            try:
                _fuzz_target(data)
            except U.UAssetError as exc:
                assert "\n" not in str(exc)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 300 << 20


@pytest.mark.parametrize("seed", [11, 12])
def test_seeded_mutation_fuzz_of_mesh_payloads(seed):
    rng = random.Random(seed)
    pkg_new = _FakePkg({REL: 44, EDITOR: 40, UE5M: 123, FN: 268})
    pkg_old = _FakePkg({REL: 38, EDITOR: 40, ENT: 10, FN: 43})
    flat = [c for p in QUAD for c in p]
    pos_entry = attr_entry("Position ", 1, 1, 4, bulk("f", flat, 12), f32(0, 0, 0), new_format=False)

    def aset(num, entries):
        return i32(num) + i32(len(entries)) + b"".join(entries)
    legacy = (bitarray(4) + bitarray(4) + i32(0, 1, 2, 3) + bitarray(0)
              + bitarray(2) + i32(3, 0, 2, 1) + i32(0) + i32(3, 0, 3, 2) + i32(0) + bitarray(1)
              + aset(4, [pos_entry]) + aset(4, []) + aset(0, []) + aset(2, []) + aset(1, [])
              + bitarray(2) + i32(0, 2, 1, 0) + i32(0, 3, 2, 1) + aset(2, []))
    rawmesh = (i32(1, 0) + i32(2) + i32(0, 0) + i32(2) + u32(1, 1) + i32(4) + f32(*flat) + i32(6) + u32(*QUAD_TRIS)
               + i32(0) + i32(0) + i32(6) + f32(*([0.0, 0.0, 1.0] * 6)) + i32(6)
               + f32(*[c for w in QUAD_TRIS for c in QUAD_UV[w]]) + i32(0) * 7 + i32(0) + i32(1) + i32(0))
    cases = [(md_new_quad(), lambda d: U.decode_mesh_description(d, pkg_new)),
             (legacy, lambda d: U.decode_mesh_description(d, pkg_old)),
             (rawmesh, U.decode_raw_mesh)]
    tracemalloc.start()
    try:
        for n in range(900):
            base, fn = cases[n % 3]
            try:
                md = fn(_mutate(rng, base))
                U.to_gltf_arrays(md)
            except U.UAssetError:
                pass
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 300 << 20


def test_output_paths_never_escape_out_root(tmp_path, capsys):
    root = tmp_path / "root"
    outside = tmp_path / "outside"
    outside.mkdir()
    data = build_ue5_package(md_new_quad())
    for pack in ("..", "...", "a b", "PackA", "Pack..B"):
        d = root / pack if pack not in ("..",) else root / "..x"
        d.mkdir(parents=True, exist_ok=True)
        for fname in ("SM_..%2f..%2f..%2foutside.uasset", "SM_..uasset", "SM_\n..uasset", "SM_a\\..\\b.uasset"):
            (d / fname).write_bytes(data)
    (root / "link").symlink_to(outside, target_is_directory=True)
    (outside / "SM_Escaped.uasset").write_bytes(data)
    out_root = tmp_path / "out"
    rc, out, err = _cli(["scan", str(root), "--csv", str(tmp_path / "s.csv"), "--out-root", str(out_root),
                         "--jobs", "1"], capsys)
    assert rc == 0, (out, err)
    assert list(outside.iterdir()) == [outside / "SM_Escaped.uasset"]
    base = out_root.resolve()
    written = [Path(dp) / f for dp, _, fs in __import__("os").walk(out_root) for f in fs]
    assert written
    for w in written:
        assert base in w.resolve().parents
    assert {p.name for p in tmp_path.iterdir()} == {"root", "outside", "out", "s.csv"}


def test_slug_collisions_do_not_overwrite(tmp_path, capsys):
    root = tmp_path / "root" / "P"
    root.mkdir(parents=True)
    data = build_ue5_package(md_new_quad())
    (root / "SM_A-b.uasset").write_bytes(data)
    (root / "SM_A_b.uasset").write_bytes(data)
    rc, out, err = _cli(["scan", str(tmp_path / "root"), "--csv", str(tmp_path / "s.csv"),
                         "--out-root", str(tmp_path / "out"), "--jobs", "1"], capsys)
    assert rc == 0
    assert len(list((tmp_path / "out" / "P").iterdir())) == 2


def test_cli_usage_in_docstring_parses():
    # the module docstring shows the real argument order: global options go before the subcommand
    usage = [l.strip() for l in U.__doc__.splitlines() if l.strip().startswith("uasset_read.py")]
    assert any("--oodle-lib" in l and l.index("--oodle-lib") < l.index(" export") for l in usage), usage


# ------------------------------------------------------------- REV-FYM-B0dr: amplification and depth bounds
def _md_with_name_channels(nch: int, nn: int) -> bytes:
    """md_new_quad with a PolygonGroups name attribute of nch channels, each nn elements of ONE unique name."""
    base = md_new_quad()
    i = base.index(fstr("PolygonGroups"))
    chan = u32(1) + u32(nn) + u32(1) + fstr("M")
    attr = fstr("ImportedMaterialSlotName") + u32(6) + u32(1) + i32(1) + i32(nch) + chan * nch + fstr("None") + u32(0)
    return base[:i] + fstr("PolygonGroups") + i32(1) + bitarray(1) + i32(0) + i32(1) + i32(1) + attr


def test_index_compressed_names_are_charged_against_the_payload():
    # 2 channels x 2^20 names from ~40 bytes: each channel is a 2^20-element list without bytes of its own
    raw = _md_with_name_channels(2, 1 << 20)
    p = _FakePkg({REL: 44, EDITOR: 40, UE5M: 123, FN: 268})
    assert peak_of(lambda: U.decode_mesh_description(raw, p)) < 4 << 20
    with pytest.raises(U.UAssetError, match="more elements than the payload"):
        U.decode_mesh_description(raw, p)
    U.decode_mesh_description(md_new_quad(label_count=1), p)  # the real-sized case still reads


def test_sparse_elements_without_data_are_charged_against_the_payload():
    # legacy layout (new serialization): vertex elements carry no bytes; 2^16 set bits in 8 KiB
    p = _FakePkg({REL: 38, EDITOR: 40, ENT: 10, FN: 43})
    raw = bitarray(1 << 16) + b"\0" * 64
    assert peak_of(lambda: U.decode_mesh_description(raw, p)) < 1 << 20
    with pytest.raises(U.UAssetError, match="more elements than the payload"):
        U.decode_mesh_description(raw, p)


def test_array_nesting_counts_towards_the_nesting_bound():
    # Array^200(Struct) inside Array^200(Struct) ...: few struct levels, deep Python recursion without the bound
    names = ["None", "D", "ArrayProperty", "StructProperty", "Foo"]
    fn = lambda n: i32(names.index(n), 0)  # noqa: E731
    tree = b"".join(fn("ArrayProperty") + i32(1) for _ in range(200)) + fn("StructProperty") + i32(1) + fn("Foo") + i32(0)
    val = fn("None")
    for _ in range(6):
        v = val
        for _ in range(200):
            v = i32(1) + v
        val = fn("D") + tree + i32(len(v)) + b"\0" + v + fn("None")
    pkg = _FakePkg({})
    pkg.ue5, pkg.ue4, pkg.names = 1017, 522, names
    with pytest.raises(U._TooDeep):
        U.read_properties(U.Reader(val, 0, pkg), len(val))


def test_lz4_overlapping_match_is_not_a_per_byte_loop():
    n_trace = 1 << 16
    blk_trace = bytes([0x1F]) + b"a" + struct.pack("<H", 1)
    rest_trace = n_trace - 1 - 4 - 15
    blk_trace += bytes([255]) * (rest_trace // 255) + bytes([rest_trace % 255])
    lines = 0

    def _trace(frame, event, arg):
        nonlocal lines
        if event == "line":
            lines += 1
        return _trace

    old_trace = sys.gettrace()
    sys.settrace(_trace)
    try:
        out_trace = U.lz4_block_decompress(blk_trace, n_trace)
    finally:
        sys.settrace(old_trace)
    assert len(out_trace) == n_trace and out_trace.count(b"a") == n_trace
    assert lines < n_trace // 16, f"too many Python line events ({lines}) for n={n_trace}; per-byte loop?"

    n = 1 << 25
    blk = bytes([0x1F]) + b"a" + struct.pack("<H", 1)
    rest = n - 1 - 4 - 15
    blk += bytes([255]) * (rest // 255) + bytes([rest % 255])
    out = U.lz4_block_decompress(blk, n)
    assert len(out) == n and out.count(b"a") == n
    # the periodic copy keeps the byte order of a multi-byte period
    blk = bytes([0x3F]) + b"abc" + struct.pack("<H", 3) + bytes([0])
    assert U.lz4_block_decompress(blk, 3 + 19) == (b"abc" * 8)[:22]


def test_more_source_models_than_the_engine_allows_is_an_error(tmp_path):
    U.read_static_mesh(U.read_package("x", build_ue5_package(md_new_quad(), nlod=8)))
    with pytest.raises(U.UAssetError, match="source models"):
        U.read_static_mesh(U.read_package("x", build_ue5_package(md_new_quad(), nlod=9)))


# ------------------------------------------------- REV-FYM-B0dr: each bound reports ITS message (not the catch-all)
_CATCH_ALL = ("malformed data (", "out of memory", "structure nested too deeply")


def _bound(fn, match: str):
    with pytest.raises(U.UAssetError, match=match) as ei:
        fn()
    assert not str(ei.value).startswith(_CATCH_ALL), str(ei.value)


def _summary_pairs(data: bytes) -> dict:
    """(count, offset) int32 pairs of the synthetic package summary: names (22), imports (3), exports (2)."""
    out = {}
    for pos in range(24, 300, 1):
        c, off = struct.unpack_from("<ii", data, pos)
        if 100 < off < len(data):
            if c == 22 and "names" not in out:
                out["names"] = pos
            elif c == 2 and "names" in out and "exports" not in out:
                out["exports"] = pos
            elif c == 3 and "exports" in out and "imports" not in out:
                out["imports"] = pos
    return out


def _put(data: bytes, pos: int, fmt: str, v) -> bytes:
    b = bytearray(data)
    struct.pack_into(fmt, b, pos, v)
    return bytes(b)


def test_package_table_bounds_report_their_own_message():
    data = build_ue5_package(md_new_quad())
    pp = _summary_pairs(data)
    assert set(pp) == {"names", "imports", "exports"}
    _bound(lambda: U.read_package("x", _put(data, pp["names"], "<i", (len(data) - struct.unpack_from("<i", data, pp["names"] + 4)[0]) // 4 + 1)), "bad name table")
    for what, size in (("imports", 28), ("exports", 60)):
        off = struct.unpack_from("<i", data, pp[what] + 4)[0]
        _bound(lambda: U.read_package("x", _put(data, pp[what], "<i", (len(data) - off) // size + 1)), f"bad {what[:-1]} table")
    e = U.read_package("x", data).exports[0]
    pos = data.find(i64(e.serial_size, e.serial_offset))
    _bound(lambda: U.read_package("x", _put(data, pos, "<q", len(data) - e.serial_offset + 1)), "outside the file")


def test_compressed_buffer_and_lz4_bounds_report_their_own_message():
    # block count consistent with the raw size (2^20 blocks of 1 byte) but not present in the buffer
    _bound(lambda: U.decode_compressed_buffer(cb_header(4, 0, 1 << 20, 1 << 20, 64 + 16) + b"\0" * 16, 0), "does not fit the buffer")
    # literals "ab", then a match of 4 + 15 + 10 bytes into a 16-byte block
    blk = bytes([0x2F]) + b"ab" + struct.pack("<H", 1) + bytes([10])
    _bound(lambda: U.lz4_block_decompress(blk, 16), "match past the declared size")


def test_mesh_payload_bounds_report_their_own_message():
    p = _FakePkg({REL: 44, EDITOR: 40, UE5M: 123, FN: 268})
    raw = md_new_quad(label_count=(1 << 24) + 1)
    assert peak_of(lambda: U.decode_mesh_description(raw, p)) < 50 << 20
    _bound(lambda: U.decode_mesh_description(raw, p), "exceeds the limit")
    base = md_new_quad()
    i = base.index(u32(1) + u32(1) + fstr("Material_0"))  # extent, count, unique count, name
    _bound(lambda: U.decode_mesh_description(base[:i + 4] + u32(2) + u32(3) + base[i + 12:], p), "do not fit the data")
    # unique names <= elements but more than the remaining bytes can hold (4 bytes minimum each)
    _bound(lambda: U.decode_mesh_description(base[:i] + u32(1000) + u32(1000) + base[i + 8:], p), "do not fit the data")
    # bit array above the size bound
    _bound(lambda: U._read_bitarray(U.Reader(i32((1 << 30) + 1) + b"\0" * 64)), "bad bit array size")
    # raw mesh: a count above the element limit, and one within it but larger than the data
    _bound(lambda: U.decode_raw_mesh(i32(1, 0) + i32((1 << 28) + 1) + b"\0" * 64), "bad element count")
    _bound(lambda: U.decode_raw_mesh(i32(1, 0) + i32(1000) + b"\0" * 64), "truncated read")


def test_scan_refuses_an_out_root_entry_that_links_outside(tmp_path, capsys):
    root = tmp_path / "root" / "PackA"
    root.mkdir(parents=True)
    (root / "SM_Test.uasset").write_bytes(build_ue5_package(md_new_quad()))
    outside = tmp_path / "outside"
    outside.mkdir()
    out_root = tmp_path / "out"
    out_root.mkdir()
    (out_root / "PackA").symlink_to(outside, target_is_directory=True)
    rc, out, err = _cli(["scan", str(tmp_path / "root"), "--csv", str(tmp_path / "s.csv"), "--out-root", str(out_root),
                         "--jobs", "1"], capsys)
    assert rc == 2 and list(outside.iterdir()) == []
    assert "would leave --out-root" in (tmp_path / "s.csv").read_text()


def test_default_payload_cap_is_256_mib():
    assert U.MAX_PAYLOAD_BYTES == 256 * 1024 * 1024


@pytest.mark.parametrize("bad", [float("inf"), float("nan")])
def test_non_finite_positions_are_one_line_errors(tmp_path, capsys, monkeypatch, bad):
    monkeypatch.setattr(sys.modules[__name__], "QUAD", [QUAD[0], (bad, 0.0, 0.0), *QUAD[2:]])
    path = tmp_path / "SM_Test.uasset"
    path.write_bytes(build_ue5_package(md_new_quad()))
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a numpy RuntimeWarning from the refused data must not escape
        rc, out, err = _cli(["export", str(path), "--out", str(tmp_path / "o")], capsys)
    assert rc == 2 and "non-finite vertex positions" in err
    assert len(err.strip().splitlines()) == 1 and "Warning" not in err
    assert not (tmp_path / "o" / "lod0.glb").exists()


def test_non_finite_normals_are_one_line_errors(tmp_path, capsys, monkeypatch):
    raw = md_new_quad()
    nrm = struct.pack("<3f", 0.0, 0.0, 1.0)
    assert nrm in raw
    path = tmp_path / "SM_Test.uasset"
    path.write_bytes(build_ue5_package(raw.replace(nrm, struct.pack("<3f", float("nan"), 0.0, 1.0), 1)))
    rc, out, err = _cli(["export", str(path), "--out", str(tmp_path / "o")], capsys)
    assert rc == 2 and "non-finite vertex normals" in err and len(err.strip().splitlines()) == 1


@pytest.mark.parametrize("bad", [float("inf"), float("nan")])
def test_non_finite_uvs_are_one_line_errors(tmp_path, capsys, bad):
    raw = md_new_quad()
    uv = struct.pack("<2f", 1.0, 1.0)
    assert uv in raw
    path = tmp_path / "SM_Test.uasset"
    path.write_bytes(build_ue5_package(raw.replace(uv, struct.pack("<2f", bad, 1.0), 1)))
    rc, out, err = _cli(["export", str(path), "--out", str(tmp_path / "o")], capsys)
    assert rc == 2 and "non-finite vertex UVs" in err and len(err.strip().splitlines()) == 1
    assert not (tmp_path / "o" / "lod0.glb").exists()


# ------------------------------------------- REV-FYM-B0ds: per-element Python objects are bounded per payload
def _legacy_quad(vi_bits=None, vi_items=None) -> bytes:
    flat = [c for p in QUAD for c in p]

    def aset(num, entries):
        return i32(num) + i32(len(entries)) + b"".join(entries)
    pos_entry = attr_entry("Position ", 1, 1, 4, bulk("f", flat, 12), f32(0, 0, 0), new_format=False)
    return (bitarray(4) + (bitarray(4) if vi_bits is None else vi_bits) + (i32(0, 1, 2, 3) if vi_items is None else vi_items)
            + bitarray(0) + bitarray(2) + i32(3, 0, 2, 1) + i32(0) + i32(3, 0, 3, 2) + i32(0) + bitarray(1)
            + aset(4, [pos_entry]) + aset(4, []) + aset(0, []) + aset(2, []) + aset(1, [])
            + bitarray(2) + i32(0, 2, 1, 0) + i32(0, 3, 2, 1) + aset(2, []))


def test_legacy_fixed_size_items_make_no_python_objects():
    # REV-FYM-B0dt: at the object cap, 4 Mi edges or 2 Mi triangles with large vertex ids built >1 GB of
    # tuples and ints from a 125 KB file; vertex instances, edges and triangles are fixed-size: one array each
    p = _FakePkg({REL: 38, EDITOR: 40, ENT: 10, FN: 43})
    n, m = 1 << 16, 1 << 10  # 2^16 edges and 2^10 extra vertex instances, all with large vertex ids
    big = 1 << 30
    raw = _legacy_quad(vi_bits=i32(4 + m) + b"\xff" * (m // 8) + u32(15), vi_items=i32(0, 1, 2, 3) + i32(big) * m)
    raw = raw.replace(bitarray(0) + bitarray(2), i32(n) + b"\xff" * (n // 8) + i32(big, big + 1) * n + bitarray(2), 1)
    md = U.decode_mesh_description(raw, p)
    assert md.vi_vertex.tolist()[:4] == [0, 1, 2, 3] and len(md.vi_vertex) == 4 + m
    assert md.tri_vi.tolist() == [[0, 2, 1], [0, 3, 2]] and md.tri_group.tolist() == [0, 0]
    assert peak_of(lambda: U.decode_mesh_description(raw, p)) < 3 * len(raw)
    # triangles: polygon group from the triangle's polygon, 0 for an unallocated or out-of-range polygon id
    t = _legacy_quad().replace(i32(0, 2, 1, 0) + i32(0, 3, 2, 1), i32(0, 2, 1, 1) + i32(0, 3, 2, -7))
    t = t.replace(i32(3, 0, 2, 1) + i32(0), i32(3, 0, 2, 1) + i32(3)).replace(i32(3, 0, 3, 2) + i32(0), i32(3, 0, 3, 2) + i32(5))
    assert U.decode_mesh_description(t, p).tri_group.tolist() == [5, 0]
    # still charged per element (the int64 index arrays derived from them scale with the count): 2^16 vertex
    # instances of 4 bytes each are more than one per 8 payload bytes
    vi = _legacy_quad(vi_bits=i32(n) + b"\xff" * (n // 8), vi_items=b"\0" * (4 * n))
    _bound(lambda: U.decode_mesh_description(vi, p), "more mesh elements")


def test_legacy_polygons_are_charged_per_payload(monkeypatch):
    p = _FakePkg({REL: 38, EDITOR: 40, ENT: 10, FN: 43})
    U.decode_mesh_description(_legacy_quad(), p)
    # 2^16 extra polygons of 8 bytes (an empty vertex list + group): an int array + tuple + dict item each
    n = 1 << 16
    raw = _legacy_quad().replace(bitarray(2) + i32(3, 0, 2, 1), i32(2 + n) + b"\xff" * ((2 + n) // 8) + u32(3) + i32(3, 0, 2, 1), 1)
    raw = raw.replace(i32(3, 0, 3, 2) + i32(0), i32(3, 0, 3, 2) + i32(0) + i32(0, 0) * n, 1)
    assert peak_of(lambda: _bound(lambda: U.decode_mesh_description(raw, p), "more mesh elements")) < 2 << 20
    # the absolute cap
    monkeypatch.setattr(U, "MAX_PY_OBJECTS", 8)
    _bound(lambda: U.decode_mesh_description(_legacy_quad(), p), "more mesh elements")


def test_legacy_triangles_are_charged_two_units_each(monkeypatch):
    # REV-FYM-B0dt: the int64 index arrays derived from a 16-byte triangle cost two units; with the absolute
    # cap at 1000, 512 triangles (1024 units) are refused and 500 (1000 units) are not
    p = _FakePkg({REL: 38, EDITOR: 40, ENT: 10, FN: 43})
    monkeypatch.setattr(U, "MAX_PY_OBJECTS", 1000)

    def with_triangles(n, bits):
        return _legacy_quad().replace(bitarray(2) + i32(0, 2, 1, 0) + i32(0, 3, 2, 1),
                                      i32(n) + bits + i32(0, 2, 1, 0) * n, 1)
    U.decode_mesh_description(_legacy_quad(), p)
    _bound(lambda: U.decode_mesh_description(with_triangles(512, b"\xff" * 64), p), "more mesh elements")
    U.decode_mesh_description(with_triangles(480, b"\xff" * 60), p)


def test_list_typed_attributes_and_entries_are_charged_per_payload(monkeypatch):
    # REV-FYM-B0dt: name and transform elements are Python objects (a str, a list of 10 floats); so are
    # attribute entries; a compressible payload made >1 GB of them
    pn = _FakePkg({REL: 44, EDITOR: 40, UE5M: 123, FN: 268})
    base = md_new_quad()

    def with_foo(attrs):
        foo = fstr("Foo") + i32(1) + i32(0) + i32(0) + i32(0) + i32(len(attrs)) + b"".join(attrs)
        return i32(5) + base[4:] + foo
    U.decode_mesh_description(with_foo([]), pn)
    n = 1 << 16
    names = fstr("N") + u32(6) + u32(1) + i32(0) + i32(1) + u32(1) + u32(n) + u32(n) + fstr("ab") * n + fstr("") + u32(0)
    _bound(lambda: U.decode_mesh_description(with_foo([names]), pn), "more mesh elements")
    entries = [fstr(f"a{i:05d}") + u32(4) + u32(1) + i32(0) + i32(0) + i32(0) + u32(0) for i in range(4096)]
    _bound(lambda: U.decode_mesh_description(with_foo(entries), pn), "more mesh elements")
    # a small payload keeps a floor of MIN_PY_OBJECTS units: 64 attribute entries in ~3 KB still read
    U.decode_mesh_description(with_foo(entries[:64]), pn)
    # transforms (10 floats each here) are charged too: the absolute cap
    tf = struct.pack("<10f", *range(10))

    def transforms(k):
        return fstr("T") + u32(7) + u32(1) + i32(0) + i32(1) + u32(1) + i32(k) + tf * k + tf + u32(0)
    monkeypatch.setattr(U, "MAX_PY_OBJECTS", 1024)
    U.decode_mesh_description(with_foo([transforms(16)]), pn)
    big = with_foo([transforms(n)])  # 2.6 MB; decoded unbounded it is 65536 lists of 10 floats (~25 MB)
    assert peak_of(lambda: _bound(lambda: U.decode_mesh_description(big, pn), "more mesh elements")) < 3 * len(big)
    monkeypatch.undo()
    # legacy layout: plain name attribute (one fstring per element)
    pl = _FakePkg({REL: 38, EDITOR: 40, ENT: 10, FN: 43})
    leg = attr_entry("Names", 6, 1, 0, i32(n) + fstr("ab") * n, fstr(""), new_format=False)
    raw = _legacy_quad().replace(i32(2) + i32(0) + i32(1) + i32(0) + bitarray(2), i32(2) + i32(1) + leg + i32(1) + i32(0) + bitarray(2), 1)
    _bound(lambda: U.decode_mesh_description(raw, pl), "more mesh elements")


def test_chunked_name_lists_are_concatenated_linearly():
    import time
    p = _FakePkg({REL: 44, EDITOR: 40, UE5M: 123, FN: 268})
    base = md_new_quad()

    def make_raw(k: int) -> bytes:
        chunk = i32(1) + fstr("ab") + i32(0)
        attr = fstr("N") + u32(6) + u32(0) + i32(0) + i32(1) + i32(k) + chunk * k + i32(0) + fstr("") + fstr("") + u32(0)
        pad = fstr("Pad") + u32(3) + u32(1) + i32(0) + i32(1) + u32(1) + i32(4, 12 * k) + b"\0" * (48 * k) + f32(0) + u32(0)
        return i32(5) + base[4:] + fstr("Foo") + i32(1) + i32(0) + i32(0) + i32(0) + i32(2) + attr + pad

    def min3(fn) -> float:
        best = float("inf")
        for _ in range(5):
            t0 = time.process_time()
            fn()
            best = min(best, time.process_time() - t0)
        return best

    # 16x spread: linear work scales ~16x, quadratic ~256x; CPU time (process_time), bound 48x: linear measured ~16.5x, mutant 76-121x
    k1 = 4_096
    k4 = 16 * k1
    raw1 = make_raw(k1)
    raw4 = make_raw(k4)
    t1 = min3(lambda: U.decode_mesh_description(raw1, p))
    t4 = min3(lambda: U.decode_mesh_description(raw4, p))
    assert t4 < 48.0 * t1, f"chunk concatenation scaled super-linearly: {t1:.4f}s -> {t4:.4f}s ({t4 / t1:.2f}x)"
    # the elements of a chunk are charged: one chunk of 2^16 names from 458 KB
    k = 1 << 16
    one = fstr("N") + u32(6) + u32(0) + i32(0) + i32(1) + i32(1) + i32(k) + fstr("ab") * k + i32(0) + i32(0) + fstr("") + fstr("") + u32(0)
    _bound(lambda: U.decode_mesh_description(i32(5) + base[4:] + fstr("Foo") + i32(1) + i32(0) + i32(0) + i32(0) + i32(1) + one, p),
           "more mesh elements")


def test_polygon_holes_are_charged_per_payload():
    p = _FakePkg({REL: 38, EDITOR: 29, ENT: 10, FN: 43})  # before holes were removed; no triangle container
    flat = [c for q in QUAD for c in q]

    def aset(num, entries):
        return i32(num) + i32(len(entries)) + b"".join(entries)

    def raw(nholes):
        pos = attr_entry("Position ", 1, 1, 4, bulk("f", flat, 12), f32(0, 0, 0), new_format=False)
        return (bitarray(4) + bitarray(4) + i32(0, 1, 2, 3) + bitarray(0)
                + bitarray(2) + i32(3, 0, 2, 1) + i32(nholes) + i32(0) * nholes + i32(0) + i32(3, 0, 3, 2) + i32(0) + i32(0)
                + bitarray(1) + aset(4, [pos]) + aset(4, []) + aset(0, []) + aset(2, []) + aset(1, []))
    assert U.decode_mesh_description(raw(0), p).triangulated_here
    _bound(lambda: U.decode_mesh_description(raw(1 << 16), p), "more mesh elements")


def test_unbounded_attribute_chunks_are_charged_per_payload():
    p = _FakePkg({REL: 44, EDITOR: 40, UE5M: 123, FN: 268})
    base = md_new_quad()

    def with_chunks(nchunks):
        attr = fstr("U") + u32(4) + u32(0) + i32(0) + i32(1) + i32(nchunks) + i32(0, 0) * nchunks + i32(0) + i32(0) + i32(0) + u32(0)
        foo = fstr("Foo") + i32(1) + i32(0) + i32(0) + i32(0) + i32(1) + attr
        return i32(5) + base[4:] + foo
    U.decode_mesh_description(with_chunks(4), p)
    _bound(lambda: U.decode_mesh_description(with_chunks(1 << 14), p), "more mesh elements")
