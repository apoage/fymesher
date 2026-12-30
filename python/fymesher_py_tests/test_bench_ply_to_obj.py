"""Unit tests for scripts/bench/ply_to_obj.py on tiny generated PLY / STL / OFF files.

Part of the default pytest run (moved here from scripts/bench in FYM-B0r so the gate collects it).
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "bench"))
import ply_to_obj  # noqa: E402

# a unit square split into two triangles plus one quad on top (polygon lists of mixed length)
VERTS = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 1.0),
         (1.0, 1.0, 1.0), (0.0, 1.0, 1.0)]
FACES = [(0, 1, 2), (0, 2, 3), (4, 5, 6, 7), (0, 1, 5), (0, 5, 4)]


def parse_obj(path: Path):
    vs, fs = [], []
    for line in path.read_text().splitlines():
        p = line.split()
        if p[0] == "v":
            vs.append(tuple(float(t) for t in p[1:4]))
        elif p[0] == "f":
            fs.append(tuple(int(t) - 1 for t in p[1:]))
    return vs, fs


def write_binary_ply(path: Path, end: str, faces=FACES, verts=VERTS, extra_face_list=True, vtype="float",
                     ctype="uchar", itype="int", trailing_element=True):
    codes = {"float": "f", "double": "d", "uchar": "B", "ushort": "H", "int": "i", "uint": "I"}
    fmt = "binary_little_endian" if end == "<" else "binary_big_endian"
    head = [f"ply", f"format {fmt} 1.0", "comment generated", f"element vertex {len(verts)}",
            f"property {vtype} x", f"property {vtype} y", f"property {vtype} z", "property uchar red",
            f"element face {len(faces)}", f"property list {ctype} {itype} vertex_indices"]
    if extra_face_list:
        head.append("property list uchar float texcoord")
    head.append("property int flags")
    if trailing_element:
        head += ["element edge 1", "property list uchar int ends", "property float w"]
    head.append("end_header")
    body = bytearray()
    for i, (x, y, z) in enumerate(verts):
        body += struct.pack(end + codes[vtype] * 3 + "B", x, y, z, i % 256)
    for f in faces:
        body += struct.pack(end + codes[ctype] + codes[itype] * len(f), len(f), *f)
        if extra_face_list:
            body += struct.pack(end + "B" + "f" * (2 * len(f)), 2 * len(f), *([0.5] * 2 * len(f)))
        body += struct.pack(end + "i", 7)
    if trailing_element:
        body += struct.pack(end + "Bii", 2, 0, 1) + struct.pack(end + "f", 1.0)
    path.write_bytes(("\n".join(head) + "\n").encode() + bytes(body))


@pytest.mark.parametrize("end", ["<", ">"])
@pytest.mark.parametrize("use_numpy", [True, False])
def test_binary_mixed_polygons(tmp_path, end, use_numpy):
    if use_numpy and ply_to_obj.np is None:
        pytest.skip("numpy not installed")
    src = tmp_path / "m.ply"
    write_binary_ply(src, end)
    dst = tmp_path / "m.obj"
    rep = ply_to_obj.convert(src, dst, use_numpy=use_numpy)
    vs, fs = parse_obj(dst)
    assert vs == VERTS
    assert fs == FACES
    assert rep["faces"] == 5 and rep["vertices"] == 8
    assert rep["polygon_sizes"] == {3: 4, 4: 1}


def test_fast_path_chunk_boundaries(tmp_path, monkeypatch):
    """Many faces, a polygon in the middle and at a chunk edge: the fast path must cut, resume and agree."""
    if ply_to_obj.np is None:
        pytest.skip("numpy not installed")
    monkeypatch.setattr(ply_to_obj, "CHUNK", 7)
    faces = [(i % 8, (i + 1) % 8, (i + 2) % 8) for i in range(50)]
    faces[6] = (0, 1, 2, 3)
    faces[7] = (1, 2, 3, 4, 5)
    faces[30] = (3, 4)  # degenerate 2-gon: dropped and counted
    src = tmp_path / "c.ply"
    write_binary_ply(src, "<", faces=faces, ctype="ushort", itype="uint")
    out_fast, out_slow = tmp_path / "f.obj", tmp_path / "s.obj"
    r1 = ply_to_obj.convert(src, out_fast, use_numpy=True)
    r2 = ply_to_obj.convert(src, out_slow, use_numpy=False)
    assert out_fast.read_text() == out_slow.read_text()
    _, fs = parse_obj(out_fast)
    assert fs == [f for f in faces if len(f) >= 3]
    assert r1["dropped_faces"] == r2["dropped_faces"] == 1


def test_double_coordinates_round_trip(tmp_path):
    verts = [(0.1, 1e-17, 123456.789012345678)] + VERTS[1:]
    src = tmp_path / "d.ply"
    write_binary_ply(src, "<", verts=verts, vtype="double", extra_face_list=False, trailing_element=False)
    dst = tmp_path / "d.obj"
    ply_to_obj.convert(src, dst)
    vs, _ = parse_obj(dst)
    assert vs[0] == verts[0]


def test_float32_round_trip_exact(tmp_path):
    v = struct.unpack("<f", struct.pack("<f", 0.1))[0]
    verts = [(v, 1.0 + 2.0 ** -23, 3.4e38)] + VERTS[1:]  # 1 + 2^-23 needs 8+ significant digits
    src = tmp_path / "f.ply"
    write_binary_ply(src, "<", verts=verts)
    dst = tmp_path / "f.obj"
    ply_to_obj.convert(src, dst)
    vs, _ = parse_obj(dst)
    assert [struct.pack("<3f", *p) for p in vs] == [struct.pack("<3f", *p) for p in verts]


def test_ascii_ply_vertex_index_name_and_extra_props(tmp_path):
    src = tmp_path / "a.ply"
    src.write_text("ply\nformat ascii 1.0\ncomment x\nelement vertex 4\nproperty float nx\nproperty float x\n"
                   "property float y\nproperty float z\nelement face 2\nproperty list uchar int vertex_index\n"
                   "property list uchar float texcoord\nend_header\n"
                   "9 0 0 0.123456789012\n9 1 0 0\n9 1 1 0\n9 0 1 0\n3 0 1 2 6 0 0 0 0 0 0\n4 0 1 2 3 0\n")
    dst = tmp_path / "a.obj"
    rep = ply_to_obj.convert(src, dst)
    text = dst.read_text().splitlines()
    assert text[0] == "v 0 0 0.123456789012"  # verbatim tokens
    assert text[-2:] == ["f 1 2 3", "f 1 2 3 4"]
    assert rep["polygon_sizes"] == {3: 1, 4: 1}


def test_point_cloud_and_truncation_are_clean_errors(tmp_path):
    pc = tmp_path / "pc.ply"
    pc.write_bytes(b"ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty float x\nproperty float y\n"
                   b"property float z\nend_header\n" + struct.pack("<3f", 1, 2, 3))
    with pytest.raises(ply_to_obj.PlyError, match="point cloud"):
        ply_to_obj.convert(pc, tmp_path / "pc.obj")
    tr = tmp_path / "tr.ply"
    write_binary_ply(tr, "<")
    tr.write_bytes(tr.read_bytes()[:-30])
    for use_numpy in (True, False):
        with pytest.raises(ply_to_obj.PlyError, match="unexpected end"):
            ply_to_obj.convert(tr, tmp_path / "tr.obj", use_numpy=use_numpy)
    assert not (tmp_path / "tr.obj").exists()


def test_stl_binary_and_ascii_weld_exact(tmp_path):
    tris = [((0, 0, 0), (1, 0, 0), (1, 1, 0)), ((0, 0, 0), (1, 1, 0), (0, 1, 0))]
    b = tmp_path / "b.stl"
    body = b"\0" * 80 + struct.pack("<I", len(tris))
    for t in tris:
        body += struct.pack("<3f", 0, 0, 1) + b"".join(struct.pack("<3f", *p) for p in t) + b"\0\0"
    b.write_bytes(body)
    a = tmp_path / "a.stl"
    a.write_text("solid t\n" + "".join("facet normal 0 0 1\nouter loop\n" + "".join(f"vertex {x} {y} {z}\n" for x, y, z in t)
                                     + "endloop\nendfacet\n" for t in tris) + "endsolid t\n")
    for src in (b, a):
        dst = src.with_suffix(".obj")
        rep = ply_to_obj.convert(src, dst)
        vs, fs = parse_obj(dst)
        assert rep["vertices"] == 4 and len(vs) == 4
        assert fs == [(0, 1, 2), (0, 2, 3)]


def test_off(tmp_path):
    src = tmp_path / "m.off"
    src.write_text("OFF\n# c\n4 2 0\n0 0 0\n1 0 0\n1 1 0\n0 1 0\n3 0 1 2\n3 0 2 3 255 0 0\n")
    dst = tmp_path / "m.obj"
    ply_to_obj.convert(src, dst)
    vs, fs = parse_obj(dst)
    assert len(vs) == 4 and fs == [(0, 1, 2), (0, 2, 3)]


def test_s4_mixed_polygon_sizes_leave_the_fast_path(tmp_path, monkeypatch):
    """FYM-B0r S4: a binary PLY whose polygon sizes change every few records must not re-decode a chunk per cut
    (the old fast path read ~1 MB and seeked back for every count change: 27 s for 300k mixed faces). Counted,
    not timed: the number of numpy chunk decodes stays far below the face count; output = the generic path's."""
    if ply_to_obj.np is None:
        pytest.skip("numpy not installed")
    import random

    rng = random.Random(7)
    nv = 64
    verts = [(float(i), float(i % 7), float(i % 3)) for i in range(nv)]
    faces = [tuple(rng.randrange(nv) for _ in range(rng.choice((3, 4, 5)))) for _ in range(30000)]
    for end in ("<", ">"):
        src = tmp_path / f"mixed{end == '<'}.ply"
        write_binary_ply(src, end, faces=faces, verts=verts)
        calls = {"n": 0}
        real = ply_to_obj.np.frombuffer

        def counting(*a, **k):
            calls["n"] += 1
            return real(*a, **k)

        monkeypatch.setattr(ply_to_obj.np, "frombuffer", counting)
        fast = tmp_path / "fast.obj"
        rep = ply_to_obj.convert(src, fast, use_numpy=True)
        monkeypatch.setattr(ply_to_obj.np, "frombuffer", real)
        slow = tmp_path / "slow.obj"
        ply_to_obj.convert(src, slow, use_numpy=False)
        assert rep["faces"] == len(faces)
        assert fast.read_bytes() == slow.read_bytes()
        assert calls["n"] < len(faces) // 100, f"{calls['n']} chunk decodes for {len(faces)} faces"


def test_off_counts_on_the_magic_line(tmp_path):
    src = tmp_path / "m.off"
    src.write_text("OFF 3 1 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n")
    rep = ply_to_obj.convert(src, tmp_path / "m.obj")
    assert (rep["vertices"], rep["faces"]) == (3, 1)


def test_convert_refuses_to_overwrite_its_source(tmp_path):
    src = tmp_path / "m.off"
    src.write_text("OFF\n3 1 0\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n")
    with pytest.raises(ply_to_obj.PlyError):
        ply_to_obj.convert(src, src)
    assert src.read_text().startswith("OFF\n")
