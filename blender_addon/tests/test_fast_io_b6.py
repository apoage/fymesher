"""FYM-B6: the bridge's file layer (fast_io: numpy only, no Blender): exact round trips, equality with the old
readers / writers, the CLI reading what the bridge writes, and no per-element Python loop (line events of fast_io do
not grow with the mesh). The Blender side runs in blender_b6_suite.py (`-m blender`, test_blender_b6.py)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fymesher_blender import fast_io, mesh_bridge  # noqa: E402


def grid(k):
    xs = np.linspace(-1, 1, k + 1)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    pos = np.stack([X.ravel(), Y.ravel(), 0.1 * np.sin(3 * X.ravel()) * Y.ravel()], 1).astype(np.float32)
    i, j = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
    a = (i * (k + 1) + j).ravel()
    quads = np.stack([a, a + k + 1, a + k + 2, a + 1], 1).astype(np.int32)
    tris = np.stack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]], 1).reshape(-1, 3)
    return pos, quads, tris


def mixed(k=6):
    """Quads, triangles and pentagons in one mesh."""
    pos, quads, _ = grid(k)
    polys = [list(q) for q in quads[: len(quads) // 2]]
    for q in quads[len(quads) // 2: -2]:
        polys += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
    a, b = quads[-2], quads[-1]
    polys.append([a[0], a[1], b[1], b[2], a[3]])
    sizes = np.array([len(p) for p in polys], np.int32)
    return pos, np.concatenate(polys).astype(np.int32), sizes


def all_attrs(md, rng):
    nv, nl, nf = len(md.positions), len(md.corner_verts), len(md.poly_sizes)
    ne = 7
    md.edges = rng.integers(0, nv, (ne, 2)).astype(np.int32)
    md.corner_edges = rng.integers(0, ne, nl).astype(np.int32)
    vals = {
        "FLOAT": rng.random(nv, dtype=np.float32), "INT": rng.integers(-5, 5, nf).astype(np.int32),
        "FLOAT_VECTOR": rng.random((nv, 3), dtype=np.float32), "FLOAT_COLOR": rng.random((nl, 4), dtype=np.float32),
        "BYTE_COLOR": (np.round(rng.random((nl, 4)) * 255) / 255).astype(np.float32),
        "FLOAT2": rng.random((nl, 2), dtype=np.float32), "BOOLEAN": (rng.random(ne) < 0.5).astype(np.uint8),
        "INT8": rng.integers(-100, 100, nf).astype(np.int8), "INT16_2D": rng.integers(-3000, 3000, (nl, 2)).astype(np.int16),
        "INT32_2D": rng.integers(-9, 9, (ne, 2)).astype(np.int32), "QUATERNION": rng.random((nf, 4), dtype=np.float32),
        "FLOAT4X4": rng.random((nv, 16), dtype=np.float32)}
    dom = {"FLOAT": "POINT", "INT": "FACE", "FLOAT_VECTOR": "POINT", "FLOAT_COLOR": "CORNER", "BYTE_COLOR": "CORNER",
           "FLOAT2": "CORNER", "BOOLEAN": "EDGE", "INT8": "FACE", "INT16_2D": "CORNER", "INT32_2D": "EDGE",
           "QUATERNION": "FACE", "FLOAT4X4": "POINT"}
    for t, v in vals.items():
        md.attrs.append(fast_io.Attr(f"a_{t.lower()}", dom[t], t, v))
    md.materials = ["red", "", "blue.001"]
    md.meta = {"uv_active": "a_float2", "color_active": None}
    return md


def test_ply_container_is_lossless(tmp_path):
    pos, cv, sizes = mixed()
    md = all_attrs(fast_io.MeshData(pos, cv, sizes), np.random.default_rng(3))
    fast_io.write_ply(tmp_path / "c.ply", md)
    r = fast_io.read_ply(tmp_path / "c.ply")
    for f in ("positions", "corner_verts", "poly_sizes", "edges", "corner_edges"):
        assert np.array_equal(getattr(r, f).view(np.uint8), np.ascontiguousarray(getattr(md, f)).view(np.uint8)), f
    assert [(a.name, a.domain, a.data_type) for a in r.attrs] == [(a.name, a.domain, a.data_type) for a in md.attrs]
    for a, b in zip(md.attrs, r.attrs):
        assert np.array_equal(np.ascontiguousarray(a.values).view(np.uint8), np.ascontiguousarray(b.values).view(np.uint8)), a.name
    assert r.materials == md.materials and r.meta == md.meta


def test_ply_refuses_bad_indices(tmp_path):
    pos, _q, tris = grid(2)
    md = fast_io.tri_mesh_data(pos, tris)
    md.corner_verts[4] = len(pos)
    with pytest.raises(ValueError, match="out of range"):
        fast_io.write_ply(tmp_path / "x.ply", md)


OBJ_CASES = {
    "tri": None,
    "odd": "# c\nmtllib x.mtl\no a\nv 0 0 0\nv 1 0 0 0.5 0.5 0.5\nvt 0 0\nvn 0 0 1\nv 0 1 0\nusemtl m\n"
           "f 1/1/1 2/1/1 3/1/1\nv 1 1 0\ng b\nf -1 -2 -3\ns off\nf 1 2 4 3\nl 1 2\n",
    "crlf": "v 0 0 0\r\nv 1 0 0\r\nv 0 1 0\r\nv 1 1 1e-3\r\nf 1 2 3\r\nf 2 4 3\r\n",
    "no_trailing_newline": "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3",
    "tabs": "v\t0 0 0\nv 1\t0 0\nv 0 1 0\nf\t1 2 3\n",
}


@pytest.mark.parametrize("case", sorted(OBJ_CASES))
def test_obj_fast_reader_equals_old_reader(tmp_path, case):
    p = tmp_path / f"{case}.obj"
    if OBJ_CASES[case] is None:
        pos, cv, sizes = mixed()
        mesh_bridge.write_obj(p, pos.astype(np.float64).tolist(),
                              [list(x) for x in np.split(cv, np.cumsum(sizes)[:-1])])
    else:
        p.write_bytes(OBJ_CASES[case].encode())
    vs, fs = mesh_bridge.read_poly_obj(p)
    md = fast_io.read_obj_fast(p)
    assert np.array_equal(md.positions, np.array(vs, np.float32).reshape(-1, 3))
    fs3 = [f for f in fs if len(f) >= 3]
    assert md.poly_sizes.tolist() == [len(f) for f in fs3]
    assert md.corner_verts.tolist() == [i for f in fs3 for i in f]


def test_obj_fast_writer_text_equals_old_writer(tmp_path):
    pos, cv, sizes = mixed()
    polys = [list(map(int, x)) for x in np.split(cv, np.cumsum(sizes)[:-1])]
    mesh_bridge.write_obj(tmp_path / "a.obj", pos.astype(np.float64).tolist(), polys)
    fast_io.write_obj_fast(tmp_path / "b.obj", pos, cv, sizes)
    assert (tmp_path / "a.obj").read_bytes() == (tmp_path / "b.obj").read_bytes()
    _p, _q, tris = grid(5)
    mesh_bridge.write_obj(tmp_path / "c.obj", _p.astype(np.float64).tolist(), tris.tolist())
    fast_io.write_obj_fast(tmp_path / "d.obj", _p, tris.reshape(-1), np.full(len(tris), 3))
    assert (tmp_path / "c.obj").read_bytes() == (tmp_path / "d.obj").read_bytes()


def glb_case(rng, n_mats=3):
    pos, _q, tris = grid(8)
    T = len(tris)
    g = fast_io.GlbMesh(pos, tris, rng.integers(0, n_mats, T).astype(np.int32),
                        [{"name": f"m{i}", "base_color": [i / 3, 0.5, 0.2, 1.0]} for i in range(n_mats)],
                        [rng.random((3 * T, 2), dtype=np.float32), rng.random((3 * T, 2), dtype=np.float32)],
                        rng.random((3 * T, 4), dtype=np.float32), None, None)
    n = rng.random((3 * T, 3), dtype=np.float32) - 0.5
    g.normals = (n / np.linalg.norm(n, axis=1, keepdims=True)).astype(np.float32)
    return g


def test_glb_round_trip_exact(tmp_path):
    g = glb_case(np.random.default_rng(5))
    fast_io.write_glb(tmp_path / "g.glb", g)
    r = fast_io.read_glb_full(tmp_path / "g.glb", weld=False)
    order = np.argsort(g.tri_material, kind="stable")
    c = (order[:, None] * 3 + np.arange(3)).reshape(-1)
    assert np.array_equal(r.positions[r.tris], g.positions[g.tris][order])  # bit-equal (axis swap is exact)
    assert np.array_equal(r.tri_material, g.tri_material[order])
    assert np.array_equal(r.color, g.color[c]) and np.array_equal(r.normals, g.normals[c])
    for a, b in zip(g.uvs, r.uvs):
        assert np.abs(a[c] - b).max() <= 6e-8  # V is stored flipped: 1 - (1 - v)
    assert [m["name"] for m in r.materials] == ["m0", "m1", "m2"]
    w = fast_io.read_glb_full(tmp_path / "g.glb")  # welded by position
    assert len(w.positions) == len(np.unique(g.positions, axis=0))
    assert np.array_equal(w.positions[w.tris], r.positions[r.tris])


def test_glb_raw_read_equals_old_reader(tmp_path):
    g = glb_case(np.random.default_rng(6), n_mats=1)
    fast_io.write_glb(tmp_path / "g.glb", g)
    vs, fs = mesh_bridge.read_glb(tmp_path / "g.glb")
    r = fast_io.read_glb_full(tmp_path / "g.glb", weld=False, zup=False)
    assert np.array_equal(r.positions, np.array(vs, np.float32)) and np.array_equal(r.tris, np.array(fs))


def test_glb_node_matrix_world(tmp_path):
    g = glb_case(np.random.default_rng(7), n_mats=1)
    m = np.eye(4)
    m[:3, :3] = [[0, -2, 0], [2, 0, 0], [0, 0, 2]]
    m[:3, 3] = [1, 2, 3]
    g.matrix = m
    fast_io.write_glb(tmp_path / "g.glb", g)
    r = fast_io.read_glb_full(tmp_path / "g.glb", weld=False)
    world = g.positions.astype(np.float64) @ m[:3, :3].T + m[:3, 3]
    order = np.argsort(g.tri_material, kind="stable")
    assert np.abs(r.positions[r.tris].astype(np.float64) - world[g.tris][order]).max() < 1e-5


def _cli():
    p = os.environ.get("FYMESHER_BIN")
    return p if p and Path(p).is_file() else None


@pytest.mark.skipif(_cli() is None, reason="needs FYMESHER_BIN")
def test_cli_reads_the_bridge_files_like_the_obj(tmp_path):
    """The geometry input (PLY) gives the CLI the same mesh as the OBJ text did; the container and the GLB load."""
    pos, cv, sizes = mixed()
    _p, _q, tris = grid(12)
    fast_io.write_obj_fast(tmp_path / "in.obj", _p, tris.reshape(-1), np.full(len(tris), 3))
    fast_io.write_ply(tmp_path / "in.ply", fast_io.tri_mesh_data(_p, tris), container=False)
    md = all_attrs(fast_io.MeshData(pos, cv, sizes), np.random.default_rng(1))
    fast_io.write_ply(tmp_path / "c.ply", md)
    fast_io.write_glb(tmp_path / "g.glb", glb_case(np.random.default_rng(2)))
    info = {}
    for f in ("in.obj", "in.ply", "c.ply", "g.glb"):
        r = subprocess.run([_cli(), "info", str(tmp_path / f)], capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, (f, r.stderr)
        info[f] = json.loads(r.stdout)
    for k in ("area", "bbox_diag", "topology", "watertight", "quality"):
        assert info["in.obj"][k] == info["in.ply"][k], k
    assert info["c.ply"]["topology"]["faces"] == int((sizes - 2).sum())
    assert info["g.glb"]["topology"]["faces"] == 128


def _line_events(fn):
    n = [0]
    f0 = fast_io.__file__

    def tr(frame, event, arg):
        if frame.f_code.co_filename == f0:
            if event == "line":
                n[0] += 1
            return tr
        return None

    sys.settrace(tr)
    try:
        fn()
    finally:
        sys.settrace(None)
    return n[0]


def test_no_per_element_python_loop(tmp_path):
    """Line events inside fast_io for a 2 k-face and a 200 k-face mesh are the same up to a constant: a loop over
    vertices / faces / corners would add one event per element."""
    counts = []
    for k in (32, 316):
        pos, quads, tris = grid(k)
        sizes = np.full(len(quads), 4, np.int32)

        def trip():
            md = fast_io.MeshData(pos, quads.reshape(-1), sizes)
            fast_io.write_ply(tmp_path / "c.ply", md)
            fast_io.read_ply(tmp_path / "c.ply")
            fast_io.write_ply(tmp_path / "t.ply", fast_io.tri_mesh_data(pos, tris), container=False)
            fast_io.write_obj_fast(tmp_path / "q.obj", pos, quads.reshape(-1), sizes)
            fast_io.read_obj_fast(tmp_path / "q.obj")
            g = fast_io.GlbMesh(pos, tris, np.zeros(len(tris), np.int32), [],
                                [np.zeros((3 * len(tris), 2), np.float32)], None, None)
            fast_io.write_glb(tmp_path / "g.glb", g)
            fast_io.read_glb_full(tmp_path / "g.glb")
        counts.append(_line_events(trip))
    assert counts[1] <= counts[0] + 20, counts


def _tiny_glb(path, n_idx):
    import struct
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32).tobytes()
    idx = np.array([0, 1, 2, 0][:n_idx] if n_idx <= 4 else [0, 1, 2] * 2, np.uint16).tobytes()
    idx += b"\0" * (-len(idx) % 4)
    binc = pos + idx
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
           "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
           "buffers": [{"byteLength": len(binc)}],
           "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(pos)},
                           {"buffer": 0, "byteOffset": len(pos), "byteLength": n_idx * 2}],
           "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                          "min": [0, 0, 0], "max": [1, 1, 0]},
                         {"bufferView": 1, "componentType": 5123, "count": n_idx, "type": "SCALAR"}]}
    j = json.dumps(doc).encode()
    j += b" " * (-len(j) % 4)
    body = struct.pack("<II", len(j), 0x4E4F534A) + j + struct.pack("<II", len(binc), 0x004E4942) + binc
    Path(path).write_bytes(struct.pack("<III", 0x46546C67, 2, 12 + len(body)) + body)


def test_glb_triangle_index_count_not_multiple_of_3_is_refused(tmp_path):
    # FYM-F2 (GLM-LD4-3): used to drop the trailing index silently
    _tiny_glb(tmp_path / "ok.glb", 3)
    assert len(fast_io.read_glb_full(tmp_path / "ok.glb", weld=False).tris) == 1
    _tiny_glb(tmp_path / "bad.glb", 4)
    with pytest.raises(Exception, match="multiple of 3"):
        fast_io.read_glb_full(tmp_path / "bad.glb", weld=False)


def test_index_beyond_int32_is_refused_not_wrapped():
    """FYM-F3 (LD4-2): mesh_from_glb's int64 -> int32 step refuses an index >= 2^31 (a silent wrap gave negative indices)."""
    assert fast_io.indices_to_int32(np.array([[0, 1, 2]], np.int64)).dtype == np.int32
    assert fast_io.indices_to_int32(np.zeros((0, 3), np.int64)).size == 0
    with pytest.raises(ValueError, match="2\\^31"):
        fast_io.indices_to_int32(np.array([[0, 1, 2**31]], np.int64))
