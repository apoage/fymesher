"""FYM-POLISH3: fast_io reader defects: OBJ int32 wrap, GLB shared UV minimum, GLB scene-graph cycles / bad references."""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fymesher_blender import fast_io  # noqa: E402


def _obj(tmp_path, face):
    p = tmp_path / "m.obj"
    p.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf " + face + "\n")
    return p


def test_obj_index_wrapping_to_valid_is_refused(tmp_path):
    # 4294967297 - 1 = 2^32: the old int32 cast wrapped it to 0, a valid-looking vertex
    with pytest.raises(ValueError, match="out of range"):
        fast_io.read_obj_fast(_obj(tmp_path, "4294967297 2 3"))
    with pytest.raises(ValueError, match="out of range"):
        fast_io.read_obj_fast(_obj(tmp_path, "-4294967293 2 3"))  # relative index wrapping the other way


def test_obj_ordinary_and_negative_indices_unchanged(tmp_path):
    for face in ("1 2 3", "-3 -2 -1", "1/1/1 2/2/2 3/3/3"):
        md = fast_io.read_obj_fast(_obj(tmp_path, face))
        assert md.corner_verts.tolist() == [0, 1, 2], face
        assert md.corner_verts.dtype == np.int32


def _glb(path, meshes, nodes, scenes=None):
    """meshes: list of uv-set counts (one triangle primitive each); nodes: node dicts."""
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32).tobytes()
    uv = np.zeros((3, 2), np.float32).tobytes()
    idx = np.array([0, 1, 2], np.uint16).tobytes() + b"\0\0"
    binc = pos + uv + idx
    prims = []
    for n_uv in meshes:
        attrs = {"POSITION": 0}
        attrs.update({f"TEXCOORD_{k}": 1 for k in range(n_uv)})
        prims.append({"primitives": [{"attributes": attrs, "indices": 2}]})
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": scenes or [{"nodes": [0]}], "nodes": nodes,
           "meshes": prims, "buffers": [{"byteLength": len(binc)}],
           "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(pos)},
                           {"buffer": 0, "byteOffset": len(pos), "byteLength": len(uv)},
                           {"buffer": 0, "byteOffset": len(pos) + len(uv), "byteLength": 6}],
           "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                          "min": [0, 0, 0], "max": [1, 1, 0]},
                         {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2"},
                         {"bufferView": 2, "componentType": 5123, "count": 3, "type": "SCALAR"}]}
    j = json.dumps(doc).encode()
    j += b" " * (-len(j) % 4)
    binc += b"\0" * (-len(binc) % 4)
    body = struct.pack("<II", len(j), 0x4E4F534A) + j + struct.pack("<II", len(binc), 0x004E4942) + binc
    Path(path).write_bytes(struct.pack("<III", 0x46546C67, 2, 12 + len(body)) + body)
    return path


def test_glb_uv_count_is_the_shared_minimum_over_instances(tmp_path):
    # node instance order A(2 UV sets), B(1), A: the old identity test reset the minimum to 2 on the 2nd A
    nodes = [{"mesh": 0}, {"mesh": 1}, {"mesh": 0}]
    p = _glb(tmp_path / "u.glb", [2, 1], nodes, [{"nodes": [0, 1, 2]}])
    g = fast_io.read_glb_full(p, weld=False)
    assert len(g.uvs) == 1
    assert len(g.tris) == 3


def test_glb_shared_node_instances_are_legal(tmp_path):
    # node 2 is reached from two parents (a DAG, not a cycle): both instances must be read
    nodes = [{"children": [1, 2]}, {"children": [2]}, {"mesh": 0}]
    p = _glb(tmp_path / "s.glb", [0], nodes)
    assert len(fast_io.read_glb_full(p, weld=False).tris) == 2


@pytest.mark.parametrize("nodes", [
    [{"children": [0]}],                        # self loop
    [{"children": [1]}, {"children": [0]}],     # two-node cycle
    [{"children": [1]}, {"children": [2]}, {"children": [1], "mesh": 0}],  # cycle not through the root
])
def test_glb_node_cycle_is_refused(tmp_path, nodes):
    p = _glb(tmp_path / "c.glb", [0], nodes)
    with pytest.raises(ValueError, match="cycle"):
        fast_io.read_glb_full(p, weld=False)


def test_glb_bad_references_are_refused(tmp_path):
    with pytest.raises(ValueError, match="scene references node"):
        fast_io.read_glb_full(_glb(tmp_path / "a.glb", [0], [{"mesh": 0}], [{"nodes": [5]}]), weld=False)
    with pytest.raises(ValueError, match="child references node"):
        fast_io.read_glb_full(_glb(tmp_path / "b.glb", [0], [{"children": [9]}]), weld=False)
    with pytest.raises(ValueError, match="mesh 3"):
        fast_io.read_glb_full(_glb(tmp_path / "c.glb", [0], [{"mesh": 3}]), weld=False)
