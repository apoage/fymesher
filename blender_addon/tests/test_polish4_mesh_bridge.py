"""FYM-POLISH4: mesh_bridge readers must reject out-of-range face indices instead of passing them on to bpy."""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fymesher_blender import mesh_bridge  # noqa: E402


def _glb(path: Path, pos: np.ndarray, idx: np.ndarray) -> None:
    pb = pos.astype("<f4").tobytes()
    ib = idx.astype("<u4").tobytes()
    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(pb) + len(ib)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pb)},
            {"buffer": 0, "byteOffset": len(pb), "byteLength": len(ib)},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(pos), "type": "VEC3"},
            {"bufferView": 1, "componentType": 5125, "count": len(idx), "type": "SCALAR"},
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
    }
    js = json.dumps(gltf).encode()
    js += b" " * (-len(js) % 4)
    bn = pb + ib
    bn += b"\x00" * (-len(bn) % 4)
    total = 12 + 8 + len(js) + 8 + len(bn)
    path.write_bytes(
        b"glTF" + struct.pack("<II", 2, total)
        + struct.pack("<I4s", len(js), b"JSON") + js
        + struct.pack("<I4s", len(bn), b"BIN\x00") + bn
    )


POS = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)


def test_glb_valid_roundtrip(tmp_path):
    _glb(tmp_path / "ok.glb", POS, np.array([0, 1, 2]))
    v, f = mesh_bridge.read_glb(tmp_path / "ok.glb")
    assert len(v) == 3 and f == [[0, 1, 2]]


def test_glb_out_of_range_index_rejected(tmp_path):
    _glb(tmp_path / "bad.glb", POS, np.array([0, 1, 7]))
    with pytest.raises(ValueError, match="out of range"):
        mesh_bridge.read_glb(tmp_path / "bad.glb")


def _obj(path: Path, text: str) -> Path:
    path.write_text(text)
    return path


HEAD = "v 0 0 0\nv 1 0 0\nv 0 1 0\n"


def test_obj_valid_negative_and_forward(tmp_path):
    v, f = mesh_bridge.read_poly_obj(_obj(tmp_path / "a.obj", HEAD + "f -3 -2 -1\n"))
    assert f == [[0, 1, 2]]
    v, f = mesh_bridge.read_poly_obj(_obj(tmp_path / "b.obj", "f 1 2 3\n" + HEAD))
    assert f == [[0, 1, 2]]


@pytest.mark.parametrize("face", ["f 1 2 4\n", "f 0 1 2\n", "f -4 1 2\n"])
def test_obj_bad_index_rejected(tmp_path, face):
    with pytest.raises(ValueError, match="index"):
        mesh_bridge.read_poly_obj(_obj(tmp_path / "c.obj", HEAD + face))
