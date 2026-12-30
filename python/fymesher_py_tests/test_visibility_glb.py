"""FYM-V1: `fymesher visibility --glb/--scores/-o` outputs are readable from plain Python (no Blender, no glTF library).

The CLI binary is found like the MCP tools find it (FYMESHER_BIN first). The GLB must carry the per-vertex score as the
custom float attribute `_VISIBILITY` and as COLOR_0 (red = hidden, green = seen); `--scores` holds one score per face
in the order of the faces of the `-o` mesh.
"""

import json
import struct
import subprocess

import numpy as np
import pytest
from fymesher_mcp import tools

CUBE_V = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
CUBE_F = [(1, 3, 2), (1, 4, 3), (5, 6, 7), (5, 7, 8), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 4, 8), (3, 8, 7),
          (4, 1, 5), (4, 5, 8)]


def _bin() -> str:
    try:
        return tools._bin()
    except FileNotFoundError as e:
        pytest.skip(f"fymesher CLI truly absent ({e}); searched: {tools._candidates()}")


def _cube_in_cube(path):
    lines = [f"v {x} {y} {z}" for x, y, z in CUBE_V]
    lines += [f"v {0.25 + 0.5 * x} {0.25 + 0.5 * y} {0.25 + 0.5 * z}" for x, y, z in CUBE_V]
    lines += [f"f {a} {b} {c}" for a, b, c in CUBE_F]
    lines += [f"f {a + 8} {b + 8} {c + 8}" for a, b, c in CUBE_F]
    path.write_text("\n".join(lines) + "\n")


def _glb_attribute(path, name):
    """(array, gltf json) of one float attribute of the first primitive."""
    b = path.read_bytes()
    assert b[:4] == b"glTF" and struct.unpack("<I", b[4:8])[0] == 2
    jl = struct.unpack("<I", b[12:16])[0]
    assert b[16:20] == b"JSON"
    js = json.loads(b[20:20 + jl])
    bl = struct.unpack("<I", b[20 + jl:24 + jl])[0]
    assert b[24 + jl:28 + jl] == b"BIN\x00"
    binc = b[28 + jl:28 + jl + bl]
    acc = js["accessors"][js["meshes"][0]["primitives"][0]["attributes"][name]]
    view = js["bufferViews"][acc["bufferView"]]
    assert acc["componentType"] == 5126  # float32
    width = {"SCALAR": 1, "VEC3": 3}[acc["type"]]
    a = np.frombuffer(binc, dtype="<f4", count=acc["count"] * width, offset=view["byteOffset"] + acc.get("byteOffset", 0))
    return a.reshape(acc["count"], width), js


def test_visibility_glb_scores_and_mesh_are_readable(tmp_path):
    exe = _bin()
    src, glb, scores, mesh = tmp_path / "cic.obj", tmp_path / "vis.glb", tmp_path / "s.json", tmp_path / "m.obj"
    _cube_in_cube(src)
    r = subprocess.run([exe, "visibility", str(src), "--glb", str(glb), "--scores", str(scores), "-o", str(mesh)],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["hidden_share"]["hidden"][0]["faces"] == 12
    assert out["hidden_share"]["hidden"][0]["area_share"] == pytest.approx(0.2, abs=1e-15)

    vis, js = _glb_attribute(glb, "_VISIBILITY")
    col, _ = _glb_attribute(glb, "COLOR_0")
    assert vis.shape == (16, 1) and col.shape == (16, 3)
    assert np.array_equal(vis[:8, 0], np.ones(8, np.float32)) and np.array_equal(vis[8:, 0], np.zeros(8, np.float32))
    assert np.array_equal(col, np.stack([1 - vis[:, 0], vis[:, 0], np.zeros(16, np.float32)], axis=1))
    assert js["accessors"][js["meshes"][0]["primitives"][0]["attributes"]["_VISIBILITY"]]["max"] == [1.0]

    sc = json.loads(scores.read_text())
    assert sc["faces"] == 24 and sc["face_order"] == "input" and len(sc["score"]) == 24
    assert sc["score"] == [1.0] * 12 + [0.0] * 12
    faces = [ln for ln in mesh.read_text().splitlines() if ln.startswith("f ")]
    assert len(faces) == sc["faces"]
    # the -o mesh keeps the input's face order: its last 12 faces are the inner cube (vertex ids > 8)
    assert all(min(int(x) for x in ln.split()[1:]) > 8 for ln in faces[12:])
