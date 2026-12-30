"""FYM-FIX281 (E1): scripts/router/route.py must warn on stderr (same wording as the CLI) when the written routed mesh
drops attributes that were present in the input, and stay silent when nothing was dropped or no mesh was written."""
from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import route  # noqa: E402
from test_r5_consolidate import _tree  # noqa: E402
from test_route import Fake, _cli, metrics, needs_cli  # noqa: E402

EXPECTED_WARN = (
    "warning: the output keeps positions and faces only; "
    "dropped from the input: UVs, normals, materials, textures"
)
# Valid 1x1 RGB PNG.
_PNG_1X1 = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02"
    b"\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01"
    b"\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _pack_glb(doc: dict, binary: bytes) -> bytes:
    js = json.dumps(doc).encode("utf-8")
    js += b" " * ((-len(js)) % 4)
    b = binary + b"\x00" * ((-len(binary)) % 4)
    body = struct.pack("<I4s", len(js), b"JSON") + js + struct.pack("<I4s", len(b), b"BIN\x00") + b
    return struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body


def _read_glb_json(path: Path) -> dict:
    raw = path.read_bytes()
    jlen = struct.unpack_from("<I", raw, 12)[0]
    return json.loads(raw[20 : 20 + jlen].decode("utf-8"))


def _make_ico_glb(path: Path, *, textured: bool, normals_only: bool = False) -> Path:
    pos: list[tuple[float, float, float]] = []
    idx: list[int] = []
    for line in (REPO / "examples" / "quickstart" / "icosphere.obj").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "v":
            pos.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif parts[0] == "f":
            idx.extend(int(t.split("/")[0]) - 1 for t in parts[1:])
    mn = [min(p[k] for p in pos) for k in range(3)]
    mx = [max(p[k] for p in pos) for k in range(3)]
    buf = bytearray()
    for p in pos:
        buf += struct.pack("<3f", *p)
    pos_len = len(buf)
    idx_off = len(buf)
    buf += struct.pack(f"<{len(idx)}I", *idx)
    idx_len = len(buf) - idx_off
    bvs = [
        {"buffer": 0, "byteOffset": 0, "byteLength": pos_len},
        {"buffer": 0, "byteOffset": idx_off, "byteLength": idx_len},
    ]
    accs = [
        {"bufferView": 0, "componentType": 5126, "count": len(pos), "type": "VEC3", "min": mn, "max": mx},
        {"bufferView": 1, "componentType": 5125, "count": len(idx), "type": "SCALAR"},
    ]
    attrs: dict[str, int] = {"POSITION": 0}
    prim: dict = {"attributes": attrs, "indices": 1}
    doc: dict = {
        "asset": {"version": "2.0"},
        "bufferViews": bvs,
        "accessors": accs,
        "meshes": [{"primitives": [prim]}],
        "nodes": [{"mesh": 0}],
        "scenes": [{"nodes": [0]}],
        "scene": 0,
    }
    if textured or normals_only:
        nrm_off = len(buf)
        for x, y, z in pos:
            ln = max(math.sqrt(x * x + y * y + z * z), 1e-6)
            buf += struct.pack("<3f", x / ln, y / ln, z / ln)
        bvs.append({"buffer": 0, "byteOffset": nrm_off, "byteLength": len(buf) - nrm_off})
        accs.append({"bufferView": len(bvs) - 1, "componentType": 5126, "count": len(pos), "type": "VEC3"})
        attrs["NORMAL"] = len(accs) - 1
    if textured:
        uv_off = len(buf)
        for x, y, _ in pos:
            buf += struct.pack("<2f", max(0.0, min(1.0, 0.5 + 0.25 * x)), max(0.0, min(1.0, 0.5 + 0.25 * y)))
        bvs.append({"buffer": 0, "byteOffset": uv_off, "byteLength": len(buf) - uv_off})
        accs.append({"bufferView": len(bvs) - 1, "componentType": 5126, "count": len(pos), "type": "VEC2"})
        attrs["TEXCOORD_0"] = len(accs) - 1
        img_off = len(buf)
        buf += _PNG_1X1
        bvs.append({"buffer": 0, "byteOffset": img_off, "byteLength": len(_PNG_1X1)})
        doc["images"] = [{"bufferView": len(bvs) - 1, "mimeType": "image/png"}]
        doc["samplers"] = [{}]
        doc["textures"] = [{"sampler": 0, "source": 0}]
        doc["materials"] = [{"name": "mat", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}]
        prim["material"] = 0
    doc["buffers"] = [{"byteLength": len(buf) + ((-len(buf)) % 4)}]
    path.write_bytes(_pack_glb(doc, bytes(buf)))
    return path


def test_warn_dropped_attributes_cases(tmp_path, capsys):
    tex = _make_ico_glb(tmp_path / "tex.glb", textured=True)
    bare = _make_ico_glb(tmp_path / "bare.glb", textured=False)
    nrm = _make_ico_glb(tmp_path / "nrm.glb", textured=False, normals_only=True)

    route._warn_dropped_attributes(tex, bare)
    assert capsys.readouterr().err.splitlines() == [EXPECTED_WARN]

    route._warn_dropped_attributes(tex, tex)
    assert capsys.readouterr().err == ""

    route._warn_dropped_attributes(tex, nrm)
    assert capsys.readouterr().err.splitlines() == [
        "warning: dropped from the input: UVs, materials, textures"
    ]

    route._warn_dropped_attributes(bare, bare)
    assert capsys.readouterr().err == ""

    obj_full = tmp_path / "full.obj"
    obj_full.write_text("mtllib m.mtl\nv 0 0 0 1 0 0\nv 1 0 0 1 0 0\nv 0 1 0 1 0 0\nvt 0 0\nvn 0 0 1\nusemtl m\nf 1/1/1 2/1/1 3/1/1\n", encoding="utf-8")
    obj_bare = tmp_path / "bare.obj"
    obj_bare.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
    route._warn_dropped_attributes(obj_full, obj_bare)
    assert capsys.readouterr().err.splitlines() == [
        "warning: the output keeps positions and faces only; dropped from the input: UVs, normals, vertex colours, materials"
    ]

    dummy = tmp_path / "dummy.glb"
    dummy.write_text("x", encoding="utf-8")
    route._warn_dropped_attributes(tex, dummy)
    assert capsys.readouterr().err == ""


def test_route_warns_for_best_failing_and_stays_silent_without_output_mesh(tmp_path, capsys):
    tex = _make_ico_glb(tmp_path / "in.glb", textured=True)
    bare = _make_ico_glb(tmp_path / "cand.glb", textured=False)

    bad = metrics(0.01, boundary_edges=9999)

    class FailingMeshBackend(Fake):
        def run(self, arm, mesh, budget, name):
            self.ran.append(arm)
            return {"arm": arm, "rc": 0, "status": "ok", "candidate": str(bare), "wall_s": 0.1, "command": [arm]}

        def score(self, ref, cand, name):
            return dict(bad), 0.01, ["score", str(cand)]

    be_fail = FailingMeshBackend(tmp_path / "bf", {})
    doc = route.route(tex, 1000, tmp_path / "out_bf", backend=be_fail, tree=_tree(), k=3, widen_m=0)
    assert doc["status"] == "no_candidate_passed" and doc["best_failing"]
    lines = [ln for ln in capsys.readouterr().err.splitlines() if "dropped from the input" in ln]
    assert lines == [EXPECTED_WARN]

    class NoMeshBackend(Fake):
        def run(self, arm, mesh, budget, name):
            return {"arm": arm, "rc": 2, "status": "arm_error", "candidate": None, "wall_s": 0.1, "command": [arm]}

    be_none = NoMeshBackend(tmp_path / "nm", {})
    doc2 = route.route(tex, 1000, tmp_path / "out_none", backend=be_none, tree=_tree(), k=3, widen_m=0)
    assert doc2["status"] == "no_candidate_passed" and "best_failing" not in doc2
    assert "dropped from the input" not in capsys.readouterr().err


@needs_cli
def test_route_cli_warns_on_textured_glb_and_stays_silent_on_bare_glb(tmp_path):
    tex = _make_ico_glb(tmp_path / "tex.glb", textured=True)
    bare = _make_ico_glb(tmp_path / "bare.glb", textured=False)

    r_tex = _cli(["--in", str(tex), "--budget", "300", "--out", str(tmp_path / "o_tex"), "--no-arbiter"])
    assert r_tex.returncode == 0, r_tex.stderr
    doc = json.loads((tmp_path / "o_tex" / "route.json").read_text(encoding="utf-8"))
    out_j = _read_glb_json(Path(doc["winner"]["mesh"]))
    assert not out_j.get("materials") and not out_j.get("images")
    lines = [ln for ln in r_tex.stderr.splitlines() if "dropped from the input" in ln]
    assert lines == [EXPECTED_WARN], r_tex.stderr

    r_bare = _cli(["--in", str(bare), "--budget", "300", "--out", str(tmp_path / "o_bare"), "--no-arbiter"])
    assert r_bare.returncode == 0, r_bare.stderr
    assert "dropped from the input" not in r_bare.stderr
