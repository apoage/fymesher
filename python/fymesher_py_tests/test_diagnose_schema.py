"""FYM-DG1: `fymesher diagnose` output validates against docs/schemas/diagnose.schema.json (defect cube, clean cube, an
OBJ with UVs + an .mtl naming a PNG texture: the attribute section reports 1 UV set, the chart count and the texture
size read from the PNG header). The CLI is found like the MCP tools find it (FYMESHER_BIN first)."""

import json
import struct
import subprocess
import zlib
from pathlib import Path

import jsonschema
import pytest
from fymesher_mcp import tools

SCHEMA = Path(__file__).resolve().parents[2] / "docs" / "schemas" / "diagnose.schema.json"
CUBE_V = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
CUBE_F = [(1, 3, 2), (1, 4, 3), (5, 6, 7), (5, 7, 8), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 4, 8), (3, 8, 7),
          (4, 1, 5), (4, 5, 8)]


def _bin() -> str:
    try:
        return tools._bin()
    except FileNotFoundError as e:
        pytest.skip(f"fymesher CLI truly absent ({e}); searched: {tools._candidates()}")


def _png(path: Path, w: int, h: int) -> None:
    def chunk(t: bytes, d: bytes) -> bytes:
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + b"\x80\x80\x80" * w for _ in range(h))
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def _diagnose(path: Path, *extra: str) -> dict:
    r = subprocess.run([_bin(), "diagnose", str(path), *extra], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _validate(rep: dict) -> None:
    jsonschema.validate(rep, json.loads(SCHEMA.read_text()))


def test_defect_cube_validates(tmp_path, meshfile):
    lines = [f"v {x} {y} {z}" for x, y, z in CUBE_V] + ["v 0.5 -1 -1"]
    lines += [f"f {a} {b} {c}" for a, b, c in CUBE_F[:2] + CUBE_F[3:]]   # top triangle missing: a hole
    lines += ["f 1 2 9"]                                                  # a fin: one non-manifold edge
    p = tmp_path / "defect.obj"
    p.write_text("\n".join(lines) + "\n")
    rep = _diagnose(p, "--self-intersections", "--visibility", "--mark", str(tmp_path / "mark.glb"))
    _validate(rep)
    assert rep["nonmanifold"]["edges"] == 1
    assert rep["boundary"]["loops"] == 1 and rep["boundary"]["open_chains"] == 1
    assert rep["mark"]["written"] is True
    assert (tmp_path / "mark.glb").read_bytes()[:4] == b"glTF"
    # FYM-STR1: the marked copy carries every input face (11 cube triangles + the fin), with the hole and the fin
    mk = meshfile(tmp_path / "mark.glb")
    assert mk.tris == 12 and mk.nonmanifold_edges == 1 and mk.boundary_edges > 0, (mk.tris, mk.nonmanifold_edges)


def test_clean_cube_validates(tmp_path):
    p = tmp_path / "cube.obj"
    p.write_text("\n".join([f"v {x} {y} {z}" for x, y, z in CUBE_V] + [f"f {a} {b} {c}" for a, b, c in CUBE_F]) + "\n")
    rep = _diagnose(p)
    _validate(rep)
    assert rep["verdict"]["clean"] is True and rep["verdict"]["findings"] == []


def test_uv_and_texture_attributes(tmp_path):
    _png(tmp_path / "albedo.png", 64, 32)
    (tmp_path / "m.mtl").write_text("newmtl skin\nKd 1 1 1\nmap_Kd albedo.png\n")
    lines = ["mtllib m.mtl"] + [f"v {x} {y} {z}" for x, y, z in CUBE_V]
    lines += ["vt 0 0", "vt 1 0", "vt 1 1", "vt 0 1", "usemtl skin"]
    # every face maps its own square: 6 square charts of 2 triangles
    for i in range(0, 12, 2):
        (a, b, c), (d, e, f) = CUBE_F[i], CUBE_F[i + 1]
        lines += [f"f {a}/1 {b}/3 {c}/2", f"f {d}/1 {e}/4 {f}/3"]
    p = tmp_path / "uv.obj"
    p.write_text("\n".join(lines) + "\n")
    rep = _diagnose(p, "--uv-overlaps")
    _validate(rep)
    at = rep["attributes"]
    assert at["uv_sets"] == 1
    assert at["materials"][0]["name"] == "skin" and at["materials"][0]["faces"] == 12
    tex = [t for t in at["textures"] if t.get("file") == "albedo.png"]
    assert tex and (tex[0]["format"], tex[0]["width"], tex[0]["height"]) == ("png", 64, 32)
    assert at["uv0"]["charts"] >= 1


def _box_lines(lo, hi, off, flip=False):
    v = [tuple(lo[k] + (hi[k] - lo[k]) * c[k] for k in range(3)) for c in CUBE_V]
    f = [(a + off, c + off, b + off) if flip else (a + off, b + off, c + off) for a, b, c in CUBE_F]
    return [f"v {x} {y} {z}" for x, y, z in v], [f"f {a} {b} {c}" for a, b, c in f]


def test_dg2_layers_route_signals_and_plan_validate(tmp_path):
    """FYM-DG2: a block with an inward-facing cavity and a separate block with a part inside: the layer pass reports a
    cavity and an inner part; route_signals and verdict.plan are present and valid."""
    vs, fs = [], []
    for lo, hi, flip in [((0, 0, 0), (2, 2, 2), False), ((0.5, 0.5, 0.5), (1.5, 1.5, 1.5), True),
                         ((4, 0, 0), (6, 2, 2), False), ((4.5, 0.5, 0.5), (5.5, 1.5, 1.5), False)]:
        v, f = _box_lines(lo, hi, len(vs), flip)
        vs += v
        fs += f
    p = tmp_path / "layers.obj"
    p.write_text("\n".join(vs + fs) + "\n")
    rep = _diagnose(p)
    _validate(rep)
    assert rep["layers"]["computed"] is True
    assert rep["route_signals"]["cavities"] == 1 and rep["route_signals"]["inner_parts"] == 1
    assert isinstance(rep["verdict"]["plan"], list) and isinstance(rep["verdict"]["unaddressed"], list)
    assert all("role" in c and "flags" in c for c in rep["components"]["items"])
