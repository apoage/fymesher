"""FYM-B4 tests: metallic / roughness / emission / alpha bake, glTF slots, unbaked-feature detection.

    python3 -m pytest -q scripts/bake/test_bake_pbr.py                 # pure python part (probe, refusals, helpers)
    python3 -m pytest -q -m blender -rs scripts/bake/test_bake_pbr.py  # real bakes (opt-in; bake.py takes the lease)

The baked GLB is read back WITHOUT Blender (model_probe.glb_material_slots + the PNG decoder below).
"""
from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bake  # noqa: E402
import model_probe  # noqa: E402
sys.path.insert(0, str(HERE.parent / "lease_held"))
import leased  # noqa: E402  (scripts/lease_held)

BAKE_PY = HERE / "bake.py"


# ------------------------------------------------------------------ PNG helpers (stdlib only)
def _chunk(t: bytes, d: bytes) -> bytes:
    c = struct.pack(">I", len(d)) + t + d
    return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)


def png(w: int, h: int, fn, channels: int = 3) -> bytes:
    """PNG whose pixel (x, y) (y = 0 is the TOP row) is fn(x, y) -> tuple of `channels` ints."""
    rows = []
    for y in range(h):
        rows.append(b"\x00" + b"".join(bytes(fn(x, y)) for x in range(w)))
    ct = 2 if channels == 3 else 6
    return (b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, ct, 0, 0, 0))
            + _chunk(b"IDAT", zlib.compress(b"".join(rows))) + _chunk(b"IEND", b""))


def read_png(data: bytes) -> tuple[int, int, int, list[bytearray]]:
    """(w, h, channels, rows top-first) of an 8-bit RGB / RGBA PNG."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos, idat = 8, bytearray()
    w = h = ct = 0
    while pos + 8 <= len(data):
        ln, kind = struct.unpack_from(">I4s", data, pos)
        body = data[pos + 8: pos + 8 + ln]
        pos += 12 + ln
        if kind == b"IHDR":
            w, h, bd, ct, _c, _f, inter = struct.unpack(">IIBBBBB", body)
            assert bd == 8 and ct in (2, 6) and inter == 0
        elif kind == b"IDAT":
            idat.extend(body)
        elif kind == b"IEND":
            break
    bpp = 3 if ct == 2 else 4
    stride = w * bpp
    raw = zlib.decompress(bytes(idat))
    rows, prev, i = [], bytearray(stride), 0
    for _ in range(h):
        ft = raw[i]
        i += 1
        cur = bytearray(raw[i:i + stride])
        i += stride
        for k in range(stride):
            a = cur[k - bpp] if k >= bpp else 0
            b = prev[k]
            c = prev[k - bpp] if k >= bpp else 0
            if ft == 1:
                cur[k] = (cur[k] + a) & 0xFF
            elif ft == 2:
                cur[k] = (cur[k] + b) & 0xFF
            elif ft == 3:
                cur[k] = (cur[k] + ((a + b) >> 1)) & 0xFF
            elif ft == 4:
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                cur[k] = (cur[k] + (a if (pa <= pb and pa <= pc) else (b if pb <= pc else c))) & 0xFF
        rows.append(cur)
        prev = cur
    return w, h, bpp, rows


def texel(data: bytes, u: float, v: float) -> tuple[int, ...]:
    """Texel at glTF UV (u, v): v = 0 is the TOP row of the PNG (glTF convention; Blender flips v on import and the
    baked image's bottom row is Blender v = 0, so the two cancel)."""
    w, h, c, rows = read_png(data)
    x = min(w - 1, int(u * w))
    y = min(h - 1, int(v * h))
    return tuple(rows[y][c * x: c * x + c])


# ------------------------------------------------------------------ GLB builder
def make_glb(path: Path, parts, materials, images, extensions_used=None) -> Path:
    """parts: [(verts, uvs, idx, material index, extra attributes {name: (type, values)})].
    materials: glTF material dicts; images: PNG bytes, texture i = image i."""
    blob = bytearray()
    views, acc, prims = [], [], []

    def add(data: bytes, **accessor):
        while len(blob) % 4:
            blob.append(0)
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)})
        blob.extend(data)
        if accessor:
            acc.append(dict(bufferView=len(views) - 1, **accessor))
            return len(acc) - 1
        return len(views) - 1

    for verts, uvs, idx, mi, extra in parts:
        vmin = [min(v[k] for v in verts) for k in range(3)]
        vmax = [max(v[k] for v in verts) for k in range(3)]
        attrs = {"POSITION": add(b"".join(struct.pack("<3f", *v) for v in verts), componentType=5126,
                                 count=len(verts), type="VEC3", min=vmin, max=vmax)}
        if uvs is not None:
            attrs["TEXCOORD_0"] = add(b"".join(struct.pack("<2f", *u) for u in uvs), componentType=5126,
                                      count=len(uvs), type="VEC2")
        for name, (typ, vals) in (extra or {}).items():
            n = {"VEC2": 2, "VEC3": 3, "VEC4": 4}[typ]
            attrs[name] = add(b"".join(struct.pack(f"<{n}f", *x) for x in vals), componentType=5126,
                              count=len(vals), type=typ)
        ia = add(struct.pack(f"<{len(idx)}I", *idx), componentType=5125, count=len(idx), type="SCALAR")
        prim = {"attributes": attrs, "indices": ia}
        if mi is not None:
            prim["material"] = mi
        prims.append(prim)
    imgs = [{"bufferView": add(im), "mimeType": "image/png"} for im in images]
    while len(blob) % 4:
        blob.append(0)
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
           "meshes": [{"primitives": prims}], "accessors": acc, "bufferViews": views,
           "buffers": [{"byteLength": len(blob)}], "materials": materials}
    if images:
        doc["images"] = imgs
        doc["textures"] = [{"source": i} for i in range(len(images))]
    if extensions_used:
        doc["extensionsUsed"] = extensions_used
    js = json.dumps(doc).encode()
    while len(js) % 4:
        js += b" "
    total = 12 + 8 + len(js) + 8 + len(blob)
    path.write_bytes(b"glTF" + struct.pack("<II", 2, total) + struct.pack("<II", len(js), 0x4E4F534A) + js
                     + struct.pack("<II", len(blob), 0x004E4942) + bytes(blob))
    return path


def plane(n: int, uv_scale: float = 1.0, uv_off: float = 0.0):
    """n x n grid on the unit square in XY, normal +Z; UV = position (scaled / shifted)."""
    verts, uvs, idx = [], [], []
    for j in range(n + 1):
        for i in range(n + 1):
            verts.append((i / n, j / n, 0.0))
            uvs.append((uv_off + uv_scale * i / n, uv_off + uv_scale * j / n))
    for j in range(n):
        for i in range(n):
            a = j * (n + 1) + i
            idx += [a, a + 1, a + n + 2, a, a + n + 2, a + n + 1]
    return verts, uvs, idx


# faces of the cube [-1, 1]^3: (normal, U, V); U x V = normal, U runs along +x on the four side faces
CUBE_FACES = [((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((-1, 0, 0), (0, 1, 0), (0, 0, -1)),
              ((0, 1, 0), (1, 0, 0), (0, 0, -1)), ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
              ((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (1, 0, 0), (0, -1, 0))]


def low_cube_uv(face: int, s: float, t: float) -> tuple[float, float]:
    col, row = face % 3, face // 3
    return (col + 0.1 + 0.8 * s) / 3.0, (row + 0.1 + 0.8 * t) / 2.0


def cube_parts(n: int, split_x: bool, low: bool):
    """Cube [-1, 1]^3, each face an n x n grid. split_x: triangles with centroid x > 0 use material 0, else 1.
    low: UVs = the 3 x 2 cell layout of low_cube_uv; high: face-local UVs."""
    verts, uvs, tris = [], [], []
    for f, (nn, U, V) in enumerate(CUBE_FACES):
        base = len(verts)
        for j in range(n + 1):
            for i in range(n + 1):
                s, t = i / n, j / n
                verts.append(tuple(nn[k] + (2 * s - 1) * U[k] + (2 * t - 1) * V[k] for k in range(3)))
                uvs.append(low_cube_uv(f, s, t) if low else (s, t))
        for j in range(n):
            for i in range(n):
                a = base + j * (n + 1) + i
                tris += [(a, a + 1, a + n + 2), (a, a + n + 2, a + n + 1)]
    if not split_x:
        return [(verts, uvs, [k for t in tris for k in t], None if low else 0, None)]
    groups = {0: [], 1: []}
    for t in tris:
        cx = sum(verts[k][0] for k in t) / 3.0
        groups[0 if cx > 0 else 1].extend(t)
    return [(verts, uvs, groups[m], m, None) for m in (0, 1)]


def tex_mat(i: int, **kw) -> dict:
    pbr = {"baseColorTexture": {"index": i}}
    pbr.update({k: v for k, v in kw.items() if k in ("metallicFactor", "roughnessFactor", "metallicRoughnessTexture")})
    m = {"pbrMetallicRoughness": pbr}
    m.update({k: v for k, v in kw.items() if k not in pbr})
    return m


def solid(rgb, n=8):
    return png(n, n, lambda x, y: rgb)


def run_cli(*args, allow_blender=False):
    env = os.environ.copy()
    cmd = [sys.executable, str(BAKE_PY), *map(str, args)]
    if allow_blender:
        return leased.run_leased(cmd, 300, env)  # 300 s of work; the wait for the blender slot is not in it
    env["BLENDER_BIN"] = "/nonexistent/blender"
    return subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=300, env=env)


def low_plane(tmp: Path, name="low.glb", uv_scale=1.0, uv_off=0.0) -> Path:
    v, u, i = plane(1, uv_scale, uv_off)
    return make_glb(tmp / name, [(v, u, i, None, None)], [], [])


# ------------------------------------------------------------------ pure python: probe / refusals / helpers
def _features_high(tmp: Path, mat_extra: dict, prim_extra=None, ext_used=None) -> Path:
    v, u, i = plane(2)
    m = tex_mat(0)
    for k, val in mat_extra.items():
        if k == "pbr":
            m["pbrMetallicRoughness"].update(val)
        else:
            m[k] = val
    return make_glb(tmp / "high.glb", [(v, u, i, 0, prim_extra)], [m], [solid((200, 40, 40))], ext_used)


@pytest.mark.parametrize("mat_extra,prim_extra,feature", [
    ({"extensions": {"KHR_materials_transmission": {"transmissionFactor": 1.0}}}, None, "transmission"),
    ({"extensions": {"KHR_materials_clearcoat": {"clearcoatFactor": 1.0}}}, None, "clearcoat"),
    ({"extensions": {"KHR_materials_sheen": {"sheenColorFactor": [1, 1, 1]}}}, None, "sheen"),
    ({"extensions": {"KHR_materials_unlit": {}}}, None, "unlit"),
    ({}, {"COLOR_0": ("VEC4", [(1, 0, 0, 1)] * 9)}, "vertex_colors"),
])
def test_probe_detects_unbaked_features(tmp_path, mat_extra, prim_extra, feature):
    high = _features_high(tmp_path, mat_extra, prim_extra)
    pr = model_probe.probe(high)
    assert pr["unbaked_features"] == {"material_0": [feature]}
    assert pr["alpha"] == {}


@pytest.mark.parametrize("mat_extra,feature", [
    ({"pbr": {"baseColorTexture": {"index": 0, "extensions": {"KHR_texture_transform": {"scale": [2, 2]}}}}},
     "texture_transform"),
    ({"pbr": {"baseColorTexture": {"index": 0, "texCoord": 1}}}, "multiple_uv_sets"),
    ({"pbr": {"baseColorTexture": {"index": 0, "extensions": {"KHR_texture_transform": {"texCoord": 1}}}}},
     "multiple_uv_sets"),
])
def test_probe_reports_texture_transform_and_uv_sets_as_carried_not_unbaked(tmp_path, mat_extra, feature):
    high = _features_high(tmp_path, mat_extra)
    pr = model_probe.probe(high)
    assert pr["unbaked_features"] == {}
    assert pr["carried_features"][feature] == ["material_0"]
    # --strict must NOT refuse carried features (exits 1 for missing fake blender, not 2)
    low = low_plane(tmp_path)
    p = run_cli("--high", high, "--low", low, "--out", tmp_path / "out_strict", "--strict")
    assert p.returncode == 1 and "blender" in p.stderr.lower(), p.stderr


def test_probe_reports_alpha_modes_as_carried_not_unbaked(tmp_path):
    for mode, cutoff in (("MASK", 0.3), ("BLEND", None), ("OPAQUE", None)):
        extra = {"alphaMode": mode}
        if cutoff is not None:
            extra["alphaCutoff"] = cutoff
        pr = model_probe.probe(_features_high(tmp_path, extra))
        assert pr["unbaked_features"] == {}
        if mode == "OPAQUE":
            assert pr["alpha"] == {}
        else:
            assert pr["alpha"] == {"material_0": {"mode": mode, "cutoff": cutoff}}


def test_probe_obj_alpha_from_mtl(tmp_path):
    (tmp_path / "t.png").write_bytes(solid((10, 200, 10)))
    for line, expect in (("d 0.5", True), ("d 1.0", False), ("Tr 0.25", True), ("map_d t.png", True)):
        (tmp_path / "m.mtl").write_text(f"newmtl leaf\nmap_Kd t.png\n{line}\n")
        (tmp_path / "h.obj").write_text("mtllib m.mtl\nusemtl leaf\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\n"
                                        "vt 0 1\nf 1/1 2/2 3/3\n")
        pr = model_probe.probe(tmp_path / "h.obj")
        assert (pr["alpha"] == {"leaf": {"mode": "BLEND", "cutoff": None}}) == expect, line


def test_strict_refuses_unbaked_features_before_blender_and_default_warns(tmp_path):
    high = _features_high(tmp_path, {"extensions": {"KHR_materials_sheen": {"sheenColorFactor": [1, 1, 1]}}})
    low = low_plane(tmp_path)
    out = tmp_path / "out"
    p = run_cli("--high", high, "--low", low, "--out", out, "--strict")
    assert p.returncode == 2 and "sheen" in p.stderr and "--strict" in p.stderr
    assert len(p.stderr.strip().splitlines()) == 1 and not out.exists()
    # default: a warning, then the run continues (here into the 'blender missing' exit 1)
    p = run_cli("--high", high, "--low", low, "--out", out)
    assert p.returncode == 1 and "warning" in p.stderr and "material_0: sheen" in p.stderr, p.stderr
    assert not out.exists()


def test_orm_needs_ao_and_metalrough(tmp_path):
    high = _features_high(tmp_path, {})
    low = low_plane(tmp_path)
    for maps in ("basecolor,metalrough", "basecolor,ao"):
        p = run_cli("--high", high, "--low", low, "--out", tmp_path / "o", "--maps", maps, "--orm")
        assert p.returncode == 2 and "--orm needs" in p.stderr


def test_orm_output_symlink_is_refused(tmp_path):
    high = _features_high(tmp_path, {})
    low = low_plane(tmp_path)
    out = tmp_path / "o"
    out.mkdir()
    (out / "orm.png").symlink_to(tmp_path / "elsewhere.png")
    p = run_cli("--high", high, "--low", low, "--out", out, "--orm")
    assert p.returncode == 2 and "orm.png" in p.stderr and "symlink" in p.stderr
    assert not (tmp_path / "elsewhere.png").exists()


def test_new_flags_have_help_text():
    h = bake.build_parser().format_help()
    for flag in ("--orm", "--force-textures", "--strict", "metalrough", "emission"):
        assert flag in h


def test_bake_mem_rgba_tga_range_and_srgb():
    np = pytest.importorskip("numpy")
    import bake_mem as bm
    img = np.zeros((4, 4, 4), dtype=np.uint8)
    img[..., 0], img[..., 3] = 10, 200
    img[0, 0] = (1, 2, 3, 4)
    hit = np.zeros((4, 4), dtype=bool)
    hit[1:, :] = True
    lo, hi = bm.channel_range(img, hit)
    assert list(lo) == [10, 0, 0, 200] and list(hi) == [10, 0, 0, 200]
    hit[0, 0] = True
    lo, hi = bm.channel_range(img, hit)
    assert list(lo) == [1, 0, 0, 4] and list(hi) == [10, 2, 3, 200]
    assert bm.channel_range(img, np.zeros((4, 4), dtype=bool)) is None
    import tempfile
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as d:
        p = Path(d) / "x.tga"
        bm.write_tga_rgb(str(p), img, strip_rows=3)
        raw = p.read_bytes()
        assert raw[16] == 32 and raw[17] == 8 and len(raw) == 18 + 4 * 4 * 4
        assert raw[18:22] == bytes((3, 2, 1, 4))  # BGRA of row 0 (bottom), texel 0
    assert abs(bm.srgb_to_linear(0.5) - 0.21404) < 1e-4 and bm.srgb_to_linear(0.0) == 0.0


# ------------------------------------------------------------------ real bakes (opt-in)
def _blender_available():
    return shutil.which("orch-res") is not None and shutil.which("blender") is not None


needs_blender = pytest.mark.skipif(not _blender_available(), reason="orch-res or blender is not on PATH")


def bake_ok(*args):
    p = run_cli(*args, allow_blender=True)
    assert p.returncode == 0, p.stderr
    out = Path(args[args.index("--out") + 1])
    return json.loads((out / "bake_report.json").read_text()), out


def slots(out: Path):
    mats = model_probe.glb_material_slots(out / "low_baked.glb")
    assert len(mats) == 1
    return mats[0]


def img_of(out: Path, mat: dict, slot: str) -> bytes:
    return model_probe.glb_image_bytes(out / "low_baked.glb", mat["slots"][slot]["image"])


@pytest.mark.blender
@needs_blender
def test_factors_textures_orm_and_linear_values(tmp_path):
    """Constant metallic 0.8 / roughness 0.3: written as glTF factors (no texture); --force-textures writes a linear
    texture (G = 0.3 -> 77, not the sRGB-encoded 149; B = 0.8 -> 204); --orm: occlusion and metallicRoughness are the
    same texture, R = the AO map's R."""
    v, u, i = plane(4)
    high = make_glb(tmp_path / "high.glb", [(v, u, i, 0, None)],
                    [tex_mat(0, metallicFactor=0.8, roughnessFactor=0.3)], [solid((200, 40, 40))])
    low = low_plane(tmp_path)
    common = ("--size", "64", "--samples", "2", "--margin-px", "2")
    rep, out = bake_ok("--high", high, "--low", low, "--out", tmp_path / "f", *common)
    m = slots(out)
    assert "metallicRoughnessTexture" not in m["slots"] and "emissiveTexture" not in m["slots"]
    assert abs(m["metallicFactor"] - 0.8) < 1e-4 and abs(m["roughnessFactor"] - 0.3) < 1e-4
    assert m["emissiveFactor"] == [0.0, 0.0, 0.0]
    assert rep["maps"]["metalrough"]["file"] is None and rep["maps"]["metalrough"]["source"] == "factors"
    assert rep["maps"]["emission"]["file"] is None and rep["maps"]["emission"]["factor"] is None
    assert not (out / "metallicRoughness.png").exists() and not (out / "emission.png").exists()
    assert rep["unbaked_features"] == {} and rep["carried_features"] == {}

    rep, out = bake_ok("--high", high, "--low", low, "--out", tmp_path / "t", "--force-textures", *common)
    m = slots(out)
    mr = img_of(out, m, "metallicRoughnessTexture")
    _, g, b = texel(mr, 0.5, 0.5)[:3]
    assert abs(g - 77) <= 1 and abs(b - 204) <= 1, (g, b)
    _, g, b = texel((out / "metallicRoughness.png").read_bytes(), 0.5, 0.5)
    assert abs(g - 77) <= 1 and abs(b - 204) <= 1
    assert m["metallicFactor"] == 1.0 and m["roughnessFactor"] == 1.0
    assert rep["maps"]["metalrough"]["file"] == "metallicRoughness.png"

    rep, out = bake_ok("--high", high, "--low", low, "--out", tmp_path / "o", "--orm", *common)
    m = slots(out)
    assert m["slots"]["occlusionTexture"]["texture"] == m["slots"]["metallicRoughnessTexture"]["texture"]
    assert m["slots"]["occlusionTexture"]["name"] == "orm"
    orm = img_of(out, m, "occlusionTexture")
    assert orm == (out / "orm.png").read_bytes()
    ao = (out / "ao.png").read_bytes()
    for uv in ((0.5, 0.5), (0.1, 0.9), (0.9, 0.1)):
        r, g, b = texel(orm, *uv)
        assert r == texel(ao, *uv)[0] and abs(g - 77) <= 1 and abs(b - 204) <= 1
    assert rep["material"]["occlusion_texture"] == "orm.png" and rep["maps"]["metalrough"]["file"] == "orm.png"


@pytest.mark.blender
@needs_blender
def test_two_material_cube_metal_half_rough_half_no_bleeding(tmp_path):
    """High cube: x > 0 is metal (metallic 1, roughness 0.2, red), x < 0 is rough (metallic 0, roughness 0.9, blue).
    One baked material on the low cube; every channel is right on both halves, also 2 texels from the boundary."""
    hp = cube_parts(4, split_x=True, low=False)
    high = make_glb(tmp_path / "cube_high.glb", hp,
                    [tex_mat(0, metallicFactor=1.0, roughnessFactor=0.2), tex_mat(1, metallicFactor=0.0,
                                                                                   roughnessFactor=0.9)],
                    [solid((220, 30, 30)), solid((30, 30, 220))])
    low = make_glb(tmp_path / "cube_low.glb", cube_parts(1, split_x=False, low=True), [], [])
    size = 192
    rep, out = bake_ok("--high", high, "--low", low, "--out", tmp_path / "o", "--size", str(size), "--samples", "2",
                       "--maps", "basecolor,metalrough", "--margin-px", "2", "--cage", "0.05")
    m = slots(out)
    assert len(model_probe.glb_material_slots(out / "low_baked.glb")) == 1
    mr = img_of(out, m, "metallicRoughnessTexture")
    bc = (out / "basecolor.png").read_bytes()
    texel_s = 1.0 / (0.8 * size / 3.0)  # one texel in face-local s
    metal, rough = (51, 255), (230, 0)
    for f, (nn, _U, _V) in enumerate(CUBE_FACES):
        for s in (0.1, 0.25, 0.5 - 2.5 * texel_s, 0.5 + 2.5 * texel_s, 0.75, 0.9):
            x = nn[0] if nn[0] != 0 else 2 * s - 1
            want_g, want_b = metal if x > 0 else rough
            uv = low_cube_uv(f, s, 0.5)
            _, g, b = texel(mr, *uv)[:3]
            assert abs(g - want_g) <= 2 and abs(b - want_b) <= 2, (f, s, g, b)
            r, _, bb = texel(bc, *uv)
            assert (r > 200 and bb < 50) if x > 0 else (bb > 200 and r < 50), (f, s, r, bb)
    assert rep["maps"]["metalrough"]["constant"] is False


@pytest.mark.blender
@needs_blender
def test_emission_texture_strength_and_constant_factor(tmp_path):
    """Emissive texture (left half green, right half black) x strength 4 -> emission.png keeps the colour unclipped,
    the GLB gets emissiveTexture + emissiveFactor [1, 1, 1] + KHR_materials_emissive_strength 4. A constant emissive
    factor without texture -> emissiveFactor only, no texture."""
    v, u, i = plane(4)
    em_png = png(16, 16, lambda x, y: (0, 200, 0) if x < 8 else (0, 0, 0))
    mat = tex_mat(0, emissiveTexture={"index": 1}, emissiveFactor=[1.0, 1.0, 1.0],
                  extensions={"KHR_materials_emissive_strength": {"emissiveStrength": 4.0}})
    high = make_glb(tmp_path / "high.glb", [(v, u, i, 0, None)], [mat], [solid((90, 90, 90)), em_png],
                    ["KHR_materials_emissive_strength"])
    low = low_plane(tmp_path)
    rep, out = bake_ok("--high", high, "--low", low, "--out", tmp_path / "o", "--size", "64", "--samples", "2",
                       "--maps", "basecolor,emission", "--margin-px", "2")
    m = slots(out)
    em = img_of(out, m, "emissiveTexture")
    assert em == (out / "emission.png").read_bytes()
    assert abs(texel(em, 0.2, 0.5)[1] - 200) <= 2 and texel(em, 0.8, 0.5) == (0, 0, 0)
    assert m["emissiveFactor"] == [1, 1, 1] and abs(m["emissiveStrength"] - 4.0) < 1e-6
    assert rep["maps"]["emission"]["strength"] == 4.0

    mat2 = tex_mat(0, emissiveFactor=[0.2, 0.1, 0.0])
    high2 = make_glb(tmp_path / "high2.glb", [(v, u, i, 0, None)], [mat2], [solid((90, 90, 90))])
    rep, out = bake_ok("--high", high2, "--low", low, "--out", tmp_path / "o2", "--size", "64", "--samples", "2",
                       "--maps", "basecolor,emission")
    m = slots(out)
    assert "emissiveTexture" not in m["slots"] and not (out / "emission.png").exists()
    assert all(abs(a - b) < 2e-3 for a, b in zip(m["emissiveFactor"], (0.2, 0.1, 0.0))), m["emissiveFactor"]


@pytest.mark.blender
@needs_blender
@pytest.mark.parametrize("mode", ["MASK", "BLEND"])
def test_alpha_leaf_card_carried(tmp_path, mode):
    """Leaf card: RGBA texture, alpha 255 inside a disc, 0 outside (BLEND: a left-right ramp). The alpha lands in the
    base-colour A channel (RGBA PNG) and the GLB material gets the source's alphaMode (+ cutoff for MASK)."""
    v, u, i = plane(4)
    if mode == "MASK":
        tex = png(32, 32, lambda x, y: (40, 160, 40, 255 if (x - 15.5) ** 2 + (y - 15.5) ** 2 < 100 else 0), 4)
        mat = tex_mat(0, alphaMode="MASK", alphaCutoff=0.4)
    else:
        tex = png(32, 32, lambda x, y: (40, 160, 40, int(255 * x / 31)), 4)
        mat = tex_mat(0, alphaMode="BLEND")
    high = make_glb(tmp_path / "leaf.glb", [(v, u, i, 0, None)], [mat], [tex])
    low = low_plane(tmp_path)
    rep, out = bake_ok("--high", high, "--low", low, "--out", tmp_path / "o", "--size", "64", "--samples", "2",
                       "--maps", "basecolor", "--margin-px", "2")
    m = slots(out)
    assert m["alphaMode"] == mode and m["slots"]["baseColorTexture"]["png_color_type"] == 6
    bc = (out / "basecolor.png").read_bytes()
    assert read_png(bc)[2] == 4
    if mode == "MASK":
        assert abs(m["alphaCutoff"] - 0.4) < 1e-6
        assert texel(bc, 0.5, 0.5)[3] == 255 and texel(bc, 0.05, 0.05)[3] == 0
        assert texel(bc, 0.5, 0.5)[:3] == pytest.approx((40, 160, 40), abs=3)
    else:
        assert texel(bc, 0.05, 0.5)[3] < 30 and texel(bc, 0.95, 0.5)[3] > 225
        assert abs(texel(bc, 0.5, 0.5)[3] - 128) < 12
    assert rep["carried_features"]["alpha"]["mode"] == mode and rep["material"]["alpha_mode"] == mode
    assert rep["maps"]["basecolor"]["alpha"]["mode"] == mode


@pytest.mark.blender
@needs_blender
def test_const_lsb_preserves_3_level_gradient_and_collapses_flat(tmp_path):
    """A 3-level gradient (100, 101, 102; span = 2) must stay a texture (not collapsed by CONST_LSB), while a flat
    texture (all 100) collapses to glTF factors."""
    v, u, idx = plane(4)
    low = low_plane(tmp_path)
    common = ("--size", "64", "--samples", "2", "--margin-px", "2", "--maps", "basecolor,metalrough")

    grad_vals = (100, 101, 102)
    mr_grad = png(32, 32, lambda x, y: (255, grad_vals[min(2, x * 3 // 32)], 50))
    mat_g = tex_mat(0, metallicFactor=1.0, roughnessFactor=1.0, metallicRoughnessTexture={"index": 1})
    h_grad = make_glb(tmp_path / "h_grad.glb", [(v, u, idx, 0, None)], [mat_g], [solid((180, 180, 180)), mr_grad])
    rep_g, out_g = bake_ok("--high", h_grad, "--low", low, "--out", tmp_path / "o_grad", *common)
    mg = slots(out_g)
    assert rep_g["maps"]["metalrough"]["constant"] is False
    assert rep_g["maps"]["metalrough"]["file"] == "metallicRoughness.png"
    assert "metallicRoughnessTexture" in mg["slots"]

    mr_flat = png(32, 32, lambda x, y: (255, 100, 50))
    h_flat = make_glb(tmp_path / "h_flat.glb", [(v, u, idx, 0, None)], [mat_g], [solid((180, 180, 180)), mr_flat])
    rep_f, out_f = bake_ok("--high", h_flat, "--low", low, "--out", tmp_path / "o_flat", *common)
    mf = slots(out_f)
    assert rep_f["maps"]["metalrough"]["constant"] is True
    assert rep_f["maps"]["metalrough"]["file"] is None
    assert "metallicRoughnessTexture" not in mf["slots"]


@pytest.mark.blender
@needs_blender
def test_khr_texture_transform_and_second_uv_set_carried(tmp_path):
    """Blender's glTF importer maps KHR_texture_transform (offset/scale/rotation) and TEXCOORD_1 into node trees, so
    Cycles bakes them accurately into UV0; --strict accepts them and bake_report.json lists them in carried_features."""
    import math as _math

    v, u, idx = plane(4)
    low = low_plane(tmp_path)
    quad_bc = png(64, 64, lambda x, y: (240, 20, 20) if (x < 32 and y < 32) else (
        (20, 240, 20) if (x >= 32 and y < 32) else ((20, 20, 240) if (x < 32 and y >= 32) else (240, 240, 20))))
    quad_mr = png(64, 64, lambda x, y: (255, 50, 200) if (x >= 32 and y >= 32) else (255, 220, 20))

    # 1) KHR_texture_transform offset+scale selecting bottom-right YELLOW + MR(50, 200)
    mat_tt = {
        "pbrMetallicRoughness": {
            "metallicFactor": 1.0, "roughnessFactor": 1.0,
            "baseColorTexture": {"index": 0, "extensions": {"KHR_texture_transform": {"offset": [0.5, 0.5], "scale": [0.5, 0.5]}}},
            "metallicRoughnessTexture": {"index": 1, "extensions": {"KHR_texture_transform": {"offset": [0.5, 0.5], "scale": [0.5, 0.5]}}},
        },
    }
    h_tt = make_glb(tmp_path / "h_tt.glb", [(v, u, idx, 0, None)], [mat_tt], [quad_bc, quad_mr], ["KHR_texture_transform"])
    rep_tt, out_tt = bake_ok("--high", h_tt, "--low", low, "--out", tmp_path / "o_tt", "--size", "64", "--samples", "2",
                             "--maps", "basecolor,metalrough", "--force-textures", "--strict")
    assert rep_tt["unbaked_features"] == {} and rep_tt["carried_features"] == {"texture_transform": ["material_0"]}
    bc_tt = (out_tt / "basecolor.png").read_bytes()
    mr_tt = (out_tt / "metallicRoughness.png").read_bytes()
    for uv in ((0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)):
        assert texel(bc_tt, *uv) == pytest.approx((240, 240, 20), abs=3)
        assert texel(mr_tt, *uv)[1:] == pytest.approx((50, 200), abs=2)

    # 2) KHR_texture_transform rotation=pi, offset=[1,1] swaps quadrants diagonally
    mat_rot = {
        "pbrMetallicRoughness": {
            "baseColorTexture": {"index": 0, "extensions": {"KHR_texture_transform": {"offset": [1.0, 1.0], "rotation": _math.pi}}},
        },
    }
    h_rot = make_glb(tmp_path / "h_rot.glb", [(v, u, idx, 0, None)], [mat_rot], [quad_bc], ["KHR_texture_transform"])
    rep_rot, out_rot = bake_ok("--high", h_rot, "--low", low, "--out", tmp_path / "o_rot", "--size", "64", "--samples", "2",
                               "--maps", "basecolor", "--strict")
    bc_rot = (out_rot / "basecolor.png").read_bytes()
    assert texel(bc_rot, 0.25, 0.25) == pytest.approx((240, 240, 20), abs=3)  # TL gets BR (YELLOW)
    assert texel(bc_rot, 0.75, 0.75) == pytest.approx((240, 20, 20), abs=3)   # BR gets TL (RED)

    # 3) Second UV set (TEXCOORD_1) selecting bottom-right YELLOW + MR(50, 200)
    uv1 = [(0.5 + 0.5 * uu, 0.5 + 0.5 * vv) for (uu, vv) in u]
    mat_uv1 = {
        "pbrMetallicRoughness": {
            "metallicFactor": 1.0, "roughnessFactor": 1.0,
            "baseColorTexture": {"index": 0, "texCoord": 1},
            "metallicRoughnessTexture": {"index": 1, "texCoord": 1},
        },
    }
    h_uv1 = make_glb(tmp_path / "h_uv1.glb", [(v, u, idx, 0, {"TEXCOORD_1": ("VEC2", uv1)})], [mat_uv1], [quad_bc, quad_mr])
    rep_uv1, out_uv1 = bake_ok("--high", h_uv1, "--low", low, "--out", tmp_path / "o_uv1", "--size", "64", "--samples", "2",
                               "--maps", "basecolor,metalrough", "--force-textures", "--strict")
    assert rep_uv1["unbaked_features"] == {} and rep_uv1["carried_features"] == {"multiple_uv_sets": ["material_0"]}
    bc_uv1 = (out_uv1 / "basecolor.png").read_bytes()
    mr_uv1 = (out_uv1 / "metallicRoughness.png").read_bytes()
    for uv in ((0.25, 0.25), (0.75, 0.75)):
        assert texel(bc_uv1, *uv) == pytest.approx((240, 240, 20), abs=3)
        assert texel(mr_uv1, *uv)[1:] == pytest.approx((50, 200), abs=2)


@pytest.mark.blender
@needs_blender
def test_emit_override_restores_node_tree(tmp_path):
    """EmitOverride must restore every node, link, active output surface socket, and material slot on normal exit and
    when an exception interrupts a pass."""
    v, u, idx = plane(2)
    high = make_glb(tmp_path / "h.glb", [(v, u, idx, 0, None)],
                    [tex_mat(0, metallicFactor=0.7, roughnessFactor=0.3, emissiveFactor=[0.2, 0.1, 0.0])],
                    [solid((200, 40, 40))])
    probe_script = tmp_path / "check_restore.py"
    probe_script.write_text(
        f"import sys\n"
        f"sys.path.insert(0, {str(HERE)!r})\n"
        f"import _blender_bake as bb\n"
        f"def snap(hs):\n"
        f"    return [(h.name, [(s.material.name if s.material else None,\n"
        f"            sorted((n.name, n.bl_idname) for n in s.material.node_tree.nodes),\n"
        f"            sorted((l.from_node.name, l.from_socket.name, l.to_node.name, l.to_socket.name)\n"
        f"                   for l in s.material.node_tree.links))\n"
        f"            for s in h.material_slots]) for h in hs]\n"
        f"bb.reset_scene()\n"
        f"highs = bb.import_model({str(high)!r})\n"
        f"before = snap(highs)\n"
        f"for kind in ('basecolor', 'alpha', 'metalrough', 'emission'):\n"
        f"    with bb.EmitOverride(highs, kind):\n"
        f"        pass\n"
        f"    assert snap(highs) == before, f'not restored after {{kind}}'\n"
        f"try:\n"
        f"    with bb.EmitOverride(highs, 'metalrough'):\n"
        f"        raise RuntimeError('boom')\n"
        f"except RuntimeError:\n"
        f"    pass\n"
        f"assert snap(highs) == before, 'not restored after exception'\n"
        f"print('EMIT_OVERRIDE_RESTORE_OK')\n"
    )
    blender = os.environ.get("BLENDER_BIN", "blender")
    cmd = [blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(probe_script)]
    p = leased.run_leased(cmd, 120, os.environ.copy())
    assert p.returncode == 0 and "EMIT_OVERRIDE_RESTORE_OK" in p.stdout, p.stdout + p.stderr
