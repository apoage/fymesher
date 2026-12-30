"""Tests for scripts/bake. Everything but the `blender`-marked tests is pure python (no Blender, no numpy).

    python3 -m pytest -q scripts/bake/test_bake.py                       # fast part (refusals, probe, arguments)
    python3 -m pytest -q -m blender -rs scripts/bake/test_bake.py   # real bakes (opt-in; bake.py takes the blender lease itself, do NOT wrap this in orch-res)
"""
from __future__ import annotations

import errno
import json
import math
import os
import shlex
import shutil
import signal
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bake  # noqa: E402
import model_probe  # noqa: E402
sys.path.insert(0, str(HERE.parent / "lease_held"))
import leased  # noqa: E402  (scripts/lease_held)

BAKE_PY = HERE / "bake.py"


# ------------------------------------------------------------------ fixture writers
def _png_bytes(w=4, h=4, rgb=(200, 40, 40)):
    raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))

    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def _png_bytes_from_rows(rows: list[bytes], w: int, h: int) -> bytes:
    raw = b"".join(b"\x00" + r for r in rows)

    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def _read_png_rgb(path: Path) -> tuple[int, int, list[bytearray]]:
    """Pure-stdlib 8-bit PNG (RGB or RGBA) decoder for tests (zero PIL dependency, never skips)."""
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"{path}: not a PNG"
    pos, w, h, ct, idat = 8, 0, 0, 0, bytearray()
    while pos + 8 <= len(data):
        ln, kind = struct.unpack_from(">I4s", data, pos)
        body = data[pos + 8 : pos + 8 + ln]
        pos += 12 + ln
        if kind == b"IHDR":
            w, h, bd, ct, comp, flt, inter = struct.unpack(">IIBBBBB", body)
            assert bd == 8 and ct in (2, 6) and comp == 0 and flt == 0 and inter == 0
        elif kind == b"IDAT":
            idat.extend(body)
        elif kind == b"IEND":
            break
    bpp = 3 if ct == 2 else 4
    stride = w * bpp
    raw = zlib.decompress(bytes(idat))
    rows: list[bytearray] = []
    prev = bytearray(stride)
    idx = 0
    for _ in range(h):
        ftype = raw[idx]
        idx += 1
        cur = bytearray(raw[idx : idx + stride])
        idx += stride
        if ftype == 1:
            for i in range(bpp, stride):
                cur[i] = (cur[i] + cur[i - bpp]) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                cur[i] = (cur[i] + prev[i]) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                a = cur[i - bpp] if i >= bpp else 0
                cur[i] = (cur[i] + ((a + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                a = cur[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[i] = (cur[i] + pr) & 0xFF
        elif ftype != 0:
            raise AssertionError(f"unsupported PNG filter {ftype}")
        if bpp == 3:
            rows.append(cur)
        else:
            rgb_row = bytearray(w * 3)
            for x in range(w):
                rgb_row[3 * x : 3 * x + 3] = cur[4 * x : 4 * x + 3]
            rows.append(rgb_row)
        prev = cur
    return w, h, rows


def _png_pixel(path: Path, x: int, y: int) -> tuple[int, int, int]:
    w, h, rows = _read_png_rgb(path)
    assert 0 <= x < w and 0 <= y < h
    r = rows[y]
    return (r[3 * x], r[3 * x + 1], r[3 * x + 2])


def write_glb(path: Path, grid=1, uv=True, uv_scale=1.0, uv_offset=0.0, texture=True, missing_uv_prim=False,
              png_override: bytes | None = None, z_fn=None, norm_fn=None, normal_png: bytes | None = None,
              nodes_override=None, metallic=None, roughness=None, flip_v=False):
    """A (grid x grid)-cell plane in the XY plane, 2 triangles per cell, optional UVs, normals, textures."""
    verts, norms, uvs, idx = [], [], [], []
    for j in range(grid + 1):
        y = j / grid
        for i in range(grid + 1):
            x = i / grid
            z = float(z_fn(x, y)) if z_fn is not None else 0.0
            verts.append((x, y, z))
            v_coord = (1.0 - y) if flip_v else y
            uvs.append((uv_offset + x * uv_scale, uv_offset + v_coord * uv_scale))
            if norm_fn is not None:
                nx, ny, nz = norm_fn(x, y)
                nl = math.sqrt(nx * nx + ny * ny + nz * nz)
                norms.append((nx / nl, ny / nl, nz / nl))
    for j in range(grid):
        for i in range(grid):
            a = j * (grid + 1) + i
            b, c, d = a + 1, a + grid + 1, a + grid + 2
            idx += [a, b, d, a, d, c]
    blob = b"".join(struct.pack("<3f", *v) for v in verts)
    uv_off = len(blob)
    blob += b"".join(struct.pack("<2f", *u) for u in uvs)
    norm_off = len(blob)
    if norm_fn is not None:
        blob += b"".join(struct.pack("<3f", *n) for n in norms)
    idx_off = len(blob)
    blob += struct.pack(f"<{len(idx)}H", *idx)
    while len(blob) % 4:
        blob += b"\0"
    png = png_override if png_override is not None else _png_bytes()
    png_off = len(blob)
    blob += png
    while len(blob) % 4:
        blob += b"\0"
    nm_off = len(blob)
    if normal_png is not None:
        blob += normal_png
        while len(blob) % 4:
            blob += b"\0"
    vmin = [min(v[k] for v in verts) for k in range(3)]
    vmax = [max(v[k] for v in verts) for k in range(3)]
    views = [{"buffer": 0, "byteOffset": 0, "byteLength": uv_off},
             {"buffer": 0, "byteOffset": uv_off, "byteLength": norm_off - uv_off}]
    n = len(verts)
    acc = [{"bufferView": 0, "componentType": 5126, "count": n, "type": "VEC3", "min": vmin, "max": vmax},
           {"bufferView": 1, "componentType": 5126, "count": n, "type": "VEC2"}]
    attrs = {"POSITION": 0}
    if uv:
        attrs["TEXCOORD_0"] = 1
    if norm_fn is not None:
        views.append({"buffer": 0, "byteOffset": norm_off, "byteLength": idx_off - norm_off})
        acc.append({"bufferView": len(views) - 1, "componentType": 5126, "count": n, "type": "VEC3"})
        attrs["NORMAL"] = len(acc) - 1
    views.append({"buffer": 0, "byteOffset": idx_off, "byteLength": len(idx) * 2})
    acc.append({"bufferView": len(views) - 1, "componentType": 5123, "count": len(idx), "type": "SCALAR"})
    idx_acc = len(acc) - 1
    views.append({"buffer": 0, "byteOffset": png_off, "byteLength": len(png)})
    png_bv = len(views) - 1
    prim = {"attributes": attrs, "indices": idx_acc, "material": 0}
    prims = [prim]
    if missing_uv_prim:
        prims.append({"attributes": {"POSITION": 0}, "indices": idx_acc, "material": 0})
    pbr: dict = {"baseColorTexture": {"index": 0}} if texture else {}
    if metallic is not None:
        pbr["metallicFactor"] = metallic
    if roughness is not None:
        pbr["roughnessFactor"] = roughness
    mat: dict = {"pbrMetallicRoughness": pbr}
    nodes = nodes_override if nodes_override is not None else [{"mesh": 0}]
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}], "nodes": nodes,
           "meshes": [{"primitives": prims}], "accessors": acc, "bufferViews": views,
           "buffers": [{"byteLength": len(blob)}], "materials": [mat]}
    if texture:
        textures = [{"source": 0}]
        images = [{"bufferView": png_bv, "mimeType": "image/png"}]
        if normal_png is not None:
            views.append({"buffer": 0, "byteOffset": nm_off, "byteLength": len(normal_png)})
            images.append({"bufferView": len(views) - 1, "mimeType": "image/png"})
            textures.append({"source": 1})
            mat["normalTexture"] = {"index": 1}
        doc.update({"textures": textures, "images": images})
    js = json.dumps(doc).encode()
    while len(js) % 4:
        js += b" "
    total = 12 + 8 + len(js) + 8 + len(blob)
    path.write_bytes(b"glTF" + struct.pack("<II", 2, total) + struct.pack("<II", len(js), 0x4E4F534A) + js
                     + struct.pack("<II", len(blob), 0x004E4942) + blob)
    return path


def write_obj(path: Path, uv=True, uv_max=1.0, mtl_texture=None):
    lines = []
    if mtl_texture is not None:
        lines.append("mtllib m.mtl")
        (path.parent / "m.mtl").write_text("newmtl a\nmap_Kd " + mtl_texture + "\n")
    lines += ["v 0 0 0", "v 1 0 0", "v 0 1 0"]
    if uv:
        lines += ["vt 0 0", f"vt {uv_max} 0", f"vt 0 {uv_max}"]
        lines += ["f 1/1 2/2 3/3"]
    else:
        lines += ["f 1 2 3"]
    path.write_text("\n".join(lines) + "\n")
    return path


def run_cli(*args, allow_blender: bool = False):
    env = os.environ.copy()
    cmd = [sys.executable, str(BAKE_PY), *map(str, args)]
    if allow_blender:
        return leased.run_leased(cmd, 120, env)  # 120 s of work; the wait for the blender slot is not in it
    # Pure-python refusal tests must never spawn Blender (even under mutation testing with --size 100000).
    env["BLENDER_BIN"] = "/nonexistent/blender"
    return subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=120, env=env)


def run_cli_blender(*args):
    return run_cli(*args, allow_blender=True)


@pytest.fixture
def models(tmp_path):
    high = write_glb(tmp_path / "high.glb", grid=3)
    low = write_glb(tmp_path / "low.glb", grid=1, texture=False)
    return high, low, tmp_path / "out"


def refuse(capsys_free_args):
    p = run_cli(*capsys_free_args)
    return p


# ------------------------------------------------------------------ probe
def test_probe_glb_reports_uv_range_and_texture(tmp_path):
    r = model_probe.probe(write_glb(tmp_path / "a.glb", uv_scale=2.0))
    assert r["has_uv"] and r["base_color_texture"]
    assert r["uv_min"] == [0.0, 0.0] and r["uv_max"] == [2.0, 2.0]


def test_probe_glb_without_uv_or_texture(tmp_path):
    r = model_probe.probe(write_glb(tmp_path / "a.glb", uv=False, texture=False))
    assert not r["has_uv"] and not r["base_color_texture"]


def test_probe_glb_partial_uv_counts_as_no_uv(tmp_path):
    assert not model_probe.probe(write_glb(tmp_path / "a.glb", missing_uv_prim=True))["has_uv"]


def test_probe_obj(tmp_path):
    assert model_probe.probe(write_obj(tmp_path / "a.obj", uv_max=3.0))["uv_max"] == [3.0, 3.0]
    assert not model_probe.probe(write_obj(tmp_path / "b.obj", uv=False))["has_uv"]


def test_probe_obj_texture_needs_the_file(tmp_path):
    (tmp_path / "t.png").write_bytes(_png_bytes())
    assert model_probe.probe(write_obj(tmp_path / "a.obj", mtl_texture="t.png"))["base_color_texture"]
    r = model_probe.probe(write_obj(tmp_path / "b.obj", mtl_texture="gone.png"))
    assert not r["base_color_texture"] and r["base_color_texture_missing_file"]


def test_probe_rejects_garbage_and_traversal(tmp_path):
    g = tmp_path / "x.glb"
    g.write_bytes(b"glTF\x02\x00\x00\x00")
    with pytest.raises(model_probe.ProbeError):
        model_probe.probe(g)
    j = tmp_path / "y.gltf"
    j.write_text(json.dumps({"asset": {"version": "2.0"}, "buffers": [{"uri": "../evil.bin", "byteLength": 4}],
                             "bufferViews": [{"buffer": 0, "byteLength": 4}],
                             "accessors": [{"bufferView": 0, "componentType": 5126, "count": 1, "type": "VEC2"}],
                             "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 0}}]}]}))
    with pytest.raises(model_probe.ProbeError, match="outside"):
        model_probe.probe(j)


# ------------------------------------------------------------------ refusals (subprocess: exit code + one line)
def _assert_refused(p, needle, out):
    assert p.returncode == 2, p.stderr
    lines = [l for l in p.stderr.splitlines() if l.strip()]
    assert len(lines) == 1 and lines[0].startswith("bake.py: refused:") and needle in lines[0], p.stderr
    assert p.stdout == ""
    assert not out.exists(), "a refusal must not create the output directory"


def test_refuse_low_without_uv(models, tmp_path):
    high, _, out = models
    low = write_glb(tmp_path / "nouv.glb", uv=False, texture=False)
    _assert_refused(run_cli("--high", high, "--low", low, "--out", out), "no UVs", out)


def test_refuse_uv_outside_unit_square(models, tmp_path):
    high, _, out = models
    low = write_glb(tmp_path / "big.glb", uv_scale=1.5, texture=False)
    p = run_cli("--high", high, "--low", low, "--out", out)
    _assert_refused(p, "outside [0, 1]", out)
    assert "fymesher uv" in p.stderr and "--unwrap smart" in p.stderr, p.stderr


def test_refuse_negative_uv_obj(models, tmp_path):
    high, _, out = models
    low = write_obj(tmp_path / "neg.obj", uv_max=-0.5)
    p = run_cli("--high", high, "--low", low, "--out", out)
    _assert_refused(p, "outside [0, 1]", out)
    assert "fymesher uv" in p.stderr and "--unwrap smart" in p.stderr, p.stderr


def test_refuse_high_without_base_colour_texture(models, tmp_path):
    _, low, out = models
    high = write_glb(tmp_path / "flat.glb", texture=False)
    _assert_refused(run_cli("--high", high, "--low", low, "--out", out), "no base-colour texture", out)


def test_refuse_obj_high_with_missing_texture_file(models, tmp_path):
    _, low, out = models
    high = write_obj(tmp_path / "h.obj", mtl_texture="gone.png")
    _assert_refused(run_cli("--high", high, "--low", low, "--out", out), "missing", out)


def test_refuse_output_equals_input(models, tmp_path):
    high, _, _ = models
    out = tmp_path / "o"
    out.mkdir()
    low = write_glb(out / "low_baked.glb", texture=False)  # the baked-glb output path IS this input
    p = run_cli("--high", high, "--low", low, "--out", out)
    assert p.returncode == 2 and "same file as an input" in p.stderr
    assert len(p.stderr.strip().splitlines()) == 1
    assert sorted(x.name for x in out.iterdir()) == ["low_baked.glb"], "refusal wrote something"


def test_refuse_output_equals_input_via_symlink(models, tmp_path):
    high, low, _ = models
    out = tmp_path / "o"
    out.mkdir()
    (out / "low_baked.glb").symlink_to(low)
    p = run_cli("--high", high, "--low", low, "--out", out)
    assert p.returncode == 2 and "same file as an input" in p.stderr


def test_refuse_high_equals_low(models, tmp_path):
    high, _, out = models
    _assert_refused(run_cli("--high", high, "--low", high, "--out", out), "same file", out)
    hl = tmp_path / "hardlink.glb"
    os.link(high, hl)
    _assert_refused(run_cli("--high", high, "--low", hl, "--out", out), "same file", out)


def test_refuse_output_hardlink_symlink_dir_and_referenced_texture(models, tmp_path):
    high, low, _ = models
    # 1) output file is a hard link to an input
    out1 = tmp_path / "o_hl"
    out1.mkdir()
    os.link(low, out1 / "low_baked.glb")
    p = run_cli("--high", high, "--low", low, "--out", out1)
    assert p.returncode == 2 and "same file as an input" in p.stderr

    # 2) output file is a symlink to an unrelated victim file (no write-through-links)
    victim = tmp_path / "victim.txt"
    victim.write_text("keep")
    out2 = tmp_path / "o_sym"
    out2.mkdir()
    (out2 / "bake_report.json").symlink_to(victim)
    p = run_cli("--high", high, "--low", low, "--out", out2)
    assert p.returncode == 2 and "symlink" in p.stderr and victim.read_text() == "keep"

    # 3) output file path is an existing directory
    out3 = tmp_path / "o_dir"
    (out3 / "basecolor.png").mkdir(parents=True)
    p = run_cli("--high", high, "--low", low, "--out", out3)
    assert p.returncode == 2 and "directory" in p.stderr

    # 4) --out itself is a dangling symlink or a symlink to an existing directory (no write-through)
    dangling = tmp_path / "dangling_out"
    dangling.symlink_to(tmp_path / "does_not_exist")
    p = run_cli("--high", high, "--low", low, "--out", dangling)
    assert p.returncode == 2 and "symlink" in p.stderr

    real_dir = tmp_path / "real_out_dir"
    real_dir.mkdir()
    sym_dir = tmp_path / "sym_out_dir"
    sym_dir.symlink_to(real_dir)
    p = run_cli("--high", high, "--low", low, "--out", sym_dir)
    assert p.returncode == 2 and "symlink" in p.stderr and list(real_dir.iterdir()) == []

    # 5) --out collides with an external texture referenced by --high (e.g. OBJ map_Kd basecolor.png)
    obj_dir = tmp_path / "obj_high"
    obj_dir.mkdir()
    (obj_dir / "basecolor.png").write_bytes(_png_bytes())
    h_obj = write_obj(obj_dir / "h.obj", mtl_texture="basecolor.png")
    p = run_cli("--high", h_obj, "--low", low, "--out", obj_dir)
    assert p.returncode == 2 and "same file as an input" in p.stderr

    # 6) output file path is a FIFO (named pipe) -> refused without opening/blocking
    out4 = tmp_path / "o_fifo"
    out4.mkdir()
    os.mkfifo(out4 / "basecolor.png")
    p = run_cli("--high", high, "--low", low, "--out", out4)
    assert p.returncode == 2 and "not a regular file" in p.stderr

    # 7) input path (--high or --low) is a FIFO -> refused without opening/blocking
    in_fifo = tmp_path / "in.glb"
    os.mkfifo(in_fifo)
    out5 = tmp_path / "o_in_fifo"
    _assert_refused(run_cli("--high", in_fifo, "--low", low, "--out", out5), "not a regular file", out5)
    _assert_refused(run_cli("--high", high, "--low", in_fifo, "--out", out5), "not a regular file", out5)

    # 8) output file path is a dangling symlink or a symlink loop -> refused cleanly (exit 2, one line)
    out6 = tmp_path / "o_dang"
    out6.mkdir()
    (out6 / "normal.png").symlink_to(tmp_path / "nonexistent_target.png")
    p = run_cli("--high", high, "--low", low, "--out", out6)
    assert p.returncode == 2 and "symlink" in p.stderr and len(p.stderr.strip().splitlines()) == 1

    out7 = tmp_path / "o_loop"
    out7.mkdir()
    (out7 / "basecolor.png").symlink_to(out7 / "loop_b.png")
    (out7 / "loop_b.png").symlink_to(out7 / "basecolor.png")
    p = run_cli("--high", high, "--low", low, "--out", out7)
    assert p.returncode == 2 and "symlink" in p.stderr and len(p.stderr.strip().splitlines()) == 1


def test_refuse_high_with_vertex_colors_and_no_uvs(models, tmp_path):
    """High mesh with COLOR_0 vertex colours and no TEXCOORD_0 / baseColorTexture is cleanly refused."""
    _, low, out = models
    verts = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
    cols = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0)]
    idx = [0, 1, 2, 0, 2, 3]
    blob = b"".join(struct.pack("<3f", *v) for v in verts)
    c_off = len(blob)
    blob += b"".join(struct.pack("<3f", *c) for c in cols)
    i_off = len(blob)
    blob += struct.pack("<6H", *idx)
    while len(blob) % 4:
        blob += b"\0"
    doc = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "COLOR_0": 1}, "indices": 2}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
            {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5123, "count": 6, "type": "SCALAR"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": c_off},
            {"buffer": 0, "byteOffset": c_off, "byteLength": i_off - c_off},
            {"buffer": 0, "byteOffset": i_off, "byteLength": len(idx) * 2},
        ],
        "buffers": [{"byteLength": len(blob)}],
    }
    js = json.dumps(doc).encode()
    while len(js) % 4:
        js += b" "
    vcol = tmp_path / "vcol.glb"
    vcol.write_bytes(b"glTF" + struct.pack("<II", 2, 28 + len(js) + len(blob))
                     + struct.pack("<II", len(js), 0x4E4F534A) + js
                     + struct.pack("<II", len(blob), 0x004E4942) + blob)
    _assert_refused(run_cli("--high", vcol, "--low", low, "--out", out), "no base-colour texture", out)


def test_refuse_partial_uv_nan_uv_and_malformed_gltf_cli(models, tmp_path):
    high, _, out = models
    part = write_glb(tmp_path / "part.glb", texture=False, missing_uv_prim=True)
    _assert_refused(run_cli("--high", high, "--low", part, "--out", out), "no UVs", out)

    nan_obj = tmp_path / "nan.obj"
    nan_obj.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0.5 0.5\nvt nan 0.0\nvt 0 0\nf 1/1 2/2 3/3\n")
    _assert_refused(run_cli("--high", high, "--low", nan_obj, "--out", out), "non-finite", out)

    bad_list = tmp_path / "list.gltf"
    bad_list.write_text("[1, 2, 3]")
    _assert_refused(run_cli("--high", high, "--low", bad_list, "--out", out), "JSON object", out)

    null_pbr = tmp_path / "nullpbr.gltf"
    null_pbr.write_text(json.dumps({
        "asset": {"version": "2.0"}, "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 0}]}],
        "materials": [{"pbrMetallicRoughness": None}],
    }))
    _assert_refused(run_cli("--high", null_pbr, "--low", models[1], "--out", out), "no base-colour texture", out)


@pytest.mark.parametrize("flags,needle", [
    (["--size", "8"], "--size"),
    (["--size", "16385"], "--size"),
    (["--tile-px", "100"], "--tile-px"),
    (["--tile-px", "4097"], "--tile-px"),
    (["--size", "100000"], "--size"),
    (["--margin-px", "-1"], "--margin-px"),
    (["--margin-px", "9999"], "--margin-px"),
    (["--samples", "0"], "--samples"),
    (["--samples", "4097"], "--samples"),
    (["--maps", "basecolor,roughness"], "unknown map"),
    (["--maps", "ao,ao"], "twice"),
    (["--maps", ","], "empty"),
    (["--cage", "0"], "--cage"),
    (["--cage", "-1"], "--cage"),
    (["--cage", "nan"], "--cage"),
    (["--cage", "inf"], "--cage"),
    (["--cage=-inf"], "--cage"),
    (["--cage", "wide"], "--cage"),
])
def test_refuse_bad_numbers_and_maps(models, flags, needle):
    high, low, out = models
    _assert_refused(run_cli("--high", high, "--low", low, "--out", out, *flags), needle, out)


@pytest.mark.parametrize("size", [4096, 8192, 16384])
def test_validate_accepts_sizes_up_to_16384_no_4096_cap(models, size):
    # FYM-B2m: the 4096 cap of the stop-gap is gone; memory is bounded by --tile-px, not by --size
    high, low, out = models
    v = bake.validate(_ns(high=str(high), low=str(low), out=str(out), size=size))
    assert v["maps"] == ["basecolor", "normal", "ao", "metalrough", "emission"] and not out.exists()
    assert bake.MAX_SIZE == 16384


def test_heavy_line_is_printed_and_the_run_proceeds(models, monkeypatch, capsys):
    high, low, out = models
    fake = high.parent / "fake_blender.sh"
    fake.write_text("#!/bin/sh\nexit 3\n")
    fake.chmod(0o755)
    monkeypatch.setenv("BLENDER_BIN", str(fake))
    orig = bake.blender_command
    monkeypatch.setattr(bake, "blender_command", lambda jf, use_lease=None, timeout_s=bake.TIMEOUT_S: orig(jf, False, timeout_s))
    monkeypatch.setattr(bake.bake_mem, "HEAVY_GB", 0.0001)
    rc = bake.main(["--high", str(high), "--low", str(low), "--out", str(out), "--size", "256"])
    err = capsys.readouterr().err.splitlines()
    assert rc == 1  # the fake Blender fails: the point is that the run went on after the heavy line
    assert err[0].startswith("heavy: expect about ") and "GB" in err[0]
    assert any("Blender failed" in l for l in err[1:])


def test_refuse_missing_and_wrong_extension(models, tmp_path):
    high, low, out = models
    _assert_refused(run_cli("--high", tmp_path / "nope.glb", "--low", low, "--out", out), "not a regular file", out)
    _assert_refused(run_cli("--high", high, "--low", tmp_path / "nope_low.glb", "--out", out), "not a regular file", out)
    ply = tmp_path / "m.ply"
    ply.write_text("ply")
    _assert_refused(run_cli("--high", high, "--low", ply, "--out", out), "--low 'm.ply': unsupported extension", out)
    with pytest.raises(model_probe.ProbeError, match="unsupported extension"):
        model_probe.probe(ply)
    _assert_refused(run_cli("--high", tmp_path, "--low", low, "--out", out), "not a regular file", out)


def test_refuse_out_is_a_file(models, tmp_path):
    high, low, _ = models
    f = tmp_path / "afile"
    f.write_text("x")
    p = run_cli("--high", high, "--low", low, "--out", f)
    assert p.returncode == 2 and "not a directory" in p.stderr and f.read_text() == "x"


def test_refuse_unreadable_model_is_one_line(models, tmp_path):
    high, _, out = models
    bad = tmp_path / "bad.glb"
    bad.write_bytes(b"glTF")
    _assert_refused(run_cli("--high", high, "--low", bad, "--out", out), "bad.glb", out)


# ------------------------------------------------------------------ accepted inputs reach the Blender step
def _ns(**kw):
    ns = bake.build_parser().parse_args(["--high", "h", "--low", "l", "--out", "o"])
    for k, v in kw.items():
        setattr(ns, k, v)
    return ns


def test_validate_accepts_good_inputs(models):
    high, low, out = models
    v = bake.validate(_ns(high=str(high), low=str(low), out=str(out)))
    assert v["maps"] == ["basecolor", "normal", "ao", "metalrough", "emission"] and v["cage"] == "auto" and not v["unwrap_applied"]
    assert not out.exists()


def test_validate_uv_on_the_boundary_is_ok(models, tmp_path):
    high, _, out = models
    low = write_obj(tmp_path / "edge.obj", uv_max=1.0)
    assert bake.validate(_ns(high=str(high), low=str(low), out=str(out)))["low_probe"]["has_uv"]


def test_unwrap_smart_only_when_low_has_no_uv(models, tmp_path):
    high, low, out = models
    nouv = write_glb(tmp_path / "nouv.glb", uv=False, texture=False)
    assert bake.validate(_ns(high=str(high), low=str(nouv), out=str(out), unwrap="smart"))["unwrap_applied"]
    # low already has UVs: the flag is a no-op (documented), never a re-unwrap
    assert not bake.validate(_ns(high=str(high), low=str(low), out=str(out), unwrap="smart"))["unwrap_applied"]
    # UVs outside [0,1] are still refused with --unwrap smart: it is not a repair option
    big = write_glb(tmp_path / "big.glb", uv_scale=2.0, texture=False)
    with pytest.raises(bake.Refusal) as exc:
        bake.validate(_ns(high=str(high), low=str(big), out=str(out), unwrap="smart"))
    msg = str(exc.value)
    assert "outside [0, 1]" in msg and "fymesher uv" in msg and "--unwrap smart" in msg, msg


def test_unwrap_help_mentions_fymesher_uv():
    help_text = " ".join(bake.build_parser().format_help().split())
    idx = help_text.rindex("--unwrap")
    snippet = help_text[idx:idx + 320]
    assert "fymesher uv" in snippet and "outside [0, 1]" in snippet, snippet


def test_paths_are_data_not_code(models, tmp_path):
    """A hostile file name travels in the JSON job file only; the Blender script is a fixed file."""
    high, low, _ = models
    odd = tmp_path / "a'; import os; os.system('x') #.glb"
    shutil.copy(high, odd)
    v = bake.validate(_ns(high=str(odd), low=str(low), out=str(tmp_path / "o")))
    cmd = bake.blender_command(tmp_path / "job.json", use_lease=False)
    assert str(odd) not in " ".join(cmd) and cmd[cmd.index("-P") + 1].endswith("_blender_bake.py")
    assert v["high"].name == odd.name
    assert "-c" not in cmd and "--python-expr" not in cmd


def test_blender_command_uses_lease_and_kill_timeout():
    cmd = bake.blender_command(Path("/x/job.json"), use_lease=True)
    assert cmd[:4] == ["orch-res", "run", "blender", "--"]
    assert cmd[4:8] == ["timeout", "-s", "KILL", "900"]
    assert bake.blender_command(Path("/x/job.json"), use_lease=False, timeout_s=4000)[3] == "4000"
    assert "--factory-startup" in cmd and "-b" in cmd and cmd[-2:] == ["--", "/x/job.json"]


def test_missing_blender_is_one_line_and_writes_nothing(models, monkeypatch, capsys):
    high, low, out = models
    monkeypatch.setenv("BLENDER_BIN", "/nonexistent/blender")
    monkeypatch.setattr(bake.shutil, "which", lambda n: None)
    rc = bake.main(["--high", str(high), "--low", str(low), "--out", str(out)])
    err = capsys.readouterr().err.strip().splitlines()
    assert rc == 1 and len(err) == 1 and "blender" in err[0]
    assert not out.exists()


# Fake Blender that owns one `sleep` and only waits for it. It outlives SIGTERM so that it can reap the sleep, and it
# NEVER signals the sleep itself: if bake.py forgets to kill the sleep, the sleep stays alive and the test sees it.
# The handler is a Python function, not SIG_IGN, because an ignored signal would be inherited by the sleep.
_OWNING_BLENDER = """\
import json, os, signal, subprocess, sys
pid_file, term_file, reaped_file = sys.argv[1:4]
signal.signal(signal.SIGTERM, lambda *_: open(term_file, "w").close())
child = subprocess.Popen(["sleep", "60"])
with open(pid_file + ".part", "w") as f:
    f.write(str(child.pid))
os.replace(pid_file + ".part", pid_file)
returncode = child.wait()
try:
    os.waitpid(-1, os.WNOHANG)
    echild = False
except ChildProcessError:
    echild = True
with open(reaped_file, "w") as f:
    json.dump({"returncode": returncode, "echild": echild}, f)
"""


def _write_owning_blender(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    """Write the fake Blender; return (executable, pid file, SIGTERM-received marker, reaped marker)."""
    pid_file, term_file, reaped_file = (tmp_path / n for n in ("child.pid", "owner.term", "child.reaped"))
    source = tmp_path / "owning_blender.py"
    source.write_text(_OWNING_BLENDER)
    argv = [sys.executable, "-I", "-B", str(source), str(pid_file), str(term_file), str(reaped_file)]
    fake = tmp_path / "slow_blender.sh"
    fake.write_text(f"#!/bin/sh\nexec {shlex.join(argv)}\n")
    fake.chmod(0o755)
    return fake, pid_file, term_file, reaped_file


def _wait_for_file(path: Path, what: str) -> None:
    deadline = time.monotonic() + 10.0
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert path.exists(), what


def _proc_identity(pid: int) -> tuple[str, int] | None:
    """(state, start time) of `pid`, None if it is gone. Deliberately independent of bake._pid_alive."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b")", 1)[1].split()
        return fields[0].decode(), int(fields[19])
    except (FileNotFoundError, ProcessLookupError):
        if Path("/proc/self/stat").exists():
            return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return None
    return "?", 0


def _still_running(pid: int, start: int) -> bool:
    """True if the process first seen with `start` still runs (not a zombie, and the PID was not reused)."""
    now = _proc_identity(pid)
    return now is not None and now[0] != "Z" and now[1] == start


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP], ids=["term", "hup"])
def test_sigterm_mid_bake_kills_child_tree_and_leaves_no_partial_files(models, tmp_path, monkeypatch, sig):
    """Sending SIGTERM mid-bake must terminate the entire child process group (no stray Blender/children),
    clean up the staging dir, and leave no output directory or partial files."""
    high, low, _ = models
    out = tmp_path / "sig_out"
    stage_parent = tmp_path / "sig_tmp"
    stage_parent.mkdir()
    # Spawn a grandchild process (simulating orch-res -> timeout -> blender) and record its PID.
    fake, pid_file, _, reaped_file = _write_owning_blender(tmp_path)
    env = os.environ.copy()
    env["BLENDER_BIN"] = str(fake)
    env["TMPDIR"] = str(stage_parent)
    # Strip any PATH directory containing orch-res so this fake-blender unit test never blocks on
    # or acquires the real machine-wide blender lease; timeout still creates a nested process group.
    env["PATH"] = os.pathsep.join(
        d for d in env.get("PATH", "").split(os.pathsep) if not (Path(d) / "orch-res").exists()
    )
    survivors = tag_children(monkeypatch, tmp_path)
    env["FYM_TEST_TAG"] = str(tmp_path)
    proc = subprocess.Popen(
        [sys.executable, str(BAKE_PY), "--high", str(high), "--low", str(low), "--out", str(out), "--size", "64"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, stdin=subprocess.DEVNULL, env=env,
        preexec_fn=lambda: signal.signal(signal.SIGHUP, signal.SIG_DFL),  # also under nohup
    )
    try:
        _wait_for_file(pid_file, "fake blender never started")
        grandchild_pid = int(pid_file.read_text())
        before = _proc_identity(grandchild_pid)
        assert before is not None and before[0] != "Z", f"grandchild not running before SIGTERM: {before}"
        proc.send_signal(sig)
        try:
            proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    # Give the OS a brief moment to finish the killed child group. A zombie is dead: bake.py did kill it.
    after = _proc_identity(grandchild_pid)
    alive = _still_running(grandchild_pid, before[1])
    for _ in range(30):
        if not alive:
            break
        time.sleep(0.05)
        alive = _still_running(grandchild_pid, before[1])
    left = survivors()  # counted before the emergency kills below
    if alive:
        try:
            os.kill(grandchild_pid, signal.SIGKILL)
        except OSError:
            pass
    kill_all(left)
    assert left == [], f"{len(left)} processes survived signal {sig}: {left}"
    assert not alive, f"stray grandchild process {grandchild_pid} survived SIGTERM: before={before} after={after}"
    assert proc.returncode == 128 + sig
    # Its owner reaped it, saw bake.py's SIGTERM as the cause of death, and had no other child left.
    assert reaped_file.exists(), f"grandchild was killed but not reaped by its owner: after={after}"
    assert json.loads(reaped_file.read_text()) == {"returncode": -signal.SIGTERM, "echild": True}
    assert not out.exists(), f"signal {sig} left partial output directory"
    assert list(stage_parent.iterdir()) == [], f"signal {sig} leaked staging dir: {list(stage_parent.iterdir())}"


def test_owning_fake_blender_does_not_kill_its_sleep(tmp_path):
    """Control for the test above: a SIGTERM that reaches only the owner must leave the sleep alive and visible."""
    fake, pid_file, term_file, reaped_file = _write_owning_blender(tmp_path)
    owner = subprocess.Popen([str(fake)], stdin=subprocess.DEVNULL)
    pid = start = None
    try:
        _wait_for_file(pid_file, "fake blender never started")
        pid = int(pid_file.read_text())
        before = _proc_identity(pid)
        assert before is not None and before[0] != "Z"
        start = before[1]
        owner.send_signal(signal.SIGTERM)
        _wait_for_file(term_file, "owner never received SIGTERM")
        assert _still_running(pid, start), "the fixture killed its own child; it would hide a missed kill"
        assert owner.poll() is None and not reaped_file.exists()
        os.kill(pid, signal.SIGTERM)
        assert owner.wait(timeout=10) == 0
        assert json.loads(reaped_file.read_text()) == {"returncode": -signal.SIGTERM, "echild": True}
        assert not _still_running(pid, start)
    finally:
        if owner.poll() is None:
            if start is not None and _still_running(pid, start):
                os.kill(pid, signal.SIGKILL)
            try:
                owner.wait(timeout=5)
            except subprocess.TimeoutExpired:
                owner.kill()
                owner.wait()


def _reap(*procs: subprocess.Popen) -> None:
    for p in procs:
        if p.poll() is None:
            p.kill()
        p.wait()
        if p.stdout is not None:
            p.stdout.close()


def test_pid_alive_running_zombie_and_reaped_child():
    child = subprocess.Popen(["sleep", "60"])
    try:
        assert bake._pid_alive(child.pid)
        os.kill(child.pid, signal.SIGKILL)
        os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT)  # wait for its death without reaping it
        os.kill(child.pid, 0)  # the plain probe still succeeds on the zombie
        assert _proc_identity(child.pid)[0] == "Z"
        assert not bake._pid_alive(child.pid)
        child.wait()
        assert not bake._pid_alive(child.pid)
    finally:
        _reap(child)


def _record_signals(monkeypatch) -> list[int]:
    """Let every signal through, and record those that are not the liveness probe (0)."""
    sent: list[int] = []
    for name in ("kill", "killpg"):
        def send(pid, sig, _real=getattr(os, name)):
            if sig:
                sent.append(sig)
            return _real(pid, sig)
        monkeypatch.setattr(bake.os, name, send)
    return sent


def test_kill_proc_group_treats_unreaped_descendant_as_dead(monkeypatch):
    """A descendant that died from SIGTERM but is not reaped yet must not cause the 2 s wait and the SIGKILL round."""
    root = subprocess.Popen(["sleep", "60"], start_new_session=True)
    other = subprocess.Popen(["sleep", "60"], start_new_session=True)  # stays our zombie: nothing here reaps it
    try:
        monkeypatch.setattr(bake, "_descendant_pids", lambda pid: [pid, other.pid])
        sent = _record_signals(monkeypatch)
        bake._kill_proc_group(root)
        assert signal.SIGTERM in sent and signal.SIGKILL not in sent
        assert root.returncode == -signal.SIGTERM
        assert _proc_identity(other.pid)[0] == "Z"
        assert other.wait(timeout=5) == -signal.SIGTERM
    finally:
        _reap(root, other)


def test_kill_proc_group_escalates_on_live_descendant(monkeypatch):
    root = subprocess.Popen(["sleep", "60"], start_new_session=True)
    code = ("import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "print('ready', flush=True); time.sleep(60)")
    other = subprocess.Popen([sys.executable, "-I", "-c", code], start_new_session=True,
                             stdout=subprocess.PIPE, text=True)
    try:
        assert other.stdout.readline() == "ready\n"
        monkeypatch.setattr(bake, "_descendant_pids", lambda pid: [pid, other.pid])
        sent = _record_signals(monkeypatch)
        bake._kill_proc_group(root)
        assert signal.SIGKILL in sent
        assert other.wait(timeout=5) == -signal.SIGKILL
    finally:
        _reap(root, other)


def _stat(state: str, threads: int = 1) -> bytes:
    return f"7 (a) b) {state} {'1 ' * 16}{threads} 0 99\n".encode()


@pytest.mark.parametrize("platform,stat,probe_error,alive", [
    ("linux", _stat("S"), PermissionError, True),  # the state decides, not the probe
    ("linux", _stat("R"), PermissionError, True),
    ("linux", _stat("D"), PermissionError, True),
    ("linux", _stat("Z"), None, False),
    ("linux", _stat("Z", threads=2), None, True),  # main thread gone, another one still runs
    ("linux", b"garbage", None, True),
    ("linux", b"garbage", ProcessLookupError, False),
    ("linux", _stat("?"), None, True),
    ("linux", PermissionError(), None, True),
    ("linux", FileNotFoundError(), ProcessLookupError, False),
    ("darwin", _stat("Z"), None, True),  # /proc is not consulted
    ("darwin", _stat("S"), ProcessLookupError, False),
    ("darwin", _stat("S"), PermissionError, False),
])
def test_pid_alive_state_and_fallback(monkeypatch, platform, stat, probe_error, alive):
    def read_bytes():
        if isinstance(stat, Exception):
            raise stat
        return stat

    def probe(_pid, sig):
        assert sig == 0
        if probe_error is not None:
            raise probe_error

    with monkeypatch.context() as m:
        m.setattr(bake, "Path", lambda _p: SimpleNamespace(read_bytes=read_bytes))
        m.setattr(bake.sys, "platform", platform)
        m.setattr(bake.os, "kill", probe)
        result = bake._pid_alive(7)
    assert result is alive


# ------------------------------------------------------------------ cleanup after the child itself has exited (FIX132)
linux_only = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs /proc and a child subreaper")

# The process that outlives its parents. Modes: group = same process group; ignore = also ignores SIGTERM;
# session = own session; scrubbed = own session and no owner token, so nobody can prove whose it is.
_WITNESS = """\
import os, signal, sys, time
mode, pid_file, leaders = sys.argv[1:4]
if mode == "ignore":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
with open(pid_file + ".part", "w") as f:
    f.write(f"{os.getpid()} {leaders}")
os.replace(pid_file + ".part", pid_file)
time.sleep(60)
"""
# Fake CLI / Blender: starts the witness (which inherits stdout and stderr) and exits 0 while it runs.
_EXITING_TOOL = """\
import os, subprocess, sys, time
mode, pid_file, witness = sys.argv[1:4]
apart = mode in ("session", "scrubbed")
subprocess.Popen([sys.executable, "-I", "-B", witness, mode, pid_file, f"{os.getpid()} {os.getppid()}"],
                 start_new_session=apart, env={} if mode == "scrubbed" else None)
while not os.path.exists(pid_file):
    time.sleep(0.02)
os._exit(0)
"""
# Runs the tool under test as its only child, adopts the witness when its parents exit, sends SIGTERM to the tool only,
# and records what became of the witness. It reaps the witness only if that is dead. It never kills it, except in mode
# `scrubbed`, after the verdict, where survival is the expected result. A missed cleanup so stays a LIVE process.
_ADOPTER = """\
import ctypes, json, os, signal, subprocess, sys, time
mode, pid_file, result_file = sys.argv[1:4]
if ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER, this process only
    sys.exit("prctl failed")

def stat(pid):
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            fields = f.read().rsplit(b")", 1)[1].split()
        return fields[0].decode(), int(fields[1])
    except (FileNotFoundError, ProcessLookupError):
        return None, None

tool = subprocess.Popen(sys.argv[4:], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
res = {"ready": False}
witness = None
deadline = time.monotonic() + 20
while time.monotonic() < deadline and not res["ready"] and tool.poll() is None:
    time.sleep(0.02)
    if os.path.exists(pid_file):
        with open(pid_file) as f:
            witness, *leaders = map(int, f.read().split())  # the fake, and the `timeout` around it if there is one
        res["ready"] = all(p == tool.pid or stat(p)[0] in (None, "Z") for p in leaders) \\
            and stat(witness) == ("S", os.getpid())
t0 = time.monotonic()
tool.send_signal(signal.SIGTERM)
try:
    _, res["stderr"] = tool.communicate(timeout=20)
except subprocess.TimeoutExpired:
    tool.kill()
    tool.wait()
res.update(rc=tool.returncode, secs=time.monotonic() - t0, witness=None)
if witness is not None:
    done = None
    deadline = time.monotonic() + 1
    while done is None and time.monotonic() < deadline:
        done = os.waitid(os.P_PID, witness, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        time.sleep(0.02)
    res["witness"] = "alive" if done is None else -done.si_status
    if done is None and mode == "scrubbed":
        os.kill(witness, signal.SIGKILL)  # still our unreaped child, so the PID is certain
        os.waitpid(witness, 0)
    elif done is not None:
        os.waitpid(witness, 0)
try:
    os.waitpid(-1, os.WNOHANG)
    res["echild"] = False
except ChildProcessError:
    res["echild"] = True
with open(result_file, "w") as f:
    json.dump(res, f)
"""


def write_exiting_tool(tmp_path: Path, mode: str) -> tuple[Path, Path]:
    """Write a fake CLI / Blender that exits 0 and leaves a process running; return (executable, pid file)."""
    pid_file, witness, source = tmp_path / "witness.pid", tmp_path / "witness.py", tmp_path / "exiting_tool.py"
    witness.write_text(_WITNESS)
    source.write_text(_EXITING_TOOL)
    argv = [sys.executable, "-I", "-B", str(source), mode, str(pid_file), str(witness)]
    fake = tmp_path / "exiting_tool"
    fake.write_text(f"#!/bin/sh\nexec {shlex.join(argv)}\n")
    fake.chmod(0o755)
    return fake, pid_file


def cancel_after_leader_exit(tmp_path: Path, mode: str, pid_file: Path, cmd: list[str], env: dict | None = None) -> dict:
    """Run `cmd` under the adopter, SIGTERM it once only the witness is left, and return what the adopter recorded."""
    source, result = tmp_path / "adopter.py", tmp_path / "adopter.json"
    source.write_text(_ADOPTER)
    r = subprocess.run([sys.executable, "-I", "-B", str(source), mode, str(pid_file), str(result), *cmd],
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                       timeout=60, env=env)
    assert result.is_file(), r.stderr
    res = json.loads(result.read_text())
    assert res["ready"], f"the leader did not exit before its child: {res}"
    return res


def _no_lease_env(**extra: str) -> dict:
    env = {**os.environ, **extra}
    env["PATH"] = os.pathsep.join(d for d in env.get("PATH", "").split(os.pathsep) if not (Path(d) / "orch-res").exists())
    return env


@linux_only
@pytest.mark.parametrize("mode,died_from", [("group", signal.SIGTERM), ("ignore", signal.SIGKILL),
                                            ("session", signal.SIGTERM)])
def test_sigterm_after_blender_exited_kills_what_it_left_running(models, tmp_path, mode, died_from):
    """`timeout` and Blender are gone, a process they started holds the pipes: SIGTERM must still end that process."""
    high, low, _ = models
    out, stage_parent = tmp_path / "sig_out", tmp_path / "sig_tmp"
    stage_parent.mkdir()
    fake, pid_file = write_exiting_tool(tmp_path, mode)
    res = cancel_after_leader_exit(
        tmp_path, mode, pid_file,
        [sys.executable, str(BAKE_PY), "--high", str(high), "--low", str(low), "--out", str(out), "--size", "64"],
        env=_no_lease_env(BLENDER_BIN=str(fake), TMPDIR=str(stage_parent)))
    assert res["witness"] == -died_from and res["echild"], res
    assert res["rc"] == 128 + signal.SIGTERM and "could not confirm" not in res["stderr"], res
    assert res["secs"] < 9, res
    assert not out.exists() and list(stage_parent.iterdir()) == []


# Starts the exiting tool with no pipes and reaps it, so its PID is free again before the cleanup runs.
_REAPING_TOOL = """\
import signal, subprocess, sys, time
sys.path.insert(0, sys.argv[1])
import bake
got = []
signal.signal(signal.SIGTERM, lambda *_: got.append(1))
null = subprocess.DEVNULL
proc = bake.fym_process.spawn(sys.argv[2:], stdin=null, stdout=null, stderr=null)
assert proc.wait() == 0
while not got:
    time.sleep(0.02)
sys.exit(0 if bake._kill_proc_group(proc) else 1)
"""


@linux_only
@pytest.mark.parametrize("mode", ["group", "session"])
def test_cleanup_finds_children_of_an_already_reaped_leader(tmp_path, mode):
    fake, pid_file = write_exiting_tool(tmp_path, mode)
    source = tmp_path / "reaping_tool.py"
    source.write_text(_REAPING_TOOL)
    res = cancel_after_leader_exit(tmp_path, mode, pid_file,
                                   [sys.executable, "-B", str(source), str(HERE), "timeout", "60", str(fake)])
    assert res["witness"] == -signal.SIGTERM and res["echild"] and res["rc"] == 0, res


@linux_only
@pytest.mark.parametrize("why", ["reaped", "not_our_child", "no_token"])
def test_cleanup_never_signals_a_reused_pid(monkeypatch, why):
    """The recorded PID / group now belongs to a foreign process: nothing at all may be sent to it."""
    foreign = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        start = _proc_identity(foreign.pid)[1]
        stale = SimpleNamespace(pid=foreign.pid, returncode=None if why == "not_our_child" else 0, stdout=None,
                                stderr=None, wait=lambda timeout=None: 0)
        if why != "no_token":
            stale.fym_owner = "0" * 32
        sent = _record_signals(monkeypatch)
        with monkeypatch.context() as m:
            if why == "not_our_child":
                def waitid(*_):
                    raise ChildProcessError
                m.setattr(bake.os, "waitid", waitid)
            clean = bake._kill_proc_group(stale)
        assert sent == [] and _still_running(foreign.pid, start)
        assert clean is (why != "no_token")  # without a token nothing is known, so it must not claim success
    finally:
        _reap(foreign)


@linux_only
def test_cleanup_spares_the_callers_group_and_foreign_tokens():
    """Bystanders: one in the caller's own process group, one started by another `spawn` (another token)."""
    root = bake.fym_process.spawn(["sleep", "60"])
    sibling = subprocess.Popen(["sleep", "60"])
    other = bake.fym_process.spawn(["sleep", "60"])
    try:
        starts = {p.pid: _proc_identity(p.pid)[1] for p in (sibling, other)}
        assert bake._kill_proc_group(root)
        assert root.returncode == -signal.SIGTERM
        assert all(_still_running(pid, start) for pid, start in starts.items())
    finally:
        _reap(root, sibling, other)


@linux_only
def test_cleanup_without_pidfd_leaves_unpinned_pids_alone_and_says_so(monkeypatch):
    root = bake.fym_process.spawn(["sleep", "60"])
    other = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        start = _proc_identity(other.pid)[1]
        monkeypatch.setattr(bake.fym_process, "_pidfd_calls", lambda: None)
        assert not bake.fym_process.terminate(root, lambda pid: [pid, other.pid], bake._pid_alive, 0.3, 0.3)
        assert root.returncode == -signal.SIGTERM  # its own group is certain while it is not reaped
        assert _still_running(other.pid, start)
    finally:
        _reap(root, other)


@linux_only
def test_sigterm_while_blender_is_being_started_is_not_lost(models, tmp_path, monkeypatch):
    """The signal lands inside `spawn`, when run() has no handle of the running child yet."""
    high, low, out = models
    fake, pid_file, _, reaped_file = _write_owning_blender(tmp_path)
    for key, value in _no_lease_env(BLENDER_BIN=str(fake)).items():
        monkeypatch.setenv(key, value)
    real, procs = bake.fym_process.spawn, []

    def spawn(cmd, **kw):
        procs.append(real(cmd, **kw))
        _wait_for_file(pid_file, "fake blender never started")
        os.kill(os.getpid(), signal.SIGTERM)
        return procs[0]

    monkeypatch.setattr(bake.fym_process, "spawn", spawn)
    assert bake.main(["--high", str(high), "--low", str(low), "--out", str(out), "--size", "64"]) == 143
    assert procs[0].returncode is not None
    assert json.loads(reaped_file.read_text()) == {"returncode": -signal.SIGTERM, "echild": True}
    assert not out.exists()


# ------------------------------------------------------------------ real bakes (opt-in)
def _blender_available():
    return shutil.which("orch-res") is not None and shutil.which("blender") is not None


needs_blender = pytest.mark.skipif(not _blender_available(), reason="orch-res or blender is not on PATH")


@pytest.mark.blender
@needs_blender
def test_bake_end_to_end_and_deterministic(tmp_path):
    high = write_glb(tmp_path / "high.glb", grid=4)
    low = write_glb(tmp_path / "low.glb", grid=1, texture=False)
    outs = []
    for k in range(2):
        out = tmp_path / f"o{k}"
        p = run_cli_blender("--high", high, "--low", low, "--out", out, "--size", "64", "--margin-px", "4", "--samples", "4")
        assert p.returncode == 0, p.stderr
        outs.append(out)
    rep = json.loads((outs[0] / "bake_report.json").read_text())
    assert rep["schema"] == "fymesher.bake/1"
    assert list(rep["maps"]) == ["basecolor", "normal", "ao", "metalrough", "emission"]
    # FYM-B4: the test material has constant metallic / roughness (glTF defaults 1 / 1) and no emission: factors only
    assert rep["maps"]["metalrough"]["file"] is None and rep["maps"]["metalrough"]["factor"] == {"metallic": 1.0,
                                                                                                "roughness": 1.0}
    assert rep["maps"]["emission"]["file"] is None and rep["maps"]["emission"]["factor"] is None
    assert rep["maps"]["basecolor"]["coverage_pct"] > 95.0
    assert rep["cage"]["mode"] == "auto" and rep["blender_version"] and rep["command"]
    assert len(rep["inputs"]["high"]["sha256"]) == 64
    for name in ("basecolor.png", "normal.png", "ao.png", "low_baked.glb"):
        assert (outs[0] / name).stat().st_size > 0
    for name in ("basecolor.png", "normal.png", "ao.png"):
        assert (outs[0] / name).read_bytes() == (outs[1] / name).read_bytes(), name
    # the baked colour is the source texture's red (200, 40, 40): a DIFFUSE-pass bake would also give this on a
    # non-metal, so the test model's material is the glTF default (metallic factor 1) that exposes the difference
    px = _png_pixel(outs[0] / "basecolor.png", 32, 32)
    assert all(abs(a - b) <= 3 for a, b in zip(px, (200, 40, 40))), px
    assert model_probe.probe(outs[0] / "low_baked.glb")["base_color_texture"]


@pytest.mark.blender
@needs_blender
def test_bake_unwrap_smart_fallback(tmp_path):
    high = write_glb(tmp_path / "high.glb", grid=4)
    low = write_glb(tmp_path / "low.glb", grid=1, uv=False, texture=False)
    out = tmp_path / "o"
    p = run_cli_blender("--high", high, "--low", low, "--out", out, "--size", "64", "--samples", "2", "--maps", "basecolor",
                        "--unwrap", "smart")
    assert p.returncode == 0, p.stderr
    rep = json.loads((out / "bake_report.json").read_text())
    assert rep["unwrap"] == {"requested": "smart", "applied": True}
    assert list(rep["maps"]) == ["basecolor"] and not (out / "normal.png").exists()


@pytest.mark.blender
@needs_blender
def test_bake_gutter_propagates_border_colours(tmp_path):
    """Low UV island occupies [0.25, 0.75]^2; high texture is left-half red, right-half blue (mean = purple).
    With --margin-px 6, texels 2 px outside the left border must be red and 2 px outside the right border blue
    (disabling dilate turns both into the purple fill mean and sets gutter_texels_added == 0)."""
    half_row = bytes([220, 30, 30]) * 32 + bytes([30, 30, 220]) * 32
    split_png = _png_bytes_from_rows([half_row] * 64, 64, 64)
    high = write_glb(tmp_path / "high.glb", grid=4, uv_scale=0.8, uv_offset=0.1, png_override=split_png)
    low = write_glb(tmp_path / "low.glb", grid=1, uv_scale=0.5, uv_offset=0.25, texture=False)
    out = tmp_path / "o"
    p = run_cli_blender("--high", high, "--low", low, "--out", out, "--size", "64", "--margin-px", "6",
                        "--samples", "2", "--maps", "basecolor")
    assert p.returncode == 0, p.stderr
    rep = json.loads((out / "bake_report.json").read_text())
    assert rep["maps"]["basecolor"]["gutter_texels_added"] > 500
    # Island covers x in [16..47], y in [16..47]; check 2 px outside left (x=14) and right (x=49)
    left_g = _png_pixel(out / "basecolor.png", 14, 32)
    right_g = _png_pixel(out / "basecolor.png", 49, 32)
    assert left_g[0] > 180 and left_g[2] < 60, f"left gutter lost red: {left_g}"
    assert right_g[2] > 180 and right_g[0] < 60, f"right gutter lost blue: {right_g}"


@pytest.mark.blender
@needs_blender
def test_bake_instanced_gltf_high(tmp_path):
    """A glTF high model with two nodes sharing one mesh datablock at different transforms must not crash."""
    high = write_glb(tmp_path / "inst.glb", grid=2,
                     nodes_override=[{"mesh": 0, "translation": [0.0, 0.0, 0.0]},
                                     {"mesh": 0, "translation": [2.0, 0.0, 0.0]}])
    low = write_glb(tmp_path / "low.glb", grid=1, texture=False)
    out = tmp_path / "o"
    p = run_cli_blender("--high", high, "--low", low, "--out", out, "--size", "64", "--samples", "2", "--maps", "basecolor")
    assert p.returncode == 0, p.stderr
    assert json.loads((out / "bake_report.json").read_text())["maps"]["basecolor"]["coverage_pct"] > 95.0


@pytest.mark.blender
@needs_blender
def test_bake_normal_map_analytic_and_composed(tmp_path):
    """Sinusoidal high plane matches OpenGL +Y analytic normals (< 1 deg mean); high normal map composes with tilt."""
    amp = 0.04
    high = write_glb(
        tmp_path / "sin.glb", grid=32, flip_v=True, metallic=0.0, roughness=0.5,
        z_fn=lambda x, y: amp * (math.sin(2 * math.pi * x) + 0.7 * math.sin(2 * math.pi * y + 0.4)),
        norm_fn=lambda x, y: (-amp * 2 * math.pi * math.cos(2 * math.pi * x),
                              -amp * 0.7 * 2 * math.pi * math.cos(2 * math.pi * y + 0.4), 1.0),
    )
    low = write_glb(tmp_path / "low.glb", grid=1, flip_v=True, texture=False, norm_fn=lambda x, y: (0.0, 0.0, 1.0))
    out = tmp_path / "o_sin"
    p = run_cli_blender("--high", high, "--low", low, "--out", out, "--size", "128", "--margin-px", "4",
                        "--samples", "2", "--maps", "basecolor,normal", "--cage", "0.15")
    assert p.returncode == 0, p.stderr
    w, h, rows = _read_png_rgb(out / "normal.png")
    err_gl, err_dx = [], []
    for row_i in range(6, h - 6):
        y = 1.0 - (row_i + 0.5) / h
        r = rows[row_i]
        for col_i in range(6, w - 6):
            x = (col_i + 0.5) / w
            vx = (r[3 * col_i] / 255.0) * 2.0 - 1.0
            vy = (r[3 * col_i + 1] / 255.0) * 2.0 - 1.0
            vz = (r[3 * col_i + 2] / 255.0) * 2.0 - 1.0
            vn = math.sqrt(vx * vx + vy * vy + vz * vz) or 1.0
            vx, vy, vz = vx / vn, vy / vn, vz / vn
            dx = amp * 2 * math.pi * math.cos(2 * math.pi * x)
            dy = amp * 0.7 * 2 * math.pi * math.cos(2 * math.pi * y + 0.4)
            an = math.sqrt(dx * dx + dy * dy + 1.0)
            dot_gl = max(-1.0, min(1.0, (vx * (-dx) + vy * (-dy) + vz) / an))
            dot_dx = max(-1.0, min(1.0, (vx * (-dx) + vy * (+dy) + vz) / an))
            err_gl.append(math.degrees(math.acos(dot_gl)))
            err_dx.append(math.degrees(math.acos(dot_dx)))
    assert sum(err_gl) / len(err_gl) < 1.0, f"OpenGL +Y mean error too high: {sum(err_gl)/len(err_gl):.2f} deg"
    assert sum(err_dx) / len(err_dx) > 10.0, "expected OpenGL +Y convention, not DirectX -Y"

    # Composition: tilted high plane (slope sx=0.25) + constant high normal map (0.15, -0.25, nz)
    sx = 0.25
    nlx, nly = 0.15, -0.25
    nlz = math.sqrt(1.0 - nlx * nlx - nly * nly)
    nm_rgb = (round((nlx * 0.5 + 0.5) * 255), round((nly * 0.5 + 0.5) * 255), round((nlz * 0.5 + 0.5) * 255))
    high_c = write_glb(tmp_path / "tilt_nm.glb", grid=2, flip_v=True, metallic=0.0, roughness=0.5,
                       z_fn=lambda x, y: sx * (x - 0.5), norm_fn=lambda x, y: (-sx, 0.0, 1.0),
                       normal_png=_png_bytes(8, 8, rgb=nm_rgb))
    out_c = tmp_path / "o_comp"
    p = run_cli_blender("--high", high_c, "--low", low, "--out", out_c, "--size", "64", "--margin-px", "4",
                        "--samples", "2", "--maps", "basecolor,normal", "--cage", "0.25")
    assert p.returncode == 0, p.stderr
    px = _png_pixel(out_c / "normal.png", 32, 32)
    bx, by, bz = (px[0] / 255.0) * 2 - 1, (px[1] / 255.0) * 2 - 1, (px[2] / 255.0) * 2 - 1
    bn = math.sqrt(bx * bx + by * by + bz * bz) or 1.0
    bx, by, bz = bx / bn, by / bn, bz / bn
    # Expected composed normal: nlx*T_h + nly*B_h + nlz*N_h
    tn = math.sqrt(1.0 + sx * sx)
    ex = nlx * (1.0 / tn) + nlz * (-sx / tn)
    ey = nly
    ez = nlx * (sx / tn) + nlz * (1.0 / tn)
    en = math.sqrt(ex * ex + ey * ey + ez * ez)
    ang = math.degrees(math.acos(max(-1.0, min(1.0, (bx * ex + by * ey + bz * ez) / en))))
    assert ang < 1.0, f"composed normal error {ang:.2f} deg (got {(bx, by, bz)}, expected {(ex/en, ey/en, ez/en)})"


@pytest.mark.blender
@needs_blender
def test_bake_tiled_matches_untiled_and_is_deterministic(tmp_path):
    """FYM-B2m: 512 px cut into four 256 px Cycles tiles gives the same coverage / gutter bookkeeping and (for the
    noise-free maps) the same pixels as one 512 px call; two tiled runs are byte-identical."""
    half_row = bytes([220, 30, 30]) * 32 + bytes([30, 30, 220]) * 32
    high = write_glb(tmp_path / "high.glb", grid=4, uv_scale=0.8, uv_offset=0.1,
                     png_override=_png_bytes_from_rows([half_row] * 64, 64, 64))
    low = write_glb(tmp_path / "low.glb", grid=1, uv_scale=0.8, uv_offset=0.1, texture=False)
    outs = {}
    for tag, tile in (("whole", "4096"), ("tiled_a", "256"), ("tiled_b", "256")):
        out = tmp_path / tag
        p = run_cli_blender("--high", high, "--low", low, "--out", out, "--size", "512", "--margin-px", "6",
                            "--samples", "2", "--maps", "basecolor,normal", "--tile-px", tile)
        assert p.returncode == 0, p.stderr
        outs[tag] = out
    ra, rb = (json.loads((outs[t] / "bake_report.json").read_text()) for t in ("whole", "tiled_a"))
    assert ra["tile_px"] == 512 and rb["tile_px"] == 256
    for m in ("basecolor", "normal"):
        assert (outs["tiled_a"] / f"{m}.png").read_bytes() == (outs["tiled_b"] / f"{m}.png").read_bytes()
        assert ra["maps"][m]["coverage_pct"] == rb["maps"][m]["coverage_pct"]
        assert ra["maps"][m]["gutter_texels_added"] == rb["maps"][m]["gutter_texels_added"]
    wa = _read_png_rgb(outs["whole"] / "basecolor.png")[2]
    wb = _read_png_rgb(outs["tiled_a"] / "basecolor.png")[2]
    bad = sum(1 for ra_, rb_ in zip(wa, wb) for x, y in zip(ra_, rb_) if abs(x - y) > 24)
    assert bad < 0.002 * 512 * 512 * 3, f"{bad} channel values differ by more than 24 between whole and tiled"


def _write_custom_glb(path: Path, verts, uvs, idx, tex_png: bytes | None = None, norms=None,
                      mat_prims=None, textures_list=None):
    blob = b"".join(struct.pack("<3f", *v) for v in verts)
    views = [{"buffer": 0, "byteOffset": 0, "byteLength": len(blob)}]
    vmin = [min(v[k] for v in verts) for k in range(3)]
    vmax = [max(v[k] for v in verts) for k in range(3)]
    acc = [{"bufferView": 0, "componentType": 5126, "count": len(verts), "type": "VEC3", "min": vmin, "max": vmax}]
    attrs = {"POSITION": 0}
    if uvs is not None:
        off = len(blob)
        blob += b"".join(struct.pack("<2f", *u) for u in uvs)
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(blob) - off})
        acc.append({"bufferView": len(views) - 1, "componentType": 5126, "count": len(uvs), "type": "VEC2"})
        attrs["TEXCOORD_0"] = len(acc) - 1
    if norms is not None:
        off = len(blob)
        blob += b"".join(struct.pack("<3f", *n) for n in norms)
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(blob) - off})
        acc.append({"bufferView": len(views) - 1, "componentType": 5126, "count": len(norms), "type": "VEC3"})
        attrs["NORMAL"] = len(acc) - 1
    prims = []
    if mat_prims is None:
        off = len(blob)
        blob += struct.pack(f"<{len(idx)}I", *idx)
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(idx) * 4})
        acc.append({"bufferView": len(views) - 1, "componentType": 5125, "count": len(idx), "type": "SCALAR"})
        prims.append({"attributes": attrs, "indices": len(acc) - 1, "material": 0})
    else:
        for mat_idx, sub_idx in mat_prims:
            off = len(blob)
            blob += struct.pack(f"<{len(sub_idx)}I", *sub_idx)
            views.append({"buffer": 0, "byteOffset": off, "byteLength": len(sub_idx) * 4})
            acc.append({"bufferView": len(views) - 1, "componentType": 5125, "count": len(sub_idx), "type": "SCALAR"})
            prims.append({"attributes": dict(attrs), "indices": len(acc) - 1, "material": mat_idx})
    while len(blob) % 4:
        blob += b"\0"
    doc = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": prims}], "accessors": acc, "bufferViews": views,
        "buffers": [{"byteLength": 0}],
    }
    if textures_list is not None:
        mats, texs, imgs = [], [], []
        for i, (png_b, met) in enumerate(textures_list):
            off = len(blob)
            blob += png_b
            while len(blob) % 4:
                blob += b"\0"
            views.append({"buffer": 0, "byteOffset": off, "byteLength": len(png_b)})
            imgs.append({"bufferView": len(views) - 1, "mimeType": "image/png"})
            texs.append({"source": i})
            mats.append({"pbrMetallicRoughness": {"baseColorTexture": {"index": i}, "metallicFactor": met, "roughnessFactor": 0.5}})
        doc["materials"], doc["textures"], doc["images"] = mats, texs, imgs
    elif tex_png is not None:
        off = len(blob)
        blob += tex_png
        while len(blob) % 4:
            blob += b"\0"
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(tex_png)})
        doc["materials"] = [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0.0, "roughnessFactor": 0.5}}]
        doc["textures"] = [{"source": 0}]
        doc["images"] = [{"bufferView": len(views) - 1, "mimeType": "image/png"}]
    else:
        doc["materials"] = [{"pbrMetallicRoughness": {}}]
    doc["buffers"][0]["byteLength"] = len(blob)
    js = json.dumps(doc).encode()
    while len(js) % 4:
        js += b" "
    total = 12 + 8 + len(js) + 8 + len(blob)
    path.write_bytes(b"glTF" + struct.pack("<II", 2, total) + struct.pack("<II", len(js), 0x4E4F534A) + js
                     + struct.pack("<II", len(blob), 0x004E4942) + blob)
    return path


@pytest.mark.blender
@needs_blender
def test_bake_tiled_2d_gradient_3tile_and_border_no_seams(tmp_path):
    """2D sinusoidal gradient (varies in BOTH X and Y) catches 1-texel tile offset mutants in X or Y;
    tests a single UV triangle spanning 3 tiles AND an island resting exactly on the u=0.5 tile border."""
    tex_sz = 256
    rows = []
    for y in range(tex_sz):
        v = 1.0 - (y + 0.5) / tex_sz
        row = bytearray(tex_sz * 3)
        for x in range(tex_sz):
            u = (x + 0.5) / tex_sz
            row[3 * x] = int(round(128 + 100 * math.sin(6.0 * math.pi * u)))
            row[3 * x + 1] = int(round(128 + 100 * math.sin(6.0 * math.pi * v)))
            row[3 * x + 2] = int(round(128 + 80 * math.cos(4.0 * math.pi * (u + v))))
        rows.append(bytes(row))
    grad_png = _png_bytes_from_rows(rows, tex_sz, tex_sz)
    high = _write_custom_glb(
        tmp_path / "high.glb",
        [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)],
        [(0, 1), (1, 1), (1, 0), (0, 0)],
        [0, 1, 2, 0, 2, 3], tex_png=grad_png, norms=[(0, 0, 1)] * 4,
    )
    # (a) Triangle spanning 3 tiles of 256 in a 512 map
    tri3 = _write_custom_glb(
        tmp_path / "tri3.glb",
        [(0.1, 0.1, 0), (0.9, 0.2, 0), (0.2, 0.9, 0)],
        [(0.1, 0.9), (0.9, 0.8), (0.2, 0.1)],
        [0, 1, 2], norms=[(0, 0, 1)] * 3,
    )
    # (b) Island resting exactly on the u=0.5 tile border (col 256)
    border = _write_custom_glb(
        tmp_path / "border.glb",
        [(0.5, 0.2, 0), (0.85, 0.2, 0), (0.85, 0.8, 0), (0.5, 0.8, 0)],
        [(0.5, 0.8), (0.85, 0.8), (0.85, 0.2), (0.5, 0.2)],
        [0, 1, 2, 0, 2, 3], norms=[(0, 0, 1)] * 4,
    )
    for label, low in (("tri3", tri3), ("border", border)):
        outs = {}
        for tag, tile in (("whole", "512"), ("tiled", "256")):
            out = tmp_path / f"{label}_{tag}"
            p = run_cli_blender("--high", high, "--low", low, "--out", out, "--size", "512",
                                "--tile-px", tile, "--margin-px", "8", "--samples", "4", "--maps", "basecolor,normal")
            assert p.returncode == 0, p.stderr
            outs[tag] = out
        ra = json.loads((outs["whole"] / "bake_report.json").read_text())
        rb = json.loads((outs["tiled"] / "bake_report.json").read_text())
        assert ra["maps"]["basecolor"]["coverage_pct"] == rb["maps"]["basecolor"]["coverage_pct"]
        assert ra["maps"]["basecolor"]["gutter_texels_added"] == rb["maps"]["basecolor"]["gutter_texels_added"]
        # Normal map must be exact 0 diff everywhere; basecolor max diff <= 4 (a 1-texel offset gives ~10-20 diff)
        _, _, na = _read_png_rgb(outs["whole"] / "normal.png")
        _, _, nb = _read_png_rgb(outs["tiled"] / "normal.png")
        assert na == nb, f"{label}: normal map differs between whole and tiled"
        _, _, ba = _read_png_rgb(outs["whole"] / "basecolor.png")
        _, _, bb = _read_png_rgb(outs["tiled"] / "basecolor.png")
        max_d = max(abs(x - y) for r1, r2 in zip(ba, bb) for x, y in zip(r1, r2))
        assert max_d <= 4, f"{label}: basecolor max diff {max_d} > 4 (tile seam / offset defect)"


@pytest.mark.blender
@needs_blender
def test_bake_ao_samples_sensitivity(tmp_path):
    """Concave L-corner: --samples 1 produces binary noisy AO while --samples 32 produces smooth low-variance AO.
    Kills a mutant that ignores --samples for the AO pass."""
    # High mesh: floor [0,1]x[0,1] at z=0 PLUS vertical occluding wall at x=0.5, z in [0, 0.5]
    verts = [
        (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
        (0.5, 0, 0), (0.5, 1, 0), (0.5, 1, 0.5), (0.5, 0, 0.5),
    ]
    uvs = [(0, 0), (1, 0), (1, 1), (0, 1), (0, 0), (1, 0), (1, 1), (0, 1)]
    idx = [0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7, 4, 6, 5, 4, 7, 6]
    high = _write_custom_glb(tmp_path / "corner_high.glb", verts, uvs, idx, tex_png=_png_bytes())
    low = _write_custom_glb(
        tmp_path / "floor_low.glb",
        [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)],
        [(0, 1), (1, 1), (1, 0), (0, 0)],
        [0, 1, 2, 0, 2, 3], norms=[(0, 0, 1)] * 4,
    )
    outs = {}
    for spp in (1, 32):
        out = tmp_path / f"ao_{spp}"
        p = run_cli_blender("--high", high, "--low", low, "--out", out, "--size", "128",
                            "--margin-px", "2", "--samples", str(spp), "--maps", "ao", "--cage", "0.02")
        assert p.returncode == 0, p.stderr
        outs[spp] = out
    assert (outs[1] / "ao.png").read_bytes() != (outs[32] / "ao.png").read_bytes()

    def _band_std(path: Path) -> float:
        # Column x=60 (near the wall at x=64) across y in [24..104] has constant true AO; MC noise drives column std
        _, _, rows = _read_png_rgb(path)
        vals = [rows[y][3 * 60] for y in range(24, 104)]
        mean = sum(vals) / len(vals)
        return math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals))

    std1 = _band_std(outs[1] / "ao.png")
    std32 = _band_std(outs[32] / "ao.png")
    assert std1 > 40.0, f"expected noisy 1-spp AO near crease, got std={std1:.2f}"
    assert std32 < std1 * 0.45, f"32-spp AO did not reduce variance vs 1-spp: std32={std32:.2f} vs std1={std1:.2f}"


@pytest.mark.blender
@needs_blender
def test_bake_reports_overlapping_uvs_and_flipped_normals(tmp_path):
    """Overlapping UVs on the low mesh are reported in bake_report.json + warnings; flipped low normals warn."""
    high = _write_custom_glb(
        tmp_path / "h.glb",
        [(0, 0, 0.02), (1, 0, 0.02), (1, 1, 0.02), (0, 1, 0.02)],
        [(0, 1), (1, 1), (1, 0), (0, 0)],
        [0, 1, 2, 0, 2, 3], tex_png=_png_bytes(16, 16, (180, 90, 40)), norms=[(0, 0, 1)] * 4,
    )
    ov_low = _write_custom_glb(
        tmp_path / "ov_low.glb",
        [(0, 0, 0), (0.5, 0, 0), (0.5, 1, 0), (0, 1, 0),
         (0.5, 0, 0), (1, 0, 0), (1, 1, 0), (0.5, 1, 0)],
        [(0.1, 0.9), (0.9, 0.9), (0.9, 0.1), (0.1, 0.1),
         (0.1, 0.9), (0.9, 0.9), (0.9, 0.1), (0.1, 0.1)],
        [0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7], norms=[(0, 0, 1)] * 8,
    )
    out_ov = tmp_path / "out_ov"
    p = run_cli_blender("--high", high, "--low", ov_low, "--out", out_ov, "--size", "64", "--samples", "2", "--maps", "basecolor")
    assert p.returncode == 0, p.stderr
    rep_ov = json.loads((out_ov / "bake_report.json").read_text())
    assert rep_ov["uv_overlap_texels"] > 500 and rep_ov["uv_overlap_pct"] > 50.0
    assert any("overlapping UVs" in w for w in rep_ov["warnings"]), rep_ov["warnings"]

    flip_low = _write_custom_glb(
        tmp_path / "flip_low.glb",
        [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)],
        [(0, 1), (1, 1), (1, 0), (0, 0)],
        [0, 2, 1, 0, 3, 2], norms=[(0, 0, -1)] * 4,
    )
    out_fl = tmp_path / "out_fl"
    p = run_cli_blender("--high", high, "--low", flip_low, "--out", out_fl, "--size", "64", "--samples", "2",
                        "--maps", "basecolor,normal", "--cage", "0.10")
    assert p.returncode == 0, p.stderr
    rep_fl = json.loads((out_fl / "bake_report.json").read_text())
    assert any("flipped" in w for w in rep_fl["warnings"]), rep_fl["warnings"]


def test_probe_counts_instanced_scene_triangles(tmp_path):
    """D2 (FYM-LOD1v): model_probe counts triangles per node instance in the default scene, not once per mesh."""
    p = write_glb(tmp_path / "inst.glb", grid=3)  # 18 triangles
    assert model_probe.probe(p)["faces"] == 18
    doc, binc = model_probe._load_gltf(p)
    doc["nodes"] = [{"children": [1, 2]}, {"mesh": 0}, {"mesh": 0, "translation": [2.0, 0.0, 0.0]}]
    doc["scenes"] = [{"nodes": [0]}]
    doc["scene"] = 0
    jb = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    jb += b" " * (-len(jb) % 4)
    bb = binc + b"\0" * (-len(binc) % 4)
    total = 12 + 8 + len(jb) + 8 + len(bb)
    out = (struct.pack("<III", 0x46546C67, 2, total)
           + struct.pack("<II", len(jb), 0x4E4F534A) + jb
           + struct.pack("<II", len(bb), 0x004E4942) + bb)
    p.write_bytes(out)
    assert model_probe.probe(p)["faces"] == 36
    # A cycle in the node hierarchy must raise ProbeError, not loop forever
    doc["nodes"][1]["children"] = [0]
    jb2 = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    jb2 += b" " * (-len(jb2) % 4)
    total2 = 12 + 8 + len(jb2) + 8 + len(bb)
    p.write_bytes(struct.pack("<III", 0x46546C67, 2, total2)
                  + struct.pack("<II", len(jb2), 0x4E4F534A) + jb2
                  + struct.pack("<II", len(bb), 0x004E4942) + bb)
    with pytest.raises(model_probe.ProbeError, match="cycle"):
        model_probe.probe(p)


@pytest.mark.blender
@needs_blender
def test_bake_glb_binds_ao_normal_basecolor_no_abs_paths_and_handles_ngons_multimat_tricky_paths(tmp_path):
    """Verifies: (1) GLB binds baseColorTexture (sRGB), normalTexture (Non-Color), and occlusionTexture (Non-Color)
    with embedded buffers and zero absolute paths; (2) OBJ n-gons; (3) multi-material high mesh; (4) paths with
    spaces, quotes and '$'."""
    # 1) Full 3-map bake on a path with spaces, quotes, and $VAR
    tricky = tmp_path / "dir 'q' \"dq\" $VAR"
    tricky.mkdir()
    high = write_glb(tricky / "hi 'q' $VAR.glb", grid=3)
    low = write_glb(tricky / "lo \"q\" $VAR.glb", grid=1, texture=False)
    out = tricky / "out 'q' $VAR"
    p = run_cli_blender("--high", high, "--low", low, "--out", out, "--size", "64", "--samples", "2")
    assert p.returncode == 0, p.stderr
    glb = out / "low_baked.glb"
    raw = glb.read_bytes()
    jlen, _ = struct.unpack_from("<II", raw, 12)
    jstr = raw[20 : 20 + jlen].decode("utf-8")
    jdoc = json.loads(jstr)
    assert str(tmp_path) not in jstr and "$VAR" not in jstr and "/home/" not in jstr
    mat0 = jdoc["materials"][0]
    assert "baseColorTexture" in mat0["pbrMetallicRoughness"]
    assert "normalTexture" in mat0
    assert "occlusionTexture" in mat0, f"AO missing from GLB material: {mat0}"
    assert all("bufferView" in img and "uri" not in img for img in jdoc["images"])

    # 2) OBJ n-gons (hexagon high, pentagon low)
    (tmp_path / "ng.png").write_bytes(_png_bytes(16, 16, (40, 190, 90)))
    (tmp_path / "ng.mtl").write_text("newmtl m\nmap_Kd ng.png\n")
    pts6 = [(0.5 + 0.45 * math.cos(2 * math.pi * i / 6), 0.5 + 0.45 * math.sin(2 * math.pi * i / 6)) for i in range(6)]
    h_lines = ["mtllib ng.mtl", "usemtl m"] + [f"v {x:.6f} {y:.6f} 0" for x, y in pts6] + [f"vt {x:.6f} {y:.6f}" for x, y in pts6]
    h_lines.append("f " + " ".join(f"{i+1}/{i+1}" for i in range(6)))
    ng_high = tmp_path / "ng_high.obj"
    ng_high.write_text("\n".join(h_lines) + "\n")
    pts5 = [(0.5 + 0.35 * math.cos(2 * math.pi * i / 5), 0.5 + 0.35 * math.sin(2 * math.pi * i / 5)) for i in range(5)]
    l_lines = [f"v {x:.6f} {y:.6f} 0" for x, y in pts5] + [f"vt {x:.6f} {y:.6f}" for x, y in pts5]
    l_lines.append("f " + " ".join(f"{i+1}/{i+1}" for i in range(5)))
    ng_low = tmp_path / "ng_low.obj"
    ng_low.write_text("\n".join(l_lines) + "\n")
    out_ng = tmp_path / "out_ng"
    p = run_cli_blender("--high", ng_high, "--low", ng_low, "--out", out_ng, "--size", "64", "--samples", "2", "--maps", "basecolor")
    assert p.returncode == 0, p.stderr
    rep_ng = json.loads((out_ng / "bake_report.json").read_text())
    assert rep_ng["high_faces"] == 4 and rep_ng["low_faces"] == 3 and rep_ng["maps"]["basecolor"]["coverage_pct"] > 95.0

    # 3) Multi-material high mesh (3 textured materials, two metallic=1)
    mv = [(0, 0, 0), (1 / 3, 0, 0), (1 / 3, 1, 0), (0, 1, 0),
          (1 / 3, 0, 0), (2 / 3, 0, 0), (2 / 3, 1, 0), (1 / 3, 1, 0),
          (2 / 3, 0, 0), (1, 0, 0), (1, 1, 0), (2 / 3, 1, 0)]
    mu = [(0, 0), (1, 0), (1, 1), (0, 1)] * 3
    mm_high = _write_custom_glb(
        tmp_path / "mm_high.glb", mv, mu, None, norms=[(0, 0, 1)] * 12,
        mat_prims=[(0, [0, 1, 2, 0, 2, 3]), (1, [4, 5, 6, 4, 6, 7]), (2, [8, 9, 10, 8, 10, 11])],
        textures_list=[(_png_bytes(8, 8, (220, 30, 30)), 0.0),
                       (_png_bytes(8, 8, (30, 220, 30)), 1.0),
                       (_png_bytes(8, 8, (30, 30, 220)), 1.0)],
    )
    mm_low = _write_custom_glb(
        tmp_path / "mm_low.glb", [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)],
        [(0, 1), (1, 1), (1, 0), (0, 0)], [0, 1, 2, 0, 2, 3], norms=[(0, 0, 1)] * 4,
    )
    out_mm = tmp_path / "out_mm"
    p = run_cli_blender("--high", mm_high, "--low", mm_low, "--out", out_mm, "--size", "64", "--samples", "2", "--maps", "basecolor")
    assert p.returncode == 0, p.stderr
    assert _png_pixel(out_mm / "basecolor.png", 10, 32)[0] > 190
    assert _png_pixel(out_mm / "basecolor.png", 32, 32)[1] > 190
    assert _png_pixel(out_mm / "basecolor.png", 54, 32)[2] > 190


# ---- FYM-FIX213: whole-tree survivor count, inherited SIGCHLD = SIG_IGN
def tag_children(monkeypatch, tmp_path: Path):
    """Mark every process started from now on; return a function that lists the marked ones that still run."""
    tag = f"FYM_TEST_TAG={tmp_path}".encode()
    monkeypatch.setenv("FYM_TEST_TAG", str(tmp_path))

    def survivors() -> list[int]:
        out = []
        for name in os.listdir("/proc"):
            try:
                if name.isdigit() and int(name) != os.getpid() and \
                        tag in Path(f"/proc/{name}/environ").read_bytes().split(b"\0") and \
                        _proc_identity(int(name))[0] != "Z":
                    out.append(int(name))
            except (OSError, TypeError):
                pass  # gone, or not ours to read
        return out
    return survivors


def kill_all(pids: list[int]) -> None:
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


def with_sigchld_ignored(cmd: list[str]) -> list[str]:
    code = ("import os, signal, sys; signal.signal(signal.SIGCHLD, signal.SIG_IGN); "
            "os.execvp(sys.argv[1], sys.argv[1:])")  # not `trap '' CHLD`: dash does not pass that on
    return [sys.executable, "-I", "-c", code, *cmd]


@linux_only
def test_inherited_sigchld_ignore_keeps_blenders_exit_code(models, tmp_path):
    high, low, out = models
    fake = tmp_path / "failing_blender"
    fake.write_text("#!/bin/sh\nexit 3\n")
    fake.chmod(0o755)
    r = subprocess.run(with_sigchld_ignored([sys.executable, str(BAKE_PY), "--high", str(high), "--low", str(low),
                                             "--out", str(out), "--size", "64"]),
                       capture_output=True, text=True, timeout=60, env=_no_lease_env(BLENDER_BIN=str(fake)))
    assert r.returncode == 1 and "Blender failed (exit 3)" in r.stderr, r.stderr


# ------------------------------------------------------------------ FYM-FIX211: planted commit-temp symlink
def test_planted_temp_symlink_is_not_written_through_on_cross_device_commit(models, tmp_path, monkeypatch):
    """A symlink planted in --out under the old predictable temp name, plus a commit that must copy (EXDEV:
    TMPDIR on another filesystem), must not write into the link's target."""
    high, low, _ = models
    out = tmp_path / "planted_out"
    out.mkdir()
    victim = tmp_path / "victim.txt"
    victim.write_text("PRECIOUS USER FILE")
    for name in ("basecolor.png", "low_baked.glb", "bake_report.json"):
        (out / f".bake_tmp_{os.getpid()}_{name}").symlink_to(victim)
    png = tmp_path / "stub.png"
    png.write_bytes(_png_bytes())
    fake = tmp_path / "stub_blender.py"
    fake.write_text(
        f"#!{sys.executable}\n"
        "import json, shutil, sys\n"
        "from pathlib import Path\n"
        "job = json.loads(Path(sys.argv[-1]).read_text())\n"
        "stage = Path(job['stage'])\n"
        f"shutil.copyfile({str(png)!r}, stage / 'basecolor.png')\n"
        f"shutil.copyfile({str(high)!r}, stage / 'low_baked.glb')\n"
        "Path(job['result']).write_text(json.dumps({'maps': {'basecolor': {'png': 'basecolor.png'}}, 'cage': 0.1}))\n"
    )
    fake.chmod(0o755)
    monkeypatch.setenv("BLENDER_BIN", str(fake))
    real_which, real_replace = shutil.which, os.replace
    monkeypatch.setattr(bake.shutil, "which", lambda n: None if n == "orch-res" else real_which(n))

    def replace_across_devices(src, dst):
        if Path(src).parent.name.startswith("fymesher_bake_"):
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        return real_replace(src, dst)

    monkeypatch.setattr(bake.os, "replace", replace_across_devices)
    rc = bake.main(["--high", str(high), "--low", str(low), "--out", str(out), "--maps", "basecolor", "--size", "64"])
    assert victim.read_text() == "PRECIOUS USER FILE"
    assert rc == 0
    made = out / "basecolor.png"
    assert not made.is_symlink() and made.read_bytes() == png.read_bytes()
    umask = os.umask(0)
    os.umask(umask)
    assert made.stat().st_mode & 0o777 == 0o666 & ~umask
