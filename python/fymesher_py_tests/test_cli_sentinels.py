"""FYM-STR1: six fast sentinels that read the WRITTEN file of one CLI command each (FYM-AOA1 "SENTINELS TO ADD").

Each runs the real CLI (or scripts/structure/run.py) on a fixture generated here and checks geometry / pixels from the
file the command wrote, never from its report alone: a product that writes a wrong mesh (FYM-AUD1's fymwrap drop50 /
input modes) fails them. The CLI is found like the MCP tools find it (FYMESHER_BIN first; set but missing = fail)."""

import json
import math
import os
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest
from fymesher_mcp import tools

REPO = Path(__file__).resolve().parents[2]
RUN_PY = REPO / "scripts" / "structure" / "run.py"


def _bin() -> str:
    explicit = os.environ.get("FYMESHER_BIN")
    if explicit and not Path(explicit).exists():
        pytest.fail(f"FYMESHER_BIN is set but does not exist: {explicit}")
    try:
        return tools._bin()
    except FileNotFoundError as e:
        pytest.skip(f"fymesher CLI truly absent ({e}); searched: {tools._candidates()}")


def _cli(*args, timeout=120) -> dict:
    r = subprocess.run([_bin(), *map(str, args)], capture_output=True, text=True, timeout=timeout)
    assert r.returncode == 0, (args[0], r.returncode, r.stderr[-800:])
    return json.loads(r.stdout)


# ------------------------------------------------------------------ fixtures (generated, no product code)
def _grid_box(lo, hi, n=1):
    """Closed axis-aligned box, each side an n x n grid, outward triangles, shared vertices."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    idx, V, F = {}, [], []

    def v(p):
        k = tuple(np.round(p, 12))
        if k not in idx:
            idx[k] = len(V)
            V.append(k)
        return idx[k]

    for ax in range(3):
        u, w = (ax + 1) % 3, (ax + 2) % 3
        for s in (0, 1):
            for i in range(n):
                for j in range(n):
                    def P(a, b):
                        p = np.zeros(3)
                        p[ax] = hi[ax] if s else lo[ax]
                        p[u] = lo[u] + (hi[u] - lo[u]) * a / n
                        p[w] = lo[w] + (hi[w] - lo[w]) * b / n
                        return v(p)
                    q = [P(i, j), P(i + 1, j), P(i + 1, j + 1), P(i, j + 1)]
                    if not s:
                        q = q[::-1]
                    F += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
    return np.array(V, float), np.array(F, np.int64)


def _cylinder(c, r, hh, n=24, m=2):
    V, F = [], []
    for k in range(m + 1):
        z = -hh + 2 * hh * k / m
        V += [(r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n), z) for i in range(n)]
    for k in range(m):
        for i in range(n):
            a, b = k * n + i, k * n + (i + 1) % n
            F += [(a, b, b + n), (a, b + n, a + n)]
    bot, top = len(V), len(V) + 1
    V += [(0, 0, -hh), (0, 0, hh)]
    for i in range(n):
        F += [(bot, (i + 1) % n, i), (top, m * n + i, m * n + (i + 1) % n)]
    return np.array(V, float) + np.asarray(c, float), np.array(F, np.int64)


def _uv_sphere(n_lon=24, n_lat=12):
    """Unit UV sphere with lat-long UVs in [0, 1] (a seam column of duplicated positions, as a DCC tool writes it)."""
    V, UV, F = [], [], []
    for j in range(n_lat + 1):
        th = math.pi * j / n_lat
        for i in range(n_lon + 1):
            ph = 2 * math.pi * i / n_lon
            V.append((math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)))
            UV.append((i / n_lon, j / n_lat))
    row = n_lon + 1
    for j in range(n_lat):
        for i in range(n_lon):
            a, b, c, d = j * row + i, j * row + i + 1, (j + 1) * row + i, (j + 1) * row + i + 1
            if j > 0:
                F.append((a, c, b))
            if j < n_lat - 1:
                F.append((b, c, d))
    V = np.array(V, float)
    V[np.abs(V) < 1e-12] = 0.0
    return V, np.array(UV, float), np.array(F, np.int64)


def _write_obj(path, V, F):
    path.write_text("".join(f"v {x:.9g} {y:.9g} {z:.9g}\n" for x, y, z in V) +
                    "".join("f " + " ".join(str(int(i) + 1) for i in f) + "\n" for f in F))
    return path


def _png(w, h, rgb_of):
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + b"".join(bytes(rgb_of(x, y)) for x in range(w)) for y in range(h))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def _write_glb(path, V, F, uv=None, color=None, png=None):
    """One-primitive GLB: POSITION (+ TEXCOORD_0, COLOR_0), uint32 indices, optional embedded base-colour PNG."""
    blob, views, accs = b"", [], []

    def add(data, target=None):
        nonlocal blob
        off = len(blob)
        blob += data + b"\0" * ((4 - len(data) % 4) % 4)
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(data), **({"target": target} if target else {})})
        return len(views) - 1

    def acc(arr, typ, ctype=5126, target=34962, minmax=False):
        a = np.ascontiguousarray(arr, dtype=np.float32 if ctype == 5126 else np.uint32)
        bv = add(a.tobytes(), target)
        e = {"bufferView": bv, "componentType": ctype, "count": int(len(a) if typ != "SCALAR" else a.size), "type": typ}
        if minmax:
            e["min"], e["max"] = a.min(0).tolist(), a.max(0).tolist()
        accs.append(e)
        return len(accs) - 1

    attrs = {"POSITION": acc(V, "VEC3", minmax=True)}
    if uv is not None:
        attrs["TEXCOORD_0"] = acc(uv, "VEC2")
    if color is not None:
        attrs["COLOR_0"] = acc(color, "VEC4")
    ind = acc(np.asarray(F).reshape(-1), "SCALAR", ctype=5125, target=34963)
    prim = {"attributes": attrs, "indices": ind, "mode": 4}
    js = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
          "meshes": [{"primitives": [prim]}], "accessors": accs}
    if png is not None:
        js["images"] = [{"bufferView": add(png), "mimeType": "image/png"}]
        js["textures"] = [{"source": 0}]
        js["materials"] = [{"name": "tex", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}]
        prim["material"] = 0
    js["bufferViews"] = views
    js["buffers"] = [{"byteLength": len(blob)}]
    jb = json.dumps(js, separators=(",", ":")).encode()
    jb += b" " * ((4 - len(jb) % 4) % 4)
    body = struct.pack("<II", len(jb), 0x4E4F534A) + jb + struct.pack("<II", len(blob), 0x004E4942) + blob
    path.write_bytes(struct.pack("<III", 0x46546C67, 2, 12 + len(body)) + body)
    return path


def _glb_images(path):
    data = Path(path).read_bytes()
    (jlen,) = struct.unpack_from("<I", data, 12)
    js = json.loads(data[20:20 + jlen])
    binc = data[20 + jlen + 8:]
    out = []
    for im in js.get("images", []):
        bv = js["bufferViews"][im["bufferView"]]
        out.append(binc[bv.get("byteOffset", 0):bv.get("byteOffset", 0) + bv["byteLength"]])
    return out


def _on_box_surface(P, lo, hi, tol):
    """Distance of each point to the surface of the box [lo, hi] (points are expected on it)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    outside = np.linalg.norm(np.maximum(0.0, np.maximum(lo - P, P - hi)), axis=1)
    inside = np.min(np.minimum(P - lo, hi - P), axis=1)
    return np.where(outside > 0, outside, np.abs(inside)).max() < tol


# ------------------------------------------------------------------ 1. clean
def test_sentinel_clean_repairs_defects_and_preserves_shape(tmp_path, meshfile):
    """Unwelded triangle soup of a unit box plus one duplicated face -> one closed, outward box of the same shape."""
    V, F = _grid_box((0, 0, 0), (1, 1, 1), n=2)
    soup_v = V[F].reshape(-1, 3)
    soup_f = np.arange(len(soup_v)).reshape(-1, 3)
    soup_f = np.vstack([soup_f, soup_f[:1] + 0])  # a duplicate face
    src = _write_obj(tmp_path / "soup.obj", soup_v, soup_f)
    out = tmp_path / "clean.glb"
    _cli("clean", src, "-o", out)
    m = meshfile(out)
    assert m.boundary_edges == 0 and m.nonmanifold_edges == 0, (m.boundary_edges, m.nonmanifold_edges)
    assert m.tris == len(F), (m.tris, len(F))  # the duplicate is gone, no real face lost
    assert abs(m.volume - 1.0) < 1e-5, m.volume  # outward orientation, the box's volume
    assert _on_box_surface(m.positions, (0, 0, 0), (1, 1, 1), 1e-5)
    assert np.allclose(m.positions.min(0), 0, atol=1e-5) and np.allclose(m.positions.max(0), 1, atol=1e-5)


# ------------------------------------------------------------------ 2. decimate with attributes (run --attributes)
def test_sentinel_decimate_attributes_preserves_watertight_uv_and_texture(tmp_path, meshfile):
    V, UV, F = _uv_sphere()
    png = _png(8, 8, lambda x, y: (200, 40 + 20 * x, 40 + 20 * y))
    src = _write_glb(tmp_path / "ball.glb", V, F, uv=UV, png=png)
    budget = 200
    rec = tmp_path / "rec.json"
    rec.write_text(json.dumps({"recipe": 1, "id": "sentinel_keep_uv", "load": {"weld": {"mode": "exact"}}, "steps": [
        {"do": "run", "id": "decimate", "module": "decimate.qem",
         "params": {"target_faces": budget, "attributes": {"seam_mode": "slide"}}},
        {"do": "save", "id": "save", "path": "out.glb"}]}))
    _cli("run", rec, src, "-o", tmp_path / "o", "--attributes")
    m = meshfile(tmp_path / "o" / "out.glb")
    assert 0.8 * budget <= m.tris <= budget < len(F), (m.tris, len(F))
    assert m.boundary_edges == 0, m.boundary_edges  # the UV seam is a seam, not a hole
    uv = m.attribute("TEXCOORD_0")
    assert uv is not None and len(uv) == len(m.positions) and uv.min() >= 0.0 and uv.max() <= 1.0
    assert _glb_images(tmp_path / "o" / "out.glb") == [png]  # the texture travels byte for byte
    r = np.linalg.norm(m.positions, axis=1)
    assert np.abs(r - 1.0).max() < 0.03, np.abs(r - 1.0).max()  # every kept vertex on the unit sphere
    assert np.allclose(m.positions.min(0), -1, atol=0.1) and np.allclose(m.positions.max(0), 1, atol=0.1)


# ------------------------------------------------------------------ 3. quad (greedy + flow)
@pytest.mark.parametrize("solver", ["greedy", "flow"])
def test_sentinel_quad_greedy_and_flow_closed_and_on_surface(tmp_path, meshfile, solver):
    V, F = _grid_box((-0.5, -0.5, -0.5), (0.5, 0.5, 0.5), n=6)  # 432 triangles
    src = _write_obj(tmp_path / "box.obj", V, F)
    budget = 200
    out = tmp_path / "qd"
    _cli("quad", src, "--out", out, "--budgets", budget, "--mode", "quad",
         "--params=" + json.dumps({"integer_solver": solver}))
    q = meshfile(out / "lod0_quads_v01.obj")
    # --mode quad on ce2d1b0c: flow writes 100 % quads, greedy 86 quads + 2 triangles (FYM-STR1 hand-back finding)
    assert q.faces > 0 and q.quads >= 0.95 * q.faces, (q.faces, q.quads)
    assert q.boundary_edges == 0 and q.nonmanifold_edges == 0, (q.boundary_edges, q.nonmanifold_edges)
    assert 0.85 * budget <= q.tris <= budget, q.tris
    assert _on_box_surface(q.positions, (-0.5,) * 3, (0.5,) * 3, 0.01)  # refit onto the input: within 1 % of a side
    assert abs(q.volume - 1.0) < 0.02, q.volume
    g = meshfile(out / "lod0_v01.glb")  # the triangulated twin carries the same surface
    assert g.tris == q.tris and g.boundary_edges == 0


# ------------------------------------------------------------------ 4. voxel
def test_sentinel_voxel_closes_multi_shell_soup_on_surface(tmp_path, meshfile):
    """Two overlapping closed boxes (intersecting shells) -> one closed shell with the union's volume."""
    Va, Fa = _grid_box((0, 0, 0), (1, 1, 1), n=2)
    Vb, Fb = _grid_box((0.5, 0.5, 0.5), (1.5, 1.5, 1.5), n=2)
    src = _write_obj(tmp_path / "two.obj", np.vstack([Va, Vb]), np.vstack([Fa, Fb + len(Va)]))
    out = tmp_path / "vox.glb"
    _cli("voxel", src, "-o", out, "--faces", 3000)
    m = meshfile(out)
    assert m.boundary_edges == 0 and m.nonmanifold_edges == 0, (m.boundary_edges, m.nonmanifold_edges)
    assert 0 < m.tris <= 3000 * 1.02, m.tris
    union = 1.0 + 1.0 - 0.125
    assert abs(m.volume - union) / union < 0.05, m.volume  # one shell: the inner walls are gone
    assert np.allclose(m.positions.min(0), 0, atol=0.05) and np.allclose(m.positions.max(0), 1.5, atol=0.05)
    # one component: every vertex reaches every other one over the faces
    n = len(m.positions)
    par = list(range(n))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for p in m.polys:
        for a, b in zip(p, p[1:]):
            par[find(int(m._weld[a]))] = find(int(m._weld[b]))
    roots = {find(int(m._weld[i])) for p in m.polys for i in p}
    assert len(roots) == 1, len(roots)


# ------------------------------------------------------------------ 5. uv + internal bake: pixel values
def test_sentinel_uv_and_internal_bake_pixel_values(tmp_path, meshfile, pngfile):
    """High = a unit box whose +Z side is red and the rest blue (vertex colours); low = the same box, UV'd by
    `fymesher uv`. Baked base colour holds red and blue texels in the area ratio of the sides; the tangent-space
    normal map of a low that equals the high is flat +Z."""
    V, F = _grid_box((0, 0, 0), (1, 1, 1), n=2)
    Vs = V[F].reshape(-1, 3)
    Fs = np.arange(len(Vs)).reshape(-1, 3)
    top = np.repeat(np.all(np.isclose(V[F][:, :, 2], 1.0), axis=1), 3)
    col = np.where(top[:, None], [1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0])
    high = _write_glb(tmp_path / "high.glb", Vs, Fs, color=col)
    low = _write_obj(tmp_path / "low.obj", V, F)
    low_uv = tmp_path / "low_uv.glb"
    _cli("uv", low, "-o", low_uv, "--texture-size", 128)
    lu = meshfile(low_uv)
    assert lu.tris == len(F) and lu.boundary_edges == 0
    out = tmp_path / "bake"
    _cli("bake", "--high", high, "--low", low_uv, "-o", out, "--maps", "basecolor,normal", "--size", 128,
         "--backend", "cpu", "--margin-px", 0, timeout=300)
    bc = pngfile(out / "basecolor.png")[..., :3]
    nm = pngfile(out / "normal.png")[..., :3]
    red = (bc[..., 0] > 240) & (bc[..., 1] < 15) & (bc[..., 2] < 15)  # texels off the charts hold the mean colour
    blue = (bc[..., 2] > 240) & (bc[..., 0] < 15) & (bc[..., 1] < 15)
    covered = red | blue
    assert covered.mean() > 0.2, covered.mean()  # the six sides cover the atlas
    # the red share of the texels is the +Z side's share of the UV area the unwrap gave it
    P, T = lu.positions, lu.attribute("TEXCOORD_0")
    tri = np.asarray(lu.polys)
    d1, d2 = T[tri[:, 1]] - T[tri[:, 0]], T[tri[:, 2]] - T[tri[:, 0]]
    area = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    is_top = np.all(np.isclose(P[tri][:, :, 2], 1.0), axis=1)
    want = area[is_top].sum() / area.sum()
    share = red.sum() / covered.sum()
    assert 0.03 < want and abs(share - want) < 0.02, (share, want)
    flat = (np.abs(nm[..., 0] - 128) <= 3) & (np.abs(nm[..., 1] - 128) <= 3) & (nm[..., 2] >= 250)
    assert flat[covered].mean() > 0.9, flat[covered].mean()


# ------------------------------------------------------------------ 6. function search (scripts/structure/run.py)
def test_sentinel_structure_run_recovers_terms_and_closed_lod(tmp_path, meshfile):
    """The tier-1 guard of function search: a box and a cylinder are found as a box and a cylinder, and the written
    levels are closed, within the budget and where the parts are."""
    Vb, Fb = _grid_box((-1.0, -0.3, -0.2), (-0.2, 0.3, 0.2), n=2)
    Vc, Fc = _cylinder((0.6, 0.0, 0.0), 0.2, 0.3, n=24, m=2)
    src = _write_obj(tmp_path / "in.obj", np.vstack([Vb, Vc]), np.vstack([Fb, Fc + len(Vb)]))
    out = tmp_path / "fs"
    budget = 400
    r = subprocess.run([sys.executable, str(RUN_PY), "--in", str(src), "--out", str(out), "--engine", "terms",
                        "--levels", f"min,{budget}", "--fymesher", _bin(), "--no-csg-hint"],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-800:]
    doc = json.loads((out / "program.json").read_text())
    assert doc["status"] == "ok" and sorted(t["family"] for t in doc["terms"]) == ["box", "cylinder"], doc["terms"]
    tris = {lv["level"]: lv["tris"] for lv in doc["levels"]}
    for lv in ("min", str(budget)):
        m = meshfile(out / f"level_{lv}.obj")
        assert m.tris == tris[lv] and m.boundary_edges == 0 and m.nonmanifold_edges == 0, (lv, m.tris)
        assert lv == "min" or m.tris <= budget, (lv, m.tris)
        assert np.allclose(m.positions.min(0), (-1.0, -0.3, -0.3), atol=0.03), (lv, m.positions.min(0))
        assert np.allclose(m.positions.max(0), (0.8, 0.3, 0.3), atol=0.03), (lv, m.positions.max(0))
        box_side = m.positions[:, 0] < -0.1
        assert box_side.any() and (~box_side).any()  # both parts are present, each where it is
        cyl = m.positions[~box_side]
        rr = np.hypot(cyl[:, 0] - 0.6, cyl[:, 1])
        assert rr.max() < 0.2 + 0.02, rr.max()  # the cylinder part stays inside its radius


def test_quickstart_expected_info_is_what_info_prints():
    """examples/quickstart/expected_info.json (README, examples/README.md) is the output of `fymesher info` run from the
    repo root (its "input" field is that relative path)."""
    r = subprocess.run([_bin(), "info", "examples/quickstart/icosphere.obj"], cwd=REPO, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, (r.returncode, r.stderr[-800:])
    assert r.stdout == (REPO / "examples" / "quickstart" / "expected_info.json").read_text(encoding="utf-8")
