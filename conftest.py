"""Root pytest hooks. Tells the user when opt-in Blender tests were deselected (pytest.ini: -m "not blender").
The hint intentionally prints on every default run (the default addopts always deselect them); it is one line."""
from pathlib import Path
import os

import pytest


_SELF_LEASED_BLENDER_PREFIXES = (("scripts", "bake"), ("scripts", "lod"))


def pytest_terminal_summary(terminalreporter):
    bench = sum(it.get_closest_marker("bench_mesh") is not None for it in terminalreporter.stats.get("deselected", []))
    if bench:
        terminalreporter.write_line(f"{bench} bench_mesh test(s) deselected; populate ~/.cache/fymesher-bench and run with -m bench_mesh")
    deselected = [it for it in terminalreporter.stats.get("deselected", []) if it.get_closest_marker("blender")]
    if deselected:
        root = Path(terminalreporter.config.rootpath)
        rels = sorted({Path(it.path).relative_to(root) for it in deselected}, key=str)
        needs_lease = [str(p) for p in rels if p.parts[:2] not in _SELF_LEASED_BLENDER_PREFIXES]
        self_leased = [str(p) for p in rels if p.parts[:2] in _SELF_LEASED_BLENDER_PREFIXES]
        n = len(deselected)
        if needs_lease and self_leased:
            msg = (
                f"{n} blender test(s) deselected (opt-in): run orch-res run blender -- env FYMESHER_BIN=<cli> "
                f"python -m pytest -m blender -rs {' '.join(needs_lease)}; and (these take the blender lease "
                f"themselves; do not wrap in orch-res) env FYMESHER_BIN=<cli> python -m pytest -m blender -rs "
                f"{' '.join(self_leased)}"
            )
        elif self_leased:
            msg = (
                f"{n} blender test(s) deselected (opt-in): run env FYMESHER_BIN=<cli> python -m pytest -m blender "
                f"-rs {' '.join(self_leased)} (these take the blender lease themselves; do not wrap in orch-res)"
            )
        else:
            msg = (
                f"{n} blender test(s) deselected (opt-in): run orch-res run blender -- env FYMESHER_BIN=<cli> "
                f"python -m pytest -m blender -rs {' '.join(needs_lease)}"
            )
        terminalreporter.write_line(msg)


# ---- FYM-STR1: read the WRITTEN mesh, not the report ---------------------------------------------------------
# Tests that run the CLI use this to check the file it wrote (face / quad counts, boundary edges after a weld by
# exact position, signed volume). A report that is right about a wrong file no longer passes such a test.

class MeshFile:
    """Polygons of an .obj (quads kept as quads) or triangles of a .glb / .gltf / .ply, read from disk."""

    def __init__(self, path):
        import numpy as np

        self.path = Path(path)
        if self.path.suffix.lower() == ".obj":
            vs, polys = [], []
            for ln in self.path.read_text(errors="replace").splitlines():
                t = ln.split()
                if not t:
                    continue
                if t[0] == "v":
                    vs.append([float(x) for x in t[1:4]])
                elif t[0] == "f":
                    idx = [int(c.split("/")[0]) for c in t[1:]]
                    polys.append([i - 1 if i > 0 else len(vs) + i for i in idx])
            self.positions = np.asarray(vs, dtype=np.float64).reshape(-1, 3)
            self.polys = polys
        else:
            import trimesh

            m = trimesh.load(str(self.path), force="mesh", process=False)
            self.positions = np.asarray(m.vertices, dtype=np.float64)
            self.polys = [list(f) for f in np.asarray(m.faces)]
        # weld by exact position: a GLB splits vertices at UV seams, the surface is still closed
        _, inv = np.unique(self.positions, axis=0, return_inverse=True)
        self._weld = inv.reshape(-1)

    def attribute(self, name):
        """Float values of a vertex attribute (e.g. TEXCOORD_0) of every primitive of a .glb, stacked; None if absent."""
        import json
        import struct

        import numpy as np

        data = self.path.read_bytes()
        assert data[:4] == b"glTF", f"{self.path}: attribute() reads .glb only"
        (jlen,) = struct.unpack_from("<I", data, 12)
        js = json.loads(data[20:20 + jlen])
        binc = data[20 + jlen + 8:]
        ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
        out = []
        for mesh in js.get("meshes", []):
            for prim in mesh.get("primitives", []):
                if name not in prim.get("attributes", {}):
                    return None
                acc = js["accessors"][prim["attributes"][name]]
                assert acc["componentType"] == 5126, f"{name}: not float"
                bv = js["bufferViews"][acc["bufferView"]]
                k = ncomp[acc["type"]]
                stride = bv.get("byteStride", 4 * k)
                base = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
                rows = [struct.unpack_from(f"<{k}f", binc, base + i * stride) for i in range(acc["count"])]
                out.append(np.asarray(rows, dtype=np.float64).reshape(-1, k))
        return np.vstack(out) if out else None

    @property
    def faces(self):
        return len(self.polys)

    @property
    def quads(self):
        return sum(1 for p in self.polys if len(p) == 4)

    @property
    def tris(self):
        return sum(max(0, len(p) - 2) for p in self.polys)

    def _edge_counts(self):
        from collections import Counter

        c = Counter()
        for p in self.polys:
            w = [int(self._weld[i]) for i in p]
            for a, b in zip(w, w[1:] + w[:1]):
                if a != b:
                    c[(a, b) if a < b else (b, a)] += 1
        return c

    @property
    def boundary_edges(self):
        return sum(1 for n in self._edge_counts().values() if n == 1)

    @property
    def nonmanifold_edges(self):
        return sum(1 for n in self._edge_counts().values() if n > 2)

    @property
    def volume(self):
        """Signed volume of the fan-triangulated polygons (positive = outward orientation)."""
        import numpy as np

        P, v = self.positions, 0.0
        for p in self.polys:
            for k in range(1, len(p) - 1):
                v += float(np.dot(P[p[0]], np.cross(P[p[k]], P[p[k + 1]])))
        return v / 6.0


import pytest  # noqa: E402


@pytest.fixture
def meshfile():
    """meshfile(path) -> MeshFile: faces / quads / tris / boundary_edges / nonmanifold_edges / volume of a written mesh."""
    return MeshFile


def read_png(path):
    """Decode a non-interlaced 8 / 16-bit gray / gray+alpha / RGB / RGBA PNG (stdlib zlib) -> numpy array (h, w, c);
    16-bit samples are scaled to 0..255 floats so one threshold fits both depths."""
    import struct
    import zlib

    import numpy as np

    data = Path(path).read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"{path}: not a PNG"
    pos, idat, hdr = 8, b"", None
    while pos < len(data):
        (n,) = struct.unpack(">I", data[pos:pos + 4])
        typ, body = data[pos + 4:pos + 8], data[pos + 8:pos + 8 + n]
        if typ == b"IHDR":
            hdr = struct.unpack(">IIBBBBB", body)
        elif typ == b"IDAT":
            idat += body
        pos += 12 + n
    w, h, depth, ctype, _, _, interlace = hdr
    assert depth in (8, 16) and ctype in (0, 2, 4, 6) and interlace == 0, hdr
    c = {0: 1, 2: 3, 4: 2, 6: 4}[ctype]
    bpp = c * depth // 8
    raw = zlib.decompress(idat)
    stride = w * bpp
    out = np.zeros((h, stride), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.int32)
    for y in range(h):
        f = raw[y * (stride + 1)]
        line = np.frombuffer(raw, dtype=np.uint8, count=stride, offset=y * (stride + 1) + 1).astype(np.int32)
        cur = np.zeros(stride, dtype=np.int32)
        for x in range(stride):
            a = cur[x - bpp] if x >= bpp else 0
            b = prev[x]
            cc = prev[x - bpp] if x >= bpp else 0
            if f == 0:
                p = 0
            elif f == 1:
                p = a
            elif f == 2:
                p = b
            elif f == 3:
                p = (a + b) // 2
            else:
                pa, pb, pc = abs(b - cc), abs(a - cc), abs(a + b - 2 * cc)
                p = a if pa <= pb and pa <= pc else (b if pb <= pc else cc)
            cur[x] = (line[x] + p) & 0xFF
        out[y] = cur
        prev = cur
    if depth == 16:
        px = out.reshape(h, w * c, 2).astype(np.uint32)
        return ((px[..., 0] << 8 | px[..., 1]).reshape(h, w, c) / 257.0)
    return out.reshape(h, w, c).astype(np.float64)


@pytest.fixture
def pngfile():
    """pngfile(path) -> numpy (h, w, channels) pixel values 0..255 of a written PNG."""
    return read_png


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    """FYM-STR4: every test under scripts/structure/ is Tier 2 (marker `structure_tier2`, opt-in like `blender`): the default
    run deselects it; the merge gate runs it when scripts/structure/tier2_paths.txt matches the diff, and
    scripts/nightly/nightly.sh runs it every night. Sentinel #6 (python/fymesher_py_tests/test_cli_sentinels.py)
    keeps the function search in Tier 1.

    FYM-KL2m: every test that depends on the `facts` fixture (python/fymesher_py_tests/test_refresh_facts.py) gets the
    opt-in marker `factsreal`: that fixture runs scripts/docs/refresh_facts.py, i.e. `cargo build --release` and TWO
    `cargo test -- --list` (which compile every workspace test binary) plus a nested `pytest --collect-only`. On a cold
    target dir this wrote 56+ GB and filled a 24 GB cgroup with page cache. The merge gate and CI run
    `refresh_facts.py --check` themselves; the opt-in marker is for a developer with a warm CARGO_TARGET_DIR.

    FYM-KL2mv: with FYMESHER_FACTS=<json> the fixture reuses that file and runs no cargo, so the 44 tests that only
    feed `--facts <file>` are NOT marked and stay in the default run (the merge gate / CI export the file they collect
    anyway). The three tests that collect for real whatever the fixture does carry the marker in the test file.
    FYM-KL2mw: a test marked `needs_facts_file` (the guard that those tests really run without cargo) is opt-in the
    same way: without the file there is nothing for it to prove."""
    root = Path(config.rootpath)
    # Keep cached landing and nightly runs mandatory (even a partial cache must fail).
    # README collection always describes a public checkout, independent of local assets.
    if "bench_mesh" not in config.option.markexpr and (os.environ.get("FYM_PUBLIC_COLLECTION") or
            not (Path.home() / ".cache/fymesher-bench").is_dir()):
        excluded = [it for it in items if it.get_closest_marker("bench_mesh")]
        if excluded:
            config.hook.pytest_deselected(items=excluded)
            items[:] = [it for it in items if not it.get_closest_marker("bench_mesh")]
    for it in items:
        try:
            rel = Path(str(it.path)).resolve().relative_to(root)
        except ValueError:
            continue
        if rel.parts[:2] == ("scripts", "structure"):
            it.add_marker(pytest.mark.structure_tier2)
    # the one external template asset (templates/human_head/manifest.json `external_assets.shape_basis`)
    cache = Path.home() / ".cache" / "fymesher-bench-templates"
    if not (cache / "compiled" / "human_head" / "shape_basis.npz").is_file():
        no_cache = pytest.mark.skip(reason=(
            f"needs the template cache {cache} (compiled/human_head/shape_basis.npz is absent); fill it with "
            "`python3 scripts/spikes/template/build_library.py --skip-synth` (downloads the open sources, needs "
            "Blender, rewrites templates/)"))
        for it in items:
            if it.get_closest_marker("needs_template_cache"):
                it.add_marker(no_cache)
    if os.environ.get("FYMESHER_FACTS"):
        return
    for it in items:
        if "facts" in getattr(it, "fixturenames", ()) or it.get_closest_marker("needs_facts_file"):
            it.add_marker(pytest.mark.factsreal)
