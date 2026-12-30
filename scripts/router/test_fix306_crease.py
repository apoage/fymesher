"""FYM-FIX306 (check FYM-CHK283 F4): the crease property the tree reads does not depend on the tessellation."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import route
from test_route import BIN, needs_cli

CACHE = Path.home() / ".cache" / "fymesher-bench"
MESHES = {
    "f360-49896": "raw/f360-49896-6387ac02-0000-0032e/49896_6387ac02_0000_0032e.obj",
    "planetary-gears": "converted/t10k-55352-planetary-gears.obj",
}


def subdivide(src: Path, dst: Path, times: int) -> None:
    """Midpoint (1 -> 4) subdivision of an OBJ: the same surface, 4**times the triangles."""
    verts: list[tuple[float, ...]] = []
    tris: list[tuple[int, int, int]] = []
    for line in src.read_text(encoding="utf-8", errors="replace").splitlines():
        p = line.split()
        if p[:1] == ["v"]:
            verts.append(tuple(float(x) for x in p[1:4]))
        elif p[:1] == ["f"]:
            ids = [int(t.split("/")[0]) for t in p[1:]]
            ids = [i - 1 if i > 0 else len(verts) + i for i in ids]
            tris += [(ids[0], ids[j], ids[j + 1]) for j in range(1, len(ids) - 1)]
    for _ in range(times):
        mid: dict[tuple[int, int], int] = {}

        def m(a: int, b: int) -> int:
            key = (min(a, b), max(a, b))
            if key not in mid:
                mid[key] = len(verts)
                verts.append(tuple((x + y) / 2 for x, y in zip(verts[key[0]], verts[key[1]])))
            return mid[key]

        out = []
        for a, b, c in tris:
            ab, bc, ca = m(a, b), m(b, c), m(c, a)
            out += [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
        tris = out
    dst.write_text("".join(f"v {x!r} {y!r} {z!r}\n" for x, y, z in verts)
                   + "".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in tris), encoding="utf-8")


@needs_cli
@pytest.mark.parametrize("name", sorted(MESHES))
def test_leaf_does_not_change_when_the_input_is_subdivided(name, tmp_path):
    src = CACHE / MESHES[name]
    if not src.is_file():
        pytest.skip(f"bench cache mesh absent: {src}")
    fine = tmp_path / "fine.obj"
    subdivide(src, fine, 3)
    tree = json.loads(route.DEFAULT_TREE.read_text(encoding="utf-8"))
    got = []
    for i, mesh in enumerate((src, fine)):
        work = tmp_path / f"w{i}"
        work.mkdir()
        props = route.CliBackend(BIN, work).measure(mesh, 1000)[0]
        props["want"] = "tris"
        got.append((route.walk_tree(tree, props)[1]["id"], props))
    (leaf0, p0), (leaf1, p1) = got
    assert leaf0 == leaf1, f"{name}: {leaf0} -> {leaf1}"
    assert p1["crease35_length"] == pytest.approx(p0["crease35_length"], rel=1e-6)
