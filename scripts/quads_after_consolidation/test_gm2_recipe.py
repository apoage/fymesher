"""FYM-GM2: recipes/gallery/generated_consolidate_quad.json closes the small handles of a CLOSED input before the quads.

A closed voxel plate with 4 small through-holes (1/32 of the side, ~3 S1c cells; genus 4, chi -6) at a 500-triangle
budget: the default `quad` keeps the handles (the budget-aware S1c trigger: 4 handles x 40 triangles < 500), the recipe's
plain genus trigger
(close.tris_per_handle = 0) fires, like the trigger the open boundary edges of a raw generated mesh fire. Needs the CLI
(FYMESHER_BIN or the repo build), as the other CLI tests.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
RECIPE = ROOT / "recipes" / "gallery" / "generated_consolidate_quad.json"


def _bin() -> str:
    for c in (os.environ.get("FYMESHER_BIN"), shutil.which("fymesher"), str(ROOT / "target" / "release" / "fymesher"),
              str(ROOT / "target" / "debug" / "fymesher")):
        if c and Path(c).is_file():
            return c
    pytest.skip("fymesher CLI not found (set FYMESHER_BIN)")


def holed_plate(path: Path, n: int = 32, h: int = 3, holes=((8, 8), (8, 23), (23, 8), (23, 23)), w: int = 1) -> None:
    """Boundary of a voxel solid (n x n x h cells) with w x w through-holes: closed 2-manifold, genus len(holes)."""
    solid = np.ones((n, n, h), bool)
    for x, y in holes:
        solid[x:x + w, y:y + w, :] = False
    vid: dict = {}
    faces = []

    def v(p):
        return vid.setdefault(p, len(vid) + 1)

    dirs = [((1, 0, 0), [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)]), ((-1, 0, 0), [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)]),
            ((0, 1, 0), [(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)]), ((0, -1, 0), [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)]),
            ((0, 0, 1), [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]), ((0, 0, -1), [(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)])]
    for x, y, z in zip(*np.nonzero(solid)):
        for (dx, dy, dz), quad in dirs:
            a, b, c = x + dx, y + dy, z + dz
            if 0 <= a < n and 0 <= b < n and 0 <= c < h and solid[a, b, c]:
                continue
            q = [v((x + i, y + j, z + k)) for i, j, k in quad]
            faces += [(q[0], q[1], q[2]), (q[0], q[2], q[3])]
    inv = sorted(vid.items(), key=lambda kv: kv[1])
    lines = [f"v {p[0] / n} {p[1] / n} {p[2] / n}" for p, _ in inv] + ["f %d %d %d" % f for f in faces]
    path.write_text("\n".join(lines) + "\n")


def _close(report_dir: Path) -> dict:
    return json.loads((report_dir / "quad_report.json").read_text())["report"]["close"]


def test_recipe_closes_small_handles_of_a_closed_input(tmp_path):
    exe = _bin()
    src = tmp_path / "plate.obj"
    holed_plate(src)
    info = json.loads(subprocess.run([exe, "info", str(src)], capture_output=True, text=True, timeout=120, check=True).stdout)
    assert info["topology"]["boundary_edges"] == 0 and info["topology"]["components"] == 1 and info["topology"]["euler"] == -6

    # default quad: closed input, 4 handles x 40 < 500 -> S1c stays off, the handles reach the field
    r = subprocess.run([exe, "quad", str(src), "--out", str(tmp_path / "q"), "--budgets", "500"], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr
    c = _close(tmp_path / "q")
    assert c["triggered"] is False and c["chi_in"] == -6

    # the recipe: consolidation (a no-op on this clean solid) then quads with the plain genus trigger
    r = subprocess.run([exe, "run", str(RECIPE), str(src), "-o", str(tmp_path / "rec"), "--set", "quad.budgets=[500]"],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "rec" / "consolidated.glb").is_file()
    c = _close(tmp_path / "rec" / "quad")
    assert c["triggered"] is True and c["chi_in"] == -6 and c["chi_out"] > c["chi_in"]
