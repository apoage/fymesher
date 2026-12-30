"""FYM-UX1g: map / mtllib token-count boundaries are fail-closed (no silent truncation, no overwrite). Blender absent."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_probe  # noqa: E402
import test_bake as tb  # noqa: E402

CAP = model_probe._MAX_MAP_TOKENS
OBJ = "mtllib fixture.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nusemtl good\nf 1/1 2/2 3/3\n"


def _fixture(tmp: Path, map_line: str, mtllib: str = "fixture.mtl") -> tuple[Path, Path, Path, Path]:
    h = tb.write_glb(tmp / "h.glb")
    low = tb.write_glb(tmp / "l.glb", texture=False)
    obj = tmp / "fixture.obj"
    obj.write_text(OBJ.replace("fixture.mtl", mtllib, 1))
    (tmp / "fixture.mtl").write_text("newmtl good\nmap_Kd t.png\nnewmtl spare\n" + map_line + "\n")
    (tmp / "t.png").write_bytes(tb._png_bytes())
    (tmp / "Maps").mkdir()
    out = tmp / "Maps" / "basecolor.png"
    out.write_bytes(tb._png_bytes())
    return h, low, obj, out


def _line(ntokens: int, target: str = "Maps/basecolor.png") -> str:
    """map_Kd with ntokens rest tokens in total: option groups (4 tokens each) pad the front, target is last."""
    pad = ntokens - 1
    return "map_Kd " + "-s 1 1 1 " * (pad // 4) + "x " * (pad % 4) + target


def _bake(tmp, hi, lo):
    return tb.run_cli("--high", hi, "--low", lo, "--out", tmp / "Maps", "--size", "64", "--maps", "basecolor")


@pytest.mark.parametrize("n", [15 * 4 + 1, 16 * 4 + 1, CAP, CAP + 1, CAP + 40])
@pytest.mark.parametrize("side", ["high", "low"])
def test_map_line_boundaries_never_overwrite(tmp_path, n, side):
    h, low, obj, out = _fixture(tmp_path, _line(n))
    hi, lo = (obj, low) if side == "high" else (h, obj)
    r = _bake(tmp_path, hi, lo)
    assert out.read_bytes() == tb._png_bytes()
    assert r.returncode != 0
    if n <= CAP:
        assert "same file as an input" in r.stderr, r.stderr
    else:
        assert "tokens" in r.stderr and "shorten" in r.stderr, r.stderr


@pytest.mark.parametrize("n", [CAP, CAP + 1])
def test_mtllib_token_boundary(tmp_path, n):
    # a library named by one token of a long mtllib line; the whole line is the Blender reading
    h, low, obj, out = _fixture(tmp_path, "map_Kd Maps/basecolor.png", mtllib=" ".join(["a"] * (n - 1)) + " fixture.mtl")
    r = _bake(tmp_path, obj, low)
    assert out.read_bytes() == tb._png_bytes()
    assert r.returncode != 0
    if n <= CAP:
        assert "same file as an input" in r.stderr, r.stderr
    else:
        assert "mtllib" in r.stderr and "tokens" in r.stderr, r.stderr


def test_probe_reports_unchecked_only_above_cap(tmp_path):
    for n, expect in ((CAP, False), (CAP + 1, True)):
        sub = tmp_path / str(n)
        sub.mkdir()
        _, _, obj, _ = _fixture(sub, _line(n))
        pr = model_probe.probe(obj)
        assert bool(pr.get("unchecked_references")) is expect
        assert any(p.endswith("basecolor.png") for p in pr["referenced_files"])  # last token always protected
