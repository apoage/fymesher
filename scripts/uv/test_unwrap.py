"""Tests of scripts/uv/unwrap.py + glb_io.py (FYM-X1b).

Default (repo venv, no extra package): GLB round trip, --set 1 keeps UV0, check + fallback, missing-package error;
the unwrappers are replaced by fakes. Opt-in:
  -m uvdeps   real xatlas / uvunwrap (own venv with `pip install xatlas uvunwrap`)
  -m blender  real Blender baseline (machine-wide Blender lease)
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import methods  # noqa: E402
import unwrap  # noqa: E402
from glb_io import read_glb  # noqa: E402
from test_uv_metrics import cube_cross, unit_cube  # noqa: E402
from uv_metrics import qualified, uv_metrics  # noqa: E402


def _cube_glb(path: Path, with_uv0: bool = False) -> Path:
    V, F, *_ = unit_cube()
    m = trimesh.Trimesh(V * 2.0, F, process=False)
    m.export(path)
    if with_uv0:  # a per-vertex UV0 (deliberately simple: u = x / 2, v = y / 2), written by glb_io (no PIL needed)
        g = read_glb(path)
        g.write_uv(path, (V[:, :2] * 0.5)[F], 0)
    return path


def _good_uv(V, F):
    """The cube-cross layout scaled into the unit square (a known clean layout)."""
    _, _, UV = cube_cross()
    UV = UV - UV.reshape(-1, 2).min(0)
    return UV / UV.reshape(-1, 2).max()


def _fake_unwrap(bad: set[str]):
    def f(V, F, method):
        Vc, Fc, _ = cube_cross()
        assert len(F) == len(Fc)
        uv = _good_uv(V, F)
        # the welded cube may order faces like the input; map by comparing face vertex sets is not needed:
        # glb faces keep the input order, and the input was the unit cube
        if method in bad:
            uv = uv.copy()
            uv[0] = uv[0][[0, 2, 1]]  # a flipped triangle
        return uv, 0.01
    return f


def _run(argv, capsys):
    rc = unwrap.main(argv)
    cap = capsys.readouterr()
    return rc, cap.out, cap.err


def test_writes_texcoord0_and_roundtrips(tmp_path, monkeypatch, capsys):
    src = _cube_glb(tmp_path / "low.glb")
    monkeypatch.setattr(methods, "unwrap", _fake_unwrap(set()))
    rc, out, err = _run(["--in", str(src), "--out", str(tmp_path / "o.glb"), "--method", "xatlas"], capsys)
    assert rc == 0, err
    rep = json.loads(out)
    assert rep["method"] == "xatlas" and not rep["fell_back"] and rep["flipped"] == 0 and rep["overlap_faces"] == 0
    g = read_glb(tmp_path / "o.glb")
    V, F, _ = g.welded()
    assert len(F) == 12 and len(V) == 8
    uv = g.uv_corners(0)
    m = uv_metrics(V, F, uv)
    assert qualified(m) and m["islands"] == 1  # the cube cross survives the GLB write (v flipped on disk and back)
    assert np.allclose(uv, _good_uv(V, F), atol=1e-6)
    # vertices split exactly where the UV needs it: the cross has 14 distinct UV corners
    assert len(g.prims[0].attrs["POSITION"]) == 14
    # trimesh can load the output
    tm = trimesh.load(tmp_path / "o.glb", force="mesh", process=False)
    assert len(tm.faces) == 12


def test_set1_leaves_uv0_untouched(tmp_path, monkeypatch, capsys):
    src = _cube_glb(tmp_path / "low.glb", with_uv0=True)
    before = read_glb(src).uv_corners(0)
    assert before is not None
    monkeypatch.setattr(methods, "unwrap", _fake_unwrap(set()))
    rc, out, err = _run(["--in", str(src), "--out", str(tmp_path / "o.glb"), "--method", "uvunwrap", "--set", "1"],
                        capsys)
    assert rc == 0, err
    g = read_glb(tmp_path / "o.glb")
    assert np.array_equal(g.uv_corners(0), before)  # UV0 per corner bit-identical
    V, F, _ = g.welded()
    assert qualified(uv_metrics(V, F, g.uv_corners(1)))


def test_failed_check_falls_back_to_baseline_with_warning(tmp_path, monkeypatch, capsys):
    src = _cube_glb(tmp_path / "low.glb")
    monkeypatch.setattr(methods, "unwrap", _fake_unwrap({"xatlas"}))
    rc, out, err = _run(["--in", str(src), "--out", str(tmp_path / "o.glb"), "--method", "xatlas"], capsys)
    assert rc == 0
    assert "warning" in err and "falling back to blender-smart66" in err
    rep = json.loads(out)
    assert rep["fell_back"] and rep["method"] == methods.BASELINE and rep["flipped"] == 0


def test_both_failing_writes_nothing(tmp_path, monkeypatch, capsys):
    src = _cube_glb(tmp_path / "low.glb")
    monkeypatch.setattr(methods, "unwrap", _fake_unwrap({"xatlas", methods.BASELINE}))
    rc, out, err = _run(["--in", str(src), "--out", str(tmp_path / "o.glb"), "--method", "xatlas"], capsys)
    assert rc == 3 and not (tmp_path / "o.glb").exists() and "nothing written" in err


def test_missing_package_is_a_one_line_error(tmp_path, monkeypatch, capsys):
    src = _cube_glb(tmp_path / "low.glb")
    monkeypatch.setitem(sys.modules, "uvunwrap", None)  # import uvunwrap -> ImportError
    rc, out, err = _run(["--in", str(src), "--out", str(tmp_path / "o.glb"), "--method", "uvunwrap"], capsys)
    assert rc == 2 and out == ""
    lines = err.strip().splitlines()
    assert len(lines) == 1 and "uvunwrap" in lines[0] and "not installed" in lines[0]


def test_not_a_glb_is_a_clear_error(tmp_path, capsys):
    p = tmp_path / "x.glb"
    p.write_bytes(b"solid nope\n")
    rc, out, err = _run(["--in", str(p), "--out", str(tmp_path / "o.glb")], capsys)
    assert rc == 2 and "not a binary glTF" in err


@pytest.mark.uvdeps
@pytest.mark.parametrize("method", ["xatlas", "xatlas-tuned", "uvunwrap"])
def test_real_python_unwrappers_on_a_cylinder(tmp_path, capsys, method):
    m = trimesh.creation.cylinder(radius=0.3, height=1.0, sections=24)
    src = tmp_path / "cyl.glb"
    m.export(src)
    rc, out, err = _run(["--in", str(src), "--out", str(tmp_path / "o.glb"), "--method", method], capsys)
    if rc != 0:
        pytest.fail(err)
    rep = json.loads(out)
    g = read_glb(tmp_path / "o.glb")
    V, F, _ = g.welded()
    assert qualified(uv_metrics(V, F, g.uv_corners(0))) and rep["faces"] == len(m.faces)


@pytest.mark.blender
def test_real_blender_baseline(tmp_path, capsys):
    if shutil.which("blender") is None:
        pytest.skip("no blender on PATH")
    src = _cube_glb(tmp_path / "low.glb")
    rc, out, err = _run(["--in", str(src), "--out", str(tmp_path / "o.glb"), "--method", methods.BASELINE], capsys)
    assert rc == 0, err
    g = read_glb(tmp_path / "o.glb")
    V, F, _ = g.welded()
    m = uv_metrics(V, F, g.uv_corners(0))
    assert qualified(m) and m["islands"] == 6
