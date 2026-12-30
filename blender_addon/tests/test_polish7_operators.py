"""FYM-POLISH7: run_preview must remove its temp folder when it fails (explicit fake bpy modules, no Blender)."""
import importlib
import os
import sys
import types
from pathlib import Path

import pytest

ADDON = Path(__file__).resolve().parents[1]


class _Any:
    def __init__(self, *a, **k):
        pass

    def __call__(self, *a, **k):
        return None

    def __getattr__(self, n):
        return _Any()


def _fake_modules(tempdir):
    bpy = types.ModuleType("bpy")
    bpy.types = types.SimpleNamespace(PropertyGroup=object, Operator=object, Object=object)
    bpy.props = _Any()
    bpy.app = types.SimpleNamespace(tempdir=str(tempdir), background=True, timers=_Any())
    bpy.data = _Any()
    bpy.utils = _Any()
    mods = {"bpy": bpy, "bmesh": types.ModuleType("bmesh"), "bpy_extras": types.ModuleType("bpy_extras")}
    mods["bpy_extras.view3d_utils"] = types.ModuleType("bpy_extras.view3d_utils")
    mods["bpy_extras"].view3d_utils = mods["bpy_extras.view3d_utils"]
    mm = types.ModuleType("mathutils")
    mm.Vector = object
    bvh = types.ModuleType("mathutils.bvhtree")
    bvh.BVHTree = object
    geo = types.ModuleType("mathutils.geometry")
    geo.intersect_point_line = lambda *a: None
    mods.update({"mathutils": mm, "mathutils.bvhtree": bvh, "mathutils.geometry": geo})
    return mods


@pytest.fixture
def ops(tmp_path, monkeypatch):
    mods = _fake_modules(tmp_path)
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)
    for k in [k for k in sys.modules if k == "fymesher_blender" or k.startswith("fymesher_blender.")]:
        monkeypatch.delitem(sys.modules, k)
    # import operators isolated: a bare package stands in for __init__.py, which would load every add-on module
    pkg = types.ModuleType("fymesher_blender")
    pkg.__path__ = [str(ADDON / "fymesher_blender")]
    monkeypatch.setitem(sys.modules, "fymesher_blender", pkg)
    m = importlib.import_module("fymesher_blender.operators")
    yield m
    for k in [k for k in sys.modules if k == "fymesher_blender" or k.startswith("fymesher_blender.")]:
        sys.modules.pop(k, None)


def _left(tmp_path):
    return [p for p in os.listdir(tmp_path) if p.startswith("fym_preview_")]


def test_failed_cli_removes_temp_dir(ops, tmp_path, monkeypatch):
    monkeypatch.setattr(ops, "fymesher_exe", lambda: "/bin/fymesher")
    monkeypatch.setattr(ops, "_mesh_arrays", lambda obj: (_Arr(), _Arr()))
    monkeypatch.setattr(ops.guides_io, "write_obj", lambda *a, **k: None)
    monkeypatch.setattr(ops, "build_guides", lambda obj: {})
    monkeypatch.setattr(ops.guides_io, "dumps", lambda g: "{}")

    def boom(cmd, timeout_s=0):
        raise RuntimeError("cli failed")

    monkeypatch.setattr(ops.commands, "run_checked", boom)
    with pytest.raises(RuntimeError, match="cli failed"):
        ops.run_preview(types.SimpleNamespace(name="o"), 100)
    assert _left(tmp_path) == []


class _Arr:
    def tolist(self):
        return []
