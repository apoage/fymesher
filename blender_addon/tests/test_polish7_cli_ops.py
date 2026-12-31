"""FYM-POLISH7: cli_ops error paths (scratch-dir leak of function search, OSError in UV unwrap).

cli_ops needs bpy; this test loads the real source file with explicit fakes for bpy, operators and mesh_bridge
(no MagicMock) inside a private package, and restores sys.modules afterwards."""

import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest

PKG_DIR = Path(__file__).resolve().parents[1] / "fymesher_blender"
PKG = "_fym_polish7_pkg"


class _Prop:
    def __init__(self, *a, **k):
        self.default = k.get("default")


def _load(monkeypatch, tmp_path):
    bpy = types.ModuleType("bpy")
    bpy.types = types.SimpleNamespace(Operator=object, Panel=object)
    bpy.props = types.SimpleNamespace(EnumProperty=_Prop, IntProperty=_Prop, BoolProperty=_Prop,
                                      StringProperty=_Prop)
    bpy.app = types.SimpleNamespace(tempdir=str(tmp_path))
    bpy.data = types.SimpleNamespace(objects={})
    pkg = types.ModuleType(PKG)
    pkg.__path__ = [str(PKG_DIR)]
    fake_ops = types.ModuleType(f"{PKG}.operators")
    fake_bridge = types.ModuleType(f"{PKG}.mesh_bridge")
    fake_bridge.DEFAULT_TIMEOUT_S = 60
    monkeypatch.setitem(sys.modules, "bpy", bpy)
    monkeypatch.setitem(sys.modules, PKG, pkg)
    monkeypatch.setitem(sys.modules, f"{PKG}.operators", fake_ops)
    monkeypatch.setitem(sys.modules, f"{PKG}.mesh_bridge", fake_bridge)
    pkg.operators, pkg.mesh_bridge = fake_ops, fake_bridge
    for name in ("commands",):
        spec = importlib.util.spec_from_file_location(f"{PKG}.{name}", PKG_DIR / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, f"{PKG}.{name}", mod)
        spec.loader.exec_module(mod)
        setattr(pkg, name, mod)
    spec = importlib.util.spec_from_file_location(f"{PKG}.cli_ops", PKG_DIR / "cli_ops.py")
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, f"{PKG}.cli_ops", mod)
    spec.loader.exec_module(mod)
    return mod, fake_ops, fake_bridge


class _Obj:
    name = "Cube"
    matrix_world = None


class _Self:
    def __init__(self, **kw):
        self.reports = []
        self.__dict__.update(kw)

    def report(self, kind, msg):
        self.reports.append((kind, msg))


def test_function_search_failure_removes_scratch_dir(monkeypatch, tmp_path):
    mod, ops, bridge = _load(monkeypatch, tmp_path)
    cmd = mod.commands
    monkeypatch.setattr(cmd, "function_search_status", lambda: (True, ""))
    monkeypatch.setattr(cmd, "repo_root", lambda: tmp_path)
    monkeypatch.setattr(cmd, "structure_args", lambda *a, **k: ["x"])

    def boom(*a, **k):
        raise RuntimeError("cli failed")

    monkeypatch.setattr(cmd, "run_checked", boom)
    ops._active_mesh = lambda op, ctx: _Obj()
    ops._mesh_arrays = lambda obj: (_Arr(), _Arr())
    bridge.write_obj = lambda *a, **k: None
    bridge.find_spike_python = lambda: "py"
    bridge.find_cli = lambda: "cli"
    before = set(os.listdir(tmp_path))
    me = _Self(levels="min", split_parts=False, timeout_s=30)
    assert mod.FYM_OT_function_search.execute(me, None) == {"CANCELLED"}
    assert me.reports and me.reports[0][0] == {"ERROR"}
    assert set(os.listdir(tmp_path)) == before  # fym_fs_* dir removed


class _Arr:
    def tolist(self):
        return []


def test_uv_unwrap_reports_oserror_instead_of_raising(monkeypatch, tmp_path):
    mod, ops, _bridge = _load(monkeypatch, tmp_path)
    ops._active_mesh = lambda op, ctx: _Obj()
    monkeypatch.setattr(mod, "_source_data", lambda obj: ([], [], None))
    monkeypatch.setattr(mod.commands, "uv_args", lambda *a, **k: ["uv"])

    def disk_full(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(mod, "export_glb", disk_full)
    me = _Self(uv_set="0", texture_size=1024, margin_px=4, allow_open=False)
    assert mod.FYM_OT_uv_unwrap.execute(me, None) == {"CANCELLED"}
    assert me.reports == [({"ERROR"}, "disk full")]


def test_function_search_missing_level_obj_removes_scratch_dir(monkeypatch, tmp_path):
    mod, ops, bridge = _load(monkeypatch, tmp_path)
    cmd = mod.commands
    monkeypatch.setattr(cmd, "function_search_status", lambda: (True, ""))
    monkeypatch.setattr(cmd, "repo_root", lambda: tmp_path)
    monkeypatch.setattr(cmd, "structure_args", lambda py, run, src, out, *a, **k: [out])
    monkeypatch.setattr(cmd, "structure_levels", lambda program: program["levels"])

    def writes_program_only(args, **k):
        os.makedirs(args[0])
        Path(args[0], "program.json").write_text('{"levels": [{"level": "min", "obj": "gone.obj"}]}')

    def read_obj(path):
        with open(path):
            raise AssertionError("the OBJ must be missing")

    monkeypatch.setattr(cmd, "run_checked", writes_program_only)
    ops._active_mesh = lambda op, ctx: _Obj()
    ops._mesh_arrays = lambda obj: (_Arr(), _Arr())
    bridge.write_obj = lambda *a, **k: None
    bridge.find_spike_python = lambda: "py"
    bridge.find_cli = lambda: "cli"
    bridge.read_poly_obj = read_obj
    before = set(os.listdir(tmp_path))
    me = _Self(levels="min", split_parts=False, timeout_s=30)
    assert mod.FYM_OT_function_search.execute(me, None) == {"CANCELLED"}
    assert me.reports and me.reports[0][0] == {"ERROR"} and "gone.obj" in me.reports[0][1]
    assert set(os.listdir(tmp_path)) == before


def test_function_search_reports_comparisons_and_incomplete_levels(monkeypatch, tmp_path):
    mod, ops, bridge = _load(monkeypatch, tmp_path)
    cmd = mod.commands
    monkeypatch.setattr(cmd, "function_search_status", lambda: (True, ""))
    monkeypatch.setattr(cmd, "repo_root", lambda: tmp_path)
    monkeypatch.setattr(cmd, "structure_args", lambda py, run, src, out, *a, **k: [out])

    def write_report(args, **kw):
        os.makedirs(args[0])
        Path(args[0], "program.json").write_text('''{"levels": [
            {"level":"24", "obj":"a.obj", "comparison":{"selected":"plain", "why":"program worse"}},
            {"level":"12", "obj":"b.obj", "comparison":{"selected":"program"}, "cook_failures":["bad input"]},
            {"level":"8", "obj":"c.obj", "comparison":{"why":"missing score"}}]}''')

    class Object(dict):
        name = "Cube"
        matrix_world = []

    monkeypatch.setattr(cmd, "run_checked", write_report)
    ops._active_mesh = lambda op, ctx: Object()
    ops._mesh_arrays = lambda obj: (_Arr(), _Arr())
    ops._new_object = lambda *args: Object()
    bridge.write_obj = lambda *args: None
    bridge.find_spike_python = lambda: "py"
    bridge.find_cli = lambda: "cli"
    bridge.read_poly_obj = lambda path: ([], [])
    me = _Self(levels="24,12,8", split_parts=False, timeout_s=30)
    assert mod.FYM_OT_function_search.execute(me, None) == {"FINISHED"}
    kind, msg = me.reports[-1]
    assert kind == {"INFO"} and "plain: program worse" in msg and "failed cooks: bad input" in msg
    assert msg.count("not compared") == 2
