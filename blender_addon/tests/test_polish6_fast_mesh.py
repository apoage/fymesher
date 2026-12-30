"""FYM-POLISH6: new_mesh / mesh_from_glb remove the bpy mesh they allocated when a later step fails.

Runs without Blender: an explicit fake `bpy` (no MagicMock) is installed while fast_mesh is loaded. Failure injection
targets the real call path: the `attributes['position'].data` write (new_mesh) and the split-normal write
(`attributes.new` + `normals_split_custom_set`, mesh_from_glb)."""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

PKG = Path(__file__).resolve().parents[1] / "fymesher_blender"


class _Data:
    def __init__(self, owner, key):
        self.owner, self.key = owner, key

    def foreach_set(self, field, arr):
        if self.owner.fail_on == self.key:
            if self.owner.fail_with is not None:
                raise self.owner.fail_with
            raise RuntimeError(f"injected failure writing {self.key}")


class _Attrs:
    def __init__(self, owner):
        self.owner, self.items = owner, {}

    def __getitem__(self, k):
        if k not in self.items:
            self.items[k] = types.SimpleNamespace(data=_Data(self.owner, k), domain="POINT", data_type="FLOAT")
        return self.items[k]

    def get(self, k):
        return self.items.get(k)

    def new(self, name, dt, dom):
        if self.owner.fail_on == "attr_new":
            raise RuntimeError("injected attributes.new failure")
        self.items[name] = types.SimpleNamespace(data=_Data(self.owner, name), domain=dom, data_type=dt)
        return self.items[name]

    def remove(self, a):
        for k, v in list(self.items.items()):
            if v is a:
                del self.items[k]


class _Adder:
    def __init__(self):
        self.n = 0

    def add(self, n):
        self.n += n

    def foreach_set(self, *a):
        pass

    def __len__(self):
        return self.n


class _Mats(list):
    pass


class FakeMesh:
    fail_on = None  # class-level switch set by the tests
    fail_with = None  # the exception object foreach_set raises (None: a fresh RuntimeError)

    def __init__(self, name):
        self.name = name
        self.vertices, self.edges, self.loops, self.polygons = _Adder(), _Adder(), _Adder(), _Adder()
        self.attributes = _Attrs(self)
        self.uv_layers = []
        self.color_attributes = {}
        self.materials = _Mats()
        self.has_custom_normals = False

    def update(self, **kw):
        pass

    def validate(self, **kw):
        pass

    def normals_split_custom_set(self, n):
        if self.fail_on == "split":
            raise RuntimeError("injected normals_split_custom_set failure")


class FakeMeshes:
    def __init__(self):
        self.d = {}

    def new(self, name):
        nm, i = name, 0
        while nm in self.d:
            i += 1
            nm = f"{name}.{i:03d}"
        self.d[nm] = FakeMesh(nm)
        return self.d[nm]

    def remove(self, me):
        del self.d[me.name]

    def snapshot(self):
        return {k: id(v) for k, v in self.d.items()}


@pytest.fixture()
def fm(monkeypatch):
    bpy = types.ModuleType("bpy")
    bpy.data = types.SimpleNamespace(meshes=FakeMeshes(), materials=types.SimpleNamespace(get=lambda n: None))
    pkg = types.ModuleType("fymesher_blender_p6")
    pkg.__path__ = [str(PKG)]
    monkeypatch.setitem(sys.modules, "bpy", bpy)
    monkeypatch.setitem(sys.modules, "fymesher_blender_p6", pkg)
    mods = {}
    for n in ("fast_io", "fast_mesh"):
        spec = importlib.util.spec_from_file_location(f"fymesher_blender_p6.{n}", PKG / f"{n}.py")
        m = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, m)
        spec.loader.exec_module(m)
        mods[n] = m
    FakeMesh.fail_on = None
    yield mods["fast_mesh"], mods["fast_io"], bpy
    FakeMesh.fail_on = None


def _md(fio):
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    return fio.MeshData(pos, np.array([0, 1, 2], dtype=np.int32), np.array([3], dtype=np.int32))


def _glb(fio, normals=True):
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    nrm = np.tile(np.array([0, 0, 1], dtype=np.float32), (3, 1)) if normals else None
    return fio.GlbMesh(pos, np.array([[0, 1, 2]], dtype=np.int32), np.zeros(1, dtype=np.int32), [], [], None, nrm, None)


def test_new_mesh_success_keeps_mesh(fm):
    mod, fio, bpy = fm
    me = mod.new_mesh("owned", _md(fio))
    assert bpy.data.meshes.d == {"owned": me}


def test_new_mesh_position_write_failure_removes_mesh(fm):
    mod, fio, bpy = fm
    before = bpy.data.meshes.snapshot()
    FakeMesh.fail_on = "position"
    with pytest.raises(RuntimeError, match="injected failure writing position"):
        mod.new_mesh("owned", _md(fio))
    assert bpy.data.meshes.snapshot() == before
    FakeMesh.fail_on = None
    mod.new_mesh("owned", _md(fio))
    assert list(bpy.data.meshes.d) == ["owned"]  # no owned.001 from a leaked first attempt


def test_new_mesh_failure_keeps_same_exception_identity(fm, monkeypatch):
    mod, fio, bpy = fm
    boom = RuntimeError("same object")
    FakeMesh.fail_on = "position"
    monkeypatch.setattr(FakeMesh, "fail_with", boom)
    with pytest.raises(RuntimeError) as ei:
        mod.new_mesh("owned", _md(fio))
    assert ei.value is boom
    assert not bpy.data.meshes.d


def test_mesh_from_glb_position_failure_removes_mesh(fm):
    mod, fio, bpy = fm
    pre = bpy.data.meshes.new("other")
    before = bpy.data.meshes.snapshot()
    FakeMesh.fail_on = "position"
    with pytest.raises(RuntimeError):
        mod.mesh_from_glb("owned", _glb(fio))
    assert bpy.data.meshes.snapshot() == before and bpy.data.meshes.d["other"] is pre


def test_mesh_from_glb_split_normals_failure_removes_mesh(fm):
    mod, fio, bpy = fm
    before = bpy.data.meshes.snapshot()
    FakeMesh.fail_on = "attr_new"  # attributes.new raises (caught inside), then normals_split_custom_set is reached
    # make the fallback fail too: both paths of the same call chain
    orig_set = FakeMesh.normals_split_custom_set

    def failing(self, n):
        raise RuntimeError("injected split failure")

    FakeMesh.normals_split_custom_set = failing
    try:
        with pytest.raises(RuntimeError, match="injected split failure"):
            mod.mesh_from_glb("owned", _glb(fio))
    finally:
        FakeMesh.normals_split_custom_set = orig_set
    assert bpy.data.meshes.snapshot() == before
    FakeMesh.fail_on = None
    mod.mesh_from_glb("owned", _glb(fio))
    assert list(bpy.data.meshes.d) == ["owned"]


def test_mesh_from_glb_success_keeps_mesh(fm):
    mod, fio, bpy = fm
    FakeMesh.fail_on = "attr_new"
    me = mod.mesh_from_glb("owned", _glb(fio, normals=False))
    assert bpy.data.meshes.d == {"owned": me}
