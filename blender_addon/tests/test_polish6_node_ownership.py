"""FYM-POLISH6: node cache-dir and output-object ownership in nodes.py (real nodes.py, explicit fake bpy)."""

from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest

NODES_PY = Path(__file__).resolve().parents[1] / "fymesher_blender" / "nodes.py"


class _FakeMatrix:
    def copy(self):
        return self


class _FakeData:
    def __init__(self, nv=0, nf=0):
        self.vertices = [0] * nv
        self.polygons = [0] * nf

    def copy(self):
        return _FakeData(len(self.vertices), len(self.polygons))

    def from_pydata(self, v, e, f):
        self.vertices = list(v)
        self.polygons = list(f)

    def update(self):
        pass


class _FakeObject(dict):
    def __init__(self, name, data, type_="MESH"):
        super().__init__()
        self.name = name
        self.data = data
        self.type = type_
        self.matrix_world = _FakeMatrix()


class _Registry:
    def __init__(self):
        self.items = {}

    def get(self, name):
        return self.items.get(name)

    def remove(self, obj, do_unlink=True):
        self.items.pop(obj.name, None)

    def new(self, name, data=None):
        if name in self.items:
            raise AssertionError(f"fake bpy: duplicate name {name}")
        if isinstance(data, _FakeData) or data is None:
            self.items[name] = _FakeObject(name, data)
            return self.items[name]
        raise AssertionError("unexpected new()")

    def link(self, obj):
        self.items[obj.name] = obj


class _MeshRegistry(_Registry):
    def new(self, name):
        d = _FakeData()
        d.name = name
        return d


class _PropFactory:
    def __getattr__(self, _name):
        return lambda *a, **k: None


class _Base:
    pass


class _FakeOperator(_Base):
    def __init__(self):
        self.reports = []

    def report(self, kinds, msg):
        self.reports.append((kinds, msg))


def _make_bpy(tempdir):
    bpy = types.ModuleType("bpy")
    t = types.SimpleNamespace(
        NodeTree=type("NodeTree", (_Base,), {}),
        Node=type("Node", (_Base,), {}),
        NodeSocket=type("NodeSocket", (_Base,), {}),
        Operator=_FakeOperator,
        Menu=type("Menu", (_Base,), {}),
        Panel=type("Panel", (_Base,), {}),
        Object=_FakeObject,
    )
    bpy.types = t
    bpy.props = _PropFactory()
    bpy.app = types.SimpleNamespace(tempdir=str(tempdir))
    bpy.utils = types.SimpleNamespace(register_class=lambda c: None, unregister_class=lambda c: None)
    bpy.path = types.SimpleNamespace(abspath=lambda p: p)
    objs = _Registry()
    bpy.data = types.SimpleNamespace(objects=objs, meshes=_MeshRegistry(), node_groups=[])
    bpy.context = types.SimpleNamespace(collection=types.SimpleNamespace(objects=objs))
    return bpy


@pytest.fixture
def env(tmp_path, monkeypatch):
    temp = tmp_path / "blender_tmp"
    temp.mkdir()
    bpy = _make_bpy(temp)
    pkg = types.ModuleType("fymesher_blender")
    pkg.__path__ = [str(NODES_PY.parent)]
    for sub in ("attributes", "mesh_bridge"):
        monkeypatch.setitem(sys.modules, f"fymesher_blender.{sub}", types.ModuleType(f"fymesher_blender.{sub}"))
    monkeypatch.setitem(sys.modules, "fymesher_blender", pkg)
    # nodes.py reads real tables from schema (SOCKET_COLORS, ...): load the real module, not a stub
    schema_spec = importlib.util.spec_from_file_location("fymesher_blender.schema", NODES_PY.parent / "schema.py")
    schema = importlib.util.module_from_spec(schema_spec)
    monkeypatch.setitem(sys.modules, "fymesher_blender.schema", schema)
    schema_spec.loader.exec_module(schema)
    pkg.schema = schema
    monkeypatch.setitem(sys.modules, "bpy", bpy)
    spec = importlib.util.spec_from_file_location("fymesher_blender.nodes", NODES_PY)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "fymesher_blender.nodes", mod)
    spec.loader.exec_module(mod)
    return types.SimpleNamespace(mod=mod, bpy=bpy, temp=temp, tmp=tmp_path)


def _clear(env, cache_dir):
    mod = env.mod
    tree = types.SimpleNamespace(name="T", cache_dir=str(cache_dir), nodes=[])
    mod._active_fym_tree = lambda ctx, name="": tree
    op = mod.FYM_OT_nodes_clear_cache()
    op.tree_name = ""  # a bpy property on the real operator
    assert op.execute(None) == {"FINISHED"}
    return tree


def _mk_cache(parent, name="fym_nodes_cache_abc", marked=True):
    d = parent / name
    d.mkdir()
    (d / "payload.txt").write_text("x")
    if marked:
        (d / ".fymesher_owned").write_text("m")
    return d


def test_clear_removes_owned_marked_dir(env):
    d = _mk_cache(env.temp)
    tree = _clear(env, d)
    assert not d.exists()
    assert tree.cache_dir == ""


def test_clear_keeps_unmarked_prefixed_dir(env):
    d = _mk_cache(env.temp, marked=False)
    _clear(env, d)
    assert (d / "payload.txt").exists()


def test_clear_keeps_prefixed_dir_outside_blender_temp(env):
    other = env.tmp / "elsewhere"
    other.mkdir()
    d = _mk_cache(other)
    _clear(env, d)
    assert (d / "payload.txt").exists() and (d / ".fymesher_owned").exists()


def test_clear_refuses_trailing_slash_symlink_alias(env):
    target = _mk_cache(env.temp)
    alias = env.tmp / "scratch_alias"
    os.symlink(target, alias)
    _clear(env, str(alias) + "/")
    assert (target / "payload.txt").exists()
    assert (target / ".fymesher_owned").exists()
    assert alias.is_symlink()


def test_clear_refuses_plain_symlink_alias_and_keeps_it(env):
    target = _mk_cache(env.temp)
    alias = env.tmp / "fym_nodes_cache_alias"
    os.symlink(target, alias)
    _clear(env, alias)
    assert (target / ".fymesher_owned").exists()
    assert alias.is_symlink()


def test_ensure_does_not_reuse_foreign_dir_and_marks_new_one(env):
    foreign = _mk_cache(env.temp, "fym_nodes_cache_foreign", marked=False)
    tree = types.SimpleNamespace(cache_dir=str(foreign))
    got = env.mod._ensure_tree_cache_dir(tree)
    assert got != foreign
    assert (got / ".fymesher_owned").is_file()
    assert os.path.realpath(got.parent) == os.path.realpath(env.temp)
    assert (foreign / "payload.txt").exists()
    # an owned dir is reused
    assert env.mod._ensure_tree_cache_dir(tree) == got


def _src(env):
    return _FakeObject("Src", _FakeData(3, 1))


def _upsert(env, name, key="k1"):
    return env.mod._upsert_output_object(
        name, _src(env), [(0, 0, 0), (1, 0, 0), (0, 1, 0)], [[0, 1, 2]], cache_key=key, run_summary={}
    )


def test_output_unmarked_object_is_not_replaced(env):
    foreign = _FakeObject("Out", _FakeData(3, 1))
    env.bpy.data.objects.items["Out"] = foreign
    ob = _upsert(env, "Out")
    assert env.bpy.data.objects.get("Out") is foreign
    assert ob is not foreign and ob.name == "Out.001"
    assert ob["fym_node_cache_key"] == "k1"


def test_output_marked_reused_and_stale_replaced(env):
    first = _upsert(env, "Out", "k1")
    assert _upsert(env, "Out", "k1") is first
    second = _upsert(env, "Out", "k2")
    assert second is not first and second.name == "Out"
    assert env.bpy.data.objects.get("Out") is second


def test_preview_unmarked_kept_and_marked_replaced(env):
    mod = env.mod
    foreign = _FakeObject("Prev", _FakeData(3, 1))
    env.bpy.data.objects.items["Prev"] = foreign
    kw = dict(t2p=None, areas=None, edge_keys=[], n_polys=1, verts=None, tris=None,
              scores_path=None, features_path=None, cache_key="k", run_summary={})
    ob = mod._upsert_attribute_preview_object("Prev", _src(env), **kw)
    assert env.bpy.data.objects.get("Prev") is foreign
    assert ob.name == "Prev.001"
    ob2 = mod._upsert_attribute_preview_object("Prev.001", _src(env), **kw)
    assert ob2.name == "Prev.001" and ob2 is not ob
    assert ob2["fym_node_preview"]


def test_clear_refuses_a_symlinked_marker(env):
    d = _mk_cache(env.temp, marked=False)
    real_marker = env.tmp / "somebody_elses_marker"
    real_marker.write_text("m")
    os.symlink(real_marker, d / ".fymesher_owned")
    _clear(env, d)
    assert (d / "payload.txt").exists()
    assert env.mod._owned_cache_dir(str(d)) is None
