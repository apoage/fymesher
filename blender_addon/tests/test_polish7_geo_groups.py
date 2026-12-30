"""geo_groups: a build that raises part-way must not leave a half-built node group behind.

Runs without Blender: explicit fakes stand in for the bpy classes used by the select-by-label builder.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parents[1] / "fymesher_blender" / "geo_groups.py"


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _Nodes:
    def __init__(self, fail_on):
        self.fail_on = fail_on
        self.created = []

    def new(self, kind):
        if kind == self.fail_on:
            raise RuntimeError("boom " + kind)
        self.created.append(kind)
        return _Obj(location=None, inputs={}, outputs={})

    def clear(self):
        self.created.clear()


class _Interface:
    def new_socket(self, *a, **k):
        return _Obj(default_value=None)

    def clear(self):
        pass


class _Tree:
    def __init__(self, name, fail_on=None):
        self.name = name
        self.bl_idname = "GeometryNodeTree"
        self.nodes = _Nodes(fail_on)
        self.links = _Obj()
        self.interface = _Interface()


class _NodeGroups:
    def __init__(self, fail_on):
        self.fail_on = fail_on
        self.items = {}

    def get(self, name):
        return self.items.get(name)

    def new(self, name, idname):
        t = _Tree(name, self.fail_on)
        self.items[name] = t
        return t

    def remove(self, tree):
        del self.items[tree.name]


@pytest.fixture()
def gg(monkeypatch):
    fake = types.ModuleType("bpy")
    fake.types = types.SimpleNamespace(NodeTree=object, Material=object, Modifier=object, Object=object)
    fake.data = types.SimpleNamespace(node_groups=_NodeGroups("FunctionNodeCompare"))
    monkeypatch.setitem(sys.modules, "bpy", fake)
    spec = importlib.util.spec_from_file_location("_polish7_geo_groups", MODULE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, fake


def test_failed_build_removes_half_built_group(gg):
    mod, bpy = gg
    with pytest.raises(RuntimeError, match="boom"):
        mod.ensure_select_by_label_group()
    assert bpy.data.node_groups.get(mod.GROUP_SELECT) is None


def test_failed_rebuild_removes_cleared_group(gg):
    mod, bpy = gg
    bpy.data.node_groups.new(mod.GROUP_SELECT, "GeometryNodeTree")
    with pytest.raises(RuntimeError, match="boom"):
        mod.ensure_select_by_label_group(rebuild=True)
    assert bpy.data.node_groups.get(mod.GROUP_SELECT) is None


def test_reuse_path_keeps_existing_group(gg):
    mod, bpy = gg
    existing = bpy.data.node_groups.new(mod.GROUP_SELECT, "GeometryNodeTree")
    assert mod.ensure_select_by_label_group() is existing
    assert bpy.data.node_groups.get(mod.GROUP_SELECT) is existing


def test_same_named_shader_tree_is_neither_cleared_nor_removed(gg):
    mod, bpy = gg
    theirs = bpy.data.node_groups.new(mod.GROUP_SELECT, "ShaderNodeTree")
    theirs.bl_idname = "ShaderNodeTree"
    theirs.nodes.created.append("ShaderNodeValue")
    for rebuild in (False, True):
        with pytest.raises(TypeError, match="not a geometry node tree"):
            mod.ensure_select_by_label_group(rebuild=rebuild)
        assert bpy.data.node_groups.get(mod.GROUP_SELECT) is theirs
        assert theirs.nodes.created == ["ShaderNodeValue"]
