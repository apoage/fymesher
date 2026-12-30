"""POLISH6: write_mesh_attribute validates before mutating; protect reads reject bad domains/shapes.

Runs without Blender: attributes.py is loaded under a private fake package with concrete fake
bpy / bmesh modules (bpy.types.Operator is a real class; no MagicMock).
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "fymesher_blender" / "attributes.py"
PKG = "_fym_polish6_pkg"


class _Props:
    def __getattr__(self, _name):
        return lambda *a, **k: None


class _Operator:
    def report(self, *_a, **_k):
        pass


def _load():
    bpy = types.ModuleType("bpy")
    bpy.types = types.SimpleNamespace(
        Operator=_Operator, Mesh=object, Object=object, Attribute=object
    )
    bpy.props = _Props()
    bpy.utils = types.SimpleNamespace(register_class=lambda c: None, unregister_class=lambda c: None)
    bpy.data = types.SimpleNamespace(meshes=None, objects={})
    bpy.context = types.SimpleNamespace()
    bmesh = types.ModuleType("bmesh")
    pkg = types.ModuleType(PKG)
    pkg.__path__ = []
    saved = {k: sys.modules.get(k) for k in ("bpy", "bmesh", PKG)}
    names = ["commands", "geo_groups", "guides_io", "mesh_bridge", "operators"]
    for n in names:
        saved[f"{PKG}.{n}"] = sys.modules.get(f"{PKG}.{n}")
        m = types.ModuleType(f"{PKG}.{n}")
        sys.modules[f"{PKG}.{n}"] = m
        setattr(pkg, n, m)
    sys.modules.update({"bpy": bpy, "bmesh": bmesh, PKG: pkg})
    try:
        spec = importlib.util.spec_from_file_location(f"{PKG}.attributes", SRC)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f"{PKG}.attributes"] = mod
        spec.loader.exec_module(mod)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
        sys.modules.pop(f"{PKG}.attributes", None)
    return mod


attrs = _load()

_FIELD_W = {"value": 1, "vector": None, "color": 4}


class FakeData:
    def __init__(self, attr):
        self.attr = attr

    def __len__(self):
        return self.attr.n

    def foreach_set(self, field, arr):
        arr = np.asarray(arr)
        expect = self.attr.n * self.attr.width
        if arr.size != expect or arr.ndim != 1:
            raise RuntimeError(f"foreach_set length {arr.size} != {expect}")
        self.attr.store = arr.copy()

    def foreach_get(self, field, arr):
        arr[...] = self.attr.store.reshape(arr.shape).astype(arr.dtype)


class FakeAttr:
    WIDTH = {"FLOAT_VECTOR": 3, "FLOAT_COLOR": 4, "BYTE_COLOR": 4, "FLOAT2": 2}

    def __init__(self, name, data_type, domain, n):
        self.name, self.data_type, self.domain, self.n = name, data_type, domain, n
        self.width = self.WIDTH.get(data_type, 1)
        self.store = np.zeros(n * self.width, dtype=np.float32)
        self.data = FakeData(self)


class FakeAttrs:
    def __init__(self, me):
        self.me, self.items, self.log = me, {}, []

    def get(self, name):
        for a in self.items.values():
            if a.name == name:
                return a
        return None

    def new(self, name, type, domain):  # noqa: A002
        a = FakeAttr(name, type, domain, self.me.count(domain))
        self.items[id(a)] = a
        self.log.append(("new", name))
        return a

    def remove(self, a):
        self.log.append(("remove", a.name))
        del self.items[id(a)]


class FakeMesh:
    """Cube: 8 verts, 12 edges, 6 faces, 24 corners."""

    def __init__(self):
        self.vertices, self.edges = [0] * 8, [0] * 12
        self.polygons, self.loops = [0] * 6, [0] * 24
        self.attributes = FakeAttrs(self)

    def count(self, domain):
        return {"POINT": 8, "EDGE": 12, "FACE": 6, "CORNER": 24}[domain]

    def update(self):
        pass


def _mesh_with_face_attr():
    me = FakeMesh()
    attrs.write_mesh_attribute(me, "w", "FACE", "FLOAT", [1, 2, 3, 4, 5, 6])
    me.attributes.log.clear()
    return me


def _face_intact(me):
    a = me.attributes.get("w")
    assert a is not None and a.domain == "FACE" and a.data_type == "FLOAT"
    assert a.store.tolist() == [1, 2, 3, 4, 5, 6]
    assert me.attributes.log == []


@pytest.mark.parametrize(
    "domain,dtype,values",
    [
        ("POINT", "INT", [1, 2, 3]),
        ("POINT", "FLOAT", ["a"] * 8),
        ("POINT", "FLOAT", [[2] * 4] * 2),
        ("EDGE", "FLOAT_VECTOR", [[0, 0, 0]] * 5),
        ("CORNER", "FLOAT_COLOR", [[1, 1, 1, 1]] * 3),
        ("FACE", "FLOAT_COLOR", [[1, 1, 1]] * 6),
        ("FACE", "FLOAT2", [[1, 2, 3]] * 6),
        ("POINT", "FLOAT", [float("nan")] * 8),
    ],
)
def test_bad_values_rejected_before_any_mutation(domain, dtype, values):
    me = _mesh_with_face_attr()
    # same name, different domain: old code deleted the FACE attribute first
    with pytest.raises(ValueError):
        attrs.write_mesh_attribute(me, "w", domain, dtype, values)
    _face_intact(me)


def test_failure_during_write_keeps_original(monkeypatch):
    me = _mesh_with_face_attr()

    def boom(self, field, arr):
        raise RuntimeError("boom")

    monkeypatch.setattr(FakeData, "foreach_set", boom)
    with pytest.raises(RuntimeError):
        attrs.write_mesh_attribute(me, "w", "POINT", "FLOAT", [0.0] * 8)
    a = me.attributes.get("w")
    assert a is not None and a.domain == "FACE"
    assert me.attributes.get("w.fym_tmp") is None


def test_valid_domain_change_swaps_and_removes_temp():
    me = _mesh_with_face_attr()
    a = attrs.write_mesh_attribute(me, "w", "POINT", "FLOAT", list(range(8)))
    assert a.domain == "POINT" and a.name == "w"
    assert me.attributes.get("w.fym_tmp") is None
    assert len(me.attributes.items) == 1


def test_valid_same_type_overwrite_and_flat_vector():
    me = _mesh_with_face_attr()
    attrs.write_mesh_attribute(me, "w", "FACE", "FLOAT", [6, 5, 4, 3, 2, 1])
    assert me.attributes.get("w").store.tolist() == [6, 5, 4, 3, 2, 1]
    a = attrs.write_mesh_attribute(me, "v", "POINT", "FLOAT_VECTOR", [0.5] * 24)
    assert a.store.size == 24


def _protect_mesh(domain, dtype, n):
    me = FakeMesh()
    me.polygons = [types.SimpleNamespace(vertices=[0, 1, 2, 3]) for _ in range(6)]
    me.attributes.new("fym_protect", dtype, domain)
    assert me.attributes.get("fym_protect").n == n
    return me


def test_protect_read_default_and_valid_unchanged():
    me = FakeMesh()
    me.polygons = [types.SimpleNamespace(vertices=[0, 1, 2, 3]) for _ in range(6)]
    assert attrs.read_polygon_protect_weights(me) == [1.0] * 6
    attrs.write_mesh_attribute(me, "fym_protect", "POINT", "FLOAT", [2.0, 4.0] + [0.0] * 6)
    assert attrs.read_polygon_protect_weights(me) == [1.5] * 6
    attrs.write_mesh_attribute(me, "fym_protect", "FACE", "FLOAT", [1, 2, 3, 4, 5, -1])
    assert attrs.read_polygon_protect_weights(me) == [1, 2, 3, 4, 5, 0.0]


def test_protect_read_rejects_edge_scalar_and_point_vector():
    me = _protect_mesh("EDGE", "FLOAT", 12)
    with pytest.raises(ValueError):
        attrs.read_polygon_protect_weights(me)
    me = _protect_mesh("POINT", "FLOAT_VECTOR", 8)
    with pytest.raises(ValueError):
        attrs.read_polygon_protect_weights(me)


def test_swap_leaves_a_foreign_temp_named_attribute_alone():
    me = _mesh_with_face_attr()
    attrs.write_mesh_attribute(me, "w.fym_tmp", "EDGE", "FLOAT", [7.0] * 12)
    a = attrs.write_mesh_attribute(me, "w", "POINT", "FLOAT", list(range(8)))
    assert a.name == "w" and a.domain == "POINT"
    other = me.attributes.get("w.fym_tmp")
    assert other is not None and other.domain == "EDGE" and other.store.tolist() == [7.0] * 12
    assert len(me.attributes.items) == 2


def test_protect_read_rejects_face_float2_instead_of_defaulting():
    me = _protect_mesh("FACE", "FLOAT2", 6)
    with pytest.raises(ValueError):
        attrs.read_polygon_protect_weights(me)
