"""FYM-FIX36 + AGY-FIX236: a finished Live job replaces the box's previous Live result only once the new result is
complete, and a failed import rolls back ONLY objects this import explicitly owns (never objects created by Blender
depsgraph handlers or by the global-diff `cli_ops.import_glb` fallback). No Blender needed: the real functions of
mesh_panel.py (picked by AST, unchanged) run against a small fake `bpy` with Blender's '.NNN' name-collision rule."""
from __future__ import annotations

import __future__
import ast
import json
import os
import shlex
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from fymesher_blender import commands, meshing

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "blender_addon" / "fymesher_blender"
NAMES = ("key_of", "_collection_of", "_tag", "previous_live_results", "_capture_previous", "_commit_replace",
         "_replace_previous", "_rollback", "_settle_name", "_place", "_link_mesh_object", "_poly_object",
         "_result_object", "_material_resolver", "_native_glb_ok", "_import_glb_owned", "_import_glb",
         "finish_job", "_finish_lod", "_finish_fsearch",
         # FYM-FIX322: notes under the result line; Live keeps edited results
         "_job_notes", "_store_notes", "_stamp_live", "_is_untouched", "_release_edited")


def _compile(path, names):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names}
    missing = sorted(set(names) - set(found))
    assert not missing, f"{path.name}: missing {missing}"
    mod = ast.Module(body=[found[n] for n in names], type_ignores=[])
    return compile(mod, str(path), "exec", flags=__future__.annotations.compiler_flag, dont_inherit=True)


def _safety():
    from fymesher_blender import safety
    return safety


_CLI = {}
exec(_compile(PKG / "cli_ops.py", ("_base_name",)), _CLI)


# ---- fake bpy ---------------------------------------------------------------------------------------------------

class _M:
    def __init__(self, tag):
        self.tag = tag

    def copy(self):
        return _M(self.tag)

    def __eq__(self, other):
        return isinstance(other, _M) and other.tag == self.tag


class _Links:
    def __init__(self, on_link=None):
        self._list = []
        self._on_link = on_link

    def link(self, x):
        if self._on_link is not None:
            self._on_link(x)
        assert x not in self, "linked twice"
        self._list.append(x)

    def unlink(self, x):
        self._list = [y for y in self._list if y is not x]

    def __iter__(self):
        return iter(list(self._list))

    def __len__(self):
        return len(self._list)

    def __contains__(self, x):
        return any(y is x for y in self._list)


class _Props:
    def __init__(self):
        self._props = {}

    def __getitem__(self, k):
        return self._props[k]

    def __setitem__(self, k, v):
        self._props[k] = v

    def get(self, k, default=None):
        return self._props.get(k, default)


class _ID(_Props):
    def __init__(self, reg, name):
        super().__init__()
        self._reg, self._name, self.removed = reg, None, False
        reg._items.append(self)
        self.name = name

    @property
    def name(self):
        return self._name

    @name.setter
    def name(self, v):
        self._name = self._reg.unique(v, self)


class _Mesh(_ID):
    def __init__(self, reg, name, faces=0):
        super().__init__(reg, name)
        self.polygons = [None] * int(faces)
        self.materials = []
        self.on_update = None

    def from_pydata(self, vs, edges, fs):
        self.polygons = [None] * len(fs)

    def update(self):
        if self.on_update is not None:
            self.on_update(self)

    @property
    def users(self):
        return sum(1 for o in self._reg.bpy.data.objects if o.data is self)


class _Obj(_ID):
    def __init__(self, reg, name, data, type_):
        super().__init__(reg, name)
        self.data, self.type, self.matrix_world = data, type_, _M("identity")
        self.show_wire = self.show_all_edges = False

    @property
    def users_collection(self):
        return [c for c in self._reg.bpy.all_collections() if self in c.objects]


class _Coll(_ID):
    def __init__(self, reg, name):
        super().__init__(reg, name)
        self.objects, self.children = _Links(), _Links()


class _Reg:
    def __init__(self, bpy, kind):
        self.bpy, self.kind, self._items = bpy, kind, []

    def __iter__(self):
        return iter(list(self._items))

    def __len__(self):
        return len(self._items)

    def get(self, name):
        return next((i for i in self._items if i.name == name), None)

    def unique(self, want, me):
        taken = {i.name for i in self._items if i is not me}
        if want not in taken:
            return want
        base = _CLI["_base_name"](want)
        k = 1
        while f"{base}.{k:03d}" in taken:
            k += 1
        return f"{base}.{k:03d}"

    def new(self, name, data_or_faces=0):
        if self.kind == "collections":
            return _Coll(self, name)
        if self.kind == "objects":
            type_ = "MESH" if data_or_faces is not None else "EMPTY"
            return _Obj(self, name, data_or_faces, type_)
        return _Mesh(self, name, data_or_faces)

    def remove(self, idb, do_unlink=False):
        assert any(i is idb for i in self._items), f"{idb.name}: not in bpy.data.{self.kind}"
        if self.kind == "meshes":
            assert idb.users == 0, f"{idb.name}: removed while used"
        self._items = [i for i in self._items if i is not idb]
        idb.removed = True
        for c in self.bpy.all_collections():
            c.objects.unlink(idb)
            c.children.unlink(idb)


class FakeBpy:
    def __init__(self):
        self.data = SimpleNamespace(objects=_Reg(self, "objects"), meshes=_Reg(self, "meshes"),
                                    collections=_Reg(self, "collections"))
        scene_coll = SimpleNamespace(objects=_Links(), children=_Links(), get=lambda k, d=None: d)
        self.context = SimpleNamespace(scene=SimpleNamespace(collection=scene_coll, fymesher_wire=False))

    def all_collections(self):
        return [self.context.scene.collection, *self.data.collections]

    def new_object(self, name, faces, coll, type_="MESH"):
        me = _Mesh(self.data.meshes, name, faces) if type_ == "MESH" else None
        ob = _Obj(self.data.objects, name, me, type_)
        coll.objects.link(ob)
        return ob


class _Ctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


# ---- harness: the real finish functions with stubbed readers ---------------------------------------------------

class Harness:
    def __init__(self):
        self.bpy = bpy = FakeBpy()
        self.geo = {}  # result basename -> faces | exception
        self.glb = {}  # result basename -> faces | ("fallback", faces) | "empty" | exception
        self.stats_fail = self.restore_fail = False
        self.on_import = None  # optional callback simulating a Blender depsgraph handler during import
        self.coll = bpy.data.collections.new("Collection")
        bpy.context.scene.collection.children.link(self.coll)
        self.src = bpy.new_object("ico", 100, self.coll)
        self.src.matrix_world = _M("src")
        self.src.fymesher_mesh = SimpleNamespace(import_reduced=False)
        self.user = bpy.new_object("UserCube", 12, self.coll)
        self.import_times = []
        self.cli = SimpleNamespace(_base_name=_CLI["_base_name"], _source_data=lambda s: ([], [], None),
                                   name_uv_layers=lambda *a: None, restore_source_data=self._restore,
                                   import_glb=self._cli_import_glb)
        self.fast_io = SimpleNamespace(glb_info=self._glb_info, read_glb_full=lambda p: {"path": p})
        self.fast_mesh = SimpleNamespace(mesh_from_glb=self._mesh_from_glb)
        self.ns = {"bpy": bpy, "json": json, "os": os, "shlex": shlex, "time": time, "Path": Path,
                   "meshing": meshing, "commands": commands, "cli_ops": self.cli,
                   "fast_io": self.fast_io, "fast_mesh": self.fast_mesh,
                   "IMPORT_TIMES": self.import_times, "legacy_bridge": lambda: False, "_ctx": _Ctx,
                   "_read_result": lambda p, s: p, "_read_space": lambda p, s: ([], []),
                   "_stats": self._stats, "_check_exit": lambda job: {}, "source_file": lambda obj: None,
                   "safety": _safety(), "_carried": lambda src: [], "_live_print": self._live_print,
                   "_MATRIX_BOXES": ("lod", "fsearch")}
        exec(_compile(PKG / "mesh_panel.py", NAMES), self.ns)
        self.real_result_object = self.ns["_result_object"]
        self.real_import_glb_owned = self.ns["_import_glb_owned"]
        self.ns["_result_object"] = self._result_object
        self.ns["_import_glb_owned"] = self._import_glb_owned

    def _live_print(self, ob, with_matrix=False):
        """Stands in for the bpy fingerprint: name + face count are what these tests edit."""
        return f"{ob.name}|{len(ob.data.polygons)}"

    def _fire_handler(self, label):
        if self.on_import is not None:
            self.on_import(self, label)

    def _glb_info(self, path):
        v = self.glb[Path(path).name]
        if isinstance(v, tuple) and v[0] == "morph":
            return {"skins": False, "textures": False, "morph": True, "non_triangles": False,
                    "meshes": 1, "materials": []}
        return {"skins": False, "textures": False, "morph": False, "non_triangles": False,
                "meshes": 1, "materials": []}

    def _mesh_from_glb(self, name, g, materials=None):
        self._fire_handler(Path(g["path"]).name)
        v = self.glb[Path(g["path"]).name]
        if isinstance(v, BaseException):
            me = self.bpy.data.meshes.new(name, 3)
            self.bpy.data.meshes.remove(me)  # matches fast_mesh.mesh_from_glb discarding its own mesh
            raise v
        return self.bpy.data.meshes.new(name, v)

    def _cli_import_glb(self, context, path, name):
        """Mirrors cli_ops.py:90-105 global bpy.data.objects diff."""
        before = set(self.bpy.data.objects)
        self._fire_handler(Path(path).name)
        v = self.glb[Path(path).name]
        if isinstance(v, tuple) and v[0] == "morph":
            if v[1] == "empty":
                self.bpy.new_object(name + "_rig", 0, self.coll, "ARMATURE")
            else:
                self.bpy.new_object(name, v[1], self.coll)
        new = [o for o in self.bpy.data.objects if o not in before]
        meshes = [o for o in new if o.type == "MESH"]
        if not meshes:
            raise RuntimeError(f"the result {os.path.basename(path)} has no mesh")
        for i, o in enumerate(meshes):
            o.name = name if i == 0 else f"{name}.{i:03d}"
        return meshes

    def _result_object(self, path, space, name, coll):
        self._fire_handler(Path(path).name)
        v = self.geo[Path(path).name]
        if isinstance(v, BaseException):
            me = self.bpy.data.meshes.new(name, 3)
            self.bpy.data.meshes.remove(me)  # matches fast_mesh.new_mesh / _poly_object cleanup
            raise v
        return self.bpy.new_object(name, v, coll)

    def _import_glb_owned(self, path, name, coll, src=None):
        self._fire_handler(Path(path).name)
        v = self.glb[Path(path).name]
        if v == "empty":
            return [], []
        if isinstance(v, tuple) and v[0] == "owned_empty":
            return [], [self.bpy.new_object(name, v[1], coll)]
        if isinstance(v, BaseException):
            raise v
        ob = self.bpy.new_object(name, v, coll)
        return [ob], [ob]

    def _stats(self, ob):
        if self.stats_fail:
            raise RuntimeError("post-import failure")
        return len(ob.data.polygons), 0, 0, 0

    def _restore(self, ob, mats, col):
        if self.restore_fail:
            raise RuntimeError("restore failed")

    def previous(self, box, name, faces, matrix="moved", coll=None, live=True):
        ob = self.bpy.new_object(name, faces, coll or self.coll)
        ob.matrix_world = _M(matrix)
        ob["fymesher_source"], ob["fymesher_box"] = "ico", box
        ob["fymesher_live_key"] = f"ico|{box}" if live else ""
        ob["fymesher_live_print"] = self._live_print(ob)  # FYM-FIX322: a Live result carries its as-made stamp
        return ob

    def job(self, box, live=True, **data):
        return SimpleNamespace(data={"source": "ico", "box": box, "live": live, **data}, cmd=["fymesher", "run"],
                               returncode=0, timed_out=False, elapsed=lambda: 1.5, stderr=lambda: "", stdout=lambda: "")

    def state(self):
        d = self.bpy.data
        return ([(o.name, o.matrix_world.tag, o.data.name if o.data else None, sorted(o._props.items()),
                  [c.name for c in o.users_collection]) for o in d.objects],
                [m.name for m in d.meshes], [(c.name, [o.name for o in c.objects]) for c in d.collections])

    def live(self, box):
        return self.ns["previous_live_results"]("ico", box)


# ---- finish_job: geometry and GLB results ----------------------------------------------------------------------

def _voxel(tmp_path, h, live=True):
    return h.job("voxel", live=live, result=str(tmp_path / "res.ply"), space="object")


def _uv(tmp_path, h):
    return h.job("uv", result=str(tmp_path / "res.glb"), space="glb")


def test_geometry_read_failure_keeps_previous_live_result(tmp_path):
    h = Harness()
    old = h.previous("voxel", "ico_voxel_900f", 900)
    h.src["fymesher_result_voxel"] = "ico_voxel_900f: old line"
    h.geo["res.ply"] = OSError("truncated result")
    before = h.state()
    with pytest.raises(OSError, match="truncated result"):
        h.ns["finish_job"]("k", _voxel(tmp_path, h))
    assert h.state() == before
    assert not old.removed and not old.data.removed and old.matrix_world == _M("moved")
    assert h.live("voxel") == [old]


def test_post_import_failure_removes_only_the_new_object(tmp_path):
    h = Harness()
    old = h.previous("voxel", "ico_voxel_900f", 900)
    h.geo["res.ply"], h.stats_fail = 500, True
    before = h.state()
    with pytest.raises(RuntimeError, match="post-import failure"):
        h.ns["finish_job"]("k", _voxel(tmp_path, h))
    assert h.state() == before and h.live("voxel") == [old] and not h.user.removed and not h.src.removed


@pytest.mark.parametrize("spec, exc", [(RuntimeError("the result res.glb has no mesh"), RuntimeError),
                                       ("empty", IndexError),
                                       (("owned_empty", 3), IndexError)])
def test_glb_import_failure_or_empty_result_keeps_previous(tmp_path, spec, exc):
    h = Harness()
    old = h.previous("uv", "ico_uv_100f", 100)
    h.glb["res.glb"] = spec
    before = h.state()
    with pytest.raises(exc):
        h.ns["finish_job"]("k", _uv(tmp_path, h))
    assert h.state() == before and h.live("uv") == [old] and old.matrix_world == _M("moved")


def test_glb_failure_after_import_keeps_previous(tmp_path):
    h = Harness()
    old = h.previous("uv", "ico_uv_100f", 100)
    h.glb["res.glb"], h.restore_fail = 100, True
    before = h.state()
    with pytest.raises(RuntimeError, match="restore failed"):
        h.ns["finish_job"]("k", _uv(tmp_path, h))
    assert h.state() == before and h.live("uv") == [old]


def test_success_replaces_exactly_the_previous_live_result(tmp_path):
    h = Harness()
    old = h.previous("voxel", "ico_voxel_500f", 900)  # holds the name the new result takes
    old_mesh = old.data
    kept = h.previous("voxel", "ico_voxel_800f", 800, matrix="other", live=False)  # a non-Live result: stays
    h.geo["res.ply"] = 500
    line = h.ns["finish_job"]("k", _voxel(tmp_path, h))
    live = h.live("voxel")
    assert len(live) == 1 and live[0] is not old and old.removed and old_mesh.removed
    new = live[0]
    assert new.name == "ico_voxel_500f" and new.data.name == "ico_voxel_500f"  # no '.001'
    assert new.matrix_world == _M("moved") and new.users_collection == [h.coll]
    assert sorted(o.name for o in h.bpy.data.objects) == ["UserCube", "ico", "ico_voxel_500f", "ico_voxel_800f"]
    assert sorted(m.name for m in h.bpy.data.meshes) == ["UserCube", "ico", "ico_voxel_500f", "ico_voxel_800f"]
    assert not kept.removed and kept.matrix_world == _M("other")
    assert new["fymesher_result_line"] == line and h.src["fymesher_result_voxel"] == f"ico_voxel_500f: {line}"


def test_success_keeps_a_mesh_another_object_still_uses(tmp_path):
    h = Harness()
    old = h.previous("voxel", "ico_voxel_900f", 900)
    shared = old.data
    h.user.data = shared
    h.geo["res.ply"] = 500
    h.ns["finish_job"]("k", _voxel(tmp_path, h))
    assert old.removed and not shared.removed and h.user.data is shared and not h.user.removed
    assert [o.name for o in h.live("voxel")] == ["ico_voxel_500f"]


def test_rollback_keeps_mesh_shared_with_user_object(tmp_path):
    h = Harness()
    old = h.previous("voxel", "ico_voxel_900f", 900)
    shared = h.bpy.data.meshes.new("shared", 500)
    h.user.data = shared
    ob = h.bpy.data.objects.new("owned_tmp", shared)
    h.coll.objects.link(ob)
    h.ns["_rollback"]([ob])
    assert ob.removed and not shared.removed and h.user.data is shared and not old.removed


def test_first_live_run_keeps_its_fresh_result(tmp_path):
    h = Harness()
    h.geo["res.ply"] = 500
    h.ns["finish_job"]("k", _voxel(tmp_path, h))
    live = h.live("voxel")
    assert [o.name for o in live] == ["ico_voxel_500f"] and live[0].matrix_world == _M("src")


def test_non_live_run_does_not_replace(tmp_path):
    h = Harness()
    old = h.previous("voxel", "ico_voxel_500f", 900)
    h.geo["res.ply"] = 500
    h.ns["finish_job"]("k", _voxel(tmp_path, h, live=False))
    assert not old.removed and old.name == "ico_voxel_500f" and h.live("voxel") == [old]
    new = [o for o in h.bpy.data.objects if o.get("fymesher_box") == "voxel" and o is not old]
    assert [o.name for o in new] == ["ico_voxel_500f.001"] and new[0].matrix_world == _M("src")


# ---- LOD chain ---------------------------------------------------------------------------------------------------

def _lod_setup(tmp_path, live=True):
    out = tmp_path / "lods"
    out.mkdir()
    rows = [{"name": f"LOD{n}", "file": f"LOD{n}.glb", "route": "auto", "faces": f, "target": f, "reached": True}
            for n, f in ((1, 200), (2, 50))]
    (out / "lods.json").write_text(json.dumps({"schema": "fymesher.lods/1", "lods": rows}), encoding="utf-8")
    h = Harness()
    lods = h.bpy.data.collections.new("ico_LODs")
    lods["fymesher_lod_collection"] = True
    h.coll.children.link(lods)
    old = [h.previous("lod", "ico_LOD1", 300, coll=lods), h.previous("lod", "ico_LOD2", 100, coll=lods)]
    return h, lods, old, h.job("lod", live=live, out=str(out))


def test_lod_failure_on_a_later_lod_keeps_previous_chain(tmp_path):
    h, lods, old, job = _lod_setup(tmp_path)
    h.glb.update({"LOD1.glb": 200, "LOD2.glb": RuntimeError("LOD2 unreadable")})
    before = h.state()
    with pytest.raises(RuntimeError, match="LOD2 unreadable"):
        h.ns["_finish_lod"](h.src, job, 1.5)
    assert h.state() == before and not lods.removed and h.live("lod") == old


def test_lod_non_live_failure_removes_its_new_collection(tmp_path):
    h, lods, old, job = _lod_setup(tmp_path, live=False)
    h.glb.update({"LOD1.glb": RuntimeError("bad")})
    before = h.state()
    with pytest.raises(RuntimeError, match="bad"):
        h.ns["_finish_lod"](h.src, job, 1.5)
    assert h.state() == before and [c.name for c in h.bpy.data.collections] == ["Collection", "ico_LODs"]


def test_lod_success_replaces_the_chain_with_plain_names(tmp_path):
    h, lods, old, job = _lod_setup(tmp_path)
    h.glb.update({"LOD1.glb": 200, "LOD2.glb": 50})
    line = h.ns["_finish_lod"](h.src, job, 1.5)
    assert all(o.removed and o.data.removed for o in old)
    live = h.live("lod")
    assert [(o.name, o.data.name, len(o.data.polygons)) for o in live] == [("ico_LOD1", "ico_LOD1", 200),
                                                                          ("ico_LOD2", "ico_LOD2", 50)]
    assert all(o.matrix_world == _M("moved") and o.users_collection == [lods] for o in live)
    assert [c.name for c in h.bpy.data.collections] == ["Collection", "ico_LODs"] and not lods.removed
    assert h.src["fymesher_result_lod"] == line and line.startswith("2 LODs: LOD1 200, LOD2 50")


# ---- function search ---------------------------------------------------------------------------------------------

def _fs_setup(tmp_path):
    out = tmp_path / "fs"
    out.mkdir()
    levels = [{"level": lv, "obj": f"{lv}.obj", "tris": t, "budget_reached": True} for lv, t in (("coarse", 10),
                                                                                              ("fine", 40))]
    (out / "program.json").write_text(json.dumps({"levels": levels}), encoding="utf-8")
    h = Harness()
    old = [h.previous("fsearch", "ico_fs_coarse_10f", 10), h.previous("fsearch", "ico_fs_fine_40f", 40)]
    return h, old, h.job("fsearch", out=str(out))


def test_fsearch_failure_on_a_later_level_keeps_previous_levels(tmp_path):
    h, old, job = _fs_setup(tmp_path)
    h.geo.update({"coarse.obj": 10, "fine.obj": OSError("fine.obj unreadable")})
    before = h.state()
    with pytest.raises(OSError, match="fine.obj unreadable"):
        h.ns["_finish_fsearch"](h.src, job, 1.5)
    assert h.state() == before and h.live("fsearch") == old


def test_fsearch_success_replaces_levels_with_plain_names(tmp_path):
    h, old, job = _fs_setup(tmp_path)
    report = tmp_path / "fs" / "program.json"
    doc = json.loads(report.read_text())
    doc["levels"][0].update(comparison={"selected": "plain", "why": "program worse: mean_vis"},
                            cook_failures=["decimate target 10: exit 2"])
    report.write_text(json.dumps(doc))
    h.geo.update({"coarse.obj": 10, "fine.obj": 40})
    line = h.ns["_finish_fsearch"](h.src, job, 1.5)
    assert "plain: program worse: mean_vis" in line and "failed cooks: decimate target 10: exit 2" in line
    assert all(o.removed for o in old)
    live = h.live("fsearch")
    assert [(o.name, o.data.name) for o in live] == [("ico_fs_coarse_10f", "ico_fs_coarse_10f"),
                                                     ("ico_fs_fine_40f", "ico_fs_fine_40f")]
    assert all(o.matrix_world == _M("moved") for o in live)


# ---- AGY-FIX236: exact ownership and depsgraph-handler survival -------------------------------------------------

def test_depsgraph_handler_mesh_survives_geometry_rollback(tmp_path):
    h = Harness()
    old = h.previous("voxel", "ico_voxel_900f", 900)
    foreign = []

    def handler(hh, _label):
        if not foreign:
            foreign.append(hh.bpy.new_object("handler_mesh", 7, hh.coll))

    h.on_import = handler
    h.geo["res.ply"], h.stats_fail = 500, True
    with pytest.raises(RuntimeError, match="post-import failure"):
        h.ns["finish_job"]("k", _voxel(tmp_path, h))
    assert len(foreign) == 1
    assert not foreign[0].removed and not foreign[0].data.removed
    assert not old.removed and not old.data.removed and h.live("voxel") == [old]
    assert sorted(o.name for o in h.bpy.data.objects) == ["UserCube", "handler_mesh", "ico", "ico_voxel_900f"]
    assert sorted(m.name for m in h.bpy.data.meshes) == ["UserCube", "handler_mesh", "ico", "ico_voxel_900f"]


def test_depsgraph_handler_mesh_survives_native_glb_rollback(tmp_path):
    h = Harness()
    h.ns["_import_glb_owned"] = h.real_import_glb_owned
    old = h.previous("uv", "ico_uv_100f", 100)
    foreign = []

    def handler(hh, _label):
        if not foreign:
            foreign.append(hh.bpy.new_object("handler_mesh", 7, hh.coll))

    h.on_import = handler
    h.glb["res.glb"], h.restore_fail = 100, True
    with pytest.raises(RuntimeError, match="restore failed"):
        h.ns["finish_job"]("k", _uv(tmp_path, h))
    assert [t["via"] for t in h.import_times] == ["native"]
    assert len(foreign) == 1 and not foreign[0].removed and not foreign[0].data.removed
    assert not old.removed and not old.data.removed and h.live("uv") == [old]
    assert sorted(o.name for o in h.bpy.data.objects) == ["UserCube", "handler_mesh", "ico", "ico_uv_100f"]
    assert sorted(m.name for m in h.bpy.data.meshes) == ["UserCube", "handler_mesh", "ico", "ico_uv_100f"]


def test_depsgraph_handler_mesh_survives_morph_glb_fallback_rollback(tmp_path):
    h = Harness()
    h.ns["_import_glb_owned"] = h.real_import_glb_owned
    old = h.previous("uv", "ico_uv_100f", 100)
    foreign = []

    def handler(hh, _label):
        if not foreign:
            foreign.append(hh.bpy.new_object("handler_mesh", 7, hh.coll))

    h.on_import = handler
    h.glb["res.glb"], h.stats_fail = ("morph", 100), True
    with pytest.raises(RuntimeError, match="post-import failure"):
        h.ns["finish_job"]("k", _uv(tmp_path, h))
    assert [t["via"] for t in h.import_times] == ["importer"]
    assert len(foreign) == 1 and not foreign[0].removed and not foreign[0].data.removed
    assert not old.removed and not old.data.removed and h.live("uv") == [old]


def test_depsgraph_handler_mesh_survives_lod_rollback(tmp_path):
    h, lods, old, job = _lod_setup(tmp_path)
    foreign = []

    def handler(hh, label):
        if label == "LOD2.glb" and not foreign:
            foreign.append(hh.bpy.new_object("handler_mesh", 7, hh.coll))

    h.on_import = handler
    h.glb.update({"LOD1.glb": 200, "LOD2.glb": RuntimeError("LOD2 unreadable")})
    with pytest.raises(RuntimeError, match="LOD2 unreadable"):
        h.ns["_finish_lod"](h.src, job, 1.5)
    assert len(foreign) == 1 and not foreign[0].removed and not foreign[0].data.removed
    assert not lods.removed and h.live("lod") == old
    assert sorted(o.name for o in h.bpy.data.objects) == ["UserCube", "handler_mesh", "ico", "ico_LOD1", "ico_LOD2"]
    assert sorted(m.name for m in h.bpy.data.meshes) == ["UserCube", "handler_mesh", "ico", "ico_LOD1", "ico_LOD2"]


def test_depsgraph_handler_mesh_survives_fsearch_rollback(tmp_path):
    h, old, job = _fs_setup(tmp_path)
    foreign = []

    def handler(hh, label):
        if label == "fine.obj" and not foreign:
            foreign.append(hh.bpy.new_object("handler_mesh", 7, hh.coll))

    h.on_import = handler
    h.geo.update({"coarse.obj": 10, "fine.obj": OSError("fine.obj unreadable")})
    with pytest.raises(OSError, match="fine.obj unreadable"):
        h.ns["_finish_fsearch"](h.src, job, 1.5)
    assert len(foreign) == 1 and not foreign[0].removed and not foreign[0].data.removed
    assert h.live("fsearch") == old
    assert sorted(o.name for o in h.bpy.data.objects) == [
        "UserCube", "handler_mesh", "ico", "ico_fs_coarse_10f", "ico_fs_fine_40f",
    ]
    assert sorted(m.name for m in h.bpy.data.meshes) == [
        "UserCube", "handler_mesh", "ico", "ico_fs_coarse_10f", "ico_fs_fine_40f",
    ]


def test_link_mesh_object_and_poly_object_exact_cleanup():
    h = Harness()
    foreign = []

    def bad_link(_ob):
        foreign.append(h.bpy.new_object("handler_link", 5, h.coll))
        raise RuntimeError("link failed")

    bad_coll = SimpleNamespace(objects=_Links(on_link=bad_link))
    me = h.bpy.data.meshes.new("tmp_me", 4)
    with pytest.raises(RuntimeError, match="link failed"):
        h.ns["_link_mesh_object"]("tmp_ob", me, bad_coll)
    assert me.removed and len(foreign) == 1 and not foreign[0].removed and not foreign[0].data.removed
    assert sorted(o.name for o in h.bpy.data.objects) == ["UserCube", "handler_link", "ico"]

    orig_new = h.bpy.data.meshes.new

    def failing_mesh(name, faces=0):
        m = orig_new(name, faces)

        def boom(_m):
            foreign.append(h.bpy.new_object("handler_poly", 6, h.coll))
            raise RuntimeError("update failed")

        m.on_update = boom
        return m

    h.bpy.data.meshes.new = failing_mesh
    with pytest.raises(RuntimeError, match="update failed"):
        h.ns["_poly_object"]("poly_ob", [], [[0, 1, 2]], h.coll)
    assert len(foreign) == 2 and not foreign[1].removed and not foreign[1].data.removed
    assert sorted(o.name for o in h.bpy.data.objects) == ["UserCube", "handler_link", "handler_poly", "ico"]


def test_non_morph_glb_uses_native_path_and_import_glb_delegates(tmp_path):
    h = Harness()
    h.ns["_import_glb_owned"] = h.real_import_glb_owned
    p = str(tmp_path / "res.glb")
    h.glb["res.glb"] = 42
    assert h.ns["_native_glb_ok"](p, h.src) is True
    meshes = h.ns["_import_glb"](p, "native_ob", h.coll, h.src)
    assert [o.name for o in meshes] == ["native_ob"] and [t["via"] for t in h.import_times] == ["native"]
    h.glb["res.glb"] = ("morph", 42)
    assert h.ns["_native_glb_ok"](p, h.src) is False


def test_finish_paths_no_longer_delete_before_import():
    """Static tripwire: no finisher names the old delete-before-import helpers anywhere in its subtree.

    It catches every shape where the identifier is visible: direct calls, attributes, aliases, bindings, and
    comprehension / lambda / default-argument indirections. String burial (``exec``, ``getattr`` with a split name)
    is AST-blind by definition; that is the job of the behaviour failure-path tests in this file."""
    tree = ast.parse((PKG / "mesh_panel.py").read_text(encoding="utf-8"))
    fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    for name in ("finish_job", "_finish_lod", "_finish_fsearch"):
        nodes = list(ast.walk(fns[name]))
        forbidden = {n.id for n in nodes if isinstance(n, ast.Name)}
        forbidden |= {n.attr for n in nodes if isinstance(n, ast.Attribute)}
        assert "_replace_previous" not in forbidden and "_snapshot" not in forbidden, name
        # The required calls stay Name-in-func-position on purpose: a mere mention or an indirection must not count.
        calls = {c.func.id for c in nodes if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)}
        assert {"_capture_previous", "_commit_replace", "_rollback"} <= calls
