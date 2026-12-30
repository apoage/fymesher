"""FYM-FIX322: the add-on safety pass (traps T1, T3 to T8 and T2's panel half of FYM-RES320). No Blender: the pure rules
of safety.py, and the real functions of mesh_panel.py (picked by AST) against fakes."""
from __future__ import annotations

import ast
import json
import struct
from types import SimpleNamespace

import pytest

from fymesher_blender import commands, meshing
from test_live_import_transaction import Harness, PKG, _compile


def _safety():
    from fymesher_blender import safety
    return safety


def _panel(names, **ns):
    base = {"meshing": meshing, "commands": commands, "safety": _safety(), "os": __import__("os"), "json": json}
    base.update(ns)
    exec(_compile(PKG / "mesh_panel.py", names), base)
    return base


def _glb(path, uv_sets):
    attrs = {"POSITION": 0, **{f"TEXCOORD_{i}": 0 for i in range(uv_sets)}}
    js = json.dumps({"asset": {"version": "2.0"}, "meshes": [{"primitives": [{"attributes": attrs}]}]}).encode()
    js += b" " * (-len(js) % 4)
    path.write_bytes(struct.pack("<4sIIII", b"glTF", 2, 20 + len(js), len(js), 0x4E4F534A) + js)


def _src_of(name):
    return ast.unparse(next(n for n in ast.parse((PKG / "mesh_panel.py").read_text()).body
                            if isinstance(n, ast.FunctionDef) and n.name == name))


# T3 -------------------------------------------------------------------------------------------------------------

def test_t3_notes_of_the_report_and_stderr():
    doc = {"notes": ["uv: set 0 replaced"], "steps": [{"warnings": ["stall recovery"]}]}
    err = ("[  1.0s] load\nnote: uv: set 0 replaced\nwarning: the output keeps positions and faces only\n"
           "fymesher bake: warning: diagonal ratio\n")
    assert _safety().cli_notes(doc, err) == ["uv: set 0 replaced", "stall recovery",
                                             "the output keeps positions and faces only", "diagonal ratio"]


def test_t3_success_keeps_the_notes_for_the_panel(tmp_path):
    h = Harness()
    h.geo["res.ply"] = 500
    h.ns["_check_exit"] = lambda job: {"notes": ["something the CLI said"]}
    h.ns["_carried"] = lambda src: ["UVs", "materials"]
    h.ns["finish_job"]("k", h.job("voxel", result=str(tmp_path / "res.ply"), space="object"))
    notes = json.loads(h.src["fymesher_notes_voxel"])
    assert notes[0] == "something the CLI said"
    assert "geometry only" in notes[1] and "UVs, materials" in notes[1]
    assert "fymesher_notes_" in _src_of("_status")


# T1 -------------------------------------------------------------------------------------------------------------

def test_t1_ticking_one_unticks_the_other():
    s = _safety()
    assert s.uv_protect_ticks("protect", True, True) == (False, True)
    assert s.uv_protect_ticks("keep", True, True) == (True, False)
    assert s.uv_protect_ticks("protect", True, False) == (True, False)


def test_t1_a_saved_file_with_both_ticks_is_refused_before_anything_runs():
    obj = SimpleNamespace(data=SimpleNamespace(attributes={"fym_protect": 1}), type="MESH")
    obj.fymesher_mesh = SimpleNamespace(dec_keep_uvs=True, dec_protect=True, allow_open=False)
    ns = _panel(("prepare",), source_file=lambda o: None, _cli=lambda: "fym")
    with pytest.raises(RuntimeError, match="Keep UVs and Protect"):
        ns["prepare"](obj, "decimate", "/nonexistent")


# T2 -------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("sets, want", [(0, 0), (1, 1)])
def test_t2_the_panel_unwraps_into_a_free_set(tmp_path, sets, want):
    def in_glb(obj, d):
        _glb(tmp_path / "in.glb", sets)
        return str(tmp_path / "in.glb")

    obj = SimpleNamespace(fymesher_mesh=SimpleNamespace(uv_set="AUTO", uv_texture_size=1024, uv_margin=4,
                                                        allow_open=False))
    ns = _panel(("prepare",), source_file=lambda o: None, _in_glb=in_glb, _cli=lambda: "fym")
    spec = ns["prepare"](obj, "uv", str(tmp_path))
    assert spec["uv_set"] == want and spec["cmd"][spec["cmd"].index("--set") + 1] == str(want)


def test_t2_no_free_set_refuses_and_explicit_choice_replaces():
    s = _safety()
    with pytest.raises(RuntimeError, match="Set 0 or Set 1"):
        s.resolve_uv_set("AUTO", 2)
    assert s.resolve_uv_set("0", 2) == 0
    with pytest.raises(RuntimeError):
        s.resolve_uv_set("AUTO", None)


def test_t2_uv_sets_of_a_mesh_file(tmp_path):
    s = _safety()
    (tmp_path / "a.obj").write_text("v 0 0 0\nvt 0 0\nf 1/1 1/1 1/1\n")
    (tmp_path / "b.obj").write_text("v 0 0 0\nf 1 1 1\n")
    _glb(tmp_path / "c.glb", 2)
    assert [s.file_uv_sets(tmp_path / n) for n in ("a.obj", "b.obj", "c.glb")] == [1, 0, 2]
    assert s.file_uv_sets(tmp_path / "missing.glb") is None


# T4 -------------------------------------------------------------------------------------------------------------

def test_t4_bake_uses_the_set_the_uv_step_wrote():
    s = _safety()
    assert s.bake_uv_index("AUTO", 1, ["UVMap", "fym_uv1"]) == 1
    assert s.bake_uv_index("AUTO", None, ["UVMap", "fym_uv1"]) == 1  # carried through a later box
    assert s.bake_uv_index("AUTO", None, ["UVMap"]) == 0
    assert s.bake_uv_index("0", 1, ["UVMap", "fym_uv1"]) == 0
    for args in (("1", None, ["UVMap"]), ("AUTO", 1, ["UVMap"])):
        with pytest.raises(RuntimeError, match="no UV set 1"):
            s.bake_uv_index(*args)
    assert s.put_first(["a", "b", "c"], 1) == ["b", "a", "c"]


class _Low(dict):
    def __init__(self, uv_set="AUTO", layers=("UVMap", "fym_uv1")):
        super().__init__()
        self.name, self.type = "low", "MESH"
        self.data = SimpleNamespace(polygons=[1], uv_layers=[SimpleNamespace(name=n) for n in layers])
        self.fymesher_mesh = SimpleNamespace(
            bake_uv_set=uv_set, bake_maps="normal", bake_size=64, bake_margin=-1, bake_cage="auto", bake_rays=4,
            bake_normal_y="opengl", bake_backend="cpu", bake_orm=False, bake_match_by_name=False, bake_udim=False)


def _bake_ns(tmp_path, exports):
    return _panel(("_prepare_bake",), source_file=lambda o: None, _cli=lambda: "fym",
                  _resolve_bake_high=lambda o: (None, str(tmp_path / "high.glb")),
                  _bake_base=lambda o: str(tmp_path / "out"),
                  _export_glb=lambda o, p, evaluated=None, uv_first=0: exports.append(uv_first))


def test_t4_the_low_mesh_is_exported_with_the_chosen_set_first(tmp_path):
    exports = []
    low = _Low()
    low["fymesher_uv_set"] = 1
    spec = _bake_ns(tmp_path, exports)["_prepare_bake"](low, "internal", str(tmp_path / "job"))
    assert exports == [1] and spec["uv_map"] == "fym_uv1"
    with pytest.raises(RuntimeError, match="no UV set 2"):
        _bake_ns(tmp_path, exports)["_prepare_bake"](_Low("2"), "internal", str(tmp_path / "job"))


# T5 -------------------------------------------------------------------------------------------------------------

def test_t5_fingerprint_and_untouched():
    s = _safety()
    a = s.fingerprint([("name", "x"), ("position", b"\x00\x01")])
    assert s.untouched(a, s.fingerprint([("name", "x"), ("position", b"\x00\x01")]))
    assert not s.untouched(a, s.fingerprint([("name", "x"), ("position", b"\x00\x02")]))
    assert not s.untouched(a, s.fingerprint([("name", "x.001"), ("position", b"\x00\x01")]))  # a Shift+D copy
    assert not s.untouched(None, a) and not s.untouched("", "") and not s.untouched(a, "")


def test_t5_live_keeps_an_edited_result(tmp_path):
    h = Harness()
    old = h.previous("voxel", "ico_voxel_900f", 900)
    old.data.polygons.append(None)  # the user's edit
    h.geo["res.ply"] = 500
    h.ns["finish_job"]("k", h.job("voxel", result=str(tmp_path / "res.ply"), space="object"))
    assert not old.removed and not old.data.removed and old["fymesher_live_key"] == ""
    assert [o.name for o in h.live("voxel")] == ["ico_voxel_500f"]
    assert any("ico_voxel_900f" in n and "kept" in n for n in json.loads(h.src["fymesher_notes_voxel"]))
    new = h.live("voxel")[0]
    h.geo["res.ply"] = 400
    h.ns["finish_job"]("k", h.job("voxel", result=str(tmp_path / "res.ply"), space="object"))
    assert new.removed and not old.removed  # the untouched one is still replaced


def test_t5_a_result_without_a_stamp_is_never_deleted(tmp_path):
    h = Harness()
    old = h.previous("voxel", "ico_voxel_900f", 900)
    old._props.pop("fymesher_live_print")
    h.geo["res.ply"] = 500
    h.ns["finish_job"]("k", h.job("voxel", result=str(tmp_path / "res.ply"), space="object"))
    assert not old.removed


# T6 + dead end --------------------------------------------------------------------------------------------------

class _Lay:
    """A recording UILayout: every child shares the log; `enabled` belongs to the row it was set on."""

    def __init__(self, log=None):
        self.log, self.enabled = [] if log is None else log, True

    def _child(self, *a, **k):
        return _Lay(self.log)

    row = column = box = split = _child

    def label(self, text="", **k):
        self.log.append(("label", text))

    def operator(self, idname, **k):
        self.log.append(("operator", idname, self))
        return SimpleNamespace()

    def prop(self, *a, **k):
        pass


def _draw(module, cls, **ns):
    """The real `draw` of a panel class of `module`, picked by AST."""
    body = next(n for n in ast.parse((PKG / module).read_text()).body if isinstance(n, ast.ClassDef) and n.name == cls)
    fn = next(n for n in body.body if isinstance(n, ast.FunctionDef) and n.name == "draw")
    base = {"safety": _safety(), "commands": commands, "meshing": meshing, "json": json, **ns}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), module, "exec"), base)
    return base["draw"]


def _labels(log):
    return [e[1] for e in log if e[0] == "label"]


class _Obj(dict):
    type, name = "MESH", "o"

    def __init__(self):
        super().__init__()
        self.fymesher = self.fymesher_mesh = SimpleNamespace(
            **{f"show_{b}": False for b in meshing.BOXES})


def _draw_old_panel(module, cls):
    lay = _Lay()
    bpy = SimpleNamespace(data=SimpleNamespace(objects={}))
    _draw(module, cls, bpy=bpy)(SimpleNamespace(layout=lay), SimpleNamespace(active_object=_Obj()))
    return lay.log


def _assert_whole_words(labels, sentence):
    """Consecutive labels join back to the sentence with one space: no word is cut."""
    words = sentence.split()
    got = " ".join(labels).split()
    assert any(got[i:i + len(words)] == words for i in range(len(got))), labels


def test_t6_consolidate_warns_in_the_old_box_in_whole_words():
    log = _draw_old_panel("cli_ops.py", "FYM_PT_tools")
    _assert_whole_words(_labels(log), _safety().CONSOLIDATE_WARNING)
    ops = [e[1] for e in log if e[0] == "operator"]
    assert "fymesher.consolidate" in ops and "eyes, bulbs" in _safety().CONSOLIDATE_WARNING


def test_t6_consolidate_warns_in_the_mesh_box_before_run_and_collapsed():
    wrapped = []
    lay = _Lay()
    draw = _draw("mesh_panel.py", "FYM_PT_mesh", CHECK={"caps": None}, is_source=lambda o: True,
                 source_file=lambda o: None, LIVE_PROPS={b: f"live_{b}" for b in meshing.BOXES},
                 _wrap=lambda col, text, **k: wrapped.append(text), _notes=lambda *a: None,
                 _source_box=lambda *a: None, _diagnose_box=lambda *a: None, _bake_box=lambda *a: None,
                 _box_props=lambda *a: None, _status=lambda *a: None)
    draw(SimpleNamespace(layout=lay), SimpleNamespace(active_object=_Obj(), scene=None))
    assert wrapped == [_safety().CONSOLIDATE_WARNING]


def test_dead_end_export_guides_button_is_disabled_with_a_sentence():
    log = _draw_old_panel("panels.py", "FYM_PT_main")
    row = next(e[2] for e in log if e[:2] == ("operator", "fymesher.export_guides"))
    assert row.enabled is False
    assert next(e[2] for e in log if e[:2] == ("operator", "fymesher.remesh")).enabled is True
    _assert_whole_words(_labels(log), _safety().EXPORT_GUIDES_WHY)


# T7 -------------------------------------------------------------------------------------------------------------

def test_t7_bake_folder_rule():
    s = _safety()
    assert s.bake_folder("/maps", "/out", "/p/a.blend") == "/maps"
    assert s.bake_folder("", "/out", "") == "/out"
    assert s.bake_folder("", "", "/p/a.blend") == "//fymesher_out"
    for bake_dir in ("", "//maps"):
        with pytest.raises(RuntimeError, match="save the .blend"):
            s.bake_folder(bake_dir, "", "")


def test_t7_unsaved_and_unchosen_refuses_before_export(tmp_path):
    exports = []
    ns = _bake_ns(tmp_path, exports)
    ns["_bake_base"] = lambda o: _safety().bake_folder("", "", "")
    with pytest.raises(RuntimeError, match="save the .blend"):
        ns["_prepare_bake"](_Low("0"), "internal", str(tmp_path / "job"))
    assert exports == []


# T8 -------------------------------------------------------------------------------------------------------------

def test_t8_over_budget_is_on_the_result_line(tmp_path):
    h = Harness()
    h.geo["res.ply"] = 500
    job = h.job("voxel", result=str(tmp_path / "res.ply"), space="object")
    job.returncode = 4
    job.stderr = lambda: "fymesher: budget missed: 500 > 100 faces (exit 4)\n"
    line = h.ns["finish_job"]("k", job)
    assert line.startswith("OVER BUDGET")
    assert any("500 > 100" in n for n in json.loads(h.src["fymesher_notes_voxel"]))


def _fake_props():
    ns = SimpleNamespace()
    for kind in ("Bool", "Enum", "Float", "Int", "Pointer", "String"):
        setattr(ns, f"{kind}Property", lambda **kw: kw)
    return SimpleNamespace(props=ns)


def _value(module, node, **ns):
    exec(compile(ast.Module(body=[], type_ignores=[]), module, "exec"), ns)
    return eval(compile(ast.Expression(body=node), module, "eval"), ns)


def _assigned(module, name):
    """The value node of the module-level `name = ...`."""
    return next(n.value for n in ast.parse((PKG / module).read_text()).body
                if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == name)


def test_t2_free_set_is_the_default_and_listed_after_the_saved_positions():
    """The declared properties, evaluated against a fake bpy.props."""
    sets = _value("cli_ops.py", _assigned("cli_ops.py", "UV_SET_ITEMS"))
    auto = _value("mesh_panel.py", _assigned("mesh_panel.py", "UV_AUTO_ITEM"))
    box = next(k.value for k in _assigned("mesh_panel.py", "_MESH_PROPS").keywords if k.arg == "uv_set")
    panel = _value("mesh_panel.py", box, bpy=_fake_props(), cli_ops=SimpleNamespace(UV_SET_ITEMS=sets),
                   UV_AUTO_ITEM=auto, _changed=lambda b: None)
    op = next(n for n in ast.parse((PKG / "cli_ops.py").read_text()).body
              if isinstance(n, ast.ClassDef) and n.name == "FYM_OT_uv_unwrap")
    decl = next(n.annotation for n in op.body if isinstance(n, ast.AnnAssign) and n.target.id == "uv_set")
    old = _value("cli_ops.py", decl, bpy=_fake_props(), UV_SET_ITEMS=sets)
    for prop in (panel, old):
        assert prop["default"] == "AUTO" and [i[0] for i in prop["items"]] == ["0", "1", "AUTO"]


# ---- FYM-FIX322b: the findings of the review -------------------------------------------------------------------------
# Finding 1: a bake rebuilds only a material its object owns ---------------------------------------------------------

class _Sock:
    def __init__(self, node, identifier):
        self.node, self.identifier = node, identifier


class _Socks(dict):
    def __init__(self, node):
        super().__init__()
        self.node = node

    def __missing__(self, k):
        self[k] = _Sock(self.node, str(k))
        return self[k]

    def __iter__(self):
        return iter(list(self.values()))


class _Node:
    def __init__(self, kind, name):
        self.bl_idname, self.name, self.label, self.location, self.mute = kind, name, "", (0, 0), False
        self.inputs, self.outputs = _Socks(self), _Socks(self)


class _Nodes(list):
    def new(self, kind):
        self.append(_Node(kind, f"{kind}.{len(self)}"))
        return self[-1]


class _NodeLinks(list):
    def new(self, a, b):
        self.append(SimpleNamespace(from_node=a.node, from_socket=a, to_node=b.node, to_socket=b))


class _Mat(dict):
    def __init__(self, world, name):
        super().__init__()
        self.world, self.name, self.use_fake_user, self.use_nodes = world, name, False, False
        self.diffuse_color, self.use_backface_culling, self.blend_method = (0.8, 0.8, 0.8, 1.0), False, "OPAQUE"
        self.node_tree = SimpleNamespace(nodes=_Nodes(), links=_NodeLinks())

    @property
    def users(self):
        return sum(m is self for o in self.world.objects for m in o.data.materials) + self.use_fake_user


class _BakeWorld:
    """A fake bpy.data for the real apply_baked_material: materials by name, objects that use them."""

    def __init__(self):
        self.objects, self.mats = [], {}
        materials = SimpleNamespace(get=self.mats.get, new=self._new)
        slots = {"factors": {}, "basecolor": {"path": "b.png"}, "metalrough": None, "ao": None, "normal": None,
                 "emission": None, "extra": []}
        self.ns = _panel(("apply_baked_material", "_material_print", "_material_parts", "_plain"),
                         bpy=SimpleNamespace(data=SimpleNamespace(materials=materials)),
                         meshing=SimpleNamespace(bake_material_map_slots=lambda out, rep: slots),
                         _load_image_node=self._image_node)

    def _new(self, name):
        n, k = name, 0
        while n in self.mats:
            k += 1
            n = f"{name}.{k:03d}"
        self.mats[n] = _Mat(self, n)
        return self.mats[n]

    def _image_node(self, nt, name, label, path, colorspace, loc):
        node = nt.nodes.new("ShaderNodeTexImage")
        node.interpolation, node.extension, node.projection = "Linear", "REPEAT", "FLAT"
        node.image = SimpleNamespace(filepath=path, alpha_mode="STRAIGHT",
                                     colorspace_settings=SimpleNamespace(name=colorspace))
        return node

    def obj(self, name, of=None):
        """A new low object; `of`: a Shift+D copy (custom properties and material slots carried over)."""
        ob = _Low()
        ob.name = name
        ob.data = SimpleNamespace(materials=list(of.data.materials) if of is not None else [])
        ob.update(of or {})
        self.objects.append(ob)
        return ob

    def bake(self, ob):
        notes = []
        mat = self.ns["apply_baked_material"](ob, "/out", "internal", notes=notes)
        return mat, " | ".join(notes)


def test_f1_baking_a_duplicate_leaves_the_original_material_alone():
    w = _BakeWorld()
    low = w.obj("low")
    mat, _ = w.bake(low)
    nodes = list(mat.node_tree.nodes)
    dup = w.obj("low.001", of=low)
    mat2, notes = w.bake(dup)
    assert list(mat.node_tree.nodes) == nodes, "the original's node tree was cleared"
    assert mat2 is not mat and dup.data.materials[0] is mat2 and low.data.materials[0] is mat
    assert mat.name in notes and "new" in notes
    assert w.bake(dup)[0] is mat2  # the duplicate now owns one, rebuilt in place


def test_f1_the_owner_rebuilds_its_own_material():
    w = _BakeWorld()
    low = w.obj("low")
    mat, _ = w.bake(low)
    again, notes = w.bake(low)
    assert again is mat and "rebuilt" in notes and len(w.mats) == 1


def test_f1_a_material_another_object_uses_is_not_cleared():
    w = _BakeWorld()
    low = w.obj("low")
    mat, _ = w.bake(low)
    nodes = list(mat.node_tree.nodes)
    other = w.obj("other")
    other.data.materials.append(mat)
    mat2, _ = w.bake(low)
    assert mat2 is not mat and list(mat.node_tree.nodes) == nodes and other.data.materials == [mat]
    assert not mat.use_fake_user  # still used: nothing to keep alive


@pytest.mark.parametrize("owner", [None, "somebody else"])
def test_f1_a_material_without_this_owner_is_not_cleared(owner):
    w = _BakeWorld()
    low = w.obj("low")
    mat, _ = w.bake(low)
    mat.pop("fymesher_bake_owner", None)
    if owner:
        mat["fymesher_bake_owner"] = owner
    nodes = list(mat.node_tree.nodes)
    mat2, _ = w.bake(low)
    assert mat2 is not mat and list(mat.node_tree.nodes) == nodes and mat.use_fake_user


def _edit_node(attr, value):
    def edit(mat):
        setattr(next(n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeTexImage"), attr, value)
    return edit


def _edit_alpha(mat):
    next(n for n in mat.node_tree.nodes if n.bl_idname == "ShaderNodeTexImage").image.alpha_mode = "PREMUL"


def test_t7_an_edited_bake_material_is_not_cleared():
    w = _BakeWorld()
    low = w.obj("low")
    mat, _ = w.bake(low)
    mat.node_tree.nodes.new("ShaderNodeMath")
    nodes = list(mat.node_tree.nodes)
    mat2, notes = w.bake(low)
    assert mat2 is not mat and list(mat.node_tree.nodes) == nodes and mat.use_fake_user and "edited" in notes


# Finding 4 -----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("edit", [
    _edit_node("interpolation", "Closest"), _edit_node("extension", "CLIP"), _edit_node("projection", "BOX"),
    _edit_alpha, lambda m: setattr(m, "diffuse_color", (1.0, 0.0, 0.0, 1.0)),
    lambda m: setattr(m, "use_backface_culling", True), lambda m: setattr(m, "blend_method", "BLEND"),
], ids=["interpolation", "extension", "projection", "alpha_mode", "diffuse_color", "backface", "blend_method"])
def test_f4_an_edit_to_only_this_is_still_an_edit(edit):
    w = _BakeWorld()
    low = w.obj("low")
    mat, _ = w.bake(low)
    edit(mat)
    assert w.bake(low)[0] is not mat


# Finding 2: Mesh from FILE -------------------------------------------------------------------------------------------

def _uv_harness(src_type, layers):
    h = Harness()
    cli = {}
    exec(_compile(PKG / "cli_ops.py", ("name_uv_layers",)), cli)
    h.cli.name_uv_layers = cli["name_uv_layers"]
    h.src.type = src_type
    imp = h.ns["_import_glb_owned"]

    def with_layers(*a, **k):
        meshes, owned = imp(*a, **k)
        meshes[0].data.uv_layers = [SimpleNamespace(name=n) for n in layers]
        return meshes, owned

    h.ns["_import_glb_owned"] = with_layers
    h.glb["res.glb"] = 100
    return h


@pytest.mark.parametrize("src_type", ["EMPTY", "MESH"])
def test_f2_the_uv_result_is_stamped_and_named_for_every_source(tmp_path, src_type):
    h = _uv_harness(src_type, ["UVMap", "UVMap.001"])
    h.ns["finish_job"]("k", h.job("uv", result=str(tmp_path / "res.glb"), space="glb", uv_set=1))
    ob = h.live("uv")[0]
    names = [layer.name for layer in ob.data.uv_layers]
    assert ob.get("fymesher_uv_set") == 1 and names[1] == "fym_uv1"
    assert _safety().bake_uv_index("AUTO", ob.get("fymesher_uv_set"), names) == 1
    notes = " ".join(json.loads(h.src["fymesher_notes_uv"]))
    assert "new UVs are in set 1" in notes and "uses set 1" in notes


# Finding 3 -----------------------------------------------------------------------------------------------------------

def test_f3_the_note_states_the_real_set(tmp_path):
    h = _uv_harness("MESH", ["UVMap"])
    h.ns["finish_job"]("k", h.job("uv", result=str(tmp_path / "res.glb"), space="glb", uv_set=0))
    notes = " ".join(json.loads(h.src["fymesher_notes_uv"]))
    assert "new UVs are in set 0" in notes and "set 1" not in notes


def test_f3_a_preview_of_a_uv_result_is_not_called_a_geometry_only_result(tmp_path):
    h = Harness()
    h.ns["_keep_full"] = lambda job, name, box: "/keep/full.glb"
    h.ns["_carried"] = lambda src: ["UVs"]
    h.geo["preview.glb"] = 50
    job = h.job("uv", result=str(tmp_path / "res.glb"), space="glb", uv_set=1,
                preview=str(tmp_path / "preview.glb"), preview_space="world_obj")
    h.ns["finish_job"]("k", job)
    notes = " ".join(json.loads(h.src["fymesher_notes_uv"]))
    assert "the result is geometry only" not in notes
    assert "preview" in notes and "/keep/full.glb" in notes and "set 1" in notes


def test_f3_a_refused_run_leaves_no_notes_of_the_run_before(tmp_path):
    def refuse(obj, box, d):
        raise RuntimeError("refused")

    obj = {"fymesher_notes_uv": '["old"]'}
    ns = _panel(("_start_in",), prepare=refuse)
    with pytest.raises(RuntimeError, match="refused"):
        ns["_start_in"](obj, "uv", str(tmp_path))
    assert obj["fymesher_notes_uv"] == "[]"


@pytest.mark.parametrize("line, icon", [("o: OVER BUDGET (exit 4), 5 faces", "ERROR"), ("o: 5 faces", "CHECKMARK")])
def test_f3_over_budget_has_no_checkmark(line, icon):
    drawn = []
    ns = _panel(("_status",), key_of=lambda o, b: "k", _notes=lambda *a: None,
                SCHED=SimpleNamespace(status=lambda k: ("idle", "", 0)),
                _wrap=lambda col, text, **k: drawn.append(k.get("icon")))
    ns["_status"](None, {"fymesher_result_voxel": line}, "voxel")
    assert drawn == [icon]


# Finding 5 -----------------------------------------------------------------------------------------------------------

def _result_obj(**over):
    me = SimpleNamespace(vertices=[], edges=[], loops=[], polygons=[], attributes=[], shape_keys=None,
                         keys=lambda: [])
    kw = dict(mode="OBJECT", name="r", location=(0, 0, 0), rotation_euler=(0, 0, 0),
              rotation_quaternion=(1, 0, 0, 0), scale=(1, 1, 1), delta_location=(0, 0, 0), rotation_mode="XYZ",
              parent=None, modifiers=[], constraints=[], keys=lambda: [], children=[], animation_data=None,
              material_slots=[], data=me, vertex_groups=[], hide_viewport=False, hide_render=False,
              users_collection=[SimpleNamespace(name="Collection")])
    return SimpleNamespace(**{**kw, **over})


@pytest.mark.parametrize("over, with_matrix", [
    ({"hide_viewport": True}, False), ({"hide_render": True}, False),
    ({"users_collection": [SimpleNamespace(name="Mine")]}, False),
    ({"delta_location": (1, 0, 0)}, True), ({"rotation_mode": "QUATERNION"}, True)],
    ids=["hide_viewport", "hide_render", "users_collection", "delta_location", "rotation_mode"])
def test_f5_the_result_stamp_sees_this_edit(over, with_matrix):
    ns = _panel(("_live_print", "_result_parts", "_plain", "_rna_values", "_material_parts"))
    a = ns["_live_print"](_result_obj(), with_matrix)
    assert a and ns["_live_print"](_result_obj(), with_matrix) == a
    assert ns["_live_print"](_result_obj(**over), with_matrix) != a


@pytest.mark.parametrize("vertex, face, want", [
    ("", "", 0), ("s t", "", 1), ("texture_s texture_t", "", 1), ("", "texcoord", 1), ("s t", "texcoord", 2),
    ("s t u v", "", 2)])
def test_f5_uv_sets_of_a_ply(tmp_path, vertex, face, want):
    lines = ["ply", "format ascii 1.0", "element vertex 0", "property float x",
             *[f"property float {n}" for n in vertex.split()], "element face 0",
             "property list uchar int vertex_indices"]
    if face:
        lines.append(f"property list uchar float {face}")
    (tmp_path / "a.ply").write_text("\n".join([*lines, "end_header", ""]))
    assert _safety().file_uv_sets(tmp_path / "a.ply") == want
