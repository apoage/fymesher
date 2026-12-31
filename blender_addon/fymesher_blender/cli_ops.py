"""FYM-B3 operators: UV unwrap, generated-mesh consolidation, clean (fill / keep_closed), function search. Only imported
inside Blender. Command lines and result parsing live in `commands.py` (pure, tested without Blender).

Exchange: the UV, consolidate and clean operators export the active mesh as a GLB with Blender's glTF exporter (the
mesh plus the armature that deforms it, so UVs, materials, colour attributes and the skin travel), run the CLI on it
with `--attributes` where the CLI supports it, and import the written GLB as a NEW object (`<name>_fym_uv`,
`_fym_consolidated`, `_fym_clean`); the source object is never changed. The glTF round trip bakes the object transform
into the vertices (world space; the importer gives the object an identity transform). The function search writes the
object-space triangles as OBJ (geometry only) and imports each level as `<name>_fym_fs_<level>` with the source's
transform.

Every result object carries `fymesher_watertight` (the CLI's `watertight_check` JSON) and `fymesher_watertight_summary`
(one line, shown in the panel). Exit 3 (a closed input gave an open output) is an ERROR naming what broke; nothing is
imported unless `Allow open` is ticked, which passes `--allow-open`.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

import bpy

from . import commands, mesh_bridge, operators, safety

FILL_ITEMS = [("minimal", "Minimal", "Liepa 2003 min-weight fill as before (default)"),
              ("refine", "Refine", "+ Liepa refinement: fill triangles at the loop's edge density"),
              ("fair", "Fair", "+ Liepa fairing: smooth (U^2 = 0) fill patches")]
UV_SET_ITEMS = [("0", "Set 0", "write the new UVs into the first UV map (replaced)"),
                ("1", "Set 1", "write the new UVs into a second UV map; the first stays untouched (needs one)")]
VARIANT_ITEMS = [("SURFACE", "Surface", "zip patches -> outer skin -> clean keep_closed (generated_consolidate.json); "
                                        "UVs / materials / colours / skin carried"),
                 ("QUAD", "Quads", "the same, then quads at the budget (generated_consolidate_quad.json); geometry "
                                   "only")]


# ---------------------------------------------------------------------------------------------------------------------
# helpers


def _temp_root() -> str | None:
    d = getattr(bpy.app, "tempdir", "")
    return d if d and os.path.isdir(d) else None


def _op_kwargs(op, **kw):
    """Only the keyword arguments the installed exporter / importer knows (names change across Blender versions)."""
    try:
        known = set(op.get_rna_type().properties.keys())
    except Exception:  # noqa: BLE001
        return kw
    return {k: v for k, v in kw.items() if k in known}


def deforming_armatures(obj):
    """The armature objects that deform `obj` (armature modifiers and an armature parent)."""
    arms = [m.object for m in obj.modifiers if m.type == "ARMATURE" and m.object is not None]
    if obj.parent is not None and obj.parent.type == "ARMATURE" and obj.parent not in arms:
        arms.append(obj.parent)
    return arms


def export_glb(context, obj, path: str) -> None:
    """Write `obj` (+ its armatures) as a GLB: UVs, normals, materials, the active colour attribute, the skin."""
    vl = context.view_layer
    prev_sel = [o for o in vl.objects if o is not None and o.select_get()]
    prev_active = vl.objects.active
    try:
        for o in prev_sel:
            o.select_set(False)
        for o in [obj, *deforming_armatures(obj)]:
            o.select_set(True)
        vl.objects.active = obj
        op = bpy.ops.export_scene.gltf
        op(**_op_kwargs(op, filepath=path, export_format="GLB", use_selection=True, export_apply=False,
                        export_texcoords=True, export_normals=True, export_materials="EXPORT",
                        export_vertex_color="ACTIVE", export_active_vertex_color_when_no_material=True,
                        export_skins=True, export_animations=False, export_morph=False, export_yup=True,
                        export_extras=False, export_cameras=False, export_lights=False))
    finally:
        for o in vl.objects:
            if o is not None:
                o.select_set(o in prev_sel)
        vl.objects.active = prev_active


def import_glb(context, path: str, name: str):
    """Import a GLB; rename the new mesh objects `name`, `name.001`, ... and new armatures `name_rig`. Returns the new
    mesh objects (the first is the result)."""
    before = set(bpy.data.objects)
    op = bpy.ops.import_scene.gltf
    op(**_op_kwargs(op, filepath=path, merge_vertices=True))
    new = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in new if o.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"the result {os.path.basename(path)} has no mesh")
    for i, o in enumerate(meshes):
        o.name = name if i == 0 else f"{name}.{i:03d}"
    for o in new:
        if o.type == "ARMATURE":
            o.name = name + "_rig"
    return meshes


def stamp_watertight(ob, wt) -> str:
    """Store the watertight record on the result object; return its one-line summary."""
    summary = commands.watertight_summary(wt)
    ob["fymesher_watertight"] = json.dumps(wt or {}, sort_keys=True)
    ob["fymesher_watertight_summary"] = summary
    return summary


def _cli_or_raise() -> str:
    exe = mesh_bridge.find_cli()
    if not exe:
        raise RuntimeError("the fymesher CLI was not found (set FYMESHER_BIN or put fymesher on PATH)")
    return exe


def run_cli_checked(args, *, timeout_s=mesh_bridge.DEFAULT_TIMEOUT_S):
    """`fymesher <args>` -> (stdout JSON, completed process); exit 3 -> commands.WatertightError."""
    return commands.run_checked([_cli_or_raise(), *args], timeout_s=timeout_s)


def _report_failure(op, exc) -> set:
    op.report({"ERROR"}, str(exc))
    return {"CANCELLED"}


def _unique(base: str) -> str:
    if base not in bpy.data.objects:
        return base
    i = 1
    while f"{base}.{i:03d}" in bpy.data.objects:
        i += 1
    return f"{base}.{i:03d}"


def name_uv_layers(ob, src_names, uv_set: int | None = None) -> None:
    """The new set (if any) is called `fym_uv<set>`; the other maps get their source names back (the importer calls
    them UVMap, UVMap.001)."""
    layers = ob.data.uv_layers
    for i, layer in enumerate(layers):
        if i == uv_set:
            continue
        if i < len(src_names) and src_names[i] != f"fym_uv{uv_set}":
            layer.name = src_names[i]
    if uv_set is not None and uv_set < len(layers):
        layers[uv_set].name = f"fym_uv{uv_set}"


def _base_name(name: str) -> str:
    head, dot, tail = name.rpartition(".")
    return head if dot and tail.isdigit() and len(tail) == 3 else name


def restore_source_data(ob, src_materials, src_color_name) -> None:
    """After the glTF import: each material slot whose imported material is a copy of a source material (same name
    up to a .NNN suffix, one candidate only) gets the source material back (its full node tree; the glTF copy is removed
    when unused); the imported colour attribute gets the source's active colour attribute name."""
    srcs = [m for m in src_materials if m is not None]
    by_name = {m.name: m for m in srcs}
    for slot in ob.material_slots:
        m = slot.material
        if m is None or m.name in by_name:
            continue
        same_base = [x for x in srcs if _base_name(x.name) == _base_name(m.name)]
        orig = same_base[0] if len(same_base) == 1 else None
        if orig is not None:
            slot.material = orig
            if m.users == 0:
                bpy.data.materials.remove(m)
    cols = ob.data.color_attributes
    if src_color_name and len(cols) == 1 and cols[0].name != src_color_name:
        cols[0].name = src_color_name


def _source_data(obj):
    me = obj.data
    active = me.color_attributes.active_color
    return ([layer.name for layer in me.uv_layers], list(me.materials), active.name if active is not None else None)


# ---------------------------------------------------------------------------------------------------------------------
# operators


class FYM_OT_uv_unwrap(bpy.types.Operator):
    """Automatic UV unwrap of the active mesh with `fymesher uv` (0 flipped, 0 overlapping UV triangles); the result
    is a new object with the UV map `fym_uv0` / `fym_uv1`"""

    bl_idname = "fymesher.uv_unwrap"
    bl_label = "fymesher UV Unwrap"
    bl_options = {"REGISTER", "UNDO"}

    uv_set: bpy.props.EnumProperty(name="UV set", default="AUTO", items=[
        *UV_SET_ITEMS, ("AUTO", "Free set", "a set the mesh does not use yet (0 without UVs, else 1): textures stay "
                                            "valid")])
    texture_size: bpy.props.IntProperty(name="Texture size (px)", default=1024, min=16, max=16384)
    margin_px: bpy.props.IntProperty(name="Margin (px)", default=4, min=0, max=256)
    allow_open: bpy.props.BoolProperty(name="Allow open", default=False,
                                       description="accept an open result of a closed input (--allow-open)")

    def execute(self, context):
        obj = operators._active_mesh(self, context)
        if obj is None:
            return {"CANCELLED"}
        src_names, src_mats, src_col = _source_data(obj)
        try:
            with tempfile.TemporaryDirectory(prefix="fym_uv_", dir=_temp_root()) as d:
                src, dst = os.path.join(d, "in.glb"), os.path.join(d, "out.glb")
                export_glb(context, obj, src)
                uv_set = (safety.resolve_uv_set("AUTO", safety.file_uv_sets(src)) if self.uv_set == "AUTO"
                          else int(self.uv_set))
                args = commands.uv_args(src, dst, uv_set=uv_set, texture_size=self.texture_size,
                                        margin_px=self.margin_px, allow_open=self.allow_open)
                doc, _res = run_cli_checked(args)
                ob = import_glb(context, dst, _unique(obj.name + "_fym_uv"))[0]
        except (RuntimeError, ValueError, OSError) as e:
            return _report_failure(self, e)
        name_uv_layers(ob, src_names, uv_set)
        restore_source_data(ob, src_mats, src_col)
        ob["fymesher_uv_set"] = uv_set
        for note in safety.cli_notes(doc, _res.stderr):
            self.report({"WARNING"}, note)
        rep = (doc or {}).get("report", {})
        ob["fymesher_uv_report"] = json.dumps(rep, sort_keys=True)
        wt = stamp_watertight(ob, commands.watertight_of(doc))
        self.report({"INFO"}, f"fymesher uv: {ob.name}, {rep.get('charts', '?')} charts, utilisation "
                              f"{rep.get('utilisation', 0):.2f}; {wt}")
        return {"FINISHED"}


class FYM_OT_consolidate(bpy.types.Operator):
    """Consolidate a generated mesh (opt-in recipes/gallery): zip split patch borders, one outer skin of the
    interpenetrating parts, T210 clean keeping it closed; optionally quads at a budget"""

    bl_idname = "fymesher.consolidate"
    bl_label = "Consolidate Generated Mesh"
    bl_options = {"REGISTER", "UNDO"}

    variant: bpy.props.EnumProperty(name="Variant", items=VARIANT_ITEMS, default="SURFACE")
    budget: bpy.props.IntProperty(name="Budget (triangles, quads)", default=5000, min=16)
    allow_open: bpy.props.BoolProperty(name="Allow open", default=False,
                                       description="accept an open result of a closed input (--allow-open)")

    def execute(self, context):
        obj = operators._active_mesh(self, context)
        if obj is None:
            return {"CANCELLED"}
        recipe, why = commands.consolidate_recipe(self.variant)
        if recipe is None:
            self.report({"ERROR"}, f"fymesher consolidate ({self.variant.lower()}): {why}")
            return {"CANCELLED"}
        src_names, src_mats, src_col = _source_data(obj)
        try:
            with tempfile.TemporaryDirectory(prefix="fym_cons_", dir=_temp_root()) as d:
                src, out = os.path.join(d, "in.glb"), os.path.join(d, "out")
                export_glb(context, obj, src)
                args = commands.consolidate_args(self.variant, str(recipe), src, out, budget_tris=self.budget,
                                                 allow_open=self.allow_open)
                doc, _res = run_cli_checked(args, timeout_s=900)
                result = os.path.join(out, commands.CONSOLIDATE_SAVES[self.variant])
                name = _unique(obj.name + "_fym_consolidated")
                if self.variant == "QUAD":
                    vs, fs = mesh_bridge.read_poly_obj(result)
                    ob = operators._new_object(name, vs, fs)
                else:
                    ob = import_glb(context, result, name)[0]
                    name_uv_layers(ob, src_names)
                    restore_source_data(ob, src_mats, src_col)
        except (RuntimeError, ValueError, OSError) as e:
            return _report_failure(self, e)
        wt = stamp_watertight(ob, commands.watertight_of(doc))
        self.report({"INFO"}, f"fymesher consolidate: {ob.name}, {len(ob.data.polygons)} faces; {wt}")
        return {"FINISHED"}


class FYM_OT_clean(bpy.types.Operator):
    """T210 clean of the active mesh (`clean.t210` through `fymesher run --attributes`): hole fill mode and
    keep_closed; UVs, materials, colours and the skin are carried"""

    bl_idname = "fymesher.clean"
    bl_label = "fymesher Clean"
    bl_options = {"REGISTER", "UNDO"}

    fill: bpy.props.EnumProperty(name="Hole fill", items=FILL_ITEMS, default="minimal")
    keep_closed: bpy.props.BoolProperty(name="Keep closed", default=False,
                                        description="put back dropped walls whose removal would open the mesh")
    allow_open: bpy.props.BoolProperty(name="Allow open", default=False,
                                       description="accept an open result of a closed input (--allow-open)")

    def execute(self, context):
        obj = operators._active_mesh(self, context)
        if obj is None:
            return {"CANCELLED"}
        src_names, src_mats, src_col = _source_data(obj)
        try:
            with tempfile.TemporaryDirectory(prefix="fym_clean_", dir=_temp_root()) as d:
                src, out, rp = os.path.join(d, "in.glb"), os.path.join(d, "out"), os.path.join(d, "clean.json")
                with open(rp, "w", encoding="utf-8") as fh:
                    json.dump(commands.clean_recipe(self.fill, self.keep_closed), fh)
                export_glb(context, obj, src)
                doc, _res = run_cli_checked(commands.run_args(rp, src, out, allow_open=self.allow_open),
                                            timeout_s=900)
                ob = import_glb(context, os.path.join(out, "out.glb"), _unique(obj.name + "_fym_clean"))[0]
        except (RuntimeError, ValueError, OSError) as e:
            return _report_failure(self, e)
        name_uv_layers(ob, src_names)
        restore_source_data(ob, src_mats, src_col)
        wt = stamp_watertight(ob, commands.watertight_of(doc))
        self.report({"INFO"}, f"fymesher clean ({self.fill}): {ob.name}, {len(ob.data.polygons)} faces; {wt}")
        return {"FINISHED"}


class FYM_OT_function_search(bpy.types.Operator):
    """Function search (opt-in, scripts/structure/run.py --levels): find the primitives / sweeps behind the shape and
    draw them at each level; every level becomes its own object"""

    bl_idname = "fymesher.function_search"
    bl_label = "Function Search (opt-in)"
    bl_options = {"REGISTER", "UNDO"}

    levels: bpy.props.StringProperty(name="Levels", default="min,300,3000",
                                     description="comma list of triangle budgets and/or 'min'")
    split_parts: bpy.props.BoolProperty(name="Split parts (fused scene)", default=False,
                                        description="--split parts: treat the input as one fused scene (FYM-FS6)")
    timeout_s: bpy.props.IntProperty(name="Timeout (s)", default=900, min=30, max=7200)

    @classmethod
    def poll(cls, context):
        # GUI: cache read only, a redraw never waits for a subprocess (register() primes the cache from a timer).
        # Background Blender has no redraw to block and runs no timers: probe here.
        ok, why = commands.function_search_status(probe=bpy.app.background)
        if not ok:
            cls.poll_message_set(why)
        obj = context.active_object
        return ok and obj is not None and obj.type == "MESH"

    def execute(self, context):
        obj = operators._active_mesh(self, context)
        if obj is None:
            return {"CANCELLED"}
        ok, why = commands.function_search_status()
        if not ok:
            self.report({"ERROR"}, f"function search unavailable: {why}")
            return {"CANCELLED"}
        d = None
        try:
            levels = commands.parse_levels(self.levels)
            root = commands.repo_root()
            v, f = operators._mesh_arrays(obj)
            d = tempfile.mkdtemp(prefix="fym_fs_", dir=_temp_root())
            src, out = os.path.join(d, "in.obj"), os.path.join(d, "out")
            mesh_bridge.write_obj(src, v.tolist(), f.tolist())
            cmd = commands.structure_args(mesh_bridge.find_spike_python(), root / commands.STRUCTURE_RUN, src, out,
                                          levels, split_parts=self.split_parts, cli=mesh_bridge.find_cli(),
                                          timeout_s=self.timeout_s)
            try:
                commands.run_checked(cmd, timeout_s=self.timeout_s + 60, cwd=str(root))
            except RuntimeError as e:
                prog = Path(out) / "program.json"
                why_doc = json.loads(prog.read_text()).get("decision", {}) if prog.is_file() else {}
                raise RuntimeError(f"function search: {why_doc.get('why') or e}") from e
            program = json.loads((Path(out) / "program.json").read_text(encoding="utf-8"))
            # read every level before creating any object: a missing OBJ leaves neither objects nor the directory
            meshes = [(lv, *mesh_bridge.read_poly_obj(Path(out) / lv["obj"]))
                      for lv in commands.structure_levels(program) if lv["obj"]]
        except (RuntimeError, ValueError, OSError) as e:
            if d is not None:  # the scratch directory is only kept (and recorded on the object) on success
                shutil.rmtree(d, ignore_errors=True)
            return _report_failure(self, e)
        made = []
        for lv, vs, fs in meshes:
            ob = operators._new_object(_unique(f"{obj.name}_fym_fs_{lv['level']}"), vs, fs)
            ob.matrix_world = obj.matrix_world.copy()
            summary = commands.structure_watertight_summary(lv["watertight"])
            ob["fymesher_watertight"] = json.dumps(lv["watertight"], sort_keys=True)
            ob["fymesher_watertight_summary"] = summary
            ob["fymesher_level"] = json.dumps({k: lv[k] for k in ("level", "tris", "budget_reached")})
            made.append(f"{lv['level']}: {len(fs)} faces, {summary}{lv['note']}")
        obj["fymesher_function_search_dir"] = d
        self.report({"INFO"}, "fymesher function search: " + "; ".join(made))
        return {"FINISHED"}


class FYM_PT_tools(bpy.types.Panel):
    bl_label = "Unwrap, Consolidate, Clean, Function Search"
    bl_idname = "FYM_PT_tools"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "fymesher"
    bl_options = {"DEFAULT_CLOSED"}  # FYM-B4: the same four operations are boxes of the Mesh panel on top
    bl_order = 3

    def draw(self, context):
        col = self.layout.column()
        obj = context.active_object
        if obj is None or obj.type != "MESH":
            col.label(text="select a mesh")
            return
        col.operator("fymesher.uv_unwrap")
        op = col.operator("fymesher.uv_unwrap", text="UV Unwrap into set 1")
        op.uv_set = "1"
        for i, text in enumerate(safety.CONSOLIDATE_WARNING_LINES):
            col.label(text=text, icon="BLANK1" if i else "ERROR")
        col.operator("fymesher.consolidate")
        quad_recipe, why = commands.consolidate_recipe("QUAD")
        row = col.row()
        row.enabled = quad_recipe is not None
        op = row.operator("fymesher.consolidate", text="Consolidate + Quads")
        op.variant = "QUAD"
        if quad_recipe is None:
            col.label(text=why)
        col.operator("fymesher.clean")
        ok, why = commands.function_search_status()
        row = col.row()
        row.enabled = ok
        row.operator("fymesher.function_search")
        if not ok:
            col.label(text="function search: " + why[:80])
        if "fymesher_watertight_summary" in obj:
            col.label(text="watertight: " + str(obj["fymesher_watertight_summary"])[:80])


_classes = (FYM_OT_uv_unwrap, FYM_OT_consolidate, FYM_OT_clean, FYM_OT_function_search, FYM_PT_tools)


def _prime_function_search():
    commands.prime_function_search()
    return None  # one shot


def register():
    for c in _classes:
        bpy.utils.register_class(c)
    bpy.app.timers.register(_prime_function_search, first_interval=1.0, persistent=True)


def unregister():
    if bpy.app.timers.is_registered(_prime_function_search):
        bpy.app.timers.unregister(_prime_function_search)
    for c in reversed(_classes):
        bpy.utils.unregister_class(c)
