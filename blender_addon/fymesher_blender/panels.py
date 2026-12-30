"""Sidebar panels (M4 guides + N1 attributes & Geometry Nodes helpers). Only imported inside Blender."""

import json

import bpy

from . import safety


class FYM_PT_main(bpy.types.Panel):
    bl_label = "fymesher"
    bl_idname = "FYM_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "fymesher"
    bl_options = {"DEFAULT_CLOSED"}  # FYM-B4: the Mesh panel is on top
    bl_order = 1

    def draw(self, context):
        col = self.layout.column()
        obj = context.active_object
        if obj is None or obj.type != "MESH":
            col.label(text="select a mesh")
            return
        s = obj.fymesher
        box = col.box()
        box.label(text="Strokes")
        box.prop(s, "kind")
        row = box.row()
        row.prop(s, "snap")
        row.prop(s, "snap_radius")
        box.operator("fymesher.draw_stroke", text="Draw stroke")
        op = box.operator("fymesher.draw_stroke", text="Draw loop")
        op.as_loop = True
        box.operator("fymesher.strokes_to_guides")
        box = col.box()
        box.label(text="Loops, poles, density, symmetry")
        box.operator("fymesher.loop_pick")
        box.operator("fymesher.add_pole")
        box.operator("fymesher.density_group")
        box.prop(s, "density_scale")
        box.prop(s, "symmetry")
        box = col.box()
        box.label(text="Preview")
        box.prop(s, "preview_budget")
        box.prop(s, "live")
        box.operator("fymesher.preview")
        row = col.row()
        row.enabled = False  # FYM-FIX322: a dead end: no file path can be chosen from here
        row.operator("fymesher.export_guides")
        for text in safety.EXPORT_GUIDES_WHY_LINES:
            col.label(text=text)
        col.operator("fymesher.clear_guides")
        col.operator("fymesher.remesh")
        if "fymesher_guides" in obj:
            try:
                g = json.loads(obj["fymesher_guides"])
                col.label(text=f"{len(g.get('strokes', []))} strokes, {len(g.get('loops', []))} loops")
            except (ValueError, TypeError, AttributeError):  # bad JSON, non-string property, non-object JSON
                col.label(text="guides: unreadable JSON")
        prev = bpy.data.objects.get(obj.name + "_fym_preview")
        if prev is not None and "fymesher_check" in prev:
            col.label(text="preview: " + prev["fymesher_check"][:60])


class FYM_PT_attributes(bpy.types.Panel):
    bl_label = "Attributes & GeoNodes"
    bl_idname = "FYM_PT_attributes"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "fymesher"
    bl_options = {"DEFAULT_CLOSED"}
    bl_order = 2

    def draw(self, context):
        col = self.layout.column()
        obj = context.active_object
        if obj is None or obj.type != "MESH":
            col.label(text="select a mesh")
            return
        box = col.box()
        box.label(text="Analysis -> Mesh Attributes")
        box.operator("fymesher.attr_visibility")
        box.operator("fymesher.attr_features")
        box.operator("fymesher.attr_components")
        box.operator("fymesher.attr_structure")
        box.operator("fymesher.attr_landmarks")

        box = col.box()
        box.label(text="Attributes -> fymesher")
        box.operator("fymesher.attr_init_protect")
        box.operator("fymesher.decimate_with_weights")
        box.operator("fymesher.edges_to_guides")

        box = col.box()
        box.label(text="Geometry Nodes Helpers")
        for key, lbl in (
            ("VISUALISE", "Visualise Attribute"),
            ("SELECT_LABEL", "Select by Label"),
            ("BUILD_PROTECT", "Build fym_protect"),
        ):
            op = box.operator("fymesher.add_geo_group", text=lbl)
            op.group = key

        fym_attrs = [a.name for a in obj.data.attributes if a.name.startswith("fym_")]
        if fym_attrs:
            col.label(text="Attrs: " + ", ".join(fym_attrs[:5]))


_classes = (FYM_PT_main, FYM_PT_attributes)


def register():
    for c in _classes:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(_classes):
        bpy.utils.unregister_class(c)
