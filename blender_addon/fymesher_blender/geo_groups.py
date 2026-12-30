"""Built-in Geometry Nodes group assets wrapping fymesher's named mesh attribute conventions.

Only imported inside Blender (`bpy`). Works both headless (depsgraph evaluation) and in the GUI
(Modifier stack + Asset Browser via `asset_mark()`).

Three groups:
  1. `FYM_Visualise_Attribute` : maps a scalar `fym_*` attribute through a red->yellow->green ramp
     into a colour attribute (`fym_vis_color`, `CORNER` / `FLOAT_COLOR`) and optionally assigns a
     preview material reading that colour attribute.
  2. `FYM_Select_By_Label`     : compares an integer label attribute (`fym_term_id`, `fym_component`,
     `fym_term_kind`, `fym_landmark`) against a target ID, stores a boolean mask (`fym_selected`),
     and optionally separates the matching geometry.
  3. `FYM_Build_Protect`       : builds `fym_protect` (`FACE`, `FLOAT`) from the rule
     `(visibility < threshold) OR (mask > mask_threshold)` so Geometry Nodes + Weight Paint feed
     directly back into `fymesher decimate --weights`.
"""

from __future__ import annotations

import functools
from typing import Any

import bpy

GROUP_VISUALISE = "FYM_Visualise_Attribute"
GROUP_SELECT = "FYM_Select_By_Label"
GROUP_PROTECT = "FYM_Build_Protect"
PREVIEW_MAT_NAME = "FYM_AttrPreview_Mat"


def _enabled_socket(sockets, name: str):
    """Return the active (enabled) socket with the given name, falling back to first matching name."""
    for s in sockets:
        if s.name == name and getattr(s, "enabled", True):
            return s
    for s in sockets:
        if s.name == name:
            return s
    raise KeyError(f"socket {name!r} not found in {[s.name for s in sockets]}")


def ensure_preview_material(attr_name: str = "fym_vis_color") -> bpy.types.Material:
    """Create (or reuse) a simple Principled BSDF material displaying a named colour attribute."""
    mat = bpy.data.materials.get(PREVIEW_MAT_NAME)
    if mat is None:
        mat = bpy.data.materials.new(PREVIEW_MAT_NAME)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (300, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (0, 0)
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.location = (-280, 0)
    attr.attribute_name = attr_name
    nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _fresh_geo_tree(name: str, rebuild: bool = False) -> tuple[bpy.types.NodeTree, bool]:
    ng = bpy.data.node_groups.get(name)
    if ng is not None and ng.bl_idname == "GeometryNodeTree" and not rebuild:
        return ng, False
    if ng is not None and ng.bl_idname != "GeometryNodeTree":  # not ours: fail before clearing anything
        raise TypeError(f"node group {name!r} exists and is a {ng.bl_idname}, not a geometry node tree; rename it")
    if ng is not None:
        ng.nodes.clear()
        ng.interface.clear()
    else:
        ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    return ng, True


def _mark_asset(ng: bpy.types.NodeTree, description: str) -> None:
    try:
        if getattr(ng, "asset_data", None) is None:
            ng.asset_mark()
        if ng.asset_data is not None:
            ng.asset_data.description = description
    except Exception:  # noqa: BLE001 - asset_mark is optional in restricted contexts
        pass


def _remove_on_build_failure(group_name: str):
    """If a build raises part-way, drop the half-built group so the next call rebuilds it
    instead of silently reusing an incomplete tree as if it were finished."""

    def deco(fn):
        @functools.wraps(fn)
        def wrapper(rebuild: bool = False):
            before = bpy.data.node_groups.get(group_name)
            reuse = before is not None and before.bl_idname == "GeometryNodeTree" and not rebuild
            try:
                return fn(rebuild=rebuild)
            except BaseException:
                if not reuse:
                    broken = bpy.data.node_groups.get(group_name)
                    ours = before is None or before.bl_idname == "GeometryNodeTree"
                    if ours and broken is not None and broken.bl_idname == "GeometryNodeTree":
                        try:
                            bpy.data.node_groups.remove(broken)
                        except Exception:  # noqa: BLE001 - keep the original error
                            pass
                raise

        return wrapper

    return deco


@_remove_on_build_failure(GROUP_VISUALISE)
def ensure_visualise_attribute_group(rebuild: bool = False) -> bpy.types.NodeTree:
    """Build or reuse `FYM_Visualise_Attribute`: scalar attribute -> red/yellow/green colour attribute."""
    ng, created = _fresh_geo_tree(GROUP_VISUALISE, rebuild=rebuild)
    if not created:
        return ng

    mat = ensure_preview_material("fym_vis_color")

    # Interface sockets
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    s_attr = ng.interface.new_socket("Attribute Name", in_out="INPUT", socket_type="NodeSocketString")
    s_attr.default_value = "fym_visibility"
    s_min = ng.interface.new_socket("Min Value", in_out="INPUT", socket_type="NodeSocketFloat")
    s_min.default_value = 0.0
    s_max = ng.interface.new_socket("Max Value", in_out="INPUT", socket_type="NodeSocketFloat")
    s_max.default_value = 1.0
    s_out_attr = ng.interface.new_socket("Output Color Attr", in_out="INPUT", socket_type="NodeSocketString")
    s_out_attr.default_value = "fym_vis_color"
    s_use_mat = ng.interface.new_socket("Assign Material", in_out="INPUT", socket_type="NodeSocketBool")
    s_use_mat.default_value = True
    s_mat = ng.interface.new_socket("Material", in_out="INPUT", socket_type="NodeSocketMaterial")
    s_mat.default_value = mat
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    nodes, links = ng.nodes, ng.links
    gi = nodes.new("NodeGroupInput")
    gi.location = (-600, 0)
    go = nodes.new("NodeGroupOutput")
    go.location = (620, 0)

    n_read = nodes.new("GeometryNodeInputNamedAttribute")
    n_read.data_type = "FLOAT"
    n_read.location = (-360, -140)

    n_map = nodes.new("ShaderNodeMapRange")
    n_map.data_type = "FLOAT"
    n_map.clamp = True
    n_map.location = (-160, -140)
    n_map.inputs["To Min"].default_value = 0.0
    n_map.inputs["To Max"].default_value = 1.0

    n_ramp = nodes.new("ShaderNodeValToRGB")
    n_ramp.location = (40, -140)
    elems = n_ramp.color_ramp.elements
    elems[0].position = 0.0
    elems[0].color = (0.9, 0.1, 0.1, 1.0)  # low / hidden = red
    elems[1].position = 1.0
    elems[1].color = (0.1, 0.85, 0.25, 1.0)  # high / visible = green
    mid = elems.new(0.5)
    mid.color = (0.95, 0.85, 0.15, 1.0)  # mid = yellow

    n_store = nodes.new("GeometryNodeStoreNamedAttribute")
    n_store.domain = "FACE"
    n_store.data_type = "FLOAT_COLOR"
    n_store.location = (260, 40)

    n_setmat = nodes.new("GeometryNodeSetMaterial")
    n_setmat.location = (420, -60)

    n_switch = nodes.new("GeometryNodeSwitch")
    n_switch.input_type = "GEOMETRY"
    n_switch.location = (460, 120)

    links.new(gi.outputs["Attribute Name"], n_read.inputs["Name"])
    links.new(_enabled_socket(n_read.outputs, "Attribute"), _enabled_socket(n_map.inputs, "Value"))
    links.new(gi.outputs["Min Value"], _enabled_socket(n_map.inputs, "From Min"))
    links.new(gi.outputs["Max Value"], _enabled_socket(n_map.inputs, "From Max"))
    links.new(_enabled_socket(n_map.outputs, "Result"), n_ramp.inputs[0])

    links.new(gi.outputs["Geometry"], n_store.inputs["Geometry"])
    links.new(gi.outputs["Output Color Attr"], n_store.inputs["Name"])
    links.new(n_ramp.outputs["Color"], _enabled_socket(n_store.inputs, "Value"))

    links.new(n_store.outputs["Geometry"], n_setmat.inputs["Geometry"])
    links.new(gi.outputs["Material"], n_setmat.inputs["Material"])

    links.new(gi.outputs["Assign Material"], n_switch.inputs["Switch"])
    links.new(n_store.outputs["Geometry"], _enabled_socket(n_switch.inputs, "False"))
    links.new(n_setmat.outputs["Geometry"], _enabled_socket(n_switch.inputs, "True"))
    links.new(_enabled_socket(n_switch.outputs, "Output"), go.inputs["Geometry"])

    _mark_asset(ng, "Visualise a fymesher scalar attribute (e.g. fym_visibility) as colour")
    return ng


@_remove_on_build_failure(GROUP_SELECT)
def ensure_select_by_label_group(rebuild: bool = False) -> bpy.types.NodeTree:
    """Build or reuse `FYM_Select_By_Label`: selects faces where an integer label equals `Label`."""
    ng, created = _fresh_geo_tree(GROUP_SELECT, rebuild=rebuild)
    if not created:
        return ng

    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    s_attr = ng.interface.new_socket("Attribute Name", in_out="INPUT", socket_type="NodeSocketString")
    s_attr.default_value = "fym_term_id"
    s_lbl = ng.interface.new_socket("Label", in_out="INPUT", socket_type="NodeSocketInt")
    s_lbl.default_value = 1
    s_inv = ng.interface.new_socket("Invert", in_out="INPUT", socket_type="NodeSocketBool")
    s_inv.default_value = False
    s_sep = ng.interface.new_socket("Separate Geometry", in_out="INPUT", socket_type="NodeSocketBool")
    s_sep.default_value = True
    s_mask = ng.interface.new_socket("Store Mask Name", in_out="INPUT", socket_type="NodeSocketString")
    s_mask.default_value = "fym_selected"

    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Selection", in_out="OUTPUT", socket_type="NodeSocketBool")

    nodes, links = ng.nodes, ng.links
    gi = nodes.new("NodeGroupInput")
    gi.location = (-600, 0)
    go = nodes.new("NodeGroupOutput")
    go.location = (620, 0)

    n_read = nodes.new("GeometryNodeInputNamedAttribute")
    n_read.data_type = "INT"
    n_read.location = (-360, -140)

    n_cmp = nodes.new("FunctionNodeCompare")
    n_cmp.data_type = "INT"
    n_cmp.operation = "EQUAL"
    n_cmp.location = (-160, -140)

    n_not = nodes.new("FunctionNodeBooleanMath")
    n_not.operation = "NOT"
    n_not.location = (20, -240)

    n_sw_inv = nodes.new("GeometryNodeSwitch")
    n_sw_inv.input_type = "BOOLEAN"
    n_sw_inv.location = (180, -140)

    n_store = nodes.new("GeometryNodeStoreNamedAttribute")
    n_store.domain = "FACE"
    n_store.data_type = "BOOLEAN"
    n_store.location = (220, 80)

    n_sep = nodes.new("GeometryNodeSeparateGeometry")
    n_sep.domain = "FACE"
    n_sep.location = (400, -20)

    n_sw_geo = nodes.new("GeometryNodeSwitch")
    n_sw_geo.input_type = "GEOMETRY"
    n_sw_geo.location = (460, 140)

    links.new(gi.outputs["Attribute Name"], n_read.inputs["Name"])
    links.new(_enabled_socket(n_read.outputs, "Attribute"), _enabled_socket(n_cmp.inputs, "A"))
    links.new(gi.outputs["Label"], _enabled_socket(n_cmp.inputs, "B"))

    links.new(n_cmp.outputs["Result"], n_not.inputs[0])
    links.new(gi.outputs["Invert"], n_sw_inv.inputs["Switch"])
    links.new(n_cmp.outputs["Result"], _enabled_socket(n_sw_inv.inputs, "False"))
    links.new(n_not.outputs[0], _enabled_socket(n_sw_inv.inputs, "True"))

    sel_out = _enabled_socket(n_sw_inv.outputs, "Output")
    links.new(gi.outputs["Geometry"], n_store.inputs["Geometry"])
    links.new(gi.outputs["Store Mask Name"], n_store.inputs["Name"])
    links.new(sel_out, _enabled_socket(n_store.inputs, "Value"))

    links.new(n_store.outputs["Geometry"], n_sep.inputs["Geometry"])
    links.new(sel_out, n_sep.inputs["Selection"])

    links.new(gi.outputs["Separate Geometry"], n_sw_geo.inputs["Switch"])
    links.new(n_store.outputs["Geometry"], _enabled_socket(n_sw_geo.inputs, "False"))
    links.new(n_sep.outputs["Selection"], _enabled_socket(n_sw_geo.inputs, "True"))

    links.new(_enabled_socket(n_sw_geo.outputs, "Output"), go.inputs["Geometry"])
    links.new(sel_out, go.inputs["Selection"])

    _mark_asset(ng, "Select / isolate faces matching a fymesher integer label (fym_term_id, fym_component, ...)")
    return ng


@_remove_on_build_failure(GROUP_PROTECT)
def ensure_build_protect_group(rebuild: bool = False) -> bpy.types.NodeTree:
    """Build or reuse `FYM_Build_Protect`: writes `fym_protect` (`FACE`, `FLOAT`) from
    `(visibility < Visibility Threshold) OR (mask > Mask Threshold)`."""
    ng, created = _fresh_geo_tree(GROUP_PROTECT, rebuild=rebuild)
    if not created:
        return ng

    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    s_vis = ng.interface.new_socket("Visibility Attr", in_out="INPUT", socket_type="NodeSocketString")
    s_vis.default_value = "fym_visibility"
    s_vthr = ng.interface.new_socket("Visibility Threshold", in_out="INPUT", socket_type="NodeSocketFloat")
    s_vthr.default_value = 0.25
    s_mask = ng.interface.new_socket("Mask Attr", in_out="INPUT", socket_type="NodeSocketString")
    s_mask.default_value = "fym_mask"
    s_mthr = ng.interface.new_socket("Mask Threshold", in_out="INPUT", socket_type="NodeSocketFloat")
    s_mthr.default_value = 0.5
    s_pw = ng.interface.new_socket("Protected Weight", in_out="INPUT", socket_type="NodeSocketFloat")
    s_pw.default_value = 10.0
    s_bw = ng.interface.new_socket("Base Weight", in_out="INPUT", socket_type="NodeSocketFloat")
    s_bw.default_value = 1.0
    s_out = ng.interface.new_socket("Output Attr", in_out="INPUT", socket_type="NodeSocketString")
    s_out.default_value = "fym_protect"

    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    nodes, links = ng.nodes, ng.links
    gi = nodes.new("NodeGroupInput")
    gi.location = (-620, 0)
    go = nodes.new("NodeGroupOutput")
    go.location = (560, 0)

    n_vis = nodes.new("GeometryNodeInputNamedAttribute")
    n_vis.data_type = "FLOAT"
    n_vis.location = (-360, -80)

    n_cmp_vis = nodes.new("FunctionNodeCompare")
    n_cmp_vis.data_type = "FLOAT"
    n_cmp_vis.operation = "LESS_THAN"
    n_cmp_vis.location = (-160, -80)

    n_mask = nodes.new("GeometryNodeInputNamedAttribute")
    n_mask.data_type = "FLOAT"
    n_mask.location = (-360, -280)

    n_cmp_mask = nodes.new("FunctionNodeCompare")
    n_cmp_mask.data_type = "FLOAT"
    n_cmp_mask.operation = "GREATER_THAN"
    n_cmp_mask.location = (-160, -280)

    n_or = nodes.new("FunctionNodeBooleanMath")
    n_or.operation = "OR"
    n_or.location = (40, -180)

    n_sw = nodes.new("GeometryNodeSwitch")
    n_sw.input_type = "FLOAT"
    n_sw.location = (200, -140)

    n_store = nodes.new("GeometryNodeStoreNamedAttribute")
    n_store.domain = "FACE"
    n_store.data_type = "FLOAT"
    n_store.location = (380, 40)

    links.new(gi.outputs["Visibility Attr"], n_vis.inputs["Name"])
    links.new(_enabled_socket(n_vis.outputs, "Attribute"), _enabled_socket(n_cmp_vis.inputs, "A"))
    links.new(gi.outputs["Visibility Threshold"], _enabled_socket(n_cmp_vis.inputs, "B"))

    links.new(gi.outputs["Mask Attr"], n_mask.inputs["Name"])
    links.new(_enabled_socket(n_mask.outputs, "Attribute"), _enabled_socket(n_cmp_mask.inputs, "A"))
    links.new(gi.outputs["Mask Threshold"], _enabled_socket(n_cmp_mask.inputs, "B"))

    links.new(n_cmp_vis.outputs["Result"], n_or.inputs[0])
    links.new(n_cmp_mask.outputs["Result"], n_or.inputs[1])

    links.new(n_or.outputs[0], n_sw.inputs["Switch"])
    links.new(gi.outputs["Base Weight"], _enabled_socket(n_sw.inputs, "False"))
    links.new(gi.outputs["Protected Weight"], _enabled_socket(n_sw.inputs, "True"))

    links.new(gi.outputs["Geometry"], n_store.inputs["Geometry"])
    links.new(gi.outputs["Output Attr"], n_store.inputs["Name"])
    links.new(_enabled_socket(n_sw.outputs, "Output"), _enabled_socket(n_store.inputs, "Value"))
    links.new(n_store.outputs["Geometry"], go.inputs["Geometry"])

    _mark_asset(ng, "Build fym_protect (FACE FLOAT) from visibility < threshold OR painted mask > threshold")
    return ng


def ensure_all_groups(rebuild: bool = False) -> dict[str, bpy.types.NodeTree]:
    return {
        "VISUALISE": ensure_visualise_attribute_group(rebuild=rebuild),
        "SELECT_LABEL": ensure_select_by_label_group(rebuild=rebuild),
        "BUILD_PROTECT": ensure_build_protect_group(rebuild=rebuild),
    }


def set_modifier_inputs(mod: bpy.types.Modifier, values: dict[str, Any]) -> None:
    """Assign Geometry Nodes modifier input sockets by human socket name via `node_group.interface`.
    Supports Blender 5.x (`mod.properties.inputs.<identifier>.value`) and Blender 4.2-4.x (`mod[identifier]`)."""
    ng = mod.node_group
    if ng is None:
        return
    name_to_id: dict[str, str] = {}
    for item in ng.interface.items_tree:
        if getattr(item, "item_type", None) == "SOCKET" and getattr(item, "in_out", None) == "INPUT":
            name_to_id[item.name] = item.identifier
    props = getattr(mod, "properties", None)
    props_inputs = getattr(props, "inputs", None) if props is not None else None
    for k, v in values.items():
        if k not in name_to_id:
            continue
        ident = name_to_id[k]
        if props_inputs is not None and hasattr(props_inputs, ident):
            sock_prop = getattr(props_inputs, ident)
            sock_prop.value = v
        else:
            mod[ident] = v


def attach_geo_group(
    obj: bpy.types.Object,
    group_key: str,
    *,
    modifier_name: str | None = None,
    inputs: dict[str, Any] | None = None,
) -> bpy.types.Modifier:
    """Ensure the requested fymesher Geometry Nodes group exists and attach it as a NODES modifier on `obj`."""
    builders = {
        "VISUALISE": (GROUP_VISUALISE, ensure_visualise_attribute_group),
        "SELECT_LABEL": (GROUP_SELECT, ensure_select_by_label_group),
        "BUILD_PROTECT": (GROUP_PROTECT, ensure_build_protect_group),
    }
    if group_key not in builders:
        raise ValueError(f"unknown geo group {group_key!r} (expected {sorted(builders)})")
    default_name, fn = builders[group_key]
    ng = fn()
    mname = modifier_name or default_name
    mod = obj.modifiers.get(mname)
    if mod is None or mod.type != "NODES":
        mod = obj.modifiers.new(name=mname, type="NODES")
    mod.node_group = ng
    if inputs:
        set_modifier_inputs(mod, inputs)
    return mod
