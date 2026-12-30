"""Custom Blender Node Tree ('Fymesher Nodes') generated dynamically from `fymesher modules --json`.

Only imported inside Blender (`bpy`). Works both headless and in the GUI (Node Editor > Fymesher Nodes).

Architecture:
  - `FymesherNodeTree` (`bpy.types.NodeTree`) carries recipe-level metadata (`id`, `doc`, `load`, `budget`).
  - Typed sockets (`Surface`, `Visibility`, `Features`, `CrossField`, `Guides`, `Measures`, `Report`)
    mirror `fymesher-core`'s typed slot system.
  - One `bpy.types.Node` subclass is generated per module in `fymesher modules --json` with typed
    parameter properties + bounds parsed from `ParamDoc` and typed input/output sockets from `inputs`/`provides`.
  - `Mesh Input` picks a Blender mesh object (never overwritten) and optional candidate object.
  - `Mesh Output` represents a recipe `save` step and writes a NEW Blender mesh object on execution.
  - The executor topologically sorts the tree, exports -> runs `fymesher run` in a temp cache directory
    under a timeout -> imports geometry / attributes, with per-node content-addressed caching and
    per-node preview (output mesh object or named attributes on a preview copy).
  - Bidirectional Recipe JSON <-> Node Tree import/export is lossless across all builtin recipes.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import bpy
import numpy as np

from . import attributes, mesh_bridge, schema

TREE_IDNAME = "FymesherNodeTree"

# Guard to avoid marking default values as user-overridden during programmatic recipe import
_SUPPRESS_PARAM_UPDATES = False

# Dynamically generated & registered module node classes
_DYNAMIC_NODE_CLASSES: list[type] = []
_MODULE_CLASS_BY_ID: dict[str, type] = {}
_LOADED_MODULES_SPEC: dict[str, Any] = {}


# ---------------------------------------------------------------------------------------------------------------------
# Tree-level update helpers


def _on_budget_tris_update(self, _context):
    if _SUPPRESS_PARAM_UPDATES:
        return
    try:
        cur = json.loads(self.budget_json) if self.budget_json.strip() else None
    except json.JSONDecodeError:
        cur = None
    if self.budget_tris <= 0:
        if cur is not None:
            cur["tris"] = None
            self.budget_json = json.dumps(cur)
        return
    if cur is None:
        cur = {"lods": None, "screen": None, "tolerance": 1.02, "tris": int(self.budget_tris)}
    else:
        cur["tris"] = int(self.budget_tris)
    self.budget_json = json.dumps(cur)


class FymesherNodeTree(bpy.types.NodeTree):
    """Fymesher module pipeline node tree (executes via the fymesher router CLI)"""

    bl_idname = TREE_IDNAME
    bl_label = "Fymesher Nodes"
    bl_icon = "NODETREE"

    recipe_id: bpy.props.StringProperty(name="Recipe ID", default="custom")
    recipe_doc: bpy.props.StringProperty(name="Description", default="")
    load_weld_mode: bpy.props.EnumProperty(
        name="Load Weld",
        items=[
            ("exact", "Exact", "Weld exact duplicate vertices"),
            ("raw", "Raw", "Load without welding"),
            ("tol", "Tolerance", "Weld vertices within tolerance"),
            ("keep_faces", "Keep Faces", "Weld vertices without dropping or reordering faces"),
        ],
        default="exact",
    )
    load_weld_tol: bpy.props.FloatProperty(name="Weld Tol", default=0.0, min=0.0)
    load_provenance: bpy.props.EnumProperty(
        name="Provenance",
        items=[
            ("unknown", "Unknown", ""),
            ("scan", "Scan", ""),
            ("artist", "Artist", ""),
            ("generated", "Generated", ""),
            ("synthetic", "Synthetic", ""),
        ],
        default="unknown",
    )
    budget_tris: bpy.props.IntProperty(
        name="Budget Tris",
        description="Pipeline triangle budget ($budget.tris; 0 = unset)",
        default=0,
        min=0,
        max=10_000_000,
        update=_on_budget_tris_update,
    )
    budget_json: bpy.props.StringProperty(name="Budget JSON", default="")
    cache_dir: bpy.props.StringProperty(name="Cache Dir (temp)", default="")
    last_run_json: bpy.props.StringProperty(name="Last Run Summary", default="")


# ---------------------------------------------------------------------------------------------------------------------
# Typed Custom Sockets


class _FymSocketBase(bpy.types.NodeSocket):
    _socket_color = (0.6, 0.6, 0.6, 1.0)

    def draw(self, context, layout, node, text):
        layout.label(text=text)

    @classmethod
    def draw_color_simple(cls):
        return cls._socket_color


class FymSocketSurface(_FymSocketBase):
    bl_idname = "FymSocketSurface"
    bl_label = "Surface"
    _socket_color = schema.SOCKET_COLORS["FymSocketSurface"]


class FymSocketVisibility(_FymSocketBase):
    bl_idname = "FymSocketVisibility"
    bl_label = "Visibility"
    _socket_color = schema.SOCKET_COLORS["FymSocketVisibility"]


class FymSocketFeatures(_FymSocketBase):
    bl_idname = "FymSocketFeatures"
    bl_label = "Features"
    _socket_color = schema.SOCKET_COLORS["FymSocketFeatures"]


class FymSocketCrossField(_FymSocketBase):
    bl_idname = "FymSocketCrossField"
    bl_label = "CrossField"
    _socket_color = schema.SOCKET_COLORS["FymSocketCrossField"]


class FymSocketGuides(_FymSocketBase):
    bl_idname = "FymSocketGuides"
    bl_label = "Guides"
    _socket_color = schema.SOCKET_COLORS["FymSocketGuides"]


class FymSocketMeasures(_FymSocketBase):
    bl_idname = "FymSocketMeasures"
    bl_label = "Measures"
    _socket_color = schema.SOCKET_COLORS["FymSocketMeasures"]


class FymSocketReport(_FymSocketBase):
    bl_idname = "FymSocketReport"
    bl_label = "Report"
    _socket_color = schema.SOCKET_COLORS["FymSocketReport"]


_SOCKET_CLASSES = (
    FymSocketSurface,
    FymSocketVisibility,
    FymSocketFeatures,
    FymSocketCrossField,
    FymSocketGuides,
    FymSocketMeasures,
    FymSocketReport,
)


# ---------------------------------------------------------------------------------------------------------------------
# Base Mixin & Special I/O Nodes


class FymTreeNodeMixin:
    @classmethod
    def poll(cls, ntree):
        return ntree.bl_idname == TREE_IDNAME


def _is_mesh_object(_self, obj):
    return obj is not None and obj.type == "MESH"


class FymNode_MeshInput(FymTreeNodeMixin, bpy.types.Node):
    """Source Blender mesh input for a Fymesher node tree (read-only; never overwritten)"""

    bl_idname = "FymNode_MeshInput"
    bl_label = "Mesh Input"
    bl_icon = "MESH_DATA"

    source_object: bpy.props.PointerProperty(name="Mesh", type=bpy.types.Object, poll=_is_mesh_object)
    candidate_object: bpy.props.PointerProperty(name="Candidate", type=bpy.types.Object, poll=_is_mesh_object)
    use_evaluated: bpy.props.BoolProperty(name="Use Evaluated Modifiers", default=False)
    step_order: bpy.props.IntProperty(name="Order", default=-1)
    cache_key: bpy.props.StringProperty(name="Cache Key", default="")

    def init(self, context):
        self.outputs.new("FymSocketSurface", "Surface")
        self.outputs.new("FymSocketSurface", "Candidate")
        self.width = 210

    def draw_buttons(self, context, layout):
        layout.prop(self, "source_object")
        layout.prop(self, "candidate_object")
        layout.prop(self, "use_evaluated")


class FymNode_MeshOutput(FymTreeNodeMixin, bpy.types.Node):
    """Save / output node: creates or updates a NEW Blender mesh object (never overwrites source)"""

    bl_idname = "FymNode_MeshOutput"
    bl_label = "Mesh Output"
    bl_icon = "EXPORT"

    output_name: bpy.props.StringProperty(name="Output Object", default="")
    step_id: bpy.props.StringProperty(name="Step ID", default="out")
    step_id_is_null: bpy.props.BoolProperty(name="Step ID Null", default=False)
    save_path: bpy.props.StringProperty(name="Save Path", default="out.glb")
    save_what: bpy.props.StringProperty(name="Save What", default="")
    save_writer: bpy.props.StringProperty(name="Writer", default="")
    step_order: bpy.props.IntProperty(name="Order", default=1000)
    cache_key: bpy.props.StringProperty(name="Cache Key", default="")
    cache_status: bpy.props.StringProperty(name="Status", default="")
    last_output_object: bpy.props.StringProperty(name="Last Output", default="")

    def init(self, context):
        self.inputs.new("FymSocketSurface", "Surface")
        self.inputs.new("FymSocketVisibility", "Visibility")
        self.inputs.new("FymSocketFeatures", "Features")
        self.inputs.new("FymSocketCrossField", "CrossField")
        self.inputs.new("FymSocketReport", "Report")
        self.width = 220

    def draw_buttons(self, context, layout):
        layout.prop(self, "output_name")
        layout.prop(self, "save_path")
        if self.save_what:
            layout.prop(self, "save_what")
        if self.cache_status:
            layout.label(text=f"Status: {self.cache_status}")
        if self.last_output_object:
            layout.label(text=f"Object: {self.last_output_object}")

    def draw_buttons_ext(self, context, layout):
        self.draw_buttons(context, layout)
        layout.prop(self, "step_id")
        layout.prop(self, "save_what")
        layout.prop(self, "save_writer")


# ---------------------------------------------------------------------------------------------------------------------
# Dynamic Module Node Generator (from `fymesher modules --json`)


def _make_param_updater(param_name: str):
    def _update(self, _context):
        if _SUPPRESS_PARAM_UPDATES:
            return
        self.params_was_null = False
        try:
            ov = json.loads(self.param_overrides_json) if self.param_overrides_json else {}
        except json.JSONDecodeError:
            ov = {}
        ov[param_name] = "__prop__"
        self.param_overrides_json = json.dumps(ov, sort_keys=True)

    return _update


def _bpy_prop_for_param(pspec: dict[str, Any]):
    kind = pspec["kind"]
    name = pspec["name"]
    doc = pspec["doc"][:240]
    upd = _make_param_updater(name)
    if kind == "bool":
        return bpy.props.BoolProperty(name=name, description=doc, default=bool(pspec["default"]), update=upd)
    if kind == "int":
        kw: dict[str, Any] = {"name": name, "description": doc, "default": int(pspec["default"]), "update": upd}
        if pspec["min"] is not None:
            kw["min"] = int(pspec["min"])
        if pspec["max"] is not None:
            kw["max"] = int(pspec["max"])
        return bpy.props.IntProperty(**kw)
    if kind == "float":
        kw = {"name": name, "description": doc, "default": float(pspec["default"]), "precision": 4, "update": upd}
        if pspec["min"] is not None:
            kw["min"] = float(pspec["min"])
        if pspec["max"] is not None:
            kw["max"] = float(pspec["max"])
        return bpy.props.FloatProperty(**kw)
    if kind == "enum":
        return bpy.props.EnumProperty(
            name=name,
            description=doc,
            items=pspec["enum_items"],
            default=str(pspec["default"]),
            update=upd,
        )
    return bpy.props.StringProperty(name=name, description=doc, default=str(pspec["default"]), update=upd)


class FymModuleNodeBase(FymTreeNodeMixin, bpy.types.Node):
    """Shared base for every dynamically generated fymesher module node."""

    fym_module_id: str = ""
    fym_module_kind: str = ""
    fym_module_summary: str = ""
    fym_param_specs: list[dict[str, Any]] = []
    fym_input_slots: list[dict[str, Any]] = []
    fym_provides: list[str] = []

    step_id: bpy.props.StringProperty(name="Step ID", default="")
    pin_ref: bpy.props.StringProperty(name="Pin Ref", default="")
    when_expr: bpy.props.StringProperty(name="When", default="")
    step_order: bpy.props.IntProperty(name="Order", default=0)
    params_was_null: bpy.props.BoolProperty(name="Params Null", default=True)
    param_overrides_json: bpy.props.StringProperty(name="Param Overrides", default="{}")
    cache_key: bpy.props.StringProperty(name="Cache Key", default="")
    cache_status: bpy.props.StringProperty(name="Status", default="")
    last_report_json: bpy.props.StringProperty(name="Last Report", default="")
    preview_object_name: bpy.props.StringProperty(name="Preview Object", default="")

    def _default_step_id(self) -> str:
        base = self.fym_module_id.split(".")[-1]
        nt = getattr(self, "id_data", None)
        if nt is None:
            return base
        used = {getattr(n, "step_id", "") for n in nt.nodes if n is not self}
        if base not in used:
            return base
        i = 2
        while f"{base}_{i}" in used:
            i += 1
        return f"{base}_{i}"

    def init(self, context):
        self.step_id = self._default_step_id()
        self.inputs.new("FymSocketSurface", "Surface")
        if self.fym_module_id in ("metric.dist", "metric.quality", "metric.guide_check"):
            self.inputs.new("FymSocketSurface", "Candidate")
        for slot in self.fym_input_slots:
            sock_id = schema.SOCKET_KIND_MAP.get(slot["kind"], "FymSocketSurface")
            self.inputs.new(sock_id, slot["name"])
        self.outputs.new("FymSocketSurface", "Surface")
        for prov in self.fym_provides:
            sock_id = schema.SOCKET_KIND_MAP.get(prov, "FymSocketReport")
            self.outputs.new(sock_id, prov)
        self.outputs.new("FymSocketReport", "Report")
        self.width = 240

    def draw_buttons(self, context, layout):
        layout.prop(self, "step_id")
        for ps in self.fym_param_specs[:4]:
            layout.prop(self, ps["prop_name"])
        if len(self.fym_param_specs) > 4:
            layout.label(text=f"+{len(self.fym_param_specs) - 4} more in Sidebar (N)")
        row = layout.row()
        op = row.operator("fymesher.nodes_preview_node", text="Preview Node")
        op.node_name = self.name
        if self.cache_status:
            layout.label(text=f"{self.cache_status} ({self.cache_key[:8]})")

    def draw_buttons_ext(self, context, layout):
        layout.label(text=self.fym_module_id)
        if self.fym_module_summary:
            layout.label(text=self.fym_module_summary[:72])
        layout.prop(self, "step_id")
        layout.prop(self, "pin_ref")
        for ps in self.fym_param_specs:
            layout.prop(self, ps["prop_name"])
        if self.preview_object_name:
            layout.label(text=f"Preview: {self.preview_object_name}")

    def collect_params_dict(self) -> dict[str, Any] | None:
        """Assemble the recipe JSON `params` dict (or `None` when untouched defaults) from this node."""
        try:
            overrides = json.loads(self.param_overrides_json) if self.param_overrides_json else {}
        except json.JSONDecodeError:
            overrides = {}
        if self.params_was_null and not overrides:
            return None
        spec_by_name = {p["name"]: p for p in self.fym_param_specs}
        out: dict[str, Any] = {}
        for pname, marker in overrides.items():
            if marker != "__prop__":
                # Raw JSON / expression override such as `"$budget.tris"` or `["$budget.tris"]`
                out[pname] = marker
                continue
            ps = spec_by_name.get(pname)
            if ps is None:
                continue
            val = getattr(self, ps["prop_name"])
            if ps["kind"] == "json":
                s = str(val).strip()
                if s == "" or s == "null":
                    out[pname] = None
                else:
                    try:
                        out[pname] = json.loads(s)
                    except json.JSONDecodeError:
                        out[pname] = s
            elif ps["kind"] == "bool":
                out[pname] = bool(val)
            elif ps["kind"] == "int":
                out[pname] = int(val)
            elif ps["kind"] == "float":
                out[pname] = float(val)
            else:
                out[pname] = str(val)
        return out

    def apply_params_dict(self, params: dict[str, Any] | None, budget: dict[str, Any] | None = None) -> None:
        """Populate typed Blender properties and override markers from a recipe step's `params`."""
        global _SUPPRESS_PARAM_UPDATES
        prev = _SUPPRESS_PARAM_UPDATES
        _SUPPRESS_PARAM_UPDATES = True
        try:
            if params is None:
                self.params_was_null = True
                self.param_overrides_json = "{}"
                return
            self.params_was_null = False
            spec_by_name = {p["name"]: p for p in self.fym_param_specs}
            overrides: dict[str, Any] = {}
            for pname, val in params.items():
                ps = spec_by_name.get(pname)
                if ps is None:
                    overrides[pname] = val
                    continue
                is_expr = isinstance(val, str) and val.startswith("$")
                has_nested_expr = isinstance(val, list) and any(isinstance(x, str) and x.startswith("$") for x in val)
                if is_expr or has_nested_expr:
                    overrides[pname] = val
                    # Still show resolved preview value in widget when possible
                    if is_expr and val == "$budget.tris" and budget and budget.get("tris") is not None:
                        if ps["kind"] == "int":
                            setattr(self, ps["prop_name"], int(budget["tris"]))
                        elif ps["kind"] == "json":
                            setattr(self, ps["prop_name"], json.dumps(val))
                    elif ps["kind"] == "json":
                        setattr(self, ps["prop_name"], json.dumps(val))
                else:
                    overrides[pname] = "__prop__"
                    if ps["kind"] == "bool":
                        setattr(self, ps["prop_name"], bool(val))
                    elif ps["kind"] == "int":
                        setattr(self, ps["prop_name"], int(val))
                    elif ps["kind"] == "float":
                        setattr(self, ps["prop_name"], float(val))
                    elif ps["kind"] in ("enum", "string"):
                        setattr(self, ps["prop_name"], str(val))
                    else:
                        setattr(self, ps["prop_name"], json.dumps(val))
            self.param_overrides_json = json.dumps(overrides, sort_keys=True)
        finally:
            _SUPPRESS_PARAM_UPDATES = prev


def generate_module_node_classes(mod_spec: dict[str, Any]) -> list[type]:
    """Build one `bpy.types.Node` subclass per module entry from `fymesher modules --json`."""
    classes: list[type] = []
    for mod in mod_spec.get("modules", []):
        mid = str(mod["id"])
        bl_id = schema.module_bl_idname(mid)
        pspecs = schema.module_param_specs(mod)
        annotations: dict[str, Any] = {}
        for ps in pspecs:
            annotations[ps["prop_name"]] = _bpy_prop_for_param(ps)
        ns = {
            "__annotations__": annotations,
            "bl_idname": bl_id,
            "bl_label": mid,
            "fym_module_id": mid,
            "fym_module_kind": str(mod.get("kind", "Transform")),
            "fym_module_summary": str(mod.get("summary", "")),
            "fym_param_specs": pspecs,
            "fym_input_slots": list(mod.get("inputs", [])),
            "fym_provides": list(mod.get("provides", [])),
        }
        cls = type(bl_id, (FymModuleNodeBase,), ns)
        classes.append(cls)
    return classes


# ---------------------------------------------------------------------------------------------------------------------
# Node Tree <-> Graph IR <-> Recipe JSON


def _tree_load_dict(tree: FymesherNodeTree) -> dict[str, Any]:
    weld: dict[str, Any] = {"mode": tree.load_weld_mode}
    if tree.load_weld_mode in ("tol", "keep_faces"):
        weld["tol"] = float(tree.load_weld_tol)
    return {"provenance": tree.load_provenance, "weld": weld}


def _tree_budget_dict(tree: FymesherNodeTree) -> dict[str, Any] | None:
    if not tree.budget_json.strip():
        return None
    return json.loads(tree.budget_json)


def tree_to_graph(tree: bpy.types.NodeTree) -> dict[str, Any]:
    """Extract canonical Graph IR dict from a Blender `FymesherNodeTree`."""
    nodes_out: list[dict[str, Any]] = []
    name_to_id: dict[str, str] = {}

    for nd in tree.nodes:
        if nd.bl_idname == "FymNode_MeshInput":
            nid = "__input__"
            name_to_id[nd.name] = nid
            nodes_out.append({"id": nid, "kind": "INPUT", "node_name": nd.name, "step_order": int(nd.step_order)})
        elif nd.bl_idname == "FymNode_MeshOutput":
            nid = f"__out_{nd.name}__"
            name_to_id[nd.name] = nid
            sid = None if nd.step_id_is_null else (nd.step_id or None)
            nodes_out.append({
                "id": nid,
                "kind": "OUTPUT",
                "node_name": nd.name,
                "step_id": sid,
                "save_path": nd.save_path,
                "save_what": nd.save_what or None,
                "save_writer": nd.save_writer or None,
                "step_order": int(nd.step_order),
            })
        elif isinstance(nd, FymModuleNodeBase):
            nid = nd.step_id or nd.name
            name_to_id[nd.name] = nid
            nodes_out.append({
                "id": nid,
                "kind": "MODULE",
                "node_name": nd.name,
                "step_id": nid,
                "module": nd.fym_module_id,
                "params": nd.collect_params_dict(),
                "ref": nd.pin_ref or None,
                "when": nd.when_expr or None,
                "step_order": int(nd.step_order),
            })

    links_out: list[dict[str, str]] = []
    for lk in tree.links:
        fn = name_to_id.get(lk.from_node.name)
        tn = name_to_id.get(lk.to_node.name)
        if fn is None or tn is None:
            continue
        links_out.append({
            "from_node": fn,
            "from_socket": lk.from_socket.name,
            "to_node": tn,
            "to_socket": lk.to_socket.name,
        })

    return {
        "recipe": 1,
        "id": tree.recipe_id or tree.name,
        "doc": tree.recipe_doc,
        "budget": _tree_budget_dict(tree),
        "load": _tree_load_dict(tree),
        "nodes": nodes_out,
        "links": links_out,
    }


def export_tree_to_recipe(tree: bpy.types.NodeTree) -> dict[str, Any]:
    """Export a `FymesherNodeTree` to a canonical `"recipe": 1` JSON dict."""
    mod_map = schema.modules_by_id(_LOADED_MODULES_SPEC or schema.load_modules_spec())
    return schema.graph_to_recipe(tree_to_graph(tree), mod_map)


def import_recipe_to_tree(
    raw_recipe: dict[str, Any],
    *,
    tree_name: str | None = None,
    source_obj: bpy.types.Object | None = None,
    candidate_obj: bpy.types.Object | None = None,
) -> bpy.types.NodeTree:
    """Build a `FymesherNodeTree` from a recipe dict (e.g. from `fymesher recipes --json` or a `.json` file)."""
    global _SUPPRESS_PARAM_UPDATES
    mod_map = schema.modules_by_id(_LOADED_MODULES_SPEC or schema.load_modules_spec())
    graph = schema.recipe_to_graph(raw_recipe, mod_map)
    tname = tree_name or f"Fymesher_{graph['id']}"
    nt = bpy.data.node_groups.new(tname, TREE_IDNAME)

    prev = _SUPPRESS_PARAM_UPDATES
    _SUPPRESS_PARAM_UPDATES = True
    try:
        nt.recipe_id = graph["id"]
        nt.recipe_doc = graph["doc"]
        load = graph["load"]
        nt.load_provenance = load.get("provenance", "unknown")
        weld = load.get("weld", {"mode": "exact"})
        nt.load_weld_mode = weld.get("mode", "exact")
        nt.load_weld_tol = float(weld.get("tol", 0.0))
        budget = graph.get("budget")
        if budget is None:
            nt.budget_json = ""
            nt.budget_tris = 0
        else:
            nt.budget_json = json.dumps(budget, sort_keys=True)
            nt.budget_tris = int(budget["tris"]) if budget.get("tris") is not None else 0

        id_to_bnode: dict[str, bpy.types.Node] = {}
        x_cursor = -400
        out_y = 0
        for nd in graph["nodes"]:
            kind = nd["kind"]
            if kind == "INPUT":
                bn = nt.nodes.new("FymNode_MeshInput")
                bn.location = (x_cursor, 0)
                bn.step_order = int(nd["step_order"])
                if source_obj is not None:
                    bn.source_object = source_obj
                if candidate_obj is not None:
                    bn.candidate_object = candidate_obj
                x_cursor += 280
            elif kind == "MODULE":
                bl_id = schema.module_bl_idname(nd["module"])
                bn = nt.nodes.new(bl_id)
                bn.location = (x_cursor, 0)
                bn.step_id = str(nd["step_id"])
                bn.pin_ref = str(nd.get("ref") or "")
                bn.when_expr = str(nd.get("when") or "")
                bn.step_order = int(nd["step_order"])
                bn.apply_params_dict(nd.get("params"), budget=budget)
                x_cursor += 300
            elif kind == "OUTPUT":
                bn = nt.nodes.new("FymNode_MeshOutput")
                bn.location = (x_cursor, out_y)
                out_y -= 240
                sid = nd.get("step_id")
                bn.step_id_is_null = sid is None
                bn.step_id = "" if sid is None else str(sid)
                bn.save_path = str(nd.get("save_path") or "out.glb")
                bn.save_what = str(nd.get("save_what") or "")
                bn.save_writer = str(nd.get("save_writer") or "")
                bn.step_order = int(nd["step_order"])
            else:
                continue
            id_to_bnode[nd["id"]] = bn

        for lk in graph["links"]:
            fn = id_to_bnode.get(lk["from_node"])
            tn = id_to_bnode.get(lk["to_node"])
            if fn is None or tn is None:
                continue
            fs = fn.outputs.get(lk["from_socket"])
            ts = tn.inputs.get(lk["to_socket"])
            if fs is not None and ts is not None:
                nt.links.new(fs, ts)
    finally:
        _SUPPRESS_PARAM_UPDATES = prev

    return nt


# ---------------------------------------------------------------------------------------------------------------------
# Topological Executor with Per-Node Temp Cache & Per-Node Preview


def _temp_root() -> str | None:
    d = getattr(bpy.app, "tempdir", "")
    return d if d and os.path.isdir(d) else None


_CACHE_PREFIX = "fym_nodes_cache_"
_CACHE_MARKER = ".fymesher_owned"


def _owned_cache_dir(path: str) -> str | None:
    """Return the real path of `path` iff it is a marked cache dir we created directly under Blender's temp dir.

    Symlinks are refused (checked on the path with trailing separators stripped, before realpath).
    """
    if not path:
        return None
    root = _temp_root()
    if root is None:
        return None
    stripped = path.rstrip("/\\") or path
    if os.path.islink(stripped) or (os.path.lexists(stripped) and not os.path.isdir(stripped)):
        return None
    if os.path.islink(path):
        return None
    if not os.path.basename(stripped).startswith(_CACHE_PREFIX):
        return None
    real = os.path.realpath(stripped)
    if os.path.dirname(real) != os.path.realpath(root):
        return None
    if os.path.realpath(os.path.dirname(os.path.abspath(stripped))) != os.path.realpath(root):
        return None
    if not os.path.isdir(real) or os.path.islink(real):
        return None
    marker = os.path.join(real, _CACHE_MARKER)
    if os.path.islink(marker) or not os.path.isfile(marker):
        return None
    return real


def _ensure_tree_cache_dir(tree: FymesherNodeTree) -> Path:
    owned = _owned_cache_dir(tree.cache_dir) if tree.cache_dir else None
    if owned is not None:
        return Path(owned)
    d = tempfile.mkdtemp(prefix=_CACHE_PREFIX, dir=_temp_root())
    Path(d, _CACHE_MARKER).write_text("fymesher node cache\n", encoding="utf-8")
    tree.cache_dir = d
    return Path(d)


def _free_object_name(name: str) -> str:
    if bpy.data.objects.get(name) is None:
        return name
    i = 1
    while bpy.data.objects.get(f"{name}.{i:03d}") is not None:
        i += 1
    return f"{name}.{i:03d}"


def _hash_mesh_arrays(verts: np.ndarray, tris: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(verts, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(tris, dtype=np.int64).tobytes())
    return h.hexdigest()[:24]


def _upsert_output_object(
    name: str,
    source_obj: bpy.types.Object,
    verts,
    faces,
    *,
    cache_key: str,
    run_summary: dict[str, Any],
) -> bpy.types.Object:
    """Create or replace an output/preview object, NEVER overwriting `source_obj`."""
    safe_name = name if name and name != source_obj.name else f"{source_obj.name}_fym_out"
    old = bpy.data.objects.get(safe_name)
    if old is not None and old is not source_obj:
        if old.get("fym_node_cache_key") is None:
            safe_name = _free_object_name(safe_name)  # unmarked: not ours, never replace
        else:
            if old.get("fym_node_cache_key") == cache_key and len(old.data.vertices) == len(verts) and len(old.data.polygons) == len(faces):
                return old
            bpy.data.objects.remove(old, do_unlink=True)
    elif old is not None:
        safe_name = _free_object_name(safe_name)
    me = bpy.data.meshes.new(safe_name)
    me.from_pydata([tuple(map(float, x)) for x in verts], [], [list(map(int, f)) for f in faces])
    me.update()
    ob = bpy.data.objects.new(safe_name, me)
    bpy.context.collection.objects.link(ob)
    ob.matrix_world = source_obj.matrix_world.copy()
    ob["fym_node_cache_key"] = cache_key
    ob["fym_run_json"] = json.dumps(run_summary)
    return ob


def _upsert_attribute_preview_object(
    name: str,
    source_obj: bpy.types.Object,
    *,
    t2p: np.ndarray,
    areas: np.ndarray,
    edge_keys: list[tuple[int, int]],
    n_polys: int,
    verts: np.ndarray,
    tris: np.ndarray,
    scores_path: Path | None,
    features_path: Path | None,
    cache_key: str,
    run_summary: dict[str, Any],
) -> bpy.types.Object:
    """Create/update a preview copy of `source_obj` (preserving original polygons) with analysis attributes."""
    safe_name = name if name and name != source_obj.name else f"{source_obj.name}_fym_preview_attrs"
    old = bpy.data.objects.get(safe_name)
    if old is not None and old is not source_obj and old.get("fym_node_preview") is not None:
        bpy.data.objects.remove(old, do_unlink=True)
    elif old is not None:
        safe_name = _free_object_name(safe_name)  # unmarked or source: never replace
    me_copy = source_obj.data.copy()
    me_copy.name = safe_name
    ob = bpy.data.objects.new(safe_name, me_copy)
    bpy.context.collection.objects.link(ob)
    ob.matrix_world = source_obj.matrix_world.copy()
    ob["fym_node_preview"] = cache_key or "1"

    if scores_path is not None and scores_path.is_file():
        sdata = json.loads(scores_path.read_text(encoding="utf-8"))
        tri_scores = sdata.get("score", [])
        if len(tri_scores) == len(t2p):
            poly_vis = mesh_bridge.aggregate_tri_to_poly_float(tri_scores, t2p, n_polys, tri_weights=areas)
            attributes.write_mesh_attribute(ob.data, attributes.ATTR_VISIBILITY, "FACE", "FLOAT", poly_vis)
            tri_comps = mesh_bridge.compute_face_components(verts.tolist(), tris.tolist(), exact_weld=True)
            poly_comps = mesh_bridge.aggregate_tri_to_poly_int(tri_comps, t2p, n_polys, tri_weights=areas, default=0)
            attributes.write_mesh_attribute(ob.data, attributes.ATTR_COMPONENT, "FACE", "INT", poly_comps)

    if features_path is not None and features_path.is_file():
        fdata = json.loads(features_path.read_text(encoding="utf-8"))
        ord_v, ord_t, new_to_orig, _ = mesh_bridge.tobj_first_appearance_remap(verts.tolist(), tris.tolist())
        # Account for exact weld if tree load weld mode welded exact duplicates
        _, _, _, w_remap = mesh_bridge.exact_weld_tris(ord_v, ord_t)
        weld_to_ord: dict[int, int] = {}
        for oi, wi in enumerate(w_remap):
            weld_to_ord.setdefault(wi, oi)
        orig_fe = []
        for u, v in fdata.get("edges", []):
            ou = weld_to_ord.get(int(u), int(u))
            ov = weld_to_ord.get(int(v), int(v))
            if ou < len(new_to_orig) and ov < len(new_to_orig):
                orig_fe.append((new_to_orig[ou], new_to_orig[ov]))
        flags = mesh_bridge.map_feature_edges_to_mesh_edges(orig_fe, edge_keys)
        attributes.write_mesh_attribute(ob.data, attributes.ATTR_FEATURE, "EDGE", "BOOLEAN", flags)

    ob["fym_node_cache_key"] = cache_key
    ob["fym_run_json"] = json.dumps(run_summary)
    return ob


def execute_tree(
    tree: bpy.types.NodeTree,
    *,
    target_node_name: str | None = None,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    """Topologically sort and execute `tree` (or up to `target_node_name` for per-node preview) via `fymesher run`.

    Uses a per-node content-addressed cache in a temp directory (`tree.cache_dir`). Never overwrites the source object.
    """
    mod_map = schema.modules_by_id(_LOADED_MODULES_SPEC or schema.load_modules_spec())
    in_nodes = [n for n in tree.nodes if n.bl_idname == "FymNode_MeshInput"]
    if not in_nodes:
        raise RuntimeError("node tree has no 'Mesh Input' node")
    in_node = in_nodes[0]
    source_obj = in_node.source_object
    if source_obj is None or source_obj.type != "MESH":
        raise RuntimeError("'Mesh Input' node has no mesh object selected")

    verts, tris, t2p, edge_keys, n_polys = attributes.extract_triangulated_with_map(
        source_obj, evaluated=bool(in_node.use_evaluated)
    )
    if len(tris) == 0:
        raise RuntimeError(f"source mesh '{source_obj.name}' has no faces")
    areas = mesh_bridge.tri_areas(verts, tris)
    in_hash = _hash_mesh_arrays(verts, tris)
    in_node.cache_key = in_hash

    cand_obj = in_node.candidate_object
    cand_verts = cand_tris = None
    cand_hash = ""
    if cand_obj is not None and cand_obj.type == "MESH":
        cand_verts, cand_tris, _, _, _ = attributes.extract_triangulated_with_map(
            cand_obj, evaluated=bool(in_node.use_evaluated)
        )
        cand_hash = _hash_mesh_arrays(cand_verts, cand_tris)

    graph = tree_to_graph(tree)
    topo_order = schema.topo_sort_graph(graph["nodes"], graph["links"])
    cache_keys = schema.compute_node_cache_keys(graph, in_hash, cand_hash)

    node_by_ir_id = {n["id"]: tree.nodes[n["node_name"]] for n in graph["nodes"] if n.get("node_name") in tree.nodes}
    ir_by_node_name = {n["node_name"]: n["id"] for n in graph["nodes"] if "node_name" in n}

    if target_node_name is not None:
        if target_node_name not in ir_by_node_name:
            raise RuntimeError(f"node '{target_node_name}' not found in tree '{tree.name}'")
        targets = [ir_by_node_name[target_node_name]]
    else:
        out_targets = [nid for nid in topo_order if any(n["id"] == nid and n["kind"] == "OUTPUT" for n in graph["nodes"])]
        if out_targets:
            targets = out_targets
        else:
            mod_targets = [nid for nid in topo_order if any(n["id"] == nid and n["kind"] == "MODULE" for n in graph["nodes"])]
            targets = [mod_targets[-1]] if mod_targets else []

    if not targets:
        raise RuntimeError("nothing to execute (add at least one module or Mesh Output node)")

    cache_root = _ensure_tree_cache_dir(tree)
    results: list[dict[str, Any]] = []
    cache_hits = 0
    executed = 0

    for tid in targets:
        ckey = cache_keys[tid]
        slot_dir = cache_root / ckey
        out_dir = slot_dir / "out"
        meta_path = slot_dir / "meta.json"
        run_json_path = out_dir / "run.json"

        exec_rec, plan_meta = schema.build_execution_recipe(graph, tid, mod_map, save_analysis_sidecars=True)
        hit = False
        if meta_path.is_file() and run_json_path.is_file():
            cached_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            sp = cached_meta.get("surface_path")
            qd = cached_meta.get("quad_dir")
            surf_ok = (sp is None) or (out_dir / sp).is_file()
            quad_ok = (qd is None) or (out_dir / qd / "lod0_quads_v01.obj").is_file()
            if surf_ok and quad_ok:
                plan_meta = cached_meta
                hit = True

        if hit:
            cache_hits += 1
            run_summary = json.loads(run_json_path.read_text(encoding="utf-8"))
            status = "cached"
        else:
            executed += 1
            slot_dir.mkdir(parents=True, exist_ok=True)
            in_obj_p = slot_dir / "in.obj"
            mesh_bridge.write_obj(in_obj_p, verts.tolist(), tris.tolist())
            rec_p = slot_dir / "recipe.json"
            rec_p.write_text(json.dumps(exec_rec, indent=1), encoding="utf-8")
            cli_args = ["run", str(rec_p), str(in_obj_p), "-o", str(out_dir)]
            if cand_verts is not None and cand_tris is not None:
                cand_p = slot_dir / "cand.obj"
                mesh_bridge.write_obj(cand_p, cand_verts.tolist(), cand_tris.tolist())
                cli_args += ["--candidate", str(cand_p)]
            res = mesh_bridge.run_cli(cli_args, timeout_s=timeout_s)
            run_summary = json.loads(res.stdout)
            meta_path.write_text(json.dumps(plan_meta, indent=1), encoding="utf-8")
            status = "executed"

        # Update upstream nodes' cache status & reports
        step_reports = {s.get("id"): s for s in run_summary.get("steps", []) if isinstance(s, dict)}
        anc = schema.ancestors_of([tid], graph["links"])
        for nid in anc:
            bn = node_by_ir_id.get(nid)
            if bn is None:
                continue
            bn.cache_key = cache_keys.get(nid, "")
            if hasattr(bn, "cache_status"):
                bn.cache_status = status
            if isinstance(bn, FymModuleNodeBase) and bn.step_id in step_reports:
                bn.last_report_json = json.dumps(step_reports[bn.step_id])

        # Import resulting geometry OR preview attributes into a NEW Blender object (never overwrite source)
        target_bn = node_by_ir_id.get(tid)
        created_obj_name: str | None = None
        output_file: Path | None = None

        if plan_meta.get("quad_dir"):
            qp = out_dir / plan_meta["quad_dir"] / "lod0_quads_v01.obj"
            if qp.is_file():
                output_file = qp
        elif plan_meta.get("surface_path"):
            sp = out_dir / plan_meta["surface_path"]
            if sp.is_file():
                output_file = sp

        if output_file is not None:
            out_v, out_f = mesh_bridge.read_mesh(output_file)
            if target_bn is not None and target_bn.bl_idname == "FymNode_MeshOutput":
                default_name = f"{source_obj.name}_{tree.recipe_id or 'fym'}_{target_bn.step_id or 'out'}"
                want_name = target_bn.output_name.strip() or default_name
                ob = _upsert_output_object(want_name, source_obj, out_v, out_f, cache_key=ckey, run_summary=run_summary)
                target_bn.last_output_object = ob.name
                created_obj_name = ob.name
            else:
                sid = getattr(target_bn, "step_id", tid)
                want_name = f"{source_obj.name}_fym_node_{sid}"
                ob = _upsert_output_object(want_name, source_obj, out_v, out_f, cache_key=ckey, run_summary=run_summary)
                if target_bn is not None and hasattr(target_bn, "preview_object_name"):
                    target_bn.preview_object_name = ob.name
                created_obj_name = ob.name
        else:
            # Analysis / Metric node preview: preserve original polygons & attach analysis attributes
            scores_p = None
            features_p = None
            if plan_meta.get("scores_files"):
                last_sid = list(plan_meta["scores_files"].keys())[-1]
                scores_p = out_dir / plan_meta["scores_files"][last_sid]
            if plan_meta.get("features_files"):
                last_fid = list(plan_meta["features_files"].keys())[-1]
                features_p = out_dir / plan_meta["features_files"][last_fid]
            if scores_p is not None or features_p is not None:
                sid = getattr(target_bn, "step_id", tid)
                want_name = f"{source_obj.name}_fym_node_{sid}"
                ob = _upsert_attribute_preview_object(
                    want_name,
                    source_obj,
                    t2p=t2p,
                    areas=areas,
                    edge_keys=edge_keys,
                    n_polys=n_polys,
                    verts=verts,
                    tris=tris,
                    scores_path=scores_p,
                    features_path=features_p,
                    cache_key=ckey,
                    run_summary=run_summary,
                )
                if target_bn is not None and hasattr(target_bn, "preview_object_name"):
                    target_bn.preview_object_name = ob.name
                created_obj_name = ob.name

        results.append({
            "target_id": tid,
            "cache_key": ckey,
            "status": status,
            "output_object": created_obj_name,
            "output_file": str(output_file) if output_file else None,
            "cache_dir": str(slot_dir),
            "run_summary": run_summary,
        })

    summary = {
        "tree": tree.name,
        "topo_order": topo_order,
        "executed": executed,
        "cache_hits": cache_hits,
        "results": results,
    }
    tree.last_run_json = json.dumps({
        "tree": tree.name,
        "executed": executed,
        "cache_hits": cache_hits,
        "outputs": [r["output_object"] for r in results if r["output_object"]],
    })
    return summary


# ---------------------------------------------------------------------------------------------------------------------
# Operators & Node Editor UI


def _active_fym_tree(context, tree_name: str = "") -> bpy.types.NodeTree | None:
    if tree_name:
        nt = bpy.data.node_groups.get(tree_name)
        return nt if nt is not None and nt.bl_idname == TREE_IDNAME else None
    sd = getattr(context, "space_data", None)
    nt = getattr(sd, "node_tree", None) if sd is not None else None
    if nt is not None and nt.bl_idname == TREE_IDNAME:
        return nt
    for g in bpy.data.node_groups:
        if g.bl_idname == TREE_IDNAME:
            return g
    return None


class FYM_OT_nodes_execute(bpy.types.Operator):
    """Topologically sort and execute the Fymesher Node Tree via `fymesher run` (per-node temp cache)"""

    bl_idname = "fymesher.nodes_execute"
    bl_label = "Execute Fymesher Tree"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: bpy.props.StringProperty(name="Tree Name", default="")

    def execute(self, context):
        nt = _active_fym_tree(context, self.tree_name)
        if nt is None:
            self.report({"ERROR"}, "no Fymesher Nodes tree found")
            return {"CANCELLED"}
        try:
            s = execute_tree(nt)
        except Exception as e:  # noqa: BLE001
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        outs = [r["output_object"] for r in s["results"] if r["output_object"]]
        self.report({"INFO"}, f"executed={s['executed']} cached={s['cache_hits']} outputs={outs}")
        return {"FINISHED"}


class FYM_OT_nodes_preview_node(bpy.types.Operator):
    """Execute up to one specific node in the Fymesher Node Tree and preview its mesh or attributes"""

    bl_idname = "fymesher.nodes_preview_node"
    bl_label = "Preview Fymesher Node"
    bl_options = {"REGISTER", "UNDO"}

    tree_name: bpy.props.StringProperty(name="Tree Name", default="")
    node_name: bpy.props.StringProperty(name="Node Name", default="")

    def execute(self, context):
        nt = _active_fym_tree(context, self.tree_name)
        if nt is None:
            self.report({"ERROR"}, "no Fymesher Nodes tree found")
            return {"CANCELLED"}
        target = self.node_name
        if not target and getattr(nt.nodes, "active", None) is not None:
            target = nt.nodes.active.name
        if not target:
            self.report({"ERROR"}, "select a node to preview")
            return {"CANCELLED"}
        try:
            s = execute_tree(nt, target_node_name=target)
        except Exception as e:  # noqa: BLE001
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        self.report({"INFO"}, f"preview '{target}': {s['results'][0]['status']} -> {s['results'][0]['output_object']}")
        return {"FINISHED"}


class FYM_OT_nodes_import_recipe(bpy.types.Operator):
    """Build a Fymesher Node Tree from a builtin recipe (`builtin:<name>`) or a Recipe JSON file"""

    bl_idname = "fymesher.nodes_import_recipe"
    bl_label = "Import Recipe -> Node Tree"
    bl_options = {"REGISTER", "UNDO"}

    recipe: bpy.props.StringProperty(name="Recipe (builtin:NAME or JSON path)", default="builtin:decimate-vis")
    tree_name: bpy.props.StringProperty(name="Tree Name", default="")

    def execute(self, context):
        try:
            if self.recipe.startswith("builtin:"):
                want = self.recipe[len("builtin:") :]
                rec_spec = schema.load_recipes_spec()
                raw = next(
                    (r for r in rec_spec["recipes"] if r["id"] == want or r.get("alias") == self.recipe),
                    None,
                )
                if raw is None:
                    raise RuntimeError(f"builtin recipe '{self.recipe}' not found")
            else:
                raw = json.loads(Path(bpy.path.abspath(self.recipe)).read_text(encoding="utf-8"))
            src = context.active_object if (context.active_object and context.active_object.type == "MESH") else None
            nt = import_recipe_to_tree(raw, tree_name=self.tree_name or None, source_obj=src)
            sd = getattr(context, "space_data", None)
            if sd is not None and getattr(sd, "type", None) == "NODE_EDITOR" and getattr(sd, "tree_type", None) == TREE_IDNAME:
                sd.node_tree = nt
        except Exception as e:  # noqa: BLE001
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Imported recipe '{nt.recipe_id}' into node tree '{nt.name}'")
        return {"FINISHED"}


class FYM_OT_nodes_export_recipe(bpy.types.Operator):
    """Export the Fymesher Node Tree to a `"recipe": 1` JSON file"""

    bl_idname = "fymesher.nodes_export_recipe"
    bl_label = "Export Node Tree -> Recipe JSON"

    tree_name: bpy.props.StringProperty(name="Tree Name", default="")
    filepath: bpy.props.StringProperty(name="File", subtype="FILE_PATH", default="")

    def execute(self, context):
        nt = _active_fym_tree(context, self.tree_name)
        if nt is None:
            self.report({"ERROR"}, "no Fymesher Nodes tree found")
            return {"CANCELLED"}
        try:
            rec = export_tree_to_recipe(nt)
            txt = json.dumps(rec, indent=2) + "\n"
            nt["fymesher_exported_recipe"] = txt
            if self.filepath:
                Path(bpy.path.abspath(self.filepath)).write_text(txt, encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Exported recipe '{rec['id']}' ({len(rec['steps'])} steps)")
        return {"FINISHED"}


class FYM_OT_nodes_clear_cache(bpy.types.Operator):
    """Clear the temporary per-node cache directory of the active Fymesher Node Tree"""

    bl_idname = "fymesher.nodes_clear_cache"
    bl_label = "Clear Node Cache"

    tree_name: bpy.props.StringProperty(name="Tree Name", default="")

    def execute(self, context):
        nt = _active_fym_tree(context, self.tree_name)
        if nt is None:
            self.report({"ERROR"}, "no Fymesher Nodes tree found")
            return {"CANCELLED"}
        owned = _owned_cache_dir(nt.cache_dir) if nt.cache_dir else None
        if owned is not None:
            shutil.rmtree(owned, ignore_errors=True)
        nt.cache_dir = ""
        for nd in nt.nodes:
            if hasattr(nd, "cache_status"):
                nd.cache_status = ""
            if hasattr(nd, "cache_key"):
                nd.cache_key = ""
        self.report({"INFO"}, f"Cleared cache for '{nt.name}'")
        return {"FINISHED"}


# ---------------------------------------------------------------------------------------------------------------------
# Node Editor Add/Swap Menus (Blender 5.3 `NODE_MT_add` / `NODE_MT_swap` pattern)


def _node_op(layout, bl_idname: str, label: str | None = None):
    props = layout.operator("node.add_node", text=label or bl_idname)
    props.type = bl_idname
    props.use_transform = True
    return props


class FYM_MT_add_io(bpy.types.Menu):
    bl_idname = "FYM_MT_add_io"
    bl_label = "I/O"

    def draw(self, context):
        _node_op(self.layout, "FymNode_MeshInput", "Mesh Input")
        _node_op(self.layout, "FymNode_MeshOutput", "Mesh Output")


def _make_kind_menu(menu_id: str, label: str, kind_name: str):
    def draw(self, context):
        for cls in sorted(_DYNAMIC_NODE_CLASSES, key=lambda c: c.fym_module_id):
            if cls.fym_module_kind == kind_name:
                _node_op(self.layout, cls.bl_idname, cls.fym_module_id)

    return type(menu_id, (bpy.types.Menu,), {"bl_idname": menu_id, "bl_label": label, "draw": draw})


FYM_MT_add_analysis = _make_kind_menu("FYM_MT_add_analysis", "Analysis", "Analysis")
FYM_MT_add_transform = _make_kind_menu("FYM_MT_add_transform", "Transform", "Transform")
FYM_MT_add_metric = _make_kind_menu("FYM_MT_add_metric", "Metric", "Metric")


def _draw_add_menu(self, context):
    sd = getattr(context, "space_data", None)
    if sd is None or getattr(sd, "tree_type", None) != TREE_IDNAME:
        return
    self.layout.menu("FYM_MT_add_io")
    self.layout.menu("FYM_MT_add_analysis")
    self.layout.menu("FYM_MT_add_transform")
    self.layout.menu("FYM_MT_add_metric")


class FYM_PT_nodes_sidebar(bpy.types.Panel):
    """Node Editor sidebar panel for executing and importing/exporting Fymesher Node Trees"""

    bl_label = "Fymesher Pipeline"
    bl_idname = "FYM_PT_nodes_sidebar"
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = "fymesher"

    @classmethod
    def poll(cls, context):
        sd = getattr(context, "space_data", None)
        return sd is not None and getattr(sd, "tree_type", None) == TREE_IDNAME

    def draw(self, context):
        layout = self.layout
        nt = getattr(context.space_data, "node_tree", None)
        if nt is None:
            layout.label(text="Create or import a Fymesher Nodes tree")
            op = layout.operator("fymesher.nodes_import_recipe", text="Import builtin:decimate-vis")
            op.recipe = "builtin:decimate-vis"
            op2 = layout.operator("fymesher.nodes_import_recipe", text="Import builtin:remesh-budget")
            op2.recipe = "builtin:remesh-budget"
            return
        layout.prop(nt, "recipe_id")
        layout.prop(nt, "budget_tris")
        layout.prop(nt, "load_weld_mode")
        layout.operator("fymesher.nodes_execute", icon="PLAY")
        layout.operator("fymesher.nodes_preview_node", icon="HIDE_OFF")
        layout.operator("fymesher.nodes_clear_cache", icon="TRASH")
        box = layout.box()
        box.label(text="Recipes")
        op = box.operator("fymesher.nodes_import_recipe", text="Import Recipe...")
        op.recipe = "builtin:decimate-vis"
        box.operator("fymesher.nodes_export_recipe", text="Export Recipe JSON")
        if nt.last_run_json:
            layout.label(text=nt.last_run_json[:70])


# ---------------------------------------------------------------------------------------------------------------------
# Registration


_STATIC_CLASSES = (
    FymesherNodeTree,
    *_SOCKET_CLASSES,
    FymNode_MeshInput,
    FymNode_MeshOutput,
    FYM_OT_nodes_execute,
    FYM_OT_nodes_preview_node,
    FYM_OT_nodes_import_recipe,
    FYM_OT_nodes_export_recipe,
    FYM_OT_nodes_clear_cache,
    FYM_MT_add_io,
    FYM_MT_add_analysis,
    FYM_MT_add_transform,
    FYM_MT_add_metric,
    FYM_PT_nodes_sidebar,
)


def register():
    global _DYNAMIC_NODE_CLASSES, _MODULE_CLASS_BY_ID, _LOADED_MODULES_SPEC
    for c in _STATIC_CLASSES:
        bpy.utils.register_class(c)
    _LOADED_MODULES_SPEC = schema.load_modules_spec()
    _DYNAMIC_NODE_CLASSES = generate_module_node_classes(_LOADED_MODULES_SPEC)
    _MODULE_CLASS_BY_ID = {c.fym_module_id: c for c in _DYNAMIC_NODE_CLASSES}
    for c in _DYNAMIC_NODE_CLASSES:
        bpy.utils.register_class(c)
    if hasattr(bpy.types, "NODE_MT_add"):
        bpy.types.NODE_MT_add.append(_draw_add_menu)
    if hasattr(bpy.types, "NODE_MT_swap"):
        bpy.types.NODE_MT_swap.append(_draw_add_menu)


def unregister():
    global _DYNAMIC_NODE_CLASSES, _MODULE_CLASS_BY_ID
    if hasattr(bpy.types, "NODE_MT_swap"):
        try:
            bpy.types.NODE_MT_swap.remove(_draw_add_menu)
        except ValueError:
            pass
    if hasattr(bpy.types, "NODE_MT_add"):
        try:
            bpy.types.NODE_MT_add.remove(_draw_add_menu)
        except ValueError:
            pass
    for c in reversed(_DYNAMIC_NODE_CLASSES):
        bpy.utils.unregister_class(c)
    _DYNAMIC_NODE_CLASSES = []
    _MODULE_CLASS_BY_ID = {}
    for c in reversed(_STATIC_CLASSES):
        bpy.utils.unregister_class(c)
