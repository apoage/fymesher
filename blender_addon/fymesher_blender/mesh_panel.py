"""FYM-B4: the 'Mesh' panel (View3D > Sidebar > fymesher, top), the add-on preferences and the Live re-run. Only
imported inside Blender; command lines live in `meshing.py`, the async job + debounce in `live.py` (both pure, tested
without Blender).

Every box runs ONE command as an asynchronous job (subprocess in its own process group, polled by a `bpy.app.timers`
timer: the UI never blocks). The input is written when the job starts (FYM-B6: binary PLY of the object-space triangles
for the geometry boxes, a native GLB with UVs / materials / colours for the attribute boxes, the glTF exporter only for
a skinned object; native buffers both ways, see fast_mesh.py / fast_io.py; the old OBJ / glTF path behind the
`legacy_bridge` preference). A finished job imports its
result as a NEW object next to the source, named `<source>_<tag>_<faces>f` (LODs: `<source>_LOD<n>` in the collection
`<source>_LODs`), tagged with `fymesher_source`, `fymesher_box` and the result line; the source is never changed.

Live (per box): changing a value of that box re-runs it 0.6 s after the last change and REPLACES the box's previous Live
result (deleted; the new object takes its transform), a change while a run is going kills that run first. Above
`live_max_faces` input faces Live turns itself off with a message. Cancel kills the process group and removes the
job's temp directory.

Preferences (`Edit > Preferences > Add-ons > fymesher`): the paths are written to the environment variables the rest of
the add-on already reads (FYMESHER_BIN, FYMESHER_REPO, FYMESHER_PYTHON, FYMESHER_QUADRIFLOW) when set; empty = the
environment / PATH as before.
"""

from __future__ import annotations

import json
import os
import shlex
import tempfile
import time
from pathlib import Path

import bpy

from . import cli_ops, commands, fast_io, fast_mesh, guides_io, live, mesh_bridge, meshing, operators, safety

ADDON_ID = __package__ or "fymesher_blender"
PREF_ENV = (("cli_path", "FYMESHER_BIN"), ("repo_path", "FYMESHER_REPO"), ("python_path", "FYMESHER_PYTHON"),
            ("quadriflow_path", "FYMESHER_QUADRIFLOW"))
_ENV_SET: dict[str, str] = {}  # env vars this module set (so clearing a preference unsets them again)
CHECK: dict = {"lines": [], "caps": None}
LIVE_PROPS = {box: f"live_{box}" for box in meshing.BOXES}


# ---------------------------------------------------------------------------------------------------------------------
# preferences


def prefs():
    a = bpy.context.preferences.addons.get(ADDON_ID)
    return a.preferences if a is not None else None


def _pref(name, default):
    p = prefs()
    return getattr(p, name, default) if p is not None else default


def apply_env(_self=None, _context=None) -> None:
    """Preference paths -> environment (only non-empty ones; a cleared preference restores what was there)."""
    p = prefs()
    for attr, env in PREF_ENV:
        val = getattr(p, attr, "") if p is not None else ""
        val = bpy.path.abspath(val).strip() if val else ""
        if val:
            if env not in _ENV_SET:
                _ENV_SET[env] = os.environ.get(env, "\0")
            os.environ[env] = val
        elif env in _ENV_SET:
            old = _ENV_SET.pop(env)
            if old == "\0":
                os.environ.pop(env, None)
            else:
                os.environ[env] = old
    meshing.clear_caches()


class FymAddonPreferences(bpy.types.AddonPreferences):
    bl_idname = ADDON_ID

    cli_path: bpy.props.StringProperty(name="fymesher executable", subtype="FILE_PATH", update=apply_env,
                                       description="the fymesher CLI; empty = $FYMESHER_BIN, then fymesher on PATH")
    repo_path: bpy.props.StringProperty(name="fymesher checkout", subtype="DIR_PATH", update=apply_env,
                                        description="a source checkout (recipes, scripts/lod, scripts/router, the "
                                                    "function search); empty = $FYMESHER_REPO")
    python_path: bpy.props.StringProperty(name="Python for scripts", subtype="FILE_PATH", update=apply_env,
                                          description="python with numpy + scipy for the LOD chain, the router and "
                                                      "the function search; empty = $FYMESHER_PYTHON, "
                                                      "<checkout>/.venv/bin/python, python3")
    quadriflow_path: bpy.props.StringProperty(name="QuadriFlow executable", subtype="FILE_PATH", update=apply_env,
                                              description="upstream QuadriFlow (scripts/quadriflow/build_upstream.sh); "
                                                          "empty = $FYMESHER_QUADRIFLOW, quadriflow on PATH")
    timeout_s: bpy.props.IntProperty(name="Timeout (s)", default=900, min=10, max=86400)
    mem_cap_gb: bpy.props.FloatProperty(name="Memory cap (GB, 0 = none)", default=16.0, min=0.0, max=1024.0,
                                        description="address-space limit of every job (RLIMIT_AS)")
    live_max_faces: bpy.props.IntProperty(name="Live: max input faces", default=meshing.DEFAULT_LIVE_MAX_FACES,
                                          min=100, description="above this many faces Live turns itself off")
    legacy_bridge: bpy.props.BoolProperty(
        name="Old mesh bridge (slow)", default=False,
        description="FYM-B6 fallback: OBJ text + from_pydata and Blender's glTF exporter / importer, as before the "
                    "native-buffer bridge (about 2 s per million faces each way instead of 0.05 to 0.5 s)")
    bridge_evaluated: bpy.props.BoolProperty(
        name="Send the evaluated mesh", default=True,
        description="objects with viewport modifiers send the mesh as the viewport shows it (modifiers applied); off "
                    "= the base mesh, as before B6. Guides and Protect always use the base mesh")

    def draw(self, context):
        col = self.layout.column()
        for attr in ("cli_path", "repo_path", "python_path", "quadriflow_path"):
            col.prop(self, attr)
        row = col.row()
        row.prop(self, "timeout_s")
        row.prop(self, "mem_cap_gb")
        col.prop(self, "live_max_faces")
        row = col.row()
        row.prop(self, "bridge_evaluated")
        row.prop(self, "legacy_bridge")
        col.operator("fymesher.check_setup", icon="CHECKMARK")
        for line in CHECK["lines"]:
            col.label(text=line)


def check_lines() -> list[str]:
    """Run the CLI's --version + modules --json and the availability checks; one line each."""
    apply_env()
    cli = mesh_bridge.find_cli()
    caps = meshing.cli_capabilities(cli, refresh=True)
    CHECK["caps"] = caps
    lines = [f"CLI: {cli or 'not found'}"]
    if caps["ok"]:
        lines.append(f"version: {caps['version']}, {len(caps['modules'])} modules")
    else:
        lines.append("CLI: " + caps["error"][:120])
    root = commands.repo_root()
    lines.append(f"checkout: {root or 'not found (LOD chain, router, recipes, function search need one)'}")
    ok, why = meshing.quadriflow_status(caps)
    lines.append("QuadriFlow: " + ("available" if ok else why))
    ok, why = commands.function_search_status(refresh=True)
    lines.append("function search: " + ("available" if ok else why[:120]))
    for rel, label in ((meshing.MAKE_LODS, "LOD chain"), (meshing.ROUTE_PY, "router")):
        ok, why = meshing.script_status(rel)
        lines.append(f"{label}: " + ("available" if ok else why))
    CHECK["lines"] = lines
    return lines


class FYM_OT_check_setup(bpy.types.Operator):
    """Run `fymesher --version` and `fymesher modules --json` and show what is available (QuadriFlow arm, function
    search dependencies, LOD chain, router)"""

    bl_idname = "fymesher.check_setup"
    bl_label = "Check"

    def execute(self, context):
        lines = check_lines()
        self.report({"INFO"}, "; ".join(lines))
        return {"FINISHED"}


# ---------------------------------------------------------------------------------------------------------------------
# per-object settings


def _changed(box):
    def update(self, context):
        if getattr(self, LIVE_PROPS[box], False):
            schedule(self.id_data, box)
    return update


def _changed_boxes(*boxes):
    def update(self, context):
        for box in boxes:
            if getattr(self, LIVE_PROPS[box], False):
                schedule(self.id_data, box)
    return update


def _live_toggled(box):
    def update(self, context):
        if getattr(self, LIVE_PROPS[box], False):
            schedule(self.id_data, box)
        else:
            SCHED.cancel(key_of(self.id_data, box))
    return update


def _enum(items):
    return [(k, k.replace("-", " ").replace("_", " ").capitalize(), "") for k in items]


SOLVER_ITEMS = [("greedy", "Greedy", "route A, greedy integer solver (the default)"),
                ("flow", "Flow", "route A, balanced max-flow integer solver (integer_solver=flow)"),
                ("quadriflow", "QuadriFlow", "upstream QuadriFlow (needs a CLI built --features quadriflow + the "
                                             "QuadriFlow executable)")]
BAKE_BACKEND_ITEMS = [
    ("auto", "Auto (GPU -> CPU)", "use wgpu GPU compute when available, else CPU"),
    ("cpu", "CPU", "authoritative multi-threaded CPU baker"),
    ("gpu", "GPU (wgpu)", "vendor-neutral WebGPU compute shader ray stage (1-line CPU fallback if absent)"),
]
BAKE_NORMAL_Y_ITEMS = [
    ("opengl", "OpenGL (+Y)", "glTF / Blender / Godot tangent normal convention (+Y up)"),
    ("directx", "DirectX (-Y)", "DirectX / Unreal tangent normal convention (-Y down)"),
]


def _bool(name, box, default=False, description=""):
    return bpy.props.BoolProperty(name=name, default=default, description=description, update=_changed(box))


def _uv_protect_bool(name, changed, default, description):
    """FYM-FIX322 T1: 'Keep UVs' and 'Protect weights' are never both ticked."""
    def update(self, context):
        keep, protect = safety.uv_protect_ticks(changed, self.dec_keep_uvs, self.dec_protect)
        if keep != self.dec_keep_uvs:
            self.dec_keep_uvs = keep
        if protect != self.dec_protect:
            self.dec_protect = protect
        _changed("decimate")(self, context)
    return bpy.props.BoolProperty(name=name, default=default, description=description, update=update)


# listed after sets 0 / 1: a saved .blend stores an enum by position, so their positions must not move
UV_AUTO_ITEM = ("AUTO", "Free set", "a set the mesh does not use yet (0 without UVs, else 1): textures stay valid")
BAKE_UV_ITEMS = [("AUTO", "From the UV step", "the set the UV unwrap wrote, else set 0")] + [
    (str(i), f"Set {i}", f"bake into the low mesh's UV set {i}") for i in range(4)]


_MESH_PROPS = dict(
    # LOD chain
    lod_levels=bpy.props.StringProperty(name="Levels (%)", default="50,25,10,4", update=_changed("lod"),
                                         description="LOD budgets in % of the input faces, decreasing"),
    lod_route=bpy.props.EnumProperty(name="Route", items=_enum(meshing.LOD_ROUTES), default="auto",
                                      update=_changed("lod")),
    # quad
    quad_faces=bpy.props.IntProperty(name="Target faces (quads)", default=1000, min=8, max=2_000_000,
                                      update=_changed("quad")),
    quad_solver=bpy.props.EnumProperty(name="Solver", items=SOLVER_ITEMS, default="greedy", update=_changed("quad")),
    quad_mode=bpy.props.EnumProperty(name="Mode", items=_enum(meshing.QUAD_MODES), default="quad-dominant",
                                      update=_changed("quad")),
    quad_guides=_bool("Use guides", "quad", True, "pass the object's guides (strokes, loops, poles, density, "
                                                   "symmetry; route A only)"),
    # voxel
    voxel_faces=bpy.props.IntProperty(name="Target faces", default=2000, min=4, max=2_000_000,
                                       update=_changed("voxel")),
    # decimate
    dec_use_ratio=_bool("Use ratio", "decimate", True),
    dec_ratio=bpy.props.FloatProperty(name="Ratio (of the triangles)", default=0.25, min=0.001, max=1.0, update=_changed("decimate")),
    dec_target=bpy.props.IntProperty(name="Target triangles", default=1000, min=4, max=10_000_000,
                                      update=_changed("decimate")),
    dec_keep_uvs=_uv_protect_bool("Keep UVs", "keep", True, "UVs, materials, colours and the skin carried "
                                                           "(fymesher run --attributes)"),
    dec_protect=_uv_protect_bool("Protect weights (fym_protect)", "protect", False,
                                 "use the fym_protect attribute as --weights (geometry only)"),
    dec_allow_volume_loss=_bool("Allow volume loss", "decimate", False,
                                "The command stops with exit 4 when a closed shape would lose more than a fifth of its "
                                "volume; this lets it continue to the budget (greyed with Keep UVs, which has no such stop)"),
    # clean
    clean_fill=bpy.props.EnumProperty(name="Hole fill", items=[(k, k.capitalize(), meshing.FILL_TIPS[k])
                                                               for k in commands.FILL_MODES], default="fair",
                                       update=_changed("clean")),
    clean_keep_closed=_bool("Keep closed", "clean", True),
    clean_close=_bool("End closed", "clean", False, meshing.CLOSE_TIP),
    # FYM-K1: one control for clean and the router
    inner_parts=bpy.props.EnumProperty(name="Inner parts", items=meshing.INNER_PARTS_ITEMS, default="TARGET",
                                       description=meshing.INNER_PARTS_TIP, update=_changed_boxes("clean", "router")),
    # FYM-KL2: one control for the LOD and router boxes
    source=bpy.props.EnumProperty(name="Source", items=meshing.SOURCE_ITEMS, default="AUTO",
                                  description=meshing.SOURCE_TIP, update=_changed_boxes("lod", "router")),
    # uv
    uv_set=bpy.props.EnumProperty(name="UV set", items=[*cli_ops.UV_SET_ITEMS, UV_AUTO_ITEM], default="AUTO",
                                  update=_changed("uv")),
    uv_texture_size=bpy.props.IntProperty(name="Texture size (px)", default=1024, min=16, max=16384,
                                           update=_changed("uv")),
    uv_margin=bpy.props.IntProperty(name="Margin (px)", default=4, min=0, max=256, update=_changed("uv")),
    # consolidate
    cons_variant=bpy.props.EnumProperty(name="Variant", items=cli_ops.VARIANT_ITEMS, default="SURFACE",
                                         update=_changed("consolidate")),
    cons_budget=bpy.props.IntProperty(name="Budget", default=5000, min=16, update=_changed("consolidate")),
    # function search
    fs_levels=bpy.props.StringProperty(name="Levels", default="min,300,3000", update=_changed("fsearch")),
    fs_split=_bool("Split parts (fused scene)", "fsearch", False),
    # router
    router_purpose=bpy.props.EnumProperty(name="Purpose", items=_enum(meshing.ROUTER_PURPOSES),
                                           default="static_prop", update=_changed("router")),
    router_budget=bpy.props.IntProperty(name="Budget (triangles)", default=2000, min=4, update=_changed("router")),
    router_quads=_bool("Want quads", "router", False),
    router_generated=bpy.props.EnumProperty(name="Generated mesh", items=meshing.GENERATED_ITEMS, default="OFF",
                                            description=meshing.GENERATED_TIP, update=_changed("router")),
    # FYM-B5: big meshes
    import_reduced=bpy.props.BoolProperty(
        name="Import result reduced", default=False,
        description="import a preview decimated to 'Preview faces' (geometry only); the full result is kept on disk "
                    "in 'Output folder' and its path is shown"),
    preview_faces=bpy.props.IntProperty(name="Preview faces", default=meshing.DEFAULT_PREVIEW_FACES, min=100,
                                         max=5_000_000),
    out_dir=bpy.props.StringProperty(name="Output folder", subtype="DIR_PATH", default="",
                                     description="where full results are kept with 'Import result reduced'; empty "
                                                 "= <file folder>/<name>_fymesher (mesh from FILE) or "
                                                 "//fymesher_out next to the .blend (else Blender's temp folder)"),
    diag_self_intersections=bpy.props.BoolProperty(name="Self-intersections", default=False,
                                                    description="count intersecting face pairs (slower)"),
    diag_visibility=bpy.props.BoolProperty(name="Visibility", default=False,
                                           description="hidden components / hidden non-manifold edges (slower)"),
    # FYM-BK3 Stage S7: Bake (internal) + Bake (Blender, reference)
    show_bake=bpy.props.BoolProperty(name="Show", default=True),
    bake_high=bpy.props.PointerProperty(
        name="High mesh", type=bpy.types.Object,
        description="high-detail mesh object or Mesh from FILE anchor (empty = active object's fymesher_source)"),
    bake_high_file=bpy.props.StringProperty(
        name="High file", subtype="FILE_PATH", default="",
        description="optional external high-detail mesh file (.glb/.gltf/.obj/.ply) on disk"),
    bake_uv_set=bpy.props.EnumProperty(name="Low UV set", items=BAKE_UV_ITEMS, default="AUTO"),
    bake_dir=bpy.props.StringProperty(
        name="Bake folder", subtype="DIR_PATH", default="",
        description="where the maps are written; empty = 'Output folder', else //fymesher_out next to a saved .blend"),
    bake_size=bpy.props.IntProperty(name="Map size (px)", default=1024, min=16, max=16384),
    bake_maps=bpy.props.StringProperty(
        name="Maps", default="basecolor,normal,ao,metalrough,emission",
        description="comma-separated maps: basecolor,normal,ao,metalrough,emission (+ height,bent_normal,thickness,curvature,position,id for internal)"),
    bake_margin=bpy.props.IntProperty(
        name="Margin (px)", default=-1, min=-1, max=256,
        description="gutter width in px; -1 (default) leaves --margin-px off so the engine default applies "
                    "(fymesher bake: 16 at >= 1024 px else 8; Blender reference: 8)"),
    bake_cage=bpy.props.StringProperty(
        name="Cage", default="auto",
        description="auto (2% of high diagonal, default), survey (per-vertex BVH signed-distance survey), or a distance >= 0"),
    bake_rays=bpy.props.IntProperty(name="Rays / samples", default=64, min=1, max=1024),
    bake_normal_y=bpy.props.EnumProperty(name="Normal Y", items=BAKE_NORMAL_Y_ITEMS, default="opengl"),
    bake_backend=bpy.props.EnumProperty(name="Backend", items=BAKE_BACKEND_ITEMS, default="auto"),
    bake_orm=bpy.props.BoolProperty(name="Pack ORM (R=AO,G=Rough,B=Metal)", default=False),
    bake_match_by_name=bpy.props.BoolProperty(name="Match by name (_low/_high)", default=False),
    bake_udim=bpy.props.BoolProperty(name="UDIM tiles (1001+)", default=False),
    # shared
    allow_open=bpy.props.BoolProperty(name="Allow open", default=False,
                                       description="accept an open result of a closed input (--allow-open)"),
)
_PREPASS_ITEMS = [("off", "Off", "no pre-pass (default)"),
                  ("on", "On", "grid-clustering pre-pass (Lindstrom 2000) to about 1.5 M faces first"),
                  ("auto", "Auto", meshing.PREPASS_AUTO_NOTE)]
for _b in meshing.PREPASS_BOXES:
    _MESH_PROPS[f"{_b}_prepass"] = bpy.props.EnumProperty(
        name="Pre-pass", items=[(k, n, (d + ". " + meshing.PREPASS_WARN[_b]) if k != "off" else d)
                                for k, n, d in _PREPASS_ITEMS], default="off", update=_changed(_b))
for _b in meshing.BOXES:
    _MESH_PROPS[f"live_{_b}"] = bpy.props.BoolProperty(
        name="Live", default=False, update=_live_toggled(_b),
        description="re-run this box 0.6 s after a value changes, replacing its previous Live result")
    _MESH_PROPS[f"show_{_b}"] = bpy.props.BoolProperty(name="Show", default=_b in ("lod", "quad"))
FymMeshSettings = type("FymMeshSettings", (bpy.types.PropertyGroup,), {"__annotations__": _MESH_PROPS,
                                                                       "__doc__": "FYM-B4 Mesh panel settings"})


def on_wire(self, context):
    for o in bpy.data.objects:
        if "fymesher_source" in o:
            o.show_wire = self.fymesher_wire
            o.show_all_edges = self.fymesher_wire


# ---------------------------------------------------------------------------------------------------------------------
# jobs


def key_of(obj, box) -> str:
    return f"{obj.name}|{box}"


def _split_key(key):
    name, box = key.rsplit("|", 1)
    return bpy.data.objects.get(name), box


def _temp_root():
    d = getattr(bpy.app, "tempdir", "")
    return d if d and os.path.isdir(d) else None


def _need(value, what):
    if not value:
        raise RuntimeError(what)
    return value


def _cli():
    return _need(mesh_bridge.find_cli(), "the fymesher CLI was not found: set it in the add-on preferences "
                                         "(or FYMESHER_BIN), then press Check")


def _root():
    return _need(commands.repo_root(), "needs a fymesher checkout: set it in the add-on preferences (or "
                                       "FYMESHER_REPO)")


def legacy_bridge() -> bool:
    """FYM-B6: the old bridge (OBJ text / from_pydata / glTF exporter + importer): the preference, or
    FYMESHER_LEGACY_BRIDGE=1."""
    return bool(_pref("legacy_bridge", False)) or os.environ.get("FYMESHER_LEGACY_BRIDGE") == "1"


def _evaluated(evaluated=None) -> bool:
    return bool(_pref("bridge_evaluated", True)) if evaluated is None else bool(evaluated)


def _geo_out() -> str:
    """FYM-B6: triangle results of the geometry boxes (decimate, voxel) come back as the CLI's binary GLB (raw: the
    same positions and triangles as its OBJ, bit for bit, read without parsing text); OBJ with the old bridge. Quads
    stay OBJ (glTF has only triangles)."""
    return "out.obj" if legacy_bridge() else "out.glb"


def _tri_input(obj, evaluated=None):
    """(positions float32, triangles int32) of the mesh sent to the CLI (= loop_triangles, native buffers)."""
    with fast_mesh.source_mesh(obj, _evaluated(evaluated)) as me:
        pos, tris = fast_mesh.tri_arrays(me)
    if len(tris) == 0:
        raise RuntimeError(f"{obj.name} has no faces")
    return pos, tris


def _write_obj(obj, path, evaluated=None):
    """Object-space triangles as OBJ text (the scripts that read only OBJ; the old bridge's geometry input)."""
    t0 = time.perf_counter()
    if legacy_bridge():
        v, f = operators._mesh_arrays(obj)
        if len(f) == 0:
            raise RuntimeError(f"{obj.name} has no faces")
        mesh_bridge.write_obj(path, v.tolist(), f.tolist())
        EXPORT_TIMES.append({"kind": "obj", "faces": int(len(f)), "seconds": time.perf_counter() - t0})
        return
    import numpy as np

    pos, tris = _tri_input(obj, evaluated)
    fast_io.write_obj_fast(path, pos, tris.reshape(-1), np.full(len(tris), 3, dtype=np.int32))
    EXPORT_TIMES.append({"kind": "obj", "faces": int(len(tris)), "seconds": time.perf_counter() - t0})


def _write_ply(obj, path, evaluated=None):
    """FYM-B6: object-space triangles as binary PLY (vertex + face; the CLI reads it, same triangles as the OBJ)."""
    t0 = time.perf_counter()
    pos, tris = _tri_input(obj, evaluated)
    fast_io.write_ply(path, fast_io.tri_mesh_data(pos, tris), container=False)
    EXPORT_TIMES.append({"kind": "ply", "faces": int(len(tris)), "seconds": time.perf_counter() - t0})


EXPORT_TIMES: list = []  # FYM-B5: every export of an object to the CLI's input (kind, faces, seconds), newest last


def _ctx():
    """A context override with a window when the caller (a timer) has none."""
    wm = bpy.context.window_manager
    if bpy.context.window is None and wm is not None and wm.windows:
        return bpy.context.temp_override(window=wm.windows[0])
    return _Null()


class _Null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _export_glb(obj, path, evaluated=None, uv_first=0):
    """The attribute boxes' GLB: native buffers (fast_mesh.glb_mesh + fast_io.write_glb); the glTF exporter for an
    object with a deforming armature (the skin) or with the old bridge."""
    t0 = time.perf_counter()
    if legacy_bridge() or cli_ops.deforming_armatures(obj):
        if uv_first:  # FYM-FIX322 T4: the exporter keeps Blender's UV order
            raise RuntimeError(f"{obj.name}: only UV set 0 can be baked for a skinned mesh or with the old bridge")
        with _ctx():
            cli_ops.export_glb(bpy.context, obj, path)
        EXPORT_TIMES.append({"kind": "glb", "faces": len(obj.data.polygons), "seconds": time.perf_counter() - t0,
                             "via": "exporter"})
        return
    with fast_mesh.source_mesh(obj, _evaluated(evaluated)) as me:
        if len(me.polygons) == 0:
            raise RuntimeError(f"{obj.name} has no faces")
        g = fast_mesh.glb_mesh(obj, me)
    if uv_first:
        if uv_first >= len(g.uvs):
            raise RuntimeError(f"{obj.name} as sent (with modifiers) has no UV set {uv_first}")
        g.uvs = safety.put_first(g.uvs, uv_first)
    fast_io.write_glb(path, g)
    EXPORT_TIMES.append({"kind": "glb", "faces": len(g.tris), "seconds": time.perf_counter() - t0, "via": "native"})


def source_file(obj) -> str | None:
    """The mesh file of a 'Mesh from FILE' anchor (an Empty made by fymesher.use_file), else None."""
    if obj is None:
        return None
    f = obj.get("fymesher_file")
    return bpy.path.abspath(str(f)) if f else None


def is_source(obj) -> bool:
    return obj is not None and (obj.type == "MESH" or source_file(obj) is not None)


def _tris(obj) -> int:
    """Triangles of a mesh object (numpy; a Python loop over 17 M polygons takes seconds)."""
    import numpy as np

    n = len(obj.data.polygons)
    if n == 0:
        return 0
    tot = np.empty(n, dtype=np.int64)
    obj.data.polygons.foreach_get("loop_total", tot)
    return int((tot - 2).sum())


def _in_obj(obj, d, evaluated=None):
    """(mesh path, space) of the geometry boxes: the file itself (mesh from FILE) or the object-space triangles as
    binary PLY (FYM-B6; OBJ text with the old bridge)."""
    f = source_file(obj)
    if f:
        return f, meshing.file_space(f)
    if legacy_bridge():
        src = os.path.join(d, "in.obj")
        _write_obj(obj, src)
    else:
        src = os.path.join(d, "in.ply")
        _write_ply(obj, src, evaluated)
    return src, "object"


def _in_glb(obj, d):
    """The attribute boxes' input: the file itself (mesh from FILE) or the exported GLB."""
    f = source_file(obj)
    if f:
        return f
    src = os.path.join(d, "in.glb")
    _export_glb(obj, src)
    return src


def _prepass(s, box, cli, keep_uvs=False):
    mode = getattr(s, f"{box}_prepass", "off")
    why = meshing.prepass_problem(box, mode, keep_uvs=keep_uvs,
                                  cli_supports=mode == "off" or meshing.cli_has_flag(cli, box, "--prepass"))
    if why:
        raise RuntimeError(why)
    return meshing.prepass_args(mode)


def prepare(obj, box, d) -> dict:
    """Write the input of `box` for `obj` into the work dir `d` (nothing for a mesh from FILE: the file is the input);
    return {cmd, cwd, ...what the finisher needs}."""
    s = obj.fymesher_mesh
    ao = s.allow_open
    f = source_file(obj)
    if box == "diagnose":
        cli = _cli()
        src = _in_glb(obj, d)
        js, mark = os.path.join(d, meshing.DIAGNOSE_JSON), os.path.join(d, meshing.DIAGNOSE_MARK)
        return {"cmd": meshing.diagnose_cmd(cli, src, js, mark, self_intersections=s.diag_self_intersections,
                                            visibility=s.diag_visibility), "json": js, "mark": mark,
                "space": "glb"}
    if box == "lod":
        levels = meshing.parse_lod_levels(s.lod_levels)
        root, cli = _root(), _cli()
        src = _in_glb(obj, d)
        out = os.path.join(d, "lods")
        return {"cmd": meshing.lod_cmd(mesh_bridge.find_spike_python() or "python3", root, cli, src, out, levels,
                                       route=s.lod_route, source=s.source), "cwd": str(root), "out": out}
    if box == "quad":
        cli = _cli()
        want_guides = not f and s.quad_guides and s.quad_solver != "quadriflow" and bool(obj.get(operators.PROP))
        src, space = _in_obj(obj, d, evaluated=False if want_guides else None)  # guides index the base mesh
        guides = None
        if want_guides:
            guides = os.path.join(d, "guides.json")
            with open(guides, "w", encoding="utf-8") as fh:
                fh.write(guides_io.dumps(operators.build_guides(obj)))
        if s.quad_solver == "quadriflow":
            ok, why = meshing.quadriflow_status(meshing.cli_capabilities(cli))
            if not ok:
                raise RuntimeError("QuadriFlow: " + why)
        pp = _prepass(s, "quad", cli) if s.quad_solver != "quadriflow" else []
        cmd, res = meshing.quad_cmd(cli, src, os.path.join(d, "out"), faces=s.quad_faces, solver=s.quad_solver,
                                    mode=s.quad_mode, guides=guides, allow_open=ao)
        return {"cmd": cmd + pp, "result": res, "space": space, "quads": True}
    if box == "voxel":
        cli = _cli()
        src, space = _in_obj(obj, d)
        dst = os.path.join(d, _geo_out())
        return {"cmd": meshing.voxel_cmd(cli, src, dst, faces=s.voxel_faces, allow_open=ao) + _prepass(s, "voxel", cli),
                "result": dst, "space": space}
    if box == "decimate":
        cli = _cli()
        protect = (not f) and s.dec_protect and obj.data.attributes.get("fym_protect") is not None
        problem = safety.uv_protect_problem(s.dec_keep_uvs, protect)
        if problem:
            raise RuntimeError(problem)
        keep = s.dec_keep_uvs
        pp = _prepass(s, "decimate", cli, keep_uvs=keep)
        if s.dec_use_ratio:
            if f:
                n_in, how = meshing.mesh_file_faces(f)
                if not n_in:
                    raise RuntimeError(f"the input face count is unknown ({how}): untick 'Use ratio'")
                tris_in = int(n_in)
            else:
                tris_in = _tris(obj)  # the CLI counts triangles
        else:
            tris_in = 0
        n = meshing.decimate_target(tris_in, use_ratio=s.dec_use_ratio, ratio=s.dec_ratio, target=s.dec_target)
        if keep:
            rp = os.path.join(d, "decimate.json")
            with open(rp, "w", encoding="utf-8") as fh:
                json.dump(meshing.decimate_recipe(n), fh)
            src = _in_glb(obj, d)
            cmd, res = meshing.decimate_cmd(cli, src, os.path.join(d, "out"), target_faces=n, keep_uvs=True,
                                            recipe_path=rp, allow_open=ao)
            return {"cmd": cmd, "result": res, "space": "glb", "target": n}
        dst, wp = os.path.join(d, _geo_out()), None
        if protect:
            from . import attributes

            src, space = os.path.join(d, "in.obj"), "object"
            wp = os.path.join(d, "weights.json")
            attributes.write_protect_weighted_input(obj, src, wp)
        else:
            src, space = _in_obj(obj, d)
        cmd, res = meshing.decimate_cmd(cli, src, dst, target_faces=n, keep_uvs=False, weights=wp, allow_open=ao,
                                        allow_volume_loss=s.dec_allow_volume_loss)
        return {"cmd": cmd + pp, "result": res, "space": space, "target": n}
    if box == "clean":
        cli = _cli()
        out, rp = os.path.join(d, "out"), os.path.join(d, "clean.json")
        with open(rp, "w", encoding="utf-8") as fh:
            json.dump(commands.clean_recipe(s.clean_fill, s.clean_keep_closed,
                                            extra={**meshing.clean_close_params(s.clean_close, keep_uvs=True),
                                                   **meshing.clean_inner_parts_params(s.inner_parts)}), fh)
        src = _in_glb(obj, d)
        return {"cmd": [cli, *commands.run_args(rp, src, out, allow_open=ao)],
                "result": os.path.join(out, "out.glb"), "space": "glb"}
    if box == "uv":
        src, dst = _in_glb(obj, d), os.path.join(d, "out.glb")
        uv_set = safety.resolve_uv_set(s.uv_set, safety.file_uv_sets(src) if s.uv_set == "AUTO" else None)
        args = commands.uv_args(src, dst, uv_set=uv_set, texture_size=s.uv_texture_size,
                                margin_px=s.uv_margin, allow_open=ao)
        return {"cmd": [_cli(), *args], "result": dst, "space": "glb", "uv_set": uv_set}
    if box == "consolidate":
        recipe, why = commands.consolidate_recipe(s.cons_variant)
        if recipe is None:
            raise RuntimeError(f"consolidate ({s.cons_variant.lower()}): {why}")
        src, out = _in_glb(obj, d), os.path.join(d, "out")
        args = commands.consolidate_args(s.cons_variant, str(recipe), src, out, budget_tris=s.cons_budget,
                                         allow_open=ao)
        res = os.path.join(out, commands.CONSOLIDATE_SAVES[s.cons_variant])
        quad = s.cons_variant == "QUAD"
        return {"cmd": [_cli(), *args], "result": res, "space": "world_obj" if quad else "glb", "quads": quad}
    if box == "fsearch":
        if f:
            raise RuntimeError("function search works on a Blender object (import the file first)")
        ok, why = commands.function_search_status()
        if not ok:
            raise RuntimeError("function search unavailable: " + why)
        levels = commands.parse_levels(s.fs_levels)
        root = _root()
        src, out = os.path.join(d, "in.obj"), os.path.join(d, "out")
        _write_obj(obj, src)
        t = int(_pref("timeout_s", 900))
        cmd = commands.structure_args(mesh_bridge.find_spike_python(), root / commands.STRUCTURE_RUN, src, out,
                                      levels, split_parts=s.fs_split, cli=mesh_bridge.find_cli(),
                                      timeout_s=max(30, t - 60))
        return {"cmd": cmd, "cwd": str(root), "out": out}
    if box == "router":
        why = meshing.router_limit_problem()
        if why:
            raise RuntimeError(why)
        root, cli = _root(), _cli()
        src, space = _in_obj(obj, d)
        out = os.path.join(d, "route")
        try:
            cmd = meshing.router_cmd(mesh_bridge.find_spike_python() or "python3", root, cli, src, out,
                                     budget=s.router_budget, purpose=s.router_purpose, want_quads=s.router_quads,
                                     generated=s.router_generated, inner_parts=s.inner_parts,
                                     source=s.source)
        except ValueError as exc:
            raise RuntimeError(str(exc)) from None
        return {"cmd": cmd, "cwd": str(root), "out": out, "space": space, "quads": s.router_quads}
    if box == "bake_internal":
        return _prepare_bake(obj, "internal", d)
    if box == "bake_reference":
        return _prepare_bake(obj, "reference", d)
    raise ValueError(f"unknown box '{box}'")


REDUCIBLE = ("quad", "voxel", "decimate", "clean", "uv", "consolidate")  # boxes with one static result file


def out_dir_for(obj) -> str:
    """Where 'Import result reduced' keeps full results."""
    s = obj.fymesher_mesh
    if s.out_dir:
        return bpy.path.abspath(s.out_dir)
    f = source_file(obj)
    if f:
        return os.path.join(os.path.dirname(f), Path(f).stem + "_fymesher")
    if bpy.data.filepath:
        return bpy.path.abspath("//fymesher_out")
    return os.path.join(_temp_root() or tempfile.gettempdir(), "fymesher_out")


def start_job(key):
    obj, box = _split_key(key)
    if not is_source(obj):
        raise RuntimeError(f"the object of {key} is gone")
    d = tempfile.mkdtemp(prefix=f"fym_{box}_", dir=_temp_root())
    try:
        return _start_in(obj, box, d)
    except Exception:
        import shutil

        shutil.rmtree(d, ignore_errors=True)
        raise


def _start_in(obj, box, d):
    # FYM-FIX322 T3: the notes of the run before are not this run's, also when prepare() refuses it
    obj[f"fymesher_notes_{box}"] = "[]"
    spec = prepare(obj, box, d)
    s = obj.fymesher_mesh
    steps = []
    if s.import_reduced and box in REDUCIBLE and spec.get("result"):
        prev = os.path.join(d, "preview.obj" if legacy_bridge() else "preview.glb")
        steps.append(meshing.preview_cmd(spec["cmd"][0], spec["result"], prev, s.preview_faces))
        spec["preview"] = prev
        spec["preview_space"] = "world_obj" if spec["space"] in ("glb", "world_obj") else spec["space"]
        spec["keep_dir"] = out_dir_for(obj)
    gb = float(_pref("mem_cap_gb", 16.0))
    # the cap is for direct CLI calls; the checkout scripts (LOD chain, router, function search) put their own
    # `prlimit --as` on the CLI calls they make, which a lower inherited hard limit would refuse (EPERM)
    capped = box not in ("lod", "router", "fsearch", "bake_reference") and gb > 0
    job = live.Job(spec["cmd"], d, cwd=spec.get("cwd"), timeout_s=int(_pref("timeout_s", 900)),
                   mem_cap_bytes=int(gb * 1e9) if capped else 0, progress=(box != "bake_reference"), steps=steps,
                   data={**spec, "source": obj.name, "box": box,
                         "live": bool(getattr(obj.fymesher_mesh, LIVE_PROPS.get(box, ""), False))})
    job.start()
    ensure_watch()
    return job


def _check_exit(job):
    """The job's stdout JSON; raise with the CLI's own message on a failed run (exit 3: the B3 watertight error). Exit 4
    (FYM-BH1: written, over its face budget) is not a failure: the result is imported, a warning is printed."""
    if job.timed_out:
        raise RuntimeError(f"timed out after {job.timeout_s:g} s (preferences: Timeout)")
    doc = commands.parse_stdout_json(job.stdout())
    rc = job.returncode
    if rc == commands.WATERTIGHT_EXIT and commands.watertight_of(doc) is not None:
        raise commands.WatertightError(commands.watertight_error_message(commands.watertight_of(doc), job.stderr()),
                                       commands.watertight_of(doc), doc)
    if rc == commands.BUDGET_MISSED_EXIT:
        print(f"fymesher: warning: {commands.budget_missed_message(job.stderr())}")
        return doc
    if rc != 0:
        if rc is not None and rc < 0:
            raise RuntimeError(f"killed by signal {-rc} (memory cap {_pref('mem_cap_gb', 16.0):g} GB?): "
                               + job.stderr().strip()[-300:])
        raise RuntimeError(f"exit {rc}: " + mesh_bridge.cli_error_message(job.stdout(), job.stderr(), rc)[-600:])
    return doc


def _carried(src) -> list[str]:
    """What `src` has that a geometry-only result does not."""
    if getattr(src, "type", None) != "MESH":
        return []  # mesh from FILE: the CLI names what it drops itself
    me = src.data
    has = [("UVs", me.uv_layers), ("materials", [m for m in me.materials if m is not None]),
           ("colours", me.color_attributes), ("skin weights", cli_ops.deforming_armatures(src))]
    return [what for what, v in has if v]


def _job_notes(job, doc) -> list[str]:
    """FYM-FIX322 T3 / T8: what the CLI said on this run (report and stderr), the over-budget line included."""
    err = job.stderr()
    over = safety.volume_stop(job.returncode, doc) or safety.over_budget(job.returncode, err)
    return ([over] if over else []) + safety.cli_notes(doc or commands.parse_stdout_json(job.stdout()), err)


def _store_notes(src, box, notes, ob=None) -> None:
    text = json.dumps(list(dict.fromkeys(n for n in notes if n)))
    src[f"fymesher_notes_{box}"] = text
    if ob is not None:
        ob["fymesher_notes"] = text


def _plain(v):
    """A property value as stable text."""
    if isinstance(v, (str, int, float, bool, type(None))):
        return repr(v)
    if hasattr(v, "to_dict"):
        return repr(v.to_dict())
    if hasattr(v, "to_list"):
        return repr(v.to_list())
    if hasattr(v, "name"):
        return repr(v.name)
    try:
        return "(" + ",".join(_plain(x) for x in v) + ")"
    except TypeError:
        return repr(v)


def _rna_values(item) -> str:
    return repr([(p.identifier, _plain(getattr(item, p.identifier))) for p in item.bl_rna.properties
                 if not p.is_readonly])


def _material_parts(mat):
    yield "material", mat.name
    yield "surface", repr((_plain(getattr(mat, "diffuse_color", None)), getattr(mat, "use_backface_culling", None),
                           getattr(mat, "blend_method", None)))
    nt = mat.node_tree
    if nt is None:
        return
    for n in sorted(nt.nodes, key=lambda x: x.name):
        yield "node", repr((n.name, n.bl_idname, n.label, tuple(n.location), getattr(n, "operation", None),
                            getattr(n, "space", None), getattr(n, "uv_map", None), n.mute,
                            getattr(n, "interpolation", None), getattr(n, "extension", None),
                            getattr(n, "projection", None)))
        img = getattr(n, "image", None)
        if img is not None:
            yield "image", repr((img.filepath, img.colorspace_settings.name, getattr(img, "alpha_mode", None)))
        for sock in (*n.inputs, *n.outputs):
            if hasattr(sock, "default_value"):
                yield "socket", sock.identifier + _plain(sock.default_value)
    yield "links", repr(sorted((k.from_node.name, k.from_socket.identifier, k.to_node.name, k.to_socket.identifier)
                               for k in nt.links))


def _material_print(mat) -> str:
    try:
        return safety.fingerprint(_material_parts(mat))
    except Exception:  # noqa: BLE001 - what cannot be read counts as edited
        return ""


def _result_parts(ob, with_matrix):
    """Everything of a result object a user can edit (selection state aside)."""
    if ob.mode != "OBJECT":
        raise RuntimeError("being edited")
    yield "name", ob.name  # a rename, or a Shift+D copy (which carries the stamp), is not the result as made
    if with_matrix:
        # the stored channels, not matrix_world (recomposed by the depsgraph, so not bit-stable)
        yield "transform", repr([tuple(v) for v in (ob.location, ob.rotation_euler, ob.rotation_quaternion, ob.scale,
                                                    ob.delta_location)])
        yield "rotation mode", ob.rotation_mode
    yield "visibility", repr((ob.hide_viewport, ob.hide_render))
    yield "collections", repr(sorted(c.name for c in ob.users_collection))
    yield "parent", _plain(ob.parent)
    for m in ob.modifiers:
        yield "modifier", _rna_values(m)
    for c in ob.constraints:
        yield "constraint", _rna_values(c)
    for owner in (ob, ob.data):
        for k in sorted(owner.keys()):
            if not k.startswith("fym"):
                yield "prop", k + _plain(owner[k])
    yield "children", repr(sorted(c.name for c in ob.children))
    yield "animation", repr(ob.animation_data is not None)
    for slot in ob.material_slots:
        if slot.material is None:
            yield "material", ""
        else:
            yield from _material_parts(slot.material)
    me = ob.data
    yield "counts", repr((len(me.vertices), len(me.edges), len(me.loops), len(me.polygons)))
    n_of = {"POINT": len(me.vertices), "EDGE": len(me.edges), "FACE": len(me.polygons), "CORNER": len(me.loops)}
    for a in sorted(me.attributes, key=lambda x: x.name):
        if a.name.startswith(".") and a.name not in (".corner_vert", ".edge_verts"):
            continue  # selection and hide flags
        yield "attribute", repr((a.name, a.domain, a.data_type))
        yield "values", fast_mesh._attr_get(a, n_of[a.domain])
    if ob.vertex_groups:
        yield "groups", repr([g.name for g in ob.vertex_groups])
        yield "weights", repr([[(g.group, g.weight) for g in v.groups] for v in me.vertices])
    for kb in (me.shape_keys.key_blocks if me.shape_keys else []):
        yield "shape key", repr((kb.name, kb.value, [tuple(p.co) for p in kb.data]))


def _live_print(ob, with_matrix=False) -> str:
    try:
        return safety.fingerprint(_result_parts(ob, with_matrix))
    except Exception:  # noqa: BLE001 - what cannot be read counts as edited
        return ""


# boxes with several results: a Live re-run gives them all one transform, so a moved one counts as edited there (a
# single result's transform is carried to its replacement)
_MATRIX_BOXES = ("lod", "fsearch")


def _stamp_live(job, box, obs) -> None:
    """FYM-FIX322 T5: the as-made stamp of new Live results (call once they are complete and named)."""
    if job.data.get("live"):
        for ob in obs:
            ob["fymesher_live_print"] = _live_print(ob, box in _MATRIX_BOXES)


def _is_untouched(ob) -> bool:
    return safety.untouched(ob.get("fymesher_live_print"), _live_print(ob, ob.get("fymesher_box") in _MATRIX_BOXES))


def _release_edited(job) -> list[str]:
    """The edited Live results of the run before stay: they stop being Live results. One note."""
    edited = job.data.get("kept_edited") or []
    for o in edited:
        o["fymesher_live_key"] = ""
    if not edited:
        return []
    names = ", ".join(o.name for o in edited[:5]) + (" ..." if len(edited) > 5 else "")
    return [f"kept your edited result {names}: Live replaces only a result you have not touched"]


def _collection_of(src):
    cols = list(src.users_collection)
    return cols[0] if cols else bpy.context.scene.collection


def _link_mesh_object(name, me, coll):
    """Create and link a mesh object, removing only this object (and `me` if unused) on failure."""
    ob = None
    try:
        ob = bpy.data.objects.new(name, me)
        coll.objects.link(ob)
    except BaseException:
        if ob is not None:
            bpy.data.objects.remove(ob, do_unlink=True)
        if me.users == 0:
            bpy.data.meshes.remove(me)
        raise
    return ob


def _poly_object(name, vs, fs, coll):
    me = bpy.data.meshes.new(name)
    ob = None
    try:
        me.from_pydata([tuple(x) for x in vs], [], [list(x) for x in fs])
        me.update()
        ob = bpy.data.objects.new(name, me)
        coll.objects.link(ob)
        return ob
    except BaseException:
        if ob is not None:
            bpy.data.objects.remove(ob, do_unlink=True)
        if me.users == 0:
            bpy.data.meshes.remove(me)
        raise


IMPORT_TIMES: list = []  # FYM-B6: every result import (kind, faces, seconds, via), newest last


def _read_result(path, space) -> fast_io.MeshData:
    """A geometry result as MeshData: OBJ polygons (quads stay quads) or the GLB's raw triangles (no axis change,
    no weld: what mesh_bridge.read_mesh gave); a Y-up file's result ('world_obj') back to Z-up."""
    if str(path).lower().endswith(".obj"):
        md = fast_io.read_obj_fast(path)
    else:
        g = fast_io.read_glb_full(path, weld=False, zup=False)
        md = fast_io.tri_mesh_data(g.positions, g.tris)
    if space == "world_obj":  # a Y-up file (GLB / OBJ convention): back to Blender's Z-up
        md.positions = fast_io.to_zup(md.positions)
    return md


def _result_object(path, space, name, coll):
    """FYM-B6: a geometry result (OBJ / raw GLB) as a new object: numpy reader + foreach_set (the old bridge:
    Python reader + from_pydata)."""
    t0 = time.perf_counter()
    if legacy_bridge():
        vs, fs = _read_space(path, space)
        ob = _poly_object(name, vs, fs, coll)
        via = "from_pydata"
    else:
        md = _read_result(path, space)
        me = fast_mesh.new_mesh(name, md)
        ob = _link_mesh_object(name, me, coll)
        via = "foreach_set"
    IMPORT_TIMES.append({"kind": Path(str(path)).suffix.lstrip("."), "faces": len(ob.data.polygons),
                         "seconds": time.perf_counter() - t0, "via": via})
    return ob


def _material_resolver(src):
    """glTF material name -> the source object's material (same name, or the one same-named up to .NNN), else None."""
    if src is None or getattr(src, "type", None) != "MESH":
        return None
    mats = [m for m in src.data.materials if m is not None]
    by_name = {m.name: m for m in mats}

    def resolve(name):
        if name in by_name:
            return by_name[name]
        same = [m for m in mats if cli_ops._base_name(m.name) == cli_ops._base_name(name)]
        return same[0] if len(same) == 1 else None

    return resolve


def _native_glb_ok(path, src) -> bool:
    """The native GLB reader handles this file: triangles, no skin, no morph targets; textures only when every
    material is the source's own (restored by name; the importer builds texture node trees otherwise)."""
    try:
        info = fast_io.glb_info(path)
    except (OSError, ValueError):
        return False
    if info["skins"] or info["morph"] or info["non_triangles"]:
        return False
    if info["textures"]:
        res = _material_resolver(src)
        return res is not None and all(n is not None and res(n) is not None for n in info["materials"])
    return True


def _import_glb_owned(path, name, coll, src=None):
    """Import a GLB and return `(meshes, owned)`. Only objects built directly via `fast_io` + `fast_mesh` are returned
    in `owned` (exact ownership). The `cli_ops.import_glb` fallback (morph / skinned / non-triangle /
    unmatched-texture GLBs, or `legacy_bridge`) diffs `bpy.data.objects` and cannot distinguish importer objects from
    objects created by Blender depsgraph handlers, so it returns `owned=[]` and rollback never deletes them."""
    t0 = time.perf_counter()
    if not legacy_bridge() and _native_glb_ok(path, src):
        g = fast_io.read_glb_full(path)
        me = fast_mesh.mesh_from_glb(name, g, materials=_material_resolver(src))
        ob = _link_mesh_object(name, me, coll)
        IMPORT_TIMES.append({"kind": "glb", "faces": len(me.polygons), "seconds": time.perf_counter() - t0,
                             "via": "native"})
        return [ob], [ob]
    with _ctx():
        meshes = cli_ops.import_glb(bpy.context, path, name)
    for o in meshes:  # the importer links into the active collection: move next to the source
        for c in list(o.users_collection):
            if c is not coll:
                c.objects.unlink(o)
        if coll not in o.users_collection:
            coll.objects.link(o)
    IMPORT_TIMES.append({"kind": "glb", "faces": len(meshes[0].data.polygons), "seconds": time.perf_counter() - t0,
                         "via": "importer"})
    return meshes, []


def _import_glb(path, name, coll, src=None):
    meshes, _owned = _import_glb_owned(path, name, coll, src)
    return meshes


def _stats(ob):
    """(faces, quads, boundary edges, non-manifold edges) with numpy (vertices at the same position count as one, as
    meshing.edge_stats; a Python loop over a million-face result blocks the UI for seconds)."""
    import numpy as np

    me = ob.data
    nf, nv, nl = len(me.polygons), len(me.vertices), len(me.loops)
    if nf == 0:
        return 0, 0, 0, 0
    tot = np.empty(nf, dtype=np.int64)
    start = np.empty(nf, dtype=np.int64)
    me.polygons.foreach_get("loop_total", tot)
    me.polygons.foreach_get("loop_start", start)
    lv = np.empty(nl, dtype=np.int64)
    me.loops.foreach_get("vertex_index", lv)
    co = np.empty(nv * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    _, canon = np.unique(co.reshape(-1, 3), axis=0, return_inverse=True)
    canon = canon.reshape(-1)
    nxt = np.arange(1, nl + 1, dtype=np.int64)
    nxt[start + tot - 1] = start  # the last loop of a polygon wraps to its first
    a, b = canon[lv], canon[lv[nxt]]
    keep = a != b
    e = np.sort(np.stack([a[keep], b[keep]], axis=1), axis=1)
    _, cnt = np.unique(e, axis=0, return_counts=True)
    return nf, int((tot == 4).sum()), int((cnt == 1).sum()), int((cnt > 2).sum())


def _fast_object(name, verts, tris, coll):
    """A triangle mesh object from numpy arrays via foreach_set (from_pydata with Python lists is slow above ~1 M)."""
    import numpy as np

    verts = np.asarray(verts, dtype=np.float32).reshape(-1, 3)
    tris = np.asarray(tris, dtype=np.int32).reshape(-1, 3)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", verts.reshape(-1))
    me.loops.add(len(tris) * 3)
    me.loops.foreach_set("vertex_index", tris.reshape(-1))
    me.polygons.add(len(tris))
    me.polygons.foreach_set("loop_start", np.arange(0, len(tris) * 3, 3, dtype=np.int32))
    me.update(calc_edges=True)
    me.validate(verbose=False)
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    return ob


def _tag(ob, src, box, job, line, doc=None):
    ob["fymesher_source"] = src.name
    ob["fymesher_box"] = box
    ob["fymesher_live_key"] = key_of(src, box) if job.data.get("live") else ""
    ob["fymesher_result_line"] = line
    ob["fymesher_cmd"] = shlex.join(job.cmd)
    wt = commands.watertight_of(doc)
    if wt is not None:
        ob["fymesher_watertight"] = json.dumps(wt, sort_keys=True)
        ob["fymesher_watertight_summary"] = commands.watertight_summary(wt)
    if bpy.context.scene is not None and getattr(bpy.context.scene, "fymesher_wire", False):
        ob.show_wire = ob.show_all_edges = True


def previous_live_results(src_name, box):
    k = f"{src_name}|{box}"
    return [o for o in bpy.data.objects if o.get("fymesher_live_key") == k]


def _capture_previous(src, box, job):
    """FYM-FIX36: Live: the box's previous Live result(s) and the matrix the new one takes (or None), captured BEFORE
    the new result is imported; nothing is deleted here (see _commit_replace). FYM-FIX322: only untouched results are
    returned for deletion; edited ones go to job.data["kept_edited"] (see _release_edited)."""
    if not job.data.get("live"):
        return [], None
    all_prev = [o for o in previous_live_results(src.name, box) if o != src]  # never the source itself
    prev = [o for o in all_prev if _is_untouched(o)]
    job.data["kept_edited"] = [o for o in all_prev if o not in prev]
    first = prev or all_prev
    return prev, (first[0].matrix_world.copy() if first else None)


def _commit_replace(prev) -> set:
    """FYM-FIX36: delete exactly the captured previous Live result(s) (never a rediscovered, freshly tagged one), their
    meshes left without users and the LOD collections left empty; return the names that became free."""
    colls, freed = set(), set()
    for o in prev:
        colls.update(c for c in o.users_collection if c.get("fymesher_lod_collection"))
        me = o.data
        freed.add(o.name)
        bpy.data.objects.remove(o, do_unlink=True)
        if me is not None and me.users == 0:
            freed.add(me.name)
            bpy.data.meshes.remove(me)
    for c in colls:
        if not c.objects:
            bpy.data.collections.remove(c)
    return freed


def _replace_previous(src, box, job):
    """Live: delete the box's previous Live result(s); return the matrix the new one takes (or None). The finish paths
    use _capture_previous + _commit_replace instead (FYM-FIX36: delete only after the new result is complete)."""
    prev, mat = _capture_previous(src, box, job)
    _commit_replace(prev)
    return mat


def _rollback(owned, colls=()):
    """FYM-FIX36 / AGY-FIX236: a failed result import removes ONLY the objects this import explicitly owns (and any
    meshes they referenced that are left with zero users), plus the given newly created collections when empty.
    Objects created outside exact ownership (such as by Blender depsgraph handlers or by the global-diff
    `cli_ops.import_glb` fallback used for morph / skinned / non-triangle / unmatched-texture GLBs or
    `legacy_bridge`) are out of ownership tracking and are NEVER removed; the previous Live result, the source and
    every other object stay."""
    meshes, seen_objs, seen_meshes = [], set(), set()
    for o in owned:
        if o is None or o in seen_objs:
            continue
        seen_objs.add(o)
        me = getattr(o, "data", None)
        if me is not None and me not in seen_meshes:
            seen_meshes.add(me)
            meshes.append(me)
        bpy.data.objects.remove(o, do_unlink=True)
    for me in meshes:
        if me.users == 0:
            bpy.data.meshes.remove(me)
    for c in colls:
        if c is not None and not c.objects:
            bpy.data.collections.remove(c)


def _settle_name(idb, freed):
    """FYM-FIX36: a name that got a '.NNN' suffix only because the previous result still held it while the new one
    was imported takes the plain name once that previous result is deleted (as when it was deleted first)."""
    base = cli_ops._base_name(idb.name)
    if base != idb.name and base in freed:
        idb.name = base


def _place(ob, src, space, mat):
    if mat is not None and space in ("object",):
        ob.matrix_world = mat
    elif space == "object":
        ob.matrix_world = src.matrix_world.copy()
    elif mat is not None:  # glb / world results: identity in the source's world place; keep a Live offset
        ob.matrix_world = mat
    # 'world_obj' / 'world_raw' / 'glb' without a Live offset: identity (the file's / the CLI's world coordinates)


def _keep_full(job, src_name, box) -> str:
    """'Import result reduced': copy the full result out of the job's temp dir (removed after the import)."""
    import shutil

    res = job.data["result"]
    d = job.data["keep_dir"]
    os.makedirs(d, exist_ok=True)
    ext = Path(res).suffix
    base = f"{src_name}_{meshing.BOX_TAGS.get(box, box)}"
    dst = os.path.join(d, base + ext)
    i = 1
    while os.path.exists(dst):
        dst = os.path.join(d, f"{base}_{i:03d}{ext}")
        i += 1
    shutil.copy2(res, dst)
    return dst


def _read_space(path, space):
    vs, fs = mesh_bridge.read_poly_obj(path) if path.endswith(".obj") else mesh_bridge.read_mesh(path)
    if space == "world_obj":  # a Y-up file (GLB / OBJ convention): back to Blender's Z-up
        vs = [(x, -z, y) for x, y, z in vs]
    return vs, fs


def finish_job(key, job) -> str:
    src = bpy.data.objects.get(job.data["source"])
    box = job.data["box"]
    if src is None:
        raise RuntimeError(f"the source object {job.data['source']} is gone")
    secs = job.elapsed()
    if box == "diagnose":
        return _finish_diagnose(src, job, secs)
    if box in ("bake_internal", "bake_reference"):
        return _finish_bake(src, job, secs)
    if box == "lod":
        return _finish_lod(src, job, secs)
    if box == "fsearch":
        return _finish_fsearch(src, job, secs)
    full = None
    space = job.data.get("space", "object")
    if box == "router":
        if job.returncode not in (0, 3):
            _check_exit(job)
        r = meshing.router_result(job.data["out"])
        if r["status"] != "ok":
            raise RuntimeError(f"router: {r['why'] or r['status']}")
        path = r["quad_mesh"] if job.data.get("quads") and r.get("quad_mesh") else r["mesh"]
        doc = None  # the result is read raw (no axis swap): the input was the object-space mesh; FILE: Y-up -> Z-up
        winner = r["arm"]
        geometry = True
    else:
        doc = _check_exit(job)
        path = job.data["result"]
        winner = None
        if job.data.get("preview"):
            full = _keep_full(job, src.name, box)
            path, space = job.data["preview"], job.data["preview_space"]
        geometry = space in ("object", "world_obj", "world_raw")
    prev, mat = _capture_previous(src, box, job)  # FYM-FIX36: deleted only once the new result is complete
    coll = _collection_of(src)
    tmp_name = f"{src.name}_{meshing.BOX_TAGS[box]}_tmp"
    owned = []
    try:
        if geometry:
            ob = _result_object(path, space, tmp_name, coll)
            owned.append(ob)
        else:
            meshes, imp_owned = _import_glb_owned(path, tmp_name, coll, src)
            owned.extend(imp_owned)
            ob = meshes[0]
            uv_set = job.data.get("uv_set")
            if src.type == "MESH":
                src_names, src_mats, src_col = cli_ops._source_data(src)
                cli_ops.name_uv_layers(ob, src_names, uv_set)
                cli_ops.restore_source_data(ob, src_mats, src_col)
            elif uv_set is not None:  # mesh from FILE: a later box keeps a `fym_uv<n>` name
                cli_ops.name_uv_layers(ob, [], uv_set)
            if box == "uv" and uv_set is not None:
                ob["fymesher_uv_set"] = uv_set
        _place(ob, src, space, mat)
        nf, nq, b, nm = _stats(ob)
        name = meshing.result_name(src.name, box, nf) + ("_preview" if full else "")
        line = meshing.result_line(nf, nq, b, nm, secs, show_quads=bool(job.data.get("quads")))
        if full:
            line = f"preview {line}; full result: {full}"
            ob["fymesher_full_result"] = full
        note = meshing.budget_note(doc)
        if note:
            line += f" ({note})"
        floor = meshing.keep_uv_floor(doc)
        src_floor = None
        if floor:
            fl = meshing.keep_uv_floor_line(floor, asked=job.data.get("target"), got=None if full else nf)
            line += f"; {fl}"
            ob["fymesher_keep_uv_floor"] = json.dumps(floor, sort_keys=True)
            src_floor = fl + (f": {floor.get('message')}" if floor.get("message") else "")
        if winner:
            line = f"{winner}: {line}"
            ob["fymesher_router_winner"] = winner
        if safety.over_budget(job.returncode, job.stderr()):
            why = safety.volume_stop(job.returncode, doc)
            line = f"OVER BUDGET (exit 4), {why + ' ' if why else ''}{line}"  # first: a long line is cut at the end
        _tag(ob, src, box, job, line, doc)
    except BaseException:
        _rollback(owned)
        raise
    _commit_replace(prev)
    ob.name = name  # after the commit: the previous result no longer holds the name
    ob.data.name = ob.name
    if src_floor is not None:
        src[f"fymesher_keep_uv_floor_{box}"] = src_floor
    src[f"fymesher_result_{box}"] = f"{ob.name}: {line}"
    notes = _job_notes(job, doc)
    # 'Import result reduced': what is shown is a geometry-only preview, the full result is the CLI's own file
    preview_of_glb = bool(full) and job.data.get("space") == "glb"
    if preview_of_glb:
        uvs = " keeps the UVs" if box == "uv" or "UVs" in _carried(src) else ""
        notes.append(f"the preview is geometry only; the full result{uvs}: {full}")
    elif geometry:
        notes.append(safety.geometry_only_note(_carried(src)))
    if box == "uv" and job.data.get("uv_set") is not None and (preview_of_glb or not geometry):
        notes.append(safety.uv_set_note(job.data["uv_set"], preview_of_glb))
    _store_notes(src, box, notes + _release_edited(job), ob)
    _stamp_live(job, box, [ob])
    return line


def _finish_lod(src, job, secs):
    doc = _check_exit(job) if job.returncode != 0 else None
    rows = meshing.lod_results(job.data["out"])
    if not rows:
        raise RuntimeError("make_lods.py wrote no LOD")
    kept = None
    if source_file(src) or src.fymesher_mesh.import_reduced:  # big input: keep the chain on disk, skip LOD0 (= input)
        import shutil

        kept = os.path.join(out_dir_for(src), f"{src.name}_LODs")
        i = 1
        while os.path.exists(kept):
            kept = os.path.join(out_dir_for(src), f"{src.name}_LODs_{i:03d}")
            i += 1
        shutil.copytree(job.data["out"], kept)
        rows = [r for r in rows if r["n"] != 0]
    prev, mat = _capture_previous(src, "lod", job)  # FYM-FIX36: deleted only once every LOD is imported and tagged
    parent = _collection_of(src)
    cname = f"{src.name}_LODs"
    owned, made = [], None
    try:
        coll = bpy.data.collections.get(cname)
        if coll is None or (not job.data.get("live") and coll.objects):
            coll = made = bpy.data.collections.new(cname)  # a second non-live run gets its own collection (.001)
            coll["fymesher_lod_collection"] = True
            parent.children.link(coll)
        parts, open_total, new = [], 0, []
        for r in rows:
            meshes, imp_owned = _import_glb_owned(r["file"], meshing.lod_name(src.name, r["n"]), coll, src)
            owned.extend(imp_owned)
            ob = meshes[0]
            new.append(ob)
            if mat is not None:
                ob.matrix_world = mat
            nf, nq, b, nm = _stats(ob)
            open_total += b + nm
            line = meshing.result_line(nf, nq, b, nm, None)
            ob["fymesher_lod"] = json.dumps({k: r[k] for k in ("n", "faces", "route", "target", "reached")})
            _tag(ob, src, "lod", job, f"LOD{r['n']} ({r['route']}): {line}")
            parts.append(f"LOD{r['n']} {nf}" + (" (target missed)" if r.get("reached") is False else ""))
    except BaseException:
        _rollback(owned, [made])
        raise
    freed = _commit_replace(prev)  # the Live LOD collection now holds the new LODs, so it stays
    for ob in new:
        _settle_name(ob, freed)
        if ob.data is not None:
            _settle_name(ob.data, freed)
    line = f"{len(rows)} LODs: {', '.join(parts)}; " + ("WATERTIGHT" if open_total == 0 else f"OPEN {open_total}") \
        + f", {secs:.1f} s"
    if kept:
        line += f"; chain kept in {kept} (LOD0 = the input, not imported)"
    if safety.over_budget(job.returncode, job.stderr()):
        line = f"OVER BUDGET (exit 4), {line}"
    src["fymesher_result_lod"] = line
    _store_notes(src, "lod", _job_notes(job, doc) + _release_edited(job))
    _stamp_live(job, "lod", new)
    return line


def _finish_fsearch(src, job, secs):
    out = Path(job.data["out"])
    prog = out / "program.json"
    doc = None
    if job.returncode != 0:
        why = json.loads(prog.read_text()).get("decision", {}).get("why") if prog.is_file() else None
        if why:
            raise RuntimeError(f"function search: {why}")
        doc = _check_exit(job)
    program = json.loads(prog.read_text(encoding="utf-8"))
    prev, mat = _capture_previous(src, "fsearch", job)  # FYM-FIX36: deleted only once every level is imported
    coll = _collection_of(src)
    owned = []
    try:
        parts, named = [], []
        for lv in commands.structure_levels(program):
            if not lv["obj"]:
                continue
            ob = _result_object(str(out / lv["obj"]), "object", f"{src.name}_fs_{lv['level']}", coll)
            owned.append(ob)
            named.append((ob, f"{src.name}_fs_{lv['level']}_{len(ob.data.polygons)}f"))
            ob.matrix_world = mat if mat is not None else src.matrix_world.copy()
            nf, nq, b, nm = _stats(ob)
            line = meshing.result_line(nf, nq, b, nm, None)
            ob["fymesher_level"] = json.dumps({k: lv[k] for k in ("level", "tris", "budget_reached")})
            _tag(ob, src, "fsearch", job, f"level {lv['level']}: {line}")
            parts.append(f"{lv['level']}: {nf} f {'WT' if b + nm == 0 else 'OPEN'}{lv['note']}")
    except BaseException:
        _rollback(owned)
        raise
    _commit_replace(prev)
    for ob, name in named:  # after the commit: the previous levels no longer hold the names
        ob.name = ob.data.name = name
    line = "; ".join(parts) + f"; {secs:.1f} s"
    if safety.over_budget(job.returncode, job.stderr()):
        line = f"OVER BUDGET (exit 4), {line}"
    src["fymesher_result_fsearch"] = line
    _store_notes(src, "fsearch", _job_notes(job, doc) + [safety.geometry_only_note(_carried(src))]
                 + _release_edited(job))
    _stamp_live(job, "fsearch", [ob for ob, _name in named])
    return line


def defect_objects(src_name):
    return [o for o in bpy.data.objects if o.get("fymesher_defects_of") == src_name]


def remove_defects(src_name) -> int:
    n = 0
    for o in defect_objects(src_name):
        me = o.data
        bpy.data.objects.remove(o, do_unlink=True)
        if me is not None and getattr(me, "users", 1) == 0:
            bpy.data.meshes.remove(me)
        n += 1
    return n


def _mat_color(mat):
    """The material's base colour (glTF importer: Principled BSDF) -> diffuse_color, so Solid view shows it."""
    try:
        for nd in mat.node_tree.nodes if mat.use_nodes and mat.node_tree else []:
            if nd.type == "BSDF_PRINCIPLED":
                c = nd.inputs["Base Color"].default_value
                mat.diffuse_color = (c[0], c[1], c[2], 1.0)
                return
    except (AttributeError, KeyError):
        pass


def _import_defects(src, path) -> list:
    """Import the mark GLB, split it by material into one object per defect class (`<src>_defects_<class>`, the grey
    2-ring context as `<src>_defects_ring`, wire) under an Empty `<src>_defects`. Returns the class objects."""
    import numpy as np

    coll = _collection_of(src)
    parts = _import_glb(path, f"{src.name}_defects_raw", coll)
    parent = bpy.data.objects.new(f"{src.name}_defects", None)
    coll.objects.link(parent)
    parent["fymesher_defects_of"] = src.name
    out = []
    for ob in parts:
        me = ob.data
        me.calc_loop_triangles()
        nt, nv = len(me.loop_triangles), len(me.vertices)
        tri = np.empty(nt * 3, dtype=np.int64)
        me.loop_triangles.foreach_get("vertices", tri)
        mi = np.empty(nt, dtype=np.int64)
        me.loop_triangles.foreach_get("material_index", mi)
        co = np.empty(nv * 3, dtype=np.float64)
        me.vertices.foreach_get("co", co)
        m = np.array(ob.matrix_world, dtype=np.float64)
        co = co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
        tri = tri.reshape(-1, 3)
        for k, slot in enumerate(ob.material_slots):
            sel = tri[mi == k]
            if len(sel) == 0:
                continue
            mat = slot.material
            cls = meshing.defect_class_of(mat.name if mat else "") or (mat.name if mat else f"class{k}")
            uniq, inv = np.unique(sel.reshape(-1), return_inverse=True)
            child = _fast_object(f"{src.name}_defects_{cls}", co[uniq], inv.reshape(-1, 3), coll)
            if mat is not None:
                _mat_color(mat)
                child.data.materials.append(mat)
            child.parent = parent
            child["fymesher_defects_of"] = src.name
            child["fymesher_defect_class"] = cls
            child["fymesher_defect_faces"] = int(len(sel))
            if cls == "ring":
                child.display_type = "WIRE"
            else:
                child.show_in_front = True
            out.append(child)
        bpy.data.objects.remove(ob, do_unlink=True)
        if me.users == 0:
            bpy.data.meshes.remove(me)
    return out


def _finish_diagnose(src, job, secs):
    exit_doc = _check_exit(job) if job.returncode != 0 else None
    doc = json.loads(Path(job.data["json"]).read_text(encoding="utf-8"))
    summ = meshing.diagnose_summary(doc)
    remove_defects(src.name)
    shown = []
    if summ["mark"]["written"] and os.path.isfile(job.data["mark"]):
        shown = _import_defects(src, job.data["mark"])
    src["fymesher_diagnose"] = json.dumps(summ, sort_keys=True)
    n_cls = sum(1 for o in shown if o.get("fymesher_defect_class") != "ring")
    line = (f"{summ['lines'][0].split(' (')[0]}; {len(summ['findings'])} findings; {n_cls} defect classes shown; "
            f"{secs:.1f} s")
    src["fymesher_result_diagnose"] = line
    _store_notes(src, "diagnose", _job_notes(job, exit_doc))
    return line


def _resolve_bake_high(low_obj):
    """Resolve the high-mesh source for `low_obj`: explicit `bake_high_file`, `bake_high` object/anchor, or `fymesher_source`."""
    s = low_obj.fymesher_mesh
    hf = bpy.path.abspath(s.bake_high_file).strip() if s.bake_high_file else ""
    if hf:
        if not os.path.isfile(hf):
            raise RuntimeError(f"High file does not exist: {hf}")
        return None, hf
    hi_obj = s.bake_high
    if hi_obj is None and "fymesher_source" in low_obj:
        cand = bpy.data.objects.get(low_obj["fymesher_source"])
        if cand is not None and cand is not low_obj:
            hi_obj = cand
    if hi_obj is None:
        raise RuntimeError("set 'High mesh' (an object or Mesh from FILE anchor) or 'High file' in the Bake box")
    if hi_obj is low_obj:
        raise RuntimeError("'High mesh' cannot be the same object as the active low mesh")
    f = source_file(hi_obj)
    if f:
        return hi_obj, f
    if hi_obj.type != "MESH":
        raise RuntimeError(f"High mesh '{hi_obj.name}' is not a mesh or Mesh from FILE anchor")
    return hi_obj, None


def _bake_base(obj) -> str:
    """FYM-FIX322 T7: the folder the maps go under (raises when the file is unsaved and none was chosen)."""
    s = obj.fymesher_mesh
    return bpy.path.abspath(safety.bake_folder(s.bake_dir, s.out_dir, bpy.data.filepath))


def _prepare_bake(low_obj, engine: str, d: str) -> dict:
    if low_obj.type != "MESH" or source_file(low_obj):
        raise RuntimeError("select a UV-unwrapped low mesh object in Blender as the active object to receive baked maps")
    if len(low_obj.data.polygons) == 0:
        raise RuntimeError(f"{low_obj.name} has no faces")
    if not low_obj.data.uv_layers:
        raise RuntimeError(f"{low_obj.name} has no UV map (run the UV unwrap box first)")

    s = low_obj.fymesher_mesh
    uv_names = [layer.name for layer in low_obj.data.uv_layers]
    uv_index = safety.bake_uv_index(s.bake_uv_set, low_obj.get("fymesher_uv_set"), uv_names)
    base_dir = _bake_base(low_obj)  # FYM-FIX322 T7: refuse before anything is written
    maps = meshing.parse_bake_maps(s.bake_maps, engine=engine)
    hi_obj, hi_file = _resolve_bake_high(low_obj)
    os.makedirs(d, exist_ok=True)
    if hi_file:
        high_path = hi_file
    else:
        high_path = os.path.join(d, "high_in.glb")
        _export_glb(hi_obj, high_path)
    low_path = os.path.join(d, "low_in.glb")
    _export_glb(low_obj, low_path, uv_first=uv_index)  # FYM-FIX322 T4: the bakers read the first set

    os.makedirs(base_dir, exist_ok=True)
    bake_out = os.path.join(base_dir, f"{low_obj.name}_bake_{engine}")
    os.makedirs(bake_out, exist_ok=True)

    if engine == "internal":
        cli = _cli()
        cmd = meshing.bake_internal_cmd(
            cli, high_path, low_path, bake_out,
            size=s.bake_size, maps=maps, margin_px=s.bake_margin, cage=s.bake_cage,
            rays=s.bake_rays, normal_y=s.bake_normal_y, backend=s.bake_backend,
            orm=s.bake_orm, match_by_name=s.bake_match_by_name, udim=s.bake_udim,
        )
        return {"cmd": cmd, "out": bake_out, "engine": "internal", "uv_map": uv_names[uv_index]}
    root = _root()
    py = mesh_bridge.find_spike_python() or "python3"
    cmd = meshing.bake_reference_cmd(
        py, root, high_path, low_path, bake_out,
        size=s.bake_size, maps=maps, margin_px=s.bake_margin, cage=s.bake_cage,
        samples=max(1, min(4096, int(s.bake_rays))), orm=s.bake_orm,
    )
    return {"cmd": cmd, "cwd": str(root), "out": bake_out, "engine": "reference", "uv_map": uv_names[uv_index]}


def _load_image_node(nt, name: str, label: str, path: str, colorspace: str, loc: tuple[float, float]):
    img = bpy.data.images.load(path, check_existing=True)
    img.reload()
    try:
        img.colorspace_settings.name = colorspace
    except TypeError:
        pass
    node = nt.nodes.new("ShaderNodeTexImage")
    node.name = name
    node.label = label
    node.image = img
    node.location = loc
    return node


def apply_baked_material(low_obj, bake_out: str, engine: str, report: dict | None = None,
                         uv_map: str | None = None, notes: list | None = None):
    """Build or update a Principled BSDF material on `low_obj` loading every baked map from `bake_out`, sampled through
    `uv_map`. FYM-FIX322 T7: the node tree of an earlier bake material is rebuilt only while `low_obj` owns it (nothing
    else uses it) and it is as that bake left it; any other is kept and a new material is made. `notes` receives what
    was done."""
    notes = [] if notes is None else notes
    slots = meshing.bake_material_map_slots(bake_out, report)
    mat_name = f"{low_obj.name}_baked_{'internal' if engine == 'internal' else 'ref'}"
    mat = bpy.data.materials.get(str(low_obj.get(f"fymesher_bake_material_{engine}", mat_name)))
    if mat is not None:
        # a Shift+D copy carries the property naming the original's material: the owner stamp is what decides
        why = safety.bake_material_problem(mat.get("fymesher_bake_owner"), low_obj.name, mat.users,
                                           mat.get("fymesher_bake_print"), _material_print(mat))
        if why:
            if mat.users == 0:
                mat.use_fake_user = True  # keep it in the file
            notes.append(f"material '{mat.name}' {why}: kept; a new one is assigned "
                         "(the map files in the bake folder were overwritten)")
            mat = None
    if mat is None:
        mat = bpy.data.materials.new(name=mat_name)
    else:
        notes.append(f"material '{mat.name}' was rebuilt (unchanged since the last bake)")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (420, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (80, 0)
    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    fac = slots["factors"]
    if fac.get("roughness") is not None:
        bsdf.inputs["Roughness"].default_value = float(fac["roughness"])
    if fac.get("metallic") is not None:
        bsdf.inputs["Metallic"].default_value = float(fac["metallic"])
    if fac.get("emissive"):
        ef = fac["emissive"]
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = (float(ef[0]), float(ef[1]), float(ef[2]), 1.0)
        if "Emission Strength" in bsdf.inputs and any(float(x) > 0.0 for x in ef):
            bsdf.inputs["Emission Strength"].default_value = float(fac.get("emissive_strength") or 1.0)

    if slots["basecolor"]:
        n_bc = _load_image_node(nt, "fym_tex_basecolor", "Base Color", slots["basecolor"]["path"], "sRGB", (-520, 280))
        nt.links.new(n_bc.outputs["Color"], bsdf.inputs["Base Color"])
        mat.diffuse_color = (0.8, 0.8, 0.8, 1.0)

    if slots["metalrough"]:
        n_mr = _load_image_node(
            nt,
            "fym_tex_orm" if slots["metalrough"]["is_orm"] else "fym_tex_metalrough",
            "ORM" if slots["metalrough"]["is_orm"] else "MetallicRoughness",
            slots["metalrough"]["path"],
            "Non-Color",
            (-520, 20),
        )
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        sep.location = (-220, 20)
        nt.links.new(n_mr.outputs["Color"], sep.inputs["Color"])
        nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
        nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

    if slots["ao"] and not slots["ao"].get("from_orm"):
        _load_image_node(nt, "fym_tex_ao", "Ambient Occlusion", slots["ao"]["path"], "Non-Color", (-520, -220))

    if slots["normal"]:
        n_nm = _load_image_node(nt, "fym_tex_normal", "Normal", slots["normal"]["path"], "Non-Color", (-520, -460))
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.space = "TANGENT"
        nmap.location = (-200, -340)
        if slots["normal"]["normal_y"] == "directx":
            inv_sep = nt.nodes.new("ShaderNodeSeparateColor")
            inv_sep.location = (-360, -460)
            inv_math = nt.nodes.new("ShaderNodeMath")
            inv_math.operation = "SUBTRACT"
            inv_math.inputs[0].default_value = 1.0
            inv_math.location = (-280, -560)
            inv_comb = nt.nodes.new("ShaderNodeCombineColor")
            inv_comb.location = (-200, -500)
            nt.links.new(n_nm.outputs["Color"], inv_sep.inputs["Color"])
            nt.links.new(inv_sep.outputs["Red"], inv_comb.inputs["Red"])
            nt.links.new(inv_sep.outputs["Green"], inv_math.inputs[1])
            nt.links.new(inv_math.outputs["Value"], inv_comb.inputs["Green"])
            nt.links.new(inv_sep.outputs["Blue"], inv_comb.inputs["Blue"])
            nt.links.new(inv_comb.outputs["Color"], nmap.inputs["Color"])
        else:
            nt.links.new(n_nm.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    if slots["emission"]:
        n_em = _load_image_node(nt, "fym_tex_emission", "Emission", slots["emission"]["path"], "sRGB", (-520, -700))
        if "Emission Color" in bsdf.inputs:
            nt.links.new(n_em.outputs["Color"], bsdf.inputs["Emission Color"])
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = float(fac.get("emissive_strength") or 1.0)

    for idx, extra in enumerate(slots["extra"]):
        _load_image_node(
            nt,
            f"fym_tex_{extra['map']}",
            extra["map"],
            extra["path"],
            extra["colorspace"],
            (-840, 280 - idx * 240),
        )

    if uv_map:  # FYM-FIX322 T4: sample the maps through the set they were baked into
        uvn = nt.nodes.new("ShaderNodeUVMap")
        uvn.uv_map = uv_map
        uvn.location = (-1100, 0)
        for node in list(nt.nodes):
            if node.bl_idname == "ShaderNodeTexImage":
                nt.links.new(uvn.outputs["UV"], node.inputs["Vector"])
            elif node.bl_idname == "ShaderNodeNormalMap":
                node.uv_map = uv_map
    mat["fymesher_bake_owner"] = low_obj.name
    mat["fymesher_bake_print"] = _material_print(mat)
    low_obj[f"fymesher_bake_material_{engine}"] = mat.name

    if low_obj.data.materials:
        old = low_obj.data.materials[0]
        if old is not None and old != mat:
            if old.users <= 1:
                old.use_fake_user = True  # this slot may be its last user
            notes.append(f"material slot 1: '{old.name}' replaced by '{mat.name}'")
        low_obj.data.materials[0] = mat
    else:
        low_obj.data.materials.append(mat)
    low_obj.active_material = mat
    return mat


def _finish_bake(src, job, secs):
    doc = _check_exit(job)
    bake_out = job.data["out"]
    engine = job.data["engine"]
    rep = doc if isinstance(doc, dict) else None
    rep_file = os.path.join(bake_out, "bake_report.json")
    if rep is None and os.path.isfile(rep_file):
        rep = json.loads(Path(rep_file).read_text(encoding="utf-8"))
    mat_notes = []
    apply_baked_material(src, bake_out, engine, rep, uv_map=job.data.get("uv_map"), notes=mat_notes)
    line = meshing.bake_result_summary(rep, engine, seconds=secs)
    _store_notes(src, job.data["box"], [f"maps in {bake_out} (UV map {job.data.get('uv_map')})", *mat_notes,
                                        *_job_notes(job, rep)])
    src["fymesher_result_bake"] = line
    src[f"fymesher_result_{job.data['box']}"] = line
    src["fymesher_bake_out"] = bake_out
    return line


SCHED = live.LiveScheduler(start_job, finish_job, debounce_s=live.DEBOUNCE_S)


def _redraw():
    wm = bpy.context.window_manager
    for w in (wm.windows if wm is not None else []):
        for a in w.screen.areas:
            if a.type in ("VIEW_3D", "STATUSBAR"):
                a.tag_redraw()


def _timer():
    try:
        active = SCHED.tick()
    except Exception:  # keep the timer alive while jobs may still run (KeyboardInterrupt propagates)
        import sys
        import traceback
        traceback.print_exc(file=sys.stderr)
        active = True
    finally:
        _redraw()
    return live.TICK_S if active else None


def ensure_timer():
    if not bpy.app.timers.is_registered(_timer):
        bpy.app.timers.register(_timer, first_interval=live.TICK_S)


class FYM_OT_watch_jobs(bpy.types.Operator):
    """Runs while fymesher jobs run: Esc cancels them (SIGTERM; a second Esc / Cancel kills after 3 s). Every other
    event passes through; the operator ends itself when no job is left"""

    bl_idname = "fymesher.watch_jobs"
    bl_label = "fymesher: Esc cancels running jobs"
    _running = False

    def invoke(self, context, event):
        if FYM_OT_watch_jobs._running or context.window is None:
            return {"CANCELLED"}
        context.window_manager.modal_handler_add(self)
        FYM_OT_watch_jobs._running = True
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if not SCHED.active():
            FYM_OT_watch_jobs._running = False
            return {"FINISHED"}
        if event.type == "ESC" and event.value == "PRESS":
            n = SCHED.cancel_running()
            self.report({"WARNING"}, f"fymesher: cancelling {n} job(s) (Esc again: kill after 3 s)")
        return {"PASS_THROUGH"}

    def cancel(self, context):
        FYM_OT_watch_jobs._running = False


def ensure_watch():
    """The timer, plus the Esc watcher when a window exists (never in background mode)."""
    ensure_timer()
    if bpy.app.background or FYM_OT_watch_jobs._running:
        return
    try:
        with _ctx():
            if bpy.context.window is not None:
                bpy.ops.fymesher.watch_jobs("INVOKE_DEFAULT")
    except (RuntimeError, AttributeError):
        pass


def _statusbar_draw(self, context):
    """A drawn progress bar in the status bar (Blender's `layout.progress`) for the first running job."""
    for key, slot in SCHED.slots.items():
        if slot.job is None:
            continue
        v = SCHED.view(key)
        if v is None:
            continue
        name, box = key.rsplit("|", 1)
        text = f"fymesher {box} ({name}): {v['text']}"
        row = self.layout.row()
        if hasattr(row, "progress"):
            row.progress(factor=v["factor"], type="BAR", text=text[:120])
        else:
            row.label(text=f"{100 * v['factor']:.0f} % {text}"[:120])
        if v["no_signal"]:
            row.label(text="no signal", icon="ERROR")
        break


def _at_exit():
    """Blender exits: kill every job's process group (the CLI also has PR_SET_PDEATHSIG = SIGTERM for a crash)."""
    try:
        SCHED.kill_all_now()
    except Exception:  # noqa: BLE001 - interpreter shutdown
        pass


@bpy.app.handlers.persistent
def _on_load_pre(*_a):
    _at_exit()


def schedule(obj, box) -> None:
    """A value of a Live box changed (or Live was switched on): debounce, re-run; the face-count guard first."""
    s = obj.fymesher_mesh
    limit = int(_pref("live_max_faces", meshing.DEFAULT_LIVE_MAX_FACES))
    if source_file(obj):
        setattr(s, LIVE_PROPS[box], False)
        slot = SCHED.slot(key_of(obj, box))
        slot.state, slot.message = "error", "Live is off for a mesh from FILE; press Run"
        return
    if len(obj.data.polygons) > limit:
        setattr(s, LIVE_PROPS[box], False)  # its update cancels the slot
        slot = SCHED.slot(key_of(obj, box))
        slot.state, slot.message = "error", (f"Live off: {len(obj.data.polygons):,} faces > {limit:,} "
                                             "(preferences: Live max input faces); press Run")
        return
    SCHED.changed(key_of(obj, box))
    ensure_timer()


def pump(timeout_s=900.0, sleep_s=0.05) -> bool:
    """Drive the scheduler without the event loop (background Blender, scripts, tests): tick until idle. Returns
    True when everything finished in time."""
    deadline = time.monotonic() + timeout_s
    while SCHED.tick():
        if time.monotonic() > deadline:
            return False
        time.sleep(sleep_s)
    return True


# ---------------------------------------------------------------------------------------------------------------------
# operators


class FYM_OT_mesh_run(bpy.types.Operator):
    """Run this box on the active object (asynchronous: the result appears when it is done; Cancel stops it)"""

    bl_idname = "fymesher.mesh_run"
    bl_label = "Run"

    box: bpy.props.EnumProperty(items=[(b, meshing.BOX_LABELS[b], "") for b in meshing.BOXES]
                                + [("diagnose", "Diagnose", "fymesher diagnose --json --mark (read-only)"),
                                   ("bake_internal", "Bake (internal)", "fymesher bake (native internal baker)"),
                                   ("bake_reference", "Bake (Blender, reference)", "scripts/bake/bake.py (Cycles reference)")])
    wait: bpy.props.BoolProperty(name="Wait", default=False, options={"SKIP_SAVE"},
                                 description="block until done (scripts / background mode)")

    def execute(self, context):
        obj = context.active_object if is_source(context.active_object) else operators._active_mesh(self, context)
        if obj is None:
            return {"CANCELLED"}
        key = key_of(obj, self.box)
        SCHED.run_now(key)
        state, msg, _ = SCHED.status(key)
        if state == "error":
            self.report({"ERROR"}, msg)
            return {"CANCELLED"}
        if self.wait:
            pump(float(_pref("timeout_s", 900)) + 60)
            state, msg, _ = SCHED.status(key)
            self.report({"ERROR"} if state == "error" else {"INFO"}, f"fymesher {self.box}: {msg}")
            return {"CANCELLED"} if state == "error" else {"FINISHED"}
        ensure_timer()
        self.report({"INFO"}, f"fymesher {self.box}: started")
        return {"FINISHED"}


class FYM_OT_mesh_cancel(bpy.types.Operator):
    """Cancel the running job of this box: SIGTERM to its process group (the CLI stops at its next checkpoint, removes
    its partial outputs, exits 130); press again to kill it 3 s after the first press. Nothing is imported, the temp
    files are removed (also Esc)"""

    bl_idname = "fymesher.mesh_cancel"
    bl_label = "Cancel"

    key: bpy.props.StringProperty()

    def execute(self, context):
        SCHED.request_cancel(self.key)
        ensure_timer()
        return {"FINISHED"}


class FYM_OT_use_file(bpy.types.Operator):
    """Mesh from FILE: work on a .glb / .gltf / .obj / .ply on disk without loading it into Blender (no export: the CLI
    reads the file). Makes an Empty named after the file that holds the settings; results are imported next to it"""

    bl_idname = "fymesher.use_file"
    bl_label = "Mesh from FILE"
    bl_options = {"REGISTER", "UNDO"}

    filepath: bpy.props.StringProperty(subtype="FILE_PATH")
    filter_glob: bpy.props.StringProperty(default="*.glb;*.gltf;*.obj;*.ply", options={"HIDDEN"})

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        path = bpy.path.abspath(self.filepath)
        if not os.path.isfile(path) or Path(path).suffix.lower() not in meshing.MESH_FILE_EXTS:
            self.report({"ERROR"}, f"not a mesh file ({', '.join(meshing.MESH_FILE_EXTS)}): {path}")
            return {"CANCELLED"}
        faces, how = meshing.mesh_file_faces(path)
        ob = bpy.data.objects.new(Path(path).stem, None)
        ob.empty_display_type = "CUBE"
        context.scene.collection.objects.link(ob)
        ob["fymesher_file"] = path
        ob["fymesher_file_faces"] = int(faces) if faces else -1
        ob["fymesher_file_faces_how"] = how
        for o in context.view_layer.objects:
            o.select_set(False)
        ob.select_set(True)
        context.view_layer.objects.active = ob
        self.report({"INFO"}, f"{ob.name}: {path} ({faces:,} faces, {how})" if faces else f"{ob.name}: {path} ({how})")
        return {"FINISHED"}


class FYM_OT_diagnose(bpy.types.Operator):
    """Diagnose (read-only): `fymesher diagnose --json --mark`; shows watertight yes / no, each finding with its count
    and the cleanup command it names, and overlays the defect neighbourhoods as '<name>_defects' (one object and
    material per defect class, toggles in the panel)"""

    bl_idname = "fymesher.diagnose"
    bl_label = "Diagnose"

    wait: bpy.props.BoolProperty(default=False, options={"SKIP_SAVE"})

    def execute(self, context):
        return bpy.ops.fymesher.mesh_run(box="diagnose", wait=self.wait)


class FYM_OT_bake_internal(bpy.types.Operator):
    """Bake high-detail surface maps onto the active UV-unwrapped low mesh with `fymesher bake` (CPU or vendor-neutral
    wgpu GPU stage) and load them into a Principled BSDF material"""

    bl_idname = "fymesher.bake_internal"
    bl_label = "Bake (internal)"

    wait: bpy.props.BoolProperty(default=False, options={"SKIP_SAVE"})

    def execute(self, context):
        return bpy.ops.fymesher.mesh_run(box="bake_internal", wait=self.wait)


class FYM_OT_bake_reference(bpy.types.Operator):
    """Bake high-detail surface maps onto the active UV-unwrapped low mesh with `scripts/bake/bake.py` (headless Blender
    Cycles reference) and load them into a Principled BSDF material"""

    bl_idname = "fymesher.bake_reference"
    bl_label = "Bake (Blender, reference)"

    wait: bpy.props.BoolProperty(default=False, options={"SKIP_SAVE"})

    def execute(self, context):
        return bpy.ops.fymesher.mesh_run(box="bake_reference", wait=self.wait)


def _source_of(obj):
    if obj is None:
        return None
    return bpy.data.objects.get(obj["fymesher_source"]) if "fymesher_source" in obj else obj


def results_of(src):
    return [o for o in bpy.data.objects if o.get("fymesher_source") == src.name]


class FYM_OT_side_by_side(bpy.types.Operator):
    """Line the results of the active object (or of the active result's source) up along +X, each offset by the
    bounding width of the one before (plus 10 %)"""

    bl_idname = "fymesher.side_by_side"
    bl_label = "Side by side"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        src = _source_of(context.active_object)
        if src is None:
            self.report({"ERROR"}, "select a mesh")
            return {"CANCELLED"}
        objs = sorted(results_of(src), key=lambda o: o.name)

        def x_extent(o):
            xs = [(o.matrix_world @ __import__("mathutils").Vector(c)).x for c in o.bound_box]
            return min(xs), max(xs)

        lo, hi = x_extent(src)
        x = hi + 0.1 * max(hi - lo, 1e-3)
        for o in objs:
            a, b = x_extent(o)
            o.location.x += x - a
            context.view_layer.update()
            x += (b - a) * 1.1 + 1e-3
        self.report({"INFO"}, f"{len(objs)} results placed along +X")
        return {"FINISHED"}


class FYM_OT_select_source(bpy.types.Operator):
    """Select and activate the source object of the active result"""

    bl_idname = "fymesher.select_source"
    bl_label = "Select source"

    def execute(self, context):
        src = _source_of(context.active_object)
        if src is None:
            self.report({"ERROR"}, "the active object is not a fymesher result")
            return {"CANCELLED"}
        for o in context.view_layer.objects:
            o.select_set(o is src)
        context.view_layer.objects.active = src
        return {"FINISHED"}


# ---------------------------------------------------------------------------------------------------------------------
# panel


def _box_props(col, s, box, obj):
    if box == "lod":
        col.prop(s, "lod_levels")
        col.prop(s, "lod_route")
        col.prop(s, "source")
    elif box == "quad":
        col.prop(s, "quad_faces")
        col.prop(s, "quad_solver")
        if s.quad_solver == "quadriflow":
            caps = CHECK["caps"]
            ok, why = meshing.quadriflow_status(caps) if caps else (False, "press Check (top of the panel)")
            if not ok:
                col.label(text=why[:90], icon="ERROR")
        else:
            col.prop(s, "quad_mode")
            row = col.row()
            row.prop(s, "quad_guides")
            row.label(text="guides: " + ("yes" if obj.get(operators.PROP) else "none drawn"))
    elif box == "voxel":
        col.prop(s, "voxel_faces")
    elif box == "decimate":
        row = col.row()
        row.prop(s, "dec_use_ratio")
        row.prop(s, "dec_ratio" if s.dec_use_ratio else "dec_target")
        col.prop(s, "dec_keep_uvs")
        if obj.type == "MESH" and obj.data.attributes.get("fym_protect") is not None:
            col.prop(s, "dec_protect")
            _wrap(col, safety.UV_PROTECT_NOTE, icon="INFO")
        row = col.row()
        row.enabled = not s.dec_keep_uvs
        row.prop(s, "dec_allow_volume_loss")
        floor = obj.get("fymesher_keep_uv_floor_decimate")
        if floor:
            _wrap(col, str(floor), icon="INFO")
    elif box == "clean":
        col.prop(s, "clean_fill")
        _wrap(col, meshing.FILL_TIPS[s.clean_fill], width=90)
        col.prop(s, "clean_keep_closed")
        col.prop(s, "clean_close")
        col.prop(s, "inner_parts")
    elif box == "uv":
        col.prop(s, "uv_set")
        row = col.row()
        row.prop(s, "uv_texture_size")
        row.prop(s, "uv_margin")
    elif box == "consolidate":
        col.prop(s, "cons_variant")
        if s.cons_variant == "QUAD":
            col.prop(s, "cons_budget")
    elif box == "fsearch":
        ok, why = commands.function_search_status()
        col.prop(s, "fs_levels")
        col.prop(s, "fs_split")
        if not ok:
            col.label(text=why[:90], icon="ERROR")
    elif box == "router":
        col.prop(s, "router_purpose")
        col.prop(s, "router_budget")
        col.prop(s, "router_quads")
        col.prop(s, "router_generated", expand=True)
        col.prop(s, "inner_parts")
        col.prop(s, "source")
        if s.inner_parts != "TARGET" and not meshing.route_supports_inner_parts(commands.repo_root()):
            _wrap(col, "Inner parts needs a route.py with --inner-parts (FYM-K1): not in this checkout", icon="ERROR")
        if s.router_generated != "OFF" and not meshing.route_supports_consolidate(commands.repo_root()):
            _wrap(col, "needs a route.py with --consolidate (FYM-R5): not in this checkout", icon="ERROR")
        elif s.router_generated == "ON" and not meshing.route_supports_consolidate_on(commands.repo_root()):
            _wrap(col, "On needs a route.py with --consolidate on (FYM-R6): not in this checkout", icon="ERROR")
    if box in meshing.PREPASS_BOXES and not (box == "quad" and s.quad_solver == "quadriflow"):
        col.prop(s, f"{box}_prepass")
        mode = getattr(s, f"{box}_prepass")
        if mode != "off":
            cli = mesh_bridge.find_cli()
            why = meshing.prepass_problem(box, mode, keep_uvs=(box == "decimate" and s.dec_keep_uvs),
                                          cli_supports=meshing.cli_has_flag(cli, box, "--prepass"))
            _wrap(col, why or meshing.PREPASS_WARN[box], icon="ERROR" if why else "INFO")
            if mode == "auto":
                col.label(text=meshing.PREPASS_AUTO_NOTE)


def _wrap(col, text, width=90, icon="NONE", lines=4):
    text = str(text)
    for i in range(0, min(len(text), width * lines), width):
        col.label(text=text[i:i + width], icon=icon if i == 0 else "NONE")


def _progress(col, key):
    v = SCHED.view(key)
    if v is None:
        return
    if hasattr(col, "progress"):
        col.progress(factor=v["factor"], type="BAR", text=f"{100 * v['factor']:.0f} %")
    _wrap(col, v["text"], icon="SORTTIME")
    if v["no_signal"]:
        _wrap(col, f"no signal for {v['silent_s']:.0f} s (the CLI sends a heartbeat every second): stalled or "
                   "gone; Cancel stops it", icon="ERROR")


def _notes(col, raw):
    """FYM-FIX322 T3: every note and warning of the run, in full."""
    try:
        notes = json.loads(raw or "[]")
    except (TypeError, ValueError):
        return
    for note in notes:
        _wrap(col, note, icon="INFO", lines=12)


def _status(col, obj, box):
    key = key_of(obj, box)
    state, msg, el = SCHED.status(key)
    if state in ("running", "cancelling"):
        _progress(col, key)
        row = col.row()
        if state == "cancelling":
            row.label(text=msg, icon="CANCEL")
            row.operator("fymesher.mesh_cancel", text="Kill", icon="X").key = key
        else:
            row.operator("fymesher.mesh_cancel", text="Cancel (Esc)", icon="CANCEL").key = key
    elif state == "waiting":
        row = col.row()
        row.label(text=msg, icon="SORTTIME")
        row.operator("fymesher.mesh_cancel", text="Cancel", icon="CANCEL").key = key
    elif state in ("error", "cancelled"):
        _wrap(col, msg, icon="ERROR" if state == "error" else "CANCEL", lines=3)
    line = obj.get(f"fymesher_result_{box}")
    if state not in ("running", "waiting", "cancelling"):
        if line:
            _wrap(col, str(line), icon=safety.result_icon(str(line)), lines=4)
        _notes(col, obj.get(f"fymesher_notes_{box}"))


def _diagnose_box(lay, obj):
    s = obj.fymesher_mesh
    b = lay.box()
    head = b.row(align=True)
    head.label(text="Diagnose (read-only)", icon="VIEWZOOM")
    head.operator("fymesher.diagnose", text="Diagnose", icon="PLAY")
    row = b.row()
    row.prop(s, "diag_self_intersections")
    row.prop(s, "diag_visibility")
    col = b.column()
    _status(col, obj, "diagnose")
    state = SCHED.status(key_of(obj, "diagnose"))[0]
    raw = obj.get("fymesher_diagnose")
    if raw and state not in ("running", "cancelling"):
        try:
            summ = json.loads(raw)
        except ValueError:
            summ = None
        for ln in (summ or {}).get("lines", [])[1:12]:
            _wrap(col, ln, width=100, lines=2)
        defects = sorted(defect_objects(obj.name), key=lambda o: o.name)
        cls = [o for o in defects if o.get("fymesher_defect_class")]
        if cls:
            grid = col.grid_flow(columns=2, even_columns=True)
            for o in cls:
                grid.prop(o, "hide_viewport", invert_checkbox=True, toggle=True,
                          text=f"{o['fymesher_defect_class']} ({int(o.get('fymesher_defect_faces', 0)):,})")


def _bake_box(lay, obj):
    s = obj.fymesher_mesh
    b = lay.box()
    head = b.row(align=True)
    head.prop(s, "show_bake", text="Bake maps (high -> low UVs)",
              icon="TRIA_DOWN" if s.show_bake else "TRIA_RIGHT", emboss=False)
    if s.show_bake:
        col = b.column()
        col.prop(s, "bake_high")
        col.prop(s, "bake_high_file")
        col.prop(s, "bake_uv_set")
        col.prop(s, "bake_dir")
        try:
            _wrap(col, f"maps go to {_bake_base(obj)}")
        except RuntimeError as exc:
            _wrap(col, str(exc), icon="ERROR")
        row = col.row()
        row.prop(s, "bake_size")
        row.prop(s, "bake_margin", text="Margin (px, -1 = engine default)")
        col.prop(s, "bake_maps")
        row = col.row()
        row.prop(s, "bake_cage")
        row.prop(s, "bake_rays")
        row = col.row()
        row.prop(s, "bake_normal_y")
        row.prop(s, "bake_backend")
        row = col.row()
        row.prop(s, "bake_orm")
        row.prop(s, "bake_match_by_name")
        row.prop(s, "bake_udim")
    btns = b.row(align=True)
    btns.operator("fymesher.bake_internal", text="Bake (internal)", icon="RENDER_STILL")
    btns.operator("fymesher.bake_reference", text="Bake (Blender, reference)", icon="BLENDER")
    scol = b.column()
    _status(scol, obj, "bake_internal")
    _status(scol, obj, "bake_reference")


def _source_box(lay, obj, context):
    s = obj.fymesher_mesh
    f = source_file(obj)
    if f:
        n = obj.get("fymesher_file_faces", -1)
        lay.label(text=f"FILE {os.path.basename(f)}: " + (f"{int(n):,} faces" if n and n > 0 else "faces unknown")
                  + f" ({obj.get('fymesher_file_faces_how', '')})"[:60], icon="FILE")
    else:
        lay.label(text=f"{obj.name}: {len(obj.data.polygons):,} faces")
        if EXPORT_TIMES:
            e = EXPORT_TIMES[-1]
            lay.label(text=f"last export to the CLI: {e['faces']:,} faces in {e['seconds']:.1f} s ({e['kind']}); "
                           "big meshes: Mesh from FILE", icon="INFO")
    b = lay.box()
    row = b.row()
    row.prop(s, "import_reduced")
    if s.import_reduced or f:
        row.prop(s, "preview_faces")
        b.prop(s, "out_dir")
        b.label(text=f"full results go to {out_dir_for(obj)}"[:100])


class FYM_PT_mesh(bpy.types.Panel):
    bl_label = "Mesh"
    bl_idname = "FYM_PT_mesh"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "fymesher"
    bl_order = 0

    def draw(self, context):
        lay = self.layout
        obj = context.active_object
        row = lay.row(align=True)
        row.operator("fymesher.check_setup", icon="CHECKMARK")
        caps = CHECK["caps"]
        row.label(text=(caps["version"] if caps and caps.get("ok") else "not checked" if caps is None
                        else "CLI not found"))
        lay.operator("fymesher.use_file", icon="FILE_FOLDER")
        if not is_source(obj):
            lay.label(text="select a mesh, or Mesh from FILE")
            return
        if "fymesher_source" in obj:
            _wrap(lay, f"result of {obj['fymesher_source']}: {obj.get('fymesher_result_line', '')}", width=100,
                  lines=2)
            _notes(lay, obj.get("fymesher_notes"))
            if obj.get("fymesher_full_result"):
                _wrap(lay, f"full result: {obj['fymesher_full_result']}", width=100, lines=2)
        row = lay.row(align=True)
        row.operator("fymesher.side_by_side", icon="ARROW_LEFTRIGHT")
        row.prop(context.scene, "fymesher_wire", text="Wire", toggle=True)
        row.operator("fymesher.select_source", text="Source", icon="RESTRICT_SELECT_OFF")
        s = obj.fymesher_mesh
        lay.prop(s, "allow_open")
        _source_box(lay, obj, context)
        _diagnose_box(lay, obj)
        _bake_box(lay, obj)
        for box in meshing.BOXES:
            if source_file(obj) and box == "fsearch":
                continue
            b = lay.box()
            head = b.row(align=True)
            show = getattr(s, f"show_{box}")
            head.prop(s, f"show_{box}", text=meshing.BOX_LABELS[box], icon="TRIA_DOWN" if show else "TRIA_RIGHT",
                      emboss=False)
            head.prop(s, LIVE_PROPS[box], text="Live", toggle=True, icon="REC")
            op = head.operator("fymesher.mesh_run", text="Run", icon="PLAY")
            op.box = box
            if box == "consolidate":
                _wrap(b.column(), safety.CONSOLIDATE_WARNING, icon="ERROR")
            if show:
                _box_props(b.column(), s, box, obj)
            _status(b.column(), obj, box)


# ---------------------------------------------------------------------------------------------------------------------
# registration


_classes = (FymAddonPreferences, FYM_OT_check_setup, FymMeshSettings, FYM_OT_mesh_run, FYM_OT_mesh_cancel,
            FYM_OT_use_file, FYM_OT_diagnose, FYM_OT_bake_internal, FYM_OT_bake_reference,
            FYM_OT_watch_jobs, FYM_OT_side_by_side, FYM_OT_select_source, FYM_PT_mesh)
_ATEXIT = []


def register():
    for c in _classes:
        bpy.utils.register_class(c)
    bpy.types.Object.fymesher_mesh = bpy.props.PointerProperty(type=FymMeshSettings)
    bpy.types.Scene.fymesher_wire = bpy.props.BoolProperty(name="Wire on results", default=False, update=on_wire)
    bpy.types.STATUSBAR_HT_header.append(_statusbar_draw)
    if _on_load_pre not in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.append(_on_load_pre)
    if not _ATEXIT:
        import atexit

        atexit.register(_at_exit)
        _ATEXIT.append(True)
    apply_env()


def unregister():
    SCHED.cancel_all()
    try:
        bpy.types.STATUSBAR_HT_header.remove(_statusbar_draw)
    except (ValueError, AttributeError):
        pass
    if _on_load_pre in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(_on_load_pre)
    if bpy.app.timers.is_registered(_timer):
        bpy.app.timers.unregister(_timer)
    FYM_OT_watch_jobs._running = False
    for owner, attr in ((bpy.types.Scene, "fymesher_wire"), (bpy.types.Object, "fymesher_mesh")):
        try:
            delattr(owner, attr)
        except AttributeError:
            pass
    for c in reversed(_classes):
        bpy.utils.unregister_class(c)
