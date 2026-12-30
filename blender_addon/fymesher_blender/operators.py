"""Blender operators (M4). Only imported inside Blender. Verified headless in Blender 5.3 (tests/blender/).

Guides being drawn live on the mesh object as JSON (custom property "fymesher_guides", object space). Poles are empties
parented to the mesh (custom property "fymesher_pole_valence"); density is the vertex group "fymesher_density"; symmetry,
the density scale and the preview budget sit in `Object.fymesher` (FymSettings). `build_guides(obj)` assembles the full
guide file from all of them (docs/API.md §guides).
"""

import hashlib
import json
import os
import shutil
import tempfile

import bmesh
import bpy
import numpy as np
from bpy_extras import view3d_utils
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import intersect_point_line

from . import commands, guides_io, mesh_bridge

PROP = "fymesher_guides"
POLE = "fymesher_pole_valence"
DENSITY_GROUP = "fymesher_density"

SNAP_ITEMS = [("SURFACE", "Surface", "closest point on the surface"),
              ("VERTEX", "Vertex", "the nearest vertex of the hit face within the snap radius, else the surface"),
              ("EDGE", "Edge", "the nearest point on an edge of the hit face within the snap radius, else the surface")]
KIND_ITEMS = [("flow", "Flow", "edge flow follows the stroke"), ("feature", "Feature", "a crease the mesh keeps"),
              ("seam", "Seam", "UV seam suggestion")]
KEEP_ITEMS = [("exact", "Exact", "the loop must exist in the output"), ("soft", "Soft", "field alignment only")]


# ---------------------------------------------------------------------------------------------------------------------
# helpers

def _mesh_arrays(obj):
    me = obj.data
    me.calc_loop_triangles()
    v = np.empty(len(me.vertices) * 3, dtype=np.float64)
    me.vertices.foreach_get("co", v)
    f = np.empty(len(me.loop_triangles) * 3, dtype=np.int64)
    me.loop_triangles.foreach_get("vertices", f)
    return v.reshape(-1, 3), f.reshape(-1, 3)


def _new_object(name, v, f):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(x) for x in v], [], [list(x) for x in f])
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    return ob


def object_bvh(obj):
    """BVH of the mesh in object space (the base mesh, no modifiers)."""
    me = obj.data
    return BVHTree.FromPolygons([v.co.copy() for v in me.vertices], [tuple(p.vertices) for p in me.polygons])


def snap_point(obj, bvh, co, mode="SURFACE", radius=0.0):
    """Snap an object-space point onto the mesh: the closest surface point, or the nearest vertex / edge point of the
    face found within `radius` of it."""
    loc, _n, idx, _d = bvh.find_nearest(Vector(co))
    if loc is None:
        return Vector(co)
    if mode == "SURFACE" or idx is None:
        return loc
    me = obj.data
    poly = me.polygons[idx]
    best, bd = None, radius
    if mode == "VERTEX":
        for vi in poly.vertices:
            p = me.vertices[vi].co
            d = (p - loc).length
            if d <= bd:
                best, bd = p.copy(), d
    elif mode == "EDGE":
        for a, b in poly.edge_keys:
            pa, pb = me.vertices[a].co, me.vertices[b].co
            q, t = intersect_point_line(loc, pa, pb)
            q = pa.lerp(pb, min(1.0, max(0.0, t)))
            d = (q - loc).length
            if d <= bd:
                best, bd = q, d
    return best if best is not None else loc


def get_guides(obj):
    return guides_io.loads(obj.get(PROP, ""))


def set_guides(obj, g):
    obj[PROP] = guides_io.dumps(g)


def collect_poles(obj):
    """(object-space position, valence) of the pole empties parented to `obj`."""
    inv = obj.matrix_world.inverted()
    return [(tuple(inv @ c.matrix_world.translation), int(c[POLE])) for c in obj.children if POLE in c]


def collect_density(obj, scale):
    vg = obj.vertex_groups.get(DENSITY_GROUP)
    if vg is None:
        return []
    pos, w = [], []
    for v in obj.data.vertices:
        pos.append(tuple(v.co))
        w.append(next((g.weight for g in v.groups if g.group == vg.index), 0.0))
    radius = obj.fymesher.density_radius if obj.fymesher.density_radius > 0 else None
    return guides_io.density_from_weights(pos, w, edge_scale_at_full=scale, radius=radius)


def build_guides(obj):
    """The full guide file of `obj` (strokes + loops + poles + density + symmetry)."""
    s = obj.fymesher
    axis = None if s.symmetry == "NONE" else s.symmetry.lower()
    return guides_io.with_poles_density_symmetry(get_guides(obj), poles=collect_poles(obj),
                                                 density=collect_density(obj, s.density_scale), symmetry_axis=axis,
                                                 offset=s.symmetry_offset)


def store_stroke(obj, pts, kind="flow", closed=False, weight=1.0, as_loop=False, keep="exact", extra_loops=0):
    g = get_guides(obj)
    if as_loop:
        sid = guides_io.add_loop(g, pts, keep=keep, extra_loops=extra_loops)
    else:
        sid = guides_io.add_stroke(g, kind, pts, closed=closed, weight=weight)
    set_guides(obj, g)
    return sid


def fymesher_exe():
    return os.environ.get("FYMESHER_BIN") or shutil.which("fymesher")


def walk_edge_loop(bm, e0):
    """The edge loop through edge `e0` (bmesh): across valence-4 vertices, the edge that shares no face with the
    incoming one. Returns (ordered BMVerts, closed)."""
    def step(e, v):
        if len(v.link_edges) != 4:
            return None
        faces = set(e.link_faces)
        nxt = [x for x in v.link_edges if x is not e and not (set(x.link_faces) & faces)]
        return nxt[0] if len(nxt) == 1 else None

    a, b = e0.verts
    fwd = [a, b]
    e, v = e0, b
    closed = False
    while True:
        n = step(e, v)
        if n is None:
            break
        w = n.other_vert(v)
        if n is e0 or w is fwd[0]:
            closed = w is fwd[0]
            break
        if w in fwd:
            break
        fwd.append(w)
        e, v = n, w
    if closed:
        return fwd, True
    back = []
    e, v = e0, a
    while True:
        n = step(e, v)
        if n is None:
            break
        w = n.other_vert(v)
        if w in fwd or w in back:
            break
        back.append(w)
        e, v = n, w
    return list(reversed(back)) + fwd, False


def run_preview(obj, budget, mode="quad-dominant", allow_open=False):
    """Low-budget preview through the fymesher CLI: the mesh (object space) and its guides go to a temp folder, the
    LOD0 quads come back as `<name>_fym_preview`. Returns (preview object, summary dict). Exit 3 (a closed input gave
    an open output) raises commands.WatertightError unless `allow_open` (`--allow-open`)."""
    exe = fymesher_exe()
    if not exe:
        raise RuntimeError("the fymesher CLI was not found (set FYMESHER_BIN or put fymesher on PATH)")
    v, f = _mesh_arrays(obj)
    d = tempfile.mkdtemp(prefix="fym_preview_", dir=bpy.app.tempdir or None)
    try:
        return _run_preview_in(d, exe, obj, v, f, budget, mode, allow_open)
    except BaseException:
        # a failed preview (CLI error, missing output, bad JSON) must not leave its temp folder behind; on success the
        # folder stays because summary["dir"] points at it
        shutil.rmtree(d, ignore_errors=True)
        raise


def _run_preview_in(d, exe, obj, v, f, budget, mode, allow_open):
    src, gp, out = os.path.join(d, "in.obj"), os.path.join(d, "guides.json"), os.path.join(d, "out")
    guides_io.write_obj(src, v.tolist(), f.tolist())
    with open(gp, "w") as fh:
        fh.write(guides_io.dumps(build_guides(obj)))
    cmd = [exe, "quad", src, "-o", out, "--budgets", str(int(budget)), "--mode", mode, "--guides", gp]
    if allow_open:
        cmd.append("--allow-open")
    doc, _res = commands.run_checked(cmd, timeout_s=300)
    vs, fs = guides_io.read_poly_obj(os.path.join(out, "lod0_quads_v01.obj"))
    name = obj.name + "_fym_preview"
    old = bpy.data.objects.get(name)
    if old is not None:
        bpy.data.objects.remove(old, do_unlink=True)
    ob = _new_object(name, vs, fs)
    ob.matrix_world = obj.matrix_world.copy()
    wt = commands.watertight_of(doc)
    summary = {"dir": d, "faces": len(fs), "quads": sum(1 for x in fs if len(x) == 4),
               "watertight": commands.watertight_summary(wt)}
    ob["fymesher_watertight"] = json.dumps(wt or {}, sort_keys=True)
    ob["fymesher_watertight_summary"] = summary["watertight"]
    cp = os.path.join(out, "lod0_guides_check_v01.json")
    if os.path.exists(cp):
        with open(cp) as fh:
            c = json.load(fh)
        summary["exact_loops_all_exist"] = c.get("exact_loops_all_exist")
        summary["flow_mean_deg"] = c.get("flow_mean_deg")
        summary["mirror_identical"] = (c.get("mirror") or {}).get("identical")
    ob["fymesher_check"] = json.dumps(summary)
    return ob, summary


def preview_key(obj):
    s = obj.fymesher
    h = hashlib.sha1(guides_io.dumps(build_guides(obj)).encode())
    h.update(f"{s.preview_budget}|{len(obj.data.vertices)}".encode())
    return h.hexdigest()


def _live_tick():
    """Live preview: re-run the preview of every object whose `fymesher.live` is on when its guides changed."""
    for name in [o.name for o in bpy.data.objects]:
        obj = bpy.data.objects.get(name)  # a preview run replaces objects: look each one up by name
        if obj is None or obj.type != "MESH" or name.endswith("_fym_preview") or not obj.fymesher.live:
            continue
        k = preview_key(obj)
        if obj.get("fymesher_preview_key") != k:
            obj["fymesher_preview_key"] = k
            try:
                run_preview(obj, obj.fymesher.preview_budget)
            except Exception as e:  # noqa: BLE001 - shown on the object, the timer keeps running
                obj["fymesher_preview_error"] = str(e)[-500:]
    return 1.0


# ---------------------------------------------------------------------------------------------------------------------
# settings

class FymSettings(bpy.types.PropertyGroup):
    symmetry: bpy.props.EnumProperty(name="Symmetry", items=[("NONE", "None", ""), ("X", "X", ""), ("Y", "Y", ""),
                                                             ("Z", "Z", "")], default="NONE")
    symmetry_offset: bpy.props.FloatProperty(name="Plane offset", default=0.0)
    density_scale: bpy.props.FloatProperty(name="Density scale at full weight", default=0.5, min=0.05, max=4.0)
    density_radius: bpy.props.FloatProperty(name="Density cluster radius (0 = auto)", default=0.0, min=0.0)
    preview_budget: bpy.props.IntProperty(name="Preview budget (triangles)", default=400, min=16)
    live: bpy.props.BoolProperty(name="Live preview", default=False)
    snap: bpy.props.EnumProperty(name="Snap", items=SNAP_ITEMS, default="SURFACE")
    snap_radius: bpy.props.FloatProperty(name="Snap radius", default=0.02, min=0.0)
    kind: bpy.props.EnumProperty(name="Stroke kind", items=KIND_ITEMS, default="flow")


# ---------------------------------------------------------------------------------------------------------------------
# operators

def _active_mesh(op, context):
    obj = context.active_object
    if obj is None or obj.type != "MESH":
        op.report({"ERROR"}, "select a mesh")
        return None
    return obj


class FYM_OT_remesh(bpy.types.Operator):
    """Remesh the active mesh with fymesher (isotropic triangles)"""

    bl_idname = "fymesher.remesh"
    bl_label = "fymesher Remesh"
    bl_options = {"REGISTER", "UNDO"}

    target_faces: bpy.props.IntProperty(name="Target faces", default=3200, min=16)
    feature_angle: bpy.props.FloatProperty(name="Feature angle", default=35.0, min=1.0, max=180.0)
    allow_open: bpy.props.BoolProperty(name="Allow open", default=False,
                                       description="accept an open result of a closed input (--allow-open; CLI path)")

    def execute(self, context):
        obj = _active_mesh(self, context)
        if obj is None:
            return {"CANCELLED"}
        v, f = _mesh_arrays(obj)
        guides = guides_io.dumps(build_guides(obj)) if obj.get(PROP) else None
        wt = None
        try:
            import fymesher  # in-process path (a wheel built for Blender's Python)

            area = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1).sum()
            edge = float(np.sqrt(4 * area / (np.sqrt(3) * self.target_faces)))
            nv, nf, stats = fymesher.remesh_isotropic(v, f, edge, 10, self.feature_angle, guides)
        except ImportError:
            exe = fymesher_exe()
            if not exe:
                self.report({"ERROR"}, "neither the fymesher module nor the fymesher CLI was found")
                return {"CANCELLED"}
            with tempfile.TemporaryDirectory() as d:
                src, dst = os.path.join(d, "in.obj"), os.path.join(d, "out.obj")
                guides_io.write_obj(src, v.tolist(), f.tolist())
                cmd = [exe, "remesh", src, "-o", dst, "--target-faces", str(self.target_faces),
                       "--feature-angle", str(self.feature_angle)]
                if guides:
                    gp = os.path.join(d, "guides.json")
                    with open(gp, "w") as fh:
                        fh.write(guides)
                    cmd += ["--guides", gp]
                if self.allow_open:
                    cmd.append("--allow-open")
                try:
                    doc, res = commands.run_checked(cmd, timeout_s=300)
                except RuntimeError as e:  # exit 3 (commands.WatertightError) included: nothing is imported
                    self.report({"ERROR"}, str(e))
                    return {"CANCELLED"}
                stats = res.stdout
                wt = commands.watertight_of(doc)
                vv, ff = guides_io.read_poly_obj(dst)
                nv, nf = np.array(vv), np.array(ff)
        out = _new_object(obj.name + "_fym", nv, nf)
        out.matrix_world = obj.matrix_world
        out["fymesher_stats"] = stats if isinstance(stats, str) else json.dumps(stats)
        if wt is not None:
            out["fymesher_watertight"] = json.dumps(wt, sort_keys=True)
        out["fymesher_watertight_summary"] = commands.watertight_summary(wt) if wt else "not checked (in-process path)"
        self.report({"INFO"}, f"fymesher: {len(nf)} faces; {out['fymesher_watertight_summary']}")
        return {"FINISHED"}


class FYM_OT_strokes_to_guides(bpy.types.Operator):
    """Add the scene's annotation strokes as guide strokes (kind from the layer name: flow / feature / seam), snapped
    onto the active mesh"""

    bl_idname = "fymesher.strokes_to_guides"
    bl_label = "Annotations -> Guides"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        obj = _active_mesh(self, context)
        if obj is None:
            return {"CANCELLED"}
        # Blender 4.3+ / 5.x: scene.annotation; older: scene.grease_pencil
        ann = getattr(context.scene, "annotation", None) or getattr(context.scene, "grease_pencil", None)
        if ann is None:
            self.report({"ERROR"}, "the scene has no annotations")
            return {"CANCELLED"}
        inv = obj.matrix_world.inverted()
        bvh = object_bvh(obj)
        s = obj.fymesher
        n = 0
        for layer in ann.layers:
            kind = layer.info if layer.info in guides_io.KINDS else "flow"
            # no active frame in a background run (no frame change happened): the layer's last frame
            frame = layer.active_frame or (layer.frames[-1] if len(layer.frames) else None)
            if frame is None:
                continue
            for st in frame.strokes:
                pts = [tuple(snap_point(obj, bvh, inv @ p.co, s.snap, s.snap_radius)) for p in st.points]
                if len(guides_io.dedup_points(pts)) >= 2:
                    store_stroke(obj, pts, kind=kind)
                    n += 1
        self.report({"INFO"}, f"fymesher: {n} strokes stored on {obj.name}")
        return {"FINISHED"}


class FYM_OT_add_stroke(bpy.types.Operator):
    """Add a guide stroke (or loop) from object-space points, snapped onto the active mesh (scripts; the draw tool
    uses the same path)"""

    bl_idname = "fymesher.add_stroke"
    bl_label = "Add Guide Stroke"
    bl_options = {"REGISTER", "UNDO"}

    points_json: bpy.props.StringProperty(name="Points (JSON, object space)")
    kind: bpy.props.EnumProperty(name="Kind", items=KIND_ITEMS, default="flow")
    snap: bpy.props.EnumProperty(name="Snap", items=SNAP_ITEMS, default="SURFACE")
    snap_radius: bpy.props.FloatProperty(name="Snap radius", default=0.02, min=0.0)
    closed: bpy.props.BoolProperty(name="Closed", default=False)
    weight: bpy.props.FloatProperty(name="Weight", default=1.0, min=0.0)
    as_loop: bpy.props.BoolProperty(name="As edge loop", default=False)
    keep: bpy.props.EnumProperty(name="Keep", items=KEEP_ITEMS, default="exact")
    extra_loops: bpy.props.IntProperty(name="Extra loops", default=0, min=0, max=8)

    def execute(self, context):
        obj = _active_mesh(self, context)
        if obj is None:
            return {"CANCELLED"}
        bvh = object_bvh(obj)
        pts = [tuple(snap_point(obj, bvh, p, self.snap, self.snap_radius)) for p in json.loads(self.points_json)]
        try:
            sid = store_stroke(obj, pts, kind=self.kind, closed=self.closed, weight=self.weight, as_loop=self.as_loop,
                               keep=self.keep, extra_loops=self.extra_loops)
        except ValueError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        self.report({"INFO"}, f"fymesher: {sid} added")
        return {"FINISHED"}


class FYM_OT_draw_stroke(bpy.types.Operator):
    """Draw a guide stroke on the surface (drag with the left mouse; snapping from the object's fymesher settings;
    Esc / right mouse cancels)"""

    bl_idname = "fymesher.draw_stroke"
    bl_label = "Draw Guide Stroke"
    bl_options = {"REGISTER", "UNDO"}

    as_loop: bpy.props.BoolProperty(name="As edge loop", default=False)
    keep: bpy.props.EnumProperty(name="Keep", items=KEEP_ITEMS, default="exact")
    closed: bpy.props.BoolProperty(name="Closed", default=False)

    def invoke(self, context, event):
        obj = _active_mesh(self, context)
        if obj is None or context.area is None or context.area.type != "VIEW_3D":
            self.report({"ERROR"}, "run in a 3D viewport with a mesh active")
            return {"CANCELLED"}
        self.obj, self.bvh, self.pts, self.drawing = obj, object_bvh(obj), [], False
        self.inv = obj.matrix_world.inverted()
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def _hit(self, context, event):
        region, rv3d = context.region, context.region_data
        coord = (event.mouse_region_x, event.mouse_region_y)
        o = self.inv @ view3d_utils.region_2d_to_origin_3d(region, rv3d, coord)
        d = (self.inv.to_3x3() @ view3d_utils.region_2d_to_vector_3d(region, rv3d, coord)).normalized()
        loc, _n, _i, _dist = self.bvh.ray_cast(o, d)
        if loc is None:
            return None
        s = self.obj.fymesher
        return snap_point(self.obj, self.bvh, loc, s.snap, s.snap_radius)

    def modal(self, context, event):
        if event.type in {"ESC", "RIGHTMOUSE"}:
            return {"CANCELLED"}
        if event.type == "LEFTMOUSE" and event.value == "PRESS":
            self.drawing = True
        if self.drawing and event.type in {"MOUSEMOVE", "LEFTMOUSE"}:
            p = self._hit(context, event)
            if p is not None and (not self.pts or (p - self.pts[-1]).length > 1e-4):
                self.pts.append(p)
        if event.type == "LEFTMOUSE" and event.value == "RELEASE" and self.drawing:
            try:
                s = self.obj.fymesher
                sid = store_stroke(self.obj, [tuple(p) for p in self.pts], kind=s.kind, closed=self.closed,
                                   as_loop=self.as_loop, keep=self.keep)
            except ValueError as e:
                self.report({"ERROR"}, str(e))
                return {"CANCELLED"}
            self.report({"INFO"}, f"fymesher: {sid} drawn ({len(self.pts)} points)")
            return {"FINISHED"}
        return {"RUNNING_MODAL"}


class FYM_OT_loop_pick(bpy.types.Operator):
    """Pick an edge loop of the mesh as a guide loop: the loop through the given edge (default: the active / first
    selected edge), or the selected edges as one chain when several are selected"""

    bl_idname = "fymesher.loop_pick"
    bl_label = "Pick Edge Loop"
    bl_options = {"REGISTER", "UNDO"}

    edge_index: bpy.props.IntProperty(name="Edge index (-1 = selection)", default=-1, min=-1)
    keep: bpy.props.EnumProperty(name="Keep", items=KEEP_ITEMS, default="exact")
    extra_loops: bpy.props.IntProperty(name="Extra loops", default=0, min=0, max=8)

    def execute(self, context):
        obj = _active_mesh(self, context)
        if obj is None:
            return {"CANCELLED"}
        edit = obj.mode == "EDIT"
        bm = bmesh.from_edit_mesh(obj.data) if edit else bmesh.new()
        if not edit:
            bm.from_mesh(obj.data)
        bm.edges.ensure_lookup_table()
        sel = [e for e in bm.edges if e.select]
        try:
            if self.edge_index >= 0 or len(sel) == 1:
                e0 = bm.edges[self.edge_index] if self.edge_index >= 0 else sel[0]
                verts, closed = walk_edge_loop(bm, e0)
                pts = [tuple(v.co) for v in verts]
            elif len(sel) > 1:
                chain, closed = guides_io.order_edge_chain([(e.verts[0].index, e.verts[1].index) for e in sel])
                bm.verts.ensure_lookup_table()
                pts = [tuple(bm.verts[i].co) for i in chain]
            else:
                self.report({"ERROR"}, "select an edge (or give edge_index)")
                return {"CANCELLED"}
            if closed:
                sid = store_stroke(obj, pts, as_loop=True, keep=self.keep, extra_loops=self.extra_loops)
            else:
                # an open chain cannot be an edge loop: it becomes a feature stroke (kept as an edge path)
                sid = store_stroke(obj, pts, kind="feature")
        except ValueError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        finally:
            if not edit:
                bm.free()
        self.report({"INFO"}, f"fymesher: {sid} ({len(pts)} points, {'closed' if closed else 'open'})")
        return {"FINISHED"}


class FYM_OT_add_pole(bpy.types.Operator):
    """Add a pole empty (a prescribed singularity of the given valence) at the 3D cursor, parented to the mesh"""

    bl_idname = "fymesher.add_pole"
    bl_label = "Add Pole"
    bl_options = {"REGISTER", "UNDO"}

    valence: bpy.props.IntProperty(name="Valence", default=5, min=3, max=8)

    def execute(self, context):
        obj = _active_mesh(self, context)
        if obj is None:
            return {"CANCELLED"}
        if self.valence == 4:
            self.report({"ERROR"}, "valence 4 is not a pole")
            return {"CANCELLED"}
        e = bpy.data.objects.new(f"fym_pole_v{self.valence}", None)
        e.empty_display_type = "SPHERE"
        e.empty_display_size = max(1e-3, 0.02 * max(obj.dimensions))
        e[POLE] = int(self.valence)
        context.collection.objects.link(e)
        e.parent = obj
        e.matrix_parent_inverse = obj.matrix_world.inverted()
        e.location = context.scene.cursor.location.copy()
        self.report({"INFO"}, f"fymesher: pole (valence {self.valence}) at the cursor")
        return {"FINISHED"}


class FYM_OT_density_group(bpy.types.Operator):
    """Create (or select) the density vertex group and switch to weight paint: weight 1 = edges x the density scale"""

    bl_idname = "fymesher.density_group"
    bl_label = "Paint Density"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        obj = _active_mesh(self, context)
        if obj is None:
            return {"CANCELLED"}
        vg = obj.vertex_groups.get(DENSITY_GROUP) or obj.vertex_groups.new(name=DENSITY_GROUP)
        obj.vertex_groups.active_index = vg.index
        if not bpy.app.background:
            bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
        return {"FINISHED"}


class FYM_OT_export_guides(bpy.types.Operator):
    """Write the active mesh's guide file (strokes, loops, poles, density, symmetry)"""

    bl_idname = "fymesher.export_guides"
    bl_label = "Export Guides"

    filepath: bpy.props.StringProperty(name="File", subtype="FILE_PATH", default="")

    def execute(self, context):
        obj = _active_mesh(self, context)
        if obj is None:
            return {"CANCELLED"}
        g = build_guides(obj)
        s = guides_io.dumps(g)
        obj["fymesher_guides_full"] = s
        if self.filepath:
            with open(bpy.path.abspath(self.filepath), "w") as fh:
                fh.write(s)
        self.report({"INFO"}, f"fymesher: {len(g['strokes'])} strokes, {len(g['loops'])} loops, {len(g['poles'])} poles,"
                              f" {len(g['density'])} density regions")
        return {"FINISHED"}


class FYM_OT_clear_guides(bpy.types.Operator):
    """Remove the drawn strokes and loops of the active mesh (pole empties and the density group stay)"""

    bl_idname = "fymesher.clear_guides"
    bl_label = "Clear Strokes + Loops"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        obj = _active_mesh(self, context)
        if obj is None:
            return {"CANCELLED"}
        set_guides(obj, guides_io.empty_guides())
        return {"FINISHED"}


class FYM_OT_preview(bpy.types.Operator):
    """Low-budget quad preview of the active mesh with its guides (fymesher CLI, route A)"""

    bl_idname = "fymesher.preview"
    bl_label = "Preview (low budget)"
    bl_options = {"REGISTER", "UNDO"}

    budget: bpy.props.IntProperty(name="Budget (triangles, 0 = the object's setting)", default=0, min=0)
    allow_open: bpy.props.BoolProperty(name="Allow open", default=False,
                                       description="accept an open result of a closed input (--allow-open)")

    def execute(self, context):
        obj = _active_mesh(self, context)
        if obj is None:
            return {"CANCELLED"}
        try:
            _ob, summary = run_preview(obj, self.budget or obj.fymesher.preview_budget, allow_open=self.allow_open)
        except RuntimeError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        self.report({"INFO"}, f"fymesher preview: {json.dumps(summary)}")
        return {"FINISHED"}


_classes = (FymSettings, FYM_OT_remesh, FYM_OT_strokes_to_guides, FYM_OT_add_stroke, FYM_OT_draw_stroke,
            FYM_OT_loop_pick, FYM_OT_add_pole, FYM_OT_density_group, FYM_OT_export_guides, FYM_OT_clear_guides,
            FYM_OT_preview)


def register():
    for c in _classes:
        bpy.utils.register_class(c)
    bpy.types.Object.fymesher = bpy.props.PointerProperty(type=FymSettings)
    if not bpy.app.timers.is_registered(_live_tick):
        bpy.app.timers.register(_live_tick, first_interval=1.0, persistent=True)


def unregister():
    if bpy.app.timers.is_registered(_live_tick):
        bpy.app.timers.unregister(_live_tick)
    del bpy.types.Object.fymesher
    for c in reversed(_classes):
        bpy.utils.unregister_class(c)
