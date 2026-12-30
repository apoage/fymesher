"""Headless Blender 5.3 wire-over-shaded renderer for FYM-TQ5 pair sheets.

Invoked ONLY via:
  orch-res run blender -- timeout -s KILL 900 blender -b --factory-startup \
      -P scripts/spikes/toposcore/pairs/blender_render_pair.py -- JOBS.json REPORT.json

Each entry in JOBS.json describes ONE mesh (imported once) and a list of camera `views` to render:
  {
    "mesh_id": "...",
    "mesh_obj": "/path/to/mesh.obj",
    "rot_xyz_deg": [90.0, 0.0, 0.0],
    "views": [
      {
        "out_png": "/path/to/tile.png",
        "res_x": 380,
        "res_y": 380,
        "center": [cx, cy, cz],
        "ortho_scale": 1.4,
        "azim_deg": 28.0,
        "elev_deg": 18.0,
        "wire_radius": 0.0025
      }, ...
    ]
  }

Design invariants:
  - Identity OBJ import (`forward_axis='Y', up_axis='Z'`) matches `fymesher` & numpy bit-for-bit.
  - Identical neutral clay shading for ALL candidates (zero color coding of quad vs tri arms), and the same
    colour on front and back faces (a distinct back-face colour let one arm be identified from colour alone).
  - True polygon-edge wireframe overlay via Geometry Nodes `Mesh to Curve -> Curve to Mesh` so quads
    render as true quads (no fake diagonals) and triangles render as true triangles.
"""
from __future__ import annotations

import json
import math
import sys
import time
import traceback
from pathlib import Path

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _import_obj_identity(src: Path, rot_xyz_deg: tuple[float, float, float]) -> bpy.types.Object:
    bpy.ops.wm.obj_import(filepath=str(src), forward_axis="Y", up_axis="Z")
    depsgraph = bpy.context.evaluated_depsgraph_get()
    mesh_objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not mesh_objs:
        raise RuntimeError(f"no mesh imported from {src}")
    rot_m = Euler([math.radians(a) for a in rot_xyz_deg], "XYZ").to_matrix().to_4x4()
    bm_all = bmesh.new()
    for obj in mesh_objs:
        eval_obj = obj.evaluated_get(depsgraph)
        me = eval_obj.to_mesh()
        try:
            if len(me.polygons) == 0:
                continue
            bm_p = bmesh.new()
            bm_p.from_mesh(me)
            bm_p.transform(rot_m @ obj.matrix_world)
            vmap = [bm_all.verts.new(v.co) for v in bm_p.verts]
            for f in bm_p.faces:
                try:
                    bm_all.faces.new([vmap[v.index] for v in f.verts])
                except ValueError:
                    pass
            bm_p.free()
        finally:
            eval_obj.to_mesh_clear()
    for obj in list(bpy.context.scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    me_new = bpy.data.meshes.new("PairMesh")
    bm_all.to_mesh(me_new)
    bm_all.free()
    for poly in me_new.polygons:
        poly.use_smooth = False
    me_new.update()
    ob = bpy.data.objects.new("PairMesh", me_new)
    bpy.context.scene.collection.objects.link(ob)
    ob.matrix_world = Matrix.Identity(4)
    return ob


def _configure_render(scene: bpy.types.Scene) -> None:
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0

    world = bpy.data.worlds.new("PairWorld")
    scene.world = world
    if world.node_tree is None:
        world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    lp = nt.nodes.new("ShaderNodeLightPath")
    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs[0].default_value = (0.92, 0.94, 0.96, 1.0)
    bg_cam.inputs[1].default_value = 1.0
    bg_env = nt.nodes.new("ShaderNodeBackground")
    bg_env.inputs[0].default_value = (0.88, 0.91, 0.96, 1.0)
    bg_env.inputs[1].default_value = 0.34
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
    nt.links.new(bg_env.outputs["Background"], mix.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])

    if hasattr(scene, "eevee"):
        ee = scene.eevee
        if hasattr(ee, "taa_render_samples"):
            ee.taa_render_samples = 12
        if hasattr(ee, "use_shadows"):
            ee.use_shadows = False
        if hasattr(ee, "use_raytracing"):
            ee.use_raytracing = False


def _setup_lights(scene: bpy.types.Scene, center: Vector, diag: float) -> None:
    specs = (
        ("KeyLight", 2.1, (48.0, 14.0, 34.0), (1.0, 0.98, 0.96)),
        ("FillLight", 0.65, (66.0, -14.0, -126.0), (0.84, 0.91, 1.0)),
        ("RimLight", 0.95, (116.0, 0.0, 156.0), (0.94, 0.97, 1.0)),
    )
    for name, energy, rot_deg, col in specs:
        ldata = bpy.data.lights.new(name, type="SUN")
        ldata.energy = energy
        ldata.color = col
        if hasattr(ldata, "use_shadow"):
            ldata.use_shadow = False
        lobj = bpy.data.objects.new(name, ldata)
        lobj.location = center + Vector((0, 0, max(diag, 1.0)))
        lobj.rotation_euler = Euler([math.radians(a) for a in rot_deg], "XYZ")
        scene.collection.objects.link(lobj)


def _make_materials() -> tuple[bpy.types.Material, bpy.types.Material]:
    """Identical neutral light clay shading for EVERY candidate mesh (no arm-type color leak)."""
    mat_clay = bpy.data.materials.new("NeutralClay")
    if mat_clay.node_tree is None:
        mat_clay.use_nodes = True
    nt = mat_clay.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.52
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.32

    # Neutral warm-blue-grey clay, the SAME on front and back faces.
    #
    # A different back-face colour is a generator tell, not an honesty aid: how much back-side surface a view
    # shows depends on the candidate's geometry (thin double walls, deep pockets, self-occlusion), and FYM-TQ5v
    # measured one arm whose sheets were identified from the pink back faces alone (8 of 16 sheets, 0 errors).
    # No candidate in the pair set has inconsistently oriented faces (checked per component), so there is nothing
    # for a back-face colour to expose except which generator made the mesh.
    clay_col = (0.50, 0.56, 0.64, 1.0)
    bsdf.inputs["Base Color"].default_value = clay_col
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    mat_wire = bpy.data.materials.new("TrueEdgeWire")
    if mat_wire.node_tree is None:
        mat_wire.use_nodes = True
    nt2 = mat_wire.node_tree
    nt2.nodes.clear()
    out2 = nt2.nodes.new("ShaderNodeOutputMaterial")
    emit2 = nt2.nodes.new("ShaderNodeEmission")
    emit2.inputs["Color"].default_value = (0.04, 0.06, 0.11, 1.0)
    emit2.inputs["Strength"].default_value = 1.0
    nt2.links.new(emit2.outputs["Emission"], out2.inputs["Surface"])
    return mat_clay, mat_wire


def _add_true_edge_overlay(
    scene: bpy.types.Scene,
    src_obj: bpy.types.Object,
    mat_wire: bpy.types.Material,
    init_radius: float,
) -> tuple[bpy.types.Object, bpy.types.Node]:
    """Geometry Nodes true polygon-edge tubes; returns (wire_obj, circle_node) so radius updates per view."""
    wire_me = src_obj.data.copy()
    wire_obj = bpy.data.objects.new("TrueEdgeWireObj", wire_me)
    wire_obj.matrix_world = src_obj.matrix_world.copy()
    scene.collection.objects.link(wire_obj)

    mod = wire_obj.modifiers.new("TrueEdgeWireGN", type="NODES")
    ng = bpy.data.node_groups.new("TrueEdgeWireGroup", "GeometryNodeTree")
    mod.node_group = ng
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")
    m2c = ng.nodes.new("GeometryNodeMeshToCurve")
    circ = ng.nodes.new("GeometryNodeCurvePrimitiveCircle")
    circ.inputs["Resolution"].default_value = 4
    circ.inputs["Radius"].default_value = float(init_radius)
    c2m = ng.nodes.new("GeometryNodeCurveToMesh")
    c2m.inputs["Fill Caps"].default_value = False
    setmat = ng.nodes.new("GeometryNodeSetMaterial")
    setmat.inputs["Material"].default_value = mat_wire

    ng.links.new(gin.outputs[0], m2c.inputs["Mesh"])
    ng.links.new(m2c.outputs["Curve"], c2m.inputs["Curve"])
    ng.links.new(circ.outputs["Curve"], c2m.inputs["Profile Curve"])
    ng.links.new(c2m.outputs["Mesh"], setmat.inputs["Geometry"])
    ng.links.new(setmat.outputs["Geometry"], gout.inputs[0])
    return wire_obj, circ


def _ensure_camera(scene: bpy.types.Scene) -> bpy.types.Object:
    cam_data = bpy.data.cameras.new("PairCam")
    cam_data.type = "ORTHO"
    cam_obj = bpy.data.objects.new("PairCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    return cam_obj


def _aim_camera(
    cam_obj: bpy.types.Object,
    target: Vector,
    ortho_scale: float,
    azim_deg: float,
    elev_deg: float,
    diag: float,
) -> None:
    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    view_dir = Vector((
        math.cos(el) * math.sin(az),
        -math.cos(el) * math.cos(az),
        math.sin(el),
    )).normalized()
    dist = max(diag * 2.2, ortho_scale * 2.5, 1.0)
    cam_obj.location = target + view_dir * dist
    cam_obj.rotation_euler = (-view_dir).to_track_quat("-Z", "Y").to_euler()
    cam_obj.data.ortho_scale = max(float(ortho_scale), 1e-4)
    cam_obj.data.clip_start = max(1e-4, dist * 0.002)
    cam_obj.data.clip_end = dist * 8.0


def run_batch(jobs_path: Path, report_path: Path) -> None:
    jobs = json.loads(jobs_path.read_text(encoding="utf-8"))
    results = []
    t_all = time.perf_counter()

    for ji, job in enumerate(jobs):
        t0 = time.perf_counter()
        mesh_id = job["mesh_id"]
        mesh_obj = Path(job["mesh_obj"])
        rot_deg = tuple(float(x) for x in job.get("rot_xyz_deg", [0.0, 0.0, 0.0]))
        views = job.get("views", [])
        # Filter views that don't already exist
        pending = [v for v in views if not Path(v["out_png"]).exists()]
        if not pending:
            results.append({"mesh_id": mesh_id, "ok": True, "skipped": len(views), "rendered": 0, "wall_s": 0.0})
            continue
        try:
            _clear_scene()
            scene = bpy.context.scene
            _configure_render(scene)
            ob = _import_obj_identity(mesh_obj, rot_deg)
            mat_clay, mat_wire = _make_materials()
            ob.data.materials.clear()
            ob.data.materials.append(mat_clay)

            # Mesh bbox for lighting & camera distance
            bb = [Vector(c) for c in ob.bound_box]
            lo = Vector((min(p.x for p in bb), min(p.y for p in bb), min(p.z for p in bb)))
            hi = Vector((max(p.x for p in bb), max(p.y for p in bb), max(p.z for p in bb)))
            m_center = 0.5 * (lo + hi)
            m_diag = max((hi - lo).length, 1e-4)

            _setup_lights(scene, m_center, m_diag)
            init_r = float(pending[0].get("wire_radius", m_diag * 0.0012))
            wire_obj, circ_node = _add_true_edge_overlay(scene, ob, mat_wire, init_r)
            cam_obj = _ensure_camera(scene)

            rendered_cnt = 0
            for v in pending:
                out_png = Path(v["out_png"])
                out_png.parent.mkdir(parents=True, exist_ok=True)
                scene.render.resolution_x = int(v.get("res_x", 380))
                scene.render.resolution_y = int(v.get("res_y", 380))
                target = Vector(v["center"])
                oscale = float(v["ortho_scale"])
                wrad = float(v.get("wire_radius", oscale * 0.0013))
                circ_node.inputs["Radius"].default_value = wrad
                wire_obj.data.update()
                _aim_camera(cam_obj, target, oscale, float(v["azim_deg"]), float(v["elev_deg"]), m_diag)
                scene.render.filepath = str(out_png)
                bpy.ops.render.render(write_still=True)
                rendered_cnt += 1

            dt = time.perf_counter() - t0
            print(f"[blender_pair] ({ji + 1}/{len(jobs)}) {mesh_id}: {rendered_cnt} views in {dt:.2f}s", flush=True)
            results.append({"mesh_id": mesh_id, "ok": True, "rendered": rendered_cnt, "wall_s": round(dt, 3)})
        except Exception as exc:
            tb = traceback.format_exc()
            print(f"[blender_pair] ERROR {mesh_id}: {exc}\n{tb[-400:]}", flush=True)
            results.append({"mesh_id": mesh_id, "ok": False, "error": str(exc)})

    report = {
        "n_meshes": len(jobs),
        "n_ok": sum(1 for r in results if r.get("ok")),
        "wall_s": round(time.perf_counter() - t_all, 2),
        "results": results,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    argv = sys.argv
    if "--" not in argv:
        raise SystemExit("Usage: blender -b --factory-startup -P blender_render_pair.py -- JOBS.json REPORT.json")
    idx = argv.index("--")
    args = argv[idx + 1 :]
    if len(args) < 2:
        raise SystemExit("Need JOBS.json REPORT.json")
    run_batch(Path(args[0]), Path(args[1]))
