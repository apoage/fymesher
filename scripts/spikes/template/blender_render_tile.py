"""Headless Blender 5.3 wire-over-shaded tile renderer for FYM-T1 comparison sheets.

Invoked ONLY via:
  orch-res run blender -- timeout -s KILL 900 blender -b --factory-startup \
      -P scripts/spikes/template/blender_render_tile.py -- JOBS.json REPORT.json

Features:
  - Identity OBJ import (`forward_axis='Y', up_axis='Z'`) so coordinates match `fymesher` bit-for-bit.
  - Shared camera bbox per model so input, best baseline, and all 3 template LODs line up pixel-for-pixel.
  - Triangle meshes: EEVEE pixel-space `ShaderNodeWireframe` (zero miter spikes).
  - Pure-quad meshes (`is_quad=True`): Geometry Nodes `Mesh to Curve -> Curve to Mesh` edge tubes so
    true quad loops (eyes, mouth, nose, joints) render cleanly with zero diagonal tri artifacts.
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
    me_new = bpy.data.meshes.new("TileMesh")
    bm_all.to_mesh(me_new)
    bm_all.free()
    for poly in me_new.polygons:
        poly.use_smooth = False
    me_new.update()
    ob = bpy.data.objects.new("TileMesh", me_new)
    bpy.context.scene.collection.objects.link(ob)
    ob.matrix_world = Matrix.Identity(4)
    return ob


def _configure_render(scene: bpy.types.Scene, res_x: int, res_y: int) -> None:
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = int(res_x)
    scene.render.resolution_y = int(res_y)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0

    world = bpy.data.worlds.new("TileWorld")
    scene.world = world
    if world.node_tree is None:
        world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    lp = nt.nodes.new("ShaderNodeLightPath")
    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs[0].default_value = (0.91, 0.93, 0.95, 1.0)
    bg_cam.inputs[1].default_value = 1.0
    bg_env = nt.nodes.new("ShaderNodeBackground")
    bg_env.inputs[0].default_value = (0.86, 0.90, 0.96, 1.0)
    bg_env.inputs[1].default_value = 0.30
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
    nt.links.new(bg_env.outputs["Background"], mix.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])

    if hasattr(scene, "eevee"):
        ee = scene.eevee
        if hasattr(ee, "taa_render_samples"):
            ee.taa_render_samples = 16
        if hasattr(ee, "use_shadows"):
            ee.use_shadows = False
        if hasattr(ee, "use_raytracing"):
            ee.use_raytracing = False


def _setup_lights(scene: bpy.types.Scene, center: Vector, diag: float) -> None:
    specs = (
        ("KeyLight", 2.2, (46.0, 14.0, 36.0), (1.0, 0.98, 0.95)),
        ("FillLight", 0.58, (68.0, -12.0, -128.0), (0.82, 0.90, 1.0)),
        ("RimLight", 0.95, (118.0, 0.0, 158.0), (0.94, 0.97, 1.0)),
    )
    for name, energy, rot_deg, col in specs:
        ldata = bpy.data.lights.new(name, type="SUN")
        ldata.energy = energy
        ldata.color = col
        if hasattr(ldata, "use_shadow"):
            ldata.use_shadow = False
        lobj = bpy.data.objects.new(name, ldata)
        lobj.location = center + Vector((0, 0, diag))
        lobj.rotation_euler = Euler([math.radians(a) for a in rot_deg], "XYZ")
        scene.collection.objects.link(lobj)


def _make_materials(*, use_shader_wire: bool, is_quad: bool, wire_alpha: float) -> tuple[bpy.types.Material, bpy.types.Material]:
    mat_clay = bpy.data.materials.new("ClayMat")
    if mat_clay.node_tree is None:
        mat_clay.use_nodes = True
    nt = mat_clay.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.50
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.35

    front_col = (0.34, 0.50, 0.66, 1.0) if is_quad else (0.45, 0.49, 0.55, 1.0)
    back_col = (0.78, 0.30, 0.22, 1.0)

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    mix_side = nt.nodes.new("ShaderNodeMix")
    mix_side.data_type = "RGBA"
    mix_side.inputs["A"].default_value = front_col
    mix_side.inputs["B"].default_value = back_col
    nt.links.new(geom.outputs["Backfacing"], mix_side.inputs["Factor"])

    if use_shader_wire:
        wf = nt.nodes.new("ShaderNodeWireframe")
        wf.use_pixel_size = True
        wf.inputs["Size"].default_value = 1.05
        mix_w = nt.nodes.new("ShaderNodeMix")
        mix_w.data_type = "RGBA"
        mix_w.inputs["B"].default_value = (0.04, 0.06, 0.10, 1.0)
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        mul.inputs[1].default_value = wire_alpha
        nt.links.new(wf.outputs["Fac"], mul.inputs[0])
        nt.links.new(mul.outputs["Value"], mix_w.inputs["Factor"])
        nt.links.new(mix_side.outputs["Result"], mix_w.inputs["A"])
        nt.links.new(mix_w.outputs["Result"], bsdf.inputs["Base Color"])
    else:
        nt.links.new(mix_side.outputs["Result"], bsdf.inputs["Base Color"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    mat_wire = bpy.data.materials.new("WireMat")
    if mat_wire.node_tree is None:
        mat_wire.use_nodes = True
    nt2 = mat_wire.node_tree
    nt2.nodes.clear()
    out2 = nt2.nodes.new("ShaderNodeOutputMaterial")
    emit2 = nt2.nodes.new("ShaderNodeEmission")
    emit2.inputs["Color"].default_value = (0.04, 0.07, 0.12, 1.0)
    emit2.inputs["Strength"].default_value = 1.0
    nt2.links.new(emit2.outputs["Emission"], out2.inputs["Surface"])
    return mat_clay, mat_wire


def _add_quad_edge_overlay(
    scene: bpy.types.Scene,
    src_obj: bpy.types.Object,
    mat_wire: bpy.types.Material,
    radius: float,
) -> bpy.types.Object:
    wire_me = src_obj.data.copy()
    wire_obj = bpy.data.objects.new("QuadWireOverlay", wire_me)
    wire_obj.matrix_world = src_obj.matrix_world.copy()
    scene.collection.objects.link(wire_obj)

    mod = wire_obj.modifiers.new("QuadWireGN", type="NODES")
    ng = bpy.data.node_groups.new("QuadWireGroup", "GeometryNodeTree")
    mod.node_group = ng
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")
    m2c = ng.nodes.new("GeometryNodeMeshToCurve")
    circ = ng.nodes.new("GeometryNodeCurvePrimitiveCircle")
    circ.inputs["Resolution"].default_value = 4
    circ.inputs["Radius"].default_value = float(radius)
    c2m = ng.nodes.new("GeometryNodeCurveToMesh")
    c2m.inputs["Fill Caps"].default_value = False
    setmat = ng.nodes.new("GeometryNodeSetMaterial")
    setmat.inputs["Material"].default_value = mat_wire

    ng.links.new(gin.outputs[0], m2c.inputs["Mesh"])
    ng.links.new(m2c.outputs["Curve"], c2m.inputs["Curve"])
    ng.links.new(circ.outputs["Curve"], c2m.inputs["Profile Curve"])
    ng.links.new(c2m.outputs["Mesh"], setmat.inputs["Geometry"])
    ng.links.new(setmat.outputs["Geometry"], gout.inputs[0])
    return wire_obj


def _setup_camera(
    scene: bpy.types.Scene,
    lo: Vector,
    hi: Vector,
    azim_deg: float,
    elev_deg: float,
    dist_mult: float = 1.65,
) -> None:
    center = 0.5 * (lo + hi)
    ext = hi - lo
    diag = max(ext.length, 1e-6)
    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    # Camera looks at `center` from spherical direction (Blender Z-up)
    view_dir = Vector((
        math.cos(el) * math.sin(az),
        -math.cos(el) * math.cos(az),
        math.sin(el),
    )).normalized()
    cam_data = bpy.data.cameras.new("TileCam")
    cam_data.type = "ORTHO"
    # Fit projected bounding box tightly with 8% margin
    up_hint = Vector((0.0, 0.0, 1.0))
    if abs(view_dir.dot(up_hint)) > 0.99:
        up_hint = Vector((0.0, 1.0, 0.0))
    right = up_hint.cross(view_dir).normalized()
    up = view_dir.cross(right).normalized()
    corners = [
        Vector((x, y, z)) - center
        for x in (lo.x, hi.x)
        for y in (lo.y, hi.y)
        for z in (lo.z, hi.z)
    ]
    w_proj = max(abs(c.dot(right)) for c in corners) * 2.0
    h_proj = max(abs(c.dot(up)) for c in corners) * 2.0
    aspect = scene.render.resolution_x / max(scene.render.resolution_y, 1)
    ortho_scale = max(w_proj, h_proj * aspect) * 1.12
    cam_data.ortho_scale = max(ortho_scale, 1e-4)
    cam_data.clip_start = diag * 0.01
    cam_data.clip_end = diag * 20.0

    cam_obj = bpy.data.objects.new("TileCam", cam_data)
    cam_obj.location = center + view_dir * (diag * dist_mult)
    rot_q = (center - cam_obj.location).to_track_quat("-Z", "Y")
    cam_obj.rotation_euler = rot_q.to_euler()
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj


def main() -> int:
    argv = sys.argv
    if "--" not in argv:
        return 2
    idx = argv.index("--") + 1
    jobs_path = Path(argv[idx])
    report_path = Path(argv[idx + 1])

    jobs = json.loads(jobs_path.read_text(encoding="utf-8"))
    results = []
    for job in jobs:
        t0 = time.perf_counter()
        out_png = Path(job["out_png"])
        out_png.parent.mkdir(parents=True, exist_ok=True)
        rec = {"id": job["id"], "out_png": str(out_png)}
        try:
            _clear_scene()
            scene = bpy.context.scene
            res_x = int(job.get("res_x", 420))
            res_y = int(job.get("res_y", 420))
            _configure_render(scene, res_x, res_y)

            rot_deg = tuple(job.get("rot_xyz_deg", (0.0, 0.0, 0.0)))
            ob = _import_obj_identity(Path(job["mesh_obj"]), rot_deg)

            # Use shared camera bbox if provided so every tile of a model aligns!
            if "bbox_lo" in job and "bbox_hi" in job:
                lo = Vector(job["bbox_lo"])
                hi = Vector(job["bbox_hi"])
            else:
                pts = [ob.matrix_world @ v.co for v in ob.data.vertices]
                lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
                hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
            center = 0.5 * (lo + hi)
            diag = max((hi - lo).length, 1e-6)

            is_quad = bool(job.get("is_quad", False))
            n_polys = len(ob.data.polygons)
            if is_quad:
                mat_clay, mat_wire = _make_materials(use_shader_wire=False, is_quad=True, wire_alpha=0.0)
                ob.data.materials.append(mat_clay)
                # Adaptive tube radius: thicker for coarse LOD0, crisp thin for dense LOD2
                rad_factor = 0.0014 if n_polys < 2200 else (0.00095 if n_polys < 6000 else 0.00055)
                _add_quad_edge_overlay(scene, ob, mat_wire, radius=diag * rad_factor)
            else:
                # For very dense inputs (> 80k tris), lower wireframe alpha so clay shading stays crystal clear
                w_alpha = 0.22 if n_polys > 80_000 else (0.45 if n_polys > 25_000 else 0.72)
                mat_clay, _ = _make_materials(use_shader_wire=True, is_quad=False, wire_alpha=w_alpha)
                ob.data.materials.append(mat_clay)

            _setup_lights(scene, center, diag)
            _setup_camera(
                scene,
                lo,
                hi,
                azim_deg=float(job.get("azim_deg", 22.0)),
                elev_deg=float(job.get("elev_deg", 12.0)),
            )
            scene.render.filepath = str(out_png)
            bpy.ops.render.render(write_still=True)
            rec.update({"status": "ok", "polys": n_polys, "wall_s": round(time.perf_counter() - t0, 3)})
        except Exception as exc:
            rec.update({"status": "failed", "error": str(exc), "trace": traceback.format_exc()[-400:]})
        results.append(rec)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
