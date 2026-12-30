"""Headless Blender EEVEE wire-over-shaded tile renderer for FYM-S2 contact sheets.

Invoked ONLY via:
  orch-res run blender -- timeout -s KILL 900 blender -b --factory-startup -P scripts/spikes/structure/blender_render_wire.py -- JOBS.json
"""
from __future__ import annotations

import json
import math
import sys
import traceback
from pathlib import Path

import bmesh
import bpy
from mathutils import Euler, Vector


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _import_obj(filepath: str, rot_xyz_deg: tuple[float, float, float]) -> bpy.types.Object | None:
    p = Path(filepath)
    if not p.is_file():
        return None
    before = set(bpy.data.objects)
    # Match exact identity axes for our welded OBJs (and apply rot_xyz_deg for upright camera view)
    bpy.ops.wm.obj_import(filepath=str(p), forward_axis="Y", up_axis="Z")
    added = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in added if o.type == "MESH" and len(o.data.polygons) > 0]
    if not meshes:
        return None
    bpy.context.view_layer.update()
    rot_m = Euler([math.radians(a) for a in rot_xyz_deg], "XYZ").to_matrix().to_4x4()
    bm_all = bmesh.new()
    for obj in meshes:
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bm.transform(rot_m @ obj.matrix_world)
        me_tmp = bpy.data.meshes.new("_tmp")
        bm.to_mesh(me_tmp)
        bm.free()
        bm_all.from_mesh(me_tmp)
        bpy.data.meshes.remove(me_tmp)
    for obj in added:
        bpy.data.objects.remove(obj, do_unlink=True)
    me = bpy.data.meshes.new("TileMesh")
    bm_all.to_mesh(me)
    bm_all.free()
    for poly in me.polygons:
        poly.use_smooth = False
    me.update()
    ob = bpy.data.objects.new("TileMesh", me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def _bbox(ob: bpy.types.Object) -> tuple[Vector, Vector]:
    lo = Vector((float("inf"), float("inf"), float("inf")))
    hi = Vector((float("-inf"), float("-inf"), float("-inf")))
    for v in ob.data.vertices:
        co = ob.matrix_world @ v.co
        lo.x, lo.y, lo.z = min(lo.x, co.x), min(lo.y, co.y), min(lo.z, co.z)
        hi.x, hi.y, hi.z = max(hi.x, co.x), max(hi.y, co.y), max(hi.z, co.z)
    if not math.isfinite(lo.x):
        return Vector((-0.5, -0.5, -0.5)), Vector((0.5, 0.5, 0.5))
    return lo, hi


def _configure_scene(scene: bpy.types.Scene, res: int) -> None:
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    if hasattr(scene, "eevee"):
        if hasattr(scene.eevee, "taa_render_samples"):
            scene.eevee.taa_render_samples = 16
        if hasattr(scene.eevee, "use_shadows"):
            scene.eevee.use_shadows = False
        if hasattr(scene.eevee, "use_raytracing"):
            scene.eevee.use_raytracing = False

    world = bpy.data.worlds.new("W")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    lp = nt.nodes.new("ShaderNodeLightPath")
    bg_cam = nt.nodes.new("ShaderNodeBackground")
    bg_cam.inputs[0].default_value = (0.91, 0.93, 0.95, 1.0)
    bg_cam.inputs[1].default_value = 1.0
    bg_env = nt.nodes.new("ShaderNodeBackground")
    bg_env.inputs[0].default_value = (0.86, 0.90, 0.97, 1.0)
    bg_env.inputs[1].default_value = 0.30
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
    nt.links.new(bg_env.outputs["Background"], mix.inputs[1])
    nt.links.new(bg_cam.outputs["Background"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])


def _setup_lights(scene: bpy.types.Scene, center: Vector, diag: float) -> None:
    for name, energy, rot_deg, col in (
        ("Key", 2.2, (46.0, 14.0, 36.0), (1.0, 0.98, 0.95)),
        ("Fill", 0.55, (68.0, -12.0, -128.0), (0.82, 0.90, 1.0)),
        ("Rim", 0.95, (118.0, 0.0, 158.0), (0.94, 0.97, 1.0)),
    ):
        ld = bpy.data.lights.new(name, type="SUN")
        ld.energy = energy
        ld.color = col
        if hasattr(ld, "use_shadow"):
            ld.use_shadow = False
        lo = bpy.data.objects.new(name, ld)
        lo.location = center + Vector((0, 0, diag))
        lo.rotation_euler = Euler([math.radians(a) for a in rot_deg], "XYZ")
        scene.collection.objects.link(lo)


def _make_wire_clay(n_polys: int, is_structure: bool) -> bpy.types.Material:
    mat = bpy.data.materials.new("WireClay")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.50
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.35

    # Subtle cool steel tint for structure arm, neutral slate for input/baseline
    front_col = (0.36, 0.50, 0.64, 1.0) if is_structure else (0.46, 0.49, 0.54, 1.0)
    back_col = (0.78, 0.30, 0.22, 1.0)
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    mix_side = nt.nodes.new("ShaderNodeMix")
    mix_side.data_type = "RGBA"
    mix_side.inputs["A"].default_value = front_col
    mix_side.inputs["B"].default_value = back_col
    nt.links.new(geom.outputs["Backfacing"], mix_side.inputs["Factor"])

    # Adaptive wireframe alpha so dense 100k inputs don't turn solid black while low-poly shows every edge crisply
    if n_polys > 40000:
        w_px, w_alpha = 0.75, 0.28
    elif n_polys > 5000:
        w_px, w_alpha = 0.95, 0.52
    else:
        w_px, w_alpha = 1.25, 0.85

    wf = nt.nodes.new("ShaderNodeWireframe")
    wf.use_pixel_size = True
    wf.inputs["Size"].default_value = w_px
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = w_alpha
    nt.links.new(wf.outputs["Fac"], mul.inputs[0])

    mix_w = nt.nodes.new("ShaderNodeMix")
    mix_w.data_type = "RGBA"
    mix_w.inputs["B"].default_value = (0.04, 0.06, 0.10, 1.0)
    nt.links.new(mul.outputs["Value"], mix_w.inputs["Factor"])
    nt.links.new(mix_side.outputs["Result"], mix_w.inputs["A"])
    nt.links.new(mix_w.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def _setup_camera(scene: bpy.types.Scene, lo: Vector, hi: Vector, az_deg: float, el_deg: float) -> None:
    center = 0.5 * (lo + hi)
    ext = hi - lo
    diag = max(ext.length, 1e-4)
    az, el = math.radians(az_deg), math.radians(el_deg)
    # Camera direction from target (az around Z from -Y front, el above XY)
    view_dir = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el))).normalized()
    dist = 2.6 * diag
    cam_data = bpy.data.cameras.new("Cam")
    cam_data.type = "ORTHO"
    # Project all 8 bbox corners onto camera right/up plane for exact tight framing
    cam_pos = center + dist * view_dir
    rot_q = (center - cam_pos).to_track_quat("-Z", "Y")
    rot_m = rot_q.to_matrix()
    right = rot_m @ Vector((1, 0, 0))
    up = rot_m @ Vector((0, 1, 0))
    corners = [Vector((x, y, z)) - center for x in (lo.x, hi.x) for y in (lo.y, hi.y) for z in (lo.z, hi.z)]
    span_x = max(abs(c.dot(right)) for c in corners) * 2.0
    span_y = max(abs(c.dot(up)) for c in corners) * 2.0
    cam_data.ortho_scale = max(span_x, span_y, 1e-4) * 1.14
    cam_data.clip_start = max(1e-4, 0.01 * diag)
    cam_data.clip_end = 20.0 * diag
    cam_obj = bpy.data.objects.new("Cam", cam_data)
    cam_obj.location = cam_pos
    cam_obj.rotation_euler = rot_q.to_euler()
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    if not argv:
        print("usage: blender -b --factory-startup -P blender_render_wire.py -- JOBS.json", file=sys.stderr)
        return 2
    jobs = json.loads(Path(argv[0]).read_text())
    ok = 0
    for j in jobs:
        try:
            _clear_scene()
            res = int(j.get("res", 360))
            _configure_scene(bpy.context.scene, res)
            rot = tuple(float(x) for x in j.get("rot", (0.0, 0.0, 0.0)))
            ob = _import_obj(j["mesh"], rot)
            if ob is None:
                continue
            # Use shared reference bbox if supplied so every panel of a model has identical camera scale!
            if "bbox_lo" in j and "bbox_hi" in j:
                lo = Vector(j["bbox_lo"])
                hi = Vector(j["bbox_hi"])
            else:
                lo, hi = _bbox(ob)
            center = 0.5 * (lo + hi)
            diag = max((hi - lo).length, 1e-4)
            mat = _make_wire_clay(len(ob.data.polygons), bool(j.get("is_structure", False)))
            ob.data.materials.append(mat)
            _setup_lights(bpy.context.scene, center, diag)
            _setup_camera(bpy.context.scene, lo, hi, float(j.get("az", 35.0)), float(j.get("el", 24.0)))
            out_p = Path(j["out"])
            out_p.parent.mkdir(parents=True, exist_ok=True)
            bpy.context.scene.render.filepath = str(out_p)
            bpy.ops.render.render(write_still=True)
            ok += 1
        except Exception:
            traceback.print_exc(limit=3)
    print(f"RENDER_WIRE_DONE: {ok}/{len(jobs)} ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
