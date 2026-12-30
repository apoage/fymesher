"""Blender side of measure_bake.py: 4 fixed unlit views (Emission of the base colour) of the HIGH model and of the
baked LOW model, from the same cameras. Render settings are those of scripts/spikes/uv/blender_uv_worker.py
(`render_rebake_batch`): EEVEE, 8 samples, Standard view transform, transparent film, 50 mm lens, camera distance
3.15 x the bounding-box half-diagonal, elevation 18 deg. Run only by measure_bake.py:

    blender -b --factory-startup -P _blender_render.py -- <job.json>
"""
import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector


def load(path):
    before = set(bpy.data.objects)
    if path.lower().endswith(".obj"):
        bpy.ops.wm.obj_import(filepath=path)
    else:
        bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in new if o.type == "MESH"]
    for o in meshes:
        mw = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = mw
    for o in new:
        if o.type != "MESH":
            bpy.data.objects.remove(o, do_unlink=True)
    return meshes


def to_emission(obj):
    """Replace every material by an Emission shader fed with the Principled base colour (texture or factor)."""
    for slot in obj.material_slots:
        mat = slot.material
        if mat is None or not mat.use_nodes:
            continue
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
        if bsdf is None:
            continue
        inp = bsdf.inputs["Base Color"]
        src = inp.links[0].from_socket if inp.links else None
        val = tuple(inp.default_value)
        out = next(n for n in nt.nodes if n.bl_idname == "ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        if src is not None:
            nt.links.new(src, em.inputs["Color"])
        else:
            em.inputs["Color"].default_value = val
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])


def bounds(objs):
    pts = []
    for o in objs:
        a = np.empty(len(o.data.vertices) * 3, dtype=np.float32)
        o.data.vertices.foreach_get("co", a)
        m = np.array(o.matrix_world)
        p = a.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
        pts.append(p)
    p = np.concatenate(pts)
    return 0.5 * (p.min(0) + p.max(0)), 0.5 * float(np.linalg.norm(p.max(0) - p.min(0)))


def setup(res):
    sc = bpy.context.scene
    for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        try:
            sc.render.engine = eng
            break
        except Exception:
            continue
    sc.render.resolution_x = sc.render.resolution_y = res
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    sc.render.film_transparent = True
    try:
        sc.eevee.taa_render_samples = 8
    except Exception:
        pass
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.look = "None"
    sc.view_settings.exposure = 0.0
    sc.view_settings.gamma = 1.0


def render_views(center, radius, out_dir, dirs):
    cd = bpy.data.cameras.new("Cam")
    cd.lens = 50.0
    dist = radius * 3.15
    cd.clip_start = max(dist * 0.002, 1e-4)
    cd.clip_end = dist * 40.0
    cam = bpy.data.objects.new("Cam", cd)
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    c = Vector(center.tolist())
    for i, d in enumerate(dirs):
        d = Vector(d).normalized()
        cam.location = c + d * dist
        cam.rotation_euler = (c - cam.location).to_track_quat("-Z", "Y").to_euler()
        bpy.context.scene.render.filepath = str(Path(out_dir) / f"v{i}.png")
        bpy.ops.render.render(write_still=True)


def main():
    job = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text())
    dirs = [[math.cos(math.radians(a)) * math.cos(math.radians(18)),
             -math.sin(math.radians(a)) * math.cos(math.radians(18)),
             math.sin(math.radians(18))] for a in (30, 120, 210, 300)]
    for key in ("high", "low"):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        setup(job["res"])
        w = bpy.data.worlds.new("w")
        bpy.context.scene.world = w
        w.use_nodes = True
        bg = w.node_tree.nodes.get("Background")
        bg.inputs[0].default_value = (0, 0, 0, 0)
        objs = load(job[key])
        for o in objs:
            to_emission(o)
        if key == "high":
            center, radius = bounds(objs)  # the low model is rendered from the HIGH model's cameras
        render_views(center, radius, job["out_" + key], dirs)


main()
