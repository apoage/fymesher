"""Blender side of `make_lods.py --sheet`: every LOD side by side in ONE render (EEVEE, sun + world light, 3/4 view),
a text label under each. Run only by make_lods.py:

    blender -b --factory-startup -P _blender_sheet.py -- <job.json>

job: {"items": [{"name", "path", "label"}], "out": "<png>", "res": 384}
"""
import json
import math
import sys

import bpy
from mathutils import Vector


def import_glb(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    return [o for o in new if o.type == "MESH"], new


def bbox(objs):
    lo = Vector((1e30, 1e30, 1e30))
    hi = Vector((-1e30, -1e30, -1e30))
    for o in objs:
        for c in o.bound_box:
            w = o.matrix_world @ Vector(c)
            lo = Vector(map(min, lo, w))
            hi = Vector(map(max, hi, w))
    return lo, hi


def main():
    job = json.load(open(sys.argv[sys.argv.index("--") + 1]))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in {
        e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items} else "BLENDER_EEVEE"
    sc.render.film_transparent = False
    sc.view_settings.view_transform = "Standard"
    world = bpy.data.worlds.new("w")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.6
    sc.world = world
    groups = []
    for it in job["items"]:
        meshes, new = import_glb(it["path"])
        empty = bpy.data.objects.new(it["name"], None)
        sc.collection.objects.link(empty)
        for o in new:
            if o.parent is None:
                o.parent = empty
        groups.append((it, empty, meshes))
    bpy.context.view_layer.update()
    lo, hi = bbox(groups[0][2])
    size = max((hi - lo).x, (hi - lo).y, (hi - lo).z, 1e-6)
    step = size * 1.25
    for i, (it, empty, meshes) in enumerate(groups):
        empty.location.x = i * step
        txt = bpy.data.curves.new(it["name"] + "_t", "FONT")
        txt.body = it["label"]
        txt.size = size * 0.07
        txt.align_x = "CENTER"
        t = bpy.data.objects.new(it["name"] + "_t", txt)
        sc.collection.objects.link(t)
        c = (lo + hi) / 2
        t.location = (i * step + c.x, lo.y - size * 0.3, lo.z - size * 0.15)
        t.rotation_euler = (math.radians(70), 0, 0)
    bpy.context.view_layer.update()
    n = len(groups)
    c = (lo + hi) / 2
    center = Vector((c.x + (n - 1) * step / 2, c.y, c.z))
    cam_d = bpy.data.cameras.new("cam")
    cam_d.type = "ORTHO"
    cam_d.ortho_scale = max(n * step, size) * 1.05
    cam = bpy.data.objects.new("cam", cam_d)
    sc.collection.objects.link(cam)
    cam.location = center + Vector((0, -size * 4, size * 1.2))
    cam.rotation_euler = (center - cam.location).to_track_quat("-Z", "Y").to_euler()
    sc.camera = cam
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 3.0
    sun.rotation_euler = (math.radians(50), math.radians(10), math.radians(30))
    sc.collection.objects.link(sun)
    res = int(job.get("res", 384))
    sc.render.resolution_x = res * n
    sc.render.resolution_y = int(res * 1.15)
    sc.render.filepath = job["out"]
    sc.render.image_settings.file_format = "PNG"
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
