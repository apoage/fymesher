"""FYM-FS10 Blender scene builder (run inside Blender, background):

    blender -b --factory-startup -P blend_scene.py -- MANIFEST.json OUT.blend [RENDER.png]

MANIFEST = {"objects": [{"name", "obj", "loc": [x, y, z], "face_colors": [[r, g, b], ...] (optional, one per OBJ face),
            "curves": [[[x, y, z], ...], ...] (optional, polylines drawn as curve objects), "label": "text"}]}
Every object gets a text label under it. Workbench render (flat colours + wire) when RENDER.png is given."""
import json
import sys

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
man = json.load(open(argv[0]))
out_blend = argv[1]
render = argv[2] if len(argv) > 2 else None

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def read_obj(path):
    V, F = [], []
    with open(path) as fh:
        for line in fh:
            if line.startswith("v "):
                V.append(tuple(float(x) for x in line.split()[1:4]))
            elif line.startswith("f "):
                F.append([int(t.split("/")[0]) - 1 for t in line.split()[1:]])
    return V, F


for o in man["objects"]:
    V, F = read_obj(o["obj"])
    me = bpy.data.meshes.new(o["name"])
    me.from_pydata(V, [], F)
    me.update()
    ob = bpy.data.objects.new(o["name"], me)
    ob.location = o.get("loc", (0, 0, 0))
    ob.scale = (o.get("scale", 1.0),) * 3
    scene.collection.objects.link(ob)
    if o.get("face_colors"):
        attr = me.color_attributes.new("patch", "FLOAT_COLOR", "CORNER")
        k = 0
        for poly, col in zip(me.polygons, o["face_colors"]):
            for li in poly.loop_indices:
                attr.data[li].color = (col[0], col[1], col[2], 1.0)
            k += 1
        me.color_attributes.active_color = attr
        me.color_attributes.render_color_index = me.color_attributes.active_color_index
    if o.get("wire"):
        wm = me.copy()
        wob = bpy.data.objects.new(o["name"] + "_wire", wm)
        wob.location = ob.location
        wob.scale = ob.scale
        scene.collection.objects.link(wob)
        for a in list(wm.color_attributes):
            wm.color_attributes.remove(a)
        wa = wm.color_attributes.new("patch", "FLOAT_COLOR", "CORNER")
        for d in wa.data:
            d.color = (0.02, 0.02, 0.02, 1.0)
        mod = wob.modifiers.new("wire", "WIREFRAME")
        mod.thickness = o["wire"]
        mod.use_replace = True
        mod.use_even_offset = False
    for ci, pl in enumerate(o.get("curves", [])):
        cu = bpy.data.curves.new(f"{o['name']}_curve{ci}", "CURVE")
        cu.dimensions = "3D"
        cu.bevel_depth = o.get("curve_radius", 0.02)
        sp = cu.splines.new("POLY")
        sp.points.add(len(pl) - 1)
        for p, q in zip(sp.points, pl):
            p.co = (q[0], q[1], q[2], 1.0)
        cob = bpy.data.objects.new(f"{o['name']}_curve{ci}", cu)
        cob.location = ob.location
        cob.scale = ob.scale
        scene.collection.objects.link(cob)
    if o.get("label"):
        tc = bpy.data.curves.new(o["name"] + "_label", "FONT")
        tc.body = o["label"]
        tc.size = o.get("label_size", 0.6)
        tob = bpy.data.objects.new(o["name"] + "_label", tc)
        lx, ly, lz = o.get("loc", (0, 0, 0))
        off = o.get("label_offset", (0, -1.5, 0))
        tob.location = (lx + off[0], ly + off[1], lz + off[2])
        scene.collection.objects.link(tob)

for ob in scene.objects:
    print("OBJ", ob.name, tuple(round(v, 2) for v in ob.location), tuple(round(v, 2) for v in ob.dimensions))
bpy.ops.wm.save_as_mainfile(filepath=out_blend)
if render:
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.color_type = "VERTEX" if man.get("vertex_colors", True) else "MATERIAL"
    scene.display.shading.show_object_outline = True
    scene.render.resolution_x, scene.render.resolution_y = man.get("res", (1600, 1000))
    cam_d = bpy.data.cameras.new("cam")
    cam = bpy.data.objects.new("cam", cam_d)
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam_d.clip_start, cam_d.clip_end = 0.001, 1e6
    cam.location = man["cam_loc"]
    cam.rotation_euler = man["cam_rot"]
    if man.get("ortho"):
        cam_d.type = "ORTHO"
        cam_d.ortho_scale = man["ortho"]
    scene.render.filepath = render
    bpy.ops.render.render(write_still=True)
