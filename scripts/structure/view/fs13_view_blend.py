"""FYM-FS13 viewing file: one ROW per model (input | plain decimation | partial function result, analytic regions
coloured through the OBJ's materials), appended to one .blend, one model per Blender process.

    blender -b --factory-startup -P scripts/structure/view/fs13_view_blend.py -- OUT.blend ROW TITLE LABEL1 MESH1 [LABEL2 MESH2 ...]

ROW (0, 1, ...) places the row at z = -1.6 x ROW (front view along +y); every row is scaled to a unit bounding-box diagonal (taken from the
FIRST mesh) and its meshes are 1.3 apart along +x. OUT.blend is opened when it exists (rows accumulate)."""
import sys
from pathlib import Path

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
out, row, title, items = Path(argv[0]), int(argv[1]), argv[2], argv[3:]
if out.is_file():
    bpy.ops.wm.open_mainfile(filepath=str(out))
else:
    bpy.ops.wm.read_factory_settings(use_empty=True)
GAP_X, GAP_Y = 1.3, 1.6
scale = None
for i in range(0, len(items), 2):
    label, mesh = items[i], Path(items[i + 1])
    before = set(bpy.data.objects)
    if mesh.suffix.lower() in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(mesh))
    else:
        bpy.ops.wm.obj_import(filepath=str(mesh), forward_axis="NEGATIVE_Z", up_axis="Y")
    new = [o for o in bpy.data.objects if o not in before]
    pts = [o.matrix_world @ Vector(c) for o in new if o.type == "MESH" for c in o.bound_box]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    if scale is None:
        scale = 1.0 / max((hi - lo).length, 1e-9)
    ctr = (lo + hi) / 2
    for o in new:
        if o.parent is None:
            o.location = (o.location - ctr) * scale + Vector((GAP_X * (i // 2), 0.0, -GAP_Y * row))
            o.scale = o.scale * scale
            o.name = f"r{row}_{label}"
    bpy.ops.object.text_add(location=(GAP_X * (i // 2) - 0.4, 0.0, -GAP_Y * row - 0.7), rotation=(1.5708, 0.0, 0.0))
    t = bpy.context.object
    t.data.body = label
    t.data.size = 0.08
    t.name = f"r{row}_label_{i // 2}"
bpy.ops.object.text_add(location=(-1.3, 0.0, -GAP_Y * row), rotation=(1.5708, 0.0, 0.0))
t = bpy.context.object
t.data.body = title
t.data.size = 0.1
t.name = f"r{row}_title"
out.parent.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=str(out))
print("saved", out, len(bpy.data.objects), "objects")
