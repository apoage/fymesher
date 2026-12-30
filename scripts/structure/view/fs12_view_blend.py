"""FYM-FS12 viewing file: input | before (the wrong shape) | after (the fix), side by side, with text labels.

    blender -b --factory-startup -P scripts/structure/view/fs12_view_blend.py -- OUT.blend GAP LABEL1 MESH1 [LABEL2 MESH2 ...]

Each MESH (.glb / .gltf / .obj) is imported, its top-level objects moved GAP x index along +x (world transforms of
glTF node hierarchies kept: only parentless objects are moved), and a text label is put under it. Saved to OUT.blend."""
import sys
from pathlib import Path

import bpy

argv = sys.argv[sys.argv.index("--") + 1:]
out, gap, items = Path(argv[0]), float(argv[1]), argv[2:]
bpy.ops.wm.read_factory_settings(use_empty=True)
for i in range(0, len(items), 2):
    label, mesh = items[i], Path(items[i + 1])
    before = set(bpy.data.objects)
    if mesh.suffix.lower() in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(mesh))
    else:
        bpy.ops.wm.obj_import(filepath=str(mesh), forward_axis="NEGATIVE_Z", up_axis="Y")
    new = [o for o in bpy.data.objects if o not in before]
    for o in new:
        if o.parent is None:
            o.location.x += gap * (i // 2)
    bpy.ops.object.text_add(location=(gap * (i // 2), -4.0, 0.0), rotation=(1.5708, 0.0, 0.0))
    t = bpy.context.object
    t.data.body = label
    t.data.size = 1.6
    t.name = f"label_{i // 2}"
out.parent.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=str(out))
print("saved", out, len(bpy.data.objects), "objects")
