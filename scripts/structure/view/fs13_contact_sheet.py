"""FYM-FS13 contact sheet: Workbench render (material colours, front orthographic) of the FS13 viewing file.

    blender -b -P scripts/structure/view/fs13_contact_sheet.py -- FS13.blend OUT.png [ROW ...]

ROW given: only those rows (object names r<ROW>_...) are shown, framed alone (one sheet per row)."""
import sys

import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
blend, png, rows = argv[0], argv[1], argv[2:]
bpy.ops.wm.open_mainfile(filepath=blend)
sc = bpy.context.scene
keep = [o for o in sc.objects if not rows or any(o.name.startswith(f"r{r}_") for r in rows)]
for o in sc.objects:
    o.hide_render = o not in keep
pts = [o.matrix_world @ Vector(c) for o in keep if o.type in ("MESH", "FONT") for c in o.bound_box]
lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
cam_data = bpy.data.cameras.new("sheet_cam")
cam_data.type = "ORTHO"
cam_data.ortho_scale = max(hi.x - lo.x, hi.z - lo.z) * 1.05
cam = bpy.data.objects.new("sheet_cam", cam_data)
sc.collection.objects.link(cam)
cam.location = ((lo.x + hi.x) / 2, lo.y - 10.0, (lo.z + hi.z) / 2)
cam.rotation_euler = (1.5708, 0.0, 0.0)
sc.camera = cam
sc.render.engine = "BLENDER_WORKBENCH"
sc.display.shading.color_type = "MATERIAL"
sc.display.shading.light = "STUDIO"
w = 2400
sc.render.resolution_x = w
sc.render.resolution_y = max(200, int(w * (hi.z - lo.z) / max(hi.x - lo.x, 1e-9)))
sc.render.filepath = png
bpy.ops.render.render(write_still=True)
print("wrote", png)
