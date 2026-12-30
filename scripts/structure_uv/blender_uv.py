"""FYM-FS2 Blender worker: ONE mesh, ONE UV operator per process (house rule). Run as

    blender -b --factory-startup -P scripts/structure_uv/blender_uv.py -- IN.npz OUT.npy MODE

IN.npz holds V (n,3) float and F (m,3) int; MODE is `smart` (Smart UV Project, 66 deg, island margin 0.004: the
placeholder unwrap for non-structured regions and the Smart UV arm), `cube` (Cube Projection) or `cylinder` (Cylinder
Projection, aligned to the object, polar ZX). Writes the per-corner UVs (m,3,2) in face order to OUT.npy (faces are
built with from_pydata, so corner order = F's order). Exit 3 when the operator fails.
"""
import math
import sys

import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
src, dst, mode = argv[0], argv[1], argv[2]
d = np.load(src)
V, F = d["V"].astype(float), d["F"].astype(int)
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o, do_unlink=True)
me = bpy.data.meshes.new("m")
me.from_pydata(V.tolist(), [], F.tolist())
me.update()
me.uv_layers.new(name="UVMap")
ob = bpy.data.objects.new("m", me)
bpy.context.scene.collection.objects.link(ob)
bpy.context.view_layer.objects.active = ob
ob.select_set(True)
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
try:
    if mode == "smart":
        bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.004, area_weight=0.0,
                                 correct_aspect=True, scale_to_bounds=False)
    elif mode == "cube":
        bpy.ops.uv.cube_project(cube_size=1.0, correct_aspect=True, clip_to_bounds=False, scale_to_bounds=True)
    elif mode == "cylinder":
        bpy.ops.uv.cylinder_project(direction="ALIGN_TO_OBJECT", align="POLAR_ZX", radius=1.0, correct_aspect=True,
                                    clip_to_bounds=False, scale_to_bounds=True)
    else:
        raise ValueError(mode)
except Exception as e:  # noqa: BLE001
    print(f"blender_uv: {mode} failed: {e}", file=sys.stderr)
    sys.exit(3)
bpy.ops.object.mode_set(mode="OBJECT")
uv = np.zeros(len(me.loops) * 2, dtype=np.float64)
me.uv_layers.active.data.foreach_get("uv", uv)
np.save(dst, uv.reshape(len(F), 3, 2))
print(f"blender_uv: {mode} ok faces={len(F)}")
