"""Blender worker (FYM-X1b): ONE mesh, ONE setting per process.

blender -b --factory-startup -P blender_unwrap.py -- <job.npz> <out.npz>
job.npz: V (n,3), F (m,3), seams (k,2) vertex pairs (may be empty), setting = JSON string:
  {"op": "smart", "angle": 66, "island_margin": 0.0078, "pack": false, "pack_margin": 0.0039}
  {"op": "unwrap", "method": "ANGLE_BASED" | "MINIMUM_STRETCH" | "CONFORMAL", "pack_margin": 0.0039}
out.npz: uv (m,3,2) per triangle corner, seconds (unwrap + pack only).
"""
from __future__ import annotations

import json
import math
import sys
import time

import bpy
import numpy as np


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:]
    job, out = argv[0], argv[1]
    d = np.load(job)
    V, F, seams = d["V"], d["F"], d["seams"].reshape(-1, 2)
    st = json.loads(str(d["setting"]))
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    me = bpy.data.meshes.new("low")
    me.from_pydata(V.tolist(), [], F.tolist())
    me.update()
    assert len(me.polygons) == len(F), "Blender dropped faces"
    obj = bpy.data.objects.new("low", me)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    me.uv_layers.new(name="UVMap")
    if len(seams):
        sset = {(int(min(a, b)), int(max(a, b))) for a, b in seams}
        for e in me.edges:
            a, b = e.vertices
            e.use_seam = (min(a, b), max(a, b)) in sset
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    t0 = time.perf_counter()
    if st["op"] == "smart":
        bpy.ops.uv.smart_project(angle_limit=math.radians(st["angle"]), island_margin=st.get("island_margin", 0.0))
        if st.get("pack"):
            bpy.ops.uv.select_all(action="SELECT")
            bpy.ops.uv.pack_islands(shape_method="CONCAVE", margin_method="FRACTION", margin=st["pack_margin"],
                                    rotate=True, rotate_method="ANY")
    elif st["op"] == "unwrap":
        kw = {"method": st["method"], "margin_method": "FRACTION", "margin": st["pack_margin"], "fill_holes": True}
        if st["method"] == "MINIMUM_STRETCH":
            kw["iterations"] = int(st.get("iterations", 10))
            kw["no_flip"] = True
        bpy.ops.uv.unwrap(**kw)
        bpy.ops.uv.select_all(action="SELECT")
        bpy.ops.uv.pack_islands(shape_method="CONCAVE", margin_method="FRACTION", margin=st["pack_margin"],
                                rotate=True, rotate_method="ANY")
    else:
        raise SystemExit(f"unknown op {st['op']}")
    sec = time.perf_counter() - t0
    bpy.ops.object.mode_set(mode="OBJECT")
    uvl = me.uv_layers.active.data
    a = np.empty(len(uvl) * 2, dtype=np.float64)
    uvl.foreach_get("uv", a)
    a = a.reshape(-1, 2)
    starts = np.empty(len(me.polygons), dtype=np.int64)
    me.polygons.foreach_get("loop_start", starts)
    lv = np.empty(len(me.loops), dtype=np.int64)
    me.loops.foreach_get("vertex_index", lv)
    UV = np.empty((len(F), 3, 2))
    for k in range(3):
        UV[:, k] = a[starts + k]
        assert np.array_equal(lv[starts + k], F[:, k]), "loop order differs from the input faces"
    np.savez(out, uv=UV, seconds=sec)


main()
