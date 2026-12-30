"""FYM-Q7 viewing file: per model one row along +X (input | quad before | quad after ...), wireframe on, and behind each
mesh (at -Y) its clipped half + the cut curve (the same plane as sheet_blender.py: through the first mesh's bbox centre,
normal = the longer horizontal bbox axis). One model per Blender process: the script opens JOB["blend"] when it exists
and appends the model's collection, so a viewing file is built by one call per model.

  orch-res run blender -- timeout -s KILL 900 prlimit --as=10000000000 blender -b --factory-startup \
      -P scripts/quads_q7/view_blender.py -- JOB.json

JOB.json: {"blend": "Q7.blend", "model": "bust_2500", "row": 0, ["y": -80.0,] "items": [{"label": "input", "mesh": "a.glb"}, ...]}
"""
import json
import os
import sys

import bmesh
import bpy
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sheet_blender as SB  # noqa: E402  (loader + styling; its main() runs only as a script)


def main():
    job = json.load(open(sys.argv[sys.argv.index("--") + 1]))
    if os.path.exists(job["blend"]):
        bpy.ops.wm.open_mainfile(filepath=job["blend"])
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
    mats = {}
    for k, c in (("grey", SB.GREY), ("orange", SB.ORANGE), ("red", SB.RED), ("ink", SB.INK), ("green", SB.GREEN)):
        mats[k] = bpy.data.materials.get("q7_" + k) or SB.mat("q7_" + k, c)
        mats[k].diffuse_color = c
    col = bpy.data.collections.new(job["model"])
    bpy.context.scene.collection.children.link(col)
    obs = []
    for i, it in enumerate(job["items"]):
        ob = SB.load(it["mesh"], "%s|%s" % (job["model"], it["label"]))
        obs.append((it, ob))
    ob0 = obs[0][1]
    pts = [ob0.matrix_world @ Vector(c) for c in ob0.bound_box]
    lo = Vector([min(p[k] for p in pts) for k in range(3)])
    hi = Vector([max(p[k] for p in pts) for k in range(3)])
    c = (lo + hi) / 2
    ext = hi - lo
    step = max(ext) * 1.3
    cut_axis = max((0, 1), key=lambda k: ext[k])
    nrm = Vector([1.0 if k == cut_axis else 0.0 for k in range(3)])
    # rows of models with very different sizes: JOB["y"] (absolute) places the row; else row x 2.6 of this model's step
    base_y = job["y"] if "y" in job else -job.get("row", 0) * step * 2.6
    off0 = Vector((-c[0], -c[1], -lo[2]))  # each row starts at x = 0 and stands on z = 0
    for i, (it, ob) in enumerate(obs):
        me = ob.data
        me.materials.clear()
        me.materials.append(mats["grey"])
        me.materials.append(mats["orange"])
        poly = any(len(p.vertices) == 4 for p in me.polygons)
        for p in me.polygons:
            p.material_index = 1 if poly and len(p.vertices) == 3 else 0
        half, cut = SB.half_and_cut(ob, c, nrm, mats, 0.004 * ext.length)
        half.name = ob.name + "|half"
        off = off0 + Vector((i * step, base_y, 0.0))
        for o in (ob, half, cut):
            if o is None:
                continue
            for cc in list(o.users_collection):
                cc.objects.unlink(o)
            col.objects.link(o)
            o.show_wire = len(me.polygons) <= 60000
            o.show_all_edges = True
        ob.location = off
        half.location = off + Vector((0.0, -step * 1.2, 0.0))
        if cut is not None:
            cut.name = ob.name + "|cut"
            cut.location = half.location
    bpy.ops.wm.save_as_mainfile(filepath=job["blend"])
    print("VIEW", job["blend"], job["model"], len(obs))


main()
