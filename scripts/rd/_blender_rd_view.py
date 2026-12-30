"""FYM-RD1 side-by-side view: the source and one candidate per arm at ONE equal total budget, in a row, each with a
text label (arm, mesh bytes, map bytes, PSNR). Saves a self-contained .blend (images packed). Run by run_rd.py --step
view, one Blender at a time:

    orch-res run blender -- timeout -s KILL 900 prlimit --as=10000000000 blender -b --factory-startup \
        -P _blender_rd_view.py -- <job.json>
"""
import json
import os
import sys

import bpy
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "bake", "study"))
import _blender_study as st  # noqa: E402
import _blender_rd_render as rr  # noqa: E402  (vcol / height / clay handling, same as the measurement)


def main():
    job = json.load(open(sys.argv[sys.argv.index("--") + 1]))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    src = [o for o in st.import_any(job["source"]) if o.type == "MESH"]
    lo, hi, center, radius, diag = st.world_bbox(src)
    step = diag * 1.3
    cm = rr.new_clay() if job.get("clay") else None
    items = [dict(name="source", label="source (reference)", objs=src)]
    for c in job["cands"]:
        new = st.import_any(c["path"])
        objs = [o for o in new if o.type == "MESH"]
        for o in objs:
            mw = o.matrix_world.copy()
            o.parent = None
            o.matrix_world = mw
        for o in new:
            if o.type != "MESH":
                bpy.data.objects.remove(o, do_unlink=True)
        if c.get("vcol"):
            rr.vcol_material(objs, c.get("factors", {}))
        if c.get("drop_normal"):
            rr.drop_normal_maps(objs)
        if c.get("height"):
            rr.apply_height(objs, c["height"])
        items.append(dict(name=c["name"], label=c["label"], objs=objs))
    for k, it in enumerate(items):
        if cm is not None:
            for o in it["objs"]:
                if not o.data.materials:
                    o.data.materials.append(cm)
                for m in o.data.materials:
                    rr.clay_material(m)
        coll = bpy.data.collections.new(it["name"])
        bpy.context.scene.collection.children.link(coll)
        off = Vector((k * step, 0.0, 0.0))
        for o in it["objs"]:
            for c in list(o.users_collection):
                c.objects.unlink(o)
            coll.objects.link(o)
            o.location = o.location + off
        cu = bpy.data.curves.new(f"label_{k}", type="FONT")
        cu.body = it["label"]
        cu.size = diag * 0.045
        cu.align_x = "CENTER"
        t = bpy.data.objects.new(f"label_{k}", cu)
        coll.objects.link(t)
        t.location = center + off + Vector((0.0, 0.0, -0.62 * diag))
        t.rotation_euler = (1.5708, 0.0, 0.0)
    try:
        bpy.ops.file.pack_all()
    except Exception:
        pass
    bpy.ops.wm.save_as_mainfile(filepath=job["out_blend"], compress=True)


main()
