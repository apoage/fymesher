"""Blender side of the FYM-RD1 height-map bake (arm e: coarse base + displacement). Run only by run_rd.py:

    orch-res run blender -- timeout -s KILL 900 prlimit --as=10000000000 blender -b --factory-startup \
        -P _blender_rd_disp.py -- <job.json>

Uses Cycles' own selected-to-active EMIT bake (the bake scripts/bake/bake.py drives) with three emission shaders and
float images, so no ray caster of our own:
  1. HIGH -> LOW selected-to-active: emission = 0.1 + 0.8 (P - lo) / ext (world position of the hit on the high;
     the 0.1 offset keeps a hit apart from an untouched black texel). Cage: ray origin pushed out by `cage` (model
     units), rays reach 2 x cage: the bake.py `--cage auto` rule (2 % of the high's bounding-box diagonal).
  2. LOW on itself: the same position code of the low surface point.
  3. LOW on itself: emission = 0.5 + 0.5 N (the interpolated smooth normal = the ray direction of pass 1).
The low is merged by distance (1e-6 x its diagonal) and shaded smooth first, exactly as the renderer does before the
Displace modifier, so the bake ray direction and the displacement direction are the same normal field.
Writes job["out_npz"]: float32 arrays hi_pos, lo_pos, lo_nrm (size x size x 3), lo, ext.
"""
import json
import os
import sys

import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "bake", "study"))
import _blender_study as st  # noqa: E402


def emission_material(name, lo, ext, kind):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    a = nt.nodes.new("ShaderNodeVectorMath")
    b = nt.nodes.new("ShaderNodeVectorMath")
    if kind == "pos":
        a.operation = "SUBTRACT"
        a.inputs[1].default_value = lo
        nt.links.new(geo.outputs["Position"], a.inputs[0])
        b.operation = "MULTIPLY_ADD"
        b.inputs[1].default_value = tuple(0.8 / e for e in ext)
        b.inputs[2].default_value = (0.1, 0.1, 0.1)
    else:
        a.operation = "NORMALIZE"
        nt.links.new(geo.outputs["Normal"], a.inputs[0])
        b.operation = "MULTIPLY_ADD"
        b.inputs[1].default_value = (0.5, 0.5, 0.5)
        b.inputs[2].default_value = (0.5, 0.5, 0.5)
    nt.links.new(a.outputs[0], b.inputs[0])
    nt.links.new(b.outputs[0], em.inputs["Color"])
    em.inputs["Strength"].default_value = 1.0
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    return m


def set_material(objs, m):
    for o in objs:
        o.data.materials.clear()
        o.data.materials.append(m)


def target_image(objs, img):
    for o in objs:
        for m in o.data.materials:
            nt = m.node_tree
            n = nt.nodes.new("ShaderNodeTexImage")
            n.image = img
            for x in nt.nodes:
                x.select = False
            n.select = True
            nt.nodes.active = n


def main():
    job = json.load(open(sys.argv[sys.argv.index("--") + 1]))
    size = int(job["size"])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 1
    sc.cycles.use_denoising = False
    high = [o for o in st.import_any(job["high"]) if o.type == "MESH"]
    for o in high:  # keep the world transform before the parent empties are removed
        mw = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = mw
    for o in list(bpy.data.objects):
        if o.type != "MESH":
            bpy.data.objects.remove(o, do_unlink=True)
    lo_b, hi_b, _, _, diag = st.world_bbox(high)
    lo = tuple(lo_b)
    ext = tuple(max(hi_b[k] - lo_b[k], 1e-9) for k in range(3))
    low_new = [o for o in st.import_any(job["low"]) if o.type == "MESH"]
    for o in low_new:
        mw = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = mw
    for o in list(bpy.data.objects):
        if o.type != "MESH":
            bpy.data.objects.remove(o, do_unlink=True)
    low = st.joined_copy(low_new, "RDLow")
    st.remove_objects(low_new)
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(low.data)
    ldiag = max((max(v.co[k] for v in bm.verts) - min(v.co[k] for v in bm.verts)) for k in range(3)) or 1.0
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6 * ldiag)
    bm.to_mesh(low.data)
    bm.free()
    for p in low.data.polygons:
        p.use_smooth = True
    try:
        low.data.free_normals_split()
    except Exception:
        pass
    try:
        bpy.context.view_layer.objects.active = low
        bpy.ops.mesh.customdata_custom_splitnormals_clear()
    except Exception:
        pass
    cage = float(job.get("cage") or 0.02 * diag)
    set_material(high, emission_material("RDHiPos", lo, ext, "pos"))
    out = {}
    for key, kind, s2a in (("hi_pos", "pos", True), ("lo_pos", "pos", False), ("lo_nrm", "nrm", False)):
        img = bpy.data.images.new(key, size, size, alpha=False, float_buffer=True)
        img.colorspace_settings.name = "Non-Color"
        img.pixels.foreach_set(np.zeros(size * size * 4, dtype=np.float32))
        set_material([low], emission_material("RDLo" + key, lo, ext, kind))
        target_image([low], img)
        bpy.ops.object.select_all(action="DESELECT")
        for o in high:
            o.select_set(s2a)
        low.select_set(True)
        bpy.context.view_layer.objects.active = low
        for o in high:
            o.hide_render = not s2a
        bpy.ops.object.bake(type="EMIT", use_selected_to_active=s2a, cage_extrusion=cage if s2a else 0.0,
                            max_ray_distance=2.0 * cage if s2a else 0.0, margin=0, use_clear=True)
        a = np.empty(size * size * 4, dtype=np.float32)
        img.pixels.foreach_get(a)
        out[key] = a.reshape(size, size, 4)[::-1, :, :3].copy()  # Blender rows bottom-up -> image rows top-down
    np.savez_compressed(job["out_npz"], lo=np.array(lo, np.float32), ext=np.array(ext, np.float32),
                        cage=np.float32(cage), **out)


main()
