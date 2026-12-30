"""Blender side of FYM-Q2: one arm on one model at one budget, run as

    blender -b --factory-startup -P _blender_arm.py -- <input> <out.obj> <arm> <target_quads> <result.json>

arm: roundtrip | qf_default | qf_sharp | voxel_quads
Prep (what an artist does first, same for every arm): import, join all mesh objects, apply transforms,
merge by distance (1e-6 x bbox diagonal), recalculate normals outside. Output: OBJ (polygons kept),
exported with the importer's axis defaults so the file is in the input's frame.
"""
import json
import math
import resource
import sys
import time

import bpy
import bmesh
from mathutils import Vector


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def import_mesh(path):
    low = path.lower()
    if low.endswith(".obj"):
        bpy.ops.wm.obj_import(filepath=path)
    elif low.endswith(".glb") or low.endswith(".gltf"):
        bpy.ops.import_scene.gltf(filepath=path)
    elif low.endswith(".ply"):
        bpy.ops.wm.ply_import(filepath=path)
    elif low.endswith(".stl"):
        bpy.ops.wm.stl_import(filepath=path)
    else:
        raise SystemExit("unsupported input " + path)
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        raise SystemExit("no mesh objects")
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    # glTF hierarchies: make objects standalone with their world transform before joining
    bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
    if len(meshes) > 1:
        bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    for m in list(ob.modifiers):
        bpy.ops.object.modifier_apply(modifier=m.name)
    return ob


def prep(ob):
    me = ob.data
    xs = [v.co for v in me.vertices]
    lo = Vector((min(c.x for c in xs), min(c.y for c in xs), min(c.z for c in xs)))
    hi = Vector((max(c.x for c in xs), max(c.y for c in xs), max(c.z for c in xs)))
    diag = (hi - lo).length
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6 * diag)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    area = sum(f.calc_area() for f in bm.faces)
    bm.to_mesh(me)
    bm.free()
    me.update()
    return diag, area


def counts(ob):
    me = ob.data
    q = sum(1 for p in me.polygons if len(p.vertices) == 4)
    t = sum(1 for p in me.polygons if len(p.vertices) == 3)
    n = len(me.polygons) - q - t
    return {"faces": len(me.polygons), "quads": q, "tris": t, "ngons": n, "verts": len(me.vertices)}


def snapshot(ob):
    return ob.data.copy()


def restore(ob, me_copy):
    old = ob.data
    ob.data = me_copy.copy()
    bpy.data.meshes.remove(old)


def quadriflow(ob, target, sharp):
    t0 = time.monotonic()
    res = bpy.ops.object.quadriflow_remesh(
        mode="FACES", target_faces=int(target), use_preserve_sharp=sharp,
        use_preserve_boundary=sharp, use_mesh_symmetry=False, seed=0)
    dt = time.monotonic() - t0
    return res, dt


def voxel_quads(ob, target, area, base_mesh, log):
    # voxel remesh gives ~area / s^2 quads; refine s on the measured count (<= 5 tries, keep the closest)
    s = math.sqrt(area / float(target))
    best = None
    t0 = time.monotonic()
    for it in range(5):
        restore(ob, base_mesh)
        ob.data.remesh_voxel_size = s
        ob.data.remesh_voxel_adaptivity = 0.0
        bpy.ops.object.voxel_remesh()
        f = len(ob.data.polygons)
        log.append({"voxel_size": s, "faces": f})
        err = abs(f - target) / float(target)
        if best is None or err < best[0]:
            best = (err, s)
        if err <= 0.03 or f == 0:
            break
        s = s * math.sqrt(f / float(target))
    if log[-1]["voxel_size"] != best[1]:
        restore(ob, base_mesh)
        ob.data.remesh_voxel_size = best[1]
        bpy.ops.object.voxel_remesh()
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.tris_convert_to_quads()
    bpy.ops.object.mode_set(mode="OBJECT")
    return time.monotonic() - t0, best[1]


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    inp, out_obj, arm, target, res_json = argv[0], argv[1], argv[2], int(argv[3]), argv[4]
    bpy.ops.wm.read_factory_settings(use_empty=True)
    rec = {"arm": arm, "target_quads": target, "blender": bpy.app.version_string, "ok": False}
    t_all = time.monotonic()
    try:
        ob = import_mesh(inp)
        diag, area = prep(ob)
        rec["input"] = counts(ob)
        rec["prep"] = {"diag": diag, "area": area}
        rec["rss_after_import_mb"] = rss_mb()
        if arm == "roundtrip":
            dt = 0.0
        elif arm in ("qf_default", "qf_sharp"):
            res, dt = quadriflow(ob, target, arm == "qf_sharp")
            rec["op_result"] = sorted(res)
            if "FINISHED" not in res or len(ob.data.polygons) == 0:
                raise RuntimeError("quadriflow did not finish: %s" % sorted(res))
            if rec["input"]["faces"] == len(ob.data.polygons) and counts(ob) == rec["input"]:
                raise RuntimeError("quadriflow left the mesh unchanged (failed)")
        elif arm == "voxel_quads":
            base = snapshot(ob)
            log = []
            dt, vs = voxel_quads(ob, target, area, base, log)
            rec["voxel_log"] = log
            rec["voxel_size"] = vs
        else:
            raise SystemExit("unknown arm " + arm)
        rec["op_seconds"] = dt
        rec["output"] = counts(ob)
        bpy.ops.object.select_all(action="DESELECT")
        ob.select_set(True)
        bpy.ops.wm.obj_export(filepath=out_obj, export_selected_objects=True, export_materials=False,
                              export_uv=False, export_normals=False, apply_modifiers=True,
                              export_triangulated_mesh=False)
        rec["ok"] = True
    except Exception as e:  # failures are results
        rec["error"] = "%s: %s" % (type(e).__name__, str(e)[:400])
    rec["seconds_total"] = time.monotonic() - t_all
    rec["peak_rss_mb"] = rss_mb()
    with open(res_json, "w") as f:
        json.dump(rec, f, indent=1)


main()
