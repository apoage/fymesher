"""Headless Blender baseline worker (`bl_collapse` and `bl_planar`) for FYM-S2.

Invoked ONLY via:
  orch-res run blender -- timeout -s KILL 900 blender -b --factory-startup -P scripts/spikes/structure/blender_baseline.py -- JOBS.json REPORT.json

Imports and exports `.obj` with explicit identity axes (`forward_axis='Y', up_axis='Z'`) so vertex coordinates
match `fymesher` and `structure_arm.py` bit-for-bit with zero 90-degree Y/Z axis swaps.
"""
from __future__ import annotations

import json
import math
import sys
import time
import traceback
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix

BUDGET_TOL = 1.02


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _import_obj_identity(src: Path) -> bpy.types.Object:
    bpy.ops.wm.obj_import(filepath=str(src), forward_axis="Y", up_axis="Z")
    depsgraph = bpy.context.evaluated_depsgraph_get()
    mesh_objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not mesh_objs:
        raise RuntimeError(f"no mesh imported from {src}")
    bm_all = bmesh.new()
    for obj in mesh_objs:
        eval_obj = obj.evaluated_get(depsgraph)
        me = eval_obj.to_mesh()
        try:
            if len(me.polygons) == 0:
                continue
            bm_p = bmesh.new()
            bm_p.from_mesh(me)
            bm_p.transform(obj.matrix_world)
            vmap = [bm_all.verts.new(v.co) for v in bm_p.verts]
            for f in bm_p.faces:
                try:
                    bm_all.faces.new([vmap[v.index] for v in f.verts])
                except ValueError:
                    pass
            bm_p.free()
        finally:
            eval_obj.to_mesh_clear()
    bmesh.ops.remove_doubles(bm_all, verts=bm_all.verts, dist=0.0)
    bm_all.verts.index_update()
    bm_all.faces.index_update()
    for obj in list(bpy.context.scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    me_new = bpy.data.meshes.new("Work")
    bm_all.to_mesh(me_new)
    bm_all.free()
    me_new.update()
    ob = bpy.data.objects.new("Work", me_new)
    bpy.context.collection.objects.link(ob)
    ob.matrix_world = Matrix.Identity(4)
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    return ob


def _export_obj_identity(obj: bpy.types.Object, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.wm.obj_export(
        filepath=str(dst),
        export_selected_objects=True,
        apply_modifiers=True,
        export_triangulated_mesh=True,
        export_materials=False,
        export_uv=False,
        export_normals=False,
        forward_axis="Y",
        up_axis="Z",
    )


def _eval_tris(obj: bpy.types.Object) -> int:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(depsgraph)
    me = eval_obj.to_mesh()
    try:
        return sum(max(0, len(p.vertices) - 2) for p in me.polygons)
    finally:
        eval_obj.to_mesh_clear()


def _apply_collapse(obj: bpy.types.Object, budget: int) -> dict:
    tris_before = _eval_tris(obj)
    if tris_before <= budget:
        return {"ratio": 1.0, "tris_before": tris_before}
    mod = obj.modifiers.new(name="DecimateCollapse", type="DECIMATE")
    mod.decimate_type = "COLLAPSE"
    mod.use_collapse_triangulate = True
    ratio = max(1e-6, min(1.0, float(budget) / float(tris_before)))
    mod.ratio = ratio
    tris_now = _eval_tris(obj)
    max_tris = int(math.floor(budget * BUDGET_TOL))
    lo, hi = 0.0, 1.0
    if tris_now > max_tris:
        hi = ratio
    elif tris_now < budget * 0.95:
        lo = ratio
    best_ratio, best_tris = ratio, tris_now
    if tris_now > max_tris or tris_now < budget * 0.92:
        for _ in range(8):
            if tris_now > max_tris:
                hi = ratio
                ratio = 0.5 * (lo + hi)
            elif tris_now < budget:
                lo = ratio
                ratio = 0.5 * (lo + hi)
            else:
                break
            mod.ratio = max(1e-6, min(1.0, ratio))
            tris_now = _eval_tris(obj)
            if 0 < tris_now <= max_tris:
                if best_tris > max_tris or best_tris == 0 or tris_now > best_tris:
                    best_ratio, best_tris = mod.ratio, tris_now
            elif best_tris == 0 or (best_tris > max_tris and tris_now < best_tris):
                best_ratio, best_tris = mod.ratio, tris_now
        mod.ratio = best_ratio
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod.name)
    return {"ratio": round(float(best_ratio), 6), "tris_before": tris_before}


def _apply_planar(obj: bpy.types.Object, budget: int) -> dict:
    tris_before = _eval_tris(obj)
    if tris_before <= budget:
        return {"angle_deg": 0.0, "tris_after_planar": tris_before}
    max_tris = int(math.floor(budget * BUDGET_TOL))
    mod = obj.modifiers.new(name="DecimatePlanar", type="DECIMATE")
    mod.decimate_type = "DISSOLVE"
    mod.use_dissolve_boundaries = False
    lo_deg, hi_deg = 0.5, 30.0
    mod.angle_limit = math.radians(hi_deg)
    tris_hi = _eval_tris(obj)
    if 0 < tris_hi <= max_tris:
        chosen = hi_deg
        log_lo, log_hi = math.log(lo_deg), math.log(hi_deg)
        for _ in range(8):
            mid = math.exp(0.5 * (log_lo + log_hi))
            mod.angle_limit = math.radians(mid)
            t = _eval_tris(obj)
            if 0 < t <= max_tris:
                chosen = mid
                log_hi = math.log(mid)
            elif t == 0:
                log_hi = math.log(mid)
            else:
                log_lo = math.log(mid)
    elif tris_hi > max_tris:
        chosen = hi_deg
    else:
        chosen = lo_deg
        log_lo, log_hi = math.log(lo_deg), math.log(hi_deg)
        for _ in range(8):
            mid = math.exp(0.5 * (log_lo + log_hi))
            mod.angle_limit = math.radians(mid)
            t = _eval_tris(obj)
            if t > 0:
                chosen = mid
                log_lo = math.log(mid)
            else:
                log_hi = math.log(mid)
    mod.angle_limit = math.radians(chosen)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod.name)
    tris_after = _eval_tris(obj)
    info = {"angle_deg": round(float(chosen), 3), "tris_after_planar": tris_after}
    if tris_after > max_tris:
        info["collapse"] = _apply_collapse(obj, budget)
    return info


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    if len(argv) < 2:
        print("usage: blender -b --factory-startup -P blender_baseline.py -- JOBS.json REPORT.json", file=sys.stderr)
        return 2
    jobs = json.loads(Path(argv[0]).read_text())
    rep_path = Path(argv[1])
    results = []
    for job in jobs:
        t0 = time.monotonic()
        arm = job["arm"]
        src = Path(job["input"])
        dst = Path(job["output"])
        budget = max(4, int(job["budget"]))
        entry = {"id": job.get("id", dst.stem), "arm": arm, "budget": budget, "output": str(dst)}
        try:
            _clear_scene()
            ob = _import_obj_identity(src)
            if arm == "bl_collapse":
                info = _apply_collapse(ob, budget)
            elif arm == "bl_planar":
                info = _apply_planar(ob, budget)
            else:
                raise ValueError(f"unknown arm: {arm}")
            tris_out = _eval_tris(ob)
            if tris_out == 0:
                raise RuntimeError("decimation collapsed mesh to 0 triangles")
            _export_obj_identity(ob, dst)
            entry.update({"ok": True, "tris": tris_out, "info": info, "seconds": round(time.monotonic() - t0, 3)})
        except Exception as exc:
            entry.update({"ok": False, "error": str(exc), "trace": traceback.format_exc(limit=3), "seconds": round(time.monotonic() - t0, 3)})
        results.append(entry)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(results, indent=2))
    print(f"BLENDER_BASELINE_DONE: {sum(r['ok'] for r in results)}/{len(results)} ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
