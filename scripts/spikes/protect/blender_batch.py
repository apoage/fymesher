"""Batched headless Blender Decimate (COLLAPSE + PLANAR) worker for FYM-X1 baselines & sheet meshes.

Invoked ONLY via:
  orch-res run blender -- timeout -s KILL 900 blender -b --factory-startup -P scripts/spikes/protect/blender_batch.py -- JOBS.json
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


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _import_mesh(src: Path) -> None:
    ext = src.suffix.lower()
    if ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(src), forward_axis="Y", up_axis="Z")
    elif ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(src))
    else:
        raise RuntimeError(f"unsupported ext: {ext}")


def _merge_meshes() -> bpy.types.Object | None:
    deps = bpy.context.evaluated_depsgraph_get()
    objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not objs:
        return None
    bm_all = bmesh.new()
    for ob in objs:
        ev = ob.evaluated_get(deps)
        me = ev.to_mesh()
        try:
            if len(me.polygons) == 0:
                continue
            bm = bmesh.new()
            bm.from_mesh(me)
            bm.transform(ob.matrix_world)
            vmap = [bm_all.verts.new(v.co) for v in bm.verts]
            for f in bm.faces:
                try:
                    bm_all.faces.new([vmap[v.index] for v in f.verts])
                except ValueError:
                    pass
            bm.free()
        finally:
            ev.to_mesh_clear()
    bmesh.ops.remove_doubles(bm_all, verts=bm_all.verts, dist=0.0)
    bmesh.ops.triangulate(bm_all, faces=bm_all.faces[:])
    bm_all.verts.index_update()
    bm_all.faces.index_update()
    for ob in list(bpy.context.scene.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    me_new = bpy.data.meshes.new("Work")
    bm_all.to_mesh(me_new)
    bm_all.free()
    ob_new = bpy.data.objects.new("Work", me_new)
    bpy.context.scene.collection.objects.link(ob_new)
    bpy.context.view_layer.objects.active = ob_new
    ob_new.select_set(True)
    return ob_new


def _eval_tri_count(ob: bpy.types.Object) -> int:
    deps = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(deps)
    me = ev.to_mesh()
    try:
        return sum(max(0, len(p.vertices) - 2) for p in me.polygons)
    finally:
        ev.to_mesh_clear()


def _export_obj(ob: bpy.types.Object, dst: Path) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    ob.select_set(True)
    bpy.context.view_layer.objects.active = ob
    # Export evaluated triangulated mesh with exact identity axes matching our welded OBJs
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
    return _eval_tri_count(ob)


def _apply_collapse(ob: bpy.types.Object, budget: int) -> None:
    cur = _eval_tri_count(ob)
    if cur <= budget or cur <= 0:
        return
    mod = ob.modifiers.new("DecCollapse", "DECIMATE")
    mod.decimate_type = "COLLAPSE"
    mod.use_collapse_triangulate = True
    mod.ratio = max(1e-4, min(1.0, float(budget) / float(cur)))
    bpy.context.view_layer.update()
    # One-step ratio refinement if Blender overshoots slightly
    got = _eval_tri_count(ob)
    if got > int(1.02 * budget) and got > 0:
        mod.ratio = max(1e-4, mod.ratio * (float(budget) / float(got)))
        bpy.context.view_layer.update()


def _apply_planar(ob: bpy.types.Object, budget: int, angle_deg: float = 5.0) -> None:
    mod_p = ob.modifiers.new("DecPlanar", "DECIMATE")
    mod_p.decimate_type = "DISSOLVE"
    mod_p.angle_limit = math.radians(angle_deg)
    mod_p.use_dissolve_boundaries = False
    bpy.context.view_layer.update()
    bpy.ops.object.modifier_apply(modifier=mod_p.name)
    # Triangulate dissolved n-gons, then finish down to budget with COLLAPSE if still above
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.to_mesh(ob.data)
    bm.free()
    ob.data.update()
    _apply_collapse(ob, budget)


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    if not argv:
        print("usage: blender -b --factory-startup -P blender_batch.py -- JOBS.json", file=sys.stderr)
        return 2
    jobs = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    results = []
    for j in jobs:
        t0 = time.monotonic()
        out_p = Path(j["out"])
        arm = j["arm"]
        budget = int(j["budget"])
        rec = {"id": j.get("id", out_p.stem), "arm": arm, "budget": budget, "out": str(out_p), "ok": False}
        try:
            if j.get("resume") and out_p.is_file() and out_p.stat().st_size > 100:
                rec["ok"] = True
                rec["skipped"] = True
                results.append(rec)
                continue
            _clear_scene()
            _import_mesh(Path(j["mesh"]))
            ob = _merge_meshes()
            if ob is None:
                rec["error"] = "no_mesh"
            else:
                if arm == "bl_collapse":
                    _apply_collapse(ob, budget)
                elif arm == "bl_planar":
                    _apply_planar(ob, budget, angle_deg=float(j.get("angle_deg", 5.0)))
                else:
                    raise ValueError(f"unknown arm {arm}")
                tris = _export_obj(ob, out_p)
                rec["tris_out"] = int(tris)
                rec["ok"] = out_p.is_file() and tris > 0
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"
            traceback.print_exc(limit=3)
        rec["wall_s"] = round(time.monotonic() - t0, 3)
        results.append(rec)
    rep_path = Path(argv[1]) if len(argv) >= 2 else Path(argv[0]).with_suffix(".results.json")
    rep_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    ok_n = sum(1 for r in results if r["ok"])
    print(f"BLENDER_BATCH_DONE: {ok_n}/{len(results)} ok -> {rep_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
