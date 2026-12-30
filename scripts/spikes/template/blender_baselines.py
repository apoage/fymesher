"""Headless Blender 5.3 baseline runner (Decimate Collapse + QuadriFlow) for FYM-T1.

Invoked ONLY via:
  orch-res run blender -- timeout -s KILL 900 blender -b --factory-startup \
      -P scripts/spikes/template/blender_baselines.py -- JOBS.json REPORT.json

Important coordinate note:
  - `.obj` files are imported/exported with identity axes (forward_axis='Y', up_axis='Z') so
    coordinates match `fymesher` and `trimesh` bit-for-bit (no Y/Z swap).
  - `.glb`/`.gltf` files are imported via `bpy.ops.import_scene.gltf`, converted to raw
    glTF-axis coordinates (undoing Blender's +90 deg X Y-up->Z-up conversion ONLY if needed?
    NO: to guarantee exact alignment with `fymesher bench-score`, the caller converts every
    input once to a canonical `.obj` in `fymesher`'s exact vertex frame before passing to Blender!).
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix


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


def _export_obj_identity(obj: bpy.types.Object, dst: Path, *, triangulate: bool) -> tuple[int, int, int]:
    dst.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    # Measure face stats before export
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(depsgraph)
    me = eval_obj.to_mesh()
    n_quad = n_tri = n_other = 0
    try:
        for p in me.polygons:
            k = len(p.vertices)
            if k == 4:
                n_quad += 1
            elif k == 3:
                n_tri += 1
            else:
                n_other += 1
    finally:
        eval_obj.to_mesh_clear()

    bpy.ops.wm.obj_export(
        filepath=str(dst),
        export_selected_objects=True,
        apply_modifiers=True,
        export_triangulated_mesh=triangulate,
        export_materials=False,
        export_uv=False,
        export_normals=False,
        forward_axis="Y",
        up_axis="Z",
    )
    return n_quad, n_tri, n_other


def _eval_tris(obj: bpy.types.Object) -> int:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(depsgraph)
    me = eval_obj.to_mesh()
    try:
        return sum(max(0, len(p.vertices) - 2) for p in me.polygons)
    finally:
        eval_obj.to_mesh_clear()


def _run_decimate_collapse(obj: bpy.types.Object, budget_tris: int) -> None:
    cur_tris = _eval_tris(obj)
    if cur_tris <= budget_tris:
        return
    mod = obj.modifiers.new("DecimateCollapse", type="DECIMATE")
    mod.decimate_type = "COLLAPSE"
    mod.use_collapse_triangulate = True
    ratio = max(1e-4, min(1.0, budget_tris / max(cur_tris, 1)))
    mod.ratio = ratio
    # Quick binary refinement if ratio slightly overshoots or undershoots
    lo, hi = 1e-4, 1.0
    for _ in range(5):
        t = _eval_tris(obj)
        if abs(t - budget_tris) <= max(10, int(0.015 * budget_tris)):
            break
        if t > budget_tris:
            hi = mod.ratio
            mod.ratio = max(lo, mod.ratio * (budget_tris / max(t, 1)) * 0.96)
        else:
            lo = mod.ratio
            mod.ratio = min(hi, 0.5 * (mod.ratio + hi))


def _run_quadriflow(obj: bpy.types.Object, budget_tris: int) -> None:
    target_quads = max(50, int(round(budget_tris / 2.0)))
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    # Try direct QuadriFlow first (requires manifold mesh)
    res = bpy.ops.object.quadriflow_remesh(
        use_mesh_symmetry=False,
        use_preserve_sharp=False,
        use_preserve_boundary=False,
        preserve_attributes=False,
        smooth_normals=False,
        mode="FACES",
        target_faces=target_quads,
        seed=0,
    )
    if "FINISHED" not in res:
        raise RuntimeError(f"quadriflow_remesh returned {res}")


def main() -> int:
    argv = sys.argv
    if "--" not in argv:
        print("Usage: blender -b --factory-startup -P blender_baselines.py -- JOBS.json REPORT.json", file=sys.stderr)
        return 2
    idx = argv.index("--") + 1
    jobs_path = Path(argv[idx])
    report_path = Path(argv[idx + 1])

    jobs = json.loads(jobs_path.read_text(encoding="utf-8"))
    results = []
    for job in jobs:
        jid = job["id"]
        arm = job["arm"]
        src = Path(job["in_obj"])
        dst = Path(job["out_obj"])
        budget = int(job["budget_tris"])
        t0 = time.perf_counter()
        rec = {"id": jid, "arm": arm, "budget_tris": budget, "out_obj": str(dst)}
        try:
            _clear_scene()
            obj = _import_obj_identity(src)
            if arm == "blender_decimate":
                _run_decimate_collapse(obj, budget)
                nq, nt, no = _export_obj_identity(obj, dst, triangulate=True)
            elif arm == "blender_quadriflow":
                _run_quadriflow(obj, budget)
                nq, nt, no = _export_obj_identity(obj, dst, triangulate=False)
            else:
                raise ValueError(f"unknown arm: {arm}")
            tot = nq + nt + no
            rec.update({
                "status": "ok",
                "quads": nq,
                "tris": nt,
                "ngons": no,
                "tris_equiv": 2 * nq + nt + 3 * no,
                "quad_share": (nq / tot) if tot > 0 else 0.0,
                "wall_s": round(time.perf_counter() - t0, 3),
            })
        except Exception as exc:
            rec.update({
                "status": "failed",
                "error": str(exc),
                "trace": traceback.format_exc()[-500:],
                "wall_s": round(time.perf_counter() - t0, 3),
            })
        results.append(rec)
        # Flush incremental progress
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
