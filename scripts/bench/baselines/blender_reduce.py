"""Headless Blender mesh-reduction worker for FYM-B1 benchmark arms.

Run ONLY via:
  orch-res run blender -- timeout -s KILL 900 blender -b --factory-startup -P scripts/bench/baselines/blender_reduce.py -- \
    --arm <bl_collapse|bl_collapse_tri|bl_planar|bl_unsubdiv|bl_voxel|bl_quadriflow> \
    --input <mesh.obj|.glb|.gltf> --output <out.glb|.obj> --budget <tris>

Prints one JSON line prefixed with `FYMESHER_BLENDER_JSON:` on stdout.
Exit codes:
  0 = ok (output mesh written)
  3 = not_applicable (e.g. bl_unsubdiv on a mesh where Un-Subdivide does not reduce faces)
  2 = arm error / invalid arguments / failure
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix

JSON_PREFIX = "FYMESHER_BLENDER_JSON:"
BUDGET_TOL = 1.02


def _emit(payload: dict) -> None:
    print(f"{JSON_PREFIX}{json.dumps(payload, sort_keys=True)}", flush=True)


def _import_mesh(src: Path) -> None:
    ext = src.suffix.lower()
    if ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(src))
    elif ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(src))
    elif ext == ".ply":
        bpy.ops.wm.ply_import(filepath=str(src))
    elif ext == ".stl":
        bpy.ops.wm.stl_import(filepath=str(src))
    else:
        raise RuntimeError(f"unsupported input extension: {ext}")


def _export_mesh(obj: bpy.types.Object, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    ext = dst.suffix.lower()
    if ext == ".glb":
        bpy.ops.export_scene.gltf(
            filepath=str(dst),
            export_format="GLB",
            use_selection=True,
            export_apply=True,
            export_materials="NONE",
            export_texcoords=False,
            export_normals=False,
            export_yup=True,
        )
    elif ext == ".obj":
        bpy.ops.wm.obj_export(
            filepath=str(dst),
            export_selected_objects=True,
            apply_modifiers=True,
            export_triangulated_mesh=True,
            export_materials=False,
            export_uv=False,
            export_normals=False,
        )
    else:
        raise RuntimeError(f"unsupported output extension: {ext}")


def _merge_scene_meshes() -> bpy.types.Object:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    mesh_objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not mesh_objs:
        raise RuntimeError("no MESH objects imported")

    bm_all = bmesh.new()
    for obj in mesh_objs:
        eval_obj = obj.evaluated_get(depsgraph)
        me = eval_obj.to_mesh()
        try:
            if len(me.polygons) == 0:
                continue
            bm_part = bmesh.new()
            bm_part.from_mesh(me)
            bm_part.transform(obj.matrix_world)
            # Copy geometry into combined bmesh.
            vmap = [bm_all.verts.new(v.co) for v in bm_part.verts]
            for f in bm_part.faces:
                fverts = [vmap[v.index] for v in f.verts]
                try:
                    bm_all.faces.new(fverts)
                except ValueError:
                    pass
            bm_part.free()
        finally:
            eval_obj.to_mesh_clear()

    # Exact duplicate vertex merge (matches fymesher's default exact weld on load).
    bmesh.ops.remove_doubles(bm_all, verts=bm_all.verts, dist=0.0)
    bm_all.verts.index_update()
    bm_all.faces.index_update()

    # Clear imported objects and build one clean object at identity transform.
    for obj in list(bpy.context.scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    new_mesh = bpy.data.meshes.new("BenchMerged")
    bm_all.to_mesh(new_mesh)
    bm_all.free()
    new_mesh.update()

    merged = bpy.data.objects.new("BenchMerged", new_mesh)
    bpy.context.collection.objects.link(merged)
    merged.matrix_world = Matrix.Identity(4)
    bpy.ops.object.select_all(action="DESELECT")
    merged.select_set(True)
    bpy.context.view_layer.objects.active = merged
    return merged


def _eval_tri_stats(obj: bpy.types.Object) -> tuple[int, int, int, int]:
    """Return `(tris_after_triangulate, polys, quads, ngons)` on evaluated object."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(depsgraph)
    me = eval_obj.to_mesh()
    try:
        polys = len(me.polygons)
        tris = 0
        quads = 0
        ngons = 0
        for p in me.polygons:
            k = len(p.vertices)
            if k >= 3:
                tris += k - 2
            if k == 4:
                quads += 1
            elif k > 4:
                ngons += 1
        return tris, polys, quads, ngons
    finally:
        eval_obj.to_mesh_clear()


def _mesh_bbox_area(obj: bpy.types.Object) -> tuple[float, float]:
    me = obj.data
    if not me.vertices:
        return 0.0, 0.0
    xs = [v.co.x for v in me.vertices]
    ys = [v.co.y for v in me.vertices]
    zs = [v.co.z for v in me.vertices]
    dx = max(xs) - min(xs)
    dy = max(ys) - min(ys)
    dz = max(zs) - min(zs)
    diag = math.sqrt(dx * dx + dy * dy + dz * dz)
    area = sum(p.area for p in me.polygons)
    return diag, area


def _apply_collapse(obj: bpy.types.Object, budget: int, *, triangulate: bool) -> dict:
    tris_before = _eval_tri_stats(obj)[0]
    if tris_before <= budget:
        return {"ratio": 1.0, "tris_before": tris_before, "triangulate": triangulate}
    mod = obj.modifiers.new(name="DecimateCollapse", type="DECIMATE")
    mod.decimate_type = "COLLAPSE"
    mod.use_collapse_triangulate = triangulate
    ratio = max(1e-6, min(1.0, float(budget) / float(tris_before)))
    mod.ratio = ratio
    tris_now = _eval_tri_stats(obj)[0]

    # Refine ratio up to 6 steps if Blender stopped slightly above 1.02 * budget or undershot heavily.
    max_tris = int(math.floor(budget * BUDGET_TOL))
    lo, hi = 0.0, 1.0
    if tris_now > max_tris:
        hi = ratio
    elif tris_now < budget * 0.95:
        lo = ratio
    best_ratio = ratio
    best_tris = tris_now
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
            tris_now = _eval_tri_stats(obj)[0]
            if 0 < tris_now <= max_tris:
                if best_tris > max_tris or best_tris == 0 or tris_now > best_tris:
                    best_ratio = mod.ratio
                    best_tris = tris_now
            elif best_tris == 0 or (best_tris > max_tris and tris_now < best_tris):
                best_ratio = mod.ratio
                best_tris = tris_now
        mod.ratio = best_ratio

    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod.name)
    return {"ratio": round(float(best_ratio), 6), "tris_before": tris_before, "triangulate": triangulate}


def _run_planar(obj: bpy.types.Object, budget: int) -> dict:
    tris_before = _eval_tri_stats(obj)[0]
    if tris_before <= budget:
        return {"angle_deg": 0.0, "tris_after_planar": tris_before}
    max_tris = int(math.floor(budget * BUDGET_TOL))

    mod = obj.modifiers.new(name="DecimatePlanar", type="DECIMATE")
    mod.decimate_type = "DISSOLVE"
    mod.use_dissolve_boundaries = False

    # Binary search angle_limit in [0.5 deg, 30.0 deg] on log scale.
    # Want smallest angle achieving <= max_tris; if 30 deg is still > max_tris, take 30 deg (unless it nukes mesh).
    lo_deg, hi_deg = 0.5, 30.0
    chosen_deg = 5.0
    mod.angle_limit = math.radians(hi_deg)
    tris_hi = _eval_tri_stats(obj)[0]

    if tris_hi <= max_tris and tris_hi > 0:
        # Search for smallest angle in [lo_deg, hi_deg] with 0 < tris <= max_tris.
        chosen_deg = hi_deg
        log_lo, log_hi = math.log(lo_deg), math.log(hi_deg)
        for _ in range(8):
            mid = math.exp(0.5 * (log_lo + log_hi))
            mod.angle_limit = math.radians(mid)
            t = _eval_tri_stats(obj)[0]
            if 0 < t <= max_tris:
                chosen_deg = mid
                log_hi = math.log(mid)
            elif t == 0:
                log_hi = math.log(mid)
            else:
                log_lo = math.log(mid)
    elif tris_hi > max_tris:
        # Even 30 deg leaves > budget; cap at 15 deg if 30 deg reduces barely more than 15 deg, else keep 30 deg.
        chosen_deg = hi_deg
    else:
        # 30 deg collapsed to 0 faces: back off until > 0 faces survive.
        chosen_deg = lo_deg
        log_lo, log_hi = math.log(lo_deg), math.log(hi_deg)
        for _ in range(8):
            mid = math.exp(0.5 * (log_lo + log_hi))
            mod.angle_limit = math.radians(mid)
            t = _eval_tri_stats(obj)[0]
            if t > 0:
                chosen_deg = mid
                log_lo = math.log(mid)
            else:
                log_hi = math.log(mid)

    mod.angle_limit = math.radians(chosen_deg)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod.name)
    tris_after_planar = _eval_tri_stats(obj)[0]

    collapse_info = None
    if tris_after_planar > max_tris:
        collapse_info = _apply_collapse(obj, budget, triangulate=True)

    return {
        "angle_deg": round(chosen_deg, 4),
        "tris_after_planar": tris_after_planar,
        "collapse": collapse_info,
    }


def _run_unsubdiv(obj: bpy.types.Object, budget: int) -> tuple[bool, dict]:
    tris_before = _eval_tri_stats(obj)[0]
    if tris_before <= budget:
        return True, {"iterations": 0, "tris_after_unsubdiv": tris_before}
    max_tris = int(math.floor(budget * BUDGET_TOL))

    mod = obj.modifiers.new(name="DecimateUnsubdiv", type="DECIMATE")
    mod.decimate_type = "UNSUBDIV"

    # Probe iterations 2, 4, 6, 8 (and 1 if 2 doesn't reduce) to see if un-subdivide applies.
    best_it = 0
    best_tris = tris_before
    for it in (2, 4, 6, 8, 10):
        mod.iterations = it
        t = _eval_tri_stats(obj)[0]
        if t <= 0:
            break
        if t < best_tris:
            best_tris = t
            best_it = it
        if t <= max_tris:
            break

    # If even iterations didn't reduce by >= 5%, check iteration=1.
    if best_tris > tris_before * 0.95:
        mod.iterations = 1
        t1 = _eval_tri_stats(obj)[0]
        if 0 < t1 < tris_before * 0.95:
            best_it = 1
            best_tris = t1

    if best_it == 0 or best_tris > tris_before * 0.95:
        obj.modifiers.remove(mod)
        return False, {"reason": f"unsubdiv did not reduce mesh ({tris_before} -> {best_tris})"}

    # Pick largest iteration that stays >= budget if possible, or best_it above.
    chosen_it = best_it
    for it in (2, 4, 6, 8, 10):
        mod.iterations = it
        t = _eval_tri_stats(obj)[0]
        if t <= 0:
            break
        if t >= budget:
            chosen_it = it
        elif t <= max_tris:
            chosen_it = it
            break

    mod.iterations = chosen_it
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod.name)
    tris_after = _eval_tri_stats(obj)[0]

    collapse_info = None
    if tris_after > max_tris:
        collapse_info = _apply_collapse(obj, budget, triangulate=True)

    return True, {"iterations": chosen_it, "tris_after_unsubdiv": tris_after, "collapse": collapse_info}


def _run_voxel(obj: bpy.types.Object, budget: int) -> dict:
    diag, area = _mesh_bbox_area(obj)
    if diag <= 0.0 or area <= 0.0:
        raise RuntimeError("input mesh has zero bounding box or zero area")

    # Target ~6x budget before collapse (clamped to [max(2*budget, 4000), 200000] tris) for strong outer shell detail.
    target_vox_tris = min(max(int(budget * 6), 4000), 200_000)
    min_voxel = diag / 320.0
    max_voxel = diag / 6.0
    s0 = math.sqrt(max(3.0 * area / float(target_vox_tris), 1e-18))
    s0 = max(min_voxel, min(max_voxel, s0))

    mod = obj.modifiers.new(name="RemeshVoxel", type="REMESH")
    mod.mode = "VOXEL"
    mod.adaptivity = 0.0
    mod.use_smooth_shade = False

    def eval_v(vs: float) -> int:
        mod.voxel_size = vs
        return _eval_tri_stats(obj)[0]

    t0 = eval_v(s0)
    best_s = s0
    best_t = t0

    # Bracket around target_vox_tris (at least >= budget if achievable).
    s_lo = s0
    s_hi = s0
    if t0 > target_vox_tris:
        for _ in range(8):
            s_hi = min(s_hi * 2.0, max_voxel)
            t = eval_v(s_hi)
            if t > 0 and abs(t - target_vox_tris) < abs(best_t - target_vox_tris):
                best_s, best_t = s_hi, t
            if t <= target_vox_tris or s_hi >= max_voxel:
                break
    else:
        for _ in range(8):
            s_lo = max(s_lo * 0.5, min_voxel)
            t = eval_v(s_lo)
            if t > 0 and abs(t - target_vox_tris) < abs(best_t - target_vox_tris):
                best_s, best_t = s_lo, t
            if t >= target_vox_tris or s_lo <= min_voxel:
                break

    if s_lo < s_hi:
        log_lo, log_hi = math.log(s_lo), math.log(s_hi)
        for _ in range(6):
            mid = math.exp(0.5 * (log_lo + log_hi))
            t = eval_v(mid)
            if t > 0 and (
                best_t == 0
                or (t >= budget and (best_t < budget or abs(t - target_vox_tris) < abs(best_t - target_vox_tris)))
                or (best_t < budget and t > best_t)
            ):
                best_s, best_t = mid, t
            if t > target_vox_tris:
                log_lo = math.log(mid)
            else:
                log_hi = math.log(mid)

    mod.voxel_size = best_s
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.modifier_apply(modifier=mod.name)
    tris_after_vox = _eval_tri_stats(obj)[0]
    if tris_after_vox == 0:
        raise RuntimeError(f"voxel remesh produced 0 faces (voxel_size={best_s:.6g})")

    collapse_info = None
    if tris_after_vox > int(math.floor(budget * BUDGET_TOL)):
        collapse_info = _apply_collapse(obj, budget, triangulate=True)

    return {
        "voxel_size": round(best_s, 6),
        "voxel_size_rel_diag": round(best_s / diag, 6),
        "tris_after_voxel": tris_after_vox,
        "collapse": collapse_info,
    }


def _run_quadriflow(obj: bpy.types.Object, budget: int) -> dict:
    target_quads = max(4, budget // 2)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    # Keep a backup copy of mesh data in case we need a single retry when QuadriFlow overshoots budget.
    orig_data = obj.data.copy()
    try:
        res = bpy.ops.object.quadriflow_remesh(
            use_mesh_symmetry=False,
            use_preserve_sharp=True,
            use_preserve_boundary=True,
            preserve_attributes=False,
            smooth_normals=False,
            mode="FACES",
            target_faces=target_quads,
            seed=1,
        )
        if "FINISHED" not in res:
            raise RuntimeError(f"quadriflow_remesh failed ({res}); requires manifold mesh with consistent normals")
        tris_out = _eval_tri_stats(obj)[0]
        retries = 0
        max_tris = int(math.floor(budget * BUDGET_TOL))
        if tris_out > max_tris and tris_out > 0:
            # One budget-correction retry from the original mesh.
            scaled_quads = max(4, int(round(target_quads * (float(budget) / float(tris_out)) * 0.96)))
            if scaled_quads < target_quads:
                old_data = obj.data
                obj.data = orig_data.copy()
                bpy.data.meshes.remove(old_data)
                res2 = bpy.ops.object.quadriflow_remesh(
                    use_mesh_symmetry=False,
                    use_preserve_sharp=True,
                    use_preserve_boundary=True,
                    preserve_attributes=False,
                    smooth_normals=False,
                    mode="FACES",
                    target_faces=scaled_quads,
                    seed=1,
                )
                if "FINISHED" not in res2:
                    raise RuntimeError(f"quadriflow_remesh retry failed ({res2})")
                target_quads = scaled_quads
                retries = 1
                tris_out = _eval_tri_stats(obj)[0]
        if tris_out == 0:
            raise RuntimeError("quadriflow produced 0 faces")
        return {"target_quads": target_quads, "retries": retries}
    finally:
        if orig_data.users == 0:
            bpy.data.meshes.remove(orig_data)


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description="Headless Blender mesh-reduction worker.")
    ap.add_argument("--arm", required=True, choices=[
        "bl_collapse", "bl_collapse_tri", "bl_planar", "bl_unsubdiv", "bl_voxel", "bl_quadriflow"
    ])
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--budget", type=int, required=True)
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    bver = bpy.app.version_string
    payload: dict = {
        "arm": args.arm,
        "blender_version": bver,
        "input": str(args.input),
        "output": str(args.output),
        "budget": int(args.budget),
    }

    try:
        if args.budget < 4:
            raise ValueError(f"budget must be >= 4, got {args.budget}")
        if not args.input.is_file():
            raise FileNotFoundError(f"input mesh not found: {args.input}")

        bpy.ops.wm.read_factory_settings(use_empty=True)
        _import_mesh(args.input)
        obj = _merge_scene_meshes()
        tris_in, polys_in, quads_in, ngons_in = _eval_tri_stats(obj)
        payload["tris_in"] = tris_in
        payload["polys_in"] = polys_in
        payload["quads_in"] = quads_in
        payload["ngons_in"] = ngons_in
        if tris_in == 0:
            raise RuntimeError("imported mesh has 0 faces")

        if args.arm == "bl_collapse":
            info = _apply_collapse(obj, args.budget, triangulate=False)
        elif args.arm == "bl_collapse_tri":
            info = _apply_collapse(obj, args.budget, triangulate=True)
        elif args.arm == "bl_planar":
            info = _run_planar(obj, args.budget)
        elif args.arm == "bl_unsubdiv":
            applicable, info = _run_unsubdiv(obj, args.budget)
            if not applicable:
                payload["status"] = "not_applicable"
                payload["params"] = info
                payload["error"] = info.get("reason", "unsubdiv not applicable")
                payload["seconds"] = round(time.monotonic() - t0, 3)
                _emit(payload)
                return 3
        elif args.arm == "bl_voxel":
            info = _run_voxel(obj, args.budget)
        elif args.arm == "bl_quadriflow":
            info = _run_quadriflow(obj, args.budget)
        else:
            raise ValueError(f"unknown arm: {args.arm}")

        tris_out, polys_out, quads_out, ngons_out = _eval_tri_stats(obj)
        if tris_out == 0:
            raise RuntimeError(f"{args.arm} produced 0 triangles")

        _export_mesh(obj, args.output)
        payload["status"] = "ok"
        payload["tris_out"] = tris_out
        payload["polys_out"] = polys_out
        payload["quads_out"] = quads_out
        payload["ngons_out"] = ngons_out
        payload["params"] = info
        payload["seconds"] = round(time.monotonic() - t0, 3)
        _emit(payload)
        return 0
    except Exception as exc:  # noqa: BLE001
        payload["status"] = "arm_error"
        payload["error"] = f"{type(exc).__name__}: {exc}"
        payload["trace"] = traceback.format_exc(limit=4)
        payload["seconds"] = round(time.monotonic() - t0, 3)
        _emit(payload)
        print(f"blender_reduce ({args.arm}): {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
