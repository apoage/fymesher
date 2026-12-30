"""Headless Blender Decimate (COLLAPSE) worker script for FYM-R4b baselines.

Invoked via:
  orch-res run blender -- timeout -s KILL 900 blender -b --factory-startup -P _blender_decimate.py -- \
      --in-obj <welded.obj> --out-obj <out.obj> --target-faces <N>
"""
import argparse
import sys
import bmesh
import bpy


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-obj", required=True)
    ap.add_argument("--out-obj", required=True)
    ap.add_argument("--target-faces", type=int, required=True)
    args = ap.parse_args(argv)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    # Use Y-forward / Z-up on BOTH import and export so raw XYZ coordinates stay 1:1 identical with fymesher!
    bpy.ops.wm.obj_import(filepath=args.in_obj, forward_axis="Y", up_axis="Z")
    mesh_objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not mesh_objs:
        raise RuntimeError("No mesh imported by Blender")
    bpy.ops.object.select_all(action="DESELECT")
    for o in mesh_objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = mesh_objs[0]
    if len(mesh_objs) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active

    # Triangulate first so face count is exact triangle count.
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()

    n_in = len(obj.data.polygons)
    if args.target_faces < n_in and n_in > 0:
        ratio = max(1e-6, min(1.0, float(args.target_faces) / float(n_in)))
        mod = obj.modifiers.new(name="Decimate", type="DECIMATE")
        mod.decimate_type = "COLLAPSE"
        mod.ratio = ratio
        mod.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier=mod.name)

    # Ensure strictly triangulated output
    bm2 = bmesh.new()
    bm2.from_mesh(obj.data)
    bmesh.ops.triangulate(bm2, faces=bm2.faces[:])
    bm2.to_mesh(obj.data)
    bm2.free()
    obj.data.update()

    bpy.ops.wm.obj_export(
        filepath=args.out_obj,
        export_selected_objects=True,
        export_uv=False,
        export_normals=False,
        export_materials=False,
        forward_axis="Y",
        up_axis="Z",
    )


if __name__ == "__main__":
    main()
