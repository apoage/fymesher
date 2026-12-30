"""Headless end-to-end DEMO for FYM-N1 (Fymesher Nodes + Named Attributes + Geometry Nodes groups).

Run (always through the machine-wide Blender lease with a timeout):
  FYMESHER_BIN=<path/to/fymesher> orch-res run blender -- timeout -s KILL 900 \\
    blender -b --factory-startup --python-exit-code 1 -P blender_addon/demo_nodes.py -- --out "$TMPDIR/demo_out"

Demonstrates on a public model (default: Keenan Crane's `spot_triangulated.obj` if present in
~/.cache/fymesher-bench/raw/crane-spot/, else repo `examples/quickstart/icosphere.obj`):
  1. `fymesher.attr_visibility` & `fymesher.attr_features` -> `fym_visibility`, `fym_component`, `fym_feature`
     attributes + native `FYM_Visualise_Attribute` Geometry Nodes group.
  2. Import `builtin:decimate-vis` from `fymesher recipes --json` into a `FymesherNodeTree`, execute,
     verify per-node cache hit on re-run, and compare the result against a direct `fymesher run` CLI
     invocation (exact counts, max vertex distance 0.0, and byte-identical OBJ export).
  3. Paint-equivalent `fym_protect`: boost `fym_protect = 50.0` on one half (`x > median_x`) vs uniform `1.0`,
     decimate both to the same target face count, and prove the protected region kept strictly more triangles.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "blender_addon"))

import fymesher_blender  # noqa: E402
from fymesher_blender import attributes, geo_groups, mesh_bridge, nodes, schema  # noqa: E402


def _default_public_model() -> Path:
    spot = Path.home() / ".cache" / "fymesher-bench" / "raw" / "crane-spot" / "spot_triangulated.obj"
    if spot.is_file():
        return spot
    return ROOT / "examples" / "quickstart" / "icosphere.obj"


def _parse_args(argv: list[str]) -> argparse.Namespace:
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    ap = argparse.ArgumentParser(description="FYM-N1 headless Blender demo")
    ap.add_argument("--model", type=Path, default=_default_public_model())
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--recipe", default="builtin:decimate-vis")
    ap.add_argument("--budget", type=int, default=800)
    return ap.parse_args(argv)


def _load_obj_into_blender(path: Path, name: str) -> bpy.types.Object:
    verts, faces = mesh_bridge.read_poly_obj(path)
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    return ob


def _blender_obj_to_vf(obj: bpy.types.Object) -> tuple[list[tuple[float, float, float]], list[list[int]]]:
    me = obj.data
    verts = [(float(v.co.x), float(v.co.y), float(v.co.z)) for v in me.vertices]
    faces = [[int(vi) for vi in p.vertices] for p in me.polygons]
    return verts, faces


def main() -> int:
    args = _parse_args(sys.argv)
    own_tmp = None
    if args.out is None:
        own_tmp = tempfile.TemporaryDirectory(prefix="fym_demo_")
        out_dir = Path(own_tmp.name)
    else:
        out_dir = args.out
        out_dir.mkdir(parents=True, exist_ok=True)

    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)

    fymesher_blender.register()
    try:
        model_path = args.model.resolve()
        assert model_path.is_file(), f"model not found: {model_path}"
        obj = _load_obj_into_blender(model_path, "demo_model")
        src_verts_before = len(obj.data.vertices)
        src_polys_before = len(obj.data.polygons)
        print(f"DEMO model={model_path.name} verts={src_verts_before} polys={src_polys_before}")

        # 1. Visibility + Features -> named attributes + Visualise GN group
        r_vis = bpy.ops.fymesher.attr_visibility(dirs=64, write_components=True)
        assert r_vis == {"FINISHED"}
        r_feat = bpy.ops.fymesher.attr_features(mode="dihedral", angle_deg=35.0)
        assert r_feat == {"FINISHED"}
        _, _, vis_arr = attributes.read_mesh_attribute(obj.data, attributes.ATTR_VISIBILITY)
        _, _, comp_arr = attributes.read_mesh_attribute(obj.data, attributes.ATTR_COMPONENT)
        _, _, feat_arr = attributes.read_mesh_attribute(obj.data, attributes.ATTR_FEATURE)
        assert len(vis_arr) == src_polys_before
        assert len(comp_arr) == src_polys_before
        assert len(feat_arr) == len(obj.data.edges)

        # Attach Visualise Attribute GN group and verify colour attribute evaluation
        mod_vis = geo_groups.attach_geo_group(obj, "VISUALISE")
        deps = bpy.context.evaluated_depsgraph_get()
        ev = obj.evaluated_get(deps)
        ev_me = ev.to_mesh()
        vis_col = attributes.read_mesh_attribute(ev_me, "fym_vis_color")
        ev.to_mesh_clear()
        assert vis_col is not None and vis_col[2].shape == (src_polys_before, 4)
        obj.modifiers.remove(mod_vis)

        # 2. Import builtin recipe into FymesherNodeTree, execute, check cache hit, compare with CLI
        rec_name = args.recipe[len("builtin:") :] if args.recipe.startswith("builtin:") else args.recipe
        rec_spec = schema.load_recipes_spec()
        raw_rec = next(r for r in rec_spec["recipes"] if r["id"] == rec_name)
        nt = nodes.import_recipe_to_tree(raw_rec, tree_name="DemoTree", source_obj=obj)
        nt.budget_tris = int(args.budget)

        exec1 = nodes.execute_tree(nt)
        assert exec1["executed"] == 1 and exec1["cache_hits"] == 0
        out_name = exec1["results"][0]["output_object"]
        out_obj = bpy.data.objects[out_name]
        assert out_obj is not obj and len(obj.data.polygons) == src_polys_before

        # Second execution must hit cache without re-running CLI
        exec2 = nodes.execute_tree(nt)
        assert exec2["executed"] == 0 and exec2["cache_hits"] == 1
        out_obj = bpy.data.objects[out_name]

        # Direct CLI run of the same recipe on the exact same triangulated input
        v_in, f_in, _, _, _ = attributes.extract_triangulated_with_map(obj, evaluated=False)
        cli_in = out_dir / "cli_in.obj"
        cli_out_dir = out_dir / "cli_run"
        mesh_bridge.write_obj(cli_in, v_in.tolist(), f_in.tolist())
        mesh_bridge.run_cli(
            ["run", f"builtin:{rec_name}", str(cli_in), "-o", str(cli_out_dir), "--set", f"budget.tris={args.budget}"],
            timeout_s=300,
        )
        cli_v, cli_f = mesh_bridge.read_glb(cli_out_dir / "out.glb")
        node_v, node_f = _blender_obj_to_vf(out_obj)
        assert len(node_v) == len(cli_v) and len(node_f) == len(cli_f)
        max_dist = float(np.max(np.linalg.norm(np.asarray(node_v) - np.asarray(cli_v), axis=1))) if cli_v else 0.0
        assert max_dist == 0.0, f"expected exact match, got max_dist={max_dist}"

        node_obj_p = out_dir / "node_export.obj"
        cli_obj_p = out_dir / "cli_export.obj"
        mesh_bridge.write_obj(node_obj_p, node_v, node_f)
        mesh_bridge.write_obj(cli_obj_p, cli_v, cli_f)
        byte_identical = node_obj_p.read_bytes() == cli_obj_p.read_bytes()
        assert byte_identical, "node tree OBJ export differed from CLI OBJ export"

        # 3. Paint-equivalent fym_protect: protect half the mesh (x > median_x), decimate with vs without
        centers = np.array([tuple(p.center) for p in obj.data.polygons], dtype=np.float64)
        x_med = float(np.median(centers[:, 0]))
        protect_vals = [50.0 if c[0] > x_med else 1.0 for c in centers]
        attributes.write_mesh_attribute(obj.data, attributes.ATTR_PROTECT, "FACE", "FLOAT", protect_vals)

        target_prot = max(100, min(int(args.budget), src_polys_before // 3))
        prot_obj, _ = attributes.decimate_with_protect_attribute(
            obj, target_faces=target_prot, use_evaluated=False, output_name="demo_dec_protected"
        )
        # Uniform baseline (all weights = 1.0)
        attributes.write_mesh_attribute(obj.data, "fym_uniform_tmp", "FACE", "FLOAT", [1.0] * src_polys_before)
        unif_obj, _ = attributes.decimate_with_protect_attribute(
            obj, target_faces=target_prot, protect_attr="fym_uniform_tmp", use_evaluated=False,
            output_name="demo_dec_uniform",
        )
        obj.data.attributes.remove(obj.data.attributes["fym_uniform_tmp"])

        prot_region_with = sum(1 for p in prot_obj.data.polygons if p.center.x > x_med)
        prot_region_without = sum(1 for p in unif_obj.data.polygons if p.center.x > x_med)
        assert prot_region_with > prot_region_without, (
            f"protected region did not keep more triangles: with={prot_region_with} vs without={prot_region_without}"
        )

        report = {
            "blender": bpy.app.version_string,
            "model": str(model_path),
            "input_verts": src_verts_before,
            "input_polys": src_polys_before,
            "visibility": {
                "min": round(float(vis_arr.min()), 4),
                "mean": round(float(vis_arr.mean()), 4),
                "max": round(float(vis_arr.max()), 4),
                "components": int(len(set(comp_arr.tolist()))),
                "feature_edges": int(feat_arr.sum()),
            },
            "node_vs_cli": {
                "recipe": f"builtin:{rec_name}",
                "budget": int(args.budget),
                "verts": len(node_v),
                "faces": len(node_f),
                "max_vertex_dist": max_dist,
                "byte_identical_obj": byte_identical,
                "sha256_obj": hashlib.sha256(node_obj_p.read_bytes()).hexdigest()[:16],
                "second_run_cache_hits": exec2["cache_hits"],
            },
            "protect_decimate": {
                "target_faces": target_prot,
                "x_split": round(x_med, 5),
                "total_faces_with_protect": len(prot_obj.data.polygons),
                "total_faces_without_protect": len(unif_obj.data.polygons),
                "protected_region_tris_with": prot_region_with,
                "protected_region_tris_without": prot_region_without,
                "gain_tris": prot_region_with - prot_region_without,
            },
            "status": "PASS",
        }
        rep_path = out_dir / "demo_report.json"
        rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("DEMO REPORT:", json.dumps(report))
        print("DEMO RESULT PASS")
        return 0
    finally:
        fymesher_blender.unregister()
        if own_tmp is not None:
            own_tmp.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
