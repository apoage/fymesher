"""Headless Blender 5.3 test suite for FYM-N1 (Fymesher Nodes, Attributes, Geometry Nodes groups).

Run via pytest (`-m blender`) or directly inside the Blender lease:
  FYMESHER_BIN=<cli> FYM_NODES_TEST_OUT=<dir> orch-res run blender -- timeout -s KILL 900 \\
    blender -b --factory-startup --python-exit-code 1 -P blender_addon/tests/blender_nodes_suite.py
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
from pathlib import Path

import bmesh
import bpy
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "blender_addon"))

import fymesher_blender  # noqa: E402
from fymesher_blender import attributes, geo_groups, mesh_bridge, nodes, schema  # noqa: E402

OUT = Path(os.environ.get("FYM_NODES_TEST_OUT") or tempfile.mkdtemp(prefix="fym_nodes_suite_"))
OUT.mkdir(parents=True, exist_ok=True)
REPORT: dict = {"blender": bpy.app.version_string, "python": sys.version.split()[0], "checks": {}}


def check(name: str, ok: bool, info=None) -> None:
    REPORT["checks"][name] = {"ok": bool(ok), "info": info}
    print(f"NODES_TEST {name}: {'ok' if ok else 'FAIL'} {info if info is not None else ''}")


def _clear_scene() -> None:
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    for ng in list(bpy.data.node_groups):
        bpy.data.node_groups.remove(ng)


def _make_mixed_two_shell_mesh(name: str = "mixed_shells") -> bpy.types.Object:
    """Two disconnected shells in one Blender mesh:
    - Outer shell: 12-sided cylinder (radius 1.0, height 2.0) with TWO 12-gon n-gon caps + quad sides
      (1 side quad triangulated so the mesh simultaneously contains triangles, quads, AND 12-gons!).
    - Inner shell: closed cube (side 0.4, 6 quads) completely enclosed inside the outer shell.
    """
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=12, radius1=1.0, radius2=1.0, depth=2.0)
    # Triangulate one side quad so we have tris + quads + 12-gons simultaneously
    side_quad = next(f for f in bm.faces if len(f.verts) == 4)
    bmesh.ops.triangulate(bm, faces=[side_quad])
    # Add completely enclosed inner cube (6 quads)
    bmesh.ops.create_cube(bm, size=0.4)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    return ob


def _make_bumpy_sphere(name: str = "bumpy_sphere") -> bpy.types.Object:
    """Subdivided quad/tri sphere with two prominent bumps and two concave sockets for landmark testing."""
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=16, radius=1.0)
    for v in bm.verts:
        p = v.co
        # Two protrusions at +/-X and two concave sockets at +/-Y
        d_px = math.dist(tuple(p), (1.0, 0.0, 0.0))
        d_nx = math.dist(tuple(p), (-1.0, 0.0, 0.0))
        d_py = math.dist(tuple(p), (0.0, 1.0, 0.0))
        d_ny = math.dist(tuple(p), (0.0, -1.0, 0.0))
        bump = 0.35 * math.exp(-(d_px / 0.35) ** 2) + 0.35 * math.exp(-(d_nx / 0.35) ** 2)
        dent = -0.30 * math.exp(-(d_py / 0.35) ** 2) - 0.30 * math.exp(-(d_ny / 0.35) ** 2)
        v.co *= 1.0 + bump + dent
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    return ob


def _blender_vf(obj: bpy.types.Object) -> tuple[list[tuple[float, float, float]], list[list[int]]]:
    me = obj.data
    return (
        [(float(v.co.x), float(v.co.y), float(v.co.z)) for v in me.vertices],
        [[int(i) for i in p.vertices] for p in me.polygons],
    )


def main() -> int:
    _clear_scene()
    fymesher_blender.register()

    # 1. Verify dynamic module node classes generated from `fymesher modules --json`
    mod_spec = schema.load_modules_spec()
    expected_bl = [schema.module_bl_idname(m["id"]) for m in mod_spec["modules"]]
    probe_nt = bpy.data.node_groups.new("ProbeNodes", nodes.TREE_IDNAME)
    missing_cls = []
    for bid in expected_bl:
        try:
            nd = probe_nt.nodes.new(bid)
            assert nd.bl_idname == bid and len(nd.inputs) >= 1 and len(nd.outputs) >= 2
        except Exception:  # noqa: BLE001
            missing_cls.append(bid)
    bpy.data.node_groups.remove(probe_nt)
    check(
        "dynamic_module_nodes_registered",
        len(expected_bl) >= 21 and not missing_cls and len(nodes._DYNAMIC_NODE_CLASSES) == len(expected_bl),
        {"count": len(expected_bl), "missing": missing_cls, "source": mod_spec.get("_source")},
    )

    # 2. Attribute round-trip exactness on mesh with tris + quads + 12-gon n-gons + enclosed inner shell
    obj = _make_mixed_two_shell_mesh()
    me = obj.data
    poly_sizes = {len(p.vertices) for p in me.polygons}
    n_polys = len(me.polygons)
    n_edges = len(me.edges)
    check("mixed_poly_mesh", {3, 4, 12}.issubset(poly_sizes), {"n_polys": n_polys, "sizes": sorted(poly_sizes)})

    # 2a. Visibility + Components exactness on original polygons
    r = bpy.ops.fymesher.attr_visibility(dirs=64, write_components=True)
    _, _, vis_arr = attributes.read_mesh_attribute(me, attributes.ATTR_VISIBILITY)
    _, _, comp_arr = attributes.read_mesh_attribute(me, attributes.ATTR_COMPONENT)
    # Classify inner vs outer polygons by centroid radius from origin
    inner_idx = [p.index for p in me.polygons if p.center.length < 0.35]
    outer_idx = [p.index for p in me.polygons if p.center.length >= 0.35]
    ngon_idx = [p.index for p in me.polygons if len(p.vertices) == 12]
    assert len(inner_idx) == 6 and len(ngon_idx) == 2

    # Independent ground-truth check against raw triangle scores + exact area-weighted aggregation
    verts_t, tris_t, t2p_t, _, _ = attributes.extract_triangulated_with_map(obj, evaluated=False)
    ref_in = OUT / "ref_mixed.obj"
    ref_sc = OUT / "ref_scores.json"
    mesh_bridge.write_obj(ref_in, verts_t.tolist(), tris_t.tolist())
    mesh_bridge.run_cli(["visibility", str(ref_in), "--dirs", "64", "--scores", str(ref_sc)], timeout_s=120)
    tri_scores = json.loads(ref_sc.read_text(encoding="utf-8"))["score"]
    expected_poly_vis = mesh_bridge.aggregate_tri_to_poly_float(
        tri_scores, t2p_t, n_polys, tri_weights=mesh_bridge.tri_areas(verts_t, tris_t)
    )
    max_vis_err = float(np.max(np.abs(vis_arr - np.asarray(expected_poly_vis, dtype=np.float32))))
    inner_zero = all(vis_arr[i] == 0.0 for i in inner_idx)
    outer_seen = all(vis_arr[i] >= 0.99 for i in outer_idx)
    comps_exact = len(set(comp_arr[inner_idx].tolist())) == 1 and len(set(comp_arr[outer_idx].tolist())) == 1 and (
        int(comp_arr[inner_idx[0]]) != int(comp_arr[outer_idx[0]])
    )
    check(
        "attr_visibility_and_components_ngons",
        r == {"FINISHED"} and len(vis_arr) == n_polys and max_vis_err < 1e-6 and inner_zero and outer_seen and comps_exact,
        {"max_vis_err": max_vis_err, "inner_vis": float(vis_arr[inner_idx[0]]),
         "ngon_vis": [float(vis_arr[i]) for i in ngon_idx], "comps": sorted(set(comp_arr.tolist()))},
    )

    # 2b. Features -> fym_feature (EDGE BOOLEAN), exact original edges, internal n-gon diagonals ignored
    r_f = bpy.ops.fymesher.attr_features(mode="dihedral", angle_deg=35.0)
    dom_f, dt_f, feat_arr = attributes.read_mesh_attribute(me, attributes.ATTR_FEATURE)
    # 12 top cap rim + 12 bottom cap rim + 12 inner cube edges = 36 sharp edges; 12-gon side dihedral = 30 deg < 35 deg
    check(
        "attr_features_exact_edges",
        r_f == {"FINISHED"} and dom_f == "EDGE" and dt_f == "BOOLEAN" and len(feat_arr) == n_edges and int(feat_arr.sum()) == 36,
        {"marked": int(feat_arr.sum()), "total_edges": n_edges},
    )

    # 2c. Structure labels -> fym_term_id / fym_term_kind on original polygons
    r_s = bpy.ops.fymesher.attr_structure(angle_deg=35.0)
    _, _, tid_arr = attributes.read_mesh_attribute(me, attributes.ATTR_TERM_ID)
    _, _, tkind_arr = attributes.read_mesh_attribute(me, attributes.ATTR_TERM_KIND)
    has_plane = int((tkind_arr == mesh_bridge.TERM_KIND_TO_INT["plane"]).sum()) >= 2
    check(
        "attr_structure_labels",
        r_s == {"FINISHED"} and len(tid_arr) == n_polys and len(tkind_arr) == n_polys and has_plane and int(tid_arr.max()) >= 1,
        {"backend": obj.get("fym_structure_backend"), "max_term_id": int(tid_arr.max()),
         "kinds": sorted(set(tkind_arr.tolist()))},
    )

    # 2d. Ring landmarks -> fym_landmark on bumpy sphere
    sph = _make_bumpy_sphere()
    r_lm = bpy.ops.fymesher.attr_landmarks()
    dom_lm, dt_lm, lm_arr = attributes.read_mesh_attribute(sph.data, attributes.ATTR_LANDMARK)
    check(
        "attr_ring_landmarks",
        r_lm == {"FINISHED"} and dom_lm == "POINT" and dt_lm == "INT" and len(lm_arr) == len(sph.data.vertices)
        and int(lm_arr.max()) >= 2,
        {"backend": sph.get("fym_landmarks_backend"), "max_landmark_id": int(lm_arr.max()),
         "marked_verts": int((lm_arr > 0).sum())},
    )

    # 2e. Reverse: edges (SHARP & FREESTYLE) -> guides JSON loops validated by CLI
    bpy.context.view_layer.objects.active = obj
    top_rim_flags = [
        abs(me.vertices[e.vertices[0]].co.z - 1.0) < 1e-4 and abs(me.vertices[e.vertices[1]].co.z - 1.0) < 1e-4
        for e in me.edges
    ]
    bot_rim_flags = [
        abs(me.vertices[e.vertices[0]].co.z + 1.0) < 1e-4 and abs(me.vertices[e.vertices[1]].co.z + 1.0) < 1e-4
        for e in me.edges
    ]
    attributes.write_mesh_attribute(me, "sharp_edge", "EDGE", "BOOLEAN", top_rim_flags)
    attributes.write_mesh_attribute(me, "freestyle_edge", "EDGE", "BOOLEAN", bot_rim_flags)
    g_out = OUT / "edge_marks_guides.json"
    r_g1 = bpy.ops.fymesher.edges_to_guides(source="SHARP", clear_existing=True)
    r_g2 = bpy.ops.fymesher.edges_to_guides(source="FREESTYLE", clear_existing=False, filepath=str(g_out))
    g_data = json.loads(g_out.read_text(encoding="utf-8"))
    val_res = mesh_bridge.run_cli(["validate-guides", str(g_out)], timeout_s=60)
    check(
        "edges_sharp_freestyle_to_guides",
        r_g1 == {"FINISHED"} and r_g2 == {"FINISHED"} and len(g_data["loops"]) == 2
        and all(len(lp["points"]) == 12 for lp in g_data["loops"]) and val_res.returncode == 0,
        {"loops": len(g_data["loops"]), "loop_pts": [len(lp["points"]) for lp in g_data["loops"]]},
    )

    # 3. Three Geometry Nodes groups evaluated natively via depsgraph
    # 3a. FYM_Visualise_Attribute
    mod_v = geo_groups.attach_geo_group(obj, "VISUALISE")
    deps = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(deps)
    ev_me = ev.to_mesh()
    _, _, col_arr = attributes.read_mesh_attribute(ev_me, "fym_vis_color")
    ev.to_mesh_clear()
    inner_red = all(col_arr[i][0] > 0.8 and col_arr[i][1] < 0.2 for i in inner_idx)
    outer_green = all(col_arr[i][1] > 0.7 and col_arr[i][0] < 0.2 for i in outer_idx)
    obj.modifiers.remove(mod_v)
    check("geo_group_visualise_attribute", inner_red and outer_green,
          {"inner_rgba": [round(float(x), 3) for x in col_arr[inner_idx[0]]],
           "outer_rgba": [round(float(x), 3) for x in col_arr[outer_idx[0]]]})

    # 3b. FYM_Select_By_Label (select inner box component)
    inner_comp_id = int(comp_arr[inner_idx[0]])
    mod_s = geo_groups.attach_geo_group(
        obj, "SELECT_LABEL",
        inputs={"Attribute Name": attributes.ATTR_COMPONENT, "Label": inner_comp_id, "Separate Geometry": True},
    )
    deps = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(deps)
    ev_me = ev.to_mesh()
    n_sep_polys = len(ev_me.polygons)
    ev.to_mesh_clear()
    obj.modifiers.remove(mod_s)
    check("geo_group_select_by_label", n_sep_polys == 6, {"selected_polys": n_sep_polys, "expected": 6})

    # 3c. FYM_Build_Protect (visibility < 0.25 OR painted mask > 0.5) -> direct decimate --weights!
    vg = obj.vertex_groups.new(name="fym_mask")
    top_cap_verts = [v.index for v in me.vertices if abs(v.co.z - 1.0) < 1e-4]
    vg.add(top_cap_verts, 1.0, "REPLACE")
    mod_p = geo_groups.attach_geo_group(
        obj, "BUILD_PROTECT",
        inputs={
            "Visibility Attr": attributes.ATTR_VISIBILITY,
            "Visibility Threshold": 0.25,
            "Mask Attr": "fym_mask",
            "Mask Threshold": 0.5,
            "Protected Weight": 25.0,
            "Base Weight": 1.0,
        },
    )
    deps = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(deps)
    ev_me = ev.to_mesh()
    _, _, prot_arr = attributes.read_mesh_attribute(ev_me, attributes.ATTR_PROTECT)
    ev.to_mesh_clear()
    top_cap_poly = next(p.index for p in me.polygons if len(p.vertices) == 12 and p.center.z > 0.5)
    bot_cap_poly = next(p.index for p in me.polygons if len(p.vertices) == 12 and p.center.z < -0.5)
    prot_ok = (
        all(abs(prot_arr[i] - 25.0) < 1e-4 for i in inner_idx)  # vis=0 < 0.25 -> protected
        and abs(prot_arr[top_cap_poly] - 25.0) < 1e-4           # painted mask -> protected
        and abs(prot_arr[bot_cap_poly] - 1.0) < 1e-4            # visible & unpainted -> base
    )
    # Also verify decimate_with_weights consumes the GN-evaluated fym_protect directly
    dec_gn_obj, _ = attributes.decimate_with_protect_attribute(
        obj, target_faces=30, use_evaluated=True, output_name="mixed_dec_gn"
    )
    obj.modifiers.remove(mod_p)
    check(
        "geo_group_build_protect_and_decimate",
        prot_ok and dec_gn_obj is not obj and len(dec_gn_obj.data.polygons) > 0,
        {"inner_w": float(prot_arr[inner_idx[0]]), "top_cap_w": float(prot_arr[top_cap_poly]),
         "bot_cap_w": float(prot_arr[bot_cap_poly]), "dec_tris": len(dec_gn_obj.data.polygons)},
    )

    # 3d. Reverse fym_protect decimation test on bumpy quad/tri sphere: protected half keeps more tris
    bpy.context.view_layer.objects.active = sph
    z_med = float(np.median([p.center.z for p in sph.data.polygons]))
    attributes.write_mesh_attribute(
        sph.data, attributes.ATTR_PROTECT, "FACE", "FLOAT",
        [50.0 if p.center.z > z_med else 1.0 for p in sph.data.polygons],
    )
    sph_prot, _ = attributes.decimate_with_protect_attribute(
        sph, target_faces=220, use_evaluated=False, output_name="sph_dec_prot"
    )
    attributes.write_mesh_attribute(sph.data, "fym_unif", "FACE", "FLOAT", [1.0] * len(sph.data.polygons))
    sph_unif, _ = attributes.decimate_with_protect_attribute(
        sph, target_faces=220, protect_attr="fym_unif", use_evaluated=False, output_name="sph_dec_unif"
    )
    sph.data.attributes.remove(sph.data.attributes["fym_unif"])
    n_prot_top = sum(1 for p in sph_prot.data.polygons if p.center.z > z_med)
    n_unif_top = sum(1 for p in sph_unif.data.polygons if p.center.z > z_med)
    check(
        "fym_protect_keeps_more_triangles",
        n_prot_top > n_unif_top,
        {"protected_region_with": n_prot_top, "protected_region_without": n_unif_top},
    )

    # 4. Node Tree <-> Recipe JSON round trip in Blender for EVERY builtin recipe
    rec_spec = schema.load_recipes_spec()
    rt_bad = []
    for raw in rec_spec["recipes"]:
        nt = nodes.import_recipe_to_tree(raw, tree_name=f"RT_{raw['id']}")
        back = nodes.export_tree_to_recipe(nt)
        norm = schema.normalize_recipe(raw)
        if back != norm:
            rt_bad.append(raw["id"])
        bpy.data.node_groups.remove(nt)
    check(
        "node_tree_recipe_roundtrip_all_builtins",
        len(rec_spec["recipes"]) >= 21 and not rt_bad,
        {"total": len(rec_spec["recipes"]), "mismatches": rt_bad},
    )

    # 5. Executor result == CLI result on 2 builtin recipes (`decimate-vis` and `remesh-budget`) + cache + per-node preview
    ico_path = ROOT / "examples" / "quickstart" / "icosphere.obj"
    ico_v, ico_f = mesh_bridge.read_poly_obj(ico_path)
    ico_me = bpy.data.meshes.new("ico_src")
    ico_me.from_pydata(ico_v, [], ico_f)
    ico_me.update()
    ico_obj = bpy.data.objects.new("ico_src", ico_me)
    bpy.context.collection.objects.link(ico_obj)
    ico_n_verts0, ico_n_polys0 = len(ico_obj.data.vertices), len(ico_obj.data.polygons)

    for rec_id, budget_val in (("decimate-vis", 300), ("remesh-budget", 400)):
        raw = next(r for r in rec_spec["recipes"] if r["id"] == rec_id)
        nt = nodes.import_recipe_to_tree(raw, tree_name=f"Exec_{rec_id}", source_obj=ico_obj)
        nt.budget_tris = budget_val
        ex1 = nodes.execute_tree(nt)
        ex2 = nodes.execute_tree(nt)
        out_ob = bpy.data.objects[ex1["results"][0]["output_object"]]
        nv, nf = _blender_vf(out_ob)

        # Direct CLI run on exact same triangulated mesh exported from Blender
        v_in, f_in, _, _, _ = attributes.extract_triangulated_with_map(ico_obj, evaluated=False)
        cli_in = OUT / f"cli_in_{rec_id}.obj"
        cli_out = OUT / f"cli_out_{rec_id}"
        mesh_bridge.write_obj(cli_in, v_in.tolist(), f_in.tolist())
        mesh_bridge.run_cli(
            ["run", f"builtin:{rec_id}", str(cli_in), "-o", str(cli_out), "--set", f"budget.tris={budget_val}"],
            timeout_s=300,
        )
        cv, cf = mesh_bridge.read_glb(cli_out / "out.glb")
        max_d = float(np.max(np.linalg.norm(np.asarray(nv) - np.asarray(cv), axis=1))) if cv else 0.0
        n_obj_p = OUT / f"node_{rec_id}.obj"
        c_obj_p = OUT / f"cli_{rec_id}.obj"
        mesh_bridge.write_obj(n_obj_p, nv, nf)
        mesh_bridge.write_obj(c_obj_p, cv, cf)
        byte_eq = n_obj_p.read_bytes() == c_obj_p.read_bytes()
        src_untouched = (
            out_ob is not ico_obj
            and len(ico_obj.data.vertices) == ico_n_verts0
            and len(ico_obj.data.polygons) == ico_n_polys0
        )
        check(
            f"executor_eq_cli_{rec_id.replace('-', '_')}",
            ex1["executed"] == 1 and ex2["cache_hits"] == 1 and len(nv) == len(cv) and len(nf) == len(cf)
            and max_d == 0.0 and byte_eq and src_untouched,
            {"verts": len(nv), "faces": len(nf), "max_dist": max_d, "byte_identical": byte_eq,
             "cache_hit": ex2["cache_hits"]},
        )

        # For decimate-vis, also test per-node preview on the intermediate `vis` analysis node
        if rec_id == "decimate-vis":
            vis_bn = next(n for n in nt.nodes if getattr(n, "step_id", "") == "vis")
            pv = nodes.execute_tree(nt, target_node_name=vis_bn.name)
            pv_ob = bpy.data.objects[pv["results"][0]["output_object"]]
            pv_vis = attributes.read_mesh_attribute(pv_ob.data, attributes.ATTR_VISIBILITY)
            check(
                "per_node_preview_analysis_attrs",
                pv_ob is not ico_obj and pv_vis is not None and len(pv_vis[2]) == ico_n_polys0,
                {"preview_obj": pv_ob.name, "vis_len": len(pv_vis[2]) if pv_vis else 0},
            )

        # Clean up tree temp cache dir via operator
        cache_before = nt.cache_dir
        r_clr = bpy.ops.fymesher.nodes_clear_cache(tree_name=nt.name)
        check(
            f"nodes_clear_cache_{rec_id.replace('-', '_')}",
            r_clr == {"FINISHED"} and (not cache_before or not os.path.exists(cache_before)),
            {"cleared": cache_before},
        )

    fymesher_blender.unregister()
    tree_unreg_ok = False
    try:
        bpy.data.node_groups.new("ShouldFail", nodes.TREE_IDNAME)
    except TypeError:
        tree_unreg_ok = True
    check(
        "clean_unregister",
        tree_unreg_ok and len(nodes._DYNAMIC_NODE_CLASSES) == 0,
    )

    (OUT / "nodes_suite_report.json").write_text(json.dumps(REPORT, indent=1), encoding="utf-8")
    bad = [k for k, v in REPORT["checks"].items() if not v["ok"]]
    print("NODES_SUITE RESULT", "PASS" if not bad else f"FAIL {bad}")
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
