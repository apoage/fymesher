"""Pure-Python unit tests for fymesher_blender's mesh_bridge and schema modules (no Blender needed).

Verifies exact tri <-> polygon index mapping on mixed tri/quad/n-gon meshes, bit-exact vertex welding,
edge-connected components, multi-chain edge-to-guides decomposition, GLB/OBJ I/O, parameter bound parsing
from `fymesher modules --json`, topological sort + cycle detection, and exact Graph IR <-> Recipe JSON
round-trip equality across all embedded builtin recipes.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from fymesher_blender import mesh_bridge, schema
from fymesher_mcp import tools


def find_cli():
    for cand in tools._candidates():
        if Path(cand).exists():
            return cand
    return None


# ---------------------------------------------------------------------------------------------------------------------
# mesh_bridge tests


def test_tri_to_poly_area_weighted_float_and_majority_int():
    # Poly 0: triangle (area 0.5)
    # Poly 1: quad split into 2 unequal triangles (areas 0.25 and 0.75)
    # Poly 2: pentagon split into 3 triangles (areas 1.0, 2.0, 1.0)
    tri_to_poly = [0, 1, 1, 2, 2, 2]
    areas = [0.5, 0.25, 0.75, 1.0, 2.0, 1.0]
    tri_vis = [0.8, 0.0, 1.0, 0.2, 0.6, 0.2]

    poly_vis = mesh_bridge.aggregate_tri_to_poly_float(tri_vis, tri_to_poly, n_polys=3, tri_weights=areas)
    assert abs(poly_vis[0] - 0.8) < 1e-12
    assert abs(poly_vis[1] - 0.75) < 1e-12  # (0.25*0 + 0.75*1) / 1.0
    assert abs(poly_vis[2] - 0.4) < 1e-12  # (1*0.2 + 2*0.6 + 1*0.2) / 4.0

    tri_labels = [3, 1, 2, 7, 5, 7]
    poly_labels = mesh_bridge.aggregate_tri_to_poly_int(tri_labels, tri_to_poly, n_polys=3, tri_weights=areas)
    assert poly_labels == [3, 2, 5]  # poly 1: label 2 has 0.75 > 0.25; poly 2: tie 2.0 vs 2.0 -> smallest label 5 wins

    # Expand per-polygon protect weights back to triangles
    expanded = mesh_bridge.expand_poly_to_tri_float([1.0, 10.0, 2.5], tri_to_poly)
    assert expanded == [1.0, 10.0, 10.0, 2.5, 2.5, 2.5]


def test_tobj_first_appearance_remap_preserves_geometry_and_inverse():
    verts = [(9.0, 9.0, 9.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 0.0)]
    tris = [(3, 1, 2)]  # visits 3 first, then 1, then 2; vertex 0 is unused
    ord_v, ord_t, n2o, o2n = mesh_bridge.tobj_first_appearance_remap(verts, tris)
    assert ord_t == [(0, 1, 2)]
    assert n2o == [3, 1, 2]
    assert o2n == {3: 0, 1: 1, 2: 2}
    assert ord_v == [verts[3], verts[1], verts[2]]


def test_exact_weld_matches_core_semantics_and_drops_degenerate():
    # Vertex 3 duplicates vertex 0 (-0.0 == 0.0); triangle 1 becomes degenerate after weld
    verts = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (-0.0, 0.0, 0.0), (1.0, 1.0, 0.0)]
    tris = [(0, 1, 2), (0, 3, 1), (3, 1, 4)]
    t2p = [0, 1, 2]
    nv, nt, nt2p, remap = mesh_bridge.exact_weld_tris(verts, tris, t2p)
    assert len(nv) == 4
    assert remap == [0, 1, 2, 0, 3]
    assert nt == [(0, 1, 2), (0, 1, 3)]
    assert nt2p == [0, 2]


def test_compute_face_components_two_shells_deterministic():
    # Shell A: 2 triangles sharing edge (1, 2); Shell B: 1 separate triangle
    verts = [
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 1.0, 0.0),
        (5.0, 0.0, 0.0), (6.0, 0.0, 0.0), (5.0, 1.0, 0.0),
    ]
    tris = [(4, 5, 6), (0, 1, 2), (2, 1, 3)]
    comps = mesh_bridge.compute_face_components(verts, tris)
    # Largest shell (2 tris) gets id 0, smaller shell (1 tri) gets id 1
    assert comps == [1, 0, 0]


def test_map_feature_edges_ignores_internal_quad_diagonals():
    # Quad (0,1,2,3) has 4 boundary edges; diagonal (0,2) is NOT in mesh_edge_keys
    mesh_edge_keys = [(0, 1), (1, 2), (2, 3), (0, 3)]
    feat_edges = [[1, 0], [0, 2], [3, 2]]
    flags = mesh_bridge.map_feature_edges_to_mesh_edges(feat_edges, mesh_edge_keys)
    assert flags == [True, False, True, False]


def test_decompose_edge_chains_multiple_loops_open_and_branch():
    # Closed 4-cycle (0-1-2-3-0), open chain (10-11-12), and T-junction at 20 -> (20-21, 20-22, 20-23)
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (10, 11), (11, 12), (20, 21), (20, 22), (20, 23)]
    chains = mesh_bridge.decompose_edge_chains(edges)
    closed_chains = [c for c, is_c in chains if is_c]
    open_chains = [c for c, is_c in chains if not is_c]
    assert len(closed_chains) == 1 and sorted(closed_chains[0]) == [0, 1, 2, 3]
    assert len(open_chains) == 4  # 10-11-12 plus 3 branches from junction 20
    assert any(c in ([10, 11, 12], [12, 11, 10]) for c in open_chains)


def test_write_weights_json_validation(tmp_path):
    p = tmp_path / "w.json"
    out = mesh_bridge.write_weights_json(p, [1.0, 5.0, 0.25], locked=[True, False], crease_edges=[(0, 1)])
    assert json.loads(p.read_text()) == out
    with pytest.raises(ValueError):
        mesh_bridge.write_weights_json(p, [-1.0])
    with pytest.raises(ValueError):
        mesh_bridge.write_weights_json(p, [float("nan")])


def test_read_glb_matches_cli_output(tmp_path):
    cli = find_cli()
    assert cli is not None, "fymesher CLI required"
    ico = Path(__file__).resolve().parents[2] / "examples" / "quickstart" / "icosphere.obj"
    out_glb = tmp_path / "dec.glb"
    mesh_bridge.run_cli(["decimate", str(ico), "-o", str(out_glb), "--target-faces", "200"], exe=cli, timeout_s=60)
    verts, tris = mesh_bridge.read_glb(out_glb)
    assert len(tris) <= 220 and len(tris) > 50
    assert len(verts) > 20
    # Re-write as OBJ and verify CLI `info` reports identical face & vertex counts
    out_obj = tmp_path / "rt.obj"
    mesh_bridge.write_obj(out_obj, verts, tris)
    info = json.loads(mesh_bridge.run_cli(["info", str(out_obj)], exe=cli, timeout_s=60).stdout)
    assert info["topology"]["faces"] == len(tris)
    assert info["topology"]["vertices"] == len(verts)


# ---------------------------------------------------------------------------------------------------------------------
# schema tests


def test_modules_spec_and_param_bounds_parsing():
    cli = find_cli()
    assert cli is not None, "fymesher CLI required"
    schema.clear_schema_cache()
    spec = schema.load_modules_spec(cli_exe=cli)
    assert spec["count"] >= 21 and len(spec["modules"]) == spec["count"]
    assert spec["_source"].startswith("cli:")

    # Verify bundled snapshot stays in sync with live CLI module list
    snap = json.loads(schema.SNAPSHOT_PATH.read_text(encoding="utf-8"))
    assert [m["id"] for m in snap["modules"]] == [m["id"] for m in spec["modules"]]

    mods = schema.modules_by_id(spec)
    vis_params = {p["name"]: p for p in schema.module_param_specs(mods["analysis.visibility"])}
    assert vis_params["dirs"]["kind"] == "int" and vis_params["dirs"]["default"] == 64
    assert vis_params["dirs"]["min"] == 2 and vis_params["dirs"]["max"] == 4096

    dec_params = {p["name"]: p for p in schema.module_param_specs(mods["decimate.qem"])}
    assert dec_params["crease_deg"]["kind"] == "float"
    assert dec_params["crease_deg"]["min"] == 0.0 and dec_params["crease_deg"]["max"] == 180.0

    quad_params = {p["name"]: p for p in schema.module_param_specs(mods["quad.route_a"])}
    assert quad_params["mode"]["kind"] == "enum"
    assert {it[0] for it in quad_params["mode"]["enum_items"]} == {"quad", "quad-dominant"}

    work_params = {p["name"]: p for p in schema.module_param_specs(mods["decimate.work"])}
    assert work_params["creases"]["kind"] == "enum"
    assert {it[0] for it in work_params["creases"]["enum_items"]} == {"dihedral", "chains", "none"}


def test_no_cli_fallback_snapshot_matches_live_catalogue(monkeypatch):
    """The bundled snapshot is what the add-on shows when no CLI is found: it must carry exactly the live modules,
    with a `count` equal to its own entry count (no hardcoded number)."""
    cli = find_cli()
    assert cli is not None, "fymesher CLI required"
    schema.clear_schema_cache()
    try:
        live = schema.load_modules_spec(cli_exe=cli)
        schema.clear_schema_cache()
        monkeypatch.delenv("FYMESHER_BIN", raising=False)
        monkeypatch.setattr(schema.mesh_bridge.shutil, "which", lambda *a, **k: None)
        snap = schema.load_modules_spec()  # no cli_exe, nothing discoverable -> bundled snapshot
        assert snap["_source"].startswith("snapshot:")
        ids = [m["id"] for m in snap["modules"]]
        assert snap["count"] == len(snap["modules"]) == live["count"] == len(live["modules"])
        assert len(set(ids)) == len(ids)
        assert ids == [m["id"] for m in live["modules"]]
    finally:
        schema.clear_schema_cache()


def test_topo_sort_and_cycle_detection():
    nodes = [
        {"id": "a", "kind": "INPUT", "step_order": 0},
        {"id": "b", "kind": "MODULE", "step_order": 1},
        {"id": "c", "kind": "MODULE", "step_order": 2},
    ]
    links = [
        {"from_node": "a", "from_socket": "Surface", "to_node": "b", "to_socket": "Surface"},
        {"from_node": "b", "from_socket": "Surface", "to_node": "c", "to_socket": "Surface"},
    ]
    assert schema.topo_sort_graph(nodes, links) == ["a", "b", "c"]

    cyc_links = links + [{"from_node": "c", "from_socket": "Surface", "to_node": "b", "to_socket": "Surface"}]
    with pytest.raises(ValueError, match="cycle"):
        schema.topo_sort_graph(nodes, cyc_links)


def test_recipe_graph_roundtrip_all_builtin_recipes():
    cli = find_cli()
    assert cli is not None, "fymesher CLI required"
    mod_map = schema.modules_by_id(schema.load_modules_spec(cli_exe=cli))
    rec_spec = schema.load_recipes_spec(cli_exe=cli)
    assert rec_spec["count"] >= 21

    for raw in rec_spec["recipes"]:
        norm = schema.normalize_recipe(raw)
        graph = schema.recipe_to_graph(raw, mod_map)
        back = schema.graph_to_recipe(graph, mod_map)
        assert back == norm, f"round-trip mismatch for builtin:{raw['id']}"


def test_build_execution_recipe_runs_through_cli(tmp_path, meshfile):
    cli = find_cli()
    assert cli is not None, "fymesher CLI required"
    mod_map = schema.modules_by_id(schema.load_modules_spec(cli_exe=cli))
    rec_spec = schema.load_recipes_spec(cli_exe=cli)
    dec_vis = next(r for r in rec_spec["recipes"] if r["id"] == "decimate-vis")
    graph = schema.recipe_to_graph(dec_vis, mod_map)
    graph["budget"]["tris"] = 300
    out_node = next(n["id"] for n in graph["nodes"] if n["kind"] == "OUTPUT")
    exec_rec, meta = schema.build_execution_recipe(graph, out_node, mod_map, save_analysis_sidecars=True)

    rec_path = tmp_path / "exec.json"
    rec_path.write_text(json.dumps(exec_rec, indent=1), encoding="utf-8")
    ico = Path(__file__).resolve().parents[2] / "examples" / "quickstart" / "icosphere.obj"
    out_dir = tmp_path / "run_out"
    mesh_bridge.run_cli(["run", str(rec_path), str(ico), "-o", str(out_dir)], exe=cli, timeout_s=60)
    assert (out_dir / meta["surface_path"]).is_file()
    assert "vis" in meta["scores_files"]
    scores = json.loads((out_dir / meta["scores_files"]["vis"]).read_text(encoding="utf-8"))
    assert len(scores["score"]) == 1280
    # FYM-STR1: the written surface: the closed 1280-face icosphere decimated to the 300-triangle budget, still closed
    surf = meshfile(out_dir / meta["surface_path"])
    assert 250 <= surf.tris <= 300 and surf.boundary_edges == 0, (surf.tris, surf.boundary_edges)


def test_cli_error_message_prefers_stderr_on_exit_3_not_report_json():
    report_stdout = json.dumps({"faces": 200, "watertight_check": {"opened": True, "watertight": False}})
    stderr_msg = "fymesher: watertight rule broken: the input is closed, the output is not (6 boundary edges); the output IS written (exit 3; pass --allow-open to accept it)\n"
    msg = mesh_bridge.cli_error_message(report_stdout, stderr_msg, 3)
    assert "watertight rule broken" in msg
    assert "watertight_check" not in msg
    # Exit 2 with JSON `{"error": ...}` on stdout still returns the structured error string
    msg2 = mesh_bridge.cli_error_message(json.dumps({"error": "input file 'x.obj' not found"}), "", 2)
    assert msg2 == "input file 'x.obj' not found"

