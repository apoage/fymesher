//! FYM-B1: tests for the two minimal router modules added to express game-ready recipe chains:
//! - `topo.drop_hidden` (visibility -> drop hidden faces -> decimate with creases)
//! - `voxel.remesh` (voxel outer-shell remesh -> decimate / remesh)

use fymesher_core::asset::{Asset, Provenance};
use fymesher_core::primitives::{cube, icosphere};
use fymesher_core::registry::Registry;
use fymesher_core::router::{execute, parse_recipe_str, plan_recipe, ExecOpts};
use fymesher_core::{topology_report, Error, TriMesh};
use serde_json::json;

fn scale_translate(m: &TriMesh, s: f64, off: [f64; 3]) -> TriMesh {
    TriMesh::new(
        m.positions.iter().map(|p| [p[0] * s + off[0], p[1] * s + off[1], p[2] * s + off[2]]).collect(),
        m.triangles.clone(),
    )
}

fn concat(a: &TriMesh, b: &TriMesh) -> TriMesh {
    let n = a.positions.len() as u32;
    let mut out = a.clone();
    out.positions.extend_from_slice(&b.positions);
    out.triangles.extend(b.triangles.iter().map(|t| [t[0] + n, t[1] + n, t[2] + n]));
    out
}

#[test]
fn topo_drop_hidden_removes_enclosed_inner_shell_and_chains_to_decimate() {
    let outer = icosphere(1.0, 2); // 320 faces
    let inner = icosphere(0.5, 2); // 320 hidden faces inside
    let double = concat(&outer, &inner);

    let recipe_json = json!({
        "recipe": 1,
        "id": "vis-drop-decimate",
        "budget": { "tris": 120 },
        "steps": [
            { "do": "run", "id": "vis", "module": "analysis.visibility", "params": { "dirs": 32 } },
            { "do": "run", "id": "drop", "module": "topo.drop_hidden", "params": { "threshold": 0.0 }, "inputs": { "vis": "vis" } },
            { "do": "run", "id": "feat", "module": "features.dihedral", "params": { "angle_deg": 35.0 } },
            { "do": "run", "id": "dec", "module": "decimate.qem", "params": { "target_faces": "$budget.tris" }, "inputs": { "creases": "feat" } }
        ]
    });
    let reg = Registry::builtin();
    let rec = parse_recipe_str(&recipe_json.to_string()).unwrap();
    let plan = plan_recipe(&rec, &reg).unwrap();
    let mut asset = Asset::from_mesh(double, Provenance::Synthetic);
    let summary = execute(&plan, &mut asset, &reg, ExecOpts::default()).unwrap();

    assert_eq!(summary.steps[1].report.as_ref().unwrap().faces_in, 640);
    assert_eq!(summary.steps[1].report.as_ref().unwrap().faces_out, 320);
    assert_eq!(summary.steps[1].report.as_ref().unwrap().counts["faces_dropped"], 320);

    let out = asset.tri().unwrap();
    assert!(out.n_faces() <= 122 && out.n_faces() >= 100, "got {} faces", out.n_faces());
    let topo = topology_report(out);
    assert_eq!(topo.components, 1);
    assert!(topo.closed_manifold);
}

#[test]
fn topo_drop_hidden_rejects_bad_params_and_all_dropped_without_mutating_asset() {
    let reg = Registry::builtin();
    let m = reg.get("topo.drop_hidden").unwrap();
    for bad in [json!({"threshold": -0.1}), json!({"threshold": 1.1}), json!({"unknown": 1})] {
        assert!(m.parse_params(&bad).is_err(), "accepted {bad}");
    }
    // threshold = 1.0 drops every face on a convex cube -> must fail and leave asset untouched
    let recipe_json = json!({
        "recipe": 1,
        "id": "drop-all",
        "steps": [
            { "do": "run", "id": "vis", "module": "analysis.visibility", "params": { "dirs": 16 } },
            { "do": "run", "id": "drop", "module": "topo.drop_hidden", "params": { "threshold": 1.0 }, "inputs": { "vis": "vis" } }
        ]
    });
    let rec = parse_recipe_str(&recipe_json.to_string()).unwrap();
    let plan = plan_recipe(&rec, &reg).unwrap();
    let mut asset = Asset::from_mesh(cube(), Provenance::Synthetic);
    let before = asset.surface_hash();
    let err = execute(&plan, &mut asset, &reg, ExecOpts::default()).unwrap_err();
    assert!(matches!(err, Error::Module { .. }), "got {err}");
    assert_eq!(asset.surface_hash(), before, "failed drop_hidden must not mutate surface");
}

#[test]
fn topo_drop_hidden_strips_tiny_components_when_min_component_faces_set() {
    let big = icosphere(1.0, 2); // 320 faces
    let tiny = scale_translate(&cube(), 0.05, [3.0, 0.0, 0.0]); // 12 faces
    let both = concat(&big, &tiny);

    let recipe_json = json!({
        "recipe": 1,
        "id": "drop-tiny",
        "steps": [
            { "do": "run", "id": "vis", "module": "analysis.visibility", "params": { "dirs": 16 } },
            { "do": "run", "id": "drop", "module": "topo.drop_hidden", "params": { "threshold": 0.0, "min_component_faces": 20 }, "inputs": { "vis": "vis" } }
        ]
    });
    let reg = Registry::builtin();
    let rec = parse_recipe_str(&recipe_json.to_string()).unwrap();
    let plan = plan_recipe(&rec, &reg).unwrap();
    let mut asset = Asset::from_mesh(both, Provenance::Synthetic);
    let summary = execute(&plan, &mut asset, &reg, ExecOpts::default()).unwrap();
    assert_eq!(asset.tri().unwrap().n_faces(), 320);
    assert_eq!(summary.steps[1].report.as_ref().unwrap().counts["components_dropped"], 1);
}

#[test]
fn voxel_remesh_chains_to_decimate_and_validates_params() {
    let reg = Registry::builtin();
    let m = reg.get("voxel.remesh").unwrap();
    for bad in [
        json!({"target_faces": 2}),
        json!({"target_faces": 1000, "cell": 0.1}),
        json!({"cell": 0.0}),
        json!({"oversample": 0.0}),
        json!({"vis_dirs": 15}),
        json!({"min_cell_rel": 0.1, "max_cell_rel": 0.05}),
        json!({"project_rounds": 1001}),
    ] {
        assert!(m.parse_params(&bad).is_err(), "voxel.remesh accepted {bad}");
    }

    let outer = icosphere(1.0, 2);
    let inner = icosphere(0.5, 2);
    let double = concat(&outer, &inner);

    let recipe_json = json!({
        "recipe": 1,
        "id": "voxel-sharp-decimate",
        "budget": { "tris": 300 },
        "steps": [
            {
                "do": "run",
                "id": "vox",
                "module": "voxel.remesh",
                "params": { "target_faces": "$budget.tris", "oversample": 6.0, "sharp": true }
            },
            {
                "do": "run",
                "id": "dec",
                "module": "decimate.qem",
                "params": { "target_faces": "$budget.tris", "min_angle_deg": 3.0 }
            }
        ]
    });
    let rec = parse_recipe_str(&recipe_json.to_string()).unwrap();
    let plan = plan_recipe(&rec, &reg).unwrap();
    let mut asset = Asset::from_mesh(double, Provenance::Synthetic);
    execute(&plan, &mut asset, &reg, ExecOpts::default()).unwrap();
    let out = asset.tri().unwrap();
    assert!(out.n_faces() <= 306 && out.n_faces() >= 250, "got {} faces", out.n_faces());
    let topo = topology_report(out);
    assert_eq!(topo.components, 1);
    assert!(topo.closed_manifold);
}
