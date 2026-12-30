//! FYM-DG1: one synthetic fixture per defect class of `diagnose` with the exact expected count.

use fymesher_core::attrs::WedgeAttrs;
use fymesher_core::diagnose::{attribute_stage, diagnose, mark::mark_mesh, weld_keep, DiagParams, MARK_CLASSES};
use fymesher_core::TriMesh;
use serde_json::{json, Value};

/// Unit cube, outward winding; bottom diagonal 0-2 (x = y).
fn cube_at(o: [f64; 3], s: f64) -> TriMesh {
    let v = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.], [0., 0., 1.], [1., 0., 1.], [1., 1., 1.], [0., 1., 1.]];
    let f = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]];
    TriMesh::new(v.iter().map(|p| [o[0] + s * p[0], o[1] + s * p[1], o[2] + s * p[2]]).collect(), f.to_vec())
}

fn cube() -> TriMesh {
    cube_at([0.0; 3], 1.0)
}

fn join(a: &TriMesh, b: &TriMesh) -> TriMesh {
    let off = a.positions.len() as u32;
    let mut m = a.clone();
    m.positions.extend(&b.positions);
    m.triangles.extend(b.triangles.iter().map(|t| t.map(|v| v + off)));
    m
}

fn run_p(mut m: TriMesh, p: &DiagParams) -> Value {
    weld_keep(&mut m, 0.0).unwrap();
    diagnose(m, p, None, json!({})).unwrap().0
}

fn run(m: TriMesh) -> Value {
    run_p(m, &DiagParams::default())
}

fn n(v: &Value) -> u64 {
    v.as_u64().unwrap_or_else(|| panic!("not a count: {v}"))
}

#[test]
fn clean_cube_has_no_findings() {
    let r = run(cube());
    assert_eq!(r["verdict"]["watertight"], json!(true));
    assert_eq!(r["verdict"]["clean"], json!(true), "{}", r["verdict"]);
    assert_eq!(n(&r["components"]["count"]), 1);
    assert_eq!(r["components"]["items"][0]["class"], json!("body"));
    assert_eq!(r["components"]["items"][0]["volume_sign"], json!("+"));
    for k in [&r["nonmanifold"]["edges"], &r["boundary"]["edges"], &r["double_walls"]["faces"], &r["t_junctions"]["count"],
        &r["orientation"]["faces_to_flip"], &r["duplicates"]["same_winding_faces"], &r["degenerate"]["zero_area_faces"]]
    {
        assert_eq!(n(k), 0);
    }
}

#[test]
fn nonmanifold_fin_and_histogram() {
    // one fin on edge 0-1 (3 faces), two fins on edge 2-6 (4 faces): two clusters
    let mut m = cube();
    m.positions.push([0.5, -1.0, -1.0]);
    m.positions.push([1.5, 1.5, 0.5]);
    m.positions.push([2.0, 1.0, 0.5]);
    m.triangles.push([0, 1, 8]);
    m.triangles.push([2, 6, 9]);
    m.triangles.push([6, 2, 10]);
    let r = run(m);
    let nm = &r["nonmanifold"];
    assert_eq!(n(&nm["edges"]), 2);
    assert_eq!(nm["faces_per_edge"], json!({"3": 1, "4": 1}));
    assert_eq!(n(&nm["max_faces_per_edge"]), 4);
    assert_eq!(n(&nm["clusters"]["count"]), 2);
    assert_eq!(n(&nm["faces_touching"]), 2 + 1 + 2 + 2);
}

#[test]
fn boundary_loop_of_a_missing_triangle() {
    let mut m = cube();
    m.triangles.remove(2); // a top triangle
    let r = run(m);
    let b = &r["boundary"];
    assert_eq!(n(&b["edges"]), 3);
    assert_eq!(n(&b["loops"]), 1);
    assert_eq!(n(&b["open_chains"]), 0);
    assert_eq!(n(&b["planar_loops"]), 1);
    assert_eq!(n(&b["pierced_loops"]), 0);
    // FYM-DG2 (brief item 1, deliberate change): a closed body with one small hole is the BODY with the `open` flag
    // (DG1 called it `open_sheet`)
    assert_eq!(r["components"]["items"][0]["class"], json!("body"));
    assert_eq!(r["components"]["items"][0]["flags"], json!(["open"]));
    assert_eq!(r["verdict"]["watertight"], json!(false));
}

#[test]
fn pierced_loop_and_self_intersection() {
    let m = TriMesh::new(
        vec![[0., 0., 0.], [2., 0., 0.], [0., 2., 0.], [0.5, 0.5, -1.], [0.5, 0.5, 1.], [1.0, 0.2, 0.]],
        vec![[0, 1, 2], [3, 5, 4]],
    );
    let p = DiagParams { self_intersections: true, ..Default::default() };
    let r = run_p(m.clone(), &p);
    assert_eq!(n(&r["self_intersections"]["pairs"]), 1);
    assert_eq!(n(&r["self_intersections"]["faces"]), 2);
    assert_eq!(n(&r["self_intersections"]["clusters"]["count"]), 1);
    assert_eq!(n(&r["boundary"]["pierced_loops"]), 2);
    // opt-in: off by default
    let r0 = run(m);
    assert_eq!(r0["self_intersections"]["computed"], json!(false));
}

#[test]
fn duplicates_same_and_opposite() {
    let mut m = cube();
    m.triangles.push([0, 2, 1]); // same winding as face 0
    m.triangles.push([4, 6, 5]); // opposite of face 2
    let r = run(m);
    assert_eq!(n(&r["duplicates"]["same_winding_faces"]), 1);
    assert_eq!(n(&r["duplicates"]["opposite_winding_pairs"]), 1);
}

#[test]
fn zero_area_faces_and_isolated_vertices() {
    let mut m = cube();
    m.positions.extend([[3., 0., 0.], [4., 0., 0.], [5., 0., 0.], [9., 9., 9.], [8., 8., 8.]]);
    m.triangles.push([8, 9, 10]); // collinear: zero area
    let r = run(m);
    assert_eq!(n(&r["degenerate"]["zero_area_faces"]), 1);
    assert_eq!(n(&r["isolated_vertices"]), 2);
}

#[test]
fn degenerate_index_faces_counted_by_the_weld() {
    let mut m = cube();
    m.triangles.push([0, 0, 1]);
    m.positions.push([0.0, 0.0, 0.0]); // duplicate of vertex 0
    m.triangles.push([8, 0, 3]); // collapses after the exact weld
    let (keep, deg, collapsed) = weld_keep(&mut m, 0.0).unwrap();
    assert_eq!((deg, collapsed), (1, 1));
    assert_eq!(keep.len(), 12);
}

#[test]
fn t_junction_on_a_split_edge() {
    let v = vec![[0., 0., 0.], [1., 0., 0.], [1., 2., 0.], [0., 2., 0.], [2., 0., 0.], [2., 2., 0.], [1., 1., 0.]];
    let f = vec![[0, 1, 2], [0, 2, 3], [1, 4, 6], [6, 4, 5], [6, 5, 2]];
    let r = run(TriMesh::new(v, f));
    assert_eq!(n(&r["t_junctions"]["count"]), 1);
    assert_eq!(n(&r["t_junctions"]["items"][0]["vertex"]), 6);
}

#[test]
fn one_flipped_face() {
    let mut m = cube();
    m.triangles[5] = [0, 4, 5];
    let r = run(m);
    let o = &r["orientation"];
    assert_eq!(n(&o["inconsistent_edges"]), 3);
    assert_eq!(n(&o["faces_to_flip"]), 1);
    assert_eq!(n(&o["patches"]), 1);
    assert_eq!(n(&o["non_orientable_edges"]), 0);
}

#[test]
fn inverted_shell_and_debris() {
    let mut inv = cube_at([5.0, 0.0, 0.0], 1.0);
    for t in &mut inv.triangles {
        t.swap(1, 2);
    }
    let big = cube_at([0.0; 3], 3.0);
    let tiny = cube_at([-2.0, 0.0, 0.0], 0.01);
    let r = run(join(&join(&big, &inv), &tiny));
    let c = &r["components"];
    assert_eq!(n(&c["count"]), 3);
    assert_eq!(n(&c["by_class"]["body"]), 1);
    assert_eq!(n(&c["by_class"]["inverted"]), 1);
    assert_eq!(n(&c["by_class"]["debris"]), 1);
    assert_eq!(n(&c["nonpositive_volume"]), 1);
    assert_eq!(n(&r["orientation"]["inside_out_components"]), 1);
    assert_eq!(n(&r["orientation"]["faces_to_flip"]), 0);
}

#[test]
fn open_sheet_and_flat_shell_classes() {
    let sheet = TriMesh::new(vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], vec![[0, 1, 2]]);
    let flat = TriMesh::new(vec![[5., 0., 0.], [6., 0., 0.], [5., 1., 0.]], vec![[0, 1, 2], [0, 2, 1]]);
    let r = run(join(&join(&cube_at([0.0, 0.0, 3.0], 1.0), &sheet), &flat));
    let c = &r["components"]["by_class"];
    assert_eq!((n(&c["open_sheet"]), n(&c["flat_shell"]), n(&c["body"])), (1, 1, 1));
}

#[test]
fn double_wall_plate_under_the_bottom() {
    let plate = TriMesh::new(vec![[0., 0., -0.002], [1., 0., -0.002], [1., 1., -0.002], [0., 1., -0.002]], vec![[0, 1, 2], [0, 2, 3]]);
    let r = run(join(&cube(), &plate));
    assert_eq!(n(&r["double_walls"]["faces"]), 4);
    let share = r["double_walls"]["area_share"].as_f64().unwrap();
    assert!((share - 2.0 / 7.0).abs() < 1e-5, "{share}");
}

#[test]
fn inner_shell_hidden_with_visibility() {
    let inner = cube_at([0.25; 3], 0.5);
    let p = DiagParams { visibility: Some(Default::default()), ..Default::default() };
    let r = run_p(join(&cube(), &inner), &p);
    assert_eq!(n(&r["components"]["by_class"]["inner_hidden"]), 1);
    assert_eq!(n(&r["components"]["by_class"]["body"]), 1);
    assert_eq!(r["visibility"]["computed"], json!(true));
}

fn a_uv(m: &TriMesh) -> Vec<[f32; 2]> {
    m.triangles.iter().flat_map(|t| t.map(|v| [m.positions[v as usize][0] as f32, m.positions[v as usize][1] as f32])).collect()
}

#[test]
fn uv_charts_and_flips() {
    // a unit square of two triangles; UVs continuous across the diagonal = 1 chart; then a seam = 2 charts
    let m = TriMesh::new(vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]], vec![[0, 1, 2], [0, 2, 3]]);
    let uv = |p: [f64; 3]| [p[0] as f32, p[1] as f32];
    let mut w = WedgeAttrs { uv0: m.triangles.iter().flat_map(|t| t.map(|v| uv(m.positions[v as usize]))).collect(), ..Default::default() };
    let charts = |m: &TriMesh, w: &WedgeAttrs| {
        let mut mm = m.clone();
        let st = attribute_stage(&mm, w.clone(), true, &[]);
        let (keep, _, _) = weld_keep(&mut mm, 0.0).unwrap();
        diagnose(mm, &DiagParams::default(), Some((st, keep.as_slice())), json!({})).unwrap().0["attributes"]["uv0"].clone()
    };
    let a = charts(&m, &w);
    assert_eq!((n(&a["charts"]), n(&a["flipped_faces"]), n(&a["overlap_faces"])), (1, 0, 0));
    w.uv0[4] = [5.0, 5.0]; // second face, corner at vertex 2: a seam on the shared edge
    let b = charts(&m, &w);
    assert_eq!(n(&b["charts"]), 2);
    assert_eq!(n(&b["corners_outside_01"]), 1);
    // mirror the second face in U: a flip against the majority (1 of 2 is a tie: the smaller side counts)
    let mut w2 = WedgeAttrs { uv0: w.uv0.clone(), ..Default::default() };
    w2.uv0[3] = [0.0, 0.0];
    w2.uv0[4] = [-1.0, 1.0];
    w2.uv0[5] = [0.0, 1.0];
    let c = charts(&m, &w2);
    assert_eq!(n(&c["flipped_faces"]), 1);
    // the mirrored face is its own chart (its UVs differ at the shared edge): not a flip within a chart
    assert_eq!(n(&c["flipped_within_charts"]), 0);
    // a face turned inside one chart: keep the shared edge's UVs, move only the third corner across it
    let mut w3 = WedgeAttrs { uv0: a_uv(&m), ..Default::default() };
    w3.uv0[5] = [2.0, 0.0];
    let d = charts(&m, &w3);
    assert_eq!((n(&d["charts"]), n(&d["flipped_within_charts"])), (1, 1));
}

#[test]
fn verdict_lists_commands_from_the_table() {
    let mut m = cube();
    m.triangles.remove(2);
    let r = run(m);
    let f = r["verdict"]["findings"].as_array().unwrap();
    let b = f.iter().find(|x| x["finding"] == json!("boundary_loops")).expect("boundary finding");
    assert_eq!(n(&b["count"]), 1);
    let cmds = b["commands"].as_array().unwrap();
    assert!(!cmds.is_empty());
    assert!(cmds.iter().all(|c| c["command"].as_str().unwrap().starts_with("fymesher ")));
}

#[test]
fn mark_mesh_holds_the_defect_neighbourhood() {
    let mut m = cube();
    m.positions.push([0.5, -1.0, -1.0]);
    m.triangles.push([0, 1, 8]);
    let p = DiagParams { collect_marks: true, ..Default::default() };
    let mut mm = m.clone();
    weld_keep(&mut mm, 0.0).unwrap();
    let (_, marks, back) = diagnose(mm, &p, None, json!({})).unwrap();
    let (out, w, s) = mark_mesh(&back, &marks, 2, 300_000);
    assert!(out.n_faces() > 0 && out.n_faces() <= back.n_faces());
    assert_eq!(w.materials.len(), MARK_CLASSES.len() + 1);
    assert_eq!(w.material.len(), out.n_faces());
    assert!(n(&s["faces_per_class"]["nonmanifold"]) >= 3);
}

#[test]
fn report_is_deterministic() {
    let mut m = join(&cube(), &cube_at([0.5; 3], 1.0));
    m.triangles.remove(0);
    let p = DiagParams { self_intersections: true, ..Default::default() };
    let strip = |mut v: Value| {
        v.as_object_mut().unwrap().remove("seconds");
        v
    };
    let a = strip(run_p(m.clone(), &p));
    let b = strip(run_p(m, &p));
    assert_eq!(a, b);
}
