//! FYM-DG2: diagnose second pass: body role + flags, the verdict PLAN, the capped / spread mark file, and the LAYERS
//! pass (offset shell vs inner part vs cavity, folded sheet) with route_signals.

use fymesher_core::attrs::WedgeAttrs;
use fymesher_core::diagnose::{
    attribute_stage, diagnose,
    mark::{mark_mesh, water_fill},
    plan, weld_keep, DiagParams, Marks,
};
use fymesher_core::TriMesh;
use serde_json::{json, Value};

/// UV sphere, outward winding.
fn sphere(c: [f64; 3], r: f64, stacks: usize, slices: usize) -> TriMesh {
    let mut p = vec![[c[0], c[1], c[2] + r]];
    for i in 1..stacks {
        let th = std::f64::consts::PI * i as f64 / stacks as f64;
        for j in 0..slices {
            let ph = 2.0 * std::f64::consts::PI * j as f64 / slices as f64;
            p.push([c[0] + r * th.sin() * ph.cos(), c[1] + r * th.sin() * ph.sin(), c[2] + r * th.cos()]);
        }
    }
    p.push([c[0], c[1], c[2] - r]);
    let s = (p.len() - 1) as u32;
    let ring = |i: usize, j: usize| (1 + (i - 1) * slices + j % slices) as u32;
    let mut t = Vec::new();
    for j in 0..slices {
        t.push([0, ring(1, j), ring(1, j + 1)]);
    }
    for i in 1..stacks - 1 {
        for j in 0..slices {
            t.push([ring(i, j), ring(i + 1, j), ring(i + 1, j + 1)]);
            t.push([ring(i, j), ring(i + 1, j + 1), ring(i, j + 1)]);
        }
    }
    for j in 0..slices {
        t.push([ring(stacks - 1, j), s, ring(stacks - 1, j + 1)]);
    }
    TriMesh::new(p, t)
}

fn box_at(lo: [f64; 3], hi: [f64; 3]) -> TriMesh {
    let v = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.], [0., 0., 1.], [1., 0., 1.], [1., 1., 1.], [0., 1., 1.]];
    let f = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]];
    TriMesh::new(v.iter().map(|q| [0, 1, 2].map(|k| lo[k] + q[k] * (hi[k] - lo[k]))).collect(), f.to_vec())
}

fn flip(mut m: TriMesh) -> TriMesh {
    for t in &mut m.triangles {
        t.swap(1, 2);
    }
    m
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

fn comp(r: &Value, id: u64) -> &Value {
    r["components"]["items"].as_array().unwrap().iter().find(|c| c["id"] == json!(id)).expect("component row")
}

fn layer_rows(r: &Value) -> Vec<Value> {
    r["layers"]["items"].as_array().unwrap().clone()
}

fn plan_rules(r: &Value) -> Vec<String> {
    r["verdict"]["plan"].as_array().unwrap().iter().map(|s| s["rule"].as_str().unwrap().to_string()).collect()
}

// ---------------------------------------------------------------- item 1: body role + flags

#[test]
fn dg2_body_with_a_small_hole_is_the_body_with_the_open_flag() {
    let mut big = sphere([0.0; 3], 1.0, 24, 48);
    big.triangles.remove(300);
    let mut part = sphere([3.0, 0.0, 0.0], 0.4, 16, 32);
    part.triangles.remove(100); // a part (not the body) with a small hole: keeps its solid class + open flag
    let disc = TriMesh::new(vec![[0., 3., 0.], [0.3, 3., 0.], [0.3, 3.3, 0.], [0., 3.3, 0.]], vec![[0, 1, 2], [0, 2, 3]]);
    let r = run(join(&join(&big, &part), &disc));
    let c = &r["components"];
    assert_eq!(n(&c["count"]), 3);
    let body = n(&c["body"]);
    let b = comp(&r, body);
    assert_eq!(b["class"], json!("body"));
    assert_eq!(b["role"], json!("body"));
    assert_eq!(b["flags"], json!(["open"]));
    assert_eq!(n(&b["boundary_edges"]), 3);
    let others: Vec<&Value> = c["items"].as_array().unwrap().iter().filter(|x| x["id"] != json!(body)).collect();
    let p = others.iter().find(|x| n(&x["faces"]) > 2).unwrap();
    assert_eq!((p["class"].clone(), p["role"].clone(), p["flags"].clone()), (json!("body"), json!("part"), json!(["open"])));
    let d = others.iter().find(|x| n(&x["faces"]) == 2).unwrap();
    assert_eq!((d["class"].clone(), d["role"].clone()), (json!("open_sheet"), json!("sheet")));
    assert_eq!(n(&c["by_role"]["body"]), 1);
    assert_eq!(n(&c["by_class"]["open_sheet"]), 1);
    assert_eq!(n(&c["by_flag"]["open"]), 3);
}

#[test]
fn dg2_an_inside_out_non_manifold_body_stays_the_body_with_flags() {
    let mut m = flip(sphere([0.0; 3], 1.0, 12, 24));
    let k = m.positions.len() as u32;
    m.positions.push([0.0, 0.0, 1.2]); // a small fin near the top (its open cone volume stays far below the sphere's)
    let t = m.triangles[40];
    m.triangles.push([t[0], t[1], k]); // a fin: one non-manifold edge
    let r = run(m);
    let b = comp(&r, n(&r["components"]["body"]));
    assert_eq!(b["class"], json!("body"));
    let flags: Vec<&str> = b["flags"].as_array().unwrap().iter().map(|f| f.as_str().unwrap()).collect();
    assert!(flags.contains(&"inverted") && flags.contains(&"non_manifold") && flags.contains(&"open"), "{flags:?}");
    assert_eq!(n(&r["orientation"]["inside_out_components"]), 1);
}

#[test]
fn dg2_no_body_when_no_component_holds_half() {
    let r = run(join(&join(&box_at([0.; 3], [1.; 3]), &box_at([2., 0., 0.], [3., 1., 1.])), &box_at([4., 0., 0.], [5., 1., 1.])));
    assert_eq!(r["components"]["body"], Value::Null);
    assert_eq!(n(&r["components"]["by_role"]["part"]), 3);
}

// ---------------------------------------------------------------- item 4: layers

#[test]
fn dg2_layers_nested_offset_shell() {
    let r = run(join(&sphere([0.0; 3], 1.0, 24, 48), &sphere([0.0; 3], 0.97, 24, 48)));
    let rows = layer_rows(&r);
    let pair = rows.iter().find(|x| x["kind"] == json!("pair")).expect("pair row");
    assert_eq!(pair["verdict"], json!("offset_shell"), "{pair}");
    assert!((pair["gap_mean"].as_f64().unwrap() - 0.03).abs() < 0.005, "{pair}");
    assert!(pair["parallel_share"].as_f64().unwrap() > 0.9);
    let s = &r["route_signals"];
    assert_eq!(n(&s["offset_shells"]), 1);
    assert_eq!(n(&s["inner_parts"]), 0);
    assert!(s["double_shell_area_share"].as_f64().unwrap() > 0.9, "{s}");
}

#[test]
fn dg2_layers_bulb_in_a_lamp_is_an_inner_part() {
    let shade = sphere([0.0; 3], 1.0, 24, 48);
    let bulb = join(&sphere([0.0, 0.0, -0.3], 0.3, 12, 24), &box_at([-0.05, -0.05, -0.62], [0.05, 0.05, -0.55]));
    let r = run(join(&shade, &bulb));
    let rows = layer_rows(&r);
    let pair = rows.iter().find(|x| x["kind"] == json!("pair") && x["nested"] == json!(true)).expect("nested pair row");
    assert_eq!(pair["verdict"], json!("inner_part"), "{pair}");
    let s = &r["route_signals"];
    assert!(n(&s["inner_parts"]) + n(&s["inner_parts_small"]) >= 1, "{s}");
    assert_eq!(n(&s["offset_shells"]), 0, "{s}");
    assert!(s["double_shell_area_share"].as_f64().unwrap() < 0.1, "{s}");
}

#[test]
fn dg2_layers_folded_sheet_is_a_self_offset_shell() {
    // one strip folded back over itself at x = 1: lower layer z = 0 (normal +z), upper layer z = 0.01 (normal -z)
    let nx = 40;
    let mut p = Vec::new();
    for i in 0..=nx {
        let x = i as f64 / nx as f64;
        p.push([x, 0.0, 0.0]);
        p.push([x, 1.0, 0.0]);
    }
    for i in 0..=nx {
        let x = 1.0 - i as f64 / nx as f64;
        p.push([x, 0.0, 0.01]);
        p.push([x, 1.0, 0.01]);
    }
    let mut t = Vec::new();
    for i in 0..(2 * nx + 1) as u32 {
        let (a, b, c, d) = (2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 3);
        t.push([a, c, d]);
        t.push([a, d, b]);
    }
    let r = run(TriMesh::new(p, t));
    assert_eq!(n(&r["components"]["count"]), 1);
    let rows = layer_rows(&r);
    let me = rows.iter().find(|x| x["kind"] == json!("self")).expect("self row");
    assert_eq!(me["verdict"], json!("offset_shell"), "{me}");
    assert!(me["coverage_a"].as_f64().unwrap() > 0.8, "{me}");
    assert!(r["route_signals"]["double_shell_area_share"].as_f64().unwrap() > 0.8);
}

#[test]
fn dg2_layers_cavity_in_a_block() {
    let r = run(join(&box_at([0.; 3], [2.; 3]), &flip(box_at([0.5; 3], [1.5; 3]))));
    let rows = layer_rows(&r);
    let pair = rows.iter().find(|x| x["kind"] == json!("pair")).expect("pair row");
    assert_eq!(pair["verdict"], json!("cavity"), "{pair}");
    assert_eq!(n(&r["route_signals"]["cavities"]), 1);
    assert_eq!(n(&r["route_signals"]["inner_parts"]), 0);
}

#[test]
fn dg2_layers_crate_in_a_crate_is_an_inner_part_not_an_offset() {
    // a scaled copy is an exact offset of a box, but at a gap of 1/4 of the side and 1/4 of the area: inner part
    let r = run(join(&box_at([0.; 3], [2.; 3]), &box_at([0.5; 3], [1.5; 3])));
    let pair = layer_rows(&r).into_iter().find(|x| x["kind"] == json!("pair")).expect("pair row");
    assert_eq!(pair["verdict"], json!("inner_part"), "{pair}");
}

#[test]
fn dg2_layers_off_gives_no_signal() {
    let p = DiagParams { layers: false, ..Default::default() };
    let r = run_p(box_at([0.; 3], [1.; 3]), &p);
    assert_eq!(r["layers"]["computed"], json!(false));
    assert_eq!(r["route_signals"], Value::Null);
}

// ---------------------------------------------------------------- item 2: plan

#[test]
fn dg2_plan_multi_layer_open_shell_names_close_outer_first() {
    // back-to-back double skin (inner copy inside-out, gap 0.003) with one hole and one fin
    let mut outer = sphere([0.0; 3], 1.0, 24, 48);
    outer.triangles.remove(200);
    let mut m = join(&outer, &flip(sphere([0.0; 3], 0.997, 24, 48)));
    let k = m.positions.len() as u32;
    m.positions.push([0.0, 0.0, 3.0]);
    let t = m.triangles[500];
    m.triangles.push([t[0], t[1], k]);
    let r = run(m);
    assert!(r["double_walls"]["area_share"].as_f64().unwrap() >= 0.5, "{}", r["double_walls"]);
    assert_eq!(plan_rules(&r)[0], "multi_layer_open_shell", "{}", r["verdict"]["plan"]);
    let f = r["verdict"]["findings"].as_array().unwrap();
    let b = f.iter().find(|x| x["finding"] == json!("boundary_loops")).unwrap();
    assert!(b["commands"][0]["command"].as_str().unwrap().contains("close"), "{b}");
    assert_eq!(n(&b["commands"][0]["plan_step"]), 1);
}

#[test]
fn dg2_plan_closed_generated_double_shell_names_the_consolidation_recipe() {
    let r = run(join(&sphere([0.0; 3], 1.0, 24, 48), &flip(sphere([0.0; 3], 0.997, 24, 48))));
    let rules = plan_rules(&r);
    assert_eq!(rules[0], "generated_double_shell", "{}", r["verdict"]["plan"]);
    assert!(r["verdict"]["plan"][0]["command"].as_str().unwrap().contains("generated_consolidate.json"));
}

#[test]
fn dg2_plan_closed_but_noisy_is_plain_clean() {
    // FYM-DG3 changed this on purpose: a closed ONE-component input that is not watertight now gets clean with the closing
    // rounds in the same step (closed_one_body_noisy); plain clean stays the step for multi-part inputs (dg3_plan_cli.rs).
    let mut m = box_at([0.; 3], [1.; 3]);
    m.triangles.push([0, 2, 1]); // duplicate face: non-manifold edges, no boundary
    let r = run(m);
    assert_eq!(n(&r["boundary"]["edges"]), 0);
    assert_eq!(plan_rules(&r)[0], "closed_one_body_noisy", "{}", r["verdict"]["plan"]);
    assert_eq!(r["verdict"]["plan"][0]["command"], json!("fymesher clean <in> -o clean.glb --params '{\"close\": \"outer\"}'"));
}

#[test]
fn dg2_plan_many_open_loops_is_clean_with_fair_fill() {
    let mut m = sphere([0.0; 3], 1.0, 24, 48);
    // 12 holes far apart: every 4th stack band, faces spaced by 8 slices
    let mut drop: Vec<usize> = (0..12).map(|i| 48 + 2 * 48 * (2 * (i / 6)) + 16 * (i % 6)).collect();
    drop.sort_unstable();
    for &f in drop.iter().rev() {
        m.triangles.remove(f);
    }
    let r = run(m);
    assert_eq!(n(&r["boundary"]["loops"]), 12, "{}", r["boundary"]);
    assert_eq!(plan_rules(&r)[0], "many_open_loops");
    assert!(r["verdict"]["plan"][0]["command"].as_str().unwrap().contains("fair"));
}

#[test]
fn dg2_plan_keep_uv_with_non_manifold_is_the_attributes_run() {
    let mut m = box_at([0.; 3], [1.; 3]);
    m.positions.push([0.5, -1.0, -1.0]);
    m.triangles.push([0, 1, 8]);
    let uv: Vec<[f32; 2]> = m.triangles.iter().flat_map(|t| t.map(|v| [m.positions[v as usize][0] as f32, m.positions[v as usize][1] as f32])).collect();
    let w = WedgeAttrs { uv0: uv, ..Default::default() };
    let st = attribute_stage(&m, w, false, &[]);
    let (keep, _, _) = weld_keep(&mut m, 0.0).unwrap();
    let r = diagnose(m, &DiagParams::default(), Some((st, keep.as_slice())), json!({})).unwrap().0;
    assert_eq!(plan_rules(&r)[0], "keep_uv_nonmanifold", "{}", r["verdict"]["plan"]);
    assert!(r["verdict"]["plan"][0]["command"].as_str().unwrap().contains("--attributes"));
}

#[test]
fn dg2_plan_says_when_no_command_addresses_a_finding() {
    let v = vec![[0., 0., 0.], [1., 0., 0.], [1., 2., 0.], [0., 2., 0.], [2., 0., 0.], [2., 2., 0.], [1., 1., 0.]];
    let f = vec![[0, 1, 2], [0, 2, 3], [1, 4, 6], [6, 4, 5], [6, 5, 2]];
    let r = run(TriMesh::new(v, f));
    let u = r["verdict"]["unaddressed"].as_array().unwrap();
    let tj = u.iter().find(|x| x["finding"] == json!("t_junctions")).expect("t-junction unaddressed");
    assert!(tj["reason"].as_str().unwrap().starts_with("no command of this repo"));
}

#[test]
fn dg2_plan_table_commands_are_unique_repo_commands() {
    let all = plan::all_commands();
    assert!(all.len() >= 8);
    assert!(all.iter().all(|c| c.starts_with("fymesher ")));
    for r in plan::PLAN_RULES {
        assert!(!r.addresses.is_empty() && !r.when.is_empty(), "{}", r.id);
    }
}

// ---------------------------------------------------------------- item 3: mark caps

#[test]
fn dg2_mark_is_capped_and_spread_over_the_clusters() {
    // 10 far-apart boxes = 10 clusters of one class; a cap of 20 seed faces must show all 10 clusters
    let mut m = box_at([0.; 3], [1.; 3]);
    for i in 1..10 {
        m = join(&m, &box_at([3.0 * i as f64, 0., 0.], [3.0 * i as f64 + 1.0, 1., 1.]));
    }
    let all: Vec<u32> = (0..m.n_faces() as u32).collect();
    let marks = Marks { classes: vec![("nonmanifold", all.clone())], totals: vec![("nonmanifold", all.len())] };
    let (out, _, s) = mark_mesh(&m, &marks, 0, 20);
    assert_eq!(out.n_faces(), 20);
    assert_eq!(s["truncated"]["nonmanifold"], json!({"shown": 20, "total": 120}));
    assert_eq!(s["truncated_classes"], json!(["nonmanifold"]));
    // every box (x range [3i, 3i+1]) holds at least one shown face
    for i in 0..10 {
        let x0 = 3.0 * i as f64;
        assert!(out.triangles.iter().any(|t| (0..3).all(|k| (x0 - 1e-9..=x0 + 1.0 + 1e-9).contains(&out.positions[t[k] as usize][0]))), "box {i}");
    }
    // with rings the total cap holds too
    let (out2, _, s2) = mark_mesh(&m, &marks, 2, 30);
    assert!(out2.n_faces() <= 30, "{s2}");
}

#[test]
fn dg2_mark_cap_is_shared_between_classes() {
    let m = join(&box_at([0.; 3], [1.; 3]), &box_at([3., 0., 0.], [4., 1., 1.]));
    let a: Vec<u32> = (0..12).collect();
    let b: Vec<u32> = (12..24).collect();
    let marks = Marks { classes: vec![("nonmanifold", a), ("boundary", b)], totals: vec![("nonmanifold", 12), ("boundary", 12)] };
    let (_, _, s) = mark_mesh(&m, &marks, 0, 10);
    assert_eq!(s["truncated"]["nonmanifold"]["shown"], json!(5));
    assert_eq!(s["truncated"]["boundary"]["shown"], json!(5));
    assert_eq!(water_fill(&[2, 100], 10), vec![2, 8]);
}

#[test]
fn dg2_report_with_layers_is_deterministic() {
    let m = join(&join(&sphere([0.0; 3], 1.0, 24, 48), &sphere([0.0; 3], 0.97, 24, 48)), &box_at([0.2; 3], [0.4; 3]));
    let strip = |mut v: Value| {
        v.as_object_mut().unwrap().remove("seconds");
        v
    };
    assert_eq!(strip(run(m.clone())), strip(run(m)));
}
