//! FYM-K1 (owner decision 2026-12-16): deliberate inner parts are KEPT by default (`clean.t210` `inner_parts: keep`);
//! `inner_parts: drop` is the aggressive result (the clean before FYM-K1); DG3's boolean `keep_inner_parts` stays an
//! alias. Keep-by-default must not keep a generated shell's nested bits (layers: double shell or 3+ cavities).
//! Params are built from JSON so the file compiles against a CleanParams without the field (red-first).

use fymesher_core::clean::{clean, CleanParams};
use fymesher_core::module::Module;
use fymesher_core::TriMesh;
use serde_json::{json, Value};

/// UV sphere, outward winding (as tests/dg2_diagnose.rs).
pub fn sphere(c: [f64; 3], r: f64, stacks: usize, slices: usize) -> TriMesh {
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

fn params(v: Value) -> CleanParams {
    serde_json::from_value(v).expect("clean params parse (inner_parts is a known field)")
}

fn has_all_vertices(out: &TriMesh, part: &TriMesh) -> bool {
    let bits: std::collections::HashSet<[u64; 3]> = out.positions.iter().map(|q| q.map(f64::to_bits)).collect();
    part.positions.iter().all(|q| bits.contains(&q.map(f64::to_bits)))
}

fn has_any_vertex(out: &TriMesh, part: &TriMesh) -> bool {
    let bits: std::collections::HashSet<[u64; 3]> = out.positions.iter().map(|q| q.map(f64::to_bits)).collect();
    part.positions.iter().any(|q| bits.contains(&q.map(f64::to_bits)))
}

fn lamp() -> (TriMesh, TriMesh, TriMesh) {
    let shade = sphere([0.0; 3], 1.0, 24, 48);
    let bulb = sphere([0.0, 0.0, -0.3], 0.3, 12, 24);
    (join(&shade, &bulb), shade, bulb)
}

#[test]
fn k1_default_clean_keeps_the_bulb() {
    let (m, shade, bulb) = lamp();
    let (out, rep) = clean(&m, &CleanParams::default(), &|_| {});
    assert_eq!(out.n_faces(), shade.n_faces() + bulb.n_faces(), "default clean keeps the deliberate inner part");
    assert!(has_all_vertices(&out, &bulb));
    let r = serde_json::to_value(&rep).unwrap();
    assert_eq!(r["inner_parts_kept"]["components"], json!(1), "{}", r["inner_parts_kept"]);
    assert!(r["params"].get("inner_parts").is_none(), "keep (the default) is not written to the params dump");
}

/// FYM-GM3n: the GM3 visibility pre-pass (`vis_proxy_above`, opt-in) must not drop a KEPT inner part: the bulb is set
/// aside before the passes, so the proxy (built from the pass input) never judges it deep-hidden; with the proxy on,
/// the default clean keeps the bulb and writes the same mesh as without it, and `drop` still removes it.
#[test]
fn gm3n_vis_proxy_does_not_drop_a_kept_inner_part() {
    let (m, shade, bulb) = lamp();
    let (plain, _) = clean(&m, &CleanParams::default(), &|_| {});
    let (out, rep) = clean(&m, &params(json!({"vis_proxy_above": 1000, "vis_proxy_faces": 1000})), &|_| {});
    let vp = rep.passes[0].vis_proxy.as_ref().expect("the proxy ran in pass 0 (shade alone has > 1000 faces)");
    assert_eq!(vp.transferred, 0, "nothing of the pass input (the shade) is deep hidden: {vp:?}");
    assert_eq!(out.n_faces(), shade.n_faces() + bulb.n_faces(), "the bulb is kept with the proxy on");
    assert!(has_all_vertices(&out, &bulb));
    assert_eq!(rep.inner_parts_kept.as_ref().map(|s| s.components), Some(1));
    assert_eq!((out.positions, out.triangles), (plain.positions, plain.triangles), "proxy on == proxy off");
    let (d, _) = clean(&m, &params(json!({"inner_parts": "drop", "vis_proxy_above": 1000, "vis_proxy_faces": 1000})), &|_| {});
    assert!(!has_any_vertex(&d, &bulb), "drop with the proxy still removes the bulb");
    assert_eq!(d.n_faces(), shade.n_faces());
}

#[test]
fn k1_drop_is_the_aggressive_result_and_equals_the_old_alias() {
    let (m, shade, bulb) = lamp();
    let (d, rep) = clean(&m, &params(json!({"inner_parts": "drop"})), &|_| {});
    assert_eq!(d.n_faces(), shade.n_faces(), "drop removes the hidden bulb");
    assert!(!has_any_vertex(&d, &bulb));
    let r = serde_json::to_value(&rep).unwrap();
    assert_eq!(r["params"]["inner_parts"], json!("drop"));
    assert!(r.get("inner_parts_kept").is_none());
    let (a, _) = clean(&m, &params(json!({"keep_inner_parts": false})), &|_| {});
    assert_eq!((a.positions, a.triangles), (d.positions, d.triangles), "alias false == drop");
    let (k, _) = clean(&m, &params(json!({"keep_inner_parts": true})), &|_| {});
    let (k2, _) = clean(&m, &params(json!({"inner_parts": "keep"})), &|_| {});
    assert_eq!((k.positions, k.triangles), (k2.positions, k2.triangles), "alias true == keep");
}

#[test]
fn k1_inner_parts_values_are_checked() {
    let m = fymesher_core::modules::clean::CleanT210;
    for bad in [
        json!({"inner_parts": "remove"}),
        json!({"inner_parts": "drop", "keep_inner_parts": true}),
        json!({"inner_parts": "keep", "keep_inner_parts": false}),
    ] {
        let e = match m.parse_params(&bad) {
            Ok(_) => panic!("{bad} must be refused"),
            Err(e) => e,
        };
        assert!(e.to_string().contains("inner_parts"), "{e}");
    }
    for ok in [
        json!({"inner_parts": "keep"}),
        json!({"inner_parts": "drop"}),
        json!({"keep_inner_parts": false}),
        json!({"keep_inner_parts": true}),
        json!({"inner_parts": "keep", "keep_inner_parts": true}),
        json!({"inner_parts": "drop", "keep_inner_parts": false}),
    ] {
        assert!(m.parse_params(&ok).is_ok(), "{ok}");
    }
}

#[test]
fn k1v_generated_shell_is_advisory_default_keeps_and_drop_removes() {
    // FYM-K1v (owner conservative-default rule): a body with 3 cavities (a multi-chamber housing or isosurface bubbles)
    // and one closed positive part nested in it: `generated_shell` is recorded as advisory (`true`), while default
    // `clean` still KEEPS the nested closed part; only `inner_parts: drop` removes it.
    let mut m = box_at([0.0; 3], [4.0; 3]);
    for k in 0..3 {
        let x = 0.4 + 1.1 * k as f64;
        m = join(&m, &flip(box_at([x, 0.4, 0.4], [x + 0.6, 1.0, 1.0])));
    }
    let part = box_at([1.5, 2.5, 2.5], [2.5, 3.5, 3.5]);
    m = join(&m, &part);
    let (out, rep) = clean(&m, &CleanParams::default(), &|_| {});
    let r = serde_json::to_value(&rep).unwrap();
    assert_eq!(r["inner_parts_kept"]["found"], json!(1), "{}", r["inner_parts_kept"]);
    assert_eq!(r["inner_parts_kept"]["generated_shell"], json!(true), "{}", r["inner_parts_kept"]);
    assert_eq!(r["inner_parts_kept"]["components"], json!(1), "{}", r["inner_parts_kept"]);
    assert!(has_all_vertices(&out, &part), "conservative default keeps the nested part even when generated_shell fires");
    let (d, _) = clean(&m, &params(json!({"inner_parts": "drop"})), &|_| {});
    assert!(!has_any_vertex(&d, &part), "inner_parts: drop removes the hidden nested part");
    // without cavities / double shell, generated_shell is false (absent from report)
    let (_, rep_lamp) = clean(&lamp().0, &CleanParams::default(), &|_| {});
    let r_lamp = serde_json::to_value(&rep_lamp).unwrap();
    assert!(r_lamp["inner_parts_kept"].get("generated_shell").is_none(), "{r_lamp}");
    // diagnose plan caution on an open 3-cavity housing with a nested part states that clean keeps it by default
    let mut open_m = m.clone();
    open_m.triangles.remove(0);
    fymesher_core::diagnose::weld_keep(&mut open_m, 0.0).unwrap();
    let diag = fymesher_core::diagnose::diagnose(open_m, &fymesher_core::diagnose::DiagParams::default(), None, json!({}))
        .unwrap()
        .0;
    let caution = diag["verdict"]["plan"][0]["caution"].as_str().expect("caution present");
    assert!(caution.contains("generated shell") && caution.contains("keeps them by default"), "{caution}");
}

#[test]
fn k1v_skin_outer_thirteen_solids_and_two_crossing_inverted_shells_do_not_panic() {
    // Reproduces the exact `len is 13 but the index is 13` topology of metaballs_00__gen in `skin.outer`:
    // 13 positive closed solids + 1 crossing inside-out shell (pushes solids to 14) + 1 non-crossing inside-out shell.
    let mut m = box_at([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);
    for i in 1..13 {
        let x = 3.0 * i as f64;
        m = join(&m, &box_at([x, 0.0, 0.0], [x + 1.0, 1.0, 1.0]));
    }
    m = join(&m, &flip(box_at([0.5, 0.2, 0.2], [1.5, 0.8, 0.8])));
    m = join(&m, &flip(box_at([60.0, 0.0, 0.0], [61.0, 1.0, 1.0])));
    let (out, _, rep) = fymesher_core::skin::outer_skin(&m, &fymesher_core::skin::SkinParams::default()).unwrap();
    assert!(out.n_faces() > 0 && rep.closed_components == 14);
}

#[test]
fn k1_route_signals_carry_distinct_parts_and_their_volume() {
    let (m, _, _) = lamp();
    let mut w = m.clone();
    fymesher_core::diagnose::weld_keep(&mut w, 0.0).unwrap();
    let rs = fymesher_core::diagnose::diagnose(w, &fymesher_core::diagnose::DiagParams::default(), None, json!({}))
        .unwrap()
        .0["route_signals"]
        .clone();
    assert_eq!(rs["inner_part_components"], json!(1), "{rs}");
    let v = rs["inner_part_volume"].as_f64().unwrap();
    let exact = 4.0 / 3.0 * std::f64::consts::PI * 0.3f64.powi(3);
    assert!((v / exact - 1.0).abs() < 0.05, "bulb volume {v} vs {exact}");
}
