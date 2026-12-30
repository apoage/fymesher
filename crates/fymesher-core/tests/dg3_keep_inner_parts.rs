//! FYM-DG3: `clean.t210` `keep_inner_parts` (opt-in): components diagnose's layers verdict calls `inner_part`
//! (closed, nested, positive volume, not an offset shell, not debris-sized) are set aside before the passes and put
//! back unchanged; cavities, offset shells and debris are cleaned as before. Params are built from JSON so the file
//! compiles against a CleanParams without the field (red-first: the parse fails there).
//! FYM-K1 changed three tests on purpose: keeping is the default now (`inner_parts: keep`), so "plain clean" became
//! the explicit `inner_parts: drop` where a test needs the dropping result.

use fymesher_core::clean::{clean, CleanParams};
use fymesher_core::diagnose::{diagnose, weld_keep, DiagParams};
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
    serde_json::from_value(v).expect("clean params parse (keep_inner_parts is a known field)")
}

fn keep() -> CleanParams {
    params(json!({"keep_inner_parts": true}))
}

fn report(r: &impl serde::Serialize) -> Value {
    serde_json::to_value(r).unwrap()
}

fn lamp() -> (TriMesh, TriMesh) {
    let shade = sphere([0.0; 3], 1.0, 24, 48);
    let bulb = sphere([0.0, 0.0, -0.3], 0.3, 12, 24);
    (shade, bulb)
}

fn has_all_vertices(out: &TriMesh, part: &TriMesh) -> bool {
    let bits: std::collections::HashSet<[u64; 3]> = out.positions.iter().map(|q| q.map(f64::to_bits)).collect();
    part.positions.iter().all(|q| bits.contains(&q.map(f64::to_bits)))
}

fn route_signals(m: &TriMesh) -> Value {
    let mut m = m.clone();
    weld_keep(&mut m, 0.0).unwrap();
    diagnose(m, &DiagParams::default(), None, json!({})).unwrap().0["route_signals"].clone()
}

#[test]
fn dg3_plain_clean_drops_the_bulb_keep_inner_parts_puts_it_back() {
    let (shade, bulb) = lamp();
    let m = join(&shade, &bulb);
    let (plain, _) = clean(&m, &params(json!({"inner_parts": "drop"})), &|_| {});
    assert_eq!(plain.n_faces(), shade.n_faces(), "inner_parts drop removes the hidden bulb (the destructive case)");
    let (kept, rep) = clean(&m, &keep(), &|_| {});
    assert_eq!(kept.n_faces(), shade.n_faces() + bulb.n_faces());
    assert!(has_all_vertices(&kept, &bulb), "the bulb comes back bit-identical");
    let r = report(&rep);
    assert_eq!(r["inner_parts_kept"]["found"], json!(1), "{}", r["inner_parts_kept"]);
    assert_eq!(r["inner_parts_kept"]["components"], json!(1));
    assert_eq!(r["inner_parts_kept"]["faces"], json!(bulb.n_faces()));
    assert_eq!(r["params"]["keep_inner_parts"], json!(true));
    // the shared test: diagnose counts the same inner part, before and after
    assert_eq!(route_signals(&m)["inner_parts"], json!(1));
    assert_eq!(route_signals(&kept)["inner_parts"], json!(1));
    assert!(fymesher_core::watertight::topo_summary(&kept).watertight);
}

#[test]
fn dg3_keep_inner_parts_leaves_cavities_offset_shells_and_debris_to_clean() {
    let cases: Vec<(&str, TriMesh)> = vec![
        ("cavity", join(&box_at([0.; 3], [2.; 3]), &flip(box_at([0.5; 3], [1.5; 3])))),
        ("offset_shell", join(&sphere([0.0; 3], 1.0, 24, 48), &sphere([0.0; 3], 0.97, 24, 48))),
        ("debris", join(&sphere([0.0; 3], 1.0, 24, 48), &sphere([0.0, 0.0, 0.2], 0.02, 6, 8))),
    ];
    for (name, m) in cases {
        let (a, _) = clean(&m, &CleanParams::default(), &|_| {});
        let (b, rep) = clean(&m, &keep(), &|_| {});
        let r = report(&rep);
        assert_eq!(r["inner_parts_kept"]["found"], json!(0), "{name}: {}", r["inner_parts_kept"]);
        assert_eq!(r["inner_parts_kept"]["components"], json!(0), "{name}");
        assert_eq!(a.triangles, b.triangles, "{name}: nothing set aside -> the same output");
        assert_eq!(a.positions, b.positions, "{name}");
    }
}

#[test]
fn dg3_keep_inner_parts_off_keeps_default_bytes() {
    let d = report(&CleanParams::default());
    assert!(d.get("keep_inner_parts").is_none(), "default params dump unchanged: {d}");
    assert!(d.get("inner_parts").is_none(), "FYM-K1: inner_parts is not written while keep (the default): {d}");
    let (shade, bulb) = lamp();
    let (_, rep) = clean(&join(&shade, &bulb), &params(json!({"keep_inner_parts": false})), &|_| {});
    let r = report(&rep);
    assert!(r.get("inner_parts_kept").is_none());
    // FYM-K1 (changed on purpose): the alias given as false is the explicit drop, written to the params dump
    assert_eq!(r["params"]["keep_inner_parts"], json!(false));
}

#[test]
fn dg3_keep_inner_parts_survives_close_outer_and_a_hole_in_the_shade() {
    let (mut shade, bulb) = lamp();
    shade.triangles.remove(3); // a hole near the top pole
    let m = join(&shade, &bulb);
    let (plain, _) = clean(&m, &params(json!({"close": "outer", "inner_parts": "drop"})), &|_| {});
    assert!(!has_all_vertices(&plain, &bulb), "close:outer with inner_parts drop loses the bulb");
    let (out, rep) = clean(&m, &params(json!({"close": "outer", "keep_inner_parts": true})), &|_| {});
    assert!(has_all_vertices(&out, &bulb));
    assert_eq!(report(&rep)["inner_parts_kept"]["components"], json!(1));
    let w = fymesher_core::watertight::topo_summary(&out);
    assert!(w.watertight, "{w:?}");
    assert_eq!(route_signals(&out)["inner_parts"], json!(1));
}

#[test]
fn dg3_keep_inner_parts_carries_the_corner_tables() {
    let (shade, bulb) = lamp();
    let m = join(&shade, &bulb);
    let nf = m.n_faces();
    let w = fymesher_core::attrs::WedgeAttrs { uv0: (0..3 * nf).map(|i| [(i % 7) as f32 * 0.1, (i / 7 % 5) as f32 * 0.2]).collect(), ..Default::default() };
    let (out, rep, w2) = fymesher_core::attrs::clean::clean_attrs(&m, &w, &keep(), &|_| {}).unwrap();
    assert_eq!(w2.uv0.len(), 3 * out.n_faces());
    assert_eq!(report(&rep)["inner_parts_kept"]["components"], json!(1));
    // the bulb's corners keep their input UVs (bulb faces are the last input faces and come back last)
    let nb = bulb.n_faces();
    assert_eq!(&w2.uv0[3 * (out.n_faces() - nb)..], &w.uv0[3 * (nf - nb)..]);
}
