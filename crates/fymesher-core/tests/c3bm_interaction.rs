//! FYM-C3bm: the two lanes never ran together: `keep_inner_parts` (DG3) with `close: outer` and both C3b switches
//! (`close_resolve_fill_crossings`, `close_skin_arrangement`) on an open lamp shade with a bulb inside: the bulb is
//! kept bit-identical AND the result is watertight.

use fymesher_core::clean::{clean, CleanParams};
use fymesher_core::TriMesh;
use serde_json::json;

/// UV sphere, outward winding (as tests/dg2_diagnose.rs).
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

fn has_all_vertices(out: &TriMesh, part: &TriMesh) -> bool {
    let bits: std::collections::HashSet<[u64; 3]> = out.positions.iter().map(|q| q.map(f64::to_bits)).collect();
    part.positions.iter().all(|q| bits.contains(&q.map(f64::to_bits)))
}

fn open_lamp() -> (TriMesh, TriMesh, TriMesh) {
    let mut shade = sphere([0.0; 3], 1.0, 24, 48);
    // cut a cap (face centroid z > 0.8): an open rim of a few dozen edges
    let cz = |s: &TriMesh, t: &[u32; 3]| t.iter().map(|&v| s.positions[v as usize][2]).sum::<f64>() / 3.0;
    let kept: Vec<[u32; 3]> = shade.triangles.iter().copied().filter(|t| cz(&shade, t) <= 0.8).collect();
    shade.triangles = kept;
    let bulb = sphere([0.0, 0.0, -0.3], 0.3, 12, 24);
    let mut m = shade.clone();
    let off = m.positions.len() as u32;
    m.positions.extend(&bulb.positions);
    m.triangles.extend(bulb.triangles.iter().map(|t| t.map(|v| v + off)));
    (m, shade, bulb)
}

#[test]
fn c3bm_keep_inner_parts_with_both_close_switches_keeps_the_bulb_and_is_watertight() {
    let (m, _shade, bulb) = open_lamp();
    assert!(!fymesher_core::watertight::topo_summary(&m).watertight, "fixture must be open");
    let p: CleanParams = serde_json::from_value(json!({
        "keep_inner_parts": true, "close": "outer", "close_resolve_fill_crossings": true, "close_skin_arrangement": true
    }))
    .expect("params parse");
    let (out, rep) = clean(&m, &p, &|_| {});
    let r = serde_json::to_value(&rep).unwrap();
    assert_eq!(r["inner_parts_kept"]["found"], json!(1), "{}", r["inner_parts_kept"]);
    assert!(has_all_vertices(&out, &bulb), "the bulb is kept bit-identical");
    let t = fymesher_core::watertight::topo_summary(&out);
    assert!(t.watertight, "result must be watertight: {t:?}");
}
