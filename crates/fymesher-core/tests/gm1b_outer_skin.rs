//! FYM-GM1b step 1: `skin.outer` / `skin::outer_skin`: ONE closed skin for closed interpenetrating components (the
//! metaball look of generated meshes): exact-predicate triangle-triangle cuts, cut faces re-triangulated, buried parts
//! removed by the generalized winding number; attributes carried from each cut triangle's source face.
//! Negative tests: an open sheet (cloth), a closed thin bowl, two disjoint spheres are left as they are.

use fymesher_core::attrs::WedgeAttrs;
use fymesher_core::primitives::{grid, icosphere};
use fymesher_core::registry::Registry;
use fymesher_core::skin::{outer_skin, SkinParams};
use fymesher_core::zip::{carry_attrs, topo};
use fymesher_core::TriMesh;
use serde_json::json;
use std::f64::consts::PI;

fn concat(parts: &[(TriMesh, [f64; 3])]) -> (TriMesh, Vec<usize>) {
    let mut pos = Vec::new();
    let mut tris = Vec::new();
    let mut lab = Vec::new();
    for (k, (m, off)) in parts.iter().enumerate() {
        let o = pos.len() as u32;
        pos.extend(m.positions.iter().map(|p| [p[0] + off[0], p[1] + off[1], p[2] + off[2]]));
        tris.extend(m.triangles.iter().map(|t| [t[0] + o, t[1] + o, t[2] + o]));
        lab.extend(std::iter::repeat_n(k, m.n_faces()));
    }
    (TriMesh::new(pos, tris), lab)
}

fn volume(m: &TriMesh) -> f64 {
    m.triangles
        .iter()
        .map(|t| {
            let (a, b, c) = (m.positions[t[0] as usize], m.positions[t[1] as usize], m.positions[t[2] as usize]);
            (a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])) / 6.0
        })
        .sum()
}

/// two spheres of radius r at distance d: analytic union volume
fn union_volume(r: f64, d: f64) -> f64 {
    let s = 4.0 / 3.0 * PI * r * r * r;
    let lens = PI * (4.0 * r + d) * (2.0 * r - d).powi(2) / 12.0;
    2.0 * s - lens
}

/// polyhedral volume deficit of the icosphere (so the analytic check measures the union, not the tessellation)
fn assert_closed_one(m: &TriMesh) {
    let t = topo(&m.triangles, m.n_verts());
    assert_eq!(t.components, 1, "{t:?}");
    assert_eq!(t.boundary_edges, 0, "{t:?}");
    assert_eq!(t.nonmanifold_edges, 0, "{t:?}");
}

#[test]
fn gm1b_two_overlapping_spheres_one_closed_skin_volume_of_the_union() {
    let s = icosphere(1.0, 5);
    // a generic offset (an exact x = 1 shift makes vertices at x = -0.5 land on vertices at x = 0.5: one component)
    let off: [f64; 3] = [0.97, 0.0131, 0.0077];
    let d = (off[0] * off[0] + off[1] * off[1] + off[2] * off[2]).sqrt();
    let (m, lab) = concat(&[(s.clone(), [0.0, 0.0, 0.0]), (s.clone(), off)]);
    assert_eq!(topo(&m.triangles, m.n_verts()).components, 2);
    let (out, faces, rep) = outer_skin(&m, &SkinParams::default()).unwrap();
    assert_eq!(rep.merged, 1, "{rep:?}");
    assert_closed_one(&out);
    assert_eq!(rep.components_in, 2, "{rep:?}");
    assert_eq!(rep.components_out, 1, "{rep:?}");
    assert_eq!(rep.merged, 1, "{rep:?}");
    assert!(rep.faces_cut > 0 && rep.faces_dropped > 0, "{rep:?}");
    assert!(rep.watertight_out, "{rep:?}");
    let v = volume(&out);
    let want = union_volume(1.0, d);
    assert!((v - want).abs() / want < 0.005, "volume {v} vs analytic union {want}");
    // original triangles outside the other sphere are kept bit for bit
    let kept_orig = faces.iter().filter(|z| z.bary == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]).count();
    assert!(kept_orig as f64 > 0.6 * m.n_faces() as f64, "{kept_orig}");
    // attributes: every corner keeps the colour of its source sphere (cut triangles included)
    let cols = [[1.0f32, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]];
    let w = WedgeAttrs { color0: lab.iter().flat_map(|&k| [cols[k]; 3]).collect(), ..Default::default() };
    let w2 = carry_attrs(&w, &faces);
    w2.validate(out.n_faces()).unwrap();
    for (f, z) in faces.iter().enumerate() {
        for c in 0..3 {
            let got = w2.color0[3 * f + c];
            let want = cols[lab[z.src as usize]];
            assert!((0..4).all(|i| (got[i] - want[i]).abs() < 1e-6), "{got:?} {want:?}");
        }
    }
    // cut triangles lie on their source face (barycentric weights sum to 1, none negative beyond rounding)
    for z in &faces {
        for b in &z.bary {
            assert!((b.iter().sum::<f64>() - 1.0).abs() < 1e-9 && b.iter().all(|&x| x > -1e-9), "{b:?}");
        }
    }
}

#[test]
fn gm1b_metaball_s5_two_blobs_of_different_size_merge() {
    // the GM1 s5 fixture: radius 1 at the origin, radius 0.8 at x = 1.2 (symmetric meshes: coplanar edge pairs in the
    // z = 0 plane are the degenerate case the module must survive)
    let (m, _) = concat(&[(icosphere(1.0, 4), [0.0, 0.0, 0.0]), (icosphere(0.8, 4), [1.2, 0.0, 0.0])]);
    let (out, _, rep) = outer_skin(&m, &SkinParams::default()).unwrap();
    assert_closed_one(&out);
    assert_eq!(rep.merged, 1, "{rep:?}");
    assert_eq!(rep.failed_pairs, 0, "{rep:?}");
    // union volume: two spheres r1 = 1, r2 = 0.8 at d = 1.2 (lens formula), against the polyhedral spheres
    let (r1, r2, d) = (1.0f64, 0.8f64, 1.2f64);
    let lens = PI * (r1 + r2 - d).powi(2) * (d * d + 2.0 * d * r2 - 3.0 * r2 * r2 + 2.0 * d * r1 + 6.0 * r1 * r2 - 3.0 * r1 * r1)
        / (12.0 * d);
    let want = 4.0 / 3.0 * PI * (r1.powi(3) + r2.powi(3)) - lens;
    let v = volume(&out);
    assert!((v - want).abs() / want < 0.01, "volume {v} vs {want}");
}

#[test]
fn gm1b_buried_component_is_removed_nested_kept_out() {
    let big = icosphere(1.0, 3);
    let small = icosphere(0.3, 2);
    let (m, _) = concat(&[(big.clone(), [0.0; 3]), (small, [0.1, 0.05, -0.02])]);
    let (out, faces, rep) = outer_skin(&m, &SkinParams::default()).unwrap();
    assert_closed_one(&out);
    assert_eq!(rep.buried_dropped, 1, "{rep:?}");
    assert_eq!(out.n_faces(), big.n_faces());
    assert!(faces.iter().all(|z| (z.src as usize) < big.n_faces()));
}

#[test]
fn gm1b_negative_open_cloth_unchanged() {
    let m = grid(8);
    let (out, faces, rep) = outer_skin(&m, &SkinParams::default()).unwrap();
    assert_eq!(out.triangles, m.triangles);
    assert_eq!(out.positions, m.positions);
    assert!(faces.iter().enumerate().all(|(f, z)| z.src as usize == f));
    assert_eq!(rep.closed_components, 0, "{rep:?}");
    assert_eq!(rep.open_components, 1, "{rep:?}");
}

/// A closed thin bowl (revolved U profile, wall 5 % of the radius): one closed component; must not be filled in.
fn thin_bowl(n: usize, k: usize) -> TriMesh {
    // profile: outer pole (0, -1), outer arc to the rim, inner arc back to the inner pole (0, -0.95)
    let mut prof: Vec<(f64, f64)> = Vec::new();
    for i in 1..=k {
        let t = (i as f64 / k as f64) * PI / 2.0;
        prof.push((t.sin(), -t.cos()));
    }
    for i in (1..=k).rev() {
        let t = (i as f64 / k as f64) * PI / 2.0;
        prof.push((0.95 * t.sin(), -0.95 * t.cos()));
    }
    let mut pos = vec![[0.0, 0.0, -1.0], [0.0, 0.0, -0.95]];
    for &(r, z) in &prof {
        for j in 0..n {
            let a = 2.0 * PI * j as f64 / n as f64;
            pos.push([r * a.cos(), r * a.sin(), z]);
        }
    }
    let id = |i: usize, j: usize| (2 + i * n + j % n) as u32;
    let mut tris = Vec::new();
    for j in 0..n {
        tris.push([0, id(0, j + 1), id(0, j)]);
        let last = prof.len() - 1;
        tris.push([1, id(last, j), id(last, j + 1)]);
    }
    for i in 0..prof.len() - 1 {
        for j in 0..n {
            tris.push([id(i, j), id(i, j + 1), id(i + 1, j + 1)]);
            tris.push([id(i, j), id(i + 1, j + 1), id(i + 1, j)]);
        }
    }
    TriMesh::new(pos, tris)
}

#[test]
fn gm1b_negative_closed_thin_bowl_not_filled_in() {
    let m = thin_bowl(48, 12);
    assert_closed_one(&m);
    assert!(volume(&m) > 0.0);
    let (out, _, rep) = outer_skin(&m, &SkinParams::default()).unwrap();
    assert_eq!(out.triangles, m.triangles);
    assert_eq!(out.positions, m.positions);
    assert_eq!(rep.closed_components, 1, "{rep:?}");
    assert_eq!(rep.merged + rep.buried_dropped, 0, "{rep:?}");
}

#[test]
fn gm1b_negative_disjoint_spheres_stay_two() {
    let s = icosphere(1.0, 2);
    let (m, _) = concat(&[(s.clone(), [0.0; 3]), (s, [3.0, 0.0, 0.0])]);
    let (out, _, rep) = outer_skin(&m, &SkinParams::default()).unwrap();
    assert_eq!(out.triangles, m.triangles);
    assert_eq!(rep.components_out, 2, "{rep:?}");
}

#[test]
fn gm1b_three_overlapping_spheres_chain_to_one() {
    let s = icosphere(1.0, 3);
    let (m, _) = concat(&[(s.clone(), [0.0; 3]), (s.clone(), [1.1, 0.13, 0.0]), (s, [0.5, 0.9, 0.21])]);
    let (out, _, rep) = outer_skin(&m, &SkinParams::default()).unwrap();
    assert_closed_one(&out);
    assert_eq!(rep.merged, 2, "{rep:?}");
}

#[test]
fn gm1b_module_is_registered_and_validates_params() {
    let r = Registry::builtin();
    let md = r.get("skin.outer").expect("skin.outer registered");
    assert!(md.parse_params(&json!({})).is_ok());
    assert!(md.parse_params(&json!({"max_components": 0})).is_err());
    assert!(md.parse_params(&json!({"nope": 1})).is_err());
}
