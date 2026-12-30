//! FYM-GM1 step 2: `weld.components` / `zip::zip_components` on synthetic ground-truth cases: a sphere split into 3
//! colour patches as separate meshes (coincident borders, a 0.5 % step gap), a T-junction border (different border
//! sampling on the two sides), and the negative test: an open sheet (cloth) is left as it is.

use fymesher_core::attrs::WedgeAttrs;
use fymesher_core::primitives::{grid, icosphere};
use fymesher_core::registry::Registry;
use fymesher_core::zip::{carry_attrs, topo, zip_components, ZipParams};
use fymesher_core::TriMesh;
use serde_json::json;

/// Split `m` into separate meshes by face label (every patch gets its own vertex copies), concatenated.
fn split_patches(m: &TriMesh, label: impl Fn(usize) -> usize, n: usize, place: impl Fn(usize, [f64; 3]) -> [f64; 3]) -> (TriMesh, Vec<usize>) {
    let mut pos = Vec::new();
    let mut tris = Vec::new();
    let mut lab = Vec::new();
    for k in 0..n {
        let mut map = std::collections::HashMap::new();
        for (f, t) in m.triangles.iter().enumerate() {
            if label(f) != k {
                continue;
            }
            let mut nt = [0u32; 3];
            for c in 0..3 {
                nt[c] = *map.entry(t[c]).or_insert_with(|| {
                    pos.push(place(k, m.positions[t[c] as usize]));
                    (pos.len() - 1) as u32
                });
            }
            tris.push(nt);
            lab.push(k);
        }
    }
    (TriMesh::new(pos, tris), lab)
}

fn sector(m: &TriMesh) -> impl Fn(usize) -> usize + '_ {
    move |f| {
        let (a, b, c) = m.tri(f);
        let x = a[0] + b[0] + c[0];
        let y = a[1] + b[1] + c[1];
        let ang = y.atan2(x) + std::f64::consts::PI; // 0..2pi
        ((ang / (2.0 * std::f64::consts::PI / 3.0)) as usize).min(2)
    }
}

#[test]
fn gm1_coincident_colour_patches_zip_to_one_closed_skin() {
    let s = icosphere(1.0, 3);
    let (m, lab) = split_patches(&s, sector(&s), 3, |_, p| p);
    let t0 = topo(&m.triangles, m.n_verts());
    assert_eq!(t0.components, 3);
    assert!(t0.boundary_edges > 0);
    let (out, faces, rep) = zip_components(&m, &ZipParams::default()).unwrap();
    assert_eq!(rep.after.components, 1, "{rep:?}");
    assert_eq!(rep.after.boundary_edges, 0, "{rep:?}");
    assert_eq!(rep.after.nonmanifold_edges, 0, "{rep:?}");
    assert_eq!(out.n_faces(), s.n_faces());
    assert_eq!(rep.max_snap, 0.0);
    // the colour border is an interior attribute seam: every output corner keeps its own patch colour
    let cols = [[1.0f32, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]];
    let w = WedgeAttrs { color0: lab.iter().flat_map(|&k| [cols[k]; 3]).collect(), ..Default::default() };
    let w2 = carry_attrs(&w, &faces);
    w2.validate(out.n_faces()).unwrap();
    for (f, z) in faces.iter().enumerate() {
        for c in 0..3 {
            assert_eq!(w2.color0[3 * f + c], cols[lab[z.src as usize]]);
        }
    }
}

#[test]
fn gm1_step_gap_half_percent_is_bridged_and_only_borders_move() {
    let s = icosphere(1.0, 3);
    let diag = s.bbox_diag();
    let (m, _) = split_patches(&s, sector(&s), 3, |k, p| {
        let f = 1.0 + 0.0025 * k as f64; // patch 2 vs 0: 0.5 % of the radius-2 diag
        [p[0] * f, p[1] * f, p[2] * f]
    });
    let (out, _, rep) = zip_components(&m, &ZipParams::default()).unwrap();
    assert_eq!(rep.after.components, 1, "{rep:?}");
    assert_eq!(rep.after.boundary_edges, 0, "{rep:?}");
    assert_eq!(rep.after.nonmanifold_edges, 0, "{rep:?}");
    assert!(rep.gaps_bridged > 0);
    assert!(rep.max_snap_rel <= 0.005, "{rep:?}");
    assert!(rep.max_snap > 0.0 && rep.max_snap < 0.01 * diag);
    // interior vertices did not move: every output vertex is an input vertex or a border mean
    let n_exact = out.positions.iter().filter(|p| m.positions.iter().any(|q| q == *p)).count();
    assert!(n_exact * 10 >= out.n_verts() * 8, "{n_exact} of {}", out.n_verts());
}

#[test]
fn gm1_t_junction_border_is_split_not_left_open() {
    // left: 4x4 grid on [0,1]^2, right: 3x3 grid on [1,2]x[0,1]: the shared border has 5 vs 4 vertices
    let a = grid(4);
    let b = grid(3);
    let mut pos = a.positions.clone();
    let off = pos.len() as u32;
    pos.extend(b.positions.iter().map(|p| [p[0] + 1.0, p[1], p[2]]));
    let mut tris = a.triangles.clone();
    tris.extend(b.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
    let m = TriMesh::new(pos, tris);
    let t0 = topo(&m.triangles, m.n_verts());
    assert_eq!(t0.components, 2);
    let (_, faces, rep) = zip_components(&m, &ZipParams::default()).unwrap();
    assert_eq!(rep.after.components, 1, "{rep:?}");
    assert_eq!(rep.after.boundary_loops, 1, "{rep:?}");
    assert_eq!(rep.after.boundary_edges, 4 * 3 + 3 * 3, "{rep:?}");
    assert_eq!(rep.after.nonmanifold_edges, 0);
    assert!(rep.t_splits >= 3, "{rep:?}");
    // split faces carry barycentric weights that sum to 1
    for z in &faces {
        for b in &z.bary {
            assert!((b.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        }
    }
}

#[test]
fn gm1_negative_open_sheet_cloth_is_left_unchanged() {
    let m = grid(8);
    let (out, faces, rep) = zip_components(&m, &ZipParams::default()).unwrap();
    assert_eq!(out.triangles, m.triangles);
    assert_eq!(out.positions, m.positions);
    assert_eq!(rep.before, rep.after);
    assert_eq!(rep.max_snap, 0.0);
    assert!(faces.iter().enumerate().all(|(f, z)| z.src as usize == f));
}

#[test]
fn gm1_module_is_registered_and_validates_params() {
    let r = Registry::builtin();
    let md = r.get("weld.components").expect("weld.components registered");
    assert!(md.parse_params(&json!({})).is_ok());
    assert!(md.parse_params(&json!({"edge_ratio": 3.0})).is_err());
    assert!(md.parse_params(&json!({"rounds": 0})).is_err());
    assert!(md.parse_params(&json!({"nope": 1})).is_err());
}
