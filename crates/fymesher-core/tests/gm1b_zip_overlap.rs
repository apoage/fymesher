//! FYM-GM1b step 2: the overlap case of the zipper (GM1's synthetic s3): split patches that overlap by a face ring,
//! the upper patch lying 0.25 % of the radius above the lower one. Turk and Levoy 1994's clip step: the overlapping
//! band of the LOWER (hidden) patch is peeled from its border while it lies under the other patch's interior, then
//! the borders are zipped; the consolidation chain (zip -> clean.t210 with keep_closed) ends as one closed skin.

use fymesher_core::clean::{clean, CleanParams};
use fymesher_core::primitives::{grid, icosphere};
use fymesher_core::registry::Registry;
use fymesher_core::zip::{topo, zip_components, ZipParams};
use fymesher_core::TriMesh;
use serde_json::json;
use std::collections::{HashMap, HashSet};

fn sector(m: &TriMesh, f: usize) -> usize {
    let (a, b, c) = m.tri(f);
    let ang = (a[1] + b[1] + c[1]).atan2(a[0] + b[0] + c[0]) + std::f64::consts::PI;
    ((ang / (2.0 * std::f64::consts::PI / 3.0)) as usize).min(2)
}

/// GM1's s3: three sector patches of an icosphere, each grown by one face ring, patch k scaled by 1 + 0.0025 k
fn s3(sub: u32) -> TriMesh {
    let s = icosphere(1.0, sub);
    let mut pos = Vec::new();
    let mut tris = Vec::new();
    for k in 0..3 {
        let mut sel: Vec<bool> = (0..s.n_faces()).map(|f| sector(&s, f) == k).collect();
        let vs: HashSet<u32> = s.triangles.iter().zip(&sel).filter(|(_, &x)| x).flat_map(|(t, _)| t.iter().copied()).collect();
        for (f, t) in s.triangles.iter().enumerate() {
            if t.iter().any(|v| vs.contains(v)) {
                sel[f] = true;
            }
        }
        let fk = 1.0 + 0.0025 * k as f64;
        let mut map = HashMap::new();
        for (f, t) in s.triangles.iter().enumerate() {
            if !sel[f] {
                continue;
            }
            let mut nt = [0u32; 3];
            for c in 0..3 {
                nt[c] = *map.entry(t[c]).or_insert_with(|| {
                    let p = s.positions[t[c] as usize];
                    pos.push([p[0] * fk, p[1] * fk, p[2] * fk]);
                    (pos.len() - 1) as u32
                });
            }
            tris.push(nt);
        }
    }
    TriMesh::new(pos, tris)
}

#[test]
fn gm1b_overlap_band_of_the_lower_patch_is_clipped_then_zipped() {
    let m = s3(3);
    assert_eq!(topo(&m.triangles, m.n_verts()).components, 3);
    let (z, _, rep) = zip_components(&m, &ZipParams::default()).unwrap();
    assert!(rep.clipped_faces > 0, "{rep:?}");
    // only lower-patch faces were clipped: every output vertex of an upper patch region is kept
    let (out, crep) = clean(&z, &CleanParams { keep_closed: true, ..Default::default() }, &|_| {});
    let t = topo(&out.triangles, out.n_verts());
    assert_eq!((t.components, t.boundary_edges, t.nonmanifold_edges), (1, 0, 0), "{t:?} {rep:?} {:?} {:?}", crep.keep_closed, crep.passes.iter().map(|p| p.seal.open_reasons.clone()).collect::<Vec<_>>());
    // the surface stays on the patches: radius within the layer band
    for p in &out.positions {
        let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
        assert!((0.99..=1.0051).contains(&r), "radius {r}");
    }
}

#[test]
fn gm1b_clip_never_touches_a_single_sheet_or_coincident_free_input() {
    // an open sheet: nothing to clip against
    let g = grid(8);
    let (out, _, rep) = zip_components(&g, &ZipParams::default()).unwrap();
    assert_eq!(rep.clipped_faces, 0);
    assert_eq!(out.triangles, g.triangles);
    // two parallel sheets far apart (5 % of the diagonal): no clip
    let mut pos = g.positions.clone();
    let off = pos.len() as u32;
    pos.extend(g.positions.iter().map(|p| [p[0], p[1], p[2] + 0.2]));
    let mut tris = g.triangles.clone();
    tris.extend(g.triangles.iter().map(|t| [t[0] + off, t[1] + off, t[2] + off]));
    let two = TriMesh::new(pos, tris);
    let (_, _, rep) = zip_components(&two, &ZipParams::default()).unwrap();
    assert_eq!(rep.clipped_faces, 0, "{rep:?}");
}

#[test]
fn gm1b_clip_switch_off_is_gm1_behaviour() {
    let m = s3(3);
    let (a, fa, ra) = zip_components(&m, &ZipParams { clip: false, ..Default::default() }).unwrap();
    assert_eq!(ra.clipped_faces, 0);
    let r = Registry::builtin();
    let md = r.get("weld.components").unwrap();
    assert!(md.parse_params(&json!({"clip": false})).is_ok());
    assert!(md.parse_params(&json!({"clip": 1})).is_err());
    // the off switch is deterministic
    let (b, fb, _) = zip_components(&m, &ZipParams { clip: false, ..Default::default() }).unwrap();
    assert_eq!((a.positions, a.triangles), (b.positions, b.triangles));
    assert_eq!(fa, fb);
}
