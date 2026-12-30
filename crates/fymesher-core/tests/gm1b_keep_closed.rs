//! FYM-GM1b step 3: clean.t210's visibility drop must not turn a closed input into an open one (opt-in
//! `keep_closed`): a dropped region of input faces whose whole border lies on open loops of the output is put back
//! (the wall stays where its removal would open the mesh). Regions that also border kept or filled faces stay out.

use fymesher_core::clean::{clean, restore_closing_regions, CleanParams};
use fymesher_core::primitives::icosphere;
use fymesher_core::registry::Registry;
use fymesher_core::zip::topo;
use fymesher_core::TriMesh;
use serde_json::json;

fn band(s: &TriMesh, lo: f64, hi: f64) -> (Vec<[u32; 3]>, Vec<[u32; 3]>) {
    let (mut keep, mut drop) = (Vec::new(), Vec::new());
    for t in &s.triangles {
        let z = (s.positions[t[0] as usize][2] + s.positions[t[1] as usize][2] + s.positions[t[2] as usize][2]) / 3.0;
        if z > lo && z < hi {
            drop.push(*t);
        } else {
            keep.push(*t);
        }
    }
    (keep, drop)
}

#[test]
fn gm1b_dropped_band_bounded_by_open_loops_is_restored() {
    let s = icosphere(1.0, 3);
    let (cur, dropped) = band(&s, -0.3, 0.3);
    assert!(!dropped.is_empty());
    let t = topo(&cur, s.n_verts());
    assert_eq!(t.components, 2);
    assert!(t.boundary_edges > 0);
    let (out, st) = restore_closing_regions(&s.triangles, &cur);
    assert_eq!(st.restored_regions, 1, "{st:?}");
    assert_eq!(st.restored_faces, dropped.len(), "{st:?}");
    assert_eq!(st.boundary_edges_before, t.boundary_edges, "{st:?}");
    assert_eq!(st.boundary_edges_after, 0, "{st:?}");
    let t2 = topo(&out, s.n_verts());
    assert_eq!((t2.components, t2.boundary_edges, t2.nonmanifold_edges), (1, 0, 0), "{t2:?}");
    // kept faces first, unchanged, in their order
    assert_eq!(&out[..cur.len()], &cur[..]);
}

#[test]
fn gm1b_restored_region_follows_the_kept_orientation() {
    // the kept part was flipped (inward): the restored band is flipped with it, the result stays consistent
    let s = icosphere(1.0, 3);
    let (cur, _) = band(&s, -0.3, 0.3);
    let cur: Vec<[u32; 3]> = cur.iter().map(|t| [t[0], t[2], t[1]]).collect();
    let (out, st) = restore_closing_regions(&s.triangles, &cur);
    assert_eq!(st.restored_regions, 1, "{st:?}");
    assert_eq!(st.flipped_regions, 1, "{st:?}");
    let t2 = topo(&out, s.n_verts());
    assert_eq!((t2.boundary_edges, t2.nonmanifold_edges), (0, 0), "{t2:?}");
    let mut dir = std::collections::HashSet::new();
    for t in &out {
        for i in 0..3 {
            assert!(dir.insert((t[i], t[(i + 1) % 3])), "inconsistent orientation at edge {:?}", (t[i], t[(i + 1) % 3]));
        }
    }
}

#[test]
fn gm1b_region_that_also_borders_a_fill_is_not_restored() {
    // one of the two loops was sealed by a fill (a fan to a new vertex): putting the band back would make the
    // fill's loop edges non-manifold, so the band stays out and the other loop stays open
    let s = icosphere(1.0, 3);
    let (mut cur, _) = band(&s, -0.3, 0.3);
    let t = topo(&cur, s.n_verts());
    assert_eq!(t.components, 2);
    // seal the upper loop with a fan to a new vertex id (beyond the input vertices)
    let mut ec = std::collections::HashMap::new();
    for t in &cur {
        for i in 0..3 {
            *ec.entry((t[i].min(t[(i + 1) % 3]), t[i].max(t[(i + 1) % 3]))).or_insert(0) += 1;
        }
    }
    let c = s.n_verts() as u32;
    let mut fill = Vec::new();
    for t in &cur {
        for i in 0..3 {
            let (a, b) = (t[i], t[(i + 1) % 3]);
            if ec[&(a.min(b), a.max(b))] == 1 && s.positions[a as usize][2] > 0.0 {
                fill.push([b, a, c]);
            }
        }
    }
    assert!(!fill.is_empty());
    cur.extend(fill);
    let (out, st) = restore_closing_regions(&s.triangles, &cur);
    assert_eq!(st.restored_regions, 0, "{st:?}");
    assert_eq!(st.refused_regions, 1, "{st:?}");
    assert_eq!(out, cur);
}

#[test]
fn gm1b_nothing_open_nothing_changes() {
    let s = icosphere(1.0, 2);
    let (out, st) = restore_closing_regions(&s.triangles, &s.triangles);
    assert_eq!(out, s.triangles);
    assert_eq!((st.restored_regions, st.boundary_edges_before), (0, 0));
}

#[test]
fn gm1b_keep_closed_is_opt_in_and_reported_only_when_on() {
    // default: the report has no keep_closed section and the params dump has no keep_closed key (default bytes)
    let s = icosphere(1.0, 2);
    let (_, rep) = clean(&s, &CleanParams::default(), &|_| {});
    let v = serde_json::to_value(&rep).unwrap();
    assert!(v.get("keep_closed").is_none(), "{v}");
    assert!(v["params"].get("keep_closed").is_none());
    let p = CleanParams { keep_closed: true, ..Default::default() };
    let (out, rep) = clean(&s, &p, &|_| {});
    let v = serde_json::to_value(&rep).unwrap();
    assert_eq!(v["keep_closed"]["input_watertight"], json!(true), "{v}");
    assert_eq!(v["keep_closed"]["restored_regions"], json!(0));
    assert_eq!(out.n_faces(), s.n_faces());
    // the module accepts the key
    let reg = Registry::builtin();
    let m = reg.get("clean.t210").unwrap();
    m.parse_params(&json!({"keep_closed": true})).unwrap();
    assert!(m.parse_params(&json!({"keep_closed": 3})).is_err());
}
