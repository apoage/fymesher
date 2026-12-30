//! FYM-Q8 (defect B): the S1c closing must not wrap an open sheet into a thin double-walled skin.
//!
//! An open scan whose hole is wider than the closing radius (a hollow bust open at the bottom: si-helen-keller-bust,
//! 529 boundary edges) lets the outside flood fill through the hole, so the "solid" is only the surface dilated by r
//! cells and its boundary is a closed skin with about twice the input's area (bust: 1.89x). Quads on that skin fold
//! between its two walls (PG9: mean_vis 6.33x Blender's QuadriFlow at 5 %). The guard keeps the input unchanged when
//! the closed surface has more than `skin_max_area_ratio` times the input's area. Fixtures: an icosphere with its top
//! cap removed (open dome; big hole) must not be closed; a fine sphere with a one-triangle hole still is.

use fymesher_core::close::{close_handles, CloseParams};
use fymesher_core::primitives::icosphere;
use fymesher_core::TriMesh;

fn without_faces(m: &TriMesh, drop: impl Fn([f64; 3]) -> bool) -> TriMesh {
    let tris: Vec<[u32; 3]> = m
        .triangles
        .iter()
        .copied()
        .filter(|t| {
            let c = (0..3).fold([0.0; 3], |a, k| {
                let p = m.positions[t[k] as usize];
                [a[0] + p[0] / 3.0, a[1] + p[1] / 3.0, a[2] + p[2] / 3.0]
            });
            !drop(c)
        })
        .collect();
    TriMesh::new(m.positions.clone(), tris)
}

#[test]
fn q8_open_dome_is_not_wrapped_into_a_skin() {
    let dome = without_faces(&icosphere(1.0, 4), |c| c[2] > 0.3);
    let (out, st) = close_handles(&dome, &CloseParams::default());
    assert!(!st.triggered, "the closing wrapped the open dome into a skin: {st:?}");
    assert_eq!(out.triangles, dome.triangles, "the input goes on unchanged");
    let r = st.skin_area_ratio.expect("the rejected skin's area ratio is reported");
    assert!(r > 1.5, "ratio {r}");
}

#[test]
fn q8_sphere_with_a_small_hole_is_still_closed() {
    // one triangle missing on a fine sphere (edge ~0.019 < the closing cell ~0.021): a gap the radius-1 closing fills.
    // (A hole ~10 cells wide, e.g. a cap of radius 0.1, lets the flood in and IS a skin: the guard drops it, ratio 1.97.)
    let s = icosphere(1.0, 6);
    let holed = TriMesh::new(s.positions.clone(), s.triangles[1..].to_vec());
    let (out, st) = close_handles(&holed, &CloseParams::default());
    assert!(st.triggered, "{st:?}");
    assert_eq!(st.boundary_edges_out, 0);
    assert!(st.skin_area_ratio.is_none(), "{st:?}");
    let ratio = out.area() / holed.area();
    assert!(ratio < 1.2, "closed area ratio {ratio}");
}

#[test]
fn q8_skin_guard_off_restores_the_old_closing() {
    let dome = without_faces(&icosphere(1.0, 4), |c| c[2] > 0.3);
    let (out, st) = close_handles(&dome, &CloseParams { skin_max_area_ratio: 0.0, ..Default::default() });
    assert!(st.triggered, "{st:?}");
    assert!(out.area() / dome.area() > 1.5);
}
