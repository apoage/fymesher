//! FYM-T37 (review R6 F1 / F6): antiparallel duplicate faces are counted as topological defects.

use fymesher_core::quad::{self, poly::PolyMesh};

fn pillow() -> PolyMesh {
    PolyMesh { positions: vec![[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]], faces: vec![vec![0, 1, 2, 3], vec![3, 2, 1, 0]] }
}

/// F1 / F6: two quads on the same 4 vertices in opposite orientation: every edge has two faces, so only the new
/// counter sees them; `defects` counts them; the JSON of a mesh without such faces is unchanged (no new key).
#[test]
fn t37_f1_f6_duplicate_faces_are_defects() {
    let c = pillow().check();
    assert_eq!((c.nonmanifold_edges, c.inconsistent_edges, c.degenerate_faces, c.pinch_vertices), (0, 0, 0, 0), "{c:?}");
    assert_eq!(c.duplicate_faces, 1, "{c:?}");
    assert!(quad::poly::defects(&pillow()) >= 1);
    assert!(!quad::poly::is_valid(&pillow()));
    let j = serde_json::to_value(&c).unwrap();
    assert_eq!(j["duplicate_faces"], serde_json::json!(1));
    let plain = PolyMesh { positions: pillow().positions, faces: vec![vec![0, 1, 2, 3]] }.check();
    assert_eq!(plain.duplicate_faces, 0);
    assert!(serde_json::to_value(&plain).unwrap().get("duplicate_faces").is_none(), "key must be absent while 0");
    let mut p = pillow();
    assert_eq!(p.drop_duplicate_faces(), 2, "both members of an antiparallel pair go");
    assert!(p.faces.is_empty());
    let mut same = PolyMesh { positions: pillow().positions, faces: vec![vec![0, 1, 2, 3], vec![1, 2, 3, 0]] };
    assert_eq!(same.drop_duplicate_faces(), 1, "a same-orientation copy: the first stays");
    let mut crossed = PolyMesh { positions: pillow().positions, faces: vec![vec![0, 1, 2, 3], vec![0, 2, 1, 3]] };
    assert_eq!(crossed.drop_duplicate_faces(), 1, "crossed duplicate on same vertex set must also be dropped");
    assert!(crossed.duplicate_faces().is_empty(), "duplicate_faces must be 0 after drop_duplicate_faces");
}

