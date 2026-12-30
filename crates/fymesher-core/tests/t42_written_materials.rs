//! FYM-T42: `written_material_count` is the number of materials the writer for an extension puts in the file; the GLB
//! writer drops the ones no face uses (a decimation can delete all faces of a material), the OBJ writer lists all.
use fymesher_core::attrs::{written_material_count, MatRef, WedgeAttrs};

fn attrs(n_materials: usize, per_face: &[u32]) -> WedgeAttrs {
    WedgeAttrs {
        materials: (0..n_materials).map(|_| MatRef { name: None, base_color: None }).collect(),
        material: per_face.to_vec(),
        ..Default::default()
    }
}

#[test]
fn t42_glb_counts_used_materials_obj_counts_all() {
    // 4 materials, faces use 0, 2, 2, 3 -> material 1 is dead
    let w = attrs(4, &[0, 2, 2, 3]);
    assert_eq!(written_material_count(&w, "glb"), 3);
    assert_eq!(written_material_count(&w, "obj"), 4);
}

#[test]
fn t42_no_per_face_materials_is_zero() {
    assert_eq!(written_material_count(&attrs(3, &[]), "glb"), 0);
    assert_eq!(written_material_count(&attrs(0, &[0, 0]), "glb"), 0);
    assert_eq!(written_material_count(&attrs(0, &[]), "obj"), 0);
}
