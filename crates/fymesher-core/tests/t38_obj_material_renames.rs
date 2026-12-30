//! FYM-T38 / audit D6 P3-4: the OBJ attribute writer's material renames are recorded, one note per renamed material.

use fymesher_core::attrs::{obj_material_renames, save_obj_attrs, MatRef, WedgeAttrs};
use fymesher_core::TriMesh;

fn mat(name: Option<&str>) -> MatRef {
    MatRef { name: name.map(str::to_string), base_color: None }
}

fn tri_mesh(n: usize) -> TriMesh {
    let mut p = Vec::new();
    let mut t = Vec::new();
    for i in 0..n {
        let o = 3 * i as u32;
        p.extend([[i as f64, 0.0, 0.0], [i as f64 + 0.5, 1.0, 0.0], [i as f64 + 1.0, 0.0, 0.0]]);
        t.push([o, o + 1, o + 2]);
    }
    TriMesh::new(p, t)
}

#[test]
fn renames_are_listed_for_spaces_unnamed_and_clashes_and_match_the_written_file() {
    let m = tri_mesh(4);
    let w = WedgeAttrs {
        material: vec![0, 1, 2, 3],
        materials: vec![mat(Some("Plane Material")), mat(None), mat(Some("ok")), mat(Some("ok"))],
        ..Default::default()
    };
    let notes = obj_material_renames(&w);
    assert_eq!(
        notes,
        vec![
            "obj: material 0 renamed 'Plane Material' -> 'Plane_Material'".to_string(),
            "obj: material 1 renamed '<unnamed>' -> 'material_1'".to_string(),
            "obj: material 3 renamed 'ok' -> 'ok_3'".to_string(),
        ]
    );
    // the notes describe exactly what the writer emits
    let d = std::env::temp_dir().join(format!("t38_mat_{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let p = d.join("a.obj");
    save_obj_attrs(&p, &m, Some(&w)).unwrap();
    let mtl = std::fs::read_to_string(d.join("a.mtl")).unwrap();
    for n in ["Plane_Material", "material_1", "ok", "ok_3"] {
        assert!(mtl.contains(&format!("newmtl {n}\n")), "{n}: {mtl}");
    }
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn nothing_is_listed_when_no_name_changes_or_there_are_no_materials() {
    let w = WedgeAttrs { material: vec![0, 1], materials: vec![mat(Some("a")), mat(Some("b"))], ..Default::default() };
    assert!(obj_material_renames(&w).is_empty());
    assert!(obj_material_renames(&WedgeAttrs::default()).is_empty());
}
