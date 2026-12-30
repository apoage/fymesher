//! FYM-A6 / FYM-A6v (audit D7 P3-3): an OBJ `mtllib` line is read as ONE file name when that file exists (names with
//! spaces or `#`), else as several libraries (the Wavefront OBJ spec), loaded in order (first library on that line
//! wins); across separate `mtllib` lines a later `mtllib` line overrides an earlier one (matching Blender 5.3.0,
//! `tobj` 4.0.5, and pre-A6 `main`).

use fymesher_core::attrs::load_attrs;
use std::path::{Path, PathBuf};

fn tmpdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("fym_a6_mtllib_{}_{}", std::process::id(), tag));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

const BODY: &str = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nusemtl red\nf 1 2 3\nusemtl blue\nf 1 3 4\n";

type Mats = Vec<(String, Option<[f32; 4]>)>;

/// `(material name, Kd)` of the loaded OBJ plus its notes.
fn kd(obj: &Path) -> (Mats, Vec<String>) {
    let (_, w) = load_attrs(obj).unwrap();
    (w.materials.iter().map(|m| (m.name.clone().unwrap_or_default(), m.base_color)).collect(), w.notes)
}

#[test]
fn several_libraries_on_one_mtllib_line_are_all_loaded() {
    let d = tmpdir("multi");
    std::fs::write(d.join("a.mtl"), "newmtl red\nKd 1 0 0\n").unwrap();
    std::fs::write(d.join("b.mtl"), "newmtl blue\nKd 0 0 1\n").unwrap();
    std::fs::write(d.join("in.obj"), format!("mtllib a.mtl b.mtl\n{BODY}")).unwrap();
    let (m, notes) = kd(&d.join("in.obj"));
    assert_eq!(m, vec![("red".into(), Some([1., 0., 0., 1.])), ("blue".into(), Some([0., 0., 1., 1.]))], "{notes:?}");
    assert!(!notes.iter().any(|n| n.contains("mtllib")), "{notes:?}");
}

#[test]
fn a_library_name_with_a_space_is_one_file_when_it_exists() {
    let d = tmpdir("space");
    std::fs::write(d.join("my lib.mtl"), "newmtl red\nKd 1 0 0\nnewmtl blue\nKd 0 0 1\n").unwrap();
    std::fs::write(d.join("in.obj"), format!("mtllib my lib.mtl\n{BODY}")).unwrap();
    let (m, notes) = kd(&d.join("in.obj"));
    assert_eq!(m[0].1, Some([1., 0., 0., 1.]), "{notes:?}");
    assert_eq!(m[1].1, Some([0., 0., 1., 1.]), "{notes:?}");
}

#[test]
fn a_library_name_with_a_hash_is_one_file_and_a_trailing_comment_is_not_a_library() {
    let d = tmpdir("hash");
    std::fs::write(d.join("o#t.mtl"), "newmtl red\nKd 1 0 0\nnewmtl blue\nKd 0 0 1\n").unwrap();
    std::fs::write(d.join("in.obj"), format!("mtllib o#t.mtl\n{BODY}")).unwrap();
    let (m, notes) = kd(&d.join("in.obj"));
    assert_eq!(m[0].1, Some([1., 0., 0., 1.]), "{notes:?}");
    // a trailing comment: the line falls back to the tokens before the first '#'-token
    std::fs::write(d.join("lib.mtl"), "newmtl red\nKd 1 0 0\nnewmtl blue\nKd 0 0 1\n").unwrap();
    std::fs::write(d.join("in2.obj"), format!("mtllib lib.mtl # see ../elsewhere.mtl\n{BODY}")).unwrap();
    let (m, notes) = kd(&d.join("in2.obj"));
    assert_eq!(m[1].1, Some([0., 0., 1., 1.]), "{notes:?}");
}

#[test]
fn an_earlier_library_wins_and_a_missing_one_is_noted() {
    let d = tmpdir("order");
    std::fs::write(d.join("a.mtl"), "newmtl red\nKd 1 0 0\n").unwrap();
    std::fs::write(d.join("b.mtl"), "newmtl red\nKd 0 1 0\nnewmtl blue\nKd 0 0 1\n").unwrap();
    std::fs::write(d.join("in.obj"), format!("mtllib a.mtl gone.mtl b.mtl\n{BODY}")).unwrap();
    let (m, notes) = kd(&d.join("in.obj"));
    assert_eq!(m[0].1, Some([1., 0., 0., 1.]), "the earlier definition of 'red' must win: {notes:?}");
    assert_eq!(m[1].1, Some([0., 0., 1., 1.]), "{notes:?}");
    assert!(notes.iter().any(|n| n.contains("gone.mtl")), "the missing library is named: {notes:?}");
}

#[test]
fn an_escaping_library_token_is_still_refused() {
    let d = tmpdir("escape");
    std::fs::write(d.join("a.mtl"), "newmtl red\nKd 1 0 0\n").unwrap();
    std::fs::write(d.join("in.obj"), format!("mtllib a.mtl ../b.mtl\n{BODY}")).unwrap();
    let e = load_attrs(&d.join("in.obj")).expect_err("refused").to_string();
    assert!(e.contains("must be a relative path"), "{e}");
    std::fs::write(d.join("in2.obj"), format!("mtllib /etc/x.mtl\n{BODY}")).unwrap();
    assert!(load_attrs(&d.join("in2.obj")).is_err());
}

#[test]
fn a_later_mtllib_line_overrides_an_earlier_mtllib_line_matching_blender_and_tobj() {
    let d = tmpdir("two_lines");
    std::fs::write(d.join("a.mtl"), "newmtl red\nKd 1 0 0\nnewmtl blue\nKd 0 0 1\n").unwrap();
    std::fs::write(d.join("b.mtl"), "newmtl red\nKd 0 1 0\n").unwrap();
    std::fs::write(d.join("in.obj"), format!("mtllib a.mtl\nmtllib b.mtl\n{BODY}")).unwrap();
    let (m, notes) = kd(&d.join("in.obj"));
    assert_eq!(m[0].1, Some([0., 1., 0., 1.]), "later mtllib line overrides earlier line (Blender 5.3 / tobj 4.0.5): {notes:?}");
    assert_eq!(m[1].1, Some([0., 0., 1., 1.]), "materials only in earlier line stay kept: {notes:?}");
}
