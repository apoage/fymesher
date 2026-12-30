//! FYM-A2 step 2: `fymesher run builtin:clean IN -o DIR --attributes` carries UVs / normals / materials through the
//! clean; steps that cannot carry them still say "not yet supported: step 3".

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn test_dir(tag: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("attributes_cli2_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run_cli(args: &[&str]) -> Output {
    let mut c = Command::new("timeout");
    c.args(["300", env!("CARGO_BIN_EXE_fymesher")]).args(args);
    c.output().unwrap()
}

/// An icosphere as an unwelded OBJ soup: per-corner vt (lat/long), vn = position, usemtl per hemisphere run.
fn sphere_obj() -> (String, usize) {
    let s = fymesher_core::primitives::icosphere(1.0, 2);
    let mut o = String::from("mtllib m.mtl\n");
    let (mut vt, mut vn, mut f) = (String::new(), String::new(), String::new());
    let mut order: Vec<usize> = (0..s.n_faces()).collect();
    let zc = |i: usize| s.triangles[i].iter().map(|&v| s.positions[v as usize][2]).sum::<f64>();
    order.sort_by(|&a, &b| (zc(a) < 0.0).cmp(&(zc(b) < 0.0)).then(a.cmp(&b)));
    let mut cur = None;
    for (k, &i) in order.iter().enumerate() {
        let mat = zc(i) < 0.0;
        if cur != Some(mat) {
            f.push_str(if mat { "usemtl south\n" } else { "usemtl north\n" });
            cur = Some(mat);
        }
        f.push('f');
        for c in 0..3 {
            let p = s.positions[s.triangles[i][c] as usize];
            o.push_str(&format!("v {} {} {}\n", p[0], p[1], p[2]));
            vt.push_str(&format!("vt {} {}\n", (p[0] + 1.0) / 2.0 + 0.001 * k as f64, (p[2] + 1.0) / 2.0));
            vn.push_str(&format!("vn {} {} {}\n", p[0], p[1], p[2]));
            let n = 3 * k + c + 1;
            f.push_str(&format!(" {n}/{n}/{n}"));
        }
        f.push('\n');
    }
    (format!("{o}{vt}{vn}{f}"), s.n_faces())
}

#[test]
fn builtin_clean_with_attributes_keeps_wedges_and_materials() {
    let d = test_dir("clean");
    let (obj, n) = sphere_obj();
    std::fs::write(d.join("in.obj"), obj).unwrap();
    let out = d.join("o");
    let r = run_cli(&["run", "builtin:clean", d.join("in.obj").to_str().unwrap(), "-o", out.to_str().unwrap(), "--attributes"]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let j: serde_json::Value = serde_json::from_slice(&r.stdout).unwrap();
    assert_eq!(j["faces_in"], n);
    assert_eq!(j["faces"], n, "a closed sphere loses and gains nothing");
    assert_eq!((j["uv0"].clone(), j["normal"].clone(), j["materials"].clone()), (true.into(), true.into(), 2.into()));
    let (m, w) = fymesher_core::attrs::load_gltf_attrs(&out.join("out.glb")).unwrap();
    assert_eq!(m.n_faces(), n);
    assert_eq!((w.uv0.len(), w.normal.len(), w.material.len()), (3 * n, 3 * n, n));
    let names: Vec<_> = w.materials.iter().map(|m| m.name.clone().unwrap()).collect();
    assert!(names.contains(&"north".to_string()) && names.contains(&"south".to_string()), "{names:?}");
    // Verify material names actually follow hemispheres (kills shift-by-one mutant on the material table)
    for f in 0..m.n_faces() {
        let zc: f64 = m.triangles[f].iter().map(|&v| m.positions[v as usize][2]).sum::<f64>();
        let want = if zc < 0.0 { "south" } else { "north" };
        assert_eq!(w.materials[w.material[f] as usize].name.as_deref(), Some(want), "face {f} wrong material");
    }
}

#[test]
fn builtin_clean_with_attributes_reports_zero_area_uv_fill_note() {
    let d = test_dir("zero_uv_fill");
    // Open cube missing top face; all top-rim vertices share UV v=1.0 -> 2 fill triangles with 0 UV area.
    let obj = "\
v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n\
v 0 0 1\nv 1 0 1\nv 1 1 1\nv 0 1 1\n\
vt 0 0\nvt 0.25 0\nvt 0.5 0\nvt 0.75 0\n\
vt 0 1\nvt 0.25 1\nvt 0.5 1\nvt 0.75 1\n\
f 1/1 3/3 2/2\nf 1/1 4/4 3/3\n\
f 1/1 2/2 6/6\nf 1/1 6/6 5/5\n\
f 2/2 3/3 7/7\nf 2/2 7/7 6/6\n\
f 3/3 4/4 8/8\nf 3/3 8/8 7/7\n\
f 4/4 1/1 5/5\nf 4/4 5/5 8/8\n";
    std::fs::write(d.join("open_cube.obj"), obj).unwrap();
    let out = d.join("o");
    let r = run_cli(&["run", "builtin:clean", d.join("open_cube.obj").to_str().unwrap(), "-o", out.to_str().unwrap(), "--attributes"]);
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    let j: serde_json::Value = serde_json::from_slice(&r.stdout).unwrap();
    assert_eq!(j["faces_in"], 10);
    assert_eq!(j["faces"], 12);
    let notes = j["notes"].as_array().unwrap();
    assert!(
        notes.iter().any(|n| n.as_str().is_some_and(|s| s.contains("2 of 2 hole-fill face(s) have zero-area UV triangles"))),
        "expected zero-area UV fill note in CLI output JSON, got {j}"
    );
}

#[test]
fn geometry_steps_that_cannot_carry_attributes_name_step_3() {
    let d = test_dir("step3");
    let (obj, _) = sphere_obj();
    std::fs::write(d.join("in.obj"), obj).unwrap();
    std::fs::write(d.join("dec.json"), r#"{"recipe":1,"id":"dec","load":{"weld":{"mode":"raw"}},"steps":[{"do":"run","id":"d","module":"quad.route_a","params":{}},{"do":"save","id":"o","path":"out.glb"}]}"#).unwrap();
    let rec = d.join("dec.json");
    let rec = rec.to_str().unwrap();
    {
        let out = d.join("o");
        let r = run_cli(&["run", rec, d.join("in.obj").to_str().unwrap(), "-o", out.to_str().unwrap(), "--attributes"]);
        assert_eq!(r.status.code(), Some(2), "{rec}");
        let e = String::from_utf8_lossy(&r.stderr);
        assert!(e.contains("not yet supported: step 3"), "{rec}: {e}");
        assert!(!out.exists() || std::fs::read_dir(&out).unwrap().next().is_none(), "nothing written");
    }
}

#[test]
fn without_the_flag_a_run_is_unchanged() {
    let d = test_dir("noflag");
    let (obj, _) = sphere_obj();
    std::fs::write(d.join("in.obj"), obj).unwrap();
    let (a, b) = (d.join("a"), d.join("b"));
    for o in [&a, &b] {
        let r = run_cli(&["run", "builtin:clean", d.join("in.obj").to_str().unwrap(), "-o", o.to_str().unwrap()]);
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    }
    assert_eq!(std::fs::read(a.join("out.glb")).unwrap(), std::fs::read(b.join("out.glb")).unwrap());
}
