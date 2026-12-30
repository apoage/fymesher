//! FYM-FIX211 (VAL210 adversarial must-fix): `clean` must not destroy a small mesh or write an empty one with exit 0,
//! and `bake` must say when a texture or material library it needs is missing.
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn dir(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("fix211_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run(args: &[&std::ffi::OsStr]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_fymesher")).args(args).output().unwrap()
}

/// The quickstart icosphere (closed, 1280 faces) scaled by `s`.
fn sphere(d: &Path, s: f64) -> PathBuf {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/quickstart/icosphere.obj");
    let text: String = std::fs::read_to_string(src)
        .unwrap()
        .lines()
        .map(|l| match l.strip_prefix("v ") {
            Some(r) => {
                let c: Vec<String> =
                    r.split_whitespace().map(|x| format!("{:e}", x.parse::<f64>().unwrap() * s)).collect();
                format!("v {}\n", c.join(" "))
            }
            None => format!("{l}\n"),
        })
        .collect();
    let p = d.join(format!("s{s:e}.obj"));
    std::fs::write(&p, text).unwrap();
    p
}

fn clean(input: &Path, out: &Path, params: Option<&str>) -> Output {
    let mut a: Vec<&std::ffi::OsStr> = vec!["clean".as_ref(), input.as_ref(), "-o".as_ref(), out.as_ref()];
    if let Some(p) = params {
        a.extend(["--params".as_ref(), std::ffi::OsStr::new(p)]);
    }
    run(&a)
}

#[test]
fn clean_keeps_every_face_of_a_small_sphere() {
    let d = dir("small");
    for s in [1.0, 5e-6, 2e-6, 1e-6, 1e-7] {
        let out = d.join(format!("o{s:e}.glb"));
        let r = clean(&sphere(&d, s), &out, None);
        assert_eq!(r.status.code(), Some(0), "scale {s:e}: {}", String::from_utf8_lossy(&r.stderr));
        let j: serde_json::Value = serde_json::from_slice(&r.stdout).unwrap();
        assert_eq!(j["tris_out"], 1280, "scale {s:e}");
        assert_eq!(j["topology"]["degenerate_faces"], 0, "scale {s:e}");
    }
}

#[test]
fn clean_that_removes_every_face_exits_2_and_writes_nothing() {
    let d = dir("empty");
    let (out, report) = (d.join("o.glb"), d.join("r.json"));
    let input = sphere(&d, 1e-7);
    // an explicit weld stays absolute, so it still collapses this sphere
    let r = run(&[
        "clean".as_ref(), input.as_ref(), "-o".as_ref(), out.as_ref(), "--report".as_ref(), report.as_ref(),
        "--params".as_ref(), r#"{"weld":1e-6}"#.as_ref(),
    ]);
    assert_eq!(r.status.code(), Some(2), "{}", String::from_utf8_lossy(&r.stderr));
    assert!(String::from_utf8_lossy(&r.stderr).contains("removed all 1280 faces"));
    assert!(!out.exists() && !report.exists());
}

#[test]
fn bake_warns_about_a_missing_texture_and_a_missing_library() {
    let d = dir("bake");
    let tri = "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\n";
    let low = d.join("low.obj");
    std::fs::write(&low, format!("{tri}f 1/1 2/2 3/3\n")).unwrap();
    for (name, mtl, want) in [
        ("tex", Some("newmtl m\nmap_Kd gone.png\n"), "gone.png"),
        ("lib", None, "mtllib file not found"),
    ] {
        let high = d.join(format!("{name}.obj"));
        std::fs::write(&high, format!("mtllib {name}.mtl\n{tri}usemtl m\nf 1/1 2/2 3/3\n")).unwrap();
        if let Some(m) = mtl {
            std::fs::write(d.join(format!("{name}.mtl")), m).unwrap();
        }
        let out = d.join(format!("out_{name}"));
        let r = run(&[
            "bake".as_ref(), "--high".as_ref(), high.as_ref(), "--low".as_ref(), low.as_ref(), "-o".as_ref(),
            out.as_ref(), "--maps".as_ref(), "color".as_ref(), "--size".as_ref(), "32".as_ref(),
            "--backend".as_ref(), "cpu".as_ref(),
        ]);
        let err = String::from_utf8_lossy(&r.stderr);
        assert_eq!(r.status.code(), Some(0), "{name}: {err}");
        let rep: serde_json::Value = serde_json::from_slice(&std::fs::read(out.join("bake_report.json")).unwrap()).unwrap();
        let w = rep["warnings"].to_string();
        assert!(w.contains(want), "{name}: warnings {w}");
        assert!(err.contains(want), "{name}: stderr {err}");
    }
    // vertex colours and no material at all: the loader's note is the only trace
    let high = d.join("vc.obj");
    std::fs::write(&high, "v 0 0 0 1 0 0\nv 1 0 0 0 1 0\nv 0 1 0 0 0 1\nf 1 2 3\n").unwrap();
    let out = d.join("out_vc");
    let r = run(&[
        "bake".as_ref(), "--high".as_ref(), high.as_ref(), "--low".as_ref(), low.as_ref(), "-o".as_ref(), out.as_ref(),
        "--maps".as_ref(), "color".as_ref(), "--size".as_ref(), "32".as_ref(), "--backend".as_ref(), "cpu".as_ref(),
    ]);
    let err = String::from_utf8_lossy(&r.stderr);
    assert_eq!(r.status.code(), Some(0), "{err}");
    assert!(err.contains("per-vertex colours"), "{err}");
}
