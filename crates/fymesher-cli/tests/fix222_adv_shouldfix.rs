//! FYM-FIX222 (VAL221 must-fix): spaced texture names, quoted `mtllib`, dropped-attribute notes of `remesh` /
//! `decimate`, and `bake` outputs that are all-or-nothing and announce what an earlier bake left behind.
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use fymesher_core::bake::output::encode_png_vup;

const BIN: &str = env!("CARGO_BIN_EXE_fymesher");
const TRI: &str = "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\n";

fn dir(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("fix222_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn red() -> Vec<u8> {
    let px: Vec<f32> = (0..16).flat_map(|_| [1.0, 0.0, 0.0]).collect();
    encode_png_vup(&px, 4, 4, 3, 8).unwrap()
}

fn bake_args(d: &Path, high: &Path, out: &Path, maps: &str) -> Vec<String> {
    let low = d.join("low.obj");
    std::fs::write(&low, format!("{TRI}f 1/1 2/2 3/3\n")).unwrap();
    let s = |p: &Path| p.to_str().unwrap().to_owned();
    ["bake", "--high", &s(high), "--low", &s(&low), "-o", &s(out), "--maps", maps, "--size", "32", "--tile-size", "32", "--backend", "cpu"]
        .iter()
        .map(|a| a.to_string())
        .collect()
}

fn bake(d: &Path, high: &Path, out: &Path, maps: &str) -> Output {
    Command::new(BIN).args(bake_args(d, high, out, maps)).output().unwrap()
}

fn high(d: &Path, mtllib: &str, mtl_name: &str, map: &str) -> PathBuf {
    let h = d.join("high.obj");
    std::fs::write(&h, format!("mtllib {mtllib}\n{TRI}usemtl m\nf 1/1 2/2 3/3\n")).unwrap();
    std::fs::write(d.join(mtl_name), format!("newmtl m\nmap_Kd {map}\n")).unwrap();
    h
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn basecolor(tag: &str, mtllib: &str, mtl_name: &str, tex: &str) -> (Vec<u8>, String) {
    let d = dir(tag);
    let h = high(&d, mtllib, mtl_name, tex);
    std::fs::write(d.join(tex), red()).unwrap();
    let out = d.join("out");
    let r = bake(&d, &h, &out, "basecolor");
    assert_eq!(r.status.code(), Some(0), "{}", stderr(&r));
    (std::fs::read(out.join("basecolor.png")).unwrap_or_default(), stderr(&r))
}

#[test]
fn texture_name_with_spaces_is_baked() {
    let (want, _) = basecolor("plain", "m.mtl", "m.mtl", "tex.png");
    let (got, err) = basecolor("spaced", "m.mtl", "m.mtl", "my tex.png");
    assert!(!want.is_empty() && got == want, "spaced texture not baked: {err}");
    let d = dir("missing");
    let h = high(&d, "m.mtl", "m.mtl", "no such.png");
    let r = bake(&d, &h, &d.join("out"), "basecolor");
    assert!(stderr(&r).contains("no such.png"), "{}", stderr(&r));
}

#[test]
fn quoted_mtllib_is_loaded() {
    let (want, _) = basecolor("unq", "m.mtl", "m.mtl", "tex.png");
    for (tag, line, file) in [("q1", "\"m.mtl\"", "m.mtl"), ("q2", "\"my lib.mtl\"", "my lib.mtl")] {
        let (got, err) = basecolor(tag, line, file, "tex.png");
        assert!(got == want, "{line}: {err}");
    }
}

#[test]
fn quoted_mtllib_textures_are_protected() {
    for (tag, line, file) in
        [("p1", "\"m.mtl\"", "m.mtl"), ("p2", "\"my lib.mtl\"", "my lib.mtl"), ("p3", "\"no.mtl\" \"my lib.mtl\"", "my lib.mtl")]
    {
        let d = dir(tag);
        let h = high(&d, line, file, "normal.png");
        std::fs::write(d.join("normal.png"), red()).unwrap();
        let r = bake(&d, &h, &d, "normal");
        assert_eq!(std::fs::read(d.join("normal.png")).unwrap(), red(), "{line}: texture overwritten: {}", stderr(&r));
        assert_eq!(r.status.code(), Some(2), "{line}: {}", stderr(&r));
    }
}

#[test]
fn remesh_and_decimate_name_the_attributes_they_drop() {
    let d = dir("drop");
    let ico = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/quickstart/icosphere.obj")).unwrap();
    let full = d.join("full.obj");
    let body: String = ico
        .lines()
        .map(|l| match l.strip_prefix("f ") {
            Some(r) => format!("f {}\n", r.split_whitespace().map(|i| format!("{i}/1/1")).collect::<Vec<_>>().join(" ")),
            None if l.starts_with("v ") => format!("{l} 1 0 0\n"),
            None => format!("{l}\n"),
        })
        .collect();
    std::fs::write(&full, format!("mtllib m.mtl\nvt 0 0\nvn 0 0 1\nusemtl m\n{body}")).unwrap();
    std::fs::write(d.join("m.mtl"), "newmtl m\nKd 1 0 0\n").unwrap();
    let bare = d.join("bare.obj");
    std::fs::write(&bare, &ico).unwrap();
    for cmd in ["remesh", "decimate"] {
        for (input, has) in [(&full, true), (&bare, false)] {
            let r = Command::new(BIN)
                .arg(cmd)
                .arg(input)
                .arg("-o")
                .arg(d.join(format!("{cmd}.obj")))
                .args(["--target-faces", "600"])
                .output()
                .unwrap();
            assert_eq!(r.status.code(), Some(0), "{cmd}: {}", stderr(&r));
            let err = stderr(&r);
            let line = err.lines().find(|l| l.contains("dropped from the input"));
            assert_eq!(line.is_some(), has, "{cmd} {input:?}: {err}");
            if let Some(l) = line {
                for name in ["UVs", "normals", "materials", "vertex colours"] {
                    assert!(l.contains(name), "{cmd}: {name} not named: {l}");
                }
            }
        }
    }
}

#[cfg(unix)]
#[test]
fn bake_with_an_unwritable_later_file_leaves_the_old_outputs() {
    use std::os::unix::fs::PermissionsExt;
    let d = dir("mixed");
    let h = d.join("high.obj");
    std::fs::write(&h, format!("{TRI}f 1/1 2/2 3/3\n")).unwrap();
    let out = d.join("out");
    std::fs::create_dir_all(&out).unwrap();
    let names = ["normal.png", "low_baked.glb", "bake_report.json"];
    for n in names {
        std::fs::write(out.join(n), "old").unwrap();
    }
    let report = out.join("bake_report.json");
    std::fs::set_permissions(&report, std::fs::Permissions::from_mode(0o444)).unwrap();
    let r = bake(&d, &h, &out, "normal");
    assert_ne!(r.status.code(), Some(0), "{}", stderr(&r));
    for n in names {
        assert_eq!(std::fs::read(out.join(n)).unwrap(), b"old", "{n} was replaced: {}", stderr(&r));
    }
    assert_eq!(std::fs::read_dir(&out).unwrap().count(), 3, "temp files left");
}

/// A write that fails half way (file size limit, so EFBIG like a full disk): normal.png fits, the report does not.
#[cfg(target_os = "linux")]
#[test]
fn bake_that_fails_while_writing_leaves_the_old_outputs() {
    let d = dir("efbig");
    let h = d.join("high.obj");
    std::fs::write(&h, format!("{TRI}f 1/1 2/2 3/3\n")).unwrap();
    let out = d.join("out");
    std::fs::create_dir_all(&out).unwrap();
    for n in ["normal.png", "bake_report.json"] {
        std::fs::write(out.join(n), "old").unwrap();
    }
    let mut args = bake_args(&d, &h, &out, "normal");
    args.push("--no-glb".into());
    let r = Command::new("bash")
        .args(["-c", "trap '' XFSZ; ulimit -f 1; exec \"$0\" \"$@\"", BIN])
        .args(args)
        .output()
        .unwrap();
    assert_ne!(r.status.code(), Some(0), "{}", stderr(&r));
    for n in ["normal.png", "bake_report.json"] {
        assert_eq!(std::fs::read(out.join(n)).unwrap(), b"old", "{n} was replaced: {}", stderr(&r));
    }
    assert_eq!(std::fs::read_dir(&out).unwrap().count(), 2, "temp files left");
}

#[test]
fn rebake_announces_the_maps_it_leaves_behind() {
    let d = dir("stale");
    let h = d.join("high.obj");
    std::fs::write(&h, format!("{TRI}f 1/1 2/2 3/3\n")).unwrap();
    let out = d.join("out");
    let first = bake(&d, &h, &out, "normal,position");
    assert_eq!(first.status.code(), Some(0), "{}", stderr(&first));
    assert!(!stderr(&first).contains("earlier bake"), "{}", stderr(&first));
    std::fs::write(out.join("ao.1002.png"), "old").unwrap();
    std::fs::write(out.join("notes.png"), "mine").unwrap();
    let mut args = bake_args(&d, &h, &out, "normal");
    args.push("--no-glb".into());
    let r = Command::new(BIN).args(args).output().unwrap();
    assert_eq!(r.status.code(), Some(0), "{}", stderr(&r));
    let rep: serde_json::Value = serde_json::from_slice(&std::fs::read(out.join("bake_report.json")).unwrap()).unwrap();
    for text in [stderr(&r), rep["warnings"].to_string()] {
        let l = text.lines().find(|l| l.contains("earlier bake")).unwrap_or_else(|| panic!("not announced: {text}"));
        for n in ["position.png", "ao.1002.png", "low_baked.glb"] {
            assert!(l.contains(n), "{n}: {l}");
        }
        assert!(!l.contains("notes.png") && !l.contains("normal.png"), "{l}");
    }
}

#[test]
fn quoted_mtllib_with_spaces_on_a_list_or_with_a_comment_is_loaded() {
    let (want, _) = basecolor("unl", "m.mtl", "m.mtl", "tex.png");
    for (tag, line) in [("l1", "\"a.mtl\" \"b c.mtl\""), ("l2", "\"b c.mtl\" # c"), ("l3", "a.mtl \"b c.mtl\" # \"x.mtl\"")] {
        let d = dir(tag);
        let h = high(&d, line, "b c.mtl", "tex.png");
        std::fs::write(d.join("a.mtl"), "newmtl other\n").unwrap();
        std::fs::write(d.join("tex.png"), red()).unwrap();
        let out = d.join("out");
        let r = bake(&d, &h, &out, "basecolor");
        assert_eq!(r.status.code(), Some(0), "{line}: {}", stderr(&r));
        assert!(std::fs::read(out.join("basecolor.png")).unwrap_or_default() == want, "{line}: {}", stderr(&r));
    }
}

#[test]
fn decimate_with_weights_or_controls_names_the_attributes_it_drops() {
    let d = dir("drop_wc");
    let ico = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/quickstart/icosphere.obj")).unwrap();
    let n = ico.lines().filter(|l| l.starts_with("v ")).count();
    let bare = d.join("bare.obj");
    std::fs::write(&bare, &ico).unwrap();
    let full = d.join("full.obj");
    let body: String = ico.lines().map(|l| if l.starts_with("v ") { format!("{l} 1 0 0\n") } else { format!("{l}\n") }).collect();
    std::fs::write(&full, body).unwrap();
    let weights = d.join("weights.json");
    std::fs::write(&weights, serde_json::json!({ "locked": vec![false; n] }).to_string()).unwrap();
    let controls = d.join("controls.json");
    std::fs::write(&controls, r#"{"version":1,"locked_vertices":[0]}"#).unwrap();
    for (flag, file) in [("--weights", &weights), ("--controls", &controls)] {
        for (input, has) in [(&full, true), (&bare, false)] {
            let r = Command::new(BIN)
                .arg("decimate")
                .arg(input)
                .arg("-o")
                .arg(d.join("out.obj"))
                .args(["--target-faces", "600", flag])
                .arg(file)
                .output()
                .unwrap();
            assert_eq!(r.status.code(), Some(0), "{flag}: {}", stderr(&r));
            let err = stderr(&r);
            let line = err.lines().find(|l| l.contains("dropped from the input"));
            assert_eq!(line.is_some(), has, "{flag} {input:?}: {err}");
            assert!(line.is_none_or(|l| l.contains("vertex colours")), "{flag}: {err}");
        }
    }
}
