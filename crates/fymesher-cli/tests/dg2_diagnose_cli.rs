//! FYM-DG2: every command line the diagnose verdict can emit EXISTS (each one runs on a small cube: exit 0, or 3 =
//! the watertight rule, never 2 = usage / parameter error); `--mark-max-faces` caps the mark file; the report carries
//! `layers`, `route_signals` and `verdict.plan`.

use std::path::{Path, PathBuf};
use std::process::Command;

fn dir(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("dg2_cli").join(name);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Unit cube (closed), optionally with a fin on edge 0-1 and a missing top triangle, as OBJ.
fn cube_obj(d: &Path, defects: bool) -> PathBuf {
    let p = d.join(if defects { "defect.obj" } else { "cube.obj" });
    let v = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.], [0., 0., 1.], [1., 0., 1.], [1., 1., 1.], [0., 1., 1.], [0.5, -1., -1.]];
    let mut f = vec![[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]];
    if defects {
        f.remove(2);
        f.push([0, 1, 8]);
    }
    let mut s = String::new();
    for q in &v[..if defects { 9 } else { 8 }] {
        s += &format!("v {} {} {}\n", q[0], q[1], q[2]);
    }
    for t in f {
        s += &format!("f {} {} {}\n", t[0] + 1, t[1] + 1, t[2] + 1);
    }
    std::fs::write(&p, s).unwrap();
    p
}

/// Split a command line the way a POSIX shell does for the forms used in the tables (words, '...' quoting).
fn shell_words(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quoted = false;
    let mut any = false;
    for ch in s.chars() {
        match ch {
            '\'' => {
                quoted = !quoted;
                any = true;
            }
            ' ' if !quoted => {
                if any {
                    out.push(std::mem::take(&mut cur));
                    any = false;
                }
            }
            _ => {
                cur.push(ch);
                any = true;
            }
        }
    }
    if any {
        out.push(cur);
    }
    out
}

#[test]
fn dg2_plan_commands_run() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let cmds = fymesher_core::diagnose::plan::all_commands();
    assert!(cmds.len() >= 8, "{cmds:?}");
    for (i, c) in cmds.iter().enumerate() {
        let d = dir(&format!("cmd{i}"));
        let input = cube_obj(&d, false);
        let words = shell_words(c);
        assert_eq!(words[0], "fymesher", "{c}");
        let args: Vec<String> = words[1..]
            .iter()
            .map(|w| match w.as_str() {
                "<in>" => input.display().to_string(),
                "<N>" => "100".to_string(),
                w if w.starts_with("recipes/") => root.join(w).display().to_string(),
                w => w.to_string(),
            })
            .collect();
        let o = Command::new(env!("CARGO_BIN_EXE_fymesher")).args(&args).current_dir(&d).output().unwrap();
        let code = o.status.code();
        assert!(code == Some(0) || code == Some(3), "command `{c}` exited {code:?}: {}", String::from_utf8_lossy(&o.stderr));
    }
}

#[test]
fn dg2_shell_words_keeps_quoted_json_whole() {
    assert_eq!(
        shell_words("fymesher clean <in> -o clean.glb --params '{\"close\": \"outer\"}'"),
        vec!["fymesher", "clean", "<in>", "-o", "clean.glb", "--params", "{\"close\": \"outer\"}"]
    );
}

#[test]
fn dg2_mark_max_faces_caps_the_file_and_reports_truncation() {
    let d = dir("mark");
    let input = cube_obj(&d, true);
    let mark = d.join("m.glb");
    let o = Command::new(env!("CARGO_BIN_EXE_fymesher"))
        .args([std::ffi::OsStr::new("diagnose"), input.as_os_str(), "--mark".as_ref(), mark.as_os_str(), "--mark-max-faces".as_ref(), "4".as_ref()])
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(0), "{}", String::from_utf8_lossy(&o.stderr));
    let r: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    assert!(r["mark"]["faces"].as_u64().unwrap() <= 4, "{}", r["mark"]);
    assert_eq!(r["mark"]["max_faces"], serde_json::json!(4));
    assert!(r["mark"]["truncated"].as_object().is_some_and(|t| !t.is_empty()), "{}", r["mark"]);
    assert_eq!(r["options"]["mark_max_faces"], serde_json::json!(4));
    for k in ["layers", "route_signals"] {
        assert!(r.get(k).is_some(), "{k}");
    }
    assert!(r["verdict"]["plan"].as_array().is_some_and(|p| !p.is_empty()));
    let bad = Command::new(env!("CARGO_BIN_EXE_fymesher"))
        .args([std::ffi::OsStr::new("diagnose"), input.as_os_str(), "--mark-max-faces".as_ref(), "0".as_ref()])
        .output()
        .unwrap();
    assert_eq!(bad.status.code(), Some(2));
}
