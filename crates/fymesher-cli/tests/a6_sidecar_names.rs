//! FYM-A6 (audit D7 P3-2 / P3-3): with `--attributes` the stub `.mtl` of an OBJ output may not overwrite a texture or a
//! library of the input whose NAME contains spaces, `#`, tabs, backslashes or quotes, or that sits second on an
//! `mtllib` line. Each case: the texture / library is named like the stub of the save, the run must exit 2 before
//! writing anything and every input-side file stays byte-identical.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn test_dir(tag: &str) -> PathBuf {
    let d = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("a6_sidecar_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run_cli(args: &[&str]) -> Output {
    let mut c = Command::new("timeout");
    c.args(["300", env!("CARGO_BIN_EXE_fymesher")]).args(args);
    c.output().unwrap()
}

fn recipe(d: &Path, save: &str) -> PathBuf {
    let p = d.join("pass.json");
    let j = serde_json::json!({"recipe": 1, "id": "pass", "steps": [{"do": "save", "path": save}]});
    std::fs::write(&p, serde_json::to_vec(&j).unwrap()).unwrap();
    p
}

const OBJ_BODY: &str = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nusemtl red\nf 1/1 2/2 3/3\nusemtl blue\nf 1/1 3/3 4/4\n";
const TEX: &[u8] = b"TEXTURE BYTES";

/// Input dir `d` with `in.obj` (`mtllib <mtllib>`), the given files; run `--save <save>` into `d` itself.
fn case(tag: &str, mtllib: &str, files: &[(&str, &[u8])], save: &str) -> (Output, PathBuf) {
    let d = test_dir(tag);
    std::fs::write(d.join("in.obj"), format!("mtllib {mtllib}\n{OBJ_BODY}")).unwrap();
    for (f, b) in files {
        std::fs::write(d.join(f), b).unwrap();
    }
    let r = recipe(&d, save);
    let o = run_cli(&["run", r.to_str().unwrap(), d.join("in.obj").to_str().unwrap(), "-o", d.to_str().unwrap(), "--attributes"]);
    (o, d)
}

fn assert_refused(tag: &str, mtllib: &str, files: &[(&str, &[u8])], save: &str) {
    let (o, d) = case(tag, mtllib, files, save);
    let err = String::from_utf8_lossy(&o.stderr);
    for (f, b) in files {
        assert_eq!(&std::fs::read(d.join(f)).unwrap(), b, "{tag}: input-side file '{f}' was modified (exit {:?}, {err})", o.status.code());
    }
    assert_eq!(o.status.code(), Some(2), "{tag}: must be refused: {err}");
    assert!(err.contains("input"), "{tag}: {err}");
    assert!(!d.join(save).exists(), "{tag}: nothing may be written before the refusal");
}

fn lib_with(map_line: &str) -> Vec<u8> {
    format!("newmtl red\nKd 1 0 0\n{map_line}\nnewmtl blue\nKd 0 0 1\n").into_bytes()
}

#[test]
fn audit_case_17_texture_name_with_a_space() {
    let lib = lib_with("map_Kd a out.mtl");
    assert_refused("c17", "lib.mtl", &[("lib.mtl", &lib), ("a out.mtl", TEX)], "a out.obj");
}

#[test]
fn audit_case_18_texture_name_with_a_hash() {
    let lib = lib_with("map_Kd o#t.mtl");
    assert_refused("c18", "lib.mtl", &[("lib.mtl", &lib), ("o#t.mtl", TEX)], "o#t.obj");
}

#[test]
fn texture_name_with_options_before_a_spaced_name() {
    let lib = lib_with("map_Kd -s 1 1 1 -o 0.5 -bm 0.2 -clamp on my tex.mtl");
    assert_refused("opts", "lib.mtl", &[("lib.mtl", &lib), ("my tex.mtl", TEX)], "my tex.obj");
}

#[test]
fn texture_name_with_a_leading_space_and_trailing_spaces() {
    // two separators: the file name starts with one space
    let lib = lib_with("map_Kd  lead.mtl");
    assert_refused("lead", "lib.mtl", &[("lib.mtl", &lib), (" lead.mtl", TEX)], " lead.obj");
    let lib = lib_with("map_Kd t s.mtl   ");
    assert_refused("trail", "lib.mtl", &[("lib.mtl", &lib), ("t s.mtl", TEX)], "t s.obj");
}

#[test]
fn texture_name_with_a_tab() {
    let lib = lib_with("map_Kd\ttab\tname.mtl");
    assert_refused("tab", "lib.mtl", &[("lib.mtl", &lib), ("tab\tname.mtl", TEX)], "tab\tname.obj");
}

#[test]
fn texture_name_with_backslashes_and_quotes() {
    let lib = lib_with("map_Kd w\\in s.mtl");
    assert_refused("bslash", "lib.mtl", &[("lib.mtl", &lib), ("w\\in s.mtl", TEX)], "w\\in s.obj");
    let lib = lib_with("map_Kd \"q out.mtl\"");
    assert_refused("quote", "lib.mtl", &[("lib.mtl", &lib), ("q out.mtl", TEX)], "q out.obj");
}

#[test]
fn texture_statement_without_map_prefix() {
    let lib = lib_with("bump -bm 0.5 b mp.mtl");
    assert_refused("bump", "lib.mtl", &[("lib.mtl", &lib), ("b mp.mtl", TEX)], "b mp.obj");
}

#[test]
fn a_4kb_texture_name_and_an_option_only_name_do_not_break_the_run() {
    let long = format!("map_Kd {}.png\nmap_Ks -bm", "x".repeat(4096));
    let d = test_dir("long");
    std::fs::write(d.join("in.obj"), format!("mtllib lib.mtl\n{OBJ_BODY}")).unwrap();
    std::fs::write(d.join("lib.mtl"), lib_with(&long)).unwrap();
    let out = d.join("o");
    let r = recipe(&d, "out.obj");
    let o = run_cli(&["run", r.to_str().unwrap(), d.join("in.obj").to_str().unwrap(), "-o", out.to_str().unwrap(), "--attributes"]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    assert!(out.join("out.mtl").exists());
}

#[test]
fn audit_case_5_second_library_on_the_mtllib_line() {
    let a: &[u8] = b"newmtl red\nKd 1 0 0\n";
    let b: &[u8] = b"newmtl blue\nKd 0 0 1\n";
    assert_refused("c5", "lib.mtl out.mtl", &[("lib.mtl", a), ("out.mtl", b)], "out.obj");
}

#[test]
fn audit_case_10_spaced_library_protects_each_token_too() {
    let lib = lib_with("");
    assert_refused("c10", "my out.mtl", &[("my out.mtl", &lib), ("out.mtl", b"OTHER FILE")], "out.obj");
    // and the whole-line name itself
    assert_refused("c10b", "my out.mtl", &[("my out.mtl", &lib)], "my out.obj");
}

#[test]
fn library_name_with_a_hash_or_a_texture_class_name_on_a_multi_library_line() {
    let lib = lib_with("");
    assert_refused("libhash", "o#t.mtl", &[("o#t.mtl", &lib)], "o#t.obj");
    // the overwrite class of P3-2 inside the SECOND library of an mtllib line
    let second = lib_with("map_Kd s p.mtl");
    assert_refused(
        "lib2tex",
        "first.mtl second.mtl",
        &[("first.mtl", b"newmtl x\nKd 1 1 1\n"), ("second.mtl", &second), ("s p.mtl", TEX)],
        "s p.obj",
    );
}

#[test]
fn several_libraries_load_their_colours_through_the_cli() {
    let d = test_dir("load");
    std::fs::write(d.join("in.obj"), format!("mtllib a.mtl b.mtl\n{OBJ_BODY}")).unwrap();
    std::fs::write(d.join("a.mtl"), "newmtl red\nKd 1 0 0\n").unwrap();
    std::fs::write(d.join("b.mtl"), "newmtl blue\nKd 0 0 1\n").unwrap();
    let out = d.join("o");
    let r = recipe(&d, "out.obj");
    let o = run_cli(&["run", r.to_str().unwrap(), d.join("in.obj").to_str().unwrap(), "-o", out.to_str().unwrap(), "--attributes"]);
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let mtl = std::fs::read_to_string(out.join("out.mtl")).unwrap();
    assert!(mtl.contains("Kd 1 0 0") && mtl.contains("Kd 0 0 1"), "{mtl}");
}

#[test]
fn a6v_mtl_backslash_continuation_without_space_protects_texture() {
    let lib1 = lib_with("map_Kd\\\nout.mtl");
    assert_refused("mtl_cont_kw", "lib.mtl", &[("lib.mtl", &lib1), ("out.mtl", TEX)], "out.obj");
    let lib2 = lib_with("map_Kd -s 1 1 1\\\na out.mtl");
    assert_refused("mtl_cont_opt", "lib.mtl", &[("lib.mtl", &lib2), ("a out.mtl", TEX)], "a out.obj");
    let lib3 = lib_with("map_Kd sub/\\\nout.mtl");
    let d = test_dir("mtl_cont_path");
    std::fs::create_dir_all(d.join("sub")).unwrap();
    std::fs::write(d.join("in.obj"), format!("mtllib lib.mtl\n{OBJ_BODY}")).unwrap();
    std::fs::write(d.join("lib.mtl"), &lib3).unwrap();
    std::fs::write(d.join("sub/out.mtl"), TEX).unwrap();
    let r = recipe(&d, "sub/out.obj");
    let o = run_cli(&["run", r.to_str().unwrap(), d.join("in.obj").to_str().unwrap(), "-o", d.to_str().unwrap(), "--attributes"]);
    assert_eq!(&std::fs::read(d.join("sub/out.mtl")).unwrap(), TEX);
    assert_eq!(o.status.code(), Some(2), "{}", String::from_utf8_lossy(&o.stderr));
}

#[test]
fn a6v_real_option_before_option_looking_spaced_texture_name_is_protected() {
    let lib = lib_with("map_Kd -s 1 -bm a out.mtl");
    assert_refused("opt_spaced_name", "lib.mtl", &[("lib.mtl", &lib), ("-bm a out.mtl", TEX)], "-bm a out.obj");
}
